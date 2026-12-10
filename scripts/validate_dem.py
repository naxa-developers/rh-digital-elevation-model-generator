"""
Validate relative DEMs against a reference DSM/DEM (phase C1).

The prediction is relative (unknown scale and offset), so it is first fitted to the
reference with one global least-squares affine; errors are then in reference units (m).
Correlations are also split by scale (Gaussian low-pass at --sigma_m): "global" tells
whether the large-scale terrain shape is right, "local" whether the detail is.

Usage:
    python scripts/validate_dem.py --ref dsm.tif pred1.tif [pred2.tif ...]
    python scripts/validate_dem.py --selftest
"""
import argparse
import json
import os
import sys
import tempfile

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds

from generate_depth_map import fit_affine, masked_blur


def read_on_ref_grid(pred_path, ref_path):
    """
    Return (pred, ref, pixel_size) on the reference grid, clipped to the prediction's
    bounds, with nodata as NaN.
    ponytail: whole overlap in memory; fine for DSM-resolution grids, block it if refs get huge.
    """
    with rasterio.open(pred_path) as p, rasterio.open(ref_path) as r:
        bounds = transform_bounds(p.crs, r.crs, *p.bounds)
        win = from_bounds(*bounds, transform=r.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, r.width, r.height))
        ref = r.read(1, window=win, masked=True).astype(np.float32).filled(np.nan)
        pred = np.full(ref.shape, np.nan, np.float32)
        reproject(rasterio.band(p, 1), pred, src_nodata=p.nodata, dst_nodata=np.nan,
                  dst_transform=r.window_transform(win), dst_crs=r.crs, resampling=Resampling.average)
        return pred, ref, abs(r.res[0])


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b, max_n=1_000_000, seed=0):
    if a.size > max_n:
        idx = np.random.default_rng(seed).choice(a.size, max_n, replace=False)
        a, b = a[idx], b[idx]
    return pearson(a.argsort().argsort(), b.argsort().argsort())


def slope_deg(z, px):
    gy, gx = np.gradient(z, px)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def metrics(pred, ref, px, sigma_m=100.0):
    valid = np.isfinite(pred) & np.isfinite(ref)
    if valid.sum() < 100:
        raise ValueError("fewer than 100 overlapping valid pixels")
    p, r = pred[valid], ref[valid]
    s, t = fit_affine(p, r)
    fitted = np.where(valid, s * pred + t, np.nan)
    e = fitted[valid] - r

    sl = slope_deg(fitted, px) - slope_deg(ref, px)
    sl = sl[np.isfinite(sl)]

    sig = sigma_m / px
    lo_p, lo_r = masked_blur(pred, valid, sig)[valid], masked_blur(ref, valid, sig)[valid]
    return {
        "n_pixels": int(valid.sum()),
        "ref_relief_m": float(np.ptp(r)),
        "scale": float(s),
        "rmse_m": float(np.sqrt((e ** 2).mean())),
        "mae_m": float(np.abs(e).mean()),
        "nmad_m": float(1.4826 * np.median(np.abs(e - np.median(e)))),
        "bias_abs_m": float((p - r).mean()),  # no fit: only meaningful if pred is in metres (--anchor)
        "rmse_abs_m": float(np.sqrt(((p - r) ** 2).mean())),
        "pearson": pearson(p, r),
        "spearman": spearman(p, r),
        "slope_rmse_deg": float(np.sqrt((sl ** 2).mean())) if sl.size else float("nan"),
        f"pearson_global_gt{sigma_m:g}m": pearson(lo_p, lo_r),
        f"pearson_local_lt{sigma_m:g}m": pearson(p - lo_p, r - lo_r),
    }


def validate(pred_path, ref_path, sigma_m=100.0):
    pred, ref, px = read_on_ref_grid(pred_path, ref_path)
    return metrics(pred, ref, px, sigma_m)


def selftest():
    """Perfect-up-to-affine prediction scores ~1; noise scores ~0; nodata is ignored."""
    n = 600
    yy, xx = np.mgrid[0:n, 0:n] / n
    ref = (500 * np.exp(-((xx - 0.5) ** 2 + (yy - 0.4) ** 2) / 0.05) + 20 * np.sin(xx * 60)).astype(np.float32)
    ref[:50] = -32767  # nodata strip
    rng = np.random.default_rng(0)
    good = 0.01 * ref + 3000 + rng.normal(0, 0.01, ref.shape)  # = ref/100 + 3, noise ~1 m in ref units
    bad = rng.normal(0, 1, ref.shape)
    tr = rasterio.transform.from_origin(0, 2 * n, 2, 2)
    kw = dict(driver="GTiff", count=1, dtype="float32", height=n, width=n, crs="EPSG:32645", transform=tr)
    with tempfile.TemporaryDirectory() as tmp:
        paths = {k: os.path.join(tmp, k + ".tif") for k in ("ref", "good", "bad")}
        with rasterio.open(paths["ref"], "w", nodata=-32767, **kw) as d:
            d.write(ref, 1)
        for k, arr in (("good", good), ("bad", bad)):
            with rasterio.open(paths[k], "w", **kw) as d:
                d.write(arr.astype(np.float32), 1)
        g, b = validate(paths["good"], paths["ref"]), validate(paths["bad"], paths["ref"])
    print("good:", json.dumps({k: round(v, 3) for k, v in g.items()}))
    print("bad: ", json.dumps({k: round(v, 3) for k, v in b.items()}))
    assert g["n_pixels"] == (n - 50) * n
    assert g["pearson"] > 0.999 and abs(g["rmse_m"] - 1) < 0.1, g
    assert abs(b["pearson"]) < 0.02 and b["rmse_m"] > 50, b
    print("selftest passed")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit()
    ap = argparse.ArgumentParser(description="Validate relative DEMs against a reference DSM/DEM.")
    ap.add_argument("preds", nargs="+", help="Predicted relative DEM GeoTIFF(s).")
    ap.add_argument("--ref", required=True, help="Reference DSM/DEM GeoTIFF (metres).")
    ap.add_argument("--sigma_m", type=float, default=100.0,
                    help="Scale (m) splitting 'global' from 'local' correlation (default 100).")
    args = ap.parse_args()
    for path in args.preds:
        print(json.dumps({"pred": path, **validate(path, args.ref, args.sigma_m)}, indent=1))

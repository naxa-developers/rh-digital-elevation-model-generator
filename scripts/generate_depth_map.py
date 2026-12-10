import os
import cv2
import torch
import logging
import numpy as np
import rasterio
from pathlib import Path
from tqdm import tqdm
import argparse
import tempfile
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.shutil import copy as rio_copy
from rasterio.warp import reproject
import matplotlib.pyplot as plt


def setup_logger(log_file):
    """
    Setup logging configuration.
    """
    logging.basicConfig(
        filename=log_file,
        filemode='a',
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logging.info("Logger initialized.")


def log_tiff_info(src):
    """
    Log basic information about the TIFF file.

    Args:
        src (rasterio.DatasetReader): Opened rasterio dataset.
    """
    logging.info("Loaded GeoTIFF information:")
    logging.info("  Filepath: %s", src.name)
    logging.info("  Number of Channels: %d", src.count)
    logging.info("  Width: %d pixels", src.width)
    logging.info("  Height: %d pixels", src.height)
    logging.info("  CRS: %s", src.crs)
    logging.info("  Transform: %s", src.transform)


# model type -> (transform name, native input size)
MIDAS_TRANSFORMS = {
    "DPT_Large": ("dpt_transform", 384),
    "DPT_Hybrid": ("dpt_transform", 384),
    "DPT_BEiT_L_512": ("beit512_transform", 512),
    "MiDaS_small": ("small_transform", 256),
}


def load_midas_model(model_type="DPT_Large"):
    """
    Load the MiDaS model and transformation pipeline.

    Returns:
        model, transform, device, tile (native input size in pixels).
    """
    try:
        transform_name, tile = MIDAS_TRANSFORMS[model_type]
        model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        transform = getattr(torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True), transform_name)
        logging.info("MiDaS model %s loaded successfully.", model_type)
        return model, transform, device, tile
    except Exception as e:
        logging.error("Failed to load MiDaS model: %s", e)
        raise


def predict_depth(model, transform, device, image):
    """
    Predict raw relative inverse depth (disparity) for an RGB image (HxWx3).
    Not normalised: scale and shift are fixed later by aligning to the coarser level.
    """
    input_batch = transform(image).to(device)
    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image.shape[:2],
            mode="bilinear",
            align_corners=True,
        ).squeeze().cpu().numpy()
    return prediction.astype(np.float32)


# Depth Anything V2 (Hugging Face). Output is relative disparity like MiDaS, so the pipeline is unchanged.
# Licence: Small is Apache-2.0; Base and Large are CC-BY-NC-4.0 (non-commercial).
DA2_MODELS = {
    "DA2_Small": "depth-anything/Depth-Anything-V2-Small-hf",
    "DA2_Base": "depth-anything/Depth-Anything-V2-Base-hf",
    "DA2_Large": "depth-anything/Depth-Anything-V2-Large-hf",
}
DA2_TILE = 518  # native input size (37 x 14 px patches)


def load_model(model_type="DPT_Large"):
    """
    Load a MiDaS or Depth Anything V2 model.

    Returns:
        predict: callable(HxWx3 uint8 RGB) -> HxW float32 relative disparity.
        tile: native input size in pixels.
    """
    if model_type in MIDAS_TRANSFORMS:
        model, transform, device, tile = load_midas_model(model_type)
        return (lambda img: predict_depth(model, transform, device, img)), tile

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(DA2_MODELS[model_type])
    model = AutoModelForDepthEstimation.from_pretrained(DA2_MODELS[model_type]).to(device).eval()
    logging.info("Depth Anything V2 model %s loaded successfully.", model_type)

    def predict(img):
        inputs = processor(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            d = model(**inputs).predicted_depth
            d = torch.nn.functional.interpolate(d.unsqueeze(1), size=img.shape[:2], mode="bilinear",
                                                align_corners=False)
        return d.squeeze().cpu().numpy().astype(np.float32)

    return predict, DA2_TILE


def create_weight_map(window_size):
    """Hann weight map for blending overlapping patches (high at the centre)."""
    return np.outer(np.hanning(window_size), np.hanning(window_size)).astype(np.float32)


def fit_affine(x, y):
    """Least-squares y ~= s*x + t in float64 (np.polyfit on float32 is badly conditioned)."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    xm, ym = x.mean(), y.mean()
    var = ((x - xm) ** 2).mean()
    s = ((x - xm) * (y - ym)).mean() / var if var > 0 else 0.0
    return s, ym - s * xm


def robust_affine(pred, prior, valid):
    """
    Fit prior ~= s * pred + t on valid pixels, refit after dropping outliers (> 2.5 MAD).
    Returns (s, t), or None if the fit is unusable (too few pixels or s <= 0).
    """
    p, c = pred[valid], prior[valid]
    if p.size < 100 or np.ptp(p) == 0:
        return None
    s, t = fit_affine(p, c)
    r = c - (s * p + t)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    keep = np.abs(r) <= 2.5 * mad + 1e-12
    if keep.sum() >= 100:
        s, t = fit_affine(p[keep], c[keep])
    return (s, t) if s > 0 else None


def edge_density(rgb):
    """Fraction of Canny edge pixels; low = featureless (grass, tarmac, flat roofs)."""
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return (cv2.Canny(gray, 50, 150) > 0).mean()


def refine_level(predict, image, prior, valid, tile, overlap, sigma, edge_tau=0.0, min_valid=0.2):
    """
    One refinement level: tile `image`, predict each tile, align it to `prior`
    (the upsampled coarser result), keep the prior's low frequencies and the
    tile's high frequencies, and Hann-blend the tiles.
    """
    h, w = prior.shape
    stride = max(1, int(tile * (1 - overlap)))
    half = tile // 2
    # pad so every pixel sits well inside some tile (Hann weights are ~0 at tile borders)
    ph = tile + int(np.ceil(max(h + 2 * half - tile, 0) / stride)) * stride
    pw = tile + int(np.ceil(max(w + 2 * half - tile, 0) / stride)) * stride
    pads = ((half, ph - h - half), (half, pw - w - half))
    img_p = np.pad(image, pads + ((0, 0),), mode="reflect")
    prior_p = np.pad(prior, pads, mode="reflect")
    valid_p = np.pad(valid, pads, mode="constant")

    acc = np.zeros((ph, pw), np.float32)
    wsum = np.zeros((ph, pw), np.float32)
    hann = create_weight_map(tile)
    n_pred = 0
    for y in range(0, ph - tile + 1, stride):
        for x in range(0, pw - tile + 1, stride):
            sl = (slice(y, y + tile), slice(x, x + tile))
            c, v = prior_p[sl], valid_p[sl]
            f = c
            if v.mean() >= min_valid and (edge_tau <= 0 or edge_density(img_p[sl]) >= edge_tau):
                p = predict(img_p[sl])
                fit = robust_affine(p, c, v)
                if fit is not None:
                    p = fit[0] * p + fit[1]
                    f = cv2.GaussianBlur(c, (0, 0), sigma) + (p - cv2.GaussianBlur(p, (0, 0), sigma))
                    n_pred += 1
            acc[sl] += f * hann
            wsum[sl] += hann
    logging.info("Level %dx%d: %d tiles refined.", w, h, n_pred)
    out = acc / np.maximum(wsum, 1e-6)
    return out[half:half + h, half:half + w]


def masked_blur(x, valid, sigma_px):
    """
    Gaussian low-pass that ignores invalid pixels (normalised convolution).
    Large sigmas are done on a downsampled grid (sigma ~8 px there) and upsampled:
    same result at those scales, without kilopixel-wide kernels.
    """
    num = np.where(valid, x, 0).astype(np.float32)
    den = valid.astype(np.float32)
    f = int(sigma_px // 8)
    if f >= 2:
        h, w = x.shape
        small = (max(1, w // f), max(1, h // f))
        num, den = (cv2.resize(a, small, interpolation=cv2.INTER_AREA) for a in (num, den))
        sigma_px = sigma_px / f
    num = cv2.GaussianBlur(num, (0, 0), sigma_px)
    den = cv2.GaussianBlur(den, (0, 0), sigma_px)
    out = num / np.maximum(den, 1e-6)
    return cv2.resize(out, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR) if f >= 2 else out


def anchor_lowpass(src, rel_path, anchor_path, tmp, sigma_m=30.0, detail_scale=None, detail_p99_m=None):
    """
    Prepare absolute-height anchoring (phase C2):
        out = lowpass(anchor) + k * (rel - lowpass(rel))
    Terrain and metres come from the anchor DEM (e.g. Copernicus GLO-30); only detail
    finer than ~sigma_m comes from the model. Low-passes are computed on a coarse grid
    (sigma_m / 4 cells) and written to tmp, so the full-res pass just upsamples them.

    k (metres per model unit), in order of precedence:
      - detail_scale: given directly (e.g. calibrated from a known building height);
      - detail_p99_m: height prior, k chosen so the top 1% of detail is detail_p99_m metres tall;
      - otherwise fitted between the two low-passes. If that fit is unusable (k <= 0),
        detail is dropped and only the anchor is used.
    Returns (anchor_lowpass_path, rel_lowpass_path, k).
    """
    cell = sigma_m / 4
    gh = max(2, int(np.ceil(src.height * abs(src.res[1]) / cell)))
    gw = max(2, int(np.ceil(src.width * abs(src.res[0]) / cell)))
    prof = level_profile(src, gh, gw)
    with rasterio.open(rel_path) as r:
        rel = r.read(1, out_shape=(gh, gw), resampling=Resampling.average)
    anc = np.full((gh, gw), np.nan, np.float32)
    with rasterio.open(anchor_path) as a:
        reproject(rasterio.band(a, 1), anc, src_nodata=a.nodata, dst_nodata=np.nan,
                  dst_transform=prof["transform"], dst_crs=src.crs, resampling=Resampling.bilinear)
    valid = np.isfinite(anc) & (src.dataset_mask(out_shape=(gh, gw)) > 0)
    if not valid.any():
        raise ValueError("anchor DEM does not overlap the input")
    sig = sigma_m / cell
    anc_lo, rel_lo = masked_blur(anc, valid, sig), masked_blur(rel, valid, sig)

    r_corr = float(np.corrcoef(rel_lo[valid], anc_lo[valid])[0, 1])
    if detail_scale is None and detail_p99_m:
        # detail sample at <= 4096 px (buildings still resolved), relative to the upsampled low-pass
        f = max(1, int(np.ceil(max(src.width, src.height) / 4096)))
        sh = (int(np.ceil(src.height / f)), int(np.ceil(src.width / f)))
        with rasterio.open(rel_path) as r:
            rel_s = r.read(1, out_shape=sh, resampling=Resampling.average)
        det = rel_s - cv2.resize(rel_lo, sh[::-1], interpolation=cv2.INTER_LINEAR)
        p99 = float(np.percentile(det[src.dataset_mask(out_shape=sh) > 0], 99))
        detail_scale = detail_p99_m / p99
        logging.info("Detail prior: p99 detail %.4g units -> %.1f m", p99, detail_p99_m)
    k = detail_scale if detail_scale is not None else fit_affine(rel_lo[valid], anc_lo[valid])[0]
    msg = f"Anchor: k={k:.4g} m/unit, low-pass correlation model vs anchor r={r_corr:.2f}"
    extent_m = min(gh, gw) * cell
    if detail_scale is None and extent_m < 10 * sigma_m:
        msg += (f" -> WARNING: site ({extent_m:.0f} m) is under 10x anchor_sigma_m, too small to fit k reliably;"
                " pass --detail_scale")
    if detail_scale is None and (k <= 0 or r_corr < 0.3):
        msg += " -> WARNING: model terrain disagrees with anchor; detail scale unreliable"
        if k <= 0:
            k, msg = 0.0, msg + "; detail dropped (anchor only). Pass --detail_scale to override."
    logging.warning(msg) if "WARNING" in msg else logging.info(msg)
    print(msg)

    paths = []
    for name, arr in (("anchor_lo", anc_lo), ("rel_lo", rel_lo)):
        path = os.path.join(tmp, name + ".tif")
        with rasterio.open(path, "w", **prof) as d:
            d.write(arr.astype(np.float32), 1)
        paths.append(path)
    return paths[0], paths[1], k


def read_resampled(ds, H, W, y0, x0, y1, x1):
    """Read the region (y0:y1, x0:x1) of an H x W grid from a coarser raster ds over the same footprint."""
    sy, sx = ds.height / H, ds.width / W
    return ds.read(1, window=Window(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy),
                   out_shape=(y1 - y0, x1 - x0), resampling=Resampling.bilinear)


def level_profile(src, h, w):
    """Tiled float32 GeoTIFF profile for an h x w level grid over the same footprint as src."""
    transform = src.transform * src.transform.scale(src.width / w, src.height / h)
    return dict(driver="GTiff", dtype="float32", count=1, height=h, width=w, crs=src.crs,
                transform=transform, tiled=True, blockxsize=512, blockysize=512,
                compress="deflate", predictor=3, BIGTIFF="IF_SAFER")


def read_rgb(src, y0, x0, h, w, f):
    """
    Read a level-grid region (level = full res / f) as (rgb HxWx3, valid HxW).
    GDAL serves decimated reads from the COG overviews. Invalid pixels are filled
    with the region's mean colour so nodata borders don't look like cliffs.
    """
    win = Window(x0 * f, y0 * f, min(w * f, src.width - x0 * f), min(h * f, src.height - y0 * f))
    rgb = np.moveaxis(src.read([1, 2, 3], window=win, out_shape=(3, h, w), resampling=Resampling.average), 0, -1)
    valid = src.dataset_mask(window=win, out_shape=(h, w)) > 0
    if valid.any() and not valid.all():
        rgb[~valid] = rgb[valid].mean(axis=0).astype(rgb.dtype)
    return rgb, valid


def blocks(h, w, size):
    """(y0, x0, y1, x1) blocks covering an h x w grid."""
    for y0 in range(0, h, size):
        for x0 in range(0, w, size):
            yield y0, x0, min(y0 + size, h), min(x0 + size, w)


def predict_levels(predict, src, tmp, tile, overlap, sigma, edge_tau, gsd, min_footprint_m, block, halo, L, size):
    """Run the coarse-to-fine levels; returns the path of the finest level GeoTIFF (in tmp)."""
    lh, lw = size(L)
    rgb, _ = read_rgb(src, 0, 0, lh, lw, 2 ** L)
    prev = os.path.join(tmp, f"level_{L}.tif")
    with rasterio.open(prev, "w", **level_profile(src, lh, lw)) as dst:
        dst.write(predict(rgb), 1)
    logging.info("Level %d (%dx%d): global prediction.", L, lw, lh)

    for k in tqdm(range(L - 1, -1, -1), desc="Levels"):
        if gsd and tile * gsd * 2 ** k < min_footprint_m:
            logging.info("Level %d skipped: tile footprint below %.1f m.", k, min_footprint_m)
            break
        lh, lw = size(k)
        cur = os.path.join(tmp, f"level_{k}.tif")
        with rasterio.open(prev) as prior_ds, rasterio.open(cur, "w", **level_profile(src, lh, lw)) as dst:
            for y0, x0, y1, x1 in blocks(lh, lw, block):
                ry0, rx0, ry1, rx1 = max(y0 - halo, 0), max(x0 - halo, 0), min(y1 + halo, lh), min(x1 + halo, lw)
                rh, rw = ry1 - ry0, rx1 - rx0
                rgb, valid = read_rgb(src, ry0, rx0, rh, rw, 2 ** k)
                prior = prior_ds.read(1, window=Window(rx0 / 2, ry0 / 2, rw / 2, rh / 2),
                                      out_shape=(rh, rw), resampling=Resampling.bilinear)
                if valid.any():
                    prior = refine_level(predict, rgb, prior, valid, tile, overlap, sigma, edge_tau)
                dst.write(prior[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0],
                          1, window=Window(x0, y0, x1 - x0, y1 - y0))
        prev = cur
    return prev


def coarse_to_fine(predict, src, out_path, tile, overlap=0.5, sigma=None, edge_tau=0.0,
                   gsd=None, min_footprint_m=0.0, block=4096,
                   anchor_path=None, anchor_sigma_m=30.0, detail_scale=None, detail_p99_m=None,
                   relative_input=None, keep_relative=None):
    """
    Coarse-to-fine relative DEM, processed block by block so the raster is never
    held in memory whole (peak RAM ~ a few (block + 2*tile)^2 float32 arrays).

    Level L: the whole image at ~tile px -> global shape.
    Each level after that is 2x finer, down to full resolution: tiles are aligned to
    the previous level and add only their fine detail (see docs/COARSE_TO_FINE_PLAN.md).
    Every level is written to a tiled GeoTIFF that is the next level's prior.
    The result is written to out_path as a float32 COG with nodata=-9999.
    With anchor_path, the output is in the anchor's metres (see anchor_lowpass).
    keep_relative saves the relative DEM; relative_input reuses one (no prediction), so
    re-anchoring with a new detail scale takes minutes instead of a full run.
    """
    H, W = src.height, src.width
    sigma = sigma or tile / 8
    L = max(0, int(np.ceil(np.log2(max(H, W) / tile))))
    # Block and halo are multiples of the tile stride, so every block uses the same global
    # tile grid: a tile on a block boundary is predicted identically by both neighbours.
    stride = max(1, int(tile * (1 - overlap)))
    block = max(stride, block // stride * stride)
    halo = int(np.ceil(tile / stride)) * stride

    def size(k):
        return int(np.ceil(H / 2 ** k)), int(np.ceil(W / 2 ** k))

    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(out_path))) as tmp:
        if relative_input:
            prev = relative_input
        else:
            prev = predict_levels(predict, src, tmp, tile, overlap, sigma, edge_tau, gsd, min_footprint_m,
                                  block, halo, L, size)
        if keep_relative:
            rio_copy(prev, keep_relative, driver="COG", compress="deflate", predictor=3, BIGTIFF="IF_SAFER")

        if anchor_path:
            anc_lo_path, rel_lo_path, k = anchor_lowpass(src, prev, anchor_path, tmp, anchor_sigma_m,
                                                         detail_scale, detail_p99_m)

        # final pass: last level -> full-res grid, (anchor), apply nodata, then COG
        final = os.path.join(tmp, "final.tif")
        with rasterio.open(prev) as last, rasterio.open(final, "w", nodata=-9999, **level_profile(src, H, W)) as dst:
            for y0, x0, y1, x1 in blocks(H, W, block):
                d = read_resampled(last, H, W, y0, x0, y1, x1)
                if anchor_path:
                    with rasterio.open(anc_lo_path) as a, rasterio.open(rel_lo_path) as r:
                        d = read_resampled(a, H, W, y0, x0, y1, x1) + k * (d - read_resampled(r, H, W, y0, x0, y1, x1))
                win = Window(x0, y0, x1 - x0, y1 - y0)
                d[(src.dataset_mask(window=win) == 0) | ~np.isfinite(d)] = -9999
                dst.write(d, 1, window=win)
        rio_copy(final, out_path, driver="COG", compress="deflate", predictor=3, BIGTIFF="IF_SAFER")


def seam_ratio(err, stride, offset=0):
    """Mean |gradient| on tile-grid lines / mean |gradient| elsewhere (~1 = no seams)."""
    gy, gx = np.gradient(err)
    g = np.hypot(gx, gy)
    on = np.zeros(err.shape, bool)
    on[(np.arange(err.shape[0]) - offset) % stride == 0, :] = True
    on[:, (np.arange(err.shape[1]) - offset) % stride == 0] = True
    return g[on].mean() / max(g[~on].mean(), 1e-12)


def show_orthophoto_and_depth_map(input_file, output_file, max_px=2048):
    """Show orthophoto and DEM side by side, read at <= max_px (never loads full res)."""
    with rasterio.open(input_file) as a, rasterio.open(output_file) as d:
        f = max(1, int(np.ceil(max(a.width, a.height) / max_px)))
        shape = (int(np.ceil(a.height / f)), int(np.ceil(a.width / f)))
        rgb = np.moveaxis(a.read([1, 2, 3], out_shape=(3,) + shape), 0, -1)
        dem = d.read(1, out_shape=shape, masked=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))
    axes[0].imshow(rgb)
    axes[0].set_title("Orthophoto")
    im = axes[1].imshow(dem, cmap="viridis")
    axes[1].set_title("Relative DEM")
    for ax in axes:
        ax.axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()


def selftest():
    """
    Model-free check of the coarse-to-fine fusion.
    Ground truth = big hill + small bumps. The fake "model" returns each tile with a
    random scale, offset and tilt (what MiDaS does per tile), and only a blurred
    version for the global pass. The fused result must match GT after one global
    affine fit, with no visible tile seams.
    """
    n, tile = 1536, 128
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    gt = 5 * np.exp(-((xx - 0.4) ** 2 + (yy - 0.6) ** 2) / 0.1)            # global hill
    gt += 0.3 * (np.sin(xx * 120) * np.sin(yy * 90) > 0.6)                 # small "buildings"
    gt = gt.astype(np.float32)
    calls = {"n": 0}

    def fake_predict(img):
        g = img[..., 0]
        calls["n"] += 1
        if calls["n"] == 1:                                                # global pass
            return cv2.GaussianBlur(g, (0, 0), 1.0)
        rng = np.random.default_rng(abs(hash(g.tobytes())) % 2 ** 32)  # deterministic per tile, like a real model
        th, tw = g.shape
        ty, tx = np.mgrid[0:th, 0:tw] / tile
        tilt = rng.normal(0, 0.5) * tx + rng.normal(0, 0.5) * ty
        return rng.uniform(0.2, 5) * g + rng.normal(3000, 300) + tilt + rng.normal(0, 0.01, g.shape)

    block = 512  # small blocks so block seams are exercised too
    with tempfile.TemporaryDirectory() as tmp:
        src_path, out_path = os.path.join(tmp, "gt.tif"), os.path.join(tmp, "out.tif")
        with rasterio.open(src_path, "w", driver="GTiff", dtype="float32", count=3, height=n, width=n,
                           crs="EPSG:32644", transform=rasterio.transform.from_origin(0, n, 1, 1)) as dst:
            dst.write(np.repeat(gt[None], 3, axis=0))
        with rasterio.open(src_path) as src:
            coarse_to_fine(fake_predict, src, out_path, tile, overlap=0.5, block=block)
        with rasterio.open(out_path) as o:
            out = o.read(1)

        # C2: anchor = coarse 30 m "GLO-30" of the true surface in metres (100 m per GT unit + 1500 m)
        truth_m = 100 * gt + 1500
        anchor_path, anc_out = os.path.join(tmp, "anchor.tif"), os.path.join(tmp, "anchored.tif")
        a30 = cv2.resize(cv2.GaussianBlur(truth_m, (0, 0), 15), (n // 30, n // 30), interpolation=cv2.INTER_AREA)
        with rasterio.open(anchor_path, "w", driver="GTiff", dtype="float32", count=1, height=a30.shape[0],
                           width=a30.shape[1], crs="EPSG:32644",
                           transform=rasterio.transform.from_origin(0, n, n / a30.shape[1], n / a30.shape[0])) as dst:
            dst.write(a30, 1)
        calls["n"] = 0
        with rasterio.open(src_path) as src:
            coarse_to_fine(fake_predict, src, anc_out, tile, overlap=0.5, block=block, anchor_path=anchor_path)
        with rasterio.open(anc_out) as o:
            anchored = o.read(1)

    s, t = fit_affine(out.ravel(), gt.ravel())
    err = s * out + t - gt
    rmse = float(np.sqrt((err ** 2).mean()))
    seams = seam_ratio(err, tile // 2, offset=tile // 2)
    block_seams = seam_ratio(err, block)
    print(f"selftest: rmse={rmse:.4f} (gt range {np.ptp(gt):.2f}), seam_ratio={seams:.3f}, "
          f"block_seam_ratio={block_seams:.3f}, model calls={calls['n']}")
    assert rmse < 0.2 * 0.3, rmse  # 20% of bump height
    assert seams < 1.2, seams
    assert block_seams < 1.2, block_seams

    # anchored: compared in absolute metres, no fit allowed
    a_rmse = float(np.sqrt(((anchored - truth_m) ** 2).mean()))
    anchor_only = float(np.sqrt(((cv2.resize(a30, (n, n), interpolation=cv2.INTER_LINEAR) - truth_m) ** 2).mean()))
    print(f"selftest anchored: rmse={a_rmse:.2f} m (anchor alone {anchor_only:.2f} m, bump height 30 m)")
    assert a_rmse < 0.5 * anchor_only, (a_rmse, anchor_only)
    print("selftest passed")


def main(args):
    """
    Read the GeoTIFF, build the coarse-to-fine relative DEM, write it as float32 GeoTIFF.
    """
    log_file = f"{Path(__file__).stem}.log"
    setup_logger(log_file)

    if args.relative_input:  # re-anchor a saved relative DEM: no model needed
        predict, native_tile = None, 384
    else:
        predict, native_tile = load_model(args.model_type)
    tile = args.window_size or native_tile

    try:
        os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
        with rasterio.open(args.input_file) as src:
            log_tiff_info(src)
            gsd = abs(src.res[0]) if src.crs and src.crs.is_projected else None
            coarse_to_fine(predict, src, args.output_file, tile, args.overlap, args.sigma,
                           args.edge_tau, gsd, args.min_footprint_m, args.block,
                           args.anchor, args.anchor_sigma_m, args.detail_scale, args.detail_p99_m,
                           args.relative_input, args.keep_relative)
        logging.info("Depth map saved successfully to %s.", args.output_file)
        print(f"Depth map processing complete. File exported to: {args.output_file}")

        if args.show_output:
            show_orthophoto_and_depth_map(args.input_file, args.output_file)

    except Exception as e:
        logging.error("Error processing GeoTIFF: %s", e)
        raise


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
        sys.exit()

    parser = argparse.ArgumentParser(description="Generate a coarse-to-fine relative DEM from a GeoTIFF using MiDaS.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input GeoTIFF file.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to the output depth map file.")
    parser.add_argument("--model_type", type=str, default="DPT_Large", choices=list(MIDAS_TRANSFORMS) + list(DA2_MODELS),
                        help="MiDaS or Depth Anything V2 model (default: DPT_Large). "
                             "DA2_Base/DA2_Large are CC-BY-NC-4.0 (non-commercial).")
    parser.add_argument("--window_size", type=int, default=None,
                        help="Tile size in pixels (default: the model's native input size, 384 for DPT).")
    parser.add_argument("--overlap", type=float, default=0.5, help="Overlap between adjacent tiles (0 to 1).")
    parser.add_argument("--sigma", type=float, default=None,
                        help="Gaussian sigma (px) splitting coarse shape from tile detail (default: tile/8).")
    parser.add_argument("--edge_tau", type=float, default=0.0,
                        help="Keep the coarse value in tiles with Canny edge density below this (0 = off).")
    parser.add_argument("--min_footprint_m", type=float, default=0.0,
                        help="Stop refining once a tile covers less than this many metres (0 = refine to full res).")
    parser.add_argument("--block", type=int, default=4096,
                        help="Processing block size in pixels per level (memory vs. overhead).")
    parser.add_argument("--anchor", type=str, default=None,
                        help="Reference DEM (e.g. Copernicus GLO-30) giving terrain and metres; the model only adds finer detail.")
    parser.add_argument("--anchor_sigma_m", type=float, default=30.0,
                        help="Scale (m) above which heights come from --anchor (default 30, GLO-30 resolution).")
    parser.add_argument("--detail_scale", type=float, default=None,
                        help="Metres per model unit for the detail; default: fitted against the anchor.")
    parser.add_argument("--detail_p99_m", type=float, default=None,
                        help="Height prior when no known height exists: scale detail so the top 1%% is this tall "
                             "(e.g. 8 for 1-3 storey houses). Used only if --detail_scale is not given.")
    parser.add_argument("--keep_relative", type=str, default=None,
                        help="Also save the relative (model-only) DEM here, for re-anchoring later.")
    parser.add_argument("--relative_input", type=str, default=None,
                        help="Skip prediction and anchor this saved relative DEM (from --keep_relative).")
    parser.add_argument("--show_output", action="store_true", help="Display the orthophoto and depth map side by side.")
    parser.add_argument("--selftest", action="store_true", help="Run the model-free fusion self-check and exit.")
    args = parser.parse_args()

    main(args)

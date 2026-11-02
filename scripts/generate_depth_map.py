import os
import cv2
import torch
import logging
import numpy as np
import rasterio
from pathlib import Path
from tqdm import tqdm
import argparse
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


def create_weight_map(window_size):
    """Hann weight map for blending overlapping patches (high at the centre)."""
    return np.outer(np.hanning(window_size), np.hanning(window_size)).astype(np.float32)


def robust_affine(pred, prior, valid):
    """
    Fit prior ~= s * pred + t on valid pixels, refit after dropping outliers (> 2.5 MAD).
    Returns (s, t), or None if the fit is unusable (too few pixels or s <= 0).
    """
    p, c = pred[valid], prior[valid]
    if p.size < 100 or np.ptp(p) == 0:
        return None
    s, t = np.polyfit(p, c, 1)
    r = c - (s * p + t)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    keep = np.abs(r) <= 2.5 * mad + 1e-12
    if keep.sum() >= 100:
        s, t = np.polyfit(p[keep], c[keep], 1)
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


def coarse_to_fine(predict, image, valid, tile, overlap=0.5, sigma=None, edge_tau=0.0, gsd=None, min_footprint_m=0.0):
    """
    Coarse-to-fine relative DEM.
    Level L: predict the whole image downsampled to ~tile px (global shape).
    Then each level 2x finer down to full resolution: tiles add detail, the
    coarser level keeps the global shape (see docs/COARSE_TO_FINE_PLAN.md).

    Args:
        predict: callable(HxWx3 array) -> HxW disparity.
        image: HxWx3 array (invalid pixels already filled).
        valid: HxW bool mask.
        gsd, min_footprint_m: skip levels whose tile covers less than min_footprint_m on the ground.
    Returns:
        HxW float32 relative DEM at full resolution.
    """
    h, w = valid.shape
    sigma = sigma or tile / 8
    L = max(0, int(np.ceil(np.log2(max(h, w) / tile))))

    def level_size(k):
        return int(np.ceil(h / 2 ** k)), int(np.ceil(w / 2 ** k))

    lh, lw = level_size(L)
    depth = predict(cv2.resize(image, (lw, lh), interpolation=cv2.INTER_AREA))
    logging.info("Level %d (%dx%d): global prediction.", L, lw, lh)

    for k in tqdm(range(L - 1, -1, -1), desc="Levels"):
        if gsd and tile * gsd * 2 ** k < min_footprint_m:
            logging.info("Level %d skipped: tile footprint below %.1f m.", k, min_footprint_m)
            break
        lh, lw = level_size(k)
        img_k = cv2.resize(image, (lw, lh), interpolation=cv2.INTER_AREA)
        valid_k = cv2.resize(valid.astype(np.uint8), (lw, lh), interpolation=cv2.INTER_NEAREST).astype(bool)
        prior = cv2.resize(depth, (lw, lh), interpolation=cv2.INTER_LINEAR)
        depth = refine_level(predict, img_k, prior, valid_k, tile, overlap, sigma, edge_tau)

    return cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def seam_ratio(err, stride, offset=0):
    """Mean |gradient| on tile-grid lines / mean |gradient| elsewhere (~1 = no seams)."""
    gy, gx = np.gradient(err)
    g = np.hypot(gx, gy)
    on = np.zeros(err.shape, bool)
    on[(np.arange(err.shape[0]) - offset) % stride == 0, :] = True
    on[:, (np.arange(err.shape[1]) - offset) % stride == 0] = True
    return g[on].mean() / max(g[~on].mean(), 1e-12)


def show_orthophoto_and_depth_map(orthophoto, depth_map):
    """
    Display the orthophoto and depth map side by side using matplotlib.

    Args:
        orthophoto (numpy.ndarray): The input orthophoto image.
        depth_map (numpy.ndarray): The depth map to display.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))

    # Orthophoto
    axes[0].imshow(orthophoto / 255.0)  # Normalize for display
    axes[0].set_title("Orthophoto")
    axes[0].axis("off")

    # Depth map
    im = axes[1].imshow(depth_map, cmap="viridis")
    axes[1].set_title("Depth Map")
    axes[1].axis("off")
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
    rng = np.random.default_rng(0)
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
        th, tw = g.shape
        ty, tx = np.mgrid[0:th, 0:tw] / tile
        tilt = rng.normal(0, 0.5) * tx + rng.normal(0, 0.5) * ty
        return rng.uniform(0.2, 5) * g + rng.normal(0, 3) + tilt + rng.normal(0, 0.01, g.shape)

    image = np.repeat(gt[..., None], 3, axis=2)
    valid = np.ones_like(gt, bool)
    out = coarse_to_fine(fake_predict, image, valid, tile, overlap=0.5)

    s, t = np.polyfit(out.ravel(), gt.ravel(), 1)
    err = s * out + t - gt
    rmse = float(np.sqrt((err ** 2).mean()))
    seams = seam_ratio(err, tile // 2, offset=tile // 2)
    print(f"selftest: rmse={rmse:.4f} (gt range {np.ptp(gt):.2f}), seam_ratio={seams:.3f}, model calls={calls['n']}")
    assert rmse < 0.2 * 0.3, rmse  # 20% of bump height
    assert seams < 1.2, seams
    print("selftest passed")


def main(args):
    """
    Read the GeoTIFF, build the coarse-to-fine relative DEM, write it as float32 GeoTIFF.
    """
    log_file = f"{Path(__file__).stem}.log"
    setup_logger(log_file)

    model, transform, device, native_tile = load_midas_model(args.model_type)
    tile = args.window_size or native_tile

    def predict(img):
        return predict_depth(model, transform, device, img)

    try:
        with rasterio.open(args.input_file) as src:
            log_tiff_info(src)

            profile = src.profile
            profile.pop("photometric", None)
            profile.update(driver="GTiff", dtype=rasterio.float32, count=1, compress="lzw", nodata=-9999)

            os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
            input_image = np.transpose(src.read([1, 2, 3]), (1, 2, 0))  # Read and format RGB channels
            valid = src.dataset_mask() > 0
            if valid.any() and not valid.all():  # fill nodata with mean colour so borders don't look like cliffs
                input_image[~valid] = input_image[valid].mean(axis=0).astype(input_image.dtype)
            gsd = abs(src.res[0]) if src.crs and src.crs.is_projected else None

            logging.info("Input file %s read successfully.", args.input_file)

            depth_map = coarse_to_fine(
                predict, input_image, valid, tile, args.overlap, args.sigma,
                args.edge_tau, gsd, args.min_footprint_m,
            )
            depth_map[~valid] = -9999

            if args.show_output:
                show_orthophoto_and_depth_map(input_image, np.where(valid, depth_map, np.nan))

            with rasterio.open(args.output_file, "w", **profile) as dst:
                dst.write(depth_map, 1)
            logging.info("Depth map saved successfully to %s.", args.output_file)
            print(f"Depth map processing complete. File exported to: {args.output_file}")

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
    parser.add_argument("--model_type", type=str, default="DPT_Large", choices=list(MIDAS_TRANSFORMS),
                        help="MiDaS model type (default: DPT_Large).")
    parser.add_argument("--window_size", type=int, default=None,
                        help="Tile size in pixels (default: the model's native input size, 384 for DPT).")
    parser.add_argument("--overlap", type=float, default=0.5, help="Overlap between adjacent tiles (0 to 1).")
    parser.add_argument("--sigma", type=float, default=None,
                        help="Gaussian sigma (px) splitting coarse shape from tile detail (default: tile/8).")
    parser.add_argument("--edge_tau", type=float, default=0.0,
                        help="Keep the coarse value in tiles with Canny edge density below this (0 = off).")
    parser.add_argument("--min_footprint_m", type=float, default=0.0,
                        help="Stop refining once a tile covers less than this many metres (0 = refine to full res).")
    parser.add_argument("--show_output", action="store_true", help="Display the orthophoto and depth map side by side.")
    parser.add_argument("--selftest", action="store_true", help="Run the model-free fusion self-check and exit.")
    args = parser.parse_args()

    main(args)

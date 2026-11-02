# Coarse-to-Fine Relative DEM — Plan, Spec, Tasks

Status: Phase A done (2026-11-02); Phase B/C not started.

## Problem
`scripts/generate_depth_map.py` normalises every patch to 0–1 on its own (`predict_depth`, line 88),
so the output only has local relative depth: no shared scale/offset between tiles, no global slope.
Baseline test (3072² crop of `4154_orthophoto.tif`, DPT_Large, 17 s on RTX 4070 Ti) confirms this,
and shows two more bugs:
- edge tiles that don't fit are skipped (line 130) → 7.3% of the output stays 0 (right/bottom strip);
- `torch.hub.load` without `trust_repo=True` crashes with `EOFError` when there is no TTY.

Also: `dpt_transform` resizes every input to 384 px, so the 512 px window throws away detail,
and `environment.yml` is gitignored, so README setup step 2 cannot work.

## Idea
Predict the whole orthophoto once at coarse resolution (global shape), then go 2× finer per level,
predicting tiles and keeping only the detail each tile adds, down to full resolution.
This is the "double estimation + patch merging" approach of Boosting Monocular Depth [1],
applied level by level as in Laplacian-pyramid fusion [4], on a geospatial COG pyramid.

## Spec

### Inputs / outputs
- Input: RGB(+alpha) GeoTIFF, ideally a COG with overviews (EPFL orthos have 2× overviews to ~265 px).
- Output: single-band float32 tiled COG, `nodata=-9999`, same CRS, `deflate` + `predictor=3`.
  Values are relative elevation (up to one global scale+offset) unless `--anchor` is given (then metres).
- Optional per-level GeoTIFFs kept as debug/overviews.

### Algorithm (per level)
```
T = model input size (384 DPT_Large; 518 Depth Anything V2)
L = ceil(log2(max(H, W) / T))
D = predict(read_level(L))                       # level L: whole image ~T px, global shape
if anchor: D = fit_affine(D, anchor_on_grid, ground_mask)   # TanDepth-style [10]
for k = L-1 .. 0:                                # each level 2x finer, k=0 = full res
    C = upsample(D, level k size)                # coarse estimate (prior)
    for each T x T tile, stride T/2, reflect-padded, block-wise:
        if valid_frac < 0.2 or edge_density < tau or tile_footprint_m < min_footprint_m:
            f = C[tile]                          # nothing to add here
        else:
            p = predict(tile)                    # raw disparity, NO per-tile normalisation
            s, t = robust_affine(p, C[tile])     # lstsq, drop |res| > 2.5*MAD, refit, s > 0
            p = s*p + t
            f = merge(C[tile], p)                # see "Merge" below
        accumulate f * hann
    D = acc / wsum
```

### Merge (detail transfer)
- Default (v1): band split `blur(C, σ) + (p − blur(p, σ))`, σ ≈ T/8 (`--sigma`). One `cv2.GaussianBlur`.
  Discards each tile's own (wrong) tilt/bowl, keeps its detail.
- Upgrade if seams/halos remain: gradient-domain (Poisson) composition of p's gradients onto C [2][5].
- Not doing: learned merge networks (Boosting pix2pix [1], PatchFusion [3], PatchRefiner [6]) — need training.

### Geospatial details
- Levels = COG overviews. Read with `src.read(window=..., out_shape=..., resampling=average)`;
  GDAL serves overviews automatically. Never load the full raster.
- `transform_k = src.transform * Affine.scale(W/W_k, H/H_k)`; GSD_k = GSD·2^k.
- Alpha / `read_masks` → invalid pixels filled with tile mean colour before inference (no fake cliffs
  at black borders), written as nodata.
- Process each level in 4096² blocks with a `T` halo; read prior block from previous level file.
  Peak RAM ≈ 200 MB regardless of input size.

### Model
- v1: MiDaS DPT_Large (current). Align in disparity space.
- Try next: Depth Anything V2-Large — shown to transfer well to aerial height estimation [7]; also disparity,
  so the design is unchanged. Caveat: weak in relative mode on some drone benchmarks [11] — validate.
- Metric models (DA-V2 metric, Depth Pro) don't fit: orthophotos have no camera intrinsics.

### Scale / absolute height (optional `--anchor`)
Output is relative up to one global affine; only external data fixes it [8].
`--anchor dem.tif` (Copernicus GLO-30, LiDAR DTM, or ODM DSM): reproject to the level-L grid, fit
scale+offset on ground pixels only (TanDepth [10]). GLO-30 is ~23×15 px over 4154 → offset + slope only.
Alternative when raw drone images exist: scale from aerial-triangulation tie points [9].

### Validation
`--validate_dsm`: reproject reference DSM to output grid, mask nodata, report per level:
RMSE/MAE after best affine fit, NMAD, Pearson/Spearman, slope RMSE. Also a seam ratio
(mean gradient on tile borders / inside tiles; target < 1.2).
No reference DSM overlaps 4154 yet (`/projects/geo/DVS/dsm` is EPSG:32645, ~3° east).

### CLI (additions)
`--levels` (auto), `--tile` (=T), `--overlap 0.5`, `--sigma`, `--min_footprint_m 15`,
`--anchor`, `--validate_dsm`, `--selftest`. Drop `--show_output` for full-size runs (loads all into RAM).

## Tasks

### Phase A — core algorithm (in memory, crops only)
- [x] A1 `predict_depth`: return raw disparity; `trust_repo=True` in `load_midas_model`.
- [x] A2 Reflect-pad edges instead of skipping partial tiles.
- [x] A3 Level loop + `robust_affine` + band-split merge + Hann blend; tile = model input size.
- [x] A4 Stop rules: valid fraction, edge density, `--min_footprint_m`.
- [x] A5 `--selftest`: synthetic hill + bumps, fake model adding random per-tile scale/offset/tilt;
      assert RMSE after global affine < tol and seam ratio < 1.2.
- [x] A6 Compare vs. current output on `data/orthophoto/crop3k.tif` (visual + seam ratio).

Phase A results (`crop3k.tif`, DPT_Large, RTX 4070 Ti, 30 s vs 17 s before):
- Selftest: RMSE 0.037 (bumps 0.3, range 5.3), seam ratio 1.06. It fails as expected without the
  affine fit (RMSE 0.26) and without the band split (RMSE 0.065).
- Real crop: no uncovered pixels (old: 7.3%); seam ratio 1.03 (old: 7.6); the global hillside slope
  now shows. Fine terrace edges are softer than the old output.
- Tiles whose fit is rejected (s <= 0) keep the coarse value: 69 of 289 at full res, 9 of 81 at the level before.
  These are probably flat or featureless; check them in Phase C.
- `--edge_tau` and `--min_footprint_m` are implemented but default to off until validation (C1) can calibrate them.

### Phase B — large rasters
- [ ] B1 Windowed overview reads + alpha mask handling.
- [ ] B2 Block-wise processing per level with halo; tiled float32 GeoTIFF per level.
- [ ] B3 Final COG output with nodata; run on full `4154_orthophoto.tif` (34017×22902).

### Phase C — accuracy
- [ ] C1 `--validate_dsm` metrics (needs an ortho overlapping a reference DSM, or an ODM DSM for 4154).
- [ ] C2 `--anchor` with ground-only affine fit.
- [ ] C3 Depth Anything V2 backend; compare with MiDaS on C1 metrics.
- [ ] C4 If seams/halos persist: gradient-domain merge [2][5].

### Housekeeping
- [ ] Commit an `environment.yml` (remove it from `.gitignore`) or a `requirements.txt`; update README.
- [ ] Write the log to `logs/`, not the current working directory.

## References
1. Miangoleh et al., *Boosting Monocular Depth Estimation Models to High-Resolution via Content-Adaptive Multi-Resolution Merging*, CVPR 2021. arXiv 2105.14021. Code: github.com/compphoto/BoostYourOwnDepth
2. Dai et al., *Multi-resolution Monocular Depth Map Fusion by Self-supervised Gradient-based Composition*, 2022. github.com/yuinsky/gradient-based-depth-map-fusion
3. Li et al., *PatchFusion: An End-to-End Tile-Based Framework for High-Resolution Monocular Metric Depth Estimation*, CVPR 2024. arXiv 2312.02284
4. Zhang et al., *Promoting Monocular Depth Estimation by Multi-Scale Residual Laplacian Pyramid Fusion*, IEEE SPL 2023
5. Rey-Area et al., *360MonoDepth: High-Resolution 360° Monocular Depth Estimation*, CVPR 2022
6. Li et al., *PatchRefiner* (arXiv 2406.06679) and *PatchRefiner V2* (arXiv 2501.01121)
7. Tsukanov et al., *Height Estimation from Single Remote Sensing Images via Transfer Learning from Monocular Depth Estimation Models*, 2025
8. Jiang et al., *RDAH-Net: Bridging Relative Depth and Absolute Height for Monocular Height Estimation in Remote Sensing*, Remote Sensing 2026
9. Zhong et al., *A Novel Solution for Drone Photogrammetry with Low-overlap Aerial Images using Monocular Depth Estimation*, arXiv 2503.04513
10. *TanDepth*: relative depth + global DEM scale recovery for aerial scenes, arXiv 2409.05142
11. *OrthoTrack* / MovingDrone benchmark, arXiv 2606.25245 (preprint)
12. Also to read: *One Look is Enough: Seamless Patchwise Refinement for Zero-Shot Monocular Depth Estimation on High-Resolution Images*, arXiv 2503.22351

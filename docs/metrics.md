# Metrics

Every metric below is written under a structured key built with
[euler-metric-naming](https://github.com/d-rothen/euler-metric-naming). The keys
in this page are the paths inside `eval.json`; see
[Results & output](output.md) for the surrounding envelope.

## Reducers

Depth-like metrics are reported under three reducers, because they answer
different questions:

| Reducer | How it aggregates | Reads as |
|---|---|---|
| `image_mean` | Per-image value, averaged over the dataset | Every image counts equally |
| `image_median` | Per-image value, median over the dataset | Robust to a few catastrophic frames |
| `pixel_pool` | All valid pixels pooled, reduced once | Every valid pixel counts equally |

A dataset with a few very large or very dense images will separate
`pixel_pool` from `image_mean`; a dataset with a handful of failures will
separate `image_mean` from `image_median`.

## Optional error distributions

`--distributions` adds RMSE error-magnitude histograms for depth and sparse
depth (`rmse.distribution`), and dense/sparse point maps (`rmse3d.distribution`).
They appear under `{namespace}.{space}.distributions.pixel_pool` for datasets
and `{namespace}.{space}.distributions` for individual files, with shared
axes and bin definitions in the metric-set metadata. Existing scalar metrics
keep their paths and values. See [Error distributions](distributions.md) for
the exact counting rules, settings and JSON examples.

## Depth

| Metric | Key | Description |
|---|---|---|
| PSNR | `depth.image_quality.psnr` | Peak Signal-to-Noise Ratio (dB), max depth as dynamic range |
| SSIM | `depth.image_quality.ssim` | Structural Similarity Index |
| LPIPS | `depth.image_quality.lpips` | Learned Perceptual Image Patch Similarity |
| FID | `depth.image_quality.fid` | Fréchet Inception Distance (dataset-level) |
| KID | `depth.image_quality.kid_mean`, `kid_std` | Kernel Inception Distance |
| Standard | `depth.standard.{image_mean,image_median,pixel_pool}.*` | `absrel`, `sqrel`, `mae`, `rmse`, `rmse_log`, `log10`, `silog`, `delta1-3` |
| AbsRel / RMSE / SILog | `depth.depth_metrics.*` | Median/p90 (SILog also mean) error statistics |
| Normal consistency | `depth.geometric_metrics.normal_consistency` | Surface-normal angular error (deg) + % below 11.25°/22.5°/30° |
| Depth edge F1 | `depth.geometric_metrics.depth_edge_f1` | Edge precision/recall/F1 for depth discontinuities |

The `standard` block is the conventional monocular-depth metric set — the one
most papers report — and `delta1-3` are the `δ < 1.25ⁿ` accuracy thresholds.

### Surface normals and calibration

Normal consistency unprojects both depth maps into 3D with the camera
intrinsics and takes normals as the cross product of central-difference
tangents — the same estimator the [points-3d](#points-3d) metrics use. Radial
and planar depth are both handled exactly, and intrinsics are rescaled when GT
is resized onto the prediction plane.

Configure `gt.calibration` (or `gt.intrinsics`) to get true camera-frame
normals. Without it a pinhole camera is assumed — principal point at the image
centre, `fx = fy = width` (≈ 53° horizontal field of view). Both sides of the
comparison use the same camera either way, so the metric stays well posed, but
the absolute angles then describe an assumed geometry rather than the real one.
Each result records which happened: the per-image metadata carries
`intrinsics_source` (`sample` or `assumed`) alongside the intrinsics used.

Because normals come from real geometry, the metric is **invariant to a global
depth scale** — a prediction that is uniformly `1.05 ×` GT scores 0°, since
scaling a surface does not rotate it. Scale error is already measured by
`absrel` and `silog`; normal consistency isolates *shape*. The flip side is
that it is genuinely sensitive to per-pixel depth noise, which tilts the local
surface: a few percent of pixel-level jitter is enough to push mean angles past
the 45° sanity threshold.

> **Changed in 2.25.0.** Normals were previously estimated from image-space
> depth gradients, which ignored the perspective divide — a receding ground
> plane read as nearly fronto-parallel and the focal length was unused. Values
> are not comparable with earlier releases.

### Sky segmentation

`--sky-iou` scores how well each prediction's sky matches the GT segmentation
sky. It is opt-in and read-only: no depth value, mask or alignment fit changes,
so every other key keeps its value. It requires `gt.segmentation` (or its alias
`gt.semantic_segmentation`); the sky label comes from that dataset head's
`skyclass`, as for `--mask-sky`.

There are two variants. They answer different questions, so they are reported
under separate keys and never merged:

| Variant | Predicted sky `P` | Computed when |
|---|---|---|
| `explicit` | The prediction's `datasets[].sky_mask` (True = sky) | The prediction has a `sky_mask` |
| `implicit` | `depth >= --sky-depth` | `--sky-depth` is set and the prediction is metric |

The implicit test reads the prediction after planar-to-radial conversion and
before calibration and capping. `+inf` counts as sky; NaN and values `<= 0` do
not. It is not computed for `relative_depth`, `affine_depth` or predictions
detected as normalized, since their values are not in meters. When both sources
exist, both variants are reported side by side; neither replaces the other. A
dataset with neither prints a warning and writes no sky keys.

| Metric | Key |
|---|---|
| Sky IoU / precision / recall | `depth.eval.sky_segmentation.{explicit,implicit}.{pixel_pool,image_mean,image_median}.{iou,precision,recall}` |
| Per file | `depth.eval.sky_segmentation.{explicit,implicit}.{iou,precision,recall}` |

Dense and sparse-GT depth runs (`depth.dense`, `depth.sparse`) write the same keys; the task tells them apart.

`sky_segmentation` sits beside `native` and `metric`, not under them, because
the IoU does not depend on the evaluated depth space. Sparse-depth runs score
the dense prediction grid against the GT segmentation exactly like dense runs;
the sparse GT depth plays no part. Provenance, including the threshold and the
GT and predicted sky fractions, is recorded under
[`meta.sky_segmentation`](output.md#sky-segmentation-provenance).

If the GT segmentation lacks frames and `--mask-sky` is off, it is not loaded
and no sky IoU is computed, so that the depth pairs stay the same; see
[GT segmentation](configuration.md#gt-segmentation).

**Definitions.** GT sky `G` is the segmentation of the sample's own frame,
resized to the prediction grid with the same rule as GT depth (crop for the
VAE multiple-of-8 pattern, nearest neighbour otherwise). An explicit mask is
resized the same way. The domain `D` is the full prediction grid. Per sample:

```text
I = |P ∩ G ∩ D|   U = |(P ∪ G) ∩ D|   T_p = |P ∩ D|   T_g = |G ∩ D|
iou = I / U       precision = I / T_p   recall = I / T_g
```

Each value is undefined when its denominator is 0. `image_mean` and
`image_median` reduce the defined per-image values. `pixel_pool` is
`ΣI / ΣU`, `ΣI / ΣT_p` and `ΣI / ΣT_g` over all samples, so a sample with an
undefined IoU (no sky in `P` or `G`) is left out of the image reducers but
still adds its zero counts to the pooled sums. Undefined dataset values are
omitted from `eval.json`.

**Interpreting the numbers.**

- **Explicit IoU** measures agreement between a dedicated sky prediction and GT
  sky. It does not depend on depth quality.
- **Implicit IoU** measures whether the depth output reaches `--sky-depth` on
  GT sky pixels. It does not measure whether the regressor recognizes sky. A
  regressor that outputs about 95 m over the sky, as UniDepth V2 does in fog,
  never reaches a 250 m cap; its implicit IoU is close to zero by construction,
  even if it places the sky correctly relative to everything else. The same
  model at `--sky-depth 80` can score high. Implicit IoU therefore depends on
  both the model's saturation behaviour and the cap.

Consequences:

- Never present implicit and explicit IoU as the same quantity, and always
  state the threshold with an implicit value (`meta.sky_segmentation.threshold_m`).
- Do not choose `--sky-depth` on the benchmark to maximize implicit IoU. That
  is the same leakage as choosing the fill constant on the test set. Fix the
  threshold beforehand, or report several runs at fixed thresholds.
- Pooled IoU weights images by their sky area, so a few large-sky images can
  dominate it. `image_median` shows typical behaviour.
- Precision and recall separate the two failure modes. Low recall with high
  precision usually means the regressor does not saturate at the cap.

## Sparse depth

With a sparse pointcloud GT, only metrics that stay meaningful at isolated
projected points are reported; dense image-quality and geometric metrics are
skipped. Results serialize under the `depth.eval` root, task `depth.sparse`
(before 3.4: `sparsedepth.eval`):

| Metric | Key |
|---|---|
| Standard | `depth.eval.{native,metric}.standard.{image_mean,image_median,pixel_pool}.*` |
| AbsRel / RMSE / SILog | `depth.eval.{native,metric}.depth_metrics.*` |
| Sky segmentation (`--sky-iou`) | `depth.eval.sky_segmentation.*` ([details](#sky-segmentation)) |

## RGB

| Metric | Key | Description |
|---|---|---|
| PSNR | `rgb.image_quality.psnr` | Peak Signal-to-Noise Ratio (dB) |
| SSIM | `rgb.image_quality.ssim` | Structural Similarity Index |
| SCE | `rgb.image_quality.sce` | Structural Chromatic Error |
| LPIPS | `rgb.image_quality.lpips` | Learned Perceptual Image Patch Similarity |
| FID | `rgb.image_quality.fid` | Fréchet Inception Distance (dataset-level) |
| Edge F1 | `rgb.edge_f1` | Edge preservation precision/recall/F1 |
| Tail errors | `rgb.tail_errors` | 95th / 99th percentile per-pixel errors |
| High-frequency energy | `rgb.high_frequency` | HF energy preservation ratio and relative difference |
| Depth-binned photometric | `rgb.depth_binned_photometric` | MAE/MSE in near/mid/far depth bins (needs GT depth) |

### Dehazing domain

Enable this additive metric set with `--domain dehazing`. The regular RGB
metrics above remain enabled.

| Metric | Key | Description |
|---|---|---|
| NIQE | `rgb.eval.dehazing.niqe` | Natural Image Quality Evaluator; distance from pristine natural-scene statistics (lower is better) |
| FADE | `rgb.eval.dehazing.fade` | Fog Aware Density Evaluator; perceptual fog density from foggy/fog-free natural-scene models (lower is better) |
| MUSIQ | `rgb.eval.dehazing.musiq` | Multi-scale image quality transformer with KonIQ-10k weights; predicted perceptual quality, roughly 0–100 (higher is better) |
| CLIP-IQA | `rgb.eval.dehazing.clipiqa` | CLIP ResNet-50 agreement with "good"/"bad", "sharp"/"blurry" and similar quality prompts, in [0, 1] (higher is better) |

All four metrics are no-reference: each value is computed from the predicted
image alone, included in `per_file_metrics`, and the dataset value is the
arithmetic mean of its valid per-image values. NIQE keeps the reference model's
96×96 block size and therefore reports no value for images smaller than 96×96.
FADE crops the bottom and right edges to its 8×8 patch grid and requires at
least 16×16 pixels. MUSIQ and CLIP-IQA score each image at its native
resolution. None of the metrics applies sky mask fills, which would create
artificial edges and alter the statistics being scored.

With [`gt.input_rgb`](configuration.md#rgb-references) configured, the domain
also scores each restored image against the hazy input it was computed from:

| Metric | Key | Description |
|---|---|---|
| Hautière e | `rgb.eval.dehazing.hautiere_e` | Rate of new visible edges, `(n_r − n_o) / n_o` (higher is better; no value when the input has no visible edge) |
| Hautière r̄ | `rgb.eval.dehazing.hautiere_r` | Geometric mean of the gradient-magnitude ratios restored / input at the restored image's visible edges (higher is better; 1 is no change) |
| Hautière σ | `rgb.eval.dehazing.hautiere_sigma` | Percentage of pixels that are black or white after restoration but were not before (lower is better) |

These are the descriptors of Hautière, Tarel, Aubert and Dumont, ["Blind
contrast enhancement assessment by gradient ratioing at visible
edges"](https://www.ias-iss.org/ojs/IAS/article/view/834/737), Image Analysis &
Stereology 27 (2008). Visible edges follow the implementation that paper
refers to (Hautière, Aubert and Jourlin, Traitement du Signal 23, 2006):
Köhler's threshold selection in sliding windows that advance by half a window,
on the couples of the half 4-neighbourhood, with Weber contrast; a window whose
best border has contrast above 5 % marks that border's pixels. The papers leave
some details open, and this implementation fixes them as follows:

- 7 × 7 windows (the papers name 7 × 7 or 9 × 9) advancing 3 pixels, plus
  windows flush with the right and bottom borders;
- both pixels of a border couple are visible-edge pixels;
- the gradient is the Sobel magnitude, and r̄ averages over the restored
  image's visible-edge pixels where both gradients are non-zero;
- images are rounded to 8 bits and converted to grey with MATLAB's `rgb2gray`
  weights, as for NIQE; black and white are grey 0 and 255.

Values are comparable between euler-eval evaluations; other implementations of
these descriptors make different choices, so published numbers may not match.
The prediction and its input must be on one pixel grid. When their sizes
differ, the prediction is placed on its input as on the GT: a crop is compared
with exactly the input pixels it covers, and a resize upscales the smaller one
bilinearly onto the other's grid (`protocol.parameters["rgb.input.alignment"]`
records which; see [RGB references](configuration.md#rgb-references)).
Upscaling a crop instead would shift its content against the input by up to
the size difference, and these descriptors compare edges pixel by pixel: an
unchanged image cropped to a multiple of 8 then scores r̄ well above 1. Scoring the
input itself as a prediction gives e = 0, r̄ = 1, σ = 0, a useful check of a
configuration. e and r̄ reward any contrast gain, including amplified noise
and halos, and σ only partly counters that: read them next to FADE and NIQE,
not alone.

The descriptors run in torch on `--device`. Köhler's per-window contrast
curves are accumulated in exact integer arithmetic, so CPU and CUDA give
identical values.

MUSIQ and CLIP-IQA are the `musiq` and `clipiqa` metrics of
[pyiqa](https://github.com/chaofengc/IQA-PyTorch), an optional dependency
installed with `pip install "euler-eval[dehazing]"`; `--domain dehazing` stops
with that instruction before any work when pyiqa is missing. pyiqa is licensed
for non-commercial use only (PolyForm Noncommercial 1.0.0), unlike euler-eval
itself. Their networks run on `--device`, are loaded once per RGB evaluation,
and download their weights on first use into the torch hub cache (`TORCH_HOME`);
`euler-eval.init` pre-fetches them for offline machines. The installed pyiqa
version is recorded as `meta.eval_params.metric_set_packages`.

The pristine NIQE parameters and foggy/fog-free FADE parameters are bundled
from the official LIVE software releases for deterministic offline evaluation;
their provenance and terms are recorded in
[`THIRD_PARTY_NOTICES.md`](../euler_eval/THIRD_PARTY_NOTICES.md).

## Rays

| Metric | Key | Description |
|---|---|---|
| ρ_A | `rays.rho_a.mean`, `rho_a.median` | AUC of the angular-accuracy curve, integrated to a FoV-dependent threshold (S.FoV 15°, L.FoV 20°, Pano 30°) |
| Angular error | `rays.angular_error.mean_angle`, `median_angle` | Per-pixel angular error (deg) |
| Thresholds | `rays.angular_error.percent_below_*` | % of pixels below 5°/10°/15°/20°/30° |

## Points-3D

For models that predict a per-pixel 3D point map — and, implicitly, their own
camera. Keyed as `points3d.eval.{native,metric}.{category}…`, with a `points_3d`
canonical alias.

| Category | Key (per space) | Description |
|---|---|---|
| Euclidean 3D agreement | `point_error.{image_mean,image_median,pixel_pool}.*` | 3D EPE `mae3d`/`rmse3d`/`median3d`/`p90`/`p95`, relative error, δ-accuracy `acc_<τ>` / `acc_rel_<τ>` |
| Error decomposition | `error_decomposition.{radial_*,lateral_*,lateral_fraction}` + `angular_error.*` + `rho_a.*` | Radial (≈ depth) vs lateral (≈ camera-model) split; `lateral_fraction ∈ [0,1]` attributes blame |
| Geometric | `geometric.normal_consistency.*`, `geometric.point_edge_f1.*` | True-3D surface normals and 3D discontinuity F1 |
| Cloud distance | `cloud_distance.chamfer.*`, `cloud_distance.fscore.tau_<τ>.*`, `cloud_distance.f_a` | Correspondence-free Chamfer, F-score at fixed thresholds, and F-score AUC |

The error decomposition is the reason to evaluate point maps rather than depth
alone: it separates error *along* the viewing ray (a depth mistake) from error
*across* it (a camera-model mistake), and `lateral_fraction` says which of the
two dominates.

## Sparse points-3D

With a sparse pointcloud GT, only the categories that stay meaningful are
emitted — dense-neighbourhood `geometric` metrics are skipped — and
`cloud_distance` reports only the directed `gt→pred` side
(completeness/recall), since a correct dense prediction legitimately contains
many points far from any sparse GT return. Results serialize under
`points3d.eval.{native,metric}`. They are computed only for an explicit
`datasets[].points_3d` prediction (task `points3d.sparse`); a depth prediction
against the same sparse GT produces only its own `depth.eval` metric set (task
`depth.sparse`). With `gt.sparse_depth`, a point map is never also scored as
`points3d.dense`.

## Benchmark bins

When `--benchmark-depth-range` is set, depth and RGB metrics are additionally
computed per depth bin under a `bin` axis (`all`, `near`, `mid`, `far`). See
[Benchmark depth bins](alignment.md#benchmark-depth-bins).

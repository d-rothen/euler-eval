# CLI reference

```bash
euler-eval <config> [options]
```

The config is the only positional argument — a JSON file describing the ground
truth and the prediction datasets to score against it, documented in
[Configuration](configuration.md). Invalid JSON or a config that fails
validation exits with status `1` before any dataset is opened.

## Options

| Flag | Type | Default | Description |
|---|---|---|---|
| `--device` | `{auto,cuda,cpu}` | `auto` | Compute device (`auto` prefers CUDA when available) |
| `--batch-size` | `int` | `16` | Batch size for metrics that support batching |
| `--num-workers` | `int` | `4` | Number of data-loading workers |
| `--verbose`, `-v` | flag | off | Enable verbose output |
| `--domain` | registered domains (`dehazing`, plus [installed ones](#installing-a-domain-from-your-own-package)) | none | Add a domain-specific metric set to the core metrics; repeatable. `dehazing` requires the `[dehazing]` extra |
| `--skip-depth` | flag | off | Skip depth evaluation |
| `--skip-rgb` | flag | off | Skip RGB evaluation |
| `--skip-rays` | flag | off | Skip rays (spherical direction map) evaluation |
| `--skip-points-3d` | flag | off | Skip points_3d (per-pixel 3D point map) evaluation |
| `--mask-sky` | flag | off | Mask sky regions from metrics using GT segmentation |
| `--missing-segmentation` | `{drop,unmasked}` | `drop` | Frames without their own GT segmentation: `drop` leaves them out; `unmasked` evaluates them without GT sky masking and leaves them out of the sky IoU ([details](configuration.md#gt-segmentation)) |
| `--mask-sky-prediction` | flag | off | Exclude pixels in a prediction's `datasets[].sky_mask` from dense and sparse depth metrics and the alignment fit; predictions without a `sky_mask` are scored in full ([details](configuration.md#masking-predicted-sky)) |
| `--sky-depth` | `float` | none | Cap GT and predicted depths in meters and fill predicted `sky_mask` pixels with this value; must be finite and positive |
| `--sky-iou` | flag | off | Score predicted sky against GT segmentation sky: IoU, precision and recall for the `explicit` (`datasets[].sky_mask`) and `implicit` (`depth >= --sky-depth`, metric predictions only) variants. Requires `gt.segmentation`; depth metrics are unchanged ([details](metrics.md#sky-segmentation)) |
| `--no-sanity-check` | flag | off | Disable sanity checking of metric configurations |
| `--metrics-config` | `str` | auto-detect | Path to `metrics_config.json` for sanity checking |
| `--depth-alignment` | `{none,auto_affine,affine}` | `auto_affine` | Depth calibration mode ([details](alignment.md#depth-alignment)) |
| `--points-3d-alignment` | `{none,scale,similarity,auto}` | `auto` | points_3d gauge alignment ([details](alignment.md#points-3d-gauge-alignment)) |
| `--spatial-alignment` | `{auto,crop,resize}` | `auto` | Whether predictions at another resolution than the GT (or `gt.input_rgb`) were cropped or resized; `auto` follows a prediction's recorded `source_grid` and guesses only without one; a `datasets[]` entry's `spatial_alignment` overrides it ([details](alignment.md#resolution-alignment)) |
| `--rgb-fid-backend` | `{builtin,clean-fid}` | `builtin` | RGB FID backend; `clean-fid` requires the `[fid]` extra |
| `--benchmark-depth-range` | `float float` | none | Depth range `[MIN, MAX]` (m) for near/mid/far benchmark bins ([details](alignment.md#benchmark-depth-bins)) |
| `--distributions` | flag | off | Enable per-sample and pixel-pool RMSE error histograms for depth and point maps ([details](distributions.md)) |
| `--no-distributions` | flag | off | Disable histograms, overriding config settings |
| `--distribution-bins` | `int` | `50` | Total histogram bins, including tails; minimum 3 |
| `--distribution-scale` | `{log,linear}` | `log` | Spacing of finite histogram bins |
| `--distribution-range` | `float float` | `0.001 100` | Finite error range `[MIN, MAX)` in evaluated space units; zero/small-error and overflow bins retain the tails |
| `--eval-name` | `str` | `eval` | Name this evaluation: results are written as `<name>.json` in each prediction dataset's `.eval/` folder, so differently named runs sit side by side; a dataset's `output_file` still wins ([details](output.md#where-results-land)) |
| `--experiment` | `str` | all | Run only this experiment from the config's [`experiments`](configuration.md#experiments-section-optional) section; repeatable |
| `--split` | `str` | all matched | Run only this split of the config's [`splits`](configuration.md#splits-section-optional) sweep; repeatable |

Histogram settings can also be specified in the config's `distributions`
section. A bin, scale or range flag enables histograms and overrides that
config field; `--no-distributions` disables them regardless.

For depth, `--benchmark-depth-range` also restricts the default dataset/per-file
histograms to the benchmark's inclusive GT range. `--sky-depth` caps GT and
predictions before this selection and error computation. See the
[population rules](distributions.md#benchmark-depth-range-and-sky-depth).

## Examples

```bash
# Default settings (auto-selects CUDA when available)
euler-eval config.json --batch-size 32

# Sky masking (requires gt.segmentation)
euler-eval config.json --mask-sky -v

# Keep frames that have no GT segmentation, evaluated without sky masking
euler-eval config.json --mask-sky --missing-segmentation unmasked

# Exclude each prediction's own sky (datasets[].sky_mask) from depth metrics
euler-eval config.json --mask-sky-prediction

# Cap depth at 100 m and fill predicted sky at 100 m (optional datasets[].sky_mask)
euler-eval config.json --sky-depth 100

# Sky IoU: explicit from datasets[].sky_mask, implicit at depth >= 100 m
# (requires gt.segmentation; the threshold is also the depth cap)
euler-eval config.json --sky-iou --sky-depth 100

# Only depth evaluation
euler-eval config.json --skip-rgb --skip-rays --skip-points-3d

# Keep a sky-masked run beside the default results: .eval/[<scope>/]no_sky.json
euler-eval config.json --mask-sky --eval-name no_sky

# Run every experiment in the config's "experiments" section, or just one
euler-eval config.json --device cuda --batch-size 32
euler-eval config.json --experiment no_sky

# Evaluate every split the config's "splits" sweep matches, or just one
euler-eval config.json
euler-eval config.json --split fog25

# Force affine scale+shift alignment on all depth predictions
euler-eval config.json --depth-alignment affine

# Use clean-fid for RGB FID
euler-eval config.json --rgb-fid-backend clean-fid

# Keep all core metrics and add no-reference dehazing metrics
# (NIQE, FADE, MUSIQ, CLIP-IQA; needs `pip install "euler-eval[dehazing]"`)
euler-eval config.json --domain dehazing

# Benchmark depth/RGB metrics within a depth range (near/mid/far bins)
euler-eval config.json --benchmark-depth-range 0.01 80.0

# Per-image and pooled RMSE error histograms with shared logarithmic bins
euler-eval config.json --distributions --distribution-bins 64

# Dense depth against sparse pointcloud GT (pointwise sparse-depth metrics)
euler-eval example_sparse_depth_config.json --skip-rgb --skip-rays

# Per-pixel 3D point maps (predict-your-own-camera models)
euler-eval example_points_3d_config.json --skip-depth --skip-rgb --skip-rays

# Align relative point maps to GT with a similarity (Umeyama) gauge
euler-eval example_points_3d_config.json --points-3d-alignment similarity
```

## Metric domains

The default metric set is named `core` and is always enabled. `--domain` adds
metrics suited to a particular evaluation domain without removing or changing
the core results. The flag is repeatable so future domains can be composed in a
single run.

`--domain dehazing` adds NIQE, FADE, MUSIQ and CLIP-IQA under
`rgb.eval.dehazing`. All four are no-reference metrics: they score each
predicted RGB image, do not use the paired GT image, and are averaged across
valid images for the dataset result. With `gt.input_rgb` (the hazy inputs)
configured, it also adds Hautière's e, r̄ and σ, which score each prediction
against its input; with only `gt.input_rgb` and no `gt.rgb`, the run computes
just these domain metrics and no full-reference ones (see [RGB
references](configuration.md#rgb-references)). They use the full prediction even with
`--mask-sky`, because filling masked pixels would change the image statistics
being measured. MUSIQ and CLIP-IQA are computed with the optional `pyiqa`
package (`pip install "euler-eval[dehazing]"`); without it, the run stops with
a usage error before any dataset is opened. See [Metrics](metrics.md#dehazing-domain).

### Installing a domain from your own package

Domains come from one registry: the shipped ones (`dehazing`) and those other
packages install through the suite's extension protocol, entry-point group
`euler.metric_sets`. No pull request to euler-eval is needed:

```toml
# your package's pyproject.toml
[project.entry-points."euler.metric_sets"]
underwater = "my_lab.euler:UNDERWATER"
```

```python
# my_lab/euler.py
from euler_eval.metric_sets import MetricSet, NoReferenceRGBMetric

UNDERWATER = MetricSet(
    name="underwater",            # the entry-point name: --domain underwater
    category="underwater",        # metrics land under rgb.eval.underwater
    rgb_no_reference=(
        NoReferenceRGBMetric(name="uciqe", display_name="UCIQE",
                             is_higher_better=True, compute=my_uciqe),
    ),
)
```

The value is a `MetricSet` or a zero-argument callable returning one. After
`pip install my-lab`, `--domain underwater` is available in every process of
that environment. Shipped and installed sets go through the same checks
(`metric_set_problems`): the set's `name` is the entry-point name, metric names
are `[a-z0-9_]+` segments and do not repeat, `core` is not a domain. A shipped
domain cannot be redefined (`shadows_builtin`), two packages offering one
domain load neither (`conflict`), two selected domains may not report the
same metric, and `--domain` names the reason when a selected domain was
rejected. Results record each selected set's provider
(`meta.eval_params.metric_set_providers`). `EULER_EXTENSIONS_STRICT=1` turns a
rejected installed set into an error.

## Capability report

`euler_eval.capabilities.capability_report()` is registered in the suite's
`euler.capabilities` group, so `euler-suite report` (euler-dataset-contract)
and euler-view see what an environment's euler-eval can do,
`evaluator_capability_report` 1.0:

| Field | Holds |
|---|---|
| `contract`, `package` | `{"kind": "evaluator_capability_report", "version": "1.0"}`, `{"name": "euler-eval", "version"}` |
| `tasks` | per task: `id`, `area`, `metric_namespace`, `prediction` and `gt` config keys, `vocabularies`, `primary_vocabulary` ([table](output.md#tasks-areas-and-modality-spellings)) |
| `config_modalities` | every `datasets[]` / `gt` key: `role`, the `contract_key` and `representation` it is resolved with, and the contract's `modality_id`, `candidate_id`, `status`, `diagnostics` (`rays` is `unknown` to the contract today) |
| `output_layout` | where results land and what a file holds, with its `version` (`meta.layout_version` of every results file) |
| `domains` | every registered metric set with its metrics and `provider` (`builtin` or `entry_point` with distribution and version) |
| `extension_group` | `{"group": "euler.metric_sets", "api_version"}` |
| `dataset_contract` | installed euler-dataset-contract version and euler-eval's requirement on it |
| `distributions` | the distribution extension's `schema_version` and `schema_id` |
| `vocabularies` | each task vocabulary and whether it is registered (`tag`) |
| `extension_problems` | rejected installed metric sets: `group`, `name`, `code`, `message`, `distributions` |

## What a run prints

Before any dataset is opened, the run prints its own provenance — package
version, Python, torch and CUDA versions — which is also what gets recorded in
`meta` and, when configured, in the euler-train run. It then echoes the resolved
device, alignment mode, selected metric sets, FID backend and benchmark range,
followed by one block
per prediction dataset and modality with the GT and prediction paths, the
resolved modality metadata (such as `radial_depth`), and the number of matched
pairs.

With `--sky-iou`, each depth block ends with one line holding the pooled
(`pixel_pool`) sky IoU, precision and recall of every computed variant, for
example `Sky IoU, pixel_pool, 'model': explicit 0.9120 (precision 0.9500,
recall 0.9580); implicit (depth >= 100 m) 0.4410 (precision 0.9800, recall
0.4450)`. Skipped variants, GT segmentation without sky and an empty implicit
sky are reported as warnings above it.

A matched-pair count that is much lower than expected is the first sign that GT
and predictions are not indexed consistently — see
[Loader resolution & dataset metadata](configuration.md#loader-resolution--dataset-metadata).

## Device selection

`--device auto` resolves to CUDA when `torch.cuda.is_available()`, otherwise
CPU. Requesting `--device cuda` on a machine without CUDA prints a warning and
falls back to CPU rather than failing.

On CUDA, the run enables cuDNN benchmarking and TF32 matmuls — throughput knobs
that do not change which metrics are computed.

`--batch-size` applies to the batched image-quality metrics (PSNR, SSIM, LPIPS,
FID/KID); `--num-workers` is passed to the underlying dataloaders. Sparse-depth
and points-3d evaluation is CPU/NumPy work, so `--num-workers` matters more than
`--batch-size` there.

## Offline cache warmup

Compute nodes without network access need the model weights pre-fetched. Run the
cache warmup helper on a machine that does have network access, pointing the
cache environment variables at a shared location:

```bash
HF_HOME=/shared/cache/hf \
TORCH_HOME=/shared/cache/hf/torch \
CLEANFID_CACHE_DIR=/shared/cache/clean-fid \
euler-eval.init
```

This pre-downloads the torchvision AlexNet and Inception v3 weights (used by
LPIPS and the builtin FID/KID), the LPIPS AlexNet weights, the clean-fid
Inception checkpoint if `clean-fid` is installed, and the MUSIQ and CLIP-IQA
weights used by `--domain dehazing` if `pyiqa` is installed. `TORCH_HOME` is derived from
`HF_HOME` when it is not set explicitly, so pointing `HF_HOME` at the shared
cache is usually enough.

Set the same variables for the evaluation run itself so the cached weights are
found; the evaluation derives `TORCH_HOME` from `HF_HOME` the same way. When a
weight file is neither cached nor downloadable, the run stops with
`WeightsUnavailableError`, naming the weights, the cache directory it looked
in and `euler-eval.init` (an LPIPS that cannot load is never silently
dropped).

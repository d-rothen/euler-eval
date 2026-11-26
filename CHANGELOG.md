# Changelog

Notable changes to euler-eval. Releases before 2.25.0 predate this file; see
the git history for those.

## 3.5.0

### Added

- **`euler_eval.evaluate(config, output_dir, *, task=None, args=(), **options)`**
  (`euler_eval.api`): the CLI from Python. `config` is a mapping (written to
  `<output_dir>/config.json`) or a path; options are the CLI flags by name
  (`device="cpu"`, `depth_alignment="none"`, `domains=[...]`), `args` the
  flags as typed; `task` checks that the config configures what the task
  scores (`check_task`). Results go where they always go (each prediction's
  `.eval/`), the run's own files into `output_dir`, nothing into the current
  directory. Returns an `EvaluationResult` (results files by dataset and
  metric namespace, per run label, and the sanity reports). Errors are
  exceptions: `ConfigError` before any work, `EvaluationError` (with the
  failed run labels) for failed experiments or splits.
- **`--output-dir DIR`** for the run's own files (the sanity-check report;
  default: the current directory).
- **`WeightsUnavailableError`** (`euler_eval.weights`): LPIPS (depth and RGB)
  and the builtin FID/KID wrap their pretrained weights; a download that
  fails for want of a network raises an error naming the weights, the cache
  directory and `euler-eval.init`, instead of a bare connection error. RGB no
  longer drops LPIPS with a warning in that case. The evaluation derives
  `TORCH_HOME` from `HF_HOME` exactly like `euler-eval.init`
  (`configure_torch_home`), so weights cached on a shared `HF_HOME` are found.
- **RGB validation sets** (`RGBValidationSet`, `RGBValidationPass`,
  `euler_eval.rgb_validation_set`): `rgb.restoration` in-training validation
  with the CLI's PSNR/SSIM code; its passes read `same protocol` against the
  CLI's evaluation of the same predictions.
- **`validation_set_for(task, key, gt=..., args=None, **settings)`**: the
  validation set of `depth.dense`, `depth.sparse` or `rgb.restoration`, with
  the settings of the evaluation's CLI flags (`settings_from_args`, the CLI's
  parser and defaults; flags a pass cannot reproduce raise). `gt_sample()` on
  both kinds of set returns the set's own GT sample of an item named by
  another sample's `id`/`full_id`.

### Changed

- The module of the per-modality evaluators is `euler_eval.evaluators` (was
  `euler_eval.evaluate`), so `euler_eval.evaluate` is the function.
- `cli.main()` is built from `_parse`, `_resolve` and `_execute`, which
  `evaluate()` shares; `--sky-iou` without GT segmentation and an invalid GT
  segmentation path are `ConfigError`s (the CLI still prints them and exits 1).

## 3.4.0

### Added

- **Installed domains** (`euler.metric_sets` entry points, the suite's
  extension protocol from euler-dataset-contract 0.23): a package declares
  `underwater = "my_lab.euler:UNDERWATER"` (a `MetricSet`, or a callable
  returning one) and `--domain underwater` works in every process of that
  environment. Shipped and installed sets go through one registry and the
  same checks (`metric_set_registry()`, `metric_set_problems`,
  `reload_metric_sets()`); a shipped domain cannot be redefined
  (`shadows_builtin`), conflicts, import failures and invalid sets are
  reported and named by `--domain`, two selected domains may not report the
  same metric. `MetricSet.provider` records who registered a set; results
  record it (`meta.eval_params.metric_set_providers`). `MetricSet.vocabulary`
  names an installed euler-metric-naming vocabulary whose terms define the
  set's metrics in the protocol block. See
  [docs/cli.md](docs/cli.md#installing-a-domain-from-your-own-package).
- **Capability report** `evaluator_capability_report` 1.0
  (`euler_eval.capabilities.capability_report`), registered in
  `euler.capabilities` as `euler-eval`: tasks, every config key with the
  contract key, representation and canonical modality id it resolves to,
  the versioned output layout, domains with provider, the dataset contract
  and distribution versions, vocabularies, extension problems.
- `euler_eval.modalities`: the one table of config keys (`CONFIG_KEYS`) and
  of tasks (`TASKS`) every modality spelling derives from;
  `OUTPUT_LAYOUT` / `OUTPUT_LAYOUT_VERSION` (`1.0`).
- Results record `meta.layout_version`, `meta.task`, `meta.modality_id` and
  `meta.gt.modality` / `meta.gt.modality_id`.

### Changed

- **Sparse depth is written under `depth.eval`** (task `depth.sparse`, GT
  reference `sparse_depth`), not `sparsedepth.eval`: one metric root per
  prediction modality. Validation sets of sparse GT follow. The fixture
  `counts-sparsedepth.eval.json` is now `counts-depth-sparse.eval.json`.
- `meta.modality` of a sparse-depth result is the prediction key (`depth`);
  the GT key is `meta.gt.modality` (`sparse_depth`).
- **No stub protocol**: a protocol block that cannot be built stops that
  evaluation with `ProtocolBuildError` naming the task and the cause; 3.3
  wrote `{"schemaVersion": "2.0", "parameters": {}}` and a warning. A metric
  that does not decompose under its namespace is an error (it used to be
  left undefined with a warning); a protocol needs a known task id, whose
  namespace the metricSet must declare. `build_protocol` / `protocol_block`
  take the vocabularies from the task (the `vocabularies` argument is gone;
  `extra_vocabularies` adds those of domain metric sets).
- **Results never overwrite each other**: every results file of a dataset
  entry is placed before any is written, and two evaluations landing on one
  path (an `output_file` shared by several modalities, two modalities of one
  unscoped root) stop the run. `save_results` without `modality` needs an
  entry with exactly one prediction modality; results without a location
  are an error (they used to land in the working directory).
  `results_path` / `write_results` split the two steps.
- Requires `euler-dataset-contract>=0.23.0` (used before, but undeclared)
  and `euler-metric-naming>=0.5.0`.

### Fixed

- With `gt.sparse_depth` and `gt.depth` + intrinsics, a `points_3d`
  prediction was evaluated twice (`points3d.dense` and `points3d.sparse`)
  into the same `eval.json`, and the sparse result silently replaced the
  dense one. A point map is now scored once, against the cloud;
  `gt.points_3d` together with `gt.sparse_depth` is a configuration error.

### Removed

- `DOMAIN_METRIC_SETS` (use `metric_set_registry()`; the shipped sets are
  `BUILTIN_METRIC_SETS`), `cli._RGB_EVAL_DESCRIPTIONS` no longer carries
  domain metrics (`cli._rgb_eval_descriptions(metric_sets)` does),
  `naming.SPARSE_DEPTH_METRIC_ROOT` / `SPARSE_DEPTH_METRIC_NAMESPACE`,
  `protocol.DEPTH_VOCABULARIES`, `cli._sparse_depth_metric_set_envelope` /
  `_points_3d_metric_set_envelope` (one `cli._task_envelope`), the
  `_POINTS_3D_METRIC_*` / `_*_VOCABULARIES` constants (see `TASKS`).

## 3.2.0

### Added

- **Validation sets** (`euler_eval.validation.DepthValidationSet`,
  `DepthValidationPass`): in-training depth validation as an evaluation of
  euler-metric-naming's contract (training.md there). A set is declared once
  with the protocol the CLI would write for the same GT and settings; each
  pass scores in-memory predictions the way the CLI scores the same pairs and
  records the CLI's metric names, per-item values and pixel counts. A pass
  read against the CLI's `eval.json` of the same predictions is `same
  protocol` with equal values, and `compared on N shared files` on a subset.
  Dense and sparse GT; alignment none / affine / auto_affine, depth cap,
  benchmark bins, spatial alignment. In-loop-only masking (a GT validity
  range, an extra mask) is recorded (`depth.gt.valid_range_m`,
  `depth.extra_mask`) so it is never taken for an unmasked evaluation.
  `DepthValidationSet.from_protocol` takes the settings of an existing
  evaluation. See [docs/validation.md](docs/validation.md).
- The euler-train payload of an evaluation names the results files it wrote,
  by metric namespace (`metadata.results_files`).

### Changed

- Protocols snapshot `euler.depth@1.1` (vocabulary tags only; verdicts and
  values unchanged).
- The depth naming (eval namespace, axes, descriptions) moved to
  `euler_eval.naming`, and the depth protocol helpers to public functions of
  `euler_eval.protocol` (`depth_parameters`, `spatial_parameters`,
  `sky_gt_parameters`, `reference_input`, `sparse_reference_inputs`,
  `qualified_statistics`, `protocol_block`), shared by the CLI and validation
  sets. CLI output is unchanged.
- Requires `euler-metric-naming>=0.4` (from PyPI).
- `requirements.txt` mirrors `[project.dependencies]` again (it lagged on
  euler-loading, euler-metric-naming and euler-connector);
  `tests/test_packaging.py` keeps them equal.

## 3.0.0

### Changed

- **`protocol` is the evaluation-protocol contract, schema 2.0.** Every
  modality (dense and sparse depth, RGB, rays, dense and sparse `points_3d`)
  writes euler-metric-naming's contract v2 (`euler_metric_naming.contract`,
  built with its `ProtocolBuilder` and vocabularies) instead of the flat 1.3
  map. A consumer judges any two evaluations, per metric, with one generic
  algorithm: `same protocol`, `compared on N shared files`,
  `comparable · <reason>` or `not comparable · <reason>`. What changes:
  - GT inputs are identified by content: `references.<role>.identity` hashes
    the dataset (id, variant, scope, split), the manifest of its sample ids
    and its dataset head without paths and timestamps. Two crops of one
    dataset (cerema `cropped`, `full_crop`) no longer share an identity; a
    head that records an euler-preprocess crop gives the reference a `view`
    (source frame and region), so crops of one source compare as
    `comparable · GT region differs by x %`. Only inputs the evaluation read
    are references (GT segmentation only with `--mask-sky`/`--sky-iou`).
    `identityScheme` (`euler.reference/2`) says how the identity was
    computed; consumers read 2.x results as `euler.reference/1`, so a 2.x
    and a 3.0 evaluation of the same GT read `not comparable · GT identity
    recorded in an older evaluation format` (re-evaluate both to compare),
    and `GT differs` only when the recorded dataset, scope or split differ.
  - `population` records the manifest hash of the evaluated item ids (the
    per-file tree paths joined with `~`), not a count, and the pairing
    accounting (`reference`, `prediction`, `paired`, pairs `dropped` per
    optional input) that 2.x only printed.
  - `method.metrics_revision` is replaced by one parameter per revised rule
    (`spatial.resize_target`, `spatial.mask_resample`,
    `depth.invalid.policy`, `rgb.input.alignment_policy`, `rays.fov_policy`,
    `rgb.depth_bins.policy`), so a rule change makes only the metrics it
    affects incomparable.
  - Resolved choices are recorded next to the settings: whether a depth or
    point-map alignment actually ran (`depth.alignment.applied`,
    `points3d.alignment.applied`), the ρ_A threshold, F_A's threshold, the
    spatial method.
  - Measured properties are observations: the scored region in the GT's
    source frame (`domain.region`, dense depth and `points_3d`) or grid
    (`domain.grid`), prediction and GT resampling factors, the fraction of
    scored pixels the depth cap changed (`depth.cap.clipped`; a cap that
    clipped nothing is inert), excluded predicted sky, frames without
    segmentation.
  - `spatial.uniform` says whether every sample was scored with the same
    method on the same grid; `spatial.method` and the domain observations
    still describe the first sample.
  - The benchmark bins are the stratification `depth.gt_range`, RGB's fixed
    depth bins the stratification `rgb.depth_bins` (edges `[0, 1, 5, null]`,
    the far bin open above); metric definitions (`rev`, direction, pool form
    and weight, the implicit `reducer` of names without a reduction segment),
    reducers and axis roles travel in the file.

  Everything new is inside `protocol`; no top-level block, per-file entry
  property or existing metric path changed, so euler-view before its v2
  importer keeps reading these files. See
  [Comparing evaluations](docs/output.md#comparing-evaluations).
  `euler_eval.protocol.build_protocol` has a new signature and
  `METRICS_REVISION` is gone; `reference_identities` (the 1.x identities)
  remains. Requires `euler-metric-naming>=0.3` (from PyPI).
- Per-file trees are written in Unicode NFC (hierarchy keys and file ids), as
  the contract's item ids are. Ids that were already NFC, all ASCII ids among
  them, are unchanged.

### Added

- Per-file values of the benchmark bins: dense and sparse depth write the
  `standard` metrics of every bin per file
  (`depth.eval.<space>.standard.<bin>.<metric>`), RGB its benchmark bins
  (`rgb.eval.<bin>.mae`, `.mse`). With the per-file pixel and point counts in
  `protocol.items.series` (`depth.eval.<space>.standard[.<bin>].count`,
  `points3d.eval.<space>.point_error.count`), consumers recompute
  `image_mean`, `image_median` and `pixel_pool` aggregates on any subset of
  files, so evaluations of different file sets compare on their shared files.
  Per-image metrics without a reduction segment (RGB's PSNR, SSIM,
  depth-binned errors and domain metrics, depth's `image_quality`,
  `points_3d`'s `error_decomposition` and `cloud_distance`) are recomputed
  the same way through their definition's `reducer` (`image_mean`).
- Evaluator results carry `item_statistics` (those counts), `depth_cap`
  (`clipped_fraction`) and, in `spatial_info`, `uniform`, `crop_origin`,
  `prediction_resample` (dense depth, `points_3d`) and `gt_resample` (RGB,
  rays).

### Fixed

- **An empty depth bin of an RGB evaluation has no value instead of 0.0
  (`rgb.depth_bins.policy: "v3"`).** The fixed bins of
  `depth_binned_photometric` (near ≤ 1 m, mid ≤ 5 m, far) and the benchmark
  bins (`rgb.eval.<bin>.mae`, `.mse`) scored `0.0` for an image without
  pixels in a bin, and that perfect score entered the dataset mean. Such an
  image now has no value for the bin, which is left out of the bin's mean.
  **Values change** for every RGB evaluation where some image lacks pixels in
  a bin; the new policy value keeps 3.0 results from looking comparable with
  older ones.

### Known issues

- RGB `--mask-sky` zero-fills sky pixels of prediction and GT instead of
  excluding them, so masked pixels count as perfect matches in PSNR, SSIM,
  LPIPS, FID and the depth-binned errors.
- Dense and sparse `points_3d` evaluations of one prediction (a config with
  `gt.points_3d` or synthesizable GT and `gt.sparse_depth`) write the same
  results file; the sparse one overwrites the dense one.
- An intrinsics dataset configured as a depth prediction is scored as depth
  (seen in euler-view data with an evaluated grid of 3×3).

## Unreleased

### Changed

- **Input-referenced metrics place a prediction on its input as on the GT;
  `metrics_revision` is now 4.** With `gt.input_rgb`, Hautière's e, r̄ and σ
  (`--domain dehazing`) compared a prediction smaller than its input after
  upscaling it onto the input's grid, even when it was a crop: a latent model
  that crops its input to a multiple of 8, or a prediction whose recorded
  `source_grid` says so. That shifted its content against the input by up to
  the size difference, and these descriptors compare edges pixel by pixel: an
  unchanged image cropped to a multiple of 8 scored r̄ far above 1 and e
  below 0, instead of 1 and 0. The input now follows the decision the GT
  follows — the prediction's recorded `source_grid`, else
  `--spatial-alignment` or `datasets[].spatial_alignment`, else `auto`'s guess
  — with or without `gt.rgb`: a crop is compared with exactly the input pixels
  it covers (`method.input_alignment: "crop_input"`), a resize still upscales
  the smaller image (`upscale_input`, `upscale_prediction`), and any other
  recorded mapping resamples the input onto the prediction grid
  (`warp_input`). Values move for predictions that are, or are recorded or
  declared as, crops of their input; the no-reference and full-reference
  metrics are unchanged. `align_with_input` and `classify_input_alignment`
  in `euler_eval.data`. See
  [RGB references](docs/configuration.md#rgb-references).
- **Declared invalid sentinels are not scored; `metrics_revision` is now 3.**
  A depth dataset's euler-dataset-contract `invalid.sentinel` (its head's,
  else its loader annotation's) marks pixels without a value: GT depth equal
  to it is invalid like non-positive depth, and a prediction equal to it is
  dropped like a non-finite one. This applies to dense and sparse depth, the
  GT depth of RGB depth bins and of `points_3d`, and depth predictions against
  sparse `points_3d`. A GT sentinel such as 65535 used to count as a 65535 m
  measurement, and a prediction written with `0` for "no prediction" (e.g.
  through euler-loading's DrivingStereo writer, whose loader declares
  `sentinel: 0`) as a 0 m one. Values change only for datasets that declare a
  sentinel, but such datasets existed, so the revision moves.
  `get_depth_metadata` reports `invalid_sentinel`; `declared_invalid_sentinel`
  and `mask_invalid_sentinel` in `euler_eval.data`.
- **Dense depth and `points_3d` are scored on the GT grid; `metrics_revision`
  is now 2.** When a prediction's resolution differs from the GT's and it is
  not a crop, the prediction is resized onto the GT (area average when
  shrinking, bilinear when enlarging, at pixel centres) instead of the GT onto
  the prediction. Shrinking GT with `INTER_AREA` averaged invalid pixels into
  valid ones: a 10 m lidar measurement beside three empty pixels became a
  "valid" 2.5 m. GT values are no longer interpolated across edges, and the
  intrinsics stay those of the GT. These evaluations record
  `spatial_alignment.method: "resize_prediction"` and the GT size as
  `population.evaluated_resolution`. Depth and `points_3d` results that
  needed no resize (`none`, `vae_crop`) keep their values, but every
  evaluation now reports `method.metrics_revision: 2`, since the other
  changes below move RGB and rays values. In-training
  validation (`evaluate_dense_depth_sample`) scores on the GT grid too, and a
  `valid_mask` may be on either plane.
- GT and predicted masks are resized by nearest pixel centre
  (`INTER_NEAREST_EXACT`) instead of `INTER_NEAREST`, which floors `i / s` and
  shifted masks by up to half a source pixel against the image and the
  rescaled intrinsics. A predicted `sky_mask` at the input's size beside a
  depth prediction that is a crop of it is cropped like the GT; masks of any
  other size are resized. GT depth that is still resized (beside RGB, for
  depth-binned metrics) keeps invalid pixels out of valid ones, and is
  resampled as sparse when its dataset head declares `"sparse": true` (or,
  when the head is silent, its loader's annotation does, as DrivingStereo's
  does), with euler-loading's `resize_raster(interpolation="sparse")`.
- Require `euler-loading>=2.36`, the first release with
  `resize_raster(interpolation="sparse")`.
- **`experiments[].modalities` selects prediction modalities only** (`depth`,
  `rgb`, `rays`, `points_3d`, `sky_mask`). It also filtered GT inputs in
  2.33.0, so e.g. `["depth"]` removed a `gt.sparse_depth` (the run stopped
  with "gt must have at least one of ...") and the `gt.segmentation` that
  `--mask-sky` needs. GT inputs are now always used as configured; GT names in
  `modalities` are rejected with an explanation.
- **Moves results out of the dataset root (breaking for readers).** Results are
  now written to a `.eval/` folder beside the prediction dataset's
  `.ds_crawler/`: `.eval/<scope>/eval.json` when the prediction is loaded from
  its own `.ds_crawler/<scope>/` metadata, `.eval/eval.json` for root-level
  metadata, with `split_<split>/` added when a split is selected. Modalities and
  splits that share one dataset root or archive no longer overwrite each
  other's `eval.json`. Zips get `.eval/` inside the archive, within its
  top-level folder when the archive wraps everything in one named after it.
  Readers of the old `<dataset>/eval.json` must look in `.eval/` first; existing
  root-level files are left untouched. `output_file` is unchanged.

### Fixed

- **Moves dense depth values after a resize.** Planar depth was converted to
  radial with the GT's intrinsics on the prediction's grid; it is now
  converted on the GT grid those intrinsics describe.
- **Moves RGB depth-binned values for planar GT depth.** RGB evaluation read
  `radial_depth` from the RGB GT's head instead of the GT depth's, and so
  binned planar depth as radial.
- Rays FoV-domain detection used the GT intrinsics with the prediction's size
  after a resize; it now uses the GT's size.
- **Moves `--mask-sky` metric values.** GT segmentation is now paired with each
  frame by hierarchy path and file ID, like depth, in every evaluation that
  uses it (dense and sparse depth, RGB, dense and sparse points-3D). It was a
  hierarchical modality, which gives each sample every mask in its folder, and
  `--mask-sky` used the first one: with per-frame segmentation in one folder,
  every frame was masked with that folder's first frame's sky, so the other
  frames' real sky stayed in the metrics and the scale/shift fit, unreported.
  Results with `--mask-sky` on such layouts change and are not comparable with
  earlier releases. A frame without its own segmentation file is now not
  evaluated, and the run prints how many pairs the segmentation (or a
  `sky_mask`) dropped; segmentation whose IDs match no frame stops the run.
  Each sample also decodes only its own mask instead of caching its folder's.
  `--mask-sky` warns about samples without segmentation of their own frame.
- Default dataset and per-file depth distributions now honor the benchmark GT
  range after sky-depth capping, matching the named benchmark `all` histogram
  and metrics. The selected population is recorded in metric-set metadata.
- Sparse pointcloud evaluation now follows the configured prediction modality:
  depth predictions emit only an atomic `sparsedepth.eval`, while sparse
  points-3D metrics require an explicit `points_3d` prediction. This prevents an
  implicitly derived `points3d.eval` from overwriting the depth `eval.json`.

### Added

- **Progress for euler-view, through euler-connector.** Inside an euler-view
  launch, an evaluation reports where it is: run i of n and dataset j of m,
  then one task per modality pass (`depth`, `sparse_depth`, `rgb`, `rays`,
  `points_3d`, `points_3d_sparse`; their count is known only as they start),
  with each pass's sample bar inside it. euler-view shows the overall progress
  and an ETA. Outside a launch nothing is sent. New dependency:
  `euler-connector>=0.1` (standard library only).
- **A config `splits` section evaluates one result per ds-crawler split.**
  `"splits": {"gt_modality": "depth", "match": "fog\\d+"}` lists the splits
  of `gt.depth` whose whole name matches and runs the config once per split,
  in natural order (`fog20` before `fog100`): every GT input that defines the
  split reads it, predictions are restricted by ID pairing, and results go to
  each prediction's `.eval/[<scope>/]split_<split>/`. The GT a prediction is
  scored against must define every split; a missing one, a pattern that
  matches nothing and a path that selects its own split stop the run before
  any work. Every experiment runs once per split; `--split NAME` runs a
  subset, and a dataset's `output_file` takes a `{split}` placeholder. See
  [`splits`](docs/configuration.md#splits-section-optional).
- **Predictions that record their `source_grid` are placed exactly.** Under
  `--spatial-alignment auto`, a prediction's euler-dataset-contract
  `source_grid` (its file's attributes, else its dataset head; euler-inference
  writes it for outputs that declare `outputs[].source_grid`) decides how it
  goes onto the GT grid instead of the shape guess: a crop at any origin,
  centre crops included, trims the GT exactly; a whole-image resize runs as
  `resize`; any other mapping (a resize, then a crop) resamples through it
  (`spatial_alignment.method` `warp_prediction` or `warp`). Sparse
  point-cloud GT is projected with the intrinsics moved onto the prediction
  grid, which a resized prediction previously missed. An explicit `crop` or
  `resize` still wins; the run reports `spatial_alignment.mode:
  "source_grid"`. `evaluate_dense_depth_sample` accepts a `source_grid`
  mapping as `spatial_alignment`. `SourceGrid`, `sample_spatial_alignment`,
  `pred_head_source_grid`, `prediction_intrinsics` and `warp_prediction` in
  `euler_eval.data`. See
  [Resolution alignment](docs/alignment.md#resolution-alignment).
- `--spatial-alignment {auto,crop,resize}` and a per-entry
  `datasets[].spatial_alignment` state whether predictions at another
  resolution were cropped or resized, instead of guessing from the shapes
  (`auto`, the default and the previous behaviour, still guesses). A model
  that resizes 879 px wide DrivingStereo images to 872 px used to be scored as
  a crop, up to 7 px off at the right edge. Recorded as `meta.spatial_alignment.mode`. See
  [Resolution alignment](docs/alignment.md#resolution-alignment).
- `align_to_ground_truth`, `resize_prediction`, `resize_depth_gt` and
  `resize_mask` in `euler_eval.data`; `get_depth_metadata` reads a named
  modality and reports the head's `sparse` flag.
- `experiments[].gt_modalities` selects the `gt` inputs an experiment loads,
  as `modalities` selects predictions; unlisted inputs are treated as not
  configured, and `protocol.parameters` records them as `null`. One config can
  thus score RGB with both references and against `gt.input_rgb` alone. A
  filter that leaves an invalid `gt`, no GT for any prediction, or drops the
  segmentation that `--mask-sky`/`--sky-iou` in the same experiment needs, is
  an error before any work.
- **`gt.input_rgb`: the degraded input as an RGB reference.** RGB predictions
  are evaluated against `gt.rgb` (clear), `gt.input_rgb` (the hazy input they
  restore), or both, and only the metrics a reference supports are computed.
  With `gt.input_rgb` alone, as for real-world hazy sets without clear images,
  the full-reference metrics (PSNR, SSIM, LPIPS, FID, ...) are not computed and
  not declared, and LPIPS/FID models are not loaded; a domain's no-reference
  metrics still are. An `rgb` prediction with neither reference is not
  evaluated (it previously failed). Input frames are paired by hierarchy path
  and file ID. `protocol` (schema 1.3) adds `reference.input_rgb.*` and
  `method.input_alignment`; `meta.input` records the input's path and size.
- `--domain dehazing` with `gt.input_rgb` adds Hautière's e
  (`rgb.eval.dehazing.hautiere_e`), r̄ (`hautiere_r`) and σ (`hautiere_sigma`,
  percent): new visible edges, visible-edge gradient gain and newly saturated
  pixels of the restored image relative to its input, after Hautière et al.,
  Image Analysis & Stereology 27 (2008). They run in torch on `--device`, with
  exact integer accumulation so CPU and CUDA agree. When the input and the
  prediction differ in size, the smaller is upscaled bilinearly onto the
  other's grid for these metrics. The implementation choices the paper leaves
  open are documented in [Metrics](docs/metrics.md#dehazing-domain).
- `--domain dehazing` also scores MUSIQ (`rgb.eval.dehazing.musiq`, KonIQ-10k
  weights, roughly 0–100) and CLIP-IQA (`rgb.eval.dehazing.clipiqa`, in
  [0, 1]) per image and as dataset means; higher is better for both. They are
  computed with [pyiqa](https://github.com/chaofengc/IQA-PyTorch) on `--device`,
  installed with the new `[dehazing]` extra. pyiqa is licensed for
  non-commercial use only (PolyForm Noncommercial 1.0.0). Without it,
  `--domain dehazing` now stops with a usage error that says how to install
  it, before any work; NIQE and FADE values are unchanged. The pyiqa version is
  recorded as `meta.eval_params.metric_set_packages`, and `euler-eval.init`
  pre-fetches the MUSIQ and CLIP-IQA weights when pyiqa is installed.
- `--missing-segmentation {drop,unmasked}` decides what happens to frames
  without their own GT segmentation, as in MUSES splits that lack some.
  `drop` (the default) leaves them out as before; `unmasked` evaluates them
  without GT sky masking and leaves them out of the sky IoU, which is then
  computed on the covered frames instead of being skipped. With `--mask-sky`,
  `meta.gt_sky_masking` records how many frames had no segmentation, and
  `protocol` (schema 1.2) records the policy as
  `population.missing_segmentation`.
- An optional `experiments` config section runs the config several times in
  one invocation: each entry is a `name` (its results file, as with
  `--eval-name`) and the command-line `args` it adds to those on the command
  line. An optional `modalities` list restricts which configured modalities it
  may load, e.g. to run `--sky-depth` with and without the prediction's
  `sky_mask`. All experiments are validated before any work, a failing one does
  not stop the rest, and `--experiment NAME` selects a subset. Results record
  their name in `meta.eval_name`.
- `protocol` schema 1.1 adds `method.pred_sky_mask` to depth and sparse depth:
  whether the prediction's `sky_mask` was loaded and scored with. Runs that
  differ only in a loaded `sky_mask` were indistinguishable in 1.0.
- Every `eval.json` has a `protocol` block whose flat `parameters` map holds the
  comparison keys: each setting that changes metric values, in `reference`
  (GT inputs by dataset id, scope and split, not path), `population` and
  `method` sections. Two evaluations of a modality were set up the same way
  when their maps are equal. `method.metrics_revision` starts at 1 and is
  bumped when a release changes values for identical inputs and settings. See
  [Comparing evaluations](docs/output.md#comparing-evaluations).
- `--eval-name NAME` names an evaluation: its results are written as
  `NAME.json` (default `eval`) in the `.eval/` layout, so e.g.
  `--mask-sky --eval-name no_sky` sits beside an earlier `eval.json` instead of
  replacing it. A dataset's `output_file` still takes precedence.
- `--mask-sky-prediction` excludes the pixels of a prediction's
  `datasets[].sky_mask` from dense and sparse depth metrics, benchmark bins,
  histograms and the scale/shift fit, as `--mask-sky` does for GT sky; lidar
  points projecting into predicted sky are not scored. Predictions without a
  `sky_mask` are scored in full, with a warning. Because the excluded pixels
  depend on the model, `meta.pred_sky_masking` records the share of evaluable
  GT pixels each prediction excluded.
- Opt-in `--sky-iou` scores predicted sky against GT segmentation sky for
  dense and sparse depth: IoU, precision and recall under
  `{depth,sparsedepth}.eval.sky_segmentation.{explicit,implicit}.{pixel_pool,image_mean,image_median}`,
  with per-file values and `meta.sky_segmentation` provenance. `explicit`
  compares a `datasets[].sky_mask`; `implicit` compares `depth >= --sky-depth`
  on metric predictions before calibration and capping. The two are never
  merged, and implicit IoU depends on the threshold as much as on the model
  (see `docs/metrics.md`). The flag requires GT segmentation and loads it, and
  a `sky_mask`, without `--mask-sky` or `--sky-depth`; it changes no depth
  value, and without it outputs are unchanged.
- `gt.semantic_segmentation` is accepted as an alias of `gt.segmentation`;
  configuring both is an error. Under either key, a GT segmentation path
  without `#scope=` also finds an archive scope named after the other key, or
  whose head declares it, where it previously failed to load.

- `--mask-sky` warns when the GT segmentation masks no sky in any evaluated
  sample of a modality, as a wrong `skyclass` in the segmentation's dataset
  head or segmentation that matches no sample does; metrics then include sky.
- Optional per-sample and pooled RMSE error histograms for dense/sparse depth
  and point maps, enabled with `--distributions` or the config's `distributions`
  section. Configurable logarithmic or linear bins share JSON-safe boundaries
  and axis definitions; existing scalar metrics keep their paths and values.
  Typed histogram leaves reference a versioned registry with explicit units,
  reusable bin sets, JavaScript-safe counts, a packaged JSON Schema and consumer
  fixtures. The contract also supports future additive error sums by other axes.
- Predicted `sky_mask` inputs alongside dense depth and optional `--sky-depth`
  capping/inpainting for dense and sparse depth evaluation. Sky pixels are
  filled after calibration and remain evaluated unless excluded by GT validity
  or `--mask-sky`.
- Additive evaluation metric sets selected with repeatable `--domain` flags;
  the existing metrics remain the always-enabled `core` set.
- `--domain dehazing` adds per-image and dataset-mean NIQE and FADE scores for
  predicted RGB images. The official LIVE natural-scene model parameters are
  bundled for deterministic offline evaluation and recorded in the output
  metadata.

### Deprecated

- **A path selecting the `all` split alongside `splits`.** euler-view's path
  templates write `:all` (or `"split": "all"`) for the whole dataset, so a
  sweep accepts it on any `gt` or `datasets` path: the selection is dropped
  (a `#scope=` is kept) and each run selects its own split, with a
  `FutureWarning` naming the paths. Any other split on a path stops the run,
  and `all` will too in a future release.

### Changed

- Require `euler-loading>=2.29`, the first release whose `sky_mask` loaders
  read the contract's `skyclass`.
- **Results bound for a zip archive are written once per archive, at the
  end.** Each result used to be written into the archive as it was saved:
  a new entry rewrote the central directory, and a replaced one, on every
  re-run, the whole archive. Results now wait in local temporary files and
  each archive is written once when the invocation ends; a re-run of 30
  splits into a 200 MB archive rewrites it once instead of 30 times (3.4 s
  instead of about 115 s in a benchmark). Results of runs that finished are
  written even when a later run fails; an archive that cannot be written
  exits with `1` and keeps its results in the named temporary folder. A
  rebuilt archive keeps its permissions and, behind a symlink, its link.
  `save_json_to_zip`, `write_zip_entries` and `batched_zip_writes` in
  `euler_eval.zip_results`.
- **Jobs writing into the same zip archive take turns.** Each write holds an
  `flock` lock on a hidden `.<archive>.lock` beside the archive, so a job
  array of `--split` runs no longer loses results or corrupts the archive when
  two jobs finish together; a job that finds the lock held waits for that
  write. Where the filesystem has no `flock`, the run prints a note and writes
  unlocked, as before. `zip_lock` in `euler_eval.zip_results`.

## 2.25.0

### Fixed

- **Depth normal consistency is now computed from real 3D geometry.** The
  previous estimator took normals from image-space depth gradients
  (`n = (-dz/dx, -dz/dy, 1)`), which ignores the perspective divide and never
  used the `focal_length` argument it accepted: a ground plane receding to the
  horizon was reported as almost fronto-parallel. Depth maps are now
  unprojected with the camera intrinsics — planar and radial depth both handled
  exactly — and normals are the cross product of central-difference tangents,
  the same estimator the `points_3d` modality uses.

  `gt.calibration` / `gt.intrinsics` supply the camera; when absent, a pinhole
  camera with a centred principal point and `fx = fy = width` is assumed and
  reported as `intrinsics_source: "assumed"` in the per-image metadata.
  Intrinsics are rescaled when ground truth is resized onto the prediction
  plane.

  **`normal_consistency` values are not comparable with earlier releases.** The
  metric is now invariant to a global depth scale and markedly more sensitive to
  per-pixel depth noise.

- Normal angles use a numerically stable half-angle formula instead of
  `arccos(a · b)`, which reported ~0.02° for a perfect prediction. Applies to
  both the depth and `points_3d` normal metrics.

- `euler_eval.cli` and `euler_eval.metrics.fid_kid` used PEP 604 (`X | None`)
  annotations in runtime-evaluated positions without
  `from __future__ import annotations`, so importing them failed on Python 3.9
  despite the declared `requires-python = ">=3.9"`.

### Removed

- `compute_normal_consistency()` — unused and unexported; use
  `compute_normal_angles()` with `aggregate_normal_consistency()`.
- `depth_to_normals()` / `compute_normal_angles()` no longer take a
  `focal_length` argument. Pass `intrinsics=` instead, which accepts a `(3, 3)`
  camera matrix, an `{fx, fy, cx, cy}` mapping, or a scalar focal length in
  pixels. Arguments after `valid_mask` are keyword-only, so a stale positional
  call fails loudly rather than being silently misread.
- The unused `depth.normal_consistency.expected_focal_length` key in
  `metrics_config.json`.

### Changed

- `points_to_normals()` and `depth_to_points()` take an explicit `dtype`.
  The depth path defaults to float32, halving the time and memory of the
  normal metric at 1080p; stored point maps keep float64.
- Packaging metadata: project URLs, author, dependency floors, and a
  description covering every evaluated modality.

### Documentation

- The README is now an overview with an ecosystem diagram; the reference
  material moved to [`docs/`](docs/README.md).
- Added `CONTRIBUTING.md` and a CI workflow (tests, lint, distribution build).

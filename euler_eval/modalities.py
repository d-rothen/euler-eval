"""Every modality spelling of euler-eval, derived from two tables.

**Config keys** (:data:`CONFIG_KEYS`): the keys a config's ``datasets[]`` and
``gt`` sections accept. Each is (or is loaded as) a persisted modality key of
the euler-dataset-contract and resolves, through
:func:`euler_dataset_contract.resolve_modality`, to a canonical modality id
(``points_3d`` -> ``geometry.scene.points``). Results record these keys
(``meta.modality``, ``meta.gt.modality``, ``protocol.references.*.modality``).

**Tasks** (:data:`TASKS`): the evaluations euler-eval runs. A task id is
``<area>.<variant>`` (``depth.sparse``); the *area* is the metric root of its
results (``<area>.eval`` is the ``metricSet.metricNamespace``), the prefix of
its vocabulary (``euler.<area>``) and of its parameters. An area is the
prediction modality's key in the metric-name grammar, which allows no ``_`` in
the first segment: ``points_3d`` is ``points3d``, every other area is the key
itself. Dense and sparse evaluations of one prediction share the area and are
told apart by the task (``protocol.task``, ``meta.task``) and the GT
reference, never by a second spelling of the modality.

Nothing else in euler-eval spells a modality or a task by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from euler_dataset_contract import resolve_modality

__all__ = [
    "CONFIG_KEYS",
    "OUTPUT_LAYOUT",
    "OUTPUT_LAYOUT_VERSION",
    "TASKS",
    "ConfigKey",
    "Task",
    "config_key",
    "config_keys",
    "describe_config_keys",
    "describe_tasks",
    "metric_root",
    "task",
]


@dataclass(frozen=True)
class ConfigKey:
    """One key of a config's ``datasets[]`` or ``gt`` section.

    ``contract_key`` is the persisted key the contract resolves (the key
    itself unless it is an evaluator-side variant: ``relative_depth`` is
    depth data, ``input_rgb`` RGB data). ``representation`` is what the
    evaluator requires of the data, which the contract needs to resolve a
    conditional alias (``sparse_depth`` is a cloud: ``point_cloud``).
    ``pairing`` says how a GT input is matched to the evaluated frames: by
    file id (``file``), or by hierarchy position (``hierarchy``, calibration
    and the like).
    """

    key: str
    section: str  # "datasets" | "gt"
    role: str  # "prediction" | "reference" | "auxiliary"
    description: str
    contract_key: str | None = None
    representation: Mapping[str, Any] | None = None
    pairing: str = "file"

    @property
    def persisted_key(self) -> str:
        return self.contract_key or self.key

    def resolution(self) -> dict[str, Any]:
        """The contract's reading of this key (canonical id, status, diagnostics)."""
        resolved = resolve_modality(
            self.persisted_key,
            representation=dict(self.representation) if self.representation else None,
        )
        return {
            "modality_id": resolved.modality_id,
            "candidate_id": resolved.candidate_id,
            "status": resolved.status,
            "diagnostics": list(resolved.diagnostics),
        }

    @property
    def modality_id(self) -> str | None:
        return self.resolution()["modality_id"]

    def describe(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "section": self.section,
            "role": self.role,
            "description": self.description,
            "contract_key": self.persisted_key,
            "representation": dict(self.representation) if self.representation else None,
            "pairing": self.pairing if self.section == "gt" else None,
            **self.resolution(),
        }


_POINT_MAP = {"form": "point_map"}
_POINT_CLOUD = {"form": "point_cloud"}
_RAY_MAP = {"form": "ray_map"}

#: Every modality key a config accepts, prediction (``datasets[]``) and GT.
CONFIG_KEYS: tuple[ConfigKey, ...] = (
    ConfigKey("depth", "datasets", "prediction", "Metric depth map."),
    ConfigKey(
        "relative_depth", "datasets", "prediction",
        "Depth up to scale; aligned to the GT before scoring.", contract_key="depth",
    ),
    ConfigKey(
        "affine_depth", "datasets", "prediction",
        "Depth up to scale and shift; aligned to the GT before scoring.",
        contract_key="depth",
    ),
    ConfigKey("rgb", "datasets", "prediction", "Restored or generated RGB image."),
    ConfigKey(
        "rays", "datasets", "prediction", "Per-pixel ray direction map.",
        contract_key="spherical_map", representation=_RAY_MAP,
    ),
    ConfigKey(
        "points_3d", "datasets", "prediction", "Per-pixel 3D point map (3HW).",
        representation=_POINT_MAP,
    ),
    ConfigKey(
        "sky_mask", "datasets", "auxiliary",
        "Predicted sky mask of a depth prediction (sky masking/fill, sky IoU).",
    ),
    ConfigKey("rgb", "gt", "reference", "Clear full-reference RGB image."),
    ConfigKey(
        "input_rgb", "gt", "reference",
        "The degraded input an RGB prediction restores.", contract_key="rgb",
    ),
    ConfigKey("depth", "gt", "reference", "Dense GT depth map."),
    ConfigKey(
        "sparse_depth", "gt", "reference",
        "Sparse GT point cloud (e.g. LiDAR); needs intrinsics and camera_extrinsics.",
        representation=_POINT_CLOUD,
    ),
    ConfigKey(
        "rays", "gt", "reference", "GT ray direction map.",
        contract_key="spherical_map", representation=_RAY_MAP,
    ),
    ConfigKey(
        "points_3d", "gt", "reference", "GT 3D point map.", representation=_POINT_MAP
    ),
    ConfigKey("segmentation", "gt", "auxiliary", "GT segmentation (sky masking, sky IoU)."),
    ConfigKey(
        "semantic_segmentation", "gt", "auxiliary",
        "Alias of gt.segmentation; configure one of the two.",
    ),
    ConfigKey(
        "calibration", "gt", "auxiliary",
        "Calibration bundle (intrinsics for unprojection and planar-to-radial depth).",
        pairing="hierarchy",
    ),
    ConfigKey("intrinsics", "gt", "auxiliary", "Camera intrinsics.", pairing="hierarchy"),
    ConfigKey(
        "camera_extrinsics", "gt", "auxiliary", "Camera extrinsics.", pairing="hierarchy"
    ),
    ConfigKey(
        "lidar_extrinsics", "gt", "auxiliary",
        "LiDAR extrinsics of a sparse_depth cloud.",
        contract_key="camera_extrinsics", pairing="hierarchy",
    ),
)


#: Version of the results layout (:data:`OUTPUT_LAYOUT`), recorded in every
#: results file as ``meta.layout_version``. 1.0: one metric root per
#: prediction modality (sparse depth is ``depth.eval`` with task
#: ``depth.sparse``), ``meta.task`` and canonical modality ids.
OUTPUT_LAYOUT_VERSION = "1.0"

#: Where results land and what a results file holds (docs/output.md).
OUTPUT_LAYOUT: dict[str, Any] = {
    "version": OUTPUT_LAYOUT_VERSION,
    "path": "<root>/.eval/[<scope>/][split_<split>/]<eval_name>.json",
    "root": "the dataset root of the prediction modality (beside .ds_crawler/)",
    "scope": (
        "the prediction's metadata scope (the #scope= selector, else its config "
        "key) when .ds_crawler/<scope>/ holds metadata; otherwise no folder"
    ),
    "output_file": "a dataset entry's output_file replaces the path ({split} filled in a sweep)",
    "zip": "a path through a .zip archive is written into the archive",
    "files": (
        "one per prediction modality, dataset entry and split; two evaluations "
        "of one run never share a file (the run stops instead)"
    ),
    "document": {
        "metricSet": "metric namespace <area>.eval, axes, metric descriptions",
        "protocol": "evaluation protocol contract 2.x block (euler-metric-naming)",
        "<area>": "the metric tree: <area>.eval.<axes...>.<metric>",
        "per_file_metrics": "per-item values in the dataset hierarchy",
        "dataset_info": "pairing and evaluation counts",
        "meta": "task, modality and canonical modality_id, gt, pred, eval_params",
    },
}


def config_keys(section: str, *, role: str | None = None) -> tuple[str, ...]:
    """The keys of one config section (optionally of one role), in table order."""
    return tuple(
        entry.key
        for entry in CONFIG_KEYS
        if entry.section == section and (role is None or entry.role == role)
    )


def config_key(section: str, key: str) -> ConfigKey:
    for entry in CONFIG_KEYS:
        if entry.section == section and entry.key == key:
            return entry
    raise KeyError(f"{section}.{key} is not a config key of euler-eval")


def metric_root(prediction_key: str) -> str:
    """The metric-name area of a prediction key (``points_3d`` -> ``points3d``)."""
    return prediction_key.replace("_", "")


@dataclass(frozen=True)
class Task:
    """One evaluation: what is predicted, what it is scored against, its terms."""

    id: str
    prediction: str
    gt: str
    vocabularies: tuple[str, ...]
    description: str
    primary_vocabulary: str = field(default="")

    def __post_init__(self) -> None:
        area, _, variant = self.id.partition(".")
        if not variant or area != metric_root(self.prediction):
            raise ValueError(f"task {self.id!r} must be '<area of {self.prediction}>.<variant>'")
        if not self.primary_vocabulary:
            object.__setattr__(self, "primary_vocabulary", f"euler.{area}")
        if self.primary_vocabulary not in self.vocabularies:
            raise ValueError(f"task {self.id!r}: primary vocabulary not in its vocabularies")

    @property
    def area(self) -> str:
        """Metric root of the results (``<area>.eval``) and vocabulary area."""
        return self.id.split(".", 1)[0]

    @property
    def namespace(self) -> str:
        return f"{self.area}.eval"

    def meta(self) -> dict[str, Any]:
        """``meta`` fields every results file of this task carries."""
        return {
            "layout_version": OUTPUT_LAYOUT_VERSION,
            "task": self.id,
            "modality": self.prediction,
            "modality_id": config_key("datasets", self.prediction).modality_id,
        }

    def gt_meta(self, key: str | None = None) -> dict[str, Any]:
        """``meta.gt`` fields naming the reference scored against.

        *key* is the GT config key actually read when it is not the task's
        own (points-3D GT unprojected from ``gt.depth``, RGB scored against
        ``gt.input_rgb`` only).
        """
        key = key or self.gt
        return {"modality": key, "modality_id": config_key("gt", key).modality_id}

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "area": self.area,
            "metric_namespace": self.namespace,
            "prediction": self.prediction,
            "gt": self.gt,
            "vocabularies": list(self.vocabularies),
            "primary_vocabulary": self.primary_vocabulary,
            "description": self.description,
        }


_DEPTH_VOCABULARIES = ("euler.core", "euler.sky", "euler.depth")

#: The evaluations euler-eval runs, by ``protocol.task``.
TASKS: dict[str, Task] = {
    item.id: item
    for item in (
        Task(
            "depth.dense", "depth", "depth", _DEPTH_VOCABULARIES,
            "Depth prediction against a dense GT depth map.",
        ),
        Task(
            "depth.sparse", "depth", "sparse_depth", _DEPTH_VOCABULARIES,
            "Depth prediction against a sparse GT cloud projected into the image.",
        ),
        Task(
            "rgb.restoration", "rgb", "rgb",
            ("euler.core", "euler.sky", "euler.rgb", "euler.depth"),
            "RGB prediction against a clear reference and/or the degraded input.",
        ),
        Task(
            "rays.directions", "rays", "rays", ("euler.core", "euler.rays"),
            "Ray direction map against GT rays or GT intrinsics.",
        ),
        Task(
            "points3d.dense", "points_3d", "points_3d",
            ("euler.core", "euler.sky", "euler.depth", "euler.rays", "euler.points3d"),
            "Point map against a GT point map (or one unprojected from GT depth).",
        ),
        Task(
            "points3d.sparse", "points_3d", "sparse_depth",
            ("euler.core", "euler.sky", "euler.depth", "euler.rays", "euler.points3d"),
            "Point map against a sparse GT cloud.",
        ),
    )
}


def task(task_id: str) -> Task:
    """The task *task_id*; an unknown id is an error, never a default."""
    try:
        return TASKS[task_id]
    except KeyError:
        raise ValueError(
            f"unknown euler-eval task {task_id!r}; tasks: {', '.join(sorted(TASKS))}"
        ) from None


def describe_config_keys() -> list[dict[str, Any]]:
    return [entry.describe() for entry in CONFIG_KEYS]


def describe_tasks() -> list[dict[str, Any]]:
    return [item.describe() for item in TASKS.values()]

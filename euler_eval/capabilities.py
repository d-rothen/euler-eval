"""What this installation of euler-eval can do: ``evaluator_capability_report``.

Registered in the suite's ``euler.capabilities`` group, so ``euler-suite
report`` (and euler-view, per cluster environment) sees, without running an
evaluation::

    {
      "contract": {"kind": "evaluator_capability_report", "version": "1.0"},
      "package": {"name": "euler-eval", "version": "3.4.0"},
      "tasks": [{"id", "area", "metric_namespace", "prediction", "gt",
                 "vocabularies", "primary_vocabulary", "description"}],
      "config_modalities": [{"key", "section", "role", "description",
                             "contract_key", "representation", "pairing",
                             "modality_id", "candidate_id", "status",
                             "diagnostics"}],
      "output_layout": {"version": "1.0", "path", ...},
      "domains": [{"name", "category", "rgb_no_reference",
                   "rgb_input_reference", "extra", "provider"}],
      "core_metric_set": "core",
      "extension_group": {"group": "euler.metric_sets", "api_version"},
      "dataset_contract": {"version", "requirement"},
      "distributions": {"schema_version": 1, "schema_id"},
      "vocabularies": {"<id>": {"registered": bool, "tag"}},
      "extension_problems": [{"group", "name", "code", "message", "distributions"}]
    }

``config_modalities`` resolves every config key through the dataset
contract, so a key the contract does not know (``status: "unknown"``) is
visible rather than assumed.
"""

from __future__ import annotations

import importlib.metadata
import json
from importlib import resources
from typing import Any

EVALUATOR_CAPABILITY_REPORT_KIND = "evaluator_capability_report"
EVALUATOR_CAPABILITY_REPORT_VERSION = "1.0"


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _requirement(name: str) -> str | None:
    """euler-eval's declared requirement on *name* (``>=0.23.0``), if any."""
    try:
        requires = importlib.metadata.requires("euler-eval") or ()
    except importlib.metadata.PackageNotFoundError:
        return None
    for text in requires:
        head = text.split(";", 1)[0].strip()
        if head.replace("_", "-").lower().startswith(name):
            return head[len(name):].strip() or None
    return None


def _distribution_schema_id() -> str | None:
    schema = resources.files("euler_eval") / "schemas" / "distribution-v1.schema.json"
    return json.loads(schema.read_text(encoding="utf-8")).get("$id")


def _vocabularies(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    from euler_metric_naming.contract import load_vocabulary

    used = sorted({vid for item in tasks for vid in item["vocabularies"]})
    found: dict[str, Any] = {}
    for vid in used:
        try:
            found[vid] = {"registered": True, "tag": load_vocabulary(vid).tag}
        except KeyError as exc:
            found[vid] = {"registered": False, "error": str(exc)}
    return found


def capability_report() -> dict[str, Any]:
    """euler-eval's ``euler.capabilities`` entry (``evaluator_capability_report`` 1.0)."""
    from euler_dataset_contract.extensions import GROUPS

    from .distribution_contract import DISTRIBUTION_SCHEMA_VERSION
    from .metric_sets import CORE_METRIC_SET, METRIC_SETS_GROUP, metric_set_registry
    from .modalities import OUTPUT_LAYOUT, describe_config_keys, describe_tasks

    registry = metric_set_registry()
    tasks = describe_tasks()
    group = GROUPS.get(METRIC_SETS_GROUP)
    return {
        "contract": {
            "kind": EVALUATOR_CAPABILITY_REPORT_KIND,
            "version": EVALUATOR_CAPABILITY_REPORT_VERSION,
        },
        "package": {"name": "euler-eval", "version": _version("euler-eval")},
        "tasks": tasks,
        "config_modalities": describe_config_keys(),
        "output_layout": json.loads(json.dumps(OUTPUT_LAYOUT)),
        "domains": [item.describe() for item in registry.metric_sets.values()],
        "core_metric_set": CORE_METRIC_SET.name,
        "extension_group": {
            "group": METRIC_SETS_GROUP,
            "api_version": group.api_version if group is not None else None,
        },
        "dataset_contract": {
            "version": _version("euler-dataset-contract"),
            "requirement": _requirement("euler-dataset-contract"),
        },
        "distributions": {
            "schema_version": DISTRIBUTION_SCHEMA_VERSION,
            "schema_id": _distribution_schema_id(),
        },
        "vocabularies": _vocabularies(tasks),
        "extension_problems": [problem.describe() for problem in registry.problems],
    }


__all__ = [
    "EVALUATOR_CAPABILITY_REPORT_KIND",
    "EVALUATOR_CAPABILITY_REPORT_VERSION",
    "capability_report",
]

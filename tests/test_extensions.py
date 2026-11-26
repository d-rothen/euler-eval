"""Installed metric sets (``euler.metric_sets``), the capability report, tasks."""

from __future__ import annotations

import importlib.metadata
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from euler_dataset_contract import extensions
from euler_dataset_contract.extensions import ExtensionError
from euler_metric_naming.contract import reload_vocabularies

from euler_eval import cli
from euler_eval.capabilities import capability_report
from euler_eval.metric_sets import (
    METRIC_SETS_GROUP,
    MetricSet,
    NoReferenceRGBMetric,
    available_domains,
    check_metric_set_requirements,
    metric_set_problems,
    metric_set_registry,
    reload_metric_sets,
    resolve_metric_sets,
)
from euler_eval.modalities import TASKS, Task, config_key, metric_root, task
from euler_eval.protocol import protocol_block

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class FakeDist:
    name: str
    version: str

    @property
    def metadata(self) -> dict:
        return {"Name": self.name}


@dataclass
class FakeEntryPoint:
    name: str
    value: str
    group: str = METRIC_SETS_GROUP
    dist: Any = None


def ep(name: str, value: str, dist: str = "lab-metrics") -> FakeEntryPoint:
    return FakeEntryPoint(name, value, METRIC_SETS_GROUP, FakeDist(dist, "1.2.0"))


def install(monkeypatch, *entry_points: FakeEntryPoint) -> None:
    monkeypatch.setattr(
        extensions,
        "_raw_entry_points",
        lambda group: [item for item in entry_points if item.group == group],
    )
    reload_vocabularies()
    reload_metric_sets()


def _brightness(image: np.ndarray) -> float:
    return float(np.mean(image))


def _underwater(name: str = "underwater", **overrides) -> MetricSet:
    fields = dict(
        name=name,
        category=name,
        rgb_no_reference=(
            NoReferenceRGBMetric(
                name="uciqe", display_name="UCIQE", is_higher_better=True,
                compute=_brightness, requires=("lab_only_pkg",),
            ),
        ),
        extra="metrics",
    )
    fields.update(overrides)
    return MetricSet(**fields)


@pytest.fixture
def lab(monkeypatch):
    module = types.ModuleType("lab_metrics")
    module.UNDERWATER = _underwater()
    module.make_snow = lambda: _underwater("snow")
    module.FAKE_DEHAZING = _underwater("dehazing")
    module.MISNAMED = _underwater("other")
    module.NOT_A_SET = {"underwater": {"rgb": ["uciqe"]}}
    module.CLASH = _underwater(
        "clash",
        rgb_no_reference=(
            NoReferenceRGBMetric(
                name="niqe", display_name="NIQE", is_higher_better=False,
                compute=_brightness,
            ),
        ),
    )
    module.UNDERWATER_TERMS = {
        "id": "mylab.underwater",
        "version": "1.0",
        "descriptors": {},
        "metrics": {
            "uciqe": {
                "id": "underwater.uciqe", "kind": "score", "rev": 1,
                "displayName": "UCIQE", "direction": "higher", "bounds": [0, None],
                "perItem": True, "reducer": "image_mean",
            },
        },
        "reducers": {},
    }
    module.DEFINED = _underwater("defined", vocabulary="mylab.underwater")
    module.UNDEFINED = _underwater("undefined", vocabulary="mylab.nowhere")
    monkeypatch.setitem(sys.modules, "lab_metrics", module)
    return module


def test_builtin_domains_go_through_the_registry():
    registry = metric_set_registry()
    assert available_domains() == ("dehazing",)
    assert registry.problems == ()
    dehazing = registry.metric_sets["dehazing"]
    assert dehazing.provider == {
        "kind": "builtin",
        "distribution": "euler-eval",
        "version": dehazing.provider["version"],
    }


def test_installed_metric_sets_become_domains(monkeypatch, lab):
    install(
        monkeypatch,
        ep("underwater", "lab_metrics:UNDERWATER"),
        ep("snow", "lab_metrics:make_snow"),
    )
    assert available_domains() == ("dehazing", "snow", "underwater")
    core, underwater = resolve_metric_sets(("underwater",))
    assert core.name == "core"
    assert underwater.provider == {
        "kind": "entry_point",
        "name": "underwater",
        "target": "lab_metrics:UNDERWATER",
        "distribution": "lab-metrics",
        "version": "1.2.0",
    }
    # The CLI accepts it and the RGB namespace and descriptions grow with it.
    args = cli._build_parser().parse_args(["config.json", "--domain", "underwater"])
    assert args.domains == ["underwater"]
    assert "underwater" in cli._rgb_eval_axes(domains=("underwater",))["category"].values
    descriptions = cli._rgb_eval_descriptions((underwater,))
    assert descriptions["uciqe"].display_name == "UCIQE"
    # A missing optional package names the providing distribution's extra.
    with pytest.raises(ValueError, match=r'pip install "lab-metrics\[metrics\]"'):
        check_metric_set_requirements((underwater,))


def test_a_shipped_domain_cannot_be_shadowed(monkeypatch, lab):
    install(monkeypatch, ep("dehazing", "lab_metrics:FAKE_DEHAZING"))
    assert metric_set_registry().metric_sets["dehazing"].provider["kind"] == "builtin"
    (problem,) = metric_set_registry().problems
    assert (problem.code, problem.name) == ("shadows_builtin", "dehazing")


def test_rejected_sets_are_reported_and_named_when_selected(monkeypatch, lab):
    install(
        monkeypatch,
        ep("misnamed", "lab_metrics:MISNAMED"),
        ep("legacy", "lab_metrics:NOT_A_SET"),
        ep("gone", "no_such_lab_module:SET"),
        ep("twice", "lab_metrics:UNDERWATER", dist="lab-a"),
        ep("twice", "lab_metrics:UNDERWATER", dist="lab-b"),
    )
    codes = {item.name: item.code for item in metric_set_registry().problems}
    assert codes == {
        "misnamed": "invalid",
        "legacy": "invalid",
        "gone": "load_failed",
        "twice": "conflict",
    }
    assert available_domains() == ("dehazing",)
    with pytest.raises(ValueError, match="'misnamed' is not available: .*registered as"):
        resolve_metric_sets(("misnamed",))
    with pytest.raises(ValueError, match="not available: .*lab-a, lab-b"):
        resolve_metric_sets(("twice",))
    with pytest.raises(ValueError, match="Unknown evaluation domain 'nowhere'"):
        resolve_metric_sets(("nowhere",))


def test_two_domains_may_not_report_the_same_metric(monkeypatch, lab):
    install(monkeypatch, ep("clash", "lab_metrics:CLASH"))
    with pytest.raises(ValueError, match="'dehazing' and 'clash' both report 'niqe'"):
        resolve_metric_sets(("dehazing", "clash"))


def test_strict_mode_raises(monkeypatch, lab):
    install(monkeypatch, ep("dehazing", "lab_metrics:FAKE_DEHAZING"))
    monkeypatch.setenv("EULER_EXTENSIONS_STRICT", "1")
    with pytest.raises(ExtensionError, match="cannot be redefined"):
        reload_metric_sets()


@pytest.mark.parametrize(
    "metric_set, problem",
    [
        (MetricSet(name="core", rgb_no_reference=_underwater().rgb_no_reference), "'core'"),
        (MetricSet(name="empty"), "no metrics"),
        (_underwater("Bad-Name"), "domain name"),
        (
            _underwater(
                rgb_no_reference=_underwater().rgb_no_reference * 2,
            ),
            "metric names repeat: uciqe",
        ),
    ],
)
def test_metric_set_problems(metric_set, problem):
    assert any(problem in item for item in metric_set_problems(metric_set, metric_set.name))


def test_a_domain_can_define_its_metrics_with_an_installed_vocabulary(monkeypatch, lab):
    install(
        monkeypatch,
        FakeEntryPoint(
            "mylab.underwater", "lab_metrics:UNDERWATER_TERMS", "euler.vocabularies",
            FakeDist("lab-metrics", "1.2.0"),
        ),
        ep("defined", "lab_metrics:DEFINED"),
        ep("undefined", "lab_metrics:UNDEFINED"),
    )
    codes = {item.name: item.message for item in metric_set_registry().problems}
    assert set(codes) == {"undefined"}
    assert "vocabulary 'mylab.nowhere' is not usable" in codes["undefined"]
    (_, defined) = resolve_metric_sets(("defined",))
    assert defined.vocabulary == "mylab.underwater"

    metric_set = {
        "metricNamespace": "rgb.eval",
        "axes": {
            "category": {"position": 0, "values": ["defined"], "optional": True},
        },
        "metricDescriptions": {},
    }
    block = protocol_block(
        task="rgb.restoration",
        extra_vocabularies=[defined.vocabulary],
        metric_set=metric_set,
        references={},
        parameters={},
        aggregate_names=["rgb.eval.defined.uciqe"],
    )
    term = block["metrics"]["uciqe"]
    assert term["vocabulary"] == "mylab.underwater@1.0"
    assert term["direction"] == "higher" and term["id"] == "underwater.uciqe"
    # Without the vocabulary the same metric gets a definition from its description.
    fallback = protocol_block(
        task="rgb.restoration", metric_set=metric_set, references={}, parameters={},
        aggregate_names=["rgb.eval.defined.uciqe"],
    )["metrics"]["uciqe"]
    assert "vocabulary" not in fallback and fallback["id"] == "rgb.uciqe"


# -- capability report --------------------------------------------------------------------


def test_capability_report_shape(monkeypatch, lab):
    install(
        monkeypatch,
        ep("underwater", "lab_metrics:UNDERWATER"),
        ep("dehazing", "lab_metrics:FAKE_DEHAZING"),
    )
    report = capability_report()
    json.dumps(report)  # JSON-serializable, as the suite report requires
    assert report["contract"] == {"kind": "evaluator_capability_report", "version": "1.0"}
    assert report["package"]["name"] == "euler-eval"
    assert [item["id"] for item in report["tasks"]] == list(TASKS)
    sparse = next(item for item in report["tasks"] if item["id"] == "depth.sparse")
    assert sparse == {
        "id": "depth.sparse",
        "area": "depth",
        "metric_namespace": "depth.eval",
        "prediction": "depth",
        "gt": "sparse_depth",
        "vocabularies": ["euler.core", "euler.sky", "euler.depth"],
        "primary_vocabulary": "euler.depth",
        "description": sparse["description"],
    }
    keys = {(item["section"], item["key"]): item for item in report["config_modalities"]}
    assert keys[("datasets", "points_3d")]["modality_id"] == "geometry.scene.points"
    assert keys[("gt", "sparse_depth")]["modality_id"] == "geometry.scene.points"
    assert keys[("gt", "sparse_depth")]["representation"] == {"form": "point_cloud"}
    assert keys[("gt", "input_rgb")]["contract_key"] == "rgb"
    assert keys[("gt", "lidar_extrinsics")]["pairing"] == "hierarchy"
    # The config key `rays` reads the contract's persisted key `spherical_map` (a ray map).
    assert keys[("datasets", "rays")]["contract_key"] == "spherical_map"
    assert keys[("datasets", "rays")]["modality_id"] == "geometry.camera.ray_direction"
    assert keys[("gt", "rays")]["status"] == "settled"
    assert report["output_layout"]["version"] == "1.0"
    assert report["output_layout"]["path"].endswith("<eval_name>.json")
    domains = {item["name"]: item for item in report["domains"]}
    assert set(domains) == {"dehazing", "underwater"}
    assert domains["dehazing"]["provider"]["kind"] == "builtin"
    assert domains["underwater"]["provider"]["distribution"] == "lab-metrics"
    assert domains["underwater"]["rgb_no_reference"][0]["requires"] == ["lab_only_pkg"]
    assert report["extension_group"] == {"group": "euler.metric_sets", "api_version": "1.0"}
    assert report["distributions"]["schema_version"] == 1
    assert report["vocabularies"]["euler.points3d"]["registered"] is True
    (problem,) = report["extension_problems"]
    assert problem["code"] == "shadows_builtin" and problem["distributions"] == ["lab-metrics"]


def test_registered_as_a_capability_provider():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'euler-eval = "euler_eval.capabilities:capability_report"' in text
    assert '"euler-dataset-contract>=0.23.0"' in text


def test_the_suite_report_collects_it():
    installed = [
        item for item in importlib.metadata.entry_points(group="euler.capabilities")
        if item.name == "euler-eval"
    ]
    if not installed:
        pytest.skip("euler-eval is not installed (entry points need metadata)")
    from euler_dataset_contract.suite import collect_capabilities

    capabilities, _ = collect_capabilities(only=["euler-eval"])
    assert capabilities["euler-eval"]["status"] == "ok", capabilities["euler-eval"]


# -- tasks and modality spellings ---------------------------------------------------------


def test_every_spelling_derives_from_the_task():
    for item in TASKS.values():
        assert item.area == metric_root(item.prediction)
        assert item.namespace == f"{item.area}.eval"
        assert item.primary_vocabulary == f"euler.{item.area}"
        config_key("datasets", item.prediction)
        config_key("gt", item.gt)
    assert {item.area for item in TASKS.values()} == {"depth", "rgb", "rays", "points3d"}
    with pytest.raises(ValueError, match="must be '<area of points_3d>"):
        Task("points_3d.dense", "points_3d", "points_3d", ("euler.points3d",), "")
    with pytest.raises(ValueError, match="unknown euler-eval task 'audio.separation'"):
        task("audio.separation")


def test_protocol_blocks_need_a_known_task_and_its_namespace():
    metric_set = {"metricNamespace": "sparsedepth.eval", "axes": {}}
    with pytest.raises(ValueError, match="unknown euler-eval task"):
        protocol_block(task="sparsedepth.dense", metric_set=metric_set, references={},
                       parameters={})
    with pytest.raises(ValueError, match="writes its metrics under 'depth.eval'"):
        protocol_block(task="depth.sparse", metric_set=metric_set, references={},
                       parameters={})


def test_a_metric_outside_the_namespace_is_an_error_not_a_skip():
    metric_set = {"metricNamespace": "rays.eval", "axes": {}}
    with pytest.raises(ValueError, match="does not decompose under 'rays.eval'"):
        protocol_block(
            task="rays.directions", metric_set=metric_set, references={}, parameters={},
            aggregate_names=["depth.eval.metric.absrel"],
        )


def test_a_protocol_that_cannot_be_built_stops_the_task(monkeypatch):
    """No stub block: results without a protocol are never written."""
    monkeypatch.undo()  # the real cli._protocol, not the tests' schema check

    def broken(**kwargs):
        raise ValueError("descriptor 'x' is unknown")

    monkeypatch.setattr(cli, "build_protocol", broken)
    with pytest.raises(cli.ProtocolBuildError, match=r"rays\.directions results .*unknown"):
        cli._protocol({"metricSet": {}}, TASKS["rays.directions"], references={},
                      parameters={})

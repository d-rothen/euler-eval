"""RGB validation sets judged against the CLI, and the task factory."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from ds_crawler import build_dataset_head
from ds_crawler.artifacts import save_output_artifacts
from euler_metric_naming.contract import (
    check_protocol,
    compare_files,
    load_eval_file,
    load_validation_pass,
    validation_pass_problems,
    validation_set_problems,
)

from euler_eval import RGBValidationSet, cli, validation_set_for
from euler_eval.cli import default_eval_path
from euler_eval.validation import DepthValidationSet
from tests.test_protocol import FRAMES, _synthetic_depth, write_depth_dataset


class _ConstantLPIPS:
    def __init__(self, device="cpu"):
        pass

    def compute(self, prediction, ground_truth):
        return float(np.mean(np.abs(prediction - ground_truth)))


class _ConstantFID:
    def __init__(self, device="cpu"):
        pass

    def compute_rgb_fid(self, *args, **kwargs):
        return 1.0


def write_rgb_dataset(root, frames, *, name):
    """Index ``{(scene, frame_id): (H, W, 3) image in [0, 1]}`` as an RGB dataset."""
    root = Path(root)
    root.mkdir(parents=True)
    tree: dict = {}
    for (scene, frame_id), image in frames.items():
        path = f"{scene}/{frame_id}.npy"
        (root / scene).mkdir(exist_ok=True)
        np.save(root / path, np.asarray(image, dtype=np.float32))
        node = tree.setdefault("children", {}).setdefault(scene, {"files": []})
        node["files"].append({"path": path, "id": frame_id})
    head = build_dataset_head(
        dataset={"name": name},
        modality={"key": "rgb", "meta": {"range": [0, 1]}},
        addons={"euler_loading": {
            "version": "1.0", "loader": "generic_dense_depth", "function": "rgb",
        }},
    )
    save_output_artifacts(root, {
        "contract": {"kind": "dataset_index", "version": "1.0"},
        "head_file": "dataset-head.json", "head": head,
        "generator": {"name": "tests"}, "indexing": {}, "execution": {},
        "index": tree,
    }, metadata_scope="rgb")
    return str(root)


def _frames(seed=3, shape=(24, 24)):
    rng = np.random.default_rng(seed)
    gt, pred = {}, {}
    for key in FRAMES:
        image = rng.uniform(0.0, 1.0, size=(*shape, 3)).astype(np.float32)
        gt[key] = image
        pred[key] = np.clip(image + rng.normal(0.0, 0.04, image.shape), 0.0, 1.0).astype(np.float32)
    return gt, pred


@pytest.fixture
def rgb_cli(monkeypatch, tmp_path):
    import euler_eval.evaluators as eval_mod

    monkeypatch.setattr(eval_mod, "RGBLPIPSMetric", _ConstantLPIPS)
    monkeypatch.setattr(eval_mod, "FIDKIDMetric", _ConstantFID)
    monkeypatch.setattr(eval_mod, "tqdm", lambda iterable, *a, **kw: iterable)
    gt, pred = _frames()
    gt_path = write_rgb_dataset(tmp_path / "gt", gt, name="synthetic_clear")
    pred_path = write_rgb_dataset(tmp_path / "pred", pred, name="restored")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "gt": {"rgb": {"path": gt_path}},
        "datasets": [{"name": "restored", "rgb": {"path": pred_path}}],
    }))
    monkeypatch.setattr(cli.sys, "argv", [
        "euler-eval", str(config), "--device", "cpu", "--num-workers", "0",
        "--no-sanity-check",
    ])
    cli.main()
    saved = json.loads(default_eval_path(pred_path, modality_key="rgb", eval_name="eval").read_text())
    return {"gt": gt, "pred": pred, "gt_path": gt_path, "saved": saved}


def _key(sample):
    return (sample["full_id"].strip("/").split("/")[0], sample["id"])


def test_rgb_validation_reads_same_protocol_with_equal_values(rgb_cli):
    evaluated = load_eval_file(rgb_cli["saved"])
    validation_set = RGBValidationSet("clear", rgb_path=rgb_cli["gt_path"])
    validation_pass = validation_set.new_pass()
    for index in validation_set.indices:
        sample = validation_set.dataset[index]
        per_item = validation_pass.add(sample, rgb_cli["pred"][_key(sample)])
        assert set(per_item) == {"rgb.eval.image_quality.psnr", "rgb.eval.image_quality.ssim"}
    record = validation_pass.record(step=10, epoch=0)

    document = validation_set.declaration()
    assert validation_set_problems(document) == []
    check_protocol(document["protocol"])
    assert validation_pass_problems(document, record) == []
    passed = load_validation_pass(document, record)
    assert passed.item_ids == evaluated.item_ids
    assert sorted(record["metrics"]) == ["rgb.eval.image_quality.psnr", "rgb.eval.image_quality.ssim"]
    for name, value in record["metrics"].items():
        verdict = compare_files(passed, evaluated, name)
        assert verdict.label == "same protocol", (name, verdict.label)
        assert math.isclose(value, evaluated.metrics[name], rel_tol=1e-9), name
    assert record["parameters"]["spatial.method"] == "none"
    assert record["observations"]["domain.grid"] == [24, 24]


def test_a_tensor_prediction_in_chw_scores_the_same(rgb_cli):
    torch = pytest.importorskip("torch")
    validation_set = RGBValidationSet("clear", rgb_path=rgb_cli["gt_path"])
    hwc, chw = validation_set.new_pass(), validation_set.new_pass()
    for index in validation_set.indices:
        sample = validation_set.dataset[index]
        prediction = rgb_cli["pred"][_key(sample)]
        hwc.add(sample, prediction)
        chw.add(sample, torch.from_numpy(prediction).permute(2, 0, 1))
    assert hwc.summary() == pytest.approx(chw.summary(), rel=1e-12)


def test_passes_merge_and_refuse_duplicates(rgb_cli):
    validation_set = RGBValidationSet("clear", rgb_path=rgb_cli["gt_path"])
    whole, first, second = (validation_set.new_pass() for _ in range(3))
    for index in validation_set.indices:
        sample = validation_set.dataset[index]
        prediction = rgb_cli["pred"][_key(sample)]
        whole.add(sample, prediction)
        (first if index % 2 else second).add(sample, prediction)
    merged = first.merge(json.loads(json.dumps(second.state())))
    assert merged.record(step=1)["metrics"] == pytest.approx(whole.record(step=1)["metrics"])
    sample = validation_set.dataset[0]
    with pytest.raises(ValueError, match="already scored"):
        whole.add(sample, rgb_cli["pred"][_key(sample)])
    with pytest.raises(ValueError, match="at least one"):
        validation_set.new_pass().record(step=0)


def test_validation_set_for_builds_the_tasks_set(tmp_path):
    gt, _ = _synthetic_depth()
    depth_path = write_depth_dataset(tmp_path / "depth", gt, name="synthetic_gt")
    depth = validation_set_for("depth.dense", "val", gt=depth_path, alignment="none")
    assert isinstance(depth, DepthValidationSet) and depth.task.id == "depth.dense"
    images, _ = _frames()
    rgb_path = write_rgb_dataset(tmp_path / "rgb", images, name="clear")
    rgb = validation_set_for("rgb.restoration", "val", gt=rgb_path)
    assert isinstance(rgb, RGBValidationSet) and rgb.task.id == "rgb.restoration"
    with pytest.raises(ValueError, match="no in-training validation for task 'rays.directions'"):
        validation_set_for("rays.directions", "val", gt=rgb_path)


def test_settings_follow_the_evaluations_cli_flags(tmp_path):
    from euler_eval.validation_set import settings_from_args

    assert settings_from_args("depth.dense", [])["alignment"] == "auto_affine"  # the CLI default
    depth = settings_from_args(
        "depth.dense",
        ["--depth-alignment", "none", "--sky-depth", "80", "--benchmark-depth-range", "1", "60",
         "--batch-size", "8", "--domain", "dehazing"],
    )
    assert depth == {
        "alignment": "none",
        "sky_depth": 80.0,
        "benchmark_depth_range": (1.0, 60.0),
        "spatial_alignment": "auto",
    }
    assert settings_from_args("rgb.restoration", ["--spatial-alignment", "crop"]) == {
        "spatial_alignment": "crop"
    }
    with pytest.raises(ValueError, match="--mask-sky"):
        settings_from_args("depth.dense", ["--mask-sky"])
    with pytest.raises(ValueError, match="invalid choice"):
        settings_from_args("depth.dense", ["--depth-alignment", "sometimes"])
    gt, _ = _synthetic_depth()
    depth_path = write_depth_dataset(tmp_path / "depth", gt, name="synthetic_gt")
    vset = validation_set_for("depth.dense", "val", gt=depth_path, args=["--sky-depth", "50"])
    assert (vset.alignment, vset.sky_depth) == ("auto_affine", 50.0)
    # Explicit settings win over the flags.
    assert validation_set_for(
        "depth.dense", "val", gt=depth_path, args=[], alignment="affine"
    ).alignment == "affine"


def test_gt_sample_finds_the_sets_own_sample_of_an_item(rgb_cli):
    validation_set = RGBValidationSet("clear", rgb_path=rgb_cli["gt_path"])
    own = validation_set.dataset[2]
    found = validation_set.gt_sample({"id": own["id"], "full_id": own["full_id"]})
    assert found["full_id"] == own["full_id"]
    assert np.array_equal(np.asarray(found["rgb"]), np.asarray(own["rgb"]))
    with pytest.raises(KeyError, match="not one validation set 'clear' evaluates"):
        validation_set.gt_sample({"id": "nope", "full_id": "/scene-9/nope"})

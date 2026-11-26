"""``euler_eval.evaluate()``: the CLI from Python, and offline weights."""

import json
import os
import urllib.error

import pytest

import euler_eval
import euler_eval.evaluators as eval_mod
from euler_eval import (
    ConfigError,
    EvaluationError,
    WeightsUnavailableError,
    check_task,
    evaluate,
)
from euler_eval.cli import default_eval_path
from euler_eval.weights import configure_torch_home, offline_message, pretrained
from tests.test_depth_alignment_output import _patch_depth_metrics
from tests.test_protocol import _synthetic_depth, write_depth_dataset


@pytest.fixture
def depth_config(monkeypatch, tmp_path):
    _patch_depth_metrics(monkeypatch)
    gt, pred = _synthetic_depth()
    gt_path = write_depth_dataset(tmp_path / "gt", gt, name="synthetic_gt")
    pred_path = write_depth_dataset(tmp_path / "pred", pred, name="my-model")
    # Nothing may be written into the current directory.
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    return {
        "config": {
            "gt": {"depth": {"path": gt_path}},
            "datasets": [{"name": "my-model", "depth": {"path": pred_path}}],
        },
        "pred_path": pred_path,
        "workdir": workdir,
    }


def test_evaluate_writes_results_to_eval_and_its_files_to_output_dir(depth_config, tmp_path):
    output_dir = tmp_path / "evaluations" / "run-1"
    result = evaluate(
        depth_config["config"],
        output_dir,
        task="depth.dense",
        device="cpu",
        num_workers=0,
        depth_alignment="none",
    )
    expected = default_eval_path(depth_config["pred_path"], modality_key="depth", eval_name="eval")
    assert result.results == {"my-model": {"depth.eval": expected}}
    assert result.runs == {None: result.results}
    saved = json.loads(expected.read_text())
    assert saved["meta"]["task"] == "depth.dense"
    assert saved["protocol"]["parameters"]["depth.alignment.mode"] == "none"
    # The evaluated config and the sanity report are kept with the run.
    assert result.config_path == output_dir.resolve() / "config.json"
    assert json.loads(result.config_path.read_text()) == depth_config["config"]
    assert result.sanity_reports == [output_dir.resolve() / "sanity_check_report.json"]
    assert list(depth_config["workdir"].iterdir()) == []


def test_evaluate_takes_cli_flags_and_a_config_file(depth_config, tmp_path):
    config_path = tmp_path / "eval.json"
    config_path.write_text(json.dumps(depth_config["config"]))
    result = evaluate(
        config_path,
        tmp_path / "out",
        args=["--device", "cpu", "--num-workers", "0", "--no-sanity-check"],
        eval_name="from-api",
    )
    assert result.config_path == config_path.resolve()
    assert result.results["my-model"]["depth.eval"].name == "from-api.json"
    assert result.sanity_reports == []
    assert not (tmp_path / "out" / "config.json").exists()


def test_evaluate_refuses_before_any_work(depth_config, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(ConfigError, match="task rgb.restoration scores against gt.rgb"):
        evaluate(depth_config["config"], out, task="rgb.restoration", device="cpu")
    with pytest.raises(ConfigError, match="unknown euler-eval task"):
        evaluate(depth_config["config"], out, task="depth.everything", device="cpu")
    with pytest.raises(ConfigError, match="invalid choice"):
        evaluate(depth_config["config"], out, depth_alignment="sometimes")
    with pytest.raises(TypeError, match="no option 'colour'"):
        evaluate(depth_config["config"], out, colour="red")
    with pytest.raises(ConfigError, match="config file not found"):
        evaluate(tmp_path / "missing.json", out)
    with pytest.raises(ConfigError):
        evaluate({"datasets": []}, out)
    assert not default_eval_path(
        depth_config["pred_path"], modality_key="depth", eval_name="eval"
    ).exists()


def test_check_task_names_what_is_missing():
    check_task("depth.dense", {"gt": {"depth": {}}, "datasets": [{"depth": {}}]})
    with pytest.raises(ConfigError, match=r"datasets\[\]\.depth"):
        check_task("depth.dense", {"gt": {"depth": {}}, "datasets": [{"rgb": {}}]})


def test_failed_experiments_raise_with_their_labels(depth_config, tmp_path, monkeypatch):
    config = {
        **depth_config["config"],
        "experiments": [{"name": "a", "args": []}, {"name": "b", "args": []}],
    }
    real = eval_mod.evaluate_depth_samples

    def flaky(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("euler_eval.cli.evaluate_depth_samples", flaky)
    with pytest.raises(EvaluationError, match="2 of 2 runs failed: a, b") as caught:
        evaluate(config, tmp_path / "out", device="cpu", num_workers=0, no_sanity_check=True)
    assert caught.value.failed == ["a", "b"]
    monkeypatch.setattr("euler_eval.cli.evaluate_depth_samples", real)


def test_offline_weights_raise_an_error_naming_euler_eval_init(depth_config, tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        with pretrained("LPIPS's alex weights (torchvision)"):
            raise urllib.error.URLError("[Errno -3] Temporary failure in name resolution")

    monkeypatch.setattr(eval_mod, "LPIPSMetric", offline)
    with pytest.raises(WeightsUnavailableError, match="euler-eval.init"):
        evaluate(depth_config["config"], tmp_path / "out", device="cpu", num_workers=0)


def test_lpips_without_cached_weights_offline(monkeypatch, tmp_path):
    import torch.hub

    from euler_eval.metrics.lpips_metric import LPIPSMetric

    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "empty-cache"))

    def no_network(*args, **kwargs):
        raise urllib.error.URLError("[Errno 101] Network is unreachable")

    monkeypatch.setattr(torch.hub, "download_url_to_file", no_network)
    with pytest.raises(WeightsUnavailableError) as caught:
        LPIPSMetric(device="cpu")
    message = str(caught.value)
    assert "`euler-eval.init`" in message
    assert str(tmp_path / "empty-cache" / "hub" / "checkpoints") in message
    assert "Network is unreachable" in message


def test_other_errors_pass_through_pretrained():
    with pytest.raises(KeyError):
        with pretrained("weights"):
            raise KeyError("not a download")


def test_torch_home_follows_hf_home(monkeypatch, tmp_path):
    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert configure_torch_home() == (tmp_path / "hf" / "torch", True)
    assert os.environ["TORCH_HOME"] == str(tmp_path / "hf" / "torch")
    assert configure_torch_home() == (tmp_path / "hf" / "torch", False)
    assert "euler-eval.init" in offline_message("x", "offline")


def test_public_api_is_exported():
    for name in ("evaluate", "EvaluationResult", "validation_set_for", "WeightsUnavailableError"):
        assert name in euler_eval.__all__
    assert callable(euler_eval.evaluate)

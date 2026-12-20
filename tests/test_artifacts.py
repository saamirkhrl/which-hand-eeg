import json

import numpy as np
import pytest
import torch

from train.config import RESULTS, ROOT, WEB_DATA

METRICS = RESULTS / "metrics.json"


@pytest.mark.skipif(not METRICS.exists(), reason="results/metrics.json missing")
def test_artifacts():
    m = json.loads(METRICS.read_text())
    for k in ("generated_utc", "data", "splits", "model", "test", "baselines", "neuro", "export", "seed_sweep"):
        assert k in m, k
    assert "eye_proxy_lda" in m["baselines"] and "decision" in m
    for k in ("val_saliency_64_top5", "val_saliency_64_motor_strip_share", "val_frontal_zeroed_accuracy_64",
              "val_accuracy_64", "val_csp_lda_accuracy", "val_accuracy_motor", "decision_val", "notes"):
        assert k in m["protocol"], k
    for t in (m["test"], m["motor"]["test"]):
        _check_test(t, json.loads((ROOT / "train" / "splits.json").read_text()))
    sp = json.loads((ROOT / "train" / "splits.json").read_text())
    assert m["splits"] == {k: sp[k] for k in ("train", "val", "test")}


def _check_test(t, sp):
    for k in ("accuracy", "n_correct", "n_trials", "balanced_accuracy", "ci95_subject_bootstrap", "ci95_wilson",
              "confusion", "per_subject", "per_subject_summary"):
        assert k in t, k
    assert 0 <= t["accuracy"] <= 1
    lo, hi = t["ci95_subject_bootstrap"]
    assert lo <= t["accuracy"] <= hi
    assert {p["subject"] for p in t["per_subject"]} == set(sp["test"])
    assert t["n_trials"] == sum(p["n"] for p in t["per_subject"])
    assert sum(sum(r) for r in t["confusion"]) == t["n_trials"]


@pytest.mark.skipif(not (RESULTS / "model.onnx").exists(), reason="results/model.onnx missing")
def test_onnx_parity():
    import onnxruntime as ort
    from train.evaluate import load_checkpoint
    pairs = [("model.pt", "model.onnx", 64)]
    if (RESULTS / "model_motor.onnx").exists():
        pairs.append(("model_motor.pt", "model_motor.onnx", 21))
    for ck, onnx, c in pairs:
        model, _ = load_checkpoint(RESULTS / ck)
        x = torch.randn(4, 1, c, 480, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            a = model(x).numpy()
        sess = ort.InferenceSession(str(RESULTS / onnx), providers=["CPUExecutionProvider"])
        b = sess.run(["logits"], {"x": x.numpy()})[0]
        assert np.abs(a - b).max() < 1e-4, onnx


@pytest.mark.skipif(not (WEB_DATA / "trials.json").exists(), reason="web/data/trials.json missing")
def test_pack():
    pack = json.loads((WEB_DATA / "trials.json").read_text())
    sp = json.loads((ROOT / "train" / "splits.json").read_text())
    trials = pack["trials"]
    assert len(trials) == 42
    by = {}
    for tr in trials:
        by.setdefault(tr["subject"], []).append(tr["label"])
    assert set(by) <= set(sp["test"])
    assert all(sorted(v) == [0, 1] for v in by.values())
    assert pack["pack_model"] in ("motor21", "full64")
    assert pack["n_channels"] == (21 if pack["pack_model"] == "motor21" else 64)
    assert (WEB_DATA / "trials.bin").stat().st_size == 42 * pack["n_channels"] * 480 * 4
    for tr in trials:
        assert (WEB_DATA / tr["map"]).exists()

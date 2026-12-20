"""Metrics from a checkpoint (SPEC section 5). `python -m train.evaluate --check` verifies metrics.json."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .config import MOTOR_STRIP, N_THREADS, RESULTS
from .model import EEGNet
from .stats import binom_p_greater, subject_bootstrap_ci, wilson_ci


def predict_logits(model, x, batch=256):
    """model.eval(), no grad, batches of 256. x: float32 tensor (n,1,64,480). Returns logits (n,2) float32."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(x[i:i + batch]))
    return torch.cat(out)


def predict(model, x, batch=256):
    logits = predict_logits(model, x, batch)
    probs = torch.softmax(logits, dim=1)
    return logits, probs, probs.argmax(1)


def load_checkpoint(path=None):
    path = path or RESULTS / "model.pt"
    ck = torch.load(path, weights_only=True)
    model = EEGNet(n_ch=len(ck["ch_names"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def load_inputs(scale_uv=None, names=("train", "val", "test"), channels=None):
    """Normalized inputs per split. scale_uv from training subjects only (computed if not given).
    channels: optional list of channel names (kept in that order); scale is then over those channels only."""
    raw = {n: D.load_split(n) for n in names}
    if channels is not None:
        all_names = D.load_ch_names()
        idx = [all_names.index(c) for c in channels]
        raw = {n: (v[0][:, idx],) + tuple(v[1:]) for n, v in raw.items()}
    if scale_uv is None:
        scale_uv = D.compute_scale_uv(raw["train"][0])
    out = {"scale_uv": scale_uv}
    for n, (X, y, s, r, o) in raw.items():
        out[n] = dict(x=torch.from_numpy(D.to_input(X, scale_uv)), y=torch.from_numpy(y), subject=s, run=r,
                      onset_s=o, X_uv=X)
    return out


def test_section(y, pred, subject):
    y, pred, subject = np.asarray(y), np.asarray(pred), np.asarray(subject)
    n = int(len(y)); k = int((y == pred).sum())
    conf = [[int(((y == a) & (pred == b)).sum()) for b in (0, 1)] for a in (0, 1)]
    recall = [conf[a][a] / sum(conf[a]) for a in (0, 1)]
    per = []
    for s in sorted(set(subject.tolist())):
        m = subject == s
        c = int((y[m] == pred[m]).sum()); nn = int(m.sum())
        per.append(dict(subject=int(s), n=nn, correct=c, accuracy=c / nn, p_binom=binom_p_greater(c, nn)))
    accs = np.array([p["accuracy"] for p in per])
    return dict(
        accuracy=k / n, n_correct=k, n_trials=n, balanced_accuracy=float(np.mean(recall)),
        ci95_subject_bootstrap=subject_bootstrap_ci([p["correct"] for p in per], [p["n"] for p in per]),
        ci95_wilson=wilson_ci(k, n), confusion=conf, per_subject=per,
        per_subject_summary=dict(mean=float(accs.mean()), std=float(accs.std(ddof=0)), median=float(np.median(accs)),
                                 min=float(accs.min()), max=float(accs.max()),
                                 n_above_chance_p05=int(sum(p["p_binom"] < 0.05 for p in per))))


def compute_sections(model, ck, inp):
    """-> (model_section, test_section). inp from load_inputs()."""
    res = {}
    for n in ("train", "val", "test"):
        logits, probs, pred = predict(model, inp[n]["x"])
        res[n] = (logits, probs, pred)
    acc = lambda n: float((res[n][2] == inp[n]["y"]).float().mean())
    val_loss = float(F.cross_entropy(res["val"][0].double(), inp["val"]["y"]))
    model_sec = dict(name="EEGNet-8,2", n_params=int(ck["n_params"]), seed=int(ck["seed"]),
                     best_epoch=int(ck["best_epoch"]), epochs_run=int(ck["epochs_run"]),
                     train_accuracy=acc("train"), val_accuracy=acc("val"), val_loss=val_loss)
    test_sec = test_section(inp["test"]["y"].numpy(), res["test"][2].numpy(), inp["test"]["subject"])
    return model_sec, test_sec


def _diff(a, b, path=""):
    """Differing keys: ints/lists-of-ints must be equal, floats within 1e-9."""
    bad = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                bad.append(f"{path}/{k} (missing)")
            else:
                bad += _diff(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            bad.append(f"{path} (len)")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                bad += _diff(x, y, f"{path}[{i}]")
    elif isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        if a != b:
            bad.append(path)
    elif isinstance(a, int) and isinstance(b, int):
        if a != b:
            bad.append(path)
    else:
        if abs(float(a) - float(b)) > 1e-9:
            bad.append(path)
    return bad


def check():
    torch.set_num_threads(N_THREADS)
    stored = json.loads((RESULTS / "metrics.json").read_text())
    model, ck = load_checkpoint()
    inp = load_inputs(scale_uv=ck["scale_uv"])
    model_sec, test_sec = compute_sections(model, ck, inp)
    bad = _diff(stored["model"], model_sec, "model") + _diff(stored["test"], test_sec, "test")
    if abs(stored["data"]["scale_uv"] - ck["scale_uv"]) > 1e-9:
        bad.append("data/scale_uv")
    mp = RESULTS / "model_motor.pt"
    if "motor" in stored or mp.exists():
        mmodel, mck = load_checkpoint(mp)
        minp = load_inputs(scale_uv=mck["scale_uv"], channels=MOTOR_STRIP)
        mm_sec, mt_sec = compute_sections(mmodel, mck, minp)
        bad += _diff(stored["motor"]["model"], mm_sec, "motor.model") + _diff(stored["motor"]["test"], mt_sec, "motor.test")
    if bad:
        print("MISMATCH:", ", ".join(bad))
        return 1
    print("REPRODUCED")
    return 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check())
    print("usage: python -m train.evaluate --check")

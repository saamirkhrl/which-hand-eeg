"""ONNX export and web trial pack (SPEC section 8)."""
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch

from .config import (CLASS_NAMES, DISPLAY_CHANNELS, N_CHANNELS, N_SAMPLES, PACK_SHUFFLE_SEED, RESULTS, SFREQ,
                     WEB_DATA)
from .evaluate import predict
from .figures import make_info, reds_vlim, sym_vlim, topomap
from .neuro import saliency_trials


def export_onnx(model, path, n_ch=64):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.eval(), (torch.zeros(1, 1, n_ch, 480),), str(path), input_names=["x"],
                      output_names=["logits"], dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}},
                      opset_version=17, dynamo=False)


def pick_pack(y, subject, run, onset_s, test_subjects):
    """First left trial and first right trial (trial order = run then onset) per test subject, ascending.
    Returns the list of indices in the unshuffled order (subject asc, left then right)."""
    idx = []
    for s in sorted(test_subjects):
        pos = np.where(subject == s)[0]
        for lab in (0, 1):
            cand = pos[y[pos] == lab]
            assert len(cand) > 0, f"subject {s} has no class {lab} trial"
            idx.append(int(cand[0]))
    return idx


def _small_topo(path, values, ch_names, cmap, vlim, size, info):
    fig, ax = plt.subplots(figsize=size, dpi=100)
    topomap(ax, values, ch_names, cmap, vlim, info)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)


def export_model_onnx(model, ch_names, path):
    """ONNX export only (used for the motor model's results/model_motor.onnx)."""
    export_onnx(model, path, n_ch=len(ch_names))


def export_all(model, inp, ch_names, metrics, neuro, onnx_path, pack_model="full64", display_channels=None,
               names64=None, extra_summary=None):
    """Writes the web pack for `model` (inputs `inp`, channel names `ch_names`).
    metrics: dict with test (of the pack model) and baselines. neuro: dict with erd (64-ch physiology, for
    erd_mu.png) and `pack_mu_values` (mu channel importance of the pack model, for model_mu.png).
    onnx_path: results onnx file of the pack model (re-exported here); copied to web/data/model.onnx."""
    display_channels = display_channels or DISPLAY_CHANNELS
    names64 = names64 or ch_names
    n_ch = len(ch_names)
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    (WEB_DATA / "maps").mkdir(exist_ok=True)
    export_onnx(model, onnx_path, n_ch)
    shutil.copyfile(onnx_path, WEB_DATA / "model.onnx")

    te = inp["test"]
    y, subject, run, onset = te["y"].numpy(), te["subject"], te["run"], te["onset_s"]
    test_subjects = sorted(set(subject.tolist()))
    idx = pick_pack(y, subject, run, onset, test_subjects)
    perm = np.random.default_rng(PACK_SHUFFLE_SEED).permutation(len(idx))
    order = [idx[i] for i in perm]                       # play order
    xs = te["x"][order]                                  # (42,1,C,480) normalized model input
    n_pack = len(order)

    arr = np.ascontiguousarray(xs[:, 0].numpy().astype("<f4"))     # [42, C, 480]
    arr.tofile(WEB_DATA / "trials.bin")
    pack_bytes = (WEB_DATA / "trials.bin").stat().st_size

    _, probs_t, _ = predict(model, xs)
    probs = probs_t.numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    lg = sess.run(["logits"], {"x": xs.numpy()})[0]
    e = np.exp(lg - lg.max(1, keepdims=True)); probs_o = e / e.sum(1, keepdims=True)
    max_diff = float(np.abs(probs_o - probs).max())

    info = make_info(ch_names)
    info64 = make_info(names64)
    sal = saliency_trials(model, xs)                      # per-trial normalized (n_pack, C)
    trials = []
    for i, ti in enumerate(order):
        _small_topo(WEB_DATA / "maps" / f"trial_{i:02d}.png", sal[i], ch_names, "Reds", (0, 1), (2.2, 2.2), info)
        p = [round(float(v), 6) for v in probs[i]]
        pred = int(np.argmax(probs[i]))
        trials.append(dict(i=i, subject=int(subject[ti]), run=int(run[ti]), onset_s=float(onset[ti]),
                           label=int(y[ti]), label_name=CLASS_NAMES[int(y[ti])], probs=p, pred=pred,
                           correct=bool(pred == int(y[ti])), map=f"maps/trial_{i:02d}.png"))

    ev = np.array(neuro["erd"]["mu"]["values"]); mu = np.array(neuro["pack_mu_values"])
    _small_topo(WEB_DATA / "erd_mu.png", ev, names64, "RdBu_r", sym_vlim(ev), (3, 3), info64)
    _small_topo(WEB_DATA / "model_mu.png", mu, ch_names, "Reds", reds_vlim(mu), (3, 3), info)

    t = metrics["test"]
    summary = {"accuracy": t["accuracy"], "ci95": t["ci95_subject_bootstrap"],
               "n_subjects": len(test_subjects), "n_trials": t["n_trials"],
               "csp_lda_accuracy": metrics["baselines"]["csp_lda"]["accuracy"]}
    summary.update(extra_summary or {})
    pack = {
        "version": 1, "sfreq": 160, "n_channels": n_ch, "n_samples": N_SAMPLES, "tmin": 0.0,
        "pack_model": pack_model,
        "ch_names": list(ch_names), "class_names": CLASS_NAMES, "display_channels": display_channels,
        "display_channel_idx": [list(ch_names).index(c) for c in display_channels],
        "model": {"file": "model.onnx", "input_name": "x", "output_name": "logits", "input_shape": [1, 1, n_ch, 480]},
        "bin": {"file": "trials.bin", "dtype": "float32", "byteorder": "little", "shape": [n_pack, n_ch, 480]},
        "test_summary": summary,
        "maps": {"erd_mu": "erd_mu.png", "model_mu": "model_mu.png"},
        "trials": trials,
    }
    (WEB_DATA / "trials.json").write_text(json.dumps(pack, indent=1))
    return dict(onnx_max_abs_diff_probs=max_diff, pack_trials=n_pack, pack_bytes=int(pack_bytes),
                pack_model=pack_model)


def onnx_parity_pack(model, inp, onnx_path):
    """Export `model` to onnx_path and return max abs prob diff (onnxruntime vs torch) on the 42 pack trials."""
    te = inp["test"]
    idx = pick_pack(te["y"].numpy(), te["subject"], te["run"], te["onset_s"], sorted(set(te["subject"].tolist())))
    xs = te["x"][idx]
    export_onnx(model, onnx_path, xs.shape[2])
    _, probs_t, _ = predict(model, xs)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    lg = sess.run(["logits"], {"x": xs.numpy()})[0]
    e = np.exp(lg - lg.max(1, keepdims=True))
    return float(np.abs(e / e.sum(1, keepdims=True) - probs_t.numpy()).max())

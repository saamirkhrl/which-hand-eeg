"""All figures (SPEC section 8). matplotlib Agg."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

from .config import FIGURES, SFREQ

DPI = 150
MASK_PARAMS = dict(marker="o", markerfacecolor="w", markeredgecolor="k", markersize=7)


def make_info(ch_names):
    info = mne.create_info(list(ch_names), SFREQ, "eeg")
    info.set_montage("standard_1005")
    return info


# Manager amend: no extrapolation past the sensors for the 21-channel motor maps, so they do not
# paint made-up values over the back of the head. 64-channel maps keep MNE's default.


def topomap(ax, values, ch_names, cmap, vlim, info=None):
    info = info or make_info(ch_names)
    mask = np.array([n in ("C3", "C4") for n in ch_names])
    return mne.viz.plot_topomap(np.asarray(values, float), info, axes=ax, show=False, cmap=cmap, vlim=vlim,
                                contours=0, sensors=True, mask=mask, mask_params=MASK_PARAMS,
                                extrapolate="local" if len(ch_names) < 64 else "auto")


def reds_vlim(values):
    return (0, max(float(np.max(values)), 1e-9))


def sym_vlim(values):
    m = max(float(np.max(np.abs(values))), 1e-9)
    return (-m, m)


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _topo_fig(values, ch_names, cmap, vlim, title, name, cbar_label):
    fig, ax = plt.subplots(figsize=(4.2, 4))
    im, _ = topomap(ax, values, ch_names, cmap, vlim)
    ax.set_title(title, fontsize=10)
    cb = fig.colorbar(im, ax=ax, shrink=0.7)
    cb.set_label(cbar_label, fontsize=8)
    _save(fig, name)


def training_curves(history, best_epoch):
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    a1.plot(ep, [h["train_loss"] for h in history], label="train")
    a1.plot(ep, [h["val_loss"] for h in history], label="validation")
    a1.axvline(best_epoch, color="k", ls="--", lw=1, label=f"best epoch ({best_epoch})")
    a1.set_xlabel("epoch"); a1.set_ylabel("loss"); a1.legend()
    a2.plot(ep, [h["train_acc"] for h in history], label="train")
    a2.plot(ep, [h["val_acc"] for h in history], label="validation")
    a2.axvline(best_epoch, color="k", ls="--", lw=1)
    a2.axhline(0.5, color="gray", ls=":", lw=1)
    a2.set_xlabel("epoch"); a2.set_ylabel("accuracy"); a2.legend()
    _save(fig, "training_curves.png")


def confusion(conf):
    conf = np.array(conf)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(conf, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(conf[i, j]), ha="center", va="center",
                    color="white" if conf[i, j] > conf.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["left", "right"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["left", "right"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Test confusion matrix")
    _save(fig, "confusion.png")


def per_subject(test):
    ps = sorted(test["per_subject"], key=lambda p: p["accuracy"])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(range(len(ps)), [p["accuracy"] for p in ps], color="#4c78a8")
    ax.set_xticks(range(len(ps))); ax.set_xticklabels([f"S{p['subject']}" for p in ps], rotation=90, fontsize=7)
    ax.axhline(0.5, color="k", ls="--", lw=1, label="chance (50%)")
    ax.axhline(test["accuracy"], color="r", ls=":", lw=1.2, label=f"pooled {test['accuracy'] * 100:.1f}%")
    ax.set_ylim(0, 1); ax.set_ylabel("accuracy"); ax.set_title("Accuracy per test person"); ax.legend()
    _save(fig, "per_subject.png")


def band_importance(bands):
    names = list(bands)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.bar(names, [bands[b]["p_true_drop"] for b in names], color="#e45756")
    ax.set_ylabel("drop in P(true class) when band removed"); ax.set_title("Which frequency band does the model use?")
    ax.axhline(0, color="k", lw=0.8)
    _save(fig, "band_importance.png")


def side_by_side(ch_names, erd_values, model_values, model_names=None):
    info = make_info(ch_names)
    model_names = model_names or ch_names
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 4))
    im1, _ = topomap(a1, erd_values, ch_names, "RdBu_r", sym_vlim(erd_values), info)
    a1.set_title("Brain data: mu power, right minus left (training people)", fontsize=9)
    fig.colorbar(im1, ax=a1, shrink=0.7)
    im2, _ = topomap(a2, model_values, model_names, "Reds", reds_vlim(model_values), make_info(model_names))
    a2.set_title("Model: mu-band channel importance (test people)", fontsize=9)
    fig.colorbar(im2, ax=a2, shrink=0.7)
    _save(fig, "side_by_side.png")


def make_all(metrics, history, ch_names):
    t, n = metrics["test"], metrics["neuro"]
    training_curves(history, metrics["model"]["best_epoch"])
    confusion(t["confusion"])
    per_subject(t)
    band_importance(n["band_importance"])
    ev = n["erd"]["mu"]["values"]; eb = n["erd"]["beta"]["values"]
    mu = n["channel_importance_mu"]["values"]; allv = n["channel_importance_all"]["values"]
    sal = n["saliency_grad_x_input"]["values"]
    _topo_fig(ev, ch_names, "RdBu_r", sym_vlim(ev), "Mu (8-13 Hz) power, right minus left", "erd_mu_physiology.png", "log power diff")
    _topo_fig(eb, ch_names, "RdBu_r", sym_vlim(eb), "Beta (13-30 Hz) power, right minus left", "erd_beta_physiology.png", "log power diff")
    _topo_fig(mu, ch_names, "Reds", reds_vlim(mu), "Model: mu-band channel importance", "model_mu_importance.png", "drop in P(true)")
    _topo_fig(allv, ch_names, "Reds", reds_vlim(allv), "Model: whole-channel importance", "model_channel_importance.png", "drop in P(true)")
    _topo_fig(sal, ch_names, "Reds", reds_vlim(sal), "Model: gradient x input saliency", "model_saliency.png", "relative saliency")
    side_by_side(ch_names, ev, mu)


def eye_check(metrics):
    """SPEC 12.5: horizontal bars with subject-bootstrap 95% CI, dashed 50% line."""
    b, t, m = metrics["baselines"], metrics["test"], metrics["motor"]["test"]
    rows = [("chance (majority)", b["chance_majority"]["accuracy"], None),
            ("CSP+LDA", b["csp_lda"]["accuracy"], b["csp_lda"]["ci95_subject_bootstrap"]),
            ("eye-proxy LDA (F7/F8, AF7/AF8, FT7/FT8)", b["eye_proxy_lda"]["accuracy"],
             b["eye_proxy_lda"]["ci95_subject_bootstrap"]),
            ("EEGNet, 64 channels", t["accuracy"], t["ci95_subject_bootstrap"]),
            ("EEGNet, motor-only 21 channels", m["accuracy"], m["ci95_subject_bootstrap"])]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, (name, acc, ci) in enumerate(rows):
        ax.barh(i, acc, color="#4c78a8", xerr=None if ci is None else [[acc - ci[0]], [ci[1] - acc]],
                error_kw=dict(ecolor="k", capsize=3))
        ax.text(0.01, i, f"{acc * 100:.1f}%", va="center", color="white", fontsize=9)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8); ax.invert_yaxis()
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_xlim(0, 1); ax.set_xlabel("test accuracy (21 unseen people), 95% subject-bootstrap CI")
    _save(fig, "eye_check.png")


def make_extra(metrics, names64):
    """SPEC 12.5 figures. side_by_side right panel = the pack model's mu importance."""
    from .config import MOTOR_STRIP
    mn = metrics["motor"]["neuro"]
    eye_check(metrics)
    mmu = mn["channel_importance_mu"]["values"]; msal = mn["saliency_grad_x_input"]["values"]
    _topo_fig(mmu, MOTOR_STRIP, "Reds", reds_vlim(mmu), "Motor-only model: mu-band channel importance",
              "motor_mu_importance.png", "drop in P(true)")
    _topo_fig(msal, MOTOR_STRIP, "Reds", reds_vlim(msal), "Motor-only model: gradient x input saliency",
              "motor_saliency.png", "relative saliency")
    ev = metrics["neuro"]["erd"]["mu"]["values"]
    if metrics["decision"]["use_motor_model_for_demo"]:
        side_by_side(names64, ev, mmu, MOTOR_STRIP)
    else:
        side_by_side(names64, ev, metrics["neuro"]["channel_importance_mu"]["values"], names64)


EXTRA_FIGURE_FILES = ["eye_check.png", "motor_mu_importance.png", "motor_saliency.png"]
FIGURE_FILES = ["training_curves.png", "confusion.png", "per_subject.png", "band_importance.png",
                "erd_mu_physiology.png", "erd_beta_physiology.png", "model_mu_importance.png",
                "model_channel_importance.png", "model_saliency.png", "side_by_side.png"]

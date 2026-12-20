"""Neuroscience analysis (SPEC section 7): ERD maps, ablations, saliency."""
import numpy as np
import torch

from .config import BANDS, FRONTAL, MOTOR_STRIP
from .evaluate import predict_logits
from .signal_tools import bandpass
from .stats import ranks_desc, strip_share


def _vec_report(values, names):
    values = np.asarray(values, float)
    order = np.argsort(-values, kind="stable")
    rk = ranks_desc(values, names)
    return dict(top5=[names[i] for i in order[:5]], C3_rank=rk["C3"], C4_rank=rk["C4"],
                motor_strip_share=strip_share(values, names), values=values.tolist())


# ---- A. physiology ERD map (training subjects only, no model) ----
def erd_map(X_uv, y, subject, names, lo, hi):
    ds = []
    for s in sorted(set(subject.tolist())):
        m = subject == s
        lp = np.log(np.var(bandpass(X_uv[m].astype(np.float64), lo, hi)[..., 80:480], axis=-1))   # (n, 64)
        yy = y[m]
        ds.append(lp[yy == 1].mean(0) - lp[yy == 0].mean(0))        # right minus left
    ds = np.array(ds)
    Dm = ds.mean(0)
    i3, i4 = names.index("C3"), names.index("C4")
    return dict(C3=float(Dm[i3]), C4=float(Dm[i4]), lateralization_index=float(Dm[i4] - Dm[i3]),
                frac_subjects_LI_positive=float(np.mean(ds[:, i4] - ds[:, i3] > 0)), values=Dm.tolist())


def erd_all(X_uv, y, subject, names):
    return dict(mu=erd_map(X_uv, y, subject, names, 8, 13), beta=erd_map(X_uv, y, subject, names, 13, 30))


# ---- B. ablations on test subjects ----
def _p_true(model, x, y):
    probs = torch.softmax(predict_logits(model, x), dim=1)
    pt = probs[torch.arange(len(y)), y]
    acc = float((probs.argmax(1) == y).float().mean())
    return acc, float(pt.mean()), pt


def ablations(model, x, y, names):
    """x: normalized test input tensor (n,1,64,480); y: tensor. Returns dict of band / channel analyses."""
    acc0, p0, pt0 = _p_true(model, x, y)
    xn = x.numpy()
    band = {}
    for b, (lo, hi) in BANDS.items():
        x2 = torch.from_numpy((xn - bandpass(xn, lo, hi)).astype(np.float32))
        acc, p, _ = _p_true(model, x2, y)
        band[b] = dict(acc_drop=float(acc0 - acc), p_true_drop=float(p0 - p))

    allc, muc = [], []
    xb = bandpass(xn, 8, 13)
    for c in range(len(names)):
        x2 = x.clone(); x2[:, :, c, :] = 0
        allc.append(p0 - _p_true(model, x2, y)[1])
        x3 = xn.copy(); x3[:, :, c, :] -= xb[:, :, c, :]
        muc.append(p0 - _p_true(model, torch.from_numpy(x3.astype(np.float32)), y)[1])
    return dict(baseline=dict(acc=acc0, p_true=p0), band_importance=band,
                channel_importance_all=_vec_report(allc, names), channel_importance_mu=_vec_report(muc, names))


# ---- C. gradient x input saliency ----
def saliency_trials(model, x, batch=256):
    """Per-trial normalized saliency maps (n, 64), each divided by its own max."""
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].clone().requires_grad_(True)
        logits = model(xb)
        sel = logits.gather(1, logits.argmax(1, keepdim=True))      # logit of the PREDICTED class
        sel.sum().backward()
        s = (xb.grad * xb).abs().sum(-1)[:, 0, :]                    # (n, 64)
        out.append((s / s.max(1, keepdim=True).values).detach())
    return torch.cat(out).numpy()


def saliency_global(model, x, names):
    s = saliency_trials(model, x)
    g = s.mean(0)
    g = g / g.max()
    return _vec_report(g, names)


def criteria(erd, mu_imp, band_imp):
    best_band = max(band_imp, key=lambda b: band_imp[b]["p_true_drop"])
    return dict(
        erd_matches_textbook=bool(erd["mu"]["C3"] < 0 and erd["mu"]["C4"] > 0),
        model_mu_matches=bool(mu_imp["motor_strip_share"] >= 0.5 and min(mu_imp["C3_rank"], mu_imp["C4_rank"]) <= 10),
        rhythm_band_most_important=bool(best_band in ("mu", "low_beta", "high_beta")))


def run_neuro(model, inp, names):
    erd = erd_all(inp["train"]["X_uv"], inp["train"]["y"].numpy(), inp["train"]["subject"], names)
    ab = ablations(model, inp["test"]["x"], inp["test"]["y"], names)
    sal = saliency_global(model, inp["test"]["x"], names)
    crit = criteria(erd, ab["channel_importance_mu"], ab["band_importance"])
    return dict(erd=erd, band_importance=ab["band_importance"], ablation_baseline=ab["baseline"],
                channel_importance_all=ab["channel_importance_all"],
                channel_importance_mu=ab["channel_importance_mu"], saliency_grad_x_input=sal, criteria=crit)


# ---- SPEC 12.2: region zeroing on the 64-channel model ----
def zeroed_accuracy(model, x, y, names, region):
    assert all(c in names for c in region), "region channel missing"
    x2 = x.clone()
    for c in region:
        x2[:, :, names.index(c), :] = 0
    return _p_true(model, x2, y)[0]


def region_zeroing(model, x, y, names):
    return dict(frontal_zeroed_accuracy=float(zeroed_accuracy(model, x, y, names, FRONTAL)),
                motor_zeroed_accuracy=float(zeroed_accuracy(model, x, y, names, MOTOR_STRIP)))


# ---- SPEC 12.3: analyses on the motor-only model (names = MOTOR_STRIP) ----
def run_neuro_motor(model, inp, names):
    ab = ablations(model, inp["test"]["x"], inp["test"]["y"], names)
    sal = saliency_global(model, inp["test"]["x"], names)
    best_band = max(ab["band_importance"], key=lambda b: ab["band_importance"][b]["p_true_drop"])
    crit = dict(
        c3_or_c4_top5_mu=bool("C3" in ab["channel_importance_mu"]["top5"] or "C4" in ab["channel_importance_mu"]["top5"]),
        c3_or_c4_top5_saliency=bool("C3" in sal["top5"] or "C4" in sal["top5"]),
        rhythm_band_most_important=bool(best_band in ("mu", "low_beta", "high_beta")))
    return dict(band_importance=ab["band_importance"], channel_importance_all=ab["channel_importance_all"],
                channel_importance_mu=ab["channel_importance_mu"], saliency_grad_x_input=sal, criteria=crit)

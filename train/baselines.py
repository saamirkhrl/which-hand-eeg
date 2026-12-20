"""Chance and CSP+LDA baselines (SPEC section 6)."""
import mne
import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from .config import EYE_PAIRS
from .signal_tools import bandpass
from .stats import subject_bootstrap_ci


def chance_majority(y_train, y_test):
    n_left = int((y_train == 0).sum()); n_right = int((y_train == 1).sum())
    cls = 1 if n_right > n_left else 0          # ties -> left
    return dict(**{"class": ["left", "right"][cls]}, accuracy=float((y_test == cls).mean()))


def csp_lda(X_train_uv, y_train, X_test_uv, y_test, subject_test):
    Xtr = bandpass(X_train_uv.astype(np.float64), 8, 30)
    Xte = bandpass(X_test_uv.astype(np.float64), 8, 30)
    pipe = Pipeline([("csp", CSP(n_components=6, reg="ledoit_wolf", log=True, norm_trace=False)),
                     ("lda", LinearDiscriminantAnalysis())])
    pipe.fit(Xtr, y_train)
    pred = pipe.predict(Xte)
    subs = sorted(set(subject_test.tolist()))
    correct = [int((pred[subject_test == s] == y_test[subject_test == s]).sum()) for s in subs]
    total = [int((subject_test == s).sum()) for s in subs]
    return dict(accuracy=float((pred == y_test).mean()),
                ci95_subject_bootstrap=subject_bootstrap_ci(correct, total),
                per_subject_mean=float(np.mean([c / t for c, t in zip(correct, total)])),
                n_components=6, band_hz=[8, 30])


def eye_features(X_uv, ch_names):
    """SPEC 12.1: bipolar pairs, block-average 10 samples -> (n, 144)."""
    ch_names = list(ch_names)
    feats = []
    for a, b in EYE_PAIRS:
        bip = X_uv[:, ch_names.index(a), :] - X_uv[:, ch_names.index(b), :]          # (n, 480)
        feats.append(bip.reshape(len(bip), 48, 10).mean(-1))                          # (n, 48)
    return np.concatenate(feats, axis=1)


def eye_proxy_lda(X_train_uv, y_train, X_test_uv, y_test, subject_test, ch_names):
    Ftr = eye_features(X_train_uv.astype(np.float64), ch_names)
    Fte = eye_features(X_test_uv.astype(np.float64), ch_names)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(Ftr, y_train)
    pred = lda.predict(Fte)
    subs = sorted(set(subject_test.tolist()))
    correct = [int((pred[subject_test == s] == y_test[subject_test == s]).sum()) for s in subs]
    total = [int((subject_test == s).sum()) for s in subs]
    return dict(accuracy=float((pred == y_test).mean()),
                ci95_subject_bootstrap=subject_bootstrap_ci(correct, total),
                per_subject_mean=float(np.mean([c / t for c, t in zip(correct, total)])),
                pairs=[list(p) for p in EYE_PAIRS], n_features=144)

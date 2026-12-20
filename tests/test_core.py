import json
import math

import mne
import numpy as np
import pytest
import torch

from train.baselines import eye_features
from train.config import MOTOR_STRIP, ROOT
from train.data import epochs_from_raw
from train.model import EEGNet, apply_max_norm
from train.signal_tools import remove_band
from train.stats import ranks_desc, strip_share, subject_bootstrap_ci, wilson_ci


def test_splits():
    sp = json.loads((ROOT / "train" / "splits.json").read_text())
    tr, va, te, ex = set(sp["train"]), set(sp["val"]), set(sp["test"]), set(sp["excluded"])
    assert (len(tr), len(va), len(te)) == (66, 16, 21)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(range(1, 110)) - ex
    assert not ((tr | va | te) & ex)


def test_model_shape():
    m = EEGNet()
    assert m(torch.randn(5, 1, 64, 480)).shape == (5, 2)
    assert sum(p.numel() for p in m.parameters()) == 2610


def test_max_norm():
    m = EEGNet()
    with torch.no_grad():
        m.depthwise.weight.fill_(10.0)
        m.classifier.weight.fill_(10.0)
    apply_max_norm(m)
    dn = m.depthwise.weight.flatten(1).norm(dim=1)
    cn = m.classifier.weight.norm(dim=1)
    assert (dn <= 1.0 + 1e-6).all()
    assert (cn <= 0.25 + 1e-6).all()


def test_epochs_from_raw():
    names = [f"ch{i}" for i in range(64)]
    info = mne.create_info(names, 160.0, "eeg")
    data = np.tile(np.arange(4800, dtype=float), (64, 1))
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_annotations(mne.Annotations([0, 4.2, 8.4, 12.6, 28.0], [4.1] * 5, ["T0", "T1", "T0", "T2", "T1"]))
    X, y, on = epochs_from_raw(raw)
    assert X.shape == (2, 64, 480)
    assert y.tolist() == [0, 1]
    assert X[0, 0, 0] == 672
    assert X[0, 0, 479] == 1151
    assert X[1, 5, 0] == 2016


def test_wilson():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4)
    assert hi == pytest.approx(0.5962, abs=1e-4)


def test_bootstrap():
    assert subject_bootstrap_ci([10, 10, 10], [10, 10, 10]) == [1.0, 1.0]
    assert subject_bootstrap_ci([10, 0], [10, 10]) == [0.0, 1.0]


def test_remove_band():
    t = np.arange(480) / 160
    x = (np.sin(2 * math.pi * 10 * t) + np.sin(2 * math.pi * 25 * t))[None, None, :]
    y = remove_band(x, 8, 13)
    fx, fy = np.abs(np.fft.rfft(x, axis=-1)), np.abs(np.fft.rfft(y, axis=-1))
    assert fy[0, 0, 30] / fx[0, 0, 30] < 0.1
    assert 0.9 <= fy[0, 0, 75] / fx[0, 0, 75] <= 1.1


def test_ranks_share():
    assert ranks_desc([0.1, 0.5, 0.3], ["a", "b", "c"]) == {"a": 3, "b": 1, "c": 2}
    names = MOTOR_STRIP + [f"x{i}" for i in range(43)]
    assert len(names) == 64
    v = [1.0] * 21 + [0.0] * 43
    assert strip_share(v, names) == 1.0
    assert strip_share([-1.0] * 64, names) == 0.0


def test_eye_features():
    names = MOTOR_STRIP + ["F7", "F8", "AF7", "AF8", "FT7", "FT8"]
    X = np.zeros((2, len(names), 480))
    X[:, names.index("F7"), :] = 1.0
    f = eye_features(X, names)
    assert f.shape == (2, 144)
    assert np.allclose(f[:, :48], 1.0) and np.allclose(f[:, 48:], 0.0)

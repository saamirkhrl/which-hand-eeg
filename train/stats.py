"""Statistics helpers (SPEC section 5)."""
import math

import numpy as np
import scipy.stats

from .config import BOOT_N, BOOT_SEED, MOTOR_STRIP


def subject_bootstrap_ci(correct, total, n_boot=BOOT_N, seed=BOOT_SEED):
    c, n = np.asarray(correct, float), np.asarray(total, float)
    idx = np.random.default_rng(seed).integers(0, len(c), size=(n_boot, len(c)))
    accs = c[idx].sum(1) / n[idx].sum(1)
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]


def wilson_ci(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def binom_p_greater(k, n):
    return float(scipy.stats.binomtest(k, n, 0.5, alternative="greater").pvalue)


def ranks_desc(values, names):      # 1-based rank, highest value = rank 1, ties by order of appearance (stable)
    order = np.argsort(-np.asarray(values), kind="stable")
    r = np.empty(len(values), int)
    r[order] = np.arange(1, len(values) + 1)
    return dict(zip(names, r.tolist()))


def strip_share(values, names, strip=MOTOR_STRIP):
    v = np.clip(np.asarray(values, float), 0, None)
    tot = v.sum()
    names = list(names)
    return float(v[[names.index(c) for c in strip]].sum() / tot) if tot > 0 else 0.0

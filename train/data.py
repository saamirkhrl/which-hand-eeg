"""Data loading, preprocessing, caching (SPEC section 2)."""
import json

import mne
import numpy as np
from mne.datasets import eegbci

from .config import (CACHE_DIR, DEBUG, EVENT_ID, H_FREQ, L_FREQ, MNE_PATH, RUNS, SFREQ, SPLITS_PATH)

mne.set_log_level("ERROR")


def get_splits():
    """Full splits from splits.json; in debug mode only the first 2 subjects per split."""
    sp = json.loads(SPLITS_PATH.read_text())
    out = {k: list(sp[k]) for k in ("excluded", "train", "val", "test")}
    if DEBUG:
        for k in ("train", "val", "test"):
            out[k] = out[k][:2]
    return out


def epochs_from_raw(raw):
    """Return X (n, 64, 480) in the raw's units (volts), y (n,) int64, onsets_s (n,) float.
    Only T1/T2 events; epochs that run past the end of the recording are dropped by MNE."""
    events, _ = mne.events_from_annotations(raw, event_id=EVENT_ID, verbose=False)
    ep = mne.Epochs(raw, events, event_id={"left": 1, "right": 2}, tmin=0.0, tmax=479 / raw.info["sfreq"],
                    baseline=None, preload=True, reject_by_annotation=False, on_missing="ignore", verbose=False)
    X = ep.get_data(copy=True)                      # (n, ch, 480)
    y = ep.events[:, 2].astype(np.int64) - 1        # use ep.events (kept epochs), NOT the original events
    onsets = ep.events[:, 0] / raw.info["sfreq"]
    return X, y, onsets


def load_subject(subject):
    files = eegbci.load_data(subject, RUNS, path=MNE_PATH, update_path=False, verbose=False)
    Xs, ys, runs, onsets = [], [], [], []
    for run, f in zip(RUNS, files):
        raw = mne.io.read_raw_edf(f, preload=True, verbose=False)
        if raw.info["sfreq"] != SFREQ:
            raise ValueError(f"S{subject} run {run} sfreq {raw.info['sfreq']}")
        eegbci.standardize(raw)
        raw.set_montage(mne.channels.make_standard_montage("standard_1005"))
        raw.set_eeg_reference("average", projection=False, verbose=False)
        raw.filter(L_FREQ, H_FREQ, fir_design="firwin", verbose=False)
        X, y, on = epochs_from_raw(raw)
        Xs.append(X * 1e6); ys.append(y); runs.append(np.full(len(y), run)); onsets.append(on)
    return dict(X=np.concatenate(Xs).astype(np.float32), y=np.concatenate(ys), run=np.concatenate(runs),
                onset_s=np.concatenate(onsets), ch_names=np.array(raw.ch_names))


def cache_path(subject):
    return CACHE_DIR / f"S{subject:03d}.npz"


def skipped_path():
    return CACHE_DIR / "skipped.json"


def read_skipped():
    p = skipped_path()
    return json.loads(p.read_text()) if p.exists() else {}


def prepare_subject(subject):
    """Load + cache one subject (skip if cached). Returns True if usable, False if it failed to load."""
    p = cache_path(subject)
    if p.exists():
        return True
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        d = load_subject(subject)
    except Exception as e:  # recorded, not hidden
        sk = read_skipped()
        sk[str(subject)] = f"{type(e).__name__}: {e}"
        skipped_path().write_text(json.dumps(sk, indent=1))
        print(f"[data] SKIPPED subject {subject}: {e}", flush=True)
        return False
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez(tmp, **d)
    tmp.replace(p)
    return True


def prepare_all():
    sp = get_splits()
    subs = sorted(sp["train"] + sp["val"] + sp["test"])
    for i, s in enumerate(subs):
        ok = prepare_subject(s)
        print(f"[data] subject {s} {'ok' if ok else 'SKIPPED'} ({i + 1}/{len(subs)})", flush=True)
    return sorted(int(k) for k in read_skipped() if int(k) in subs)


def load_cached(subject):
    z = np.load(cache_path(subject))
    return {k: z[k] for k in z.files}


def load_split(name):
    """-> X_uv (float32), y, subject, run, onset_s; concatenated in ascending subject order."""
    subs = sorted(get_splits()[name])
    Xs, ys, ss, rs, os_ = [], [], [], [], []
    ref = None
    for s in subs:
        if not cache_path(s).exists():
            continue   # subject failed to load (recorded in skipped.json)
        d = load_cached(s)
        if ref is None:
            ref = d["ch_names"]
        assert list(d["ch_names"]) == list(ref), f"S{s} channel names differ"
        Xs.append(d["X"]); ys.append(d["y"]); rs.append(d["run"]); os_.append(d["onset_s"])
        ss.append(np.full(len(d["y"]), s))
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss), np.concatenate(rs), np.concatenate(os_))


def load_ch_names():
    sp = get_splits()
    for s in sorted(sp["train"] + sp["val"] + sp["test"]):
        if cache_path(s).exists():
            return [str(c) for c in load_cached(s)["ch_names"]]
    raise RuntimeError("no cached subject")


def compute_scale_uv(X_train_uv):
    """Std over ALL training-subject values (training subjects only)."""
    return float(np.std(X_train_uv.astype(np.float64)))


def to_input(X_uv, scale_uv):
    """Normalized model input (n, 1, 64, 480) float32."""
    return (X_uv / scale_uv).astype(np.float32)[:, None]

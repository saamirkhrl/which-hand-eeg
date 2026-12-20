"""Band-pass helpers (SPEC section 7)."""
import scipy.signal

from .config import SFREQ


def bandpass(X, lo, hi, sfreq=SFREQ):
    sos = scipy.signal.butter(4, [lo, hi], btype="bandpass", fs=sfreq, output="sos")
    return scipy.signal.sosfiltfilt(sos, X, axis=-1)


def remove_band(X, lo, hi, sfreq=SFREQ):
    return X - bandpass(X, lo, hi, sfreq)

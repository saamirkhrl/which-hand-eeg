"""Constants from SPEC.md section 1."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Debug mode: tiny run that never writes to results/ or web/data/.
DEBUG = os.environ.get("NEUROAI_DEBUG") == "1"

SFREQ = 160.0
RUNS = [4, 8, 12]                 # imagined left vs right fist
EVENT_ID = {"T1": 1, "T2": 2}     # T1 = left fist, T2 = right fist; label = code - 1 -> 0 left, 1 right
CLASS_NAMES = ["left", "right"]
L_FREQ, H_FREQ = 4.0, 40.0        # FIR bandpass for model input
TMIN, N_SAMPLES = 0.0, 480        # 0.0 .. 2.99375 s after cue (tmax = 479/160)
N_CHANNELS = 64
SEED_MAIN = 0
SEEDS_SWEEP = [0, 1, 2, 3, 4]
BATCH_SIZE = 64
LR = 1e-3
MAX_EPOCHS = 150
PATIENCE = 20
N_THREADS = 12
BOOT_N, BOOT_SEED = 10000, 0
BANDS = {"theta": (4, 8), "mu": (8, 13), "low_beta": (13, 20), "high_beta": (20, 30), "low_gamma": (30, 40)}
MOTOR_STRIP = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
               "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]   # 21 of 64 channels
DISPLAY_CHANNELS = ["FC3", "C3", "CP3", "Cz", "FC4", "C4", "CP4", "Pz"]
PACK_SHUFFLE_SEED = 7
# SPEC section 12 (eye-movement control)
EYE_PAIRS = [("F7", "F8"), ("AF7", "AF8"), ("FT7", "FT8")]
FRONTAL = ["Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6",
           "F8", "FT7", "FT8"]
DISPLAY_CHANNELS_MOTOR = ["FC3", "C3", "CP3", "Cz", "FC4", "C4", "CP4", "CPz"]
MNE_PATH = os.environ.get("NEUROAI_MNE_PATH", r"C:\box\work\neuroai\data\mne")
CACHE_DIR = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
WEB_DATA = ROOT / "web" / "data"

SPLITS_PATH = ROOT / "train" / "splits.json"

if DEBUG:
    # scratch outputs only; the subject cache is shared (it holds valid per-subject data)
    MAX_EPOCHS = 2
    SEEDS_SWEEP = [0, 1]
    RESULTS = ROOT / "debug_out" / "results"
    FIGURES = RESULTS / "figures"
    WEB_DATA = ROOT / "debug_out" / "web_data"

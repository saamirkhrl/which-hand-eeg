# SPEC: "Which hand is this brain imagining?"

Single source of truth for the build. Workers transcribe this; they do not invent logic.
If something here is wrong or missing, STOP and report it to the manager instead of improvising.

## 0. Layout and machines

Mac repo (code lives here, small artifacts only): `/Users/samir/Documents/neuroai-hackathon`

```
SPEC.md                 (manager)
train/splits.json       (manager, fixed; do not edit)
train/__init__.py       (empty)
train/config.py         constants from this spec
train/data.py           load/preprocess/cache/load splits
train/model.py          EEGNet + max-norm
train/stats.py          bootstrap CI, Wilson, binomial, ranks/shares
train/signal_tools.py   bandpass, remove_band
train/train.py          training loop (one seed)
train/evaluate.py       metrics from checkpoint (+ --check)
train/baselines.py      chance + CSP+LDA
train/neuro.py          ERD maps, ablations, saliency
train/export.py         ONNX + web trial pack + per-trial maps
train/figures.py        all figures
train/run_all.py        orchestrates everything, resumable
train/run_all.cmd       detached launcher for the PC
tests/test_*.py         pytest (section 9)
requirements.txt, .gitignore
results/                metrics.json, model.pt, model.onnx, figures/*.png, logs (copied back from PC)
web/data/               generated trial pack (written by train/export.py)
web/ (rest), tools/     demo + headless check (T2)
README.md, SUBMISSION.md, EXPLAIN.md (T2)
```

PC (heavy compute): `ssh simran-admin` (cmd.exe; use `powershell -NoProfile -Command` for PowerShell).
- Work dir `C:\box\work\neuroai`. Venv already exists: `C:\box\work\neuroai\.venv` with torch 2.16.0+cpu, mne 1.13.2, scikit-learn 1.10.0, onnx 1.24.0, onnxruntime 1.32.0, scipy, numpy, matplotlib, pytest.
- Dataset is (being) pre-downloaded to `C:\box\work\neuroai\data\mne` by the manager (log: `prefetch.log`). Always pass `path=r"C:\box\work\neuroai\data\mne"` (config `MNE_PATH`, overridable with env var `NEUROAI_MNE_PATH`) and `update_path=False` to `eegbci.load_data`.
- Sync code Mac -> PC with `scp -r train tests requirements.txt simran-admin:C:/box/work/neuroai/`. Copy results back with scp. Never copy `data/` to the Mac.
- CPU only (`torch.set_num_threads(12)`). The GPU belongs to another job: never touch processes you did not start.
- All paths in code are relative to the repo root (`Path(__file__).resolve().parents[1]`), so the same code runs on Mac and PC.

## 1. Config constants (`train/config.py`)

```python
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
MOTOR_STRIP = ["FC5","FC3","FC1","FCz","FC2","FC4","FC6","C5","C3","C1","Cz","C2","C4","C6",
               "CP5","CP3","CP1","CPz","CP2","CP4","CP6"]   # 21 of 64 channels
DISPLAY_CHANNELS = ["FC3", "C3", "CP3", "Cz", "FC4", "C4", "CP4", "Pz"]
PACK_SHUFFLE_SEED = 7
MNE_PATH = os.environ.get("NEUROAI_MNE_PATH", r"C:\box\work\neuroai\data\mne")
CACHE_DIR = ROOT / "data" / "cache"
RESULTS = ROOT / "results"; FIGURES = RESULTS / "figures"; WEB_DATA = ROOT / "web" / "data"
```

## 2. Data (`train/data.py`)

Splits: read `train/splits.json` (keys `excluded`, `train`, `val`, `test`). 66 / 16 / 21 subjects, disjoint, excluded = [38, 88, 89, 92, 100, 104] (88/92/100 are recorded at 128 Hz; 104 has broken runs; 38 and 89 are commonly excluded in prior work for recording problems; the pipeline must still verify sfreq and record any subject that fails to load in `subjects_skipped_on_load`).

Per run (never concatenate runs before filtering):

```python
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
        if raw.info["sfreq"] != SFREQ: raise ValueError(f"S{subject} run {run} sfreq {raw.info['sfreq']}")
        eegbci.standardize(raw)
        raw.set_montage(mne.channels.make_standard_montage("standard_1005"))
        raw.set_eeg_reference("average", projection=False, verbose=False)
        raw.filter(L_FREQ, H_FREQ, fir_design="firwin", verbose=False)
        X, y, on = epochs_from_raw(raw)
        Xs.append(X * 1e6); ys.append(y); runs.append(np.full(len(y), run)); onsets.append(on)
    return dict(X=np.concatenate(Xs).astype(np.float32), y=np.concatenate(ys), run=np.concatenate(runs),
                onset_s=np.concatenate(onsets), ch_names=np.array(raw.ch_names))
```

Cache each subject to `data/cache/S{subject:03d}.npz` (skip if it exists, so the pipeline resumes). Assert all subjects share the same 64 `ch_names` order. Trial order inside a subject = run order then onset order.

`load_split(name) -> X_uv (float32), y, subject, run, onset_s` concatenating cached subjects of that split in ascending subject order.

Normalization: `scale_uv = float(np.std(X_train_uv.astype(np.float64)))` over ALL training-subject values. Model input `x = X_uv / scale_uv`, shape (n, 1, 64, 480), float32. The same `scale_uv` (from training subjects only) is used for val, test, baselines-on-network, the web pack. Store it in the checkpoint and metrics.json.

## 3. Model (`train/model.py`) - EEGNet-8,2 (Lawhern et al. 2018). Verified: 2610 parameters, ONNX export works.

```python
class EEGNet(nn.Module):
    def __init__(self, n_ch=64, n_times=480, n_classes=2, F1=8, D=2, F2=16, k1=64, k2=16, p=0.25):
        super().__init__()
        self.pad1 = nn.ZeroPad2d((k1 // 2 - 1, k1 // 2, 0, 0))
        self.conv1 = nn.Conv2d(1, F1, (1, k1), bias=False)            # temporal filters (learned band-pass)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)  # spatial filters
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4)); self.drop1 = nn.Dropout(p)
        self.pad2 = nn.ZeroPad2d((k2 // 2 - 1, k2 // 2, 0, 0))
        self.sep_depth = nn.Conv2d(F1 * D, F1 * D, (1, k2), groups=F1 * D, bias=False)
        self.sep_point = nn.Conv2d(F1 * D, F2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8)); self.drop2 = nn.Dropout(p)
        self.act = nn.ELU()
        self.classifier = nn.Linear(F2 * (n_times // 32), n_classes)   # 16*15 = 240 -> 2
    def forward(self, x):
        x = self.bn1(self.conv1(self.pad1(x)))
        x = self.drop1(self.pool1(self.act(self.bn2(self.depthwise(x)))))
        x = self.sep_point(self.sep_depth(self.pad2(x)))
        x = self.drop2(self.pool2(self.act(self.bn3(x))))
        return self.classifier(torch.flatten(x, 1))                    # logits

def apply_max_norm(model):
    with torch.no_grad():
        model.depthwise.weight.copy_(torch.renorm(model.depthwise.weight, p=2, dim=0, maxnorm=1.0))
        model.classifier.weight.copy_(torch.renorm(model.classifier.weight, p=2, dim=0, maxnorm=0.25))
```

## 4. Training (`train/train.py`, function `train_one(seed) -> (model, history, info)`)

```python
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True); torch.set_num_threads(N_THREADS)

set_seed(seed); model = EEGNet(); opt = torch.optim.Adam(model.parameters(), lr=LR); lossf = nn.CrossEntropyLoss()
g = torch.Generator().manual_seed(seed)
best = (inf, None, -1); bad = 0
for epoch in range(1, MAX_EPOCHS + 1):
    model.train(); perm = torch.randperm(n_train, generator=g)
    for i in range(0, n_train, BATCH_SIZE):
        idx = perm[i:i + BATCH_SIZE]
        opt.zero_grad(); loss = lossf(model(xtr[idx]), ytr[idx]); loss.backward(); opt.step(); apply_max_norm(model)
    # eval mode, no grad: train_loss/train_acc (full train set), val_loss/val_acc
    history.append(dict(epoch=epoch, train_loss=..., train_acc=..., val_loss=..., val_acc=...))
    if val_loss < best[0] - 1e-4: best = (val_loss, copy.deepcopy(model.state_dict()), epoch); bad = 0
    else: bad += 1
    if bad >= PATIENCE: break
model.load_state_dict(best[1])
```
No augmentation, no LR schedule, no class weights. Test subjects are never loaded during training. Model selection uses val loss only.

Checkpoint `results/model.pt` (seed 0): `torch.save(dict(state_dict=..., scale_uv=float, ch_names=list, seed=int, best_epoch=int, epochs_run=int, n_params=int), path)`; load with `torch.load(path, weights_only=True)`. Sweep seeds save `results/sweep/model_seed{s}.pt` and `results/sweep/history_seed{s}.json`. Seed 0 history -> `results/history.json`. A seed whose checkpoint already exists is skipped (resume).

## 5. Evaluation (`train/evaluate.py`) and stats (`train/stats.py`)

Predictions: `model.eval()`, no grad, batch 256, `probs = softmax(logits)`, `pred = argmax`.

```python
def subject_bootstrap_ci(correct, total, n_boot=BOOT_N, seed=BOOT_SEED):
    c, n = np.asarray(correct, float), np.asarray(total, float)
    idx = np.random.default_rng(seed).integers(0, len(c), size=(n_boot, len(c)))
    accs = c[idx].sum(1) / n[idx].sum(1)
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]

def wilson_ci(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]

def binom_p_greater(k, n): return float(scipy.stats.binomtest(k, n, 0.5, alternative="greater").pvalue)

def ranks_desc(values, names):      # 1-based rank, highest value = rank 1, ties by order of appearance (stable)
    order = np.argsort(-np.asarray(values), kind="stable"); r = np.empty(len(values), int); r[order] = np.arange(1, len(values) + 1)
    return dict(zip(names, r.tolist()))

def strip_share(values, names, strip=MOTOR_STRIP):
    v = np.clip(np.asarray(values, float), 0, None); tot = v.sum()
    return float(v[[names.index(c) for c in strip]].sum() / tot) if tot > 0 else 0.0
```

Test section: pooled trial accuracy over all 21 test subjects; `ci95_subject_bootstrap` from per-subject (correct, total); `ci95_wilson` on pooled; confusion `[[true_left_pred_left, true_left_pred_right], [true_right_pred_left, true_right_pred_right]]`; balanced accuracy = mean of per-class recall; per-subject list with `binom_p_greater`; summary mean/std(ddof=0)/median/min/max of per-subject accuracy and `n_above_chance_p05` = count with p < 0.05. Also train accuracy (training subjects, eval mode) and val accuracy.

`python -m train.evaluate --check` recomputes the `model` (val/train acc) and `test` sections from `results/model.pt` and compares to `results/metrics.json`: ints and confusion must be equal, floats within 1e-9. Prints `REPRODUCED` and exits 0, else prints the differing keys and exits 1.

## 6. Baselines (`train/baselines.py`)

- Chance: majority class among training trials (ties -> "left"), accuracy of always predicting it on the test trials.
- CSP+LDA: on `X_uv` (float64) bandpassed 8-30 Hz with `bandpass()` (section 7), full 0-3 s window. `Pipeline([("csp", mne.decoding.CSP(n_components=6, reg="ledoit_wolf", log=True, norm_trace=False)), ("lda", LinearDiscriminantAnalysis())])`, fit on TRAIN subjects only, score on test; same pooled accuracy, subject-bootstrap CI and per-subject mean as the network. No tuning.

## 7. Neuroscience analysis (`train/signal_tools.py`, `train/neuro.py`)

```python
def bandpass(X, lo, hi, sfreq=SFREQ):
    sos = scipy.signal.butter(4, [lo, hi], btype="bandpass", fs=sfreq, output="sos")
    return scipy.signal.sosfiltfilt(sos, X, axis=-1)
def remove_band(X, lo, hi, sfreq=SFREQ): return X - bandpass(X, lo, hi, sfreq)
```

A. Physiology ERD map (no model; TRAINING subjects only, from `X_uv`): for band b in {mu (8,13), beta (13,30)}: per subject `lp = log(var(bandpass(X)[..., 80:480], axis=-1))` (0.5-3 s), `d_s = mean(lp[y==1], 0) - mean(lp[y==0], 0)` (right minus left, per channel); `D = mean_s d_s`. Report `D[C3]`, `D[C4]`, `lateralization_index = D[C4] - D[C3]`, `frac_subjects_LI_positive` = fraction of training subjects with `d_s[C4] - d_s[C3] > 0`, and the full 64-vector. Textbook expectation: right-hand imagery lowers mu power over the LEFT motor cortex (C3) and vice versa, so `D[C3] < 0 < D[C4]`.

B. Model ablations on the 21 TEST subjects (normalized input, eval mode). `p_true` = softmax prob of the true class. Baseline `acc0`, `p0 = mean p_true`.
- Band importance: for each band, input `x - bandpass(x, lo, hi)` on all channels -> `acc_drop = acc0 - acc`, `p_true_drop = p0 - mean p_true`.
- Whole-channel importance: for each channel c, set channel c to 0 -> `p_true_drop[c]` (64-vector).
- Mu channel importance: precompute `xb = bandpass(x, 8, 13)`; for each c: `x2 = x.copy(); x2[:, :, c, :] -= xb[:, :, c, :]` -> `p_true_drop[c]`.
For each 64-vector report `top5` (names, by descending value), `C3_rank`, `C4_rank` (via `ranks_desc`), `motor_strip_share` (via `strip_share`; chance share = 21/64 = 0.328), and the full vector.

C. Gradient x input saliency (TEST trials): `x.requires_grad_(True)`; `logits = model(x)`; select logit of the PREDICTED class per trial; `.sum().backward()`; `s = (x.grad * x).abs().sum(-1)[:, 0, :]` -> (n, 64); per-trial normalize `s / s.max(1, keepdims=True)`. Global map = mean of per-trial maps, then divide by its max. Report top5, ranks, share like B.

D. Pre-registered criteria (stored as booleans; the write-up must report them as they come out):
- `erd_matches_textbook`: mu `D[C3] < 0` and `D[C4] > 0`.
- `model_mu_matches`: mu channel importance `motor_strip_share >= 0.5` and `min(C3_rank, C4_rank) <= 10`.
- `rhythm_band_most_important`: band with largest `p_true_drop` is one of mu, low_beta, high_beta.

## 8. Export (`train/export.py`)

ONNX: `torch.onnx.export(model.eval(), (torch.zeros(1,1,64,480),), "results/model.onnx", input_names=["x"], output_names=["logits"], dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)` (verified working on the PC). Copy to `web/data/model.onnx`. Parity: onnxruntime vs torch probs on the 42 pack trials, `max_abs_diff < 1e-5`, stored as `export.onnx_max_abs_diff_probs`.

Trial pack (no cherry-picking): for each test subject in ascending order, take the FIRST left trial and the FIRST right trial in trial order (run, then onset) -> 42 trials. Shuffle that list with `np.random.default_rng(PACK_SHUFFLE_SEED).permutation(42)`; that order is the play order.
- `web/data/trials.bin`: float32 little-endian, C order, shape [42, 64, 480], exactly the normalized model input (`X_uv / scale_uv`). Size must be 5,160,960 bytes.
- `web/data/maps/trial_{i:02d}.png` (i = position in play order): per-trial grad x input saliency topomap (section 7C), 2.2 x 2.2 inch at dpi 100, white background, `cmap="Reds"`, `vlim=(0, 1)`, sensors shown, C3 and C4 marked with the mask (below), no title.
- `web/data/erd_mu.png`: physiology mu map D (section 7A), `cmap="RdBu_r"`, symmetric vlim `(-m, m)`, m = max |D|, C3/C4 marked, 3 x 3 inch dpi 100.
- `web/data/model_mu.png`: model mu channel importance (section 7B), `cmap="Reds"`, vlim `(0, max)`, C3/C4 marked, same size.
- Topomaps: `info = mne.create_info(ch_names, SFREQ, "eeg"); info.set_montage("standard_1005")`; `mne.viz.plot_topomap(values, info, axes=ax, show=False, cmap=..., vlim=..., contours=0, sensors=True, mask=np.array([n in ("C3", "C4") for n in ch_names]), mask_params=dict(marker="o", markerfacecolor="w", markeredgecolor="k", markersize=7))`.
- `web/data/trials.json`:
```json
{
  "version": 1, "sfreq": 160, "n_channels": 64, "n_samples": 480, "tmin": 0.0,
  "ch_names": ["...64 names..."],
  "class_names": ["left", "right"],
  "display_channels": ["FC3","C3","CP3","Cz","FC4","C4","CP4","Pz"],
  "display_channel_idx": [/* indices into ch_names */],
  "model": {"file": "model.onnx", "input_name": "x", "output_name": "logits", "input_shape": [1, 1, 64, 480]},
  "bin": {"file": "trials.bin", "dtype": "float32", "byteorder": "little", "shape": [42, 64, 480]},
  "test_summary": {"accuracy": 0.0, "ci95": [0.0, 0.0], "n_subjects": 21, "n_trials": 0, "csp_lda_accuracy": 0.0},
  "maps": {"erd_mu": "erd_mu.png", "model_mu": "model_mu.png"},
  "trials": [
    {"i": 0, "subject": 11, "run": 4, "onset_s": 0.0, "label": 0, "label_name": "left",
     "probs": [0.0, 0.0], "pred": 0, "correct": true, "map": "maps/trial_00.png"}
  ]
}
```
`probs` are the torch softmax probs (float, 6 decimals), `pred`/`correct` from them; `test_summary` copied from metrics.json (`csp_lda_accuracy` from baselines).

`results/metrics.json` (single source of truth for every number in the docs):
```
generated_utc, data{n_subjects_used, excluded, subjects_skipped_on_load, n_trials{train,val,test},
  class_counts{train,val,test: [left,right]}, sfreq, window_s:[0,3], band_hz:[4,40], scale_uv},
splits{train,val,test},
model{name:"EEGNet-8,2", n_params, seed, best_epoch, epochs_run, train_accuracy, val_accuracy, val_loss},
test{accuracy, n_correct, n_trials, balanced_accuracy, ci95_subject_bootstrap, ci95_wilson, confusion,
  per_subject[{subject,n,correct,accuracy,p_binom}], per_subject_summary{mean,std,median,min,max,n_above_chance_p05}},
baselines{chance_majority{class,accuracy}, csp_lda{accuracy, ci95_subject_bootstrap, per_subject_mean, n_components:6, band_hz:[8,30]}},
neuro{erd{mu{C3,C4,lateralization_index,frac_subjects_LI_positive,values}, beta{...}},
  band_importance{<band>{acc_drop,p_true_drop}}, channel_importance_all{top5,C3_rank,C4_rank,motor_strip_share,values},
  channel_importance_mu{...}, saliency_grad_x_input{...}, criteria{erd_matches_textbook, model_mu_matches, rhythm_band_most_important}},
export{onnx_max_abs_diff_probs, pack_trials:42, pack_bytes},
seed_sweep{seeds, test_accuracy[], val_accuracy[], mean, std}     # added last; main model is ALWAYS seed 0, never best-of
```

Figures (`train/figures.py`, `results/figures/`, dpi 150, matplotlib Agg): `training_curves.png` (loss and acc, train vs val, best epoch line), `confusion.png`, `per_subject.png` (sorted bars, dashed 50% line, dotted line at pooled accuracy), `band_importance.png` (p_true_drop per band), `erd_mu_physiology.png`, `erd_beta_physiology.png`, `model_mu_importance.png`, `model_channel_importance.png`, `model_saliency.png`, `side_by_side.png` (two topomaps: "Brain data: mu power, right minus left (training people)" | "Model: mu-band channel importance (test people)").

## 9. Orchestration and tests

`train/run_all.py` steps, each skipped if its output exists (resumable), logging to stdout: prepare data (all 103 subjects) -> train seed 0 -> evaluate -> baselines -> neuro -> export -> figures -> write metrics.json -> seeds 1..4 (train + test accuracy only) -> merge seed_sweep into metrics.json -> write `results/DONE`.
`train/run_all.cmd`: `call C:\box\bin\boxenv.cmd`, `cd /d C:\box\work\neuroai`, `.venv\Scripts\python -m train.run_all >> results\run_all.log 2>&1`. Launch detached as a SYSTEM scheduled task (`schtasks /create /tn neuroai-train /tr C:\box\work\neuroai\train\run_all.cmd /sc once /st 00:00 /ru SYSTEM /f` then `schtasks /run /tn neuroai-train`); delete that task when done (`schtasks /delete /tn neuroai-train /f`). Do not register it with the box supervisor.

pytest (`tests/`), all must pass on the PC (`.venv\Scripts\python -m pytest -q tests`):
1. `test_splits`: train/val/test sizes 66/16/21; pairwise disjoint; union == {1..109} - excluded; no excluded id present.
2. `test_model_shape`: `EEGNet()(torch.randn(5,1,64,480)).shape == (5, 2)`; parameter count == 2610.
3. `test_max_norm`: fill depthwise and classifier weights with 10.0, `apply_max_norm`; every depthwise filter L2 norm (over dims 1..3) <= 1.0 + 1e-6, every classifier row norm <= 0.25 + 1e-6.
4. `test_epochs_from_raw`: RawArray, 64 eeg channels named `ch0..ch63`, sfreq 160, 30 s (4800 samples), data[c, i] = i (all channels). Annotations onsets [0, 4.2, 8.4, 12.6, 28.0], durations 4.1, descriptions [T0, T1, T0, T2, T1]. Expect X shape (2, 64, 480); y == [0, 1]; X[0,0,0] == 672; X[0,0,479] == 1151; X[1,5,0] == 2016; the T1 at 28.0 s is dropped (not enough data).
5. `test_wilson`: `wilson_ci(50, 100)` == approx [0.4038, 0.5962] (abs 1e-4).
6. `test_bootstrap`: correct [10,10,10] / total [10,10,10] -> [1.0, 1.0]; correct [10, 0] / total [10, 10] -> [0.0, 1.0].
7. `test_remove_band`: t = arange(480)/160, x = sin(2*pi*10t) + sin(2*pi*25t), shape (1,1,480); y = remove_band(x, 8, 13); |rfft| at bin 30 (10 Hz) of y / of x < 0.1; at bin 75 (25 Hz) ratio within [0.9, 1.1].
8. `test_ranks_share`: `ranks_desc([0.1, 0.5, 0.3], ["a","b","c"]) == {"a":3,"b":1,"c":2}`; `strip_share` with values 1.0 on the 21 strip channels and 0 elsewhere (64 names: MOTOR_STRIP + 43 others) == 1.0; with all values -1 -> 0.0.
9. `test_artifacts` (skip if `results/metrics.json` missing): required keys present; `0 <= accuracy <= 1`; `ci95_subject_bootstrap[0] <= accuracy <= ci95_subject_bootstrap[1]`; `metrics.splits` equals splits.json; set of per_subject subjects == test split; `n_trials == sum(per_subject n)`; confusion sum == n_trials.
10. `test_onnx_parity` (skip if `results/model.onnx` missing): onnxruntime vs torch (checkpoint) on `torch.randn(4,1,64,480)` generator seed 0, max abs diff of logits < 1e-4.
11. `test_pack` (skip if `web/data/trials.json` missing): 42 trials, 2 per test subject (one left, one right), all subjects in test split, `trials.bin` size 5,160,960, every `map` file exists.

## 10. Web demo (`web/index.html`, `web/style.css`, `web/app.js`; no build step, no framework)

- ONNX Runtime Web from jsDelivr pinned: `https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.js`, `ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/"`, execution provider `wasm`. If session creation or a run throws, fall back to `trials[i].probs` and set mode `"precomputed"` (show a small "precomputed" tag). Load `data/trials.json`, then `data/trials.bin` via `fetch().arrayBuffer()` -> `Float32Array`; trial i = slice `[i*64*480, (i+1)*64*480)`.
- Softmax in JS on the 2 logits. For every trial compare to `trials[i].probs`; keep `maxProbDiff`.
- Layout (one screen at 1280x800, tight padding, light theme): header line = title "Which hand is this brain imagining?" + ONE short intro sentence + ONE small line "Not a medical device. Replay of recorded research data (PhysioNet EEGBCI)." Left (wide): EEG trace canvas with the 8 display channels stacked, labels on the left, a cue marker at t=0, time axis 0-3 s; below it the ball track. Right column: prediction bar (LEFT <-> RIGHT, filled toward predicted side, confidence %), "Truth: left/right" + check/cross, running score "k / n correct", line "Full held-out test: A% (95% CI L-U) on 21 people it never saw; CSP+LDA: B%", per-trial map image with caption "Where the model looked (this trial)". Bottom strip: `erd_mu.png` captioned "Brain data: mu (8-13 Hz) power, right minus left" and `model_mu.png` captioned "Model: which channels matter in the mu band". Controls: Play/Pause, Next, speed 1x/4x. Footer: trial "subject S, run R" and the mode tag.
- Per-trial timeline at 1x: sweep-draw the 3.0 s of traces left to right over 3.0 s (each trace = channel data, offset vertically, scaled by a single global factor = 1 / (6 * median abs value over all displayed channels of all trials)), then reveal for 1.5 s: prediction bar animates, ball slides from center to `x = (pRight - pLeft) * halfWidth`, the goal on the TRUE side is highlighted, truth + score update, map image swaps in. Then next trial; loop back to 0 after 42.
- Ball view: a horizontal track with "L" and "R" goals at the ends, a ball; "hit" if the ball ends on the true side.
- URL params: `?fast=1` -> 30 ms sweep + 30 ms reveal, play all 42 once then stop on the last trial. Always expose `window.__demo = {ready, mode, nTrials, played, correct, maxProbDiff, done}` (`correct` counts the page's own predictions; `ready` true after model + data load).
- Zero console errors and zero page errors in normal operation. No favicon 404: include `<link rel="icon" href="data:,">`.

Headless check (`tools/web_check.mjs`, Node + Playwright installed OUTSIDE the repo, e.g. `npm i playwright` in a scratch dir and run with `NODE_PATH`): serve `web/` with `python3 -m http.server 8765 --directory web` (kill it after), open `http://localhost:8765/?fast=1` at 1280x800 headless, wait for `__demo.done` (timeout 120 s), assert: no console errors/page errors, `mode == "onnx"`, `nTrials == 42`, `played == 42`, `maxProbDiff < 1e-3`, `correct ==` count of `trials[].correct` in trials.json. Save `results/demo.png`. Print a one-line JSON summary.

## 11. Docs (README.md, SUBMISSION.md, EXPLAIN.md)

Every number comes from `results/metrics.json` (rounded: accuracies to 1 decimal %, CIs too). No number may appear that is not in metrics.json or this spec.
- README.md: what it is (2-3 lines), results table (EEGNet vs CSP+LDA vs chance: accuracy + 95% subject-bootstrap CI, test = 21 unseen people), per-subject spread, seed sweep, neuroscience check (the 3 criteria results, C3/C4 values, `side_by_side.png`), how to run (train on PC, demo `python3 -m http.server --directory web`), file layout, limits, acknowledgements.
- SUBMISSION.md, Devpost sections: Description (inspiration, problem); Neuroscience and AI Connection; Methodology; Potential Impact (assistive control for people with paralysis; honest limits: offline replay, imagined fist only, 2 classes, lab 64-channel gel EEG, about 45 trials per person, some people's signals are near chance); Acknowledgements.
- EXPLAIN.md: plain-words walkthrough so the entrant can explain every part: EEG; the dataset; mu rhythm and ERD (why C3/C4 and why opposite side); each preprocessing step and why; EEGNet layer by layer; training and why split by person; what accuracy, CI, confusion matrix, per-subject spread mean; CSP+LDA; ablation and saliency; how the demo works (ONNX in the browser); likely judge questions with short answers.
- Acknowledgements (all three docs or linked): PhysioNet EEG Motor Movement/Imagery Dataset (Schalk et al. 2004, BCI2000, IEEE TBME 51(6):1034-1043; Goldberger et al. 2000, Circulation 101(23):e215-e220), with its license as stated on https://physionet.org/content/eegmmidb/1.0.0/ (check the page); EEGNet (Lawhern et al. 2018, J. Neural Eng. 15(5):056013); Pfurtscheller & Lopes da Silva 1999 (Clin. Neurophysiol. 110(11):1842-1857) for ERD/ERS; MNE-Python (Gramfort et al. 2013, Front. Neurosci. 7:267), PyTorch, scikit-learn, NumPy, SciPy, Matplotlib, ONNX / ONNX Runtime (Web); "Claude Code (Anthropic) was used as a coding assistant".
- Voice: sounds like a high school student wrote it: casual, specific, short sentences. No hype, no filler, no stock phrases ("revolutionize", "cutting-edge", "seamless", "delve", "game-changer", "in today's world"), no em dashes (use hyphens or rephrase), plain ASCII. No claims not backed by metrics.json. Do not state facts about the entrant (no age, school, backstory, feelings); neutral or project-focused wording. One HTML comment `<!-- entrant: add your own one-line reason here if you want -->` is allowed in the Inspiration section.

## 12. ADDENDUM (manager, after first results): eye-movement control

Why: on the first run the 64-channel model scored 79.8% on test, but its gradient x input saliency top 5 is F7, AF8, F8, FT7, FT8 and whole-channel ablation puts F7/F8/AF8 in the top 5. Those sit next to the eyes. In this dataset the target appears on the left or right of the screen, so people likely glance toward it; horizontal eye movements show up at F7/F8. Removing any single frequency band barely changes accuracy (all drops < 1%). So the model may partly be an eye-movement detector. The controls below measure that. All rules here are fixed BEFORE seeing their results.

12.1 Eye-proxy baseline (`train/baselines.py`, `eye_proxy_lda`): pairs `EYE_PAIRS = [("F7","F8"), ("AF7","AF8"), ("FT7","FT8")]`. For each pair `bip = X_uv[:, i, :] - X_uv[:, j, :]` (n, 480); downsample by averaging non-overlapping blocks of 10 samples -> (n, 48); concatenate the 3 pairs -> (n, 144). `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`, fit on TRAIN subjects, score on test. Store `baselines.eye_proxy_lda = {accuracy, ci95_subject_bootstrap, per_subject_mean, pairs, n_features: 144}`.

12.2 Region zeroing on the 64-channel model (`train/neuro.py`): `FRONTAL = ["Fp1","Fpz","Fp2","AF7","AF3","AFz","AF4","AF8","F7","F5","F3","F1","Fz","F2","F4","F6","F8","FT7","FT8"]` (19; assert all exist in ch_names). Test accuracy with those channels set to 0 -> `neuro.frontal_zeroed_accuracy`; with the 21 MOTOR_STRIP channels set to 0 -> `neuro.motor_zeroed_accuracy`.

12.3 Motor-only model: identical pipeline (same splits, filter, window, hyperparameters, training loop, early stopping, seed 0 main + seeds 1..4 sweep) but input = only the 21 MOTOR_STRIP channels, in MOTOR_STRIP order: `EEGNet(n_ch=21)`, `scale_motor = std of training-subject X_uv[:, motor_idx]` (float64). Checkpoint `results/model_motor.pt` (same keys + `ch_names` = MOTOR_STRIP), sweep `results/sweep/model_motor_seed{s}.pt`, history `results/history_motor.json`, ONNX `results/model_motor.onnx` (input `x` [n,1,21,480]). Run the section 7B/7C analyses on it (band importance, whole-channel, mu-channel, grad x input; 21-vectors; ranks among 21). metrics.json gets a top-level `motor` key with the same sub-schema as the main model: `motor.model{...}`, `motor.test{...}` (full test section schema), `motor.neuro{band_importance, channel_importance_all, channel_importance_mu, saliency_grad_x_input, criteria}`, `motor.seed_sweep{...}`. `motor.neuro.criteria`: `c3_or_c4_top5_mu` = C3 or C4 in the top 5 of mu channel importance; `c3_or_c4_top5_saliency` = same for grad x input; `rhythm_band_most_important` as in 7D. (`motor_strip_share` is trivially 1 here; still store it.) `evaluate --check` must also reproduce `motor.model` and `motor.test` from `results/model_motor.pt`.

12.4 Pre-registered demo/headline rule, stored as `metrics.decision = {use_motor_model_for_demo: bool, rule: "motor.test.accuracy > baselines.csp_lda.accuracy and motor.test.ci95_subject_bootstrap[0] > 0.5"}`. If true, the web pack (section 8) is built from the motor model: same selection of 42 trials, `n_channels: 21`, `ch_names` = MOTOR_STRIP, `display_channels = ["FC3","C3","CP3","Cz","FC4","C4","CP4","CPz"]`, `trials.bin` shape [42, 21, 480] (1,693,440 bytes), `model.input_shape` [1,1,21,480], `web/data/model.onnx` = motor model, per-trial maps and `model_mu.png` from the motor model (21-channel info), `erd_mu.png` unchanged (64-channel physiology). If false, the pack stays as in section 8 (64-channel model). Either way trials.json gets `"pack_model": "motor21" | "full64"` and `test_summary` gains `full64_accuracy`, `motor21_accuracy`, `eye_proxy_accuracy` (the `accuracy`/`ci95` fields describe the pack's model).

12.5 Figures: `eye_check.png` (horizontal bars with subject-bootstrap 95% CI error bars, dashed 50% line: chance, CSP+LDA, eye-proxy LDA, EEGNet 64-ch, EEGNet motor-only 21-ch); `motor_mu_importance.png`, `motor_saliency.png` (21-channel topomaps, C3/C4 marked); `side_by_side.png` right panel = the pack model's mu importance. Keep the existing 64-ch figures (they are the evidence for the eye issue).

12.6 Tests: `test_pack` uses trials.json `n_channels` for the expected bin size (42*n_channels*480*4) and checks `pack_model`; `test_onnx_parity` also checks `results/model_motor.onnx` (input [4,1,21,480]); `test_artifacts` also checks `motor.test` with the same rules, and that `baselines.eye_proxy_lda` and `decision` exist; add `test_eye_features`: on synthetic X (2, 64, 480) with ch_names containing the pairs, the feature builder returns shape (2, 144) and block-averages correctly (X[:, F7] = 1, X[:, F8] = 0, rest 0 -> first 48 features all 1.0).

12.7 Web: `app.js` must take C and T from trials.json (`n_channels`, `n_samples`) and the ONNX input shape from `model.input_shape`; no hardcoded 64.

## 13. ADDENDUM 2 (manager): validation-only protocol check

Disclosure: the eye-movement controls (section 12) were added after looking at the 64-channel model's saliency on TEST subjects, and the 12.4 demo rule compares TEST accuracies. No hyperparameter was tuned on test and each model's test score was computed once, but these two choices touched test data. To show they hold without test data, recompute them on VALIDATION subjects only and store `metrics.protocol`:
- `val_saliency_64_top5`: section 7C grad x input global map of the 64-ch seed-0 model on the 16 val subjects (top5 names) and `val_saliency_64_motor_strip_share`.
- `val_frontal_zeroed_accuracy_64` and `val_accuracy_64` (same zeroing as 12.2, val subjects).
- `val_csp_lda_accuracy`: the section 6 CSP+LDA pipeline (fit on train) scored on val subjects.
- `val_accuracy_motor`: motor seed-0 model on val (already in motor.model.val_accuracy; copy it).
- `decision_val = {use_motor_model_for_demo: val_accuracy_motor > val_csp_lda_accuracy, agrees_with_test_rule: bool}`.
- `notes`: "Seed sweeps report spread only; the main models are fixed to seed 0 and were never chosen by test score. Model selection (early stopping) used validation loss only. Section 12 controls were added after inspecting test-subject saliency; protocol.* repeats those checks on validation subjects only."
No retraining. If `decision_val` disagrees with the test-based rule, do NOT change the pack; just record it (the manager decides).

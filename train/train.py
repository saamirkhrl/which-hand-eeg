"""Training loop, one seed (SPEC section 4)."""
import copy
import json
import random

import numpy as np
import torch
import torch.nn as nn

from .config import BATCH_SIZE, LR, MAX_EPOCHS, N_THREADS, PATIENCE, RESULTS
from .evaluate import predict_logits
from .model import EEGNet, apply_max_norm


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True); torch.set_num_threads(N_THREADS)


def _loss_acc(model, x, y):
    logits = predict_logits(model, x)
    loss = float(nn.functional.cross_entropy(logits, y))
    acc = float((logits.argmax(1) == y).float().mean())
    return loss, acc


def train_one(seed, inp, n_ch=64, tag=""):
    """inp from evaluate.load_inputs(): needs inp['train'] and inp['val'] (x, y). -> (model, history, info)."""
    xtr, ytr = inp["train"]["x"], inp["train"]["y"]
    xva, yva = inp["val"]["x"], inp["val"]["y"]
    n_train = len(xtr)
    set_seed(seed)
    model = EEGNet(n_ch=n_ch); opt = torch.optim.Adam(model.parameters(), lr=LR); lossf = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    best = (float("inf"), None, -1); bad = 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); perm = torch.randperm(n_train, generator=g)
        for i in range(0, n_train, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            opt.zero_grad(); loss = lossf(model(xtr[idx]), ytr[idx]); loss.backward(); opt.step(); apply_max_norm(model)
        tl, ta = _loss_acc(model, xtr, ytr)
        vl, va = _loss_acc(model, xva, yva)
        history.append(dict(epoch=epoch, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
        print(f"[train{tag} seed {seed}] epoch {epoch} train_loss {tl:.4f} train_acc {ta:.4f} "
              f"val_loss {vl:.4f} val_acc {va:.4f}", flush=True)
        if vl < best[0] - 1e-4:
            best = (vl, copy.deepcopy(model.state_dict()), epoch); bad = 0
        else:
            bad += 1
        if bad >= PATIENCE:
            break
    model.load_state_dict(best[1])
    model.eval()
    info = dict(best_epoch=best[2], epochs_run=len(history), seed=seed,
                n_params=int(sum(p.numel() for p in model.parameters())))
    return model, history, info


def save_checkpoint(path, model, info, scale_uv, ch_names):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), scale_uv=float(scale_uv), ch_names=list(ch_names),
                    seed=int(info["seed"]), best_epoch=int(info["best_epoch"]), epochs_run=int(info["epochs_run"]),
                    n_params=int(info["n_params"])), path)


def save_history(path, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=1))

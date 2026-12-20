"""Orchestrates everything; resumable (SPEC section 9). Run: python -m train.run_all"""
import json
import time
from datetime import datetime, timezone

import numpy as np
import torch

from . import data as D
from .baselines import chance_majority, csp_lda, eye_proxy_lda
from .config import (DISPLAY_CHANNELS_MOTOR, FRONTAL, FIGURES, MOTOR_STRIP, N_THREADS, RESULTS, SEEDS_SWEEP, SEED_MAIN,
                     WEB_DATA)
from .evaluate import compute_sections, load_checkpoint, load_inputs, predict
from .export import export_all, onnx_parity_pack
from .figures import FIGURE_FILES, make_all, make_extra
from .neuro import region_zeroing, run_neuro, run_neuro_motor, saliency_global, zeroed_accuracy
from .train import save_checkpoint, save_history, train_one

PARTS = RESULTS / "parts"


def log(msg):
    print(f"[run_all {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jload(p):
    return json.loads(p.read_text())


def jdump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1))


class Ctx:
    """Lazy-loaded normalized inputs (loaded at most once)."""
    def __init__(self):
        self._inp = None

    def minp(self):
        if getattr(self, "_minp", None) is None:
            self._minp = load_inputs(channels=MOTOR_STRIP)
        return self._minp

    def inp(self):
        if self._inp is None:
            scale = jload(PARTS / "data.json")["scale_uv"] if (PARTS / "data.json").exists() else None
            self._inp = load_inputs(scale_uv=scale)
        return self._inp


def split_accs(model, inp):
    out = {}
    for n in ("val", "test"):
        _, _, pred = predict(model, inp[n]["x"])
        out[n] = float((pred == inp[n]["y"]).float().mean())
    return out


def build_metrics():
    ev = jload(PARTS / "evaluate.json")
    return dict(
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        data=jload(PARTS / "data.json")["data"], splits={k: D.get_splits()[k] for k in ("train", "val", "test")},
        model=ev["model"], test=ev["test"], baselines=jload(PARTS / "baselines.json"),
        neuro=jload(PARTS / "neuro.json"), export=jload(PARTS / "export.json"))


def main():
    t0 = time.time()
    torch.set_num_threads(N_THREADS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "DONE_v2").exists():
        log("DONE_v2 already exists; nothing to do")
        return
    ctx = Ctx()

    # 1. data
    log("step 1: prepare data")
    skipped = D.prepare_all()
    if not (PARTS / "data.json").exists():
        inp = load_inputs()
        sp = D.get_splits()
        n_tr = {n: int(len(inp[n]["y"])) for n in ("train", "val", "test")}
        cc = {n: [int((inp[n]["y"] == 0).sum()), int((inp[n]["y"] == 1).sum())] for n in ("train", "val", "test")}
        used = sorted(set(sp["train"] + sp["val"] + sp["test"]) - set(skipped))
        data_sec = dict(n_subjects_used=len(used), excluded=sp["excluded"], subjects_skipped_on_load=skipped,
                        n_trials=n_tr, class_counts=cc, sfreq=160, window_s=[0, 3], band_hz=[4, 40],
                        scale_uv=inp["scale_uv"])
        jdump(PARTS / "data.json", dict(scale_uv=inp["scale_uv"], data=data_sec))
        ctx._inp = inp
        log(f"data report: {json.dumps(data_sec)}")
    names = D.load_ch_names()

    # 2. train seed 0
    ck_path = RESULTS / "model.pt"
    if not ck_path.exists():
        log("step 2: train seed 0")
        inp = ctx.inp()
        model, hist, info = train_one(SEED_MAIN, inp)
        save_history(RESULTS / "history.json", hist)
        save_checkpoint(ck_path, model, info, inp["scale_uv"], names)
    else:
        log("step 2: skipped (model.pt exists)")
    model, ck = load_checkpoint()
    history = jload(RESULTS / "history.json")

    # 3. evaluate
    if not (PARTS / "evaluate.json").exists():
        log("step 3: evaluate")
        m_sec, t_sec = compute_sections(model, ck, ctx.inp())
        jdump(PARTS / "evaluate.json", dict(model=m_sec, test=t_sec))
    ev = jload(PARTS / "evaluate.json")
    log(f"test accuracy {ev['test']['accuracy']:.4f} ({ev['test']['n_correct']}/{ev['test']['n_trials']})")

    # 4. baselines
    if not (PARTS / "baselines.json").exists():
        log("step 4: baselines")
        inp = ctx.inp()
        tr, te = inp["train"], inp["test"]
        jdump(PARTS / "baselines.json", dict(
            chance_majority=chance_majority(tr["y"].numpy(), te["y"].numpy()),
            csp_lda=csp_lda(tr["X_uv"], tr["y"].numpy(), te["X_uv"], te["y"].numpy(), te["subject"])))
    bl = jload(PARTS / "baselines.json")

    # 5. neuro
    if not (PARTS / "neuro.json").exists():
        log("step 5: neuro")
        jdump(PARTS / "neuro.json", run_neuro(model, ctx.inp(), names))
    nr = jload(PARTS / "neuro.json")

    # 6. export
    if not (PARTS / "export.json").exists():
        log("step 6: export")
        exp = export_all(model, ctx.inp(), names, dict(test=ev["test"], baselines=bl), nr, ck["scale_uv"])
        jdump(PARTS / "export.json", exp)
    log(f"export: {jload(PARTS / 'export.json')}")

    # 7. metrics + figures
    metrics_path = RESULTS / "metrics.json"
    if not metrics_path.exists():
        log("step 7: write metrics.json")
        jdump(metrics_path, build_metrics())
    metrics = jload(metrics_path)
    if not all((FIGURES / f).exists() for f in FIGURE_FILES):
        log("step 7b: figures")
        make_all(metrics, history, names)

    # 8. seed sweep
    if "seed_sweep" not in metrics:
        log("step 8: seed sweep")
        accs = {}
        for s in SEEDS_SWEEP:
            if s == SEED_MAIN:
                accs[s] = split_accs(model, ctx.inp())
                continue
            p = RESULTS / "sweep" / f"model_seed{s}.pt"
            if not p.exists():
                log(f"training seed {s}")
                inp = ctx.inp()
                m, hist, info = train_one(s, inp)
                save_history(RESULTS / "sweep" / f"history_seed{s}.json", hist)
                save_checkpoint(p, m, info, inp["scale_uv"], names)
            m, _ = load_checkpoint(p)
            accs[s] = split_accs(m, ctx.inp())
            log(f"seed {s}: val {accs[s]['val']:.4f} test {accs[s]['test']:.4f}")
        te = [accs[s]["test"] for s in SEEDS_SWEEP]
        metrics["seed_sweep"] = dict(seeds=list(SEEDS_SWEEP), test_accuracy=te,
                                     val_accuracy=[accs[s]["val"] for s in SEEDS_SWEEP],
                                     mean=float(np.mean(te)), std=float(np.std(te)))
        jdump(metrics_path, metrics)

    if not (RESULTS / "DONE").exists():
        (RESULTS / "DONE").write_text(datetime.now(timezone.utc).isoformat())
    log(f"64-channel part done in {time.time() - t0:.0f}s")
    extended(ctx, model, ck, history, names, ev, bl, nr)
    (RESULTS / "DONE_v2").write_text(datetime.now(timezone.utc).isoformat())
    log(f"ALL DONE (v2) in {time.time() - t0:.0f}s")


def extended(ctx, model, ck, history, names, ev, bl, nr):
    """SPEC section 12: eye-movement control + motor-only model. Every step skips if its output exists."""
    metrics_path = RESULTS / "metrics.json"
    # 9. eye-proxy baseline + region zeroing (64-channel model)
    if not (PARTS / "eye_baseline.json").exists():
        log("step 9: eye-proxy baseline")
        inp = ctx.inp()
        tr, te = inp["train"], inp["test"]
        jdump(PARTS / "eye_baseline.json", eye_proxy_lda(tr["X_uv"], tr["y"].numpy(), te["X_uv"], te["y"].numpy(),
                                                          te["subject"], names))
    if not (PARTS / "zeroing.json").exists():
        log("step 9b: region zeroing")
        inp = ctx.inp()
        jdump(PARTS / "zeroing.json", region_zeroing(model, inp["test"]["x"], inp["test"]["y"], names))
    # 10. motor model seed 0
    mck_path = RESULTS / "model_motor.pt"
    if not mck_path.exists():
        log("step 10: train motor seed 0")
        minp = ctx.minp()
        mm, mh, mi = train_one(SEED_MAIN, minp, n_ch=len(MOTOR_STRIP), tag=" motor")
        save_history(RESULTS / "history_motor.json", mh)
        save_checkpoint(mck_path, mm, mi, minp["scale_uv"], MOTOR_STRIP)
    mmodel, mck = load_checkpoint(mck_path)
    if not (PARTS / "motor_evaluate.json").exists():
        log("step 10b: motor evaluate")
        m_sec, t_sec = compute_sections(mmodel, mck, ctx.minp())
        jdump(PARTS / "motor_evaluate.json", dict(model=m_sec, test=t_sec))
    mev = jload(PARTS / "motor_evaluate.json")
    log(f"motor test accuracy {mev['test']['accuracy']:.4f} ({mev['test']['n_correct']}/{mev['test']['n_trials']})")
    if not (PARTS / "motor_neuro.json").exists():
        log("step 10c: motor neuro")
        jdump(PARTS / "motor_neuro.json", run_neuro_motor(mmodel, ctx.minp(), MOTOR_STRIP))
    mnr = jload(PARTS / "motor_neuro.json")
    # 11. motor seed sweep
    if not (PARTS / "motor_sweep.json").exists():
        log("step 11: motor seed sweep")
        accs = {}
        for s in SEEDS_SWEEP:
            if s == SEED_MAIN:
                accs[s] = split_accs(mmodel, ctx.minp())
                continue
            p = RESULTS / "sweep" / f"model_motor_seed{s}.pt"
            if not p.exists():
                log(f"training motor seed {s}")
                minp = ctx.minp()
                m, hist, info = train_one(s, minp, n_ch=len(MOTOR_STRIP), tag=" motor")
                save_history(RESULTS / "sweep" / f"history_motor_seed{s}.json", hist)
                save_checkpoint(p, m, info, minp["scale_uv"], MOTOR_STRIP)
            m, _ = load_checkpoint(p)
            accs[s] = split_accs(m, ctx.minp())
            log(f"motor seed {s}: val {accs[s]['val']:.4f} test {accs[s]['test']:.4f}")
        te = [accs[s]["test"] for s in SEEDS_SWEEP]
        jdump(PARTS / "motor_sweep.json", dict(seeds=list(SEEDS_SWEEP), test_accuracy=te,
                                               val_accuracy=[accs[s]["val"] for s in SEEDS_SWEEP],
                                               mean=float(np.mean(te)), std=float(np.std(te))))
    # 12. decision + export pack (+ motor onnx)
    eye = jload(PARTS / "eye_baseline.json")
    use_motor = bool(mev["test"]["accuracy"] > bl["csp_lda"]["accuracy"] and mev["test"]["ci95_subject_bootstrap"][0] > 0.5)
    log(f"decision use_motor_model_for_demo = {use_motor}")
    if not (PARTS / "motor_onnx.json").exists():
        log("step 12: motor onnx")
        jdump(PARTS / "motor_onnx.json", dict(onnx_max_abs_diff_probs=onnx_parity_pack(mmodel, ctx.minp(), RESULTS / "model_motor.onnx")))
    if not (PARTS / "export_pack.json").exists():
        log("step 12b: export web pack")
        extra = dict(full64_accuracy=ev["test"]["accuracy"], motor21_accuracy=mev["test"]["accuracy"],
                     eye_proxy_accuracy=eye["accuracy"])
        if use_motor:
            exp = export_all(mmodel, ctx.minp(), MOTOR_STRIP, dict(test=mev["test"], baselines=bl),
                             dict(erd=nr["erd"], pack_mu_values=mnr["channel_importance_mu"]["values"]),
                             RESULTS / "model_motor.onnx", pack_model="motor21",
                             display_channels=DISPLAY_CHANNELS_MOTOR, names64=names, extra_summary=extra)
        else:
            exp = export_all(model, ctx.inp(), names, dict(test=ev["test"], baselines=bl),
                             dict(erd=nr["erd"], pack_mu_values=nr["channel_importance_mu"]["values"]),
                             RESULTS / "model.onnx", pack_model="full64", names64=names, extra_summary=extra)
        jdump(PARTS / "export_pack.json", exp)
    # 13. merge into metrics.json
    metrics = jload(metrics_path)
    if "decision" not in metrics:
        log("step 13: merge motor / eye results into metrics.json")
        metrics["baselines"]["eye_proxy_lda"] = eye
        metrics["neuro"].update(jload(PARTS / "zeroing.json"))
        metrics["motor"] = dict(
            data=dict(n_channels=len(MOTOR_STRIP), ch_names=MOTOR_STRIP, scale_uv=mck["scale_uv"]),
            model=mev["model"], test=mev["test"], neuro=mnr, seed_sweep=jload(PARTS / "motor_sweep.json"),
            export=jload(PARTS / "motor_onnx.json"))
        metrics["decision"] = dict(use_motor_model_for_demo=use_motor,
                                   rule="motor.test.accuracy > baselines.csp_lda.accuracy and "
                                        "motor.test.ci95_subject_bootstrap[0] > 0.5")
        metrics["export_full64"] = metrics["export"]
        metrics["export"] = jload(PARTS / "export_pack.json")
        jdump(metrics_path, metrics)
    metrics = jload(metrics_path)
    # 14. extra figures
    if not (PARTS / "figures_extra.done").exists():
        log("step 14: extra figures")
        make_extra(metrics, names)
        (PARTS / "figures_extra.done").write_text("ok")
    # 15. SPEC section 13: validation-only protocol check (no retraining)
    if "protocol" not in metrics:
        log("step 15: validation-only protocol check")
        inp = ctx.inp()
        va, tr = inp["val"], inp["train"]
        sal = saliency_global(model, va["x"], names)
        csp_val = csp_lda(tr["X_uv"], tr["y"].numpy(), va["X_uv"], va["y"].numpy(), va["subject"])["accuracy"]
        val_motor = mev["model"]["val_accuracy"]
        dec_val = bool(val_motor > csp_val)
        metrics["protocol"] = dict(
            val_saliency_64_top5=sal["top5"], val_saliency_64_motor_strip_share=sal["motor_strip_share"],
            val_frontal_zeroed_accuracy_64=float(zeroed_accuracy(model, va["x"], va["y"], names, FRONTAL)),
            val_accuracy_64=ev["model"]["val_accuracy"], val_csp_lda_accuracy=csp_val,
            val_accuracy_motor=val_motor,
            decision_val=dict(use_motor_model_for_demo=dec_val,
                              agrees_with_test_rule=bool(dec_val == metrics["decision"]["use_motor_model_for_demo"])),
            notes="Seed sweeps report spread only; the main models are fixed to seed 0 and were never chosen by "
                  "test score. Model selection (early stopping) used validation loss only. Section 12 controls "
                  "were added after inspecting test-subject saliency; protocol.* repeats those checks on "
                  "validation subjects only.")
        jdump(metrics_path, metrics)



if __name__ == "__main__":
    main()

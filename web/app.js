"use strict";
(function () {
  const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  const params = new URLSearchParams(location.search);
  const FAST = params.get("fast") === "1";
  const SWEEP_MS = FAST ? 30 : 3000;
  const REVEAL_MS = FAST ? 30 : 1500;
  const $ = (id) => document.getElementById(id);

  const demo = { ready: false, mode: "none", nTrials: 0, played: 0, correct: 0, maxProbDiff: -1, done: false };
  window.__demo = demo;

  const st = { meta: null, data: null, preds: [], i: 0, phase: "sweep", t: 0, paused: false, speed: 1,
               revealed: false, k: 0, n: 0, factor: 1, last: 0, stopped: false };
  let C = 64, T = 480; // overwritten from trials.json

  const canvas = $("eeg");
  const dpr = window.devicePixelRatio || 1;
  canvas.width = 800 * dpr; canvas.height = 330 * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const W = 800, H = 330, LM = 52, RM = 8, TM = 14, BM = 24;

  function softmax2(a, b) {
    const m = Math.max(a, b), ea = Math.exp(a - m), eb = Math.exp(b - m);
    return [ea / (ea + eb), eb / (ea + eb)];
  }
  function trialSlice(i) { return st.data.subarray(i * C * T, (i + 1) * C * T); }

  async function loadAll() {
    const meta = await (await fetch("data/trials.json")).json();
    st.meta = meta;
    C = meta.n_channels; T = meta.n_samples;
    const buf = await (await fetch("data/" + meta.bin.file)).arrayBuffer();
    st.data = new Float32Array(buf);
    demo.nTrials = meta.trials.length;
    // global trace scale
    const idx = meta.display_channel_idx, vals = [];
    for (let i = 0; i < demo.nTrials; i++) {
      const s = trialSlice(i);
      for (const c of idx) for (let t = 0; t < T; t++) vals.push(Math.abs(s[c * T + t]));
    }
    vals.sort((a, b) => a - b);
    const med = vals[vals.length >> 1] || 1;
    st.factor = 1 / (6 * med);
    // model
    let session = null, ok = false;
    try {
      if (typeof ort === "undefined") throw new Error("ort missing");
      ort.env.wasm.wasmPaths = ORT_BASE;
      ort.env.wasm.numThreads = 1;
      session = await ort.InferenceSession.create("data/" + meta.model.file, { executionProviders: ["wasm"] });
      ok = true;
    } catch (e) { console.warn("onnx session failed, using precomputed", e && e.message); }
    let maxDiff = 0;
    if (ok) {
      try {
        for (let i = 0; i < demo.nTrials; i++) {
          const x = new ort.Tensor("float32", Float32Array.from(trialSlice(i)), meta.model.input_shape);
          const out = await session.run({ [meta.model.input_name]: x });
          const l = out[meta.model.output_name].data;
          const p = softmax2(l[0], l[1]);
          st.preds.push(p);
          const ref = meta.trials[i].probs;
          maxDiff = Math.max(maxDiff, Math.abs(p[0] - ref[0]), Math.abs(p[1] - ref[1]));
        }
        demo.mode = "onnx";
      } catch (e) { console.warn("onnx run failed, using precomputed", e && e.message); ok = false; }
    }
    if (!ok) {
      st.preds = meta.trials.map((t) => t.probs.slice());
      demo.mode = "precomputed"; maxDiff = 0;
    }
    demo.maxProbDiff = maxDiff;
  }

  function setupStatic() {
    const m = st.meta, ts = m.test_summary;
    $("erd").src = "data/" + m.maps.erd_mu;
    $("mmu").src = "data/" + m.maps.model_mu;
    const pct = (v) => (v * 100).toFixed(1) + "%";
    const motor = m.pack_model === "motor21" ? ", motor-cortex channels only" : "";
    $("summary").textContent = "Full held-out test: " + pct(ts.accuracy) + " on " + ts.n_subjects +
      " people it never saw (95% CI " + pct(ts.ci95[0]).slice(0, -1) + "-" + pct(ts.ci95[1]) + motor + "). CSP+LDA: " + pct(ts.csp_lda_accuracy) + ".";
    const tag = $("mode");
    tag.textContent = (m.pack_model ? m.pack_model + " / " : "") + demo.mode;
    $("status").textContent = "";
  }

  function drawTraces(prog) {
    ctx.clearRect(0, 0, W, H);
    const m = st.meta, names = m.display_channels, idx = m.display_channel_idx;
    const plotW = W - LM - RM, rowH = (H - TM - BM) / idx.length;
    const s = trialSlice(st.i);
    ctx.font = "12px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    // cue marker at t=0 and axis
    ctx.strokeStyle = "#d0d0d0"; ctx.lineWidth = 1;
    for (let sec = 0; sec <= 3; sec++) {
      const x = LM + (sec / 3) * plotW;
      ctx.beginPath(); ctx.moveTo(x, TM); ctx.lineTo(x, H - BM); ctx.stroke();
      ctx.fillStyle = "#666"; ctx.textAlign = "center";
      ctx.fillText(sec + " s", x, H - BM + 12);
    }
    ctx.strokeStyle = "#d1493f"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(LM, TM); ctx.lineTo(LM, H - BM); ctx.stroke();
    ctx.fillStyle = "#d1493f"; ctx.textAlign = "left";
    ctx.fillText("cue", LM + 4, 6);
    const n = Math.max(1, Math.floor(prog * T));
    for (let r = 0; r < idx.length; r++) {
      const cy = TM + rowH * (r + 0.5), c = idx[r];
      ctx.fillStyle = "#333"; ctx.textAlign = "right";
      ctx.fillText(names[r], LM - 8, cy);
      ctx.strokeStyle = "#1f3a5f"; ctx.lineWidth = 1;
      ctx.beginPath();
      for (let t = 0; t < n; t++) {
        let v = s[c * T + t] * st.factor * (rowH / 2);
        v = Math.max(-rowH * 0.7, Math.min(rowH * 0.7, v));
        const x = LM + (t / (T - 1)) * plotW, y = cy - v;
        if (t === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }

  function startTrial(i) {
    st.i = i; st.phase = "sweep"; st.t = 0; st.revealed = false;
    if (i === 0) { st.k = 0; st.n = 0; $("score").textContent = "0 / 0 correct"; }
    const tr = st.meta.trials[i];
    $("meta").textContent = "Trial " + (i + 1) + " / " + demo.nTrials + " - subject S" + tr.subject + ", run " + tr.run;
    $("fillL").style.width = "0"; $("fillR").style.width = "0";
    $("conf").textContent = "-";
    $("truth").textContent = "Truth: -"; $("truth").className = "";
    $("goalL").className = "goal"; $("goalR").className = "goal";
    $("ball").style.left = "calc(50% - 14px)"; $("ball").className = "";
    $("trialmap").style.visibility = "hidden";
    drawTraces(0);
  }

  function reveal() {
    const i = st.i, tr = st.meta.trials[i], p = st.preds[i];
    const pred = p[1] > p[0] ? 1 : 0, ok = pred === tr.label;
    st.revealed = true;
    demo.played += 1; if (ok) demo.correct += 1;
    st.n += 1; if (ok) st.k += 1;
    $("fillL").style.width = (p[0] * 50) + "%";
    $("fillR").style.width = (p[1] * 50) + "%";
    $("conf").textContent = (pred ? "RIGHT " : "LEFT ") + (Math.max(p[0], p[1]) * 100).toFixed(1) + "%";
    const T_ = $("truth");
    T_.textContent = "Truth: " + tr.label_name + (ok ? "  \u2713" : "  \u2717");
    T_.className = ok ? "ok" : "bad";
    $("score").textContent = st.k + " / " + st.n + " correct";
    const laneW = document.querySelector(".lane").clientWidth;
    const half = laneW / 2 - 14 - 4;
    const dx = (p[1] - p[0]) * half;
    $("ball").style.left = "calc(50% - 14px + " + dx.toFixed(1) + "px)";
    $("ball").className = ok ? "hit" : "";
    $(tr.label === 0 ? "goalL" : "goalR").className = "goal hot";
    const img = $("trialmap");
    img.src = "data/" + tr.map; img.style.visibility = "visible";
  }

  function tick(now) {
    const dt = Math.min(100, now - st.last); st.last = now;
    if (!st.stopped && !st.paused) {
      st.t += dt * (FAST ? 1 : st.speed);
      if (st.phase === "sweep") {
        drawTraces(Math.min(1, st.t / SWEEP_MS));
        if (st.t >= SWEEP_MS) { st.phase = "reveal"; st.t = 0; drawTraces(1); reveal(); }
      } else if (st.t >= REVEAL_MS) {
        if (FAST && st.i === demo.nTrials - 1) { st.stopped = true; demo.done = true; }
        else startTrial((st.i + 1) % demo.nTrials);
      }
    }
    requestAnimationFrame(tick);
  }

  function wire() {
    $("play").onclick = () => { st.paused = !st.paused; $("play").textContent = st.paused ? "Play" : "Pause"; };
    $("next").onclick = () => { if (!st.stopped) startTrial((st.i + 1) % demo.nTrials); };
    $("speed").onclick = () => { st.speed = st.speed === 1 ? 4 : 1; $("speed").textContent = st.speed + "x"; };
  }

  loadAll().then(() => {
    setupStatic(); wire();
    demo.ready = true;
    startTrial(0);
    st.last = performance.now();
    requestAnimationFrame(tick);
  }).catch((e) => { $("status").textContent = "failed to load: " + e.message; console.error("load failed", e); });
})();

/* Which hand is this brain imagining? - demo film.
   Pure seek(t): every style below is computed from time. No CSS transitions, no timers, no state between frames.
   Event times = anchors from ../timing.json + offsets from video/BEATS.md. */
(async function () {
  const MINT = '#5EF2C2', RED = '#FF5A4E', TXT = '#F2F4F7', MUT = '#8A93A0', LGREY = '#C8CED6';
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const lerp = (a, b, x) => a + (b - a) * x;
  const eo3 = x => 1 - Math.pow(1 - clamp(x), 3);
  const eio = x => { x = clamp(x); return x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };

  // ---------- springs ----------
  function stepR(tau, { w, z }) {
    if (tau <= 0) return 0;
    if (z >= 1) { const x = w * tau; return 1 - Math.exp(-x) * (1 + x); }
    const wd = w * Math.sqrt(1 - z * z);
    return 1 - Math.exp(-z * w * tau) * (Math.cos(wd * tau) + (z * w / wd) * Math.sin(wd * tau));
  }
  class Track {
    constructor(v0) { this.v0 = v0; this.cur = v0; this.ev = []; }
    to(t, v, sp) { if (v !== this.cur) { this.ev.push([t, v - this.cur, sp]); this.cur = v; } return this; }
    at(t) { let v = this.v0; for (const [ti, d, sp] of this.ev) v += d * stepR(t - ti, sp); return v; }
  }
  function vis(t, tin, tout, dOut = 0.12) {
    const e = stepR(t - tin, { w: 26, z: 1 });
    const x = tout == null ? 0 : clamp((t - tout) / dOut), xo = x * x;
    return { o: e * (1 - xo), b: (1 - e) * 10 + xo * 10, dy: (1 - e) * 16 - xo * 10, e, x };
  }

  // ---------- data ----------
  const j = async u => (await fetch(u, { cache: 'no-store' })).json();
  const [timing, TR, MS, SN] = await Promise.all([j('../timing.json'), j('../assets/trials_subset.json'),
    j('../assets/metrics_subset.json'), j('../assets/sensors64.json')]);
  const A = timing.anchors;
  const D = timing.duration;
  window.DURATION = D;
  const M = MS.metrics;
  const pct = x => (x * 100).toFixed(1);
  const P_MODEL = pct(M.acc), P_CSP = pct(M.csp), P_GUESS = pct(M.chance), P_FIRST = pct(M.full64);

  // ---------- dom helpers ----------
  const stage = document.getElementById('stage');
  function mk(parent, cls, css, html, tag = 'div') {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (css) e.style.cssText = css;
    if (html != null) e.innerHTML = html;
    parent.appendChild(e);
    e._c = {};
    return e;
  }
  function sty(e, k, v) { if (e._c[k] !== v) { e._c[k] = v; e.style[k] = v; } }
  function put(e, o) {          // o: opacity, b: blur px, tx, ty, s, rot
    if (!(o.o > 0.004)) { sty(e, 'display', 'none'); return false; }
    sty(e, 'display', 'block');
    sty(e, 'opacity', o.o >= 0.999 ? '1' : o.o.toFixed(3));
    sty(e, 'filter', o.b > 0.05 ? `blur(${o.b.toFixed(2)}px)` : 'none');
    const tr = `translate(${(o.tx || 0).toFixed(2)}px,${(o.ty || 0).toFixed(2)}px)` +
      ((o.rot) ? ` rotate(${o.rot.toFixed(3)}deg)` : '') + ((o.s != null && o.s !== 1) ? ` scale(${o.s.toFixed(4)})` : '');
    sty(e, 'transform', tr);
    return true;
  }
  function svgEl(parent, tag, attrs) {
    const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    parent.appendChild(e); e._c = {};
    return e;
  }
  function attr(e, k, v) { if (e._c[k] !== v) { e._c[k] = v; e.setAttribute(k, v); } }

  // shots: container with camera + enter/exit
  const shots = {};
  function shot(name) { const e = mk(stage, 'shot', null); shots[name] = e; return e; }
  function cam(c, t) {
    const p = clamp((t - c.ts) / (c.te - c.ts), -0.15, 1.25), dt = t - c.ts;
    const z = lerp(c.z ? c.z[0] : 1, c.z ? c.z[1] : 1, p);
    return {
      z, rx: c.rx ? lerp(c.rx[0], c.rx[1], p) : 0, ry: c.ry ? lerp(c.ry[0], c.ry[1], p) : 0,
      tx: (c.dx || 0) * dt, ty: (c.dy || 0) * dt, ox: c.ox ?? 960, oy: c.oy ?? 540
    };
  }
  function shotApply(el, t, win, c, o = {}) {
    // win: [tin, tout]; hard exit if o.hard
    const [tin, tout] = win;
    const dIn = o.dIn ?? 0.32, dOut = o.dOut ?? 0.26;
    const e = tin == null ? 1 : stepR(t - tin, { w: 6.6 / dIn, z: 1 });
    const x = tout == null ? 0 : (o.hard ? (t >= tout ? 1 : 0) : clamp((t - tout) / dOut));
    const op = e * (1 - x * x);
    if (!(op > 0.004)) { sty(el, 'display', 'none'); return false; }
    const k = cam(c, t);
    const sfx = lerp(o.sIn ?? 1, 1, e) * lerp(1, o.sOut ?? 1, x * x);
    sty(el, 'display', 'block');
    sty(el, 'opacity', op >= 0.999 ? '1' : op.toFixed(3));
    const b = (1 - e) * (o.bIn ?? 12) + x * x * (o.bOut ?? 12);
    sty(el, 'filter', b > 0.05 ? `blur(${b.toFixed(2)}px)` : 'none');
    sty(el, 'transformOrigin', `${k.ox}px ${k.oy}px`);
    sty(el, 'transform', `perspective(2400px) translate(${(k.tx + (o.xOut || 0) * x * x + (o.xIn || 0) * (1 - e)).toFixed(2)}px,${k.ty.toFixed(2)}px) rotateX(${k.rx.toFixed(3)}deg) rotateY(${k.ry.toFixed(3)}deg) scale(${(k.z * sfx).toFixed(4)})`);
    return true;
  }

  // captions with typing
  function parseRich(s) {
    const out = []; let red = false, ul = false;
    for (const ch of s) { if (ch === '*') { red = !red; continue; } if (ch === '_') { ul = !ul; continue; } out.push([ch, red, ul]); }
    return out;
  }
  function mkCap(parent, text, css) {
    const e = mk(parent, 'cap', css, '');
    e._rich = parseRich(text); e._k = -1;
    return e;
  }
  function typeSet(e, k) {
    if (e._k === k) return; e._k = k;
    let h = '', cur = null, buf = '';
    const flush = () => { if (buf) { h += `<span class="${cur}">${buf}</span>`; buf = ''; } };
    e._rich.forEach(([ch, r, u], i) => {
      const cls = (i < k ? '' : 'h ') + (r ? 'r ' : '') + (u ? 'u' : '');
      if (cls !== cur) { flush(); cur = cls; }
      buf += ch === ' ' ? ' ' : ch.replace('&', '&amp;');
    });
    flush(); e.innerHTML = h;
  }
  // returns visibility struct; types text from tin; hides at tout
  function capDraw(e, t, tin, tout, o = {}) {
    const v = vis(t, tin, tout, o.dOut ?? 0.14);
    const n = e._rich.length;
    const win = tout == null ? 99 : Math.max(0.3, tout - tin - 0.25);
    const cps = clamp(n / win, o.cps ?? 22, 48);
    typeSet(e, clamp(Math.floor((t - tin) * cps), 0, n));
    put(e, { o: v.o, b: v.b, tx: 0, ty: v.dy });
    return v;
  }

  // ---------- assets ----------
  const imgs = {};
  async function loadImg(name) {
    const im = new Image(); im.src = '../assets/' + name; await im.decode(); imgs[name] = im; return im;
  }
  await Promise.all([loadImg('saliency64_dark.png'), loadImg('erd_mu_dark.png')]);
  await Promise.all(['400', '600', '700', '800'].map(w => document.fonts.load(`${w} 40px Inter`)));
  await document.fonts.ready;

  // ---------- layers ----------
  const s1 = shot('s1'), s2 = shot('s2'), s2b = shot('s2b'), s3 = shot('s3'), s4h = shot('s4h'), s5 = shot('s5'),
    s6 = shot('s6'), s7 = shot('s7'), s8 = shot('s8'), s9 = shot('s9');
  const hud = mk(stage, null, 'position:absolute;left:0;top:0;width:1920px;height:1080px');
  hud.className = 'abs';
  const vig = mk(stage, null, null, ''); vig.id = 'vig';
  const fadeEl = mk(stage, null, null, ''); fadeEl.id = 'fade';

  // ===== S1: scope =====
  const sc = mk(s1, null, 'position:absolute;left:0;top:0', null, 'canvas'); sc.width = 1920; sc.height = 1080;
  const sctx = sc.getContext('2d');
  const S1_ORDER = ['30', '3', '9', '10'];
  const SCOPE = { x0: 96, x1: 1824, pps: 576, lead: 0, lanes: [{ ch: 'C3', y: 330, col: MINT }, { ch: 'C4', y: 750, col: LGREY }] };
  function sig(ch, s) {
    s += 3;   // trial 30 fills [-3,0) so the scope is full at t=0
    if (s < 0) return 0;
    const idx = Math.floor(s / 3); if (idx >= S1_ORDER.length) return 0;
    const arr = TR.trials[S1_ORDER[idx]][ch];
    const f = (s - idx * 3) * 160, i0 = Math.floor(f), fr = f - i0;
    const a = arr[Math.min(479, i0)], b = arr[Math.min(479, i0 + 1)];
    return a + (b - a) * fr;
  }
  function drawS1(t) {
    sctx.clearRect(0, 0, 1920, 1080);
    sctx.lineJoin = 'round'; sctx.lineCap = 'round';
    // cue lines
    for (let k = 0; k < 3; k++) {
      const x = SCOPE.x1 - (t - SCOPE.lead - 3 * k) * SCOPE.pps;
      if (x > SCOPE.x0 && x < SCOPE.x1) {
        sctx.fillStyle = 'rgba(242,244,247,0.32)'; sctx.fillRect(x - 1, 150, 2, 780);
        sctx.fillStyle = 'rgba(138,147,160,0.9)'; sctx.font = '600 30px Inter'; sctx.fillText('cue', x + 10, 190);
      }
    }
    for (const L of SCOPE.lanes) {
      sctx.strokeStyle = L.col; sctx.lineWidth = 4; sctx.beginPath();
      for (let x = SCOPE.x0; x <= SCOPE.x1; x += 2) {
        const s = t - SCOPE.lead - (SCOPE.x1 - x) / SCOPE.pps;
        const v = sig(L.ch, s);
        const y = L.y - 110 * Math.tanh(v * 60 / 110);
        if (x === SCOPE.x0) sctx.moveTo(x, y); else sctx.lineTo(x, y);
      }
      sctx.stroke();
      sctx.fillStyle = L.col; sctx.font = '700 34px Inter'; sctx.fillText(L.ch, SCOPE.x0, L.y - 150);
    }
  }
  const s1Left = mk(s1, 'cap', 'left:0;top:0;font-size:170px;font-weight:800', 'LEFT');
  const s1Or = mk(s1, 'cap', 'left:0;top:0;font-size:60px;font-weight:600;color:' + MUT, 'or');
  const s1Right = mk(s1, 'cap', 'left:0;top:0;font-size:170px;font-weight:800', 'RIGHT?');
  const s1Lab = mk(s1, 'cap', 'left:96px;top:962px;font-size:32px;font-weight:600;color:' + MUT, 'real EEG &nbsp;&middot;&nbsp; C3 / C4 &nbsp;&middot;&nbsp; 3 seconds');
  // measure for centring
  const mw = e => { sty(e, 'display', 'block'); return e.offsetWidth; };
  const wL = mw(s1Left), wO = mw(s1Or), wR = mw(s1Right);
  const gap = 56, totalW = wL + wO + wR + 2 * gap, x0L = 960 - totalW / 2;
  s1Left.style.left = x0L + 'px'; s1Or.style.left = (x0L + wL + gap) + 'px'; s1Right.style.left = (x0L + wL + 2 * gap + wO) + 'px';
  s1Left.style.top = (540 - 100) + 'px'; s1Right.style.top = (540 - 100) + 'px'; s1Or.style.top = (540 - 38) + 'px';

  // ===== S2: task card =====
  const CARD = { x: 70, y: 130, w: 1190, h: 680 };
  const ROWS = TR.display_channels;
  const cardEl = mk(s2, 'card', `left:${CARD.x}px;top:${CARD.y}px;width:${CARD.w}px;height:${CARD.h}px`);
  const chip2 = mk(s2, 'chip', `left:${CARD.x}px;top:50px;height:60px;padding:0 28px;line-height:58px;font-size:34px;font-weight:600`,
    'tiny neural net &nbsp;&middot;&nbsp; 1,922 parameters');
  const rowPitch = 68, rowY0 = 70, plotX0 = 150, plotW = 1000;
  ROWS.forEach((n, i) => {
    const col = n === 'C3' ? MINT : n === 'C4' ? TXT : MUT;
    mk(cardEl, 'lbl', `left:28px;top:${rowY0 + i * rowPitch - 15}px;font-size:30px;font-weight:600;color:${col}`, n);
  });
  ['0 s', '1 s', '2 s', '3 s'].forEach((s, i) => {
    const x = plotX0 + i * plotW / 3;
    mk(cardEl, 'lbl', `left:${x}px;top:600px;font-size:30px;font-weight:600;color:${MUT};transform:translateX(${i === 0 ? '-12px' : i === 3 ? '-60%' : '-50%'})`, s);
  });
  mk(cardEl, 'lbl', `left:${plotX0 + 12}px;top:10px;font-size:30px;font-weight:600;color:${MUT}`, 'cue');
  const ecv = mk(cardEl, null, 'position:absolute;left:0;top:0', null, 'canvas'); ecv.width = CARD.w; ecv.height = CARD.h;
  const ectx = ecv.getContext('2d');
  function drawEEG(idx, r) {
    ectx.clearRect(0, 0, CARD.w, CARD.h);
    ectx.fillStyle = '#222833';
    ectx.fillRect(plotX0 + plotW / 3, 40, 1, 540); ectx.fillRect(plotX0 + 2 * plotW / 3, 40, 1, 540); ectx.fillRect(plotX0 + plotW, 40, 1, 540);
    ectx.fillStyle = 'rgba(242,244,247,0.45)'; ectx.fillRect(plotX0 - 1, 40, 2, 540);
    if (idx < 0) return;
    const tr = TR.trials[String([3, 9, 10, 30][idx])];
    const nmax = Math.floor(r * 479);
    ectx.lineJoin = 'round';
    tr.display.forEach((arr, i) => {
      const n = ROWS[i];
      ectx.strokeStyle = n === 'C3' ? MINT : n === 'C4' ? TXT : '#8E9BB0';
      ectx.lineWidth = 3; ectx.beginPath();
      for (let k = 0; k <= nmax; k++) {
        const x = plotX0 + k / 479 * plotW, y = rowY0 + i * rowPitch - 32 * Math.tanh(arr[k] * 20 / 32);
        if (k === 0) ectx.moveTo(x, y); else ectx.lineTo(x, y);
      }
      ectx.stroke();
    });
  }
  // prediction module
  const MOD = { x: 1300, y: 130, w: 550, h: 680 };
  const modEl = mk(s2, 'card', `left:${MOD.x}px;top:${MOD.y}px;width:${MOD.w}px;height:${MOD.h}px`);
  const mSubj = mk(modEl, 'lbl', `left:40px;top:44px;font-size:34px;font-weight:600;color:${MUT}`, '');
  const track = mk(modEl, null, `position:absolute;left:40px;top:128px;width:470px;height:26px;border-radius:13px;background:#222833`);
  mk(modEl, 'lbl', `left:40px;top:176px;font-size:30px;font-weight:700;color:${MUT}`, 'LEFT');
  mk(modEl, 'lbl', `right:40px;top:176px;font-size:30px;font-weight:700;color:${MUT}`, 'RIGHT');
  const dotP = mk(modEl, null, `position:absolute;left:0;top:116px;width:50px;height:50px;border-radius:25px;background:${MINT}`);
  const mVerd = mk(modEl, 'lbl', `left:40px;top:272px;font-size:68px;font-weight:800`, '');
  const mTruth = mk(modEl, 'lbl', `left:40px;top:372px;font-size:40px;font-weight:600;color:${MUT}`, '');
  const mChip = mk(modEl, 'chip', `left:40px;top:456px;height:70px;padding:0 36px;line-height:68px;font-size:40px;font-weight:700`, '');
  const probTrack = new Track(0.5);
  const TIDX = [3, 9, 10, 30];
  const T2 = A.l2 + 0.5, TPER = 0.9;
  TIDX.forEach((ti, i) => probTrack.to(T2 + i * TPER + 0.12, TR.trials[String(ti)].probs[1], { w: 22, z: 0.8 }));
  function setModuleText(idx) {
    const tr = TR.trials[String(TIDX[idx])];
    const side = tr.probs[1] >= 0.5 ? 'RIGHT' : 'LEFT', p = Math.max(...tr.probs);
    mSubj.textContent = 'person S' + tr.subject;
    mVerd.textContent = `${side} ${(p * 100).toFixed(1)}%`;
    mTruth.textContent = 'truth: ' + tr.label_name;
    mChip.textContent = tr.correct ? 'hit' : 'miss';
    mChip.style.color = tr.correct ? MINT : MUT; mChip.style.borderColor = tr.correct ? MINT : '#3A4350';
  }
  // caption + ticker (s2b)
  const cPeople = mkCap(s2b, '21 people it never saw', 'left:70px;top:822px;font-size:72px;font-weight:700');
  const NDOT = 21, dotsX0 = 86, dotsPitch = 56, dotsY = 992;
  const dotRing = [], dotFill = [];
  const perS = MS.per_subject;
  const cumC = [], cumN = [];
  { let c = 0, n = 0; perS.forEach(p => { c += p[1]; n += p[2]; cumC.push(c); cumN.push(n); }); }
  for (let i = 0; i < NDOT; i++) {
    mk(s2b, null, `position:absolute;left:${dotsX0 + i * dotsPitch - 17}px;top:${dotsY - 17}px;width:34px;height:34px;border-radius:17px;box-sizing:border-box;border:3px solid #2B3340`);
    dotFill.push(mk(s2b, null, `position:absolute;left:${dotsX0 + i * dotsPitch - 17}px;top:${dotsY - 17}px;width:34px;height:34px;border-radius:17px;background:${MINT}`));
  }
  const ctr = mk(s2b, 'lbl', `left:1300px;top:${dotsY - 36}px;font-size:68px;font-weight:700;line-height:72px;width:420px`, '');
  const DOT_T0 = A.people21 + 0.3, DOT_T1 = A.pct766 - 0.2, DOT_DT = (DOT_T1 - DOT_T0) / NDOT;

  // ===== S3/S4 chart =====
  const CH = { x0: 330, W: 1500 };
  const ROWDEF = {
    fv: { name: 'first version &nbsp;&middot;&nbsp; all 64 channels', val: M.full64, col: '#3A4452', lblCol: TXT, nameCol: TXT },
    my: { name: 'my model', val: M.acc, col: MINT, lblCol: '#0A0C10', nameCol: TXT },
    csp: { name: 'classic method (CSP+LDA)', val: M.csp, col: LGREY, lblCol: '#0A0C10', nameCol: LGREY },
    gs: { name: 'guessing', val: M.chance, col: '#5A6370', lblCol: TXT, nameCol: MUT },
  };
  const dash = mk(s3, null, `position:absolute;left:${CH.x0 + CH.W / 2 - 1.5}px;top:0;width:0;height:0;border-left:3px dashed #5A6370`);
  const dashLbl = mk(s3, 'lbl', `left:${CH.x0 + CH.W / 2}px;top:0;font-size:30px;font-weight:600;color:${MUT};transform:translateX(-50%)`, '50%');
  const R = {};
  for (const k in ROWDEF) {
    const d = ROWDEF[k];
    R[k] = {
      d,
      name: mk(s3, 'lbl', `left:${CH.x0}px;top:0;font-size:44px;font-weight:700;color:${d.nameCol}`, d.name),
      bar: mk(s3, 'bar', `left:${CH.x0}px;top:0;width:0;background:${d.col}`),
      cap: k === 'fv' ? mk(s3, null, `position:absolute;left:0;top:0;width:14px;height:100px;border-radius:0 14px 14px 0;background:${RED}`) : null,
      val: k === 'my' ? null : mk(s3, 'lbl', `left:0;top:0;font-size:60px;font-weight:800;line-height:100px;height:100px;color:${d.lblCol}`, ''),
    };
  }
  const TOPS3 = { my: 300, csp: 500, gs: 700 };
  const TOPS4 = { fv: 215, my: 390, csp: 565, gs: 740 };
  // hero
  const heroTmp = mk(s3, 'lbl', 'left:0;top:0;font-size:300px;font-weight:800;visibility:hidden', '76.6%'); sty(heroTmp, 'display', 'block');
  const HW = heroTmp.offsetWidth; heroTmp.remove();
  const mkHero = parent => mk(parent, 'lbl', `left:0;top:0;width:${HW}px;height:300px;line-height:300px;text-align:center;font-size:300px;font-weight:800;color:${MINT}`, '');
  const heroA = mkHero(s3);
  const heroSub = mk(s3, 'cap', 'left:0;top:690px;width:1920px;text-align:center;font-size:40px;font-weight:600;color:' + MUT, '724 of 945 trials &nbsp;&middot;&nbsp; 21 unseen people');
  const HERO_TXT = P_MODEL + '%';
  const heroMyTarget = (tops) => {       // centre of final label inside my-model bar
    const endX = CH.x0 + CH.W * M.acc, hs = 0.2;
    return { cx: endX - 24 - HW * hs / 2, cy: tops.my + 56 + 50, s: hs };
  };
  const mixCol = (a, b, x) => {
    const pa = [parseInt(a.slice(1, 3), 16), parseInt(a.slice(3, 5), 16), parseInt(a.slice(5, 7), 16)];
    const pb = [parseInt(b.slice(1, 3), 16), parseInt(b.slice(3, 5), 16), parseInt(b.slice(5, 7), 16)];
    return `rgb(${pa.map((v, i) => Math.round(lerp(v, pb[i], x))).join(',')})`;
  };
  function drawChart(t, phase) {
    // phase 3: before l4; phase 4: twist return
    const tops = phase === 3 ? TOPS3 : TOPS4;
    const keys = phase === 3 ? ['my', 'csp', 'gs'] : ['fv', 'my', 'csp', 'gs'];
    const tc = A.classic;
    const prog = {
      my: phase === 3 ? stepR(t - (tc - 0.3), { w: 18, z: 1 }) : 1,
      csp: phase === 3 ? stepR(t - (tc - 0.17), { w: 18, z: 1 }) : 1,
      gs: phase === 3 ? stepR(t - (tc + 0.63), { w: 18, z: 1 }) : 1,
      fv: phase === 4 ? stepR(t - (A.pct798 - 0.35), { w: 18, z: 1 }) : 0,
    };
    const nameVis = phase === 3
      ? { my: vis(t, tc - 0.3), csp: vis(t, tc - 0.12), gs: vis(t, tc + 0.4) } : { fv: { o: 1, b: 0, dy: 0 }, my: { o: 1, b: 0, dy: 0 }, csp: { o: 1, b: 0, dy: 0 }, gs: { o: 1, b: 0, dy: 0 } };
    for (const k in R) {
      const r = R[k], on = keys.includes(k);
      if (!on) { sty(r.name, 'display', 'none'); sty(r.bar, 'display', 'none'); if (r.cap) sty(r.cap, 'display', 'none'); if (r.val) sty(r.val, 'display', 'none'); continue; }
      const top = tops[k], p = prog[k], len = CH.W * r.d.val * p, nv = nameVis[k];
      r.name.style.top = top + 'px';
      put(r.name, { o: nv.o, b: nv.b, tx: 0, ty: nv.dy });
      sty(r.bar, 'display', len > 2 ? 'block' : 'none');
      r.bar.style.top = (top + 56) + 'px';
      sty(r.bar, 'width', len.toFixed(2) + 'px');
      sty(r.bar, 'opacity', nv.o >= 0.999 ? '1' : nv.o.toFixed(3));
      if (r.cap) { sty(r.cap, 'display', len > 40 ? 'block' : 'none'); r.cap.style.top = (top + 56) + 'px'; r.cap.style.left = (CH.x0 + len - 14) + 'px'; }
      if (r.val) {
        const shown = len > 150 && p > 0.3;
        sty(r.val, 'display', shown ? 'block' : 'none');
        if (shown) {
          const v = r.d.val * 100 * Math.min(1, p);
          r.val.textContent = (p > 0.996 ? pct(r.d.val) : v.toFixed(1)) + '%';
          r.val.style.top = (top + 56) + 'px';
          sty(r.val, 'transform', `translateX(-100%) translateX(${(CH.x0 + len - 24).toFixed(2)}px)`);
          sty(r.val, 'opacity', nv.o >= 0.999 ? '1' : nv.o.toFixed(3));
        }
      }
    }
    const tt = phase === 3 ? tops.my - 40 : tops.fv - 25, bb = (phase === 3 ? tops.gs : tops.gs) + 190;
    const dv = phase === 3 ? vis(t, tc - 0.3) : { o: 1, b: 0 };
    sty(dash, 'display', dv.o > 0.01 ? 'block' : 'none');
    dash.style.top = tt + 'px'; sty(dash, 'height', (bb - tt) + 'px'); sty(dash, 'opacity', dv.o.toFixed(3));
    sty(dashLbl, 'display', dv.o > 0.01 ? 'block' : 'none'); dashLbl.style.top = (bb + 8) + 'px'; sty(dashLbl, 'opacity', dv.o.toFixed(3));
  }
  function drawHeroA(t, phase) {
    const tops = phase === 3 ? TOPS3 : TOPS4;
    const tg = heroMyTarget(tops);
    let m, o = 1, b = 0, num;
    if (phase === 3) {
      const v = vis(t, A.pct766 - 0.3);
      o = v.o; b = v.b * 1.2;
      const cnt = eo3((t - (A.pct766 + 0.15 - 0.55)) / 0.55);
      num = cnt >= 1 ? HERO_TXT : (M.acc * 100 * cnt).toFixed(1) + '%';
      m = eio((t - (A.classic - 0.3)) / 0.55);
    } else { m = 1; num = HERO_TXT; }
    heroA.textContent = num;
    const cx = lerp(960, tg.cx, m), cy = lerp(470, tg.cy, m), s = lerp(1, tg.s, m);
    heroA.style.color = mixCol(MINT, '#0A0C10', clamp((m - 0.55) / 0.45));
    put(heroA, { o, b, tx: cx - HW / 2, ty: cy - 150, s });
  }

  // ===== S4 head (and S7 map): image wrappers =====
  function imgWrap(parent, name, cx, cy, k) {
    const w = mk(parent, null, `position:absolute;left:0;top:0;width:1400px;height:1400px;transform-origin:0 0`);
    const im = mk(w, null, 'position:absolute;left:0;top:0;width:1400px;height:1400px', null, 'img'); im.src = '../assets/' + name;
    w._set = (cx_, cy_, k_) => sty(w, 'transform', `translate(${(cx_ - 700 * k_).toFixed(2)}px,${(cy_ - 700 * k_).toFixed(2)}px) scale(${k_.toFixed(5)})`);
    w._set(cx, cy, k);
    return w;
  }
  const K4 = 960 / 1400, C4 = { x: 960, y: 610 };
  const w4 = imgWrap(s4h, 'saliency64_dark.png', C4.x, C4.y, K4);
  const svg4 = svgEl(w4, 'svg', { width: 1400, height: 1400, viewBox: '0 0 1400 1400' });
  const NAMEIDX = n => SN.names.indexOf(n);
  const TOP5 = M.top5;
  const ring4 = [], lab4 = [];
  TOP5.forEach((n, i) => {
    const [px, py] = SN.xy[NAMEIDX(n)];
    const r = svgEl(svg4, 'circle', { cx: px, cy: py, r: 26 / K4, fill: 'none', stroke: RED, 'stroke-width': 5 / K4 });
    ring4.push(r);
    const dx = px - 700, dy = py - 700, d = Math.hypot(dx, dy) || 1;
    const off = 70 / K4;
    const OFFS = { AF8: [-95, 6], F7: [-70, -22], F8: [70, -22], FT7: [-85, 0], FT8: [85, 0] };
    const lx = OFFS[n] ? px + OFFS[n][0] / K4 : px + dx / d * off, ly = OFFS[n] ? py + OFFS[n][1] / K4 : py + dy / d * off;
    lab4.push(mk(w4, 'lbl', `left:${lx}px;top:${ly}px;font-size:${36 / K4}px;font-weight:700;color:${TXT};background:rgba(10,12,16,0.88);padding:${5 / K4}px ${14 / K4}px;border-radius:${12 / K4}px;transform:translate(-50%,-50%)`, n));
  });
  // eyes (line-drawn)
  function eyePath() { return 'M -95 0 Q 0 -62 95 0 Q 0 62 -95 0 Z'; }
  const eyes4 = svgEl(svg4, 'g', {});
  [-1, 1].forEach(sd => {
    const g = svgEl(eyes4, 'g', { transform: `translate(${700 + sd * 215 / K4 * K4 / K4 * 1}, ${150}) scale(${1 / K4})` });
    g.setAttribute('transform', `translate(${700 + sd * 245 / K4},${85}) scale(${1 / K4})`);
    svgEl(g, 'path', { d: eyePath(), fill: 'none', stroke: TXT, 'stroke-width': 5, 'stroke-linejoin': 'round' });
    svgEl(g, 'circle', { cx: 0, cy: 0, r: 30, fill: 'none', stroke: TXT, 'stroke-width': 4 });
  });
  const cS4a = mkCap(hud, 'which electrodes did it use most?', 'left:0;top:52px;width:1920px;text-align:center;font-size:64px;font-weight:700');
  const cS4b = mkCap(hud, 'right next to the _eyes_', 'left:0;top:52px;width:1920px;text-align:center;font-size:64px;font-weight:700');
  const cChap = mkCap(hud, 'But my first version scored higher.', 'left:0;top:440px;width:1920px;text-align:center;font-size:96px;font-weight:700');

  // ===== S5 =====
  const scr = mk(s5, null, 'position:absolute;left:360px;top:170px;width:1200px;height:300px;border-radius:22px;border:2px solid #2B3340;background:#0E1217;box-sizing:border-box');
  const tgL = mk(s5, null, 'position:absolute;left:480px;top:286px;width:68px;height:68px;border-radius:34px;background:' + TXT);
  const tgR = mk(s5, null, 'position:absolute;left:1372px;top:286px;width:68px;height:68px;border-radius:34px;background:' + TXT);
  const eyeSvg5 = svgEl(s5, 'svg', { width: 1920, height: 1080, viewBox: '0 0 1920 1080' });
  const pup = [];
  [-1, 1].forEach(sd => {
    const g = svgEl(eyeSvg5, 'g', { transform: `translate(${960 + sd * 150},600)` });
    svgEl(g, 'path', { d: eyePath(), fill: 'none', stroke: TXT, 'stroke-width': 5, 'stroke-linejoin': 'round' });
    pup.push([svgEl(g, 'circle', { cx: 0, cy: 0, r: 26, fill: 'none', stroke: TXT, 'stroke-width': 4 }), svgEl(g, 'circle', { cx: 0, cy: 0, r: 13, fill: TXT })]);
  });
  const gaze = new Track(0).to(A.l5 + 0.4, -32, { w: 22, z: 0.7 }).to(A.l5 + 1.72, 32, { w: 22, z: 0.7 });
  const chip5a = mk(s5, 'chip', 'left:0;top:716px;height:76px;padding:0 34px;line-height:74px;font-size:44px;font-weight:600',
    'only the eye channels: <b style="color:' + MINT + '">' + pct(M.eye) + '%</b>');
  const chip5b = mk(s5, 'chip', 'left:0;top:812px;height:76px;padding:0 34px;line-height:74px;font-size:44px;font-weight:600',
    '64-ch model, frontal channels zeroed: <b style="color:' + MINT + '">' + pct(M.frontal0) + '%</b>');
  [chip5a, chip5b].forEach(c => { sty(c, 'display', 'block'); const w = c.offsetWidth; c.style.left = (960 - w / 2) + 'px'; });
  const cS5a = mkCap(hud, 'the target sat on one side of the screen', 'left:0;top:52px;width:1920px;text-align:center;font-size:64px;font-weight:700');
  const cS5b = mkCap(hud, 'people glance at it', 'left:0;top:52px;width:1920px;text-align:center;font-size:64px;font-weight:700');
  const cS5c = mkCap(hud, 'It was partly watching the *eyes*.', 'left:0;top:930px;width:1920px;text-align:center;font-size:90px;font-weight:800');

  // ===== S6 =====
  const K6 = 0.683;
  const svg6 = svgEl(s6, 'svg', { width: 1920, height: 1080, viewBox: '0 0 1920 1080' });
  const outline6 = svgEl(svg6, 'circle', { cx: 0, cy: 0, r: 0, fill: 'none', stroke: LGREY, 'stroke-width': 3, opacity: 0.85 });
  const nose6 = svgEl(svg6, 'path', { d: '', fill: 'none', stroke: LGREY, 'stroke-width': 3, 'stroke-linejoin': 'round', opacity: 0.85 });
  const MOTOR = new Set(M.motor_ch);
  const dots6 = SN.names.map((n, i) => ({ n, i, motor: MOTOR.has(n), el: svgEl(svg6, 'circle', { cx: 0, cy: 0, r: 9, fill: LGREY }) }));
  const mxs = dots6.filter(d => d.motor).map(d => SN.xy[d.i][0]); const mxMin = Math.min(...mxs), mxMax = Math.max(...mxs);
  const hx6 = new Track(960).to(A.pct766b - 0.5, 560, { w: 12, z: 1 }).to(A.l7 - 0.05, 960, { w: 11, z: 1 });
  const hk6 = new Track(K6).to(A.pct766b - 0.5, 0.62, { w: 12, z: 1 }).to(A.l7 - 0.05, 0.6565, { w: 11, z: 1 });
  const hy6 = new Track(585).to(A.l7 - 0.05, 592, { w: 11, z: 1 });
  const heroB = mkHero(s6);
  heroB.textContent = HERO_TXT;
  const heroBsub = mk(s6, 'cap', 'left:0;top:0;width:1920px;text-align:center;font-size:40px;font-weight:600;color:' + MUT, 'same model, no eye channels');
  const cS6 = mkCap(hud, 'retrained on 21 motor-cortex channels only', 'left:0;top:52px;width:1920px;text-align:center;font-size:64px;font-weight:700');

  // ===== S7 =====
  const w7 = imgWrap(s7, 'erd_mu_dark.png', 960, 592, 0.6565);
  const svg7 = svgEl(w7, 'svg', { width: 1400, height: 1400, viewBox: '0 0 1400 1400' });
  const K7 = 0.6565;
  const ring7 = [];
  const lab7 = [];
  [['C3', 'C3 &nbsp;' + M.C3.toFixed(2).replace('-', '&minus;'), -1], ['C4', 'C4 &nbsp;+' + M.C4.toFixed(2), 1]].forEach(([n, txt, sd]) => {
    const [px, py] = SN.xy[NAMEIDX(n)];
    ring7.push(svgEl(svg7, 'circle', { cx: px, cy: py, r: 30 / K7, fill: 'none', stroke: TXT, 'stroke-width': 5 / K7 }));
    lab7.push(mk(w7, 'lbl', `left:${px}px;top:${py - 78 / K7}px;font-size:${38 / K7}px;font-weight:700;color:${TXT};background:rgba(10,12,16,0.9);padding:${6 / K7}px ${16 / K7}px;border-radius:${14 / K7}px;transform:translate(-50%,-50%)`, txt));
  });
  const cS7a = mkCap(hud, 'brain data: mu rhythm (8-13 Hz)', 'left:0;top:34px;width:1920px;text-align:center;font-size:60px;font-weight:700');
  const cS7s = mk(hud, 'cap', 'left:0;top:104px;width:1920px;text-align:center;font-size:34px;font-weight:600;color:' + MUT, 'right-fist minus left-fist trials, 66 training people');
  const cS7b = mkCap(hud, 'one hand imagined, the other side goes quiet', 'left:0;top:982px;width:1920px;text-align:center;font-size:64px;font-weight:700');

  // ===== S8 / S9 =====
  const cS8a = mkCap(s8, 'A replay of recorded lab data.', 'left:0;top:400px;width:1920px;text-align:center;font-size:76px;font-weight:700');
  const cS8b = mkCap(s8, 'Not a live headset. Not a medical device.', 'left:0;top:540px;width:1920px;text-align:center;font-size:76px;font-weight:700;color:' + LGREY);
  const cS9 = mk(s9, 'cap', 'left:0;top:410px;width:1920px;text-align:center;font-size:92px;font-weight:700', 'Which hand is this brain imagining?');
  const cS9u = mk(s9, 'cap', 'left:0;top:548px;width:1920px;text-align:center;font-size:44px;font-weight:600;color:' + MINT, 'saamirkhrl.github.io/which-hand-eeg');

  // ---------- seek ----------
  const TRY = A.try, L8END = TRY - 0.2;
  function seek(t) {
    // ---- S1 ----
    {
      const c = { ts: 0, te: A.l2 + 0.35, z: [1, 1.08], ry: [3, -2], dx: -8, dy: -2 };
      if (shotApply(s1, t, [null, A.l2 - 0.05], c, { sOut: 1.5, bOut: 14, dOut: 0.4 })) {
        drawS1(t);
        let v = vis(t, A.was - 0.1, A.l2 - 0.3);
        put(s1Left, { o: v.o, b: v.b, ty: v.dy });
        v = vis(t, A.was + 0.05, A.l2 - 0.3); put(s1Or, { o: v.o, b: v.b, ty: v.dy });
        v = vis(t, A.was + 0.2, A.l2 - 0.3); put(s1Right, { o: v.o, b: v.b, ty: v.dy });
        v = vis(t, A.l1 + 0.6, A.l2 - 0.4); put(s1Lab, { o: v.o, b: v.b, ty: v.dy });
      }
    }
    // ---- S2 ----
    {
      const c = { ts: A.l2 - 0.05, te: Math.max(A.l3, A.pct766 - 0.75), z: [1, 1.03], ry: [-3, 2], rx: [2, 0], dx: 4 };
      if (shotApply(s2, t, [A.l2 - 0.05, Math.max(A.l3, A.pct766 - 0.75)], c, { sIn: 1.75, bIn: 10, dIn: 0.55, sOut: 1.12, bOut: 10, dOut: 0.3 })) {
        const vc = vis(t, A.l2 + 0.3); put(chip2, { o: vc.o, b: vc.b, ty: vc.dy });
        const u0 = t - T2;
        const idx = u0 < 0 ? -1 : clamp(Math.floor(u0 / TPER), 0, 3);
        let ov = { o: 0, b: 0, dy: 0 }, rev = 0;
        if (idx >= 0) {
          const u = t - (T2 + idx * TPER);
          const inn = stepR(u, { w: 26, z: 1 });
          const x = idx < 3 ? clamp((u - 0.78) / 0.12) : 0;
          ov = { o: inn * (1 - x * x), b: (1 - inn) * 10 + x * x * 10, dy: (1 - inn) * 14 };
          rev = clamp(u / 0.55);
          if (idx !== setModuleText.cur) { setModuleText(idx); setModuleText.cur = idx; }
        }
        drawEEG(idx, eo3(rev));
        sty(ecv, 'opacity', ov.o.toFixed(3)); sty(ecv, 'filter', ov.b > 0.05 ? `blur(${ov.b.toFixed(2)}px)` : 'none');
        for (const e of [mSubj, mVerd, mTruth, mChip]) put(e, { o: ov.o, b: ov.b, ty: ov.dy });
        const pp = probTrack.at(t);
        const dv = idx >= 0 ? 1 : 0;
        put(dotP, { o: dv, b: 0, tx: 40 + 470 * pp - 25, ty: 0 });
      }
    }
    // ---- S2b: caption + ticker, counter morph ----
    {
      const c = { ts: A.l2, te: A.pct766, dy: -2 };
      if (shotApply(s2b, t, [A.people21 - 0.1, A.pct766 - 0.12], c, { dIn: 0.2, dOut: 0.18, bIn: 8, bOut: 10 })) {
        capDraw(cPeople, t, A.people21 - 0.1, A.pct766 - 0.35);
        const nShown = clamp(Math.floor((t - DOT_T0) / DOT_DT) + 1, 0, NDOT);
        for (let i = 0; i < NDOT; i++) {
          const e = stepR(t - (DOT_T0 + i * DOT_DT), { w: 30, z: 0.75 });
          put(dotFill[i], { o: clamp(e * 1.6), b: 0, s: 0.4 + 0.6 * e });
        }
        const o = vis(t, A.people21 + 0.1);
        let mtxt = nShown > 0 ? `${cumC[nShown - 1]} / ${cumN[nShown - 1]}` : '0 / 0';
        if (ctr._t !== mtxt) { ctr._t = mtxt; ctr.textContent = mtxt; }
        const m = eio((t - (A.pct766 - 0.3)) / 0.4);
        put(ctr, { o: o.o * (1 - clamp(m * 1.4)), b: o.b + m * 12, tx: lerp(0, 960 - 1510, m), ty: lerp(0, 470 - dotsY, m), s: lerp(1, 3.6, m) });
        for (let i = 0; i < NDOT; i++) { /* ring dots follow container fade */ }
      }
    }
    // ---- S3 / S4 chart ----
    {
      let on = false;
      if (t < A.l4 + 0.001) {
        const c = { ts: A.pct766 - 0.4, te: A.l4, z: [1, 1.05], ry: [-1, 2], dy: -1.5, ox: 960, oy: 470 };
        on = shotApply(s3, t, [A.pct766 - 0.3, A.l4], c, { hard: true, dIn: 0.3, sIn: 0.82, bIn: 14 });
        if (on) {
          drawChart(t, 3); drawHeroA(t, 3);
          const v = vis(t, A.pct766 + 0.2, A.classic - 0.4);
          put(heroSub, { o: v.o, b: v.b, ty: v.dy });
        }
      } else {
        const c = { ts: A.pct798 - 0.4, te: A.checked - 0.1, z: [1.0, 1.07], ry: [-9, 3], rx: [3, 0], dx: 3, ox: 960, oy: 520 };
        on = shotApply(s3, t, [A.pct798 - 0.4, A.checked - 0.1], c, { dIn: 0.4, sIn: 0.9, bIn: 12, sOut: 1.7, bOut: 16, dOut: 0.3, xOut: -500 });
        if (on) { drawChart(t, 4); drawHeroA(t, 4); sty(heroSub, 'display', 'none'); }
      }
    }
    // ---- S4 chapter card ----
    capDraw(cChap, t, A.l4 + 0.05, A.pct798 - 0.5);
    // ---- S4 head ----
    {
      const c = { ts: A.checked - 0.1, te: A.l5, z: [0.95, 1.07], rx: [4, 4], ry: [-4, 2], dx: -2, ox: 960, oy: 610 };
      if (shotApply(s4h, t, [A.checked - 0.1, A.l5 - 0.1], c, { dIn: 0.45, sIn: 0.7, bIn: 18, xIn: 260, sOut: 1.15, bOut: 10, dOut: 0.3 })) {
        for (let i = 0; i < 5; i++) {
          const ti = A.forehead - 0.2 + 0.18 * i;
          const e = stepR(t - ti, { w: 22, z: 0.75 });
          attr(ring4[i], 'opacity', clamp(e * 1.5).toFixed(3));
          attr(ring4[i], 'r', ((26 + (1 - e) * 22) / K4).toFixed(2));
          sty(lab4[i], 'transform', 'translate(-50%,-50%)'); sty(lab4[i], 'opacity', clamp((e - 0.1) * 1.3).toFixed(3));
          sty(lab4[i], 'display', e > 0.05 ? 'block' : 'none');
        }
        const ve = vis(t, A.eyes - 0.1);
        attr(eyes4, 'opacity', clamp(ve.e).toFixed(3));
      }
      capDraw(cS4a, t, A.checked + 0.1, A.eyes - 0.2, { dOut: 0.14 });
      capDraw(cS4b, t, A.eyes - 0.1, A.l5 - 0.1);
    }
    // ---- S5 ----
    {
      const c = { ts: A.l5 - 0.1, te: A.l6, z: [1, 1.03], dx: 14, dy: -1, ry: [2, -1] };
      if (shotApply(s5, t, [A.l5 - 0.1, A.l6 - 0.05], c, { dIn: 0.35, sIn: 1.12, bIn: 10, sOut: 1.1, bOut: 10, dOut: 0.3 })) {
        let v = vis(t, A.l5 + 0.3); const l = A.l5 + 1.55;
        const vl = vis(t, A.l5 + 0.3, l); put(tgL, { o: vl.o, b: vl.b, s: 0.5 + 0.5 * vl.e });
        const vr = vis(t, l + 0.05); put(tgR, { o: vr.o, b: vr.b, s: 0.5 + 0.5 * vr.e });
        const g = gaze.at(t);
        pup.forEach(([iris, p]) => { attr(iris, 'cx', g.toFixed(2)); attr(p, 'cx', g.toFixed(2)); });
        v = vis(t, A.chunk - 0.6); put(chip5a, { o: v.o, b: v.b, ty: v.dy * 1.4 });
        v = vis(t, A.chunk - 0.45); put(chip5b, { o: v.o, b: v.b, ty: v.dy * 1.4 });
      }
    }
    capDraw(cS5a, t, A.l5 + 0.2, A.glanced - 0.2);
    capDraw(cS5b, t, A.glanced - 0.1, A.l6 - 0.1);
    // the S5 big line sits in the HUD so the camera does not push it off screen
    if (t >= A.l5 - 0.2 && t < A.l6 + 0.1) capDraw(cS5c, t, A.chunk + 0.4, A.l6 - 0.05, { dOut: 0.2 }); else put(cS5c, { o: 0 });
    // ---- S6 ----
    {
      const c = { ts: A.l6 - 0.05, te: A.l7 + 0.2, z: [1, 1.04], ry: [4, -3], rx: [3, 0], dx: -4, ox: 960, oy: 540 };
      if (shotApply(s6, t, [A.l6 - 0.05, A.l7 + 0.05], c, { dIn: 0.35, sIn: 1.1, bIn: 10, sOut: 1.0, bOut: 10, dOut: 0.2 })) {
        const hx = hx6.at(t), hk = hk6.at(t), hy = hy6.at(t);
        attr(outline6, 'cx', hx.toFixed(2)); attr(outline6, 'cy', hy.toFixed(2)); attr(outline6, 'r', (556 * hk).toFixed(2));
        const P = (px, py) => `${(hx + (px - 700) * hk).toFixed(1)},${(hy + (py - 700) * hk).toFixed(1)}`;
        attr(nose6, 'd', `M ${P(580, 165)} L ${P(700, 62)} L ${P(820, 165)}`);
        const dimT = A.l6 + 0.4;
        const dm = stepR(t - dimT, { w: 14, z: 1 });
        dots6.forEach(d => {
          const [px, py] = SN.xy[d.i];
          const cx = hx + (px - 700) * hk, cy = hy + (py - 700) * hk;
          let r, op, col;
          if (d.motor) {
            const tp = dimT + 0.05 + ((px - mxMin) / (mxMax - mxMin)) * 0.6;
            const pulse = Math.exp(-Math.pow((t - tp) / 0.13, 2));
            const e = stepR(t - tp, { w: 26, z: 1 });
            r = (9 + 4 * e + 5 * pulse) * (hk / K6);
            op = 1; col = mixCol(LGREY, MINT, e);
          } else {
            r = (9 - 4.5 * dm) * (hk / K6); op = 1 - 0.85 * dm; col = LGREY;
          }
          attr(d.el, 'cx', cx.toFixed(2)); attr(d.el, 'cy', cy.toFixed(2)); attr(d.el, 'r', r.toFixed(2));
          attr(d.el, 'opacity', op.toFixed(3)); attr(d.el, 'fill', col);
        });
        // hero returns from top right
        const tl = A.pct766b + 0.15, q = stepR(t - (tl - 0.45), { w: 6.6 / 0.45, z: 0.9 });
        const hv = vis(t, tl - 0.45, A.l7 - 0.12, 0.2);
        const hs = lerp(0.3, 0.78, q), cxh = lerp(1700, 1330, q), cyh = lerp(130, 470, q);
        put(heroB, { o: hv.o * clamp(q * 3), b: (1 - clamp(q)) * 10 + hv.x * hv.x * 10, tx: cxh - HW / 2, ty: cyh - 150, s: hs });
        const sv = vis(t, tl + 0.05, A.l7 - 0.12, 0.2);
        put(heroBsub, { o: sv.o, b: sv.b, tx: 370, ty: 640 + sv.dy });
      }
    }
    capDraw(cS6, t, A.l6 + 0.3, A.pct766b - 0.45);
    // ---- S7 ----
    {
      const c = { ts: A.l7, te: A.l8, z: [1, 1.07], ry: [-5, 5], rx: [3, 3], ox: 960, oy: 592 };
      if (shotApply(s7, t, [A.l7 - 0.05, A.l8 - 0.1], c, { dIn: 0.35, bIn: 10, sOut: 0.88, bOut: 14, dOut: 0.35 })) {
        const hx = hx6.at(t), hk = hk6.at(t), hy = hy6.at(t);
        w7._set(hx, hy, hk);
        const vv = vis(t, A.l7 + 0.2);
        const rk = Math.max(hk, 0.01);
        const e = stepR(t - (A.l7 + 0.35), { w: 22, z: 0.8 });
        ring7.forEach(r => { attr(r, 'opacity', clamp(e * 1.5).toFixed(3)); });
        lab7.forEach((l, i) => { const ee = stepR(t - (A.l7 + 0.5 + i * 0.15), { w: 22, z: 0.85 }); sty(l, 'opacity', clamp(ee * 1.3).toFixed(3)); sty(l, 'display', ee > 0.03 ? 'block' : 'none'); sty(l, 'transform', 'translate(-50%,-50%)'); });
        // keep markers/labels at constant screen size while the head scales up from the S6 outline
        const sc7 = K7 / rk;
        ring7.forEach((r, i) => { attr(r, 'r', (30 / rk).toFixed(2)); attr(r, 'stroke-width', (5 / rk).toFixed(2)); });
        lab7.forEach(l => { sty(l, 'fontSize', (38 / rk).toFixed(1) + 'px'); });
      }
      capDraw(cS7a, t, A.l7 + 0.3, A.l8 - 0.1, { dOut: 0.12 });
      const v7 = vis(t, A.l7 + 0.55, A.l8 - 0.1, 0.12); put(cS7s, { o: v7.o, b: v7.b, ty: v7.dy });
      capDraw(cS7b, t, A.mu + 0.3, A.l8 - 0.1, { dOut: 0.12 });
    }
    // ---- S8 ----
    {
      const c = { ts: A.l8, te: TRY, z: [1, 1.05], dy: -1 };
      if (shotApply(s8, t, [A.l8 + 0.25, L8END], c, { dIn: 0.3, bIn: 8, sOut: 1.05, bOut: 10, dOut: 0.22 })) {
        capDraw(cS8a, t, A.l8 + 0.3, L8END - 0.05);
        capDraw(cS8b, t, A.medical - 1.2, L8END - 0.05);
      }
    }
    // ---- S9 ----
    {
      const c = { ts: L8END, te: D, z: [1, 1.05], dy: -1 };
      if (shotApply(s9, t, [L8END, null], c, { dIn: 0.4, bIn: 10, sIn: 0.97 })) {
        const v = vis(t, L8END + 0.1); put(cS9, { o: v.o, b: v.b, ty: v.dy });
        const v2 = vis(t, L8END + 0.45); put(cS9u, { o: v2.o, b: v2.b, ty: v2.dy });
      }
    }
    // fade to black
    sty(fadeEl, 'opacity', clamp((t - (D - 0.4)) / 0.4).toFixed(3));
  }
  window.seek = seek;
  seek(0);
  window.READY = true;
})();

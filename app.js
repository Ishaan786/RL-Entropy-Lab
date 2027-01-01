/* RL entropy lab: page logic. The training itself lives in engine.js. */
(function () {
  'use strict';
  const { Lab } = RLLab;
  const $ = id => document.getElementById(id);

  const DEF = { A: 14, Q: 5, H: 64, sftFrac: 0.30, testFrac: 0.20, seed: 0,
    sftSteps: 150, sftLr: 0.01, wd: 0,
    algo: 'grpo', reward: 'verifiable', rlSteps: 300, lr: 0.01, G: 8, B: 16, betaH: 0, betaKL: 0, T: 1 };
  const STRUCT = ['A', 'Q', 'H', 'sftFrac', 'testFrac', 'seed'];
  const LIVE = ['algo', 'reward', 'lr', 'sftLr', 'wd', 'G', 'B', 'betaH', 'betaKL', 'T'];
  const KS = [1, 2, 4, 8, 16, 32, 64];
  const REC = 2;                      // record a history row every REC steps
  const RUN_COLORS = ['--s3', '--s5', '--s6', '--s4', '--s7', '--s8'];
  const MAX_RUNS = 6;
  const METRIC_KEYS = ['acc_test', 'acc_rl', 'acc_sft', 'ent_test', 'ent_rl', 'kl', 'pass8_test', 'conf_wrong_test', 'agree', 'reward'];

  const PRESETS = [
    { name: 'Verifiable reward', blurb: 'The baseline. GRPO with a correct/incorrect reward.', set: {} },
    { name: 'Minimize entropy', blurb: 'Entropy coefficient -0.1. Watch confidently wrong answers appear.', set: { betaH: -0.1 } },
    { name: 'Entropy bonus', blurb: 'Entropy coefficient +0.3. Compare with the baseline over 5 seeds.', set: { betaH: 0.3 } },
    { name: 'Label-free, weak start', blurb: 'The model rewards itself for agreeing with its own most common answer, after a weak warm-up. No answer key in RL.', set: { reward: 'majority', lr: 0.003 } },
    { name: 'Label-free, strong start', blurb: 'Same self-reward after a stronger warm-up (45% of pairs come with answers).', set: { reward: 'majority', lr: 0.003, sftFrac: 0.45 } },
    { name: 'Tight KL leash', blurb: 'KL coefficient 1.0 keeps the model near where it was after warm-up.', set: { betaKL: 1 } },
  ];

  /* ---------------- state ---------------- */
  let cfg = Object.assign({}, DEF);
  let lab = null, queue = [], paused = false, dirty = true, lastExtra = null;
  let warm = null, warmPassK = null, selected = 0, rollState = null, saved = [], nextId = 1, busy = false, presetName = '';

  const labCfg = () => ({ A: cfg.A, Q: cfg.Q, H: cfg.H, sftFrac: cfg.sftFrac, testFrac: cfg.testFrac, seed: cfg.seed,
    algo: cfg.algo, reward: cfg.reward, lr: cfg.lr, sftLr: cfg.sftLr, wd: cfg.wd, G: cfg.G, B: cfg.B, betaH: cfg.betaH, betaKL: cfg.betaKL, T: cfg.T });
  function syncLive() { if (lab) for (const k of LIVE) lab.cfg[k] = cfg[k]; }

  function newLab() {
    lab = new Lab(labCfg());
    queue = []; paused = false; lastExtra = null; warm = null; warmPassK = null; rollState = null; presetName = '';
    selected = lab.sets.test.length ? lab.sets.test[0] : 0;
    dirty = true;
    drawIntro();
  }

  /* ---------------- plain-language intro ---------------- */
  function drawIntro() {
    if (!$('ex-live') || !lab) return;
    const id = lab.sets.test.length ? lab.sets.test[0] : (lab.sets.rl.length ? lab.sets.rl[0] : 0);
    const av = lab.A_[id], bv = lab.Bv[id];
    const kind = lab.sets.test.length ? ' This is one of the pairs kept back for the exam, so the model never trains on it.' : '';
    $('ex-live').innerHTML = '<b>Example from this run.</b> The pair is (a = ' + av + ', b = ' + bv + '). Rule 1 turns ' + av + ' into ' + lab.f[av] +
      ' and Rule 2 turns ' + bv + ' into ' + lab.g[bv] + ', so the correct answer is <b>' + lab.f[av] + '\u00b7' + lab.g[bv] + '</b>.' + kind;
    const list = m => m.map((v, i) => i + '\u2192' + v).join('  ');
    $('ex-rules').innerHTML = '<b>Rule 1</b><span>' + list(lab.f) + '</span><b>Rule 2</b><span>' + list(lab.g) + '</span>';
    const N = cfg.A * cfg.A;
    $('st-1').textContent = 'The model sees the right answer for ' + lab.sets.sft.length + ' of the ' + N + ' pairs and learns from them, like studying with an answer key.';
    $('st-2').textContent = 'On another ' + lab.sets.rl.length + ' pairs it guesses, gets a 1 for right or a 0 for wrong, and repeats what worked. No answer key.';
    $('st-3').textContent = 'The remaining ' + lab.sets.test.length + ' pairs are never used for training. Its score on them shows whether it learned the two rules and can combine them.';
  }
  const go = i => { const el = document.querySelector('#presets .preset[data-i="' + i + '"]'); if (el) el.click(); };
  function wireIntro() {
    $('t-base').onclick = () => go(0);
    $('t-bonus').onclick = () => go(2);
    $('t-min').onclick = () => go(1);
    $('t-cmp').onclick = fairTest;
    $('adv').addEventListener('toggle', () => { dirty = true; });
  }
  async function fairTest() {
    if (busy) return;
    const state = $('cmp-state'), out = $('cmp-out'), btn = $('t-cmp');
    saved = saved.filter(r => !r.cmp);
    if (saved.length > MAX_RUNS - 2) {
      out.textContent = 'This test needs two free rows in the Runs table. Press Clear runs at the bottom of the page and try again.';
      drawRuns(); dirty = true; return;
    }
    btn.disabled = true; out.textContent = ''; drawRuns();
    const jobs = [[0, 'Baseline \u00b7 browser'], [2, 'Uncertainty bonus +0.3 \u00b7 browser']], made = [];
    for (const [i, label] of jobs) {
      state.textContent = 'Running: ' + label + '. About ' + (made.length ? 'halfway done' : 'a few seconds per seed') + '.';
      applyPreset(i);
      const ok = await runSeeds(5, label);
      if (!ok) break;
      saved[saved.length - 1].cmp = true; made.push(saved[saved.length - 1]);
    }
    btn.disabled = false; state.textContent = '';
    if (made.length === 2) {
      const last = arr => arr[arr.length - 1];
      const A = made[0], B = made[1];
      const accA = last(A.m.acc_test), accB = last(B.m.acc_test), sdA = last(A.sd.acc_test), sdB = last(B.sd.acc_test);
      const cwA = last(A.m.conf_wrong_test), cwB = last(B.m.conf_wrong_test);
      const diff = accB - accA, spread = Math.max(sdA, sdB);
      const verdict = Math.abs(diff) < 0.5 * spread ? 'That difference is smaller than the seed-to-seed spread, so there is no clear effect here.'
        : Math.abs(diff) < 1.5 * spread ? 'That difference is about the size of the seed-to-seed spread, so treat it as a hint, not a proof.'
        : 'That difference is larger than the seed-to-seed spread.';
      out.innerHTML = '<b>Result over 5 seeds</b> (mean \u00b1 one standard deviation). Held-out accuracy: baseline <b>' + f2(accA) + ' \u00b1 ' + f2(sdA) +
        '</b>, uncertainty bonus <b>' + f2(accB) + ' \u00b1 ' + f2(sdB) + '</b>. Confidently wrong: baseline <b>' + f2(cwA) + '</b>, bonus <b>' + f2(cwB) + '</b>. ' + verdict +
        ' Both runs are now in the Runs table and drawn on the charts.';
      go(2);
    } else if (!out.textContent) out.textContent = 'The test stopped early. See the message under the Runs table.';
  }

  /* ---------------- theme helpers ---------------- */
  const tok = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  function isDark() {
    const t = document.documentElement.getAttribute('data-theme');
    return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  }
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const mix = (a, b, t) => { const A = hex(a), B = hex(b); return 'rgb(' + A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(',') + ')'; };
  function ramp(stops, t) {
    t = Math.max(0, Math.min(1, isFinite(t) ? t : 0));
    const n = stops.length - 1, i = Math.min(n - 1, Math.floor(t * n));
    return mix(stops[i], stops[i + 1], t * n - i);
  }
  const BLUE = () => isDark() ? ['#1d2a3a', '#1757ac', '#257de0', '#6aabf1', '#cce3fd'] : ['#e8f1fd', '#9dc8f7', '#338ced', '#1b64be', '#154f99'];
  const ORANGE = () => isDark() ? ['#2e2119', '#8a3d12', '#e76624', '#f39a6c', '#fde6d8'] : ['#fdeee4', '#f9b48c', '#f47230', '#c4510f', '#7d3207'];
  function diverge(v) {            // v in [-1, 1]; negative red, positive blue, neutral gray
    const mid = isDark() ? '#383838' : '#efefef', neg = isDark() ? '#eb6263' : '#ec4647', pos = isDark() ? '#338ced' : '#257de0';
    v = Math.max(-1, Math.min(1, isFinite(v) ? v : 0));
    return v < 0 ? mix(mid, neg, -v) : mix(mid, pos, v);
  }

  /* ---------------- formatting ---------------- */
  const f2 = v => isFinite(v) ? v.toFixed(2) : '\u2013';
  const f3 = v => isFinite(v) ? v.toFixed(3) : '\u2013';
  const sign = v => (v >= 0 ? '+' : '\u2212') + Math.abs(v).toFixed(2);
  const algoName = a => a === 'grpo' ? 'GRPO' : a === 'baseline' ? 'Mean baseline' : 'REINFORCE';
  function describe(c) {
    return [algoName(c.algo), c.reward === 'majority' ? 'label-free' : 'verifiable', 'entropy bonus ' + c.betaH, 'KL ' + c.betaKL,
      'learning rate ' + (+c.lr).toPrecision(2), Math.round(c.sftFrac * 100) + '% of pairs with answers'].join(' \u00b7 ');
  }

  /* ---------------- controls ---------------- */
  const CTL = [
    { k: 'A' }, { k: 'Q' }, { k: 'sftFrac', scale: 100, fmt: v => Math.round(v * 100) + '%' }, { k: 'testFrac', scale: 100, fmt: v => Math.round(v * 100) + '%' },
    { k: 'H' }, { k: 'seed', number: true }, { k: 'sftSteps' }, { k: 'sftLr', log: true, fmt: v => v.toPrecision(2) }, { k: 'wd', fmt: v => v.toFixed(3) },
    { k: 'rlSteps' }, { k: 'lr', log: true, fmt: v => v.toPrecision(2) }, { k: 'G' }, { k: 'B' },
    { k: 'betaH', fmt: v => (v > 0 ? '+' : '') + v.toFixed(2) }, { k: 'betaKL', fmt: v => v.toFixed(2) }, { k: 'T', fmt: v => v.toFixed(2) },
  ];
  let structTimer = null;
  function readCtl(c, el) {
    const v = parseFloat(el.value);
    return c.log ? Math.pow(10, v) : c.scale ? v / c.scale : v;
  }
  function writeCtl(c) {
    const el = $('c-' + c.k), v = cfg[c.k];
    el.value = c.log ? Math.log10(v).toFixed(2) : c.scale ? Math.round(v * c.scale) : v;
    const o = $('o-' + c.k);
    if (o) o.textContent = c.fmt ? c.fmt(v) : v;
  }
  function wireControls() {
    for (const c of CTL) {
      writeCtl(c);
      $('c-' + c.k).addEventListener('input', e => {
        let v = readCtl(c, e.target);
        if (!isFinite(v)) return;
        if (c.number) v = Math.max(0, Math.min(99, Math.round(v)));
        cfg[c.k] = v;
        const o = $('o-' + c.k); if (o) o.textContent = c.fmt ? c.fmt(v) : v;
        if (STRUCT.includes(c.k)) { clearTimeout(structTimer); structTimer = setTimeout(() => { newLab(); updateDerived(); }, 180); }
        else { syncLive(); dirty = true; }
        updateDerived();
      });
    }
    for (const k of ['reward', 'algo']) {
      $('c-' + k).value = cfg[k];
      $('c-' + k).addEventListener('change', e => { cfg[k] = e.target.value; syncLive(); updateDerived(); dirty = true; });
    }
  }
  function updateDerived() {
    $('h-Q').textContent = cfg.Q * cfg.Q + ' possible answers, so a random guess is right ' + (100 / (cfg.Q * cfg.Q)).toFixed(1) + '% of the time.';
    $('h-reward').textContent = cfg.reward === 'majority'
      ? 'No labels are read during RL. An answer scores 1 when it matches the most common answer among its G samples.'
      : 'The answer is compared with the true label, as a verifier would do for math or code.';
    if (lab) {
      const s = lab.sets;
      $('derived').textContent = lab.N + ' pairs: ' + s.sft.length + ' with answers in warm-up, ' + s.rl.length + ' for RL, ' + s.test.length + ' held out.';
    }
  }

  /* ---------------- running ---------------- */
  function snapshotWarm() {
    if (lab.history.step[lab.history.step.length - 1] !== lab.step) lab.record();
    const probs = lab.allProbs();
    warm = { test: lab.setStats(probs, 'test'), rl: lab.setStats(probs, 'rl'), kl: 0 };
    warmPassK = lab.passAtK('test', KS);
  }
  function enqueue(phase, n) { if (n > 0) queue.push({ phase, n }); }
  function tickOnce() {
    const job = queue[0]; if (!job) return false;
    if (job.phase === 'sft') lab.sftStep();
    else { if (lab.phase !== 'rl') snapshotWarm(); lastExtra = lab.rlStep(); }
    job.n--;
    const last = job.n === 0;
    if (lab.step % REC === 0 || last) lab.record(job.phase === 'rl' ? lastExtra : null);
    if (last) queue.shift();
    return true;
  }
  function startFull() { newLab(); enqueue('sft', cfg.sftSteps); enqueue('rl', cfg.rlSteps); presetName = ''; updateDerived(); }
  function runSync() {                         // used once at load so the first screen is a finished run
    enqueue('sft', cfg.sftSteps); enqueue('rl', cfg.rlSteps);
    while (queue.length) tickOnce();
  }
  function frame() {
    if (queue.length && !paused) {
      const n = +$('speed').value;
      for (let i = 0; i < n && queue.length; i++) tickOnce();
      dirty = true;
    }
    if (dirty) { dirty = false; render(); }
    requestAnimationFrame(frame);
  }

  function wireRunBar() {
    $('b-reset').onclick = () => { newLab(); presetName = ''; updateDerived(); };
    $('b-sft').onclick = () => { if (lab.phase === 'rl') return; enqueue('sft', cfg.sftSteps); paused = false; dirty = true; };
    $('b-rl').onclick = () => {
      if (lab.phase === 'init' && cfg.sftSteps > 0 && lab.sftSteps === 0) enqueue('sft', cfg.sftSteps);
      enqueue('rl', cfg.rlSteps); paused = false; dirty = true;
    };
    $('b-full').onclick = startFull;
    $('b-pause').onclick = () => { paused = !paused; dirty = true; };
    $('b-step').onclick = () => {
      if (!queue.length) enqueue(lab.phase !== 'rl' && lab.sftSteps < cfg.sftSteps ? 'sft' : 'rl', 1);
      tickOnce(); dirty = true;
    };
    $('speed').onchange = () => { dirty = true; };
  }
  function drawRunBar() {
    const running = queue.length > 0;
    $('b-sft').disabled = lab.phase === 'rl' || running;
    $('b-rl').disabled = running;
    $('b-pause').disabled = !running;
    $('b-pause').textContent = paused ? 'Resume' : 'Pause';
    const left = queue.reduce((s, j) => s + j.n, 0);
    const job = queue[0];
    $('status').textContent = (presetName ? presetName + '. ' : '') + 'Step ' + lab.step + ' (warm-up ' + lab.sftSteps + ', RL ' + lab.rlSteps + '). ' +
      (running ? (paused ? 'Paused with ' : 'Running ' + (job.phase === 'sft' ? 'warm-up' : 'RL') + ', ') + left + ' steps left.' : 'Idle.');
    const ph = [
      ['1 The task', 'done'],
      ['2 Warm-up: shown answers' + (lab.sftSteps ? ' \u00b7 ' + lab.sftSteps + ' steps' : ''), job && job.phase === 'sft' ? 'on' : lab.sftSteps && lab.phase !== 'init' ? 'done' : ''],
      ['3 RL: right or wrong only' + (lab.rlSteps ? ' \u00b7 ' + lab.rlSteps + ' steps' : ''), job && job.phase === 'rl' ? 'on' : lab.rlSteps ? 'done' : ''],
    ];
    $('phases').innerHTML = ph.map(p => '<div class="phase ' + p[1] + '">' + p[0] + '</div>').join('');
  }

  /* ---------------- tiles ---------------- */
  function drawTiles(st, probs) {
    const kl = lab.klToRef(probs);
    const inRL = lab.phase === 'rl' && warm;
    const T = [
      { k: 'Held-out accuracy', s: 'exam score on unseen pairs', v: st.test.acc, d: inRL ? st.test.acc - warm.test.acc : null, good: 1, bar: st.test.acc },
      { k: 'Accuracy on RL pairs', s: 'score on the pairs it practised', v: st.rl.acc, d: inRL ? st.rl.acc - warm.rl.acc : null, good: 1, bar: st.rl.acc },
      { k: 'Held-out entropy (nats)', s: 'how unsure it is (0 = certain)', v: st.test.ent, d: inRL ? st.test.ent - warm.test.ent : null, good: 0 },
      { k: 'Held-out pass@8', s: 'right at least once in 8 tries', v: st.test.pass8, d: inRL ? st.test.pass8 - warm.test.pass8 : null, good: 1, bar: st.test.pass8 },
      { k: 'Confidently wrong, held-out', s: 'sure of a wrong answer (over 80%)', v: st.test.confWrong, d: inRL ? st.test.confWrong - warm.test.confWrong : null, good: -1, bar: st.test.confWrong },
      { k: 'Drift from warm-up (KL)', s: 'how far it has moved since warm-up', v: kl, d: null, good: 0 },
    ];
    $('tiles').innerHTML = T.map(t => {
      const dcls = t.d == null || !t.good ? '' : (t.d * t.good > 0.004 ? 'up' : t.d * t.good < -0.004 ? 'down' : '');
      return '<div class="tile"><div class="k">' + t.k + '</div><div class="s">' + t.s + '</div><div class="v">' + f2(t.v) + '</div><div class="d ' + dcls + '">' +
        (t.d == null ? '&nbsp;' : sign(t.d) + ' vs warm-up') + '</div>' +
        (t.bar != null ? '<div class="bar"><i style="width:' + Math.round(100 * Math.max(0, Math.min(1, t.bar))) + '%"></i></div>' : '<div class="bar"></div>') + '</div>';
    }).join('');
  }

  /* ---------------- charts ---------------- */
  function niceTicks(lo, hi, n) {
    const span = (hi - lo) || 1, raw = span / (n - 1), mag = Math.pow(10, Math.floor(Math.log10(raw))), nr = raw / mag;
    const step = (nr < 1.5 ? 1 : nr < 3 ? 2 : nr < 7 ? 5 : 10) * mag, out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function setupCanvas(cv, hpx) {
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = hpx || cv.clientHeight;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    return { ctx, W, H };
  }
  function drawChart(cv) {
    const spec = cv._spec; if (!spec) return;
    const { ctx, W, H } = setupCanvas(cv);
    const ink = tok('--ink'), ink2 = tok('--ink2'), rule = tok('--rule'), panel = tok('--panel');
    const m = { l: 40, r: 14, t: 10, b: 44 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
    let x0 = Infinity, x1 = -Infinity;
    spec.series.forEach(s => s.x.forEach((v, i) => { if (isFinite(s.y[i])) { x0 = Math.min(x0, v); x1 = Math.max(x1, v); } }));
    if (spec.xDomain) { x0 = spec.xDomain[0]; x1 = spec.xDomain[1]; }
    if (!isFinite(x0)) { ctx.fillStyle = ink2; ctx.font = '13px ' + tok('--font'); ctx.fillText('No data yet. Run warm-up or RL.', m.l, m.t + 24); return; }
    if (x1 === x0) x1 = x0 + 1;
    let y0 = spec.y0, y1 = spec.y1;
    if (y1 == null) { y1 = 0; spec.series.forEach(s => s.y.forEach((v, i) => { if (isFinite(v)) y1 = Math.max(y1, v + (s.sd && isFinite(s.sd[i]) ? s.sd[i] : 0)); })); (spec.hlines || []).forEach(h => { y1 = Math.max(y1, h.y); }); y1 *= 1.08; if (y1 <= 0) y1 = 1; }
    if (y0 == null) y0 = 0;
    const X = v => m.l + (v - x0) / (x1 - x0) * pw, Y = v => m.t + ph - (v - y0) / (y1 - y0) * ph;
    ctx.font = '11px ' + tok('--mono'); ctx.textBaseline = 'middle'; ctx.textAlign = 'right';
    for (const t of niceTicks(y0, y1, 5)) {
      ctx.strokeStyle = rule; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(m.l, Y(t) + .5); ctx.lineTo(W - m.r, Y(t) + .5); ctx.stroke();
      ctx.fillStyle = ink2; ctx.fillText((spec.yfmt || (v => +v.toFixed(2)))(t), m.l - 6, Y(t));
    }
    ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = ink2;
    const xt = spec.xTicks || niceTicks(x0, x1, 6).map(v => ({ v, label: String(v) }));
    xt.forEach(t => { if (t.v >= x0 - 1e-9 && t.v <= x1 + 1e-9) ctx.fillText(t.label, X(t.v), H - m.b + 7); });
    ctx.fillText(spec.xlabel || '', m.l + pw / 2, H - 15);
    (spec.hlines || []).forEach(h => { ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = ink2; ctx.beginPath(); ctx.moveTo(m.l, Y(h.y)); ctx.lineTo(W - m.r, Y(h.y)); ctx.stroke(); ctx.restore(); });
    (spec.vlines || []).forEach(v => {
      if (v.x == null || v.x < x0 || v.x > x1) return;
      ctx.save(); ctx.setLineDash([2, 3]); ctx.strokeStyle = ink2; ctx.beginPath(); ctx.moveTo(X(v.x), m.t); ctx.lineTo(X(v.x), m.t + ph); ctx.stroke(); ctx.restore();
      ctx.textAlign = 'left'; ctx.textBaseline = 'top'; const lw = ctx.measureText(v.label).width + 8; ctx.fillStyle = panel; ctx.globalAlpha = 0.9; ctx.fillRect(X(v.x) + 2, m.t + 1, lw, 16); ctx.globalAlpha = 1; ctx.fillStyle = ink2; ctx.fillText(v.label, X(v.x) + 6, m.t + 4);
    });
    ctx.save(); ctx.beginPath(); ctx.rect(m.l, m.t - 2, pw, ph + 4); ctx.clip();
    for (const s of spec.series) {
      if (s.sd) {                                   // band for one standard deviation
        ctx.globalAlpha = 0.16; ctx.fillStyle = s.color; ctx.beginPath();
        let started = false;
        s.x.forEach((v, i) => { if (!isFinite(s.y[i])) return; const yy = Y(s.y[i] + (s.sd[i] || 0)); if (!started) { ctx.moveTo(X(v), yy); started = true; } else ctx.lineTo(X(v), yy); });
        for (let i = s.x.length - 1; i >= 0; i--) if (isFinite(s.y[i])) ctx.lineTo(X(s.x[i]), Y(s.y[i] - (s.sd[i] || 0)));
        ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = s.color; ctx.lineWidth = s.w || 2; ctx.lineJoin = 'round'; ctx.setLineDash(s.dash || []); ctx.beginPath();
      let pen = false;
      s.x.forEach((v, i) => { if (!isFinite(s.y[i])) { pen = false; return; } if (!pen) { ctx.moveTo(X(v), Y(s.y[i])); pen = true; } else ctx.lineTo(X(v), Y(s.y[i])); });
      ctx.stroke(); ctx.setLineDash([]);
      let li = -1; for (let i = s.x.length - 1; i >= 0; i--) if (isFinite(s.y[i])) { li = i; break; }
      if (li >= 0 && !s.noDot) { ctx.fillStyle = s.color; ctx.strokeStyle = panel; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(s.x[li]), Y(s.y[li]), 4, 0, 6.2832); ctx.stroke(); ctx.fill(); }
    }
    ctx.restore();
    if (cv._hx != null && cv._hx >= m.l && cv._hx <= W - m.r) {
      const hv = x0 + (cv._hx - m.l) / pw * (x1 - x0), rows = [];
      let snapX = null;
      for (const s of spec.series) {
        let bi = -1, bd = Infinity;
        s.x.forEach((v, i) => { if (isFinite(s.y[i]) && Math.abs(v - hv) < bd) { bd = Math.abs(v - hv); bi = i; } });
        if (bi >= 0) { rows.push({ s, i: bi }); if (snapX == null || bd < Math.abs(snapX - hv)) snapX = s.x[bi]; }
      }
      if (rows.length) {
        ctx.strokeStyle = ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(snapX) + .5, m.t); ctx.lineTo(X(snapX) + .5, m.t + ph); ctx.stroke();
        rows.forEach(r => { ctx.fillStyle = r.s.color; ctx.strokeStyle = panel; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(r.s.x[r.i]), Y(r.s.y[r.i]), 4, 0, 6.2832); ctx.stroke(); ctx.fill(); });
        ctx.font = '12px ' + tok('--mono'); ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
        const head = (spec.xfmt || (v => 'step ' + v))(snapX);
        const lines = rows.map(r => r.s.name + '  ' + (spec.yfmtTip || f3)(r.s.y[r.i]) + (r.s.sd && isFinite(r.s.sd[r.i]) ? ' \u00b1 ' + f3(r.s.sd[r.i]) : ''));
        const tw = Math.max(ctx.measureText(head).width, ...lines.map(l => ctx.measureText(l).width + 16)) + 16, th = 22 + lines.length * 18;
        let bx = X(snapX) + 12; if (bx + tw > W - 4) bx = X(snapX) - 12 - tw;
        const by = m.t + 6;
        ctx.fillStyle = panel; ctx.strokeStyle = rule; ctx.lineWidth = 1; ctx.beginPath(); ctx.roundRect(bx, by, tw, th, 6); ctx.fill(); ctx.stroke();
        ctx.fillStyle = ink2; ctx.fillText(head, bx + 8, by + 12);
        rows.forEach((r, j) => { const yy = by + 30 + j * 18; ctx.fillStyle = r.s.color; ctx.fillRect(bx + 8, yy - 2, 8, 4); ctx.fillStyle = ink; ctx.fillText(lines[j], bx + 22, yy); });
      }
    }
  }
  function putChart(id, spec, legendId) {
    const cv = $(id);
    if (!cv._wired) {
      cv._wired = true;
      cv.addEventListener('pointermove', e => { cv._hx = e.clientX - cv.getBoundingClientRect().left; drawChart(cv); });
      cv.addEventListener('pointerleave', () => { cv._hx = null; drawChart(cv); });
    }
    cv._spec = spec; drawChart(cv);
    $(legendId).innerHTML = spec.series.filter(s => s.legend !== false).map(s =>
      '<span><i class="' + (s.dash ? 'dash' : '') + '" style="background:' + s.color + ';color:' + s.color + '"></i>' + s.name + '</span>').join('');
  }
  const visibleRuns = () => saved.filter(r => r.visible);
  function overlay(key, extra) {
    return visibleRuns().filter(r => r.m[key]).map(r => Object.assign({ name: r.name + (r.seeds > 1 ? ' (' + r.seeds + ' seeds)' : ''), x: r.steps, y: r.m[key], sd: r.sd && r.sd[key], color: tok(r.color), w: 1.8 }, extra || {}));
  }
  function drawCharts() {
    const H = lab.history, rlx = lab.phase === 'rl' ? lab.rlStart : null;
    const vl = [{ x: rlx, label: 'RL starts' }];
    const ink2 = tok('--ink2'), s1 = tok('--s1'), s2 = tok('--s2'), s7 = tok('--s7'), s8 = tok('--s8');
    putChart('ch-acc', { xlabel: 'training step', y0: 0, y1: 1, vlines: vl, series: [
      { name: 'held-out pairs', x: H.step, y: H.acc_test, color: s1, w: 2.5 },
      { name: 'RL pairs', x: H.step, y: H.acc_rl, color: s2, w: 2 },
      { name: 'warm-up pairs', x: H.step, y: H.acc_sft, color: ink2, w: 1.5, dash: [5, 4] },
      ...overlay('acc_test').map(s => Object.assign(s, { name: 'saved: ' + s.name })),
    ] }, 'lg-acc');
    putChart('ch-ent', { xlabel: 'training step', y0: 0, vlines: vl, yfmtTip: f3, hlines: [{ y: Math.log(lab.V) }], series: [
      { name: 'held-out pairs', x: H.step, y: H.ent_test, color: s1, w: 2.5 },
      { name: 'RL pairs', x: H.step, y: H.ent_rl, color: s2, w: 2 },
      ...overlay('ent_test').map(s => Object.assign(s, { name: 'saved: ' + s.name })),
    ] }, 'lg-ent');
    const lk = k => Math.log2(k);
    const pkNow = lab.passAtK('test', KS);
    const pkSeries = [];
    if (warmPassK) pkSeries.push({ name: 'after warm-up', x: KS.map(lk), y: warmPassK, color: ink2, w: 1.8, dash: [5, 4] });
    pkSeries.push({ name: 'now', x: KS.map(lk), y: pkNow, color: s1, w: 2.5 });
    visibleRuns().filter(r => r.passk).forEach(r => pkSeries.push({ name: 'saved: ' + r.name, x: r.passk.k.map(lk), y: r.passk.test, color: tok(r.color), w: 1.8 }));
    putChart('ch-pk', { xlabel: 'k samples', y0: 0, y1: 1, xDomain: [0, 6], xTicks: KS.map(k => ({ v: lk(k), label: String(k) })), xfmt: v => 'k = ' + Math.round(Math.pow(2, v)), series: pkSeries }, 'lg-pk');
    putChart('ch-sig', { xlabel: 'training step', y0: 0, y1: 1, vlines: vl, series: [
      { name: 'reward agrees with truth', x: H.step, y: H.agree, color: s7, w: 2.5 },
      { name: 'confidently wrong, held-out', x: H.step, y: H.conf_wrong_test, color: s8, w: 2 },
      { name: 'mean reward per batch', x: H.step, y: H.reward, color: ink2, w: 1.5, dash: [5, 4] },
    ] }, 'lg-sig');
  }

  /* ---------------- policy map ---------------- */
  function drawGrid(probs) {
    const cv = $('grid'), { ctx, W, H } = setupCanvas(cv, cv.clientWidth);
    const A = lab.cfg.A, ml = 22, mt = 22, cell = (W - ml - 2) / A, mode = $('gridmode').value, fade = $('fade').checked;
    const ink = tok('--ink'), ink2 = tok('--ink2'), splitCol = { sft: ink, rl: tok('--s2'), test: tok('--s7') };
    const bl = BLUE(), og = ORANGE(), lnV = Math.log(lab.V);
    ctx.font = '10px ' + tok('--mono'); ctx.fillStyle = ink2; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (let i = 0; i < A; i++) {
      if (cell >= 17 || i % 2 === 0) { ctx.fillText(i, ml + (i + .5) * cell, mt - 9); ctx.fillText(i, ml - 10, mt + (i + .5) * cell); }
    }
    ctx.fillText('b', ml + A * cell / 2, 6); ctx.fillText('a', 6, mt + A * cell / 2);
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) {
      const id = a * A + b, p = probs[id], y = lab.Y[id];
      let am = 0; for (let k = 1; k < p.length; k++) if (p[k] > p[am]) am = k;
      let col;
      if (mode === 'pcorrect') col = ramp(bl, p[y]);
      else if (mode === 'entropy') { let h = 0; for (let k = 0; k < p.length; k++) if (p[k] > 1e-12) h -= p[k] * Math.log(p[k]); col = ramp(og, h / lnV); }
      else col = diverge((am === y ? 1 : -1) * p[am]);
      const x = ml + b * cell, yy = mt + a * cell;
      ctx.globalAlpha = fade && lab.split[id] !== 'test' ? 0.22 : 1;
      ctx.fillStyle = col; ctx.fillRect(x + 1, yy + 1, cell - 2, cell - 2);
      ctx.fillStyle = splitCol[lab.split[id]]; const t = Math.max(5, cell * 0.34);
      ctx.beginPath(); ctx.moveTo(x + 1, yy + 1); ctx.lineTo(x + 1 + t, yy + 1); ctx.lineTo(x + 1, yy + 1 + t); ctx.closePath(); ctx.fill(); ctx.strokeStyle = tok('--panel'); ctx.lineWidth = 1.5; ctx.stroke();
      ctx.globalAlpha = 1;
    }
    const sa = Math.floor(selected / A), sb = selected % A;
    ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.strokeRect(ml + sb * cell + 1, mt + sa * cell + 1, cell - 2, cell - 2);
    cv._geom = { ml, mt, cell, A };
    const tri = c => '<b style="border-color:' + c + ' transparent transparent transparent"></b>';
    $('gridkey').innerHTML = '<span>' + tri(splitCol.sft) + 'warm-up pair (has its answer)</span><span>' + tri(splitCol.rl) + 'RL pair (reward only)</span><span>' + tri(splitCol.test) + 'held-out pair (exam)</span>' +
      '<span style="flex-basis:100%">' + ({ pcorrect: 'Darker blue means a higher chance of a correct answer.', entropy: 'Darker orange means the model is less sure.', argmax: 'Blue: best guess is right. Red: best guess is wrong. Deeper color means more confidence.' })[mode] + '</span>';
  }
  function wireGrid() {
    const cv = $('grid');
    cv.addEventListener('click', e => {
      const g = cv._geom; if (!g) return;
      const r = cv.getBoundingClientRect(), b = Math.floor((e.clientX - r.left - g.ml) / g.cell), a = Math.floor((e.clientY - r.top - g.mt) / g.cell);
      if (a >= 0 && b >= 0 && a < g.A && b < g.A) { selected = a * g.A + b; rollState = null; dirty = true; }
    });
    $('gridmode').onchange = $('fade').onchange = () => { dirty = true; };
    $('b-roll').onclick = () => { rollState = { id: selected, data: lab.rollouts(selected, cfg.G), reward: lab.cfg.reward }; dirty = true; };
  }

  /* ---------------- inspector ---------------- */
  const SPLIT_NAME = { sft: 'warm-up pair, has its answer', rl: 'RL pair, reward only', test: 'held-out pair (exam)' };
  function drawInspector(probs) {
    const info = lab.inspect(selected), p = info.p, V = lab.V;
    let am = 0; for (let k = 1; k < V; k++) if (p[k] > p[am]) am = k;
    $('ins-title').innerHTML = 'Pair (a = ' + info.a + ', b = ' + info.b + ') <span class="pill">' + SPLIT_NAME[info.split] + '</span>';
    $('ins-facts').innerHTML = 'correct answer <b>' + lab.label(info.y) + '</b> &nbsp; chance correct <b>' + f2(p[info.y]) + '</b> &nbsp; entropy <b>' + f2(info.entropy) + '</b> &nbsp; best guess <b>' + lab.label(am) + '</b> (' + f2(p[am]) + ')';
    // distribution
    { const cv = $('ins-dist'), { ctx, W, H } = setupCanvas(cv, 120), ink = tok('--ink'), ink2 = tok('--ink2'), rule = tok('--rule');
      const ml = 30, mb = 20, mt = 8, pw = W - ml - 6, ph = H - mb - mt, bw = pw / V;
      ctx.font = '10px ' + tok('--mono'); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = ink2;
      [0, 0.5, 1].forEach(t => { const y = mt + ph - t * ph; ctx.strokeStyle = rule; ctx.beginPath(); ctx.moveTo(ml, y + .5); ctx.lineTo(W - 6, y + .5); ctx.stroke(); ctx.fillText(t, ml - 5, y); });
      for (let k = 0; k < V; k++) {
        const h = p[k] * ph; ctx.fillStyle = k === info.y ? tok('--s1') : ink2; ctx.globalAlpha = k === info.y ? 1 : 0.5;
        const r = Math.min(3, bw / 3); ctx.beginPath(); ctx.roundRect(ml + k * bw + 1, mt + ph - h, Math.max(1, bw - 2), Math.max(1, h), [r, r, 0, 0]); ctx.fill(); ctx.globalAlpha = 1;
      }
      ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = ink;
      [[info.y, 'correct'], [am, 'best guess']].forEach(([k, t], j) => { if (j === 1 && k === info.y) return; ctx.fillText(lab.label(k), ml + (k + .5) * bw, H - mb + 4); });
      ctx.strokeStyle = ink; ctx.lineWidth = 1.5; ctx.strokeRect(ml + am * bw + .5, mt + ph - p[am] * ph, bw - 1, Math.max(1, p[am] * ph));
    }
    // rollouts
    const chips = $('ins-chips'), note = $('roll-note');
    if (rollState && rollState.id === selected) {
      const d = rollState.data, maj = d.majority, rm = rollState.reward === 'majority';
      chips.innerHTML = d.answers.map(a => {
        const r = rm ? (a === maj ? 1 : 0) : (a === d.truth ? 1 : 0), ok = a === d.truth;
        return '<span class="chip ' + (ok ? 'ok' : 'no') + (rm && a === maj ? ' maj' : '') + '">' + lab.label(a) + (ok ? ' \u2713' : '') + ' \u00b7 reward ' + r + '</span>';
      }).join('');
      note.textContent = rm ? 'Majority answer ' + lab.label(maj) + (maj === d.truth ? ' is correct.' : ' is wrong, so the reward pushes the model toward a wrong answer.') : '\u2713 marks the correct answer, which earns reward 1.';
    } else { chips.innerHTML = ''; note.textContent = 'Draws ' + cfg.G + ' answers, the same way an RL step does.'; }
    // network strips
    if ($('adv').open) { const cv = $('ins-net'), { ctx, W } = setupCanvas(cv, 96), ml = 56, pw = W - ml - 4, ink2 = tok('--ink2');
      ctx.font = '11px ' + tok('--mono'); ctx.fillStyle = ink2; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      const strip = (y, label, vals, colorOf, gapAt) => {
        ctx.fillStyle = ink2; ctx.fillText(label, 0, y + 9);
        const n = vals.length, w = pw / n;
        vals.forEach((v, i) => { ctx.fillStyle = colorOf(v, i); const gx = gapAt && i >= gapAt ? 4 : 0; ctx.fillRect(ml + i * w + gx, y, Math.max(1, w - 1), 18); });
      };
      strip(2, 'input', info.x, v => v > 0.5 ? tok('--ink') : tok('--wash'), lab.cfg.A);
      strip(38, 'hidden', info.h, v => diverge(v));
      const mz = Math.max(1e-6, ...info.z.map(Math.abs));
      strip(74, 'logits', info.z, v => diverge(v / mz));
    }
    // skills
    { const A = lab.cfg.A, Q = lab.cfg.Q, ia = new Array(A).fill(0), na = new Array(A).fill(0), ib = new Array(A).fill(0), nb = new Array(A).fill(0);
      for (const id of lab.sets.test) {
        const a = lab.A_[id], b = lab.Bv[id], pr = probs[id]; let pa = 0, pb = 0;
        for (let v = 0; v < Q; v++) pa += pr[lab.f[a] * Q + v];
        for (let u = 0; u < Q; u++) pb += pr[u * Q + lab.g[b]];
        ia[a] += pa; na[a]++; ib[b] += pb; nb[b]++;
      }
      const bars = (id, sum, cnt) => {
        const cv = $(id), { ctx, W, H } = setupCanvas(cv, 56), ml = 16, bw = (W - ml) / A, ink2 = tok('--ink2');
        ctx.font = '10px ' + tok('--mono'); ctx.fillStyle = ink2; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillText('1', ml - 3, 5); ctx.fillText('0', ml - 3, H - 15);
        for (let i = 0; i < A; i++) {
          if (!cnt[i]) continue; const v = sum[i] / cnt[i], h = v * (H - 22);
          ctx.fillStyle = tok('--s1'); ctx.beginPath(); ctx.roundRect(ml + i * bw + 1, H - 16 - h, Math.max(1, bw - 2), Math.max(1, h), [2, 2, 0, 0]); ctx.fill();
        }
        ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = ink2;
        for (let i = 0; i < A; i += (bw < 14 ? 2 : 1)) ctx.fillText(i, ml + (i + .5) * bw, H - 13);
      };
      bars('sk-a', ia, na); bars('sk-b', ib, nb);
    }
    // W1 heatmap
    if ($('adv').open) { const cv = $('ins-w1'), { ctx, W, H } = setupCanvas(cv, 120), m = lab.model, nin = m.inDim, nh = m.H;
      let mx = 1e-6; for (let i = 0; i < m.W1.length; i++) mx = Math.max(mx, Math.abs(m.W1[i]));
      const cw = W / nin, ch = H / nh;
      for (let j = 0; j < nh; j++) for (let i = 0; i < nin; i++) { ctx.fillStyle = diverge(m.W1[j * nin + i] / mx); ctx.fillRect(i * cw, j * ch, cw + .5, ch + .5); }
      ctx.strokeStyle = tok('--ink'); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(lab.cfg.A * cw, 0); ctx.lineTo(lab.cfg.A * cw, H); ctx.stroke();
    }
  }

  /* ---------------- runs ---------------- */
  const last = a => { for (let i = a.length - 1; i >= 0; i--) if (isFinite(a[i])) return a[i]; return NaN; };
  function snapshotRun() {
    const H = lab.history, m = {};
    for (const k of METRIC_KEYS) m[k] = H[k === 'ent_test' ? 'ent_test' : k].slice();
    return { steps: H.step.slice(), m, sd: null, passk: { k: KS.slice(), test: lab.passAtK('test', KS) }, seeds: 1 };
  }
  function addRun(r) {
    if (saved.length >= MAX_RUNS) { msg('Six runs are the limit. Clear runs to add more.', true); return false; }
    const used = saved.map(s => s.color), color = RUN_COLORS.find(c => !used.includes(c)) || RUN_COLORS[0];
    saved.push(Object.assign({ id: nextId++, visible: true, color }, r)); drawRuns(); dirty = true; return true;
  }
  function msg(t, bad) { const el = $('msg'); el.textContent = t; el.style.color = bad ? tok('--bad') : tok('--ink2'); }
  function metricsCells(m, seeds) {
    return '<td class="n">' + seeds + '</td><td class="n">' + f2(last(m.acc_test || [])) + '</td><td class="n">' + f2(last(m.ent_test || [])) + '</td><td class="n">' +
      f2(m.pass8_test ? last(m.pass8_test) : NaN) + '</td><td class="n">' + f2(m.conf_wrong_test ? last(m.conf_wrong_test) : NaN) + '</td>';
  }
  function drawLive() {                          // cheap: runs every frame, holds no controls
    const el = $('live-body'); if (!el) return;
    el.innerHTML = '<tr><td><span class="sw" style="background:' + tok('--s1') + '"></span>Current run (browser, 1 seed): ' + describe(cfg) + '</td>' + metricsCells(lab.history, 1) + '<td></td><td></td></tr>';
  }
  function drawRuns() {                          // rebuilt only when the saved list changes
    const rows = saved.map(r => '<tr><td><span class="sw" style="background:var(' + r.color + ')"></span>' + r.name.replace(/</g, '&lt;') + '</td>' + metricsCells(r.m, r.seeds) +
      '<td><label><input type="checkbox" data-vis="' + r.id + '"' + (r.visible ? ' checked' : '') + ' aria-label="Show this run on the charts"> show</label></td>' +
      '<td><button class="btn" data-del="' + r.id + '" type="button">Remove</button></td></tr>');
    $('runs').innerHTML = '<thead><tr><th>Run</th><th>Seeds</th><th>Held-out accuracy</th><th>Held-out entropy</th><th>pass@8</th><th>Confidently wrong</th><th>Charts</th><th></th></tr></thead><tbody id="live-body"></tbody><tbody id="saved-body">' +
      (rows.length ? rows.join('') : '<tr><td colspan="8" class="empty">No saved runs yet. Save the current run, or run 5 seeds, to compare settings.</td></tr>') + '</tbody>';
    $('runs').querySelectorAll('[data-vis]').forEach(el => el.onchange = () => { saved.find(r => r.id == el.dataset.vis).visible = el.checked; dirty = true; });
    $('runs').querySelectorAll('[data-del]').forEach(el => el.onclick = () => { saved = saved.filter(r => r.id != el.dataset.del); drawRuns(); dirty = true; });
    drawLive();
  }
  const sleep = () => new Promise(r => setTimeout(r, 0));
  async function runSeeds(n, label) {
    if (busy) return false; busy = true; $('b-seeds').disabled = true;
    try {
      const out = [];
      for (let s = 0; s < n; s++) {
        msg('Running seed ' + (s + 1) + ' of ' + n + ' with the current settings\u2026');
        const L = new Lab(Object.assign(labCfg(), { seed: s }));
        for (let i = 0; i < cfg.sftSteps; i++) { L.sftStep(); if (L.step % REC === 0 || i === cfg.sftSteps - 1) L.record(); if (i % 60 === 59) await sleep(); }
        for (let i = 0; i < cfg.rlSteps; i++) { const e = L.rlStep(); if (L.step % REC === 0 || i === cfg.rlSteps - 1) L.record(e); if (i % 60 === 59) await sleep(); }
        out.push({ H: L.history, pk: L.passAtK('test', KS) });
        await sleep();
      }
      const len = out[0].H.step.length, m = {}, sd = {};
      for (const k of METRIC_KEYS) {
        m[k] = []; sd[k] = [];
        for (let i = 0; i < len; i++) {
          const v = out.map(o => o.H[k][i]).filter(isFinite);
          if (!v.length) { m[k].push(NaN); sd[k].push(NaN); continue; }
          const mu = v.reduce((a, b) => a + b, 0) / v.length;
          m[k].push(mu); sd[k].push(Math.sqrt(v.reduce((a, b) => a + (b - mu) * (b - mu), 0) / v.length));
        }
      }
      const pk = KS.map((_, j) => out.reduce((a, o) => a + o.pk[j], 0) / n);
      if (addRun({ name: label || (describe(cfg) + ' \u00b7 browser'), steps: out[0].H.step.slice(), m, sd, passk: { k: KS.slice(), test: pk }, seeds: n, cfg: Object.assign({}, cfg) })) { msg('Saved a ' + n + '-seed run. The bands show one standard deviation.'); return true; }
      return false;
    } finally { busy = false; $('b-seeds').disabled = false; }
  }
  function normalizeRun(r, i) {
    const nm = 'Run ' + (i + 1);
    if (!r || typeof r !== 'object') throw new Error(nm + ' is not an object.');
    if (!Array.isArray(r.steps) || r.steps.length < 2 || !r.steps.every(isFinite)) throw new Error('"' + (r.name || nm) + '" needs a steps array of at least two numbers.');
    const L = r.steps.length, conv = (arr, what) => {
      if (!Array.isArray(arr) || arr.length !== L) throw new Error('"' + (r.name || nm) + '": ' + what + ' must have ' + L + ' values, one per step.');
      return arr.map(v => v == null ? NaN : +v);
    };
    const m = {}, sd = {};
    for (const k of METRIC_KEYS) if (r.metrics && r.metrics[k] != null) m[k] = conv(r.metrics[k], 'metrics.' + k);
    if (!Object.keys(m).length) throw new Error('"' + (r.name || nm) + '" has no metrics. Use keys such as acc_test or ent_test.');
    let hasSd = false;
    for (const k of METRIC_KEYS) if (r.sd && r.sd[k] != null) { sd[k] = conv(r.sd[k], 'sd.' + k); hasSd = true; }
    let passk = null;
    if (r.passk) {
      if (!Array.isArray(r.passk.k) || !Array.isArray(r.passk.test) || r.passk.k.length !== r.passk.test.length || r.passk.k.some(k => !(k >= 1))) throw new Error('"' + (r.name || nm) + '": passk.k and passk.test must be the same length, with k at least 1.');
      passk = { k: r.passk.k.map(Number), test: r.passk.test.map(Number) };
    }
    return { name: String(r.name || nm).slice(0, 120), steps: r.steps.map(Number), m, sd: hasSd ? sd : null, passk, seeds: Math.max(1, +r.seeds || 1) };
  }
  function importRuns(text) {
    let obj; try { obj = JSON.parse(text); } catch (e) { msg('That text is not valid JSON: ' + e.message, true); return; }
    const runs = Array.isArray(obj) ? obj : obj && obj.runs;
    if (!Array.isArray(runs) || !runs.length) { msg('Expected an object with a "runs" array. See the format under How it works.', true); return; }
    let add;
    try { add = runs.map(normalizeRun); } catch (e) { msg(e.message, true); return; }
    let n = 0; for (const r of add) if (addRun(r)) n++; else break;
    if (n) msg('Imported ' + n + ' run' + (n > 1 ? 's' : '') + '.');
  }
  function wireRuns() {
    $('b-save').onclick = () => { if (addRun(Object.assign(snapshotRun(), { name: describe(cfg) + ' \u00b7 browser', cfg: Object.assign({}, cfg) }))) msg('Saved the current run. It stays on the charts while you try other settings.'); };
    $('b-seeds').onclick = () => runSeeds(5);
    $('b-clear').onclick = () => { saved = []; drawRuns(); dirty = true; msg('Cleared saved runs.'); };
    $('b-export').onclick = async () => {
      const payload = { runs: saved.map(r => ({ name: r.name, seeds: r.seeds, steps: r.steps, metrics: r.m, sd: r.sd || undefined, passk: r.passk || undefined })) };
      $('io').value = JSON.stringify(payload, (k, v) => typeof v === 'number' && !isFinite(v) ? null : (typeof v === 'number' ? +v.toFixed(5) : v));
      try { await navigator.clipboard.writeText($('io').value); msg('Exported and copied to the clipboard. The JSON is also in the box below.'); }
      catch (e) { $('io').select(); msg('Exported to the box below. Select it and copy.'); }
    };
    $('b-import').onclick = () => importRuns($('io').value);
  }

  /* ---------------- presets ---------------- */
  function wirePresets() {
    $('presets').innerHTML = PRESETS.map((p, i) => '<button class="preset" type="button" data-i="' + i + '"><b>' + p.name + '</b><span>' + p.blurb + '</span></button>').join('');
    $('presets').querySelectorAll('.preset').forEach(el => el.onclick = () => {
      const p = applyPreset(+el.dataset.i);
      enqueue('sft', cfg.sftSteps); enqueue('rl', cfg.rlSteps);
    });
  }
  function applyPreset(i) {
    const p = PRESETS[i];
    cfg = Object.assign({}, DEF, p.set);
    for (const c of CTL) writeCtl(c);
    $('c-reward').value = cfg.reward; $('c-algo').value = cfg.algo;
    newLab(); presetName = 'Experiment: ' + p.name; updateDerived();
    return p;
  }

  /* ---------------- render + boot ---------------- */
  function render() {
    syncLive();
    const probs = lab.allProbs();
    const st = { test: lab.setStats(probs, 'test'), rl: lab.setStats(probs, 'rl'), sft: lab.setStats(probs, 'sft') };
    drawRunBar(); drawTiles(st, probs); drawCharts(); drawGrid(probs); drawInspector(probs); drawLive();
  }
  function start() {
    wireControls(); wireRunBar(); wireGrid(); wireRuns(); wirePresets(); wireIntro();
    newLab(); updateDerived(); drawRuns();
    runSync();                                   // open on a finished default run, never an empty shell
    presetName = 'Showing the default experiment';
    window.addEventListener('resize', () => { dirty = true; });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { dirty = true; });
    new MutationObserver(() => { dirty = true; }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    requestAnimationFrame(frame);
    // When a runs.json sits beside the page (for example on GitHub Pages), open with those runs overlaid.
    fetch('runs.json').then(r => (r.ok ? r.text() : null)).then(t => {
      if (!t) return;
      let obj; try { obj = JSON.parse(t); } catch (e) { return; }
      const list = Array.isArray(obj) ? obj : (obj && obj.runs);
      if (Array.isArray(list)) list.forEach(r => { if (r && typeof r.name === 'string' && !/pytorch|browser/i.test(r.name)) r.name += ' \u00b7 PyTorch'; });
      if (!saved.length) importRuns(JSON.stringify(obj));
    }).catch(() => { /* no runs.json here, which is fine */ });
  }
  // Start with the built-in defaults in a standard browser.
  start();
})();

/* RL Entropy Lab: engine.
 * A tiny policy network trained with supervised warm-up (SFT) and then policy-gradient RL
 * (REINFORCE, mean baseline, or GRPO) on a compositional task: a prompt is a pair (a, b); the answer is the pair (f(a), g(b)).
 * Everything is plain JavaScript, so the page runs real training in the browser.
 * The answer vocabulary has only Q*Q tokens, so entropy, KL and pass@k are computed exactly.
 */
(function (root) {
  'use strict';

  function mulberry32(seed) {
    let a = seed | 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function randn(r) {
    let u = 0;
    while (u === 0) u = r();
    const v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function softmaxInto(u, out) {
    let m = -Infinity;
    for (let i = 0; i < u.length; i++) if (u[i] > m) m = u[i];
    let s = 0;
    for (let i = 0; i < u.length; i++) { out[i] = Math.exp(u[i] - m); s += out[i]; }
    for (let i = 0; i < u.length; i++) out[i] /= s;
    return out;
  }
  function entropyOf(p) {
    let h = 0;
    for (let i = 0; i < p.length; i++) if (p[i] > 1e-12) h -= p[i] * Math.log(p[i]);
    return h;
  }
  function sampleCat(p, r) {
    let x = r(), c = 0;
    for (let i = 0; i < p.length; i++) { c += p[i]; if (x < c) return i; }
    return p.length - 1;
  }

  /* ---------- model: one hidden layer MLP, input = encoded (a, b), output = logits over P answers ---------- */
  function Model(inDim, H, outDim, rand) {
    this.inDim = inDim; this.H = H; this.outDim = outDim;
    this.W1 = new Float64Array(H * inDim);
    this.b1 = new Float64Array(H);
    this.W2 = new Float64Array(outDim * H);
    this.b2 = new Float64Array(outDim);
    const s1 = 1 / Math.sqrt(inDim), s2 = 1 / Math.sqrt(H);
    for (let i = 0; i < this.W1.length; i++) this.W1[i] = randn(rand) * s1;
    for (let i = 0; i < this.W2.length; i++) this.W2[i] = randn(rand) * s2;
  }
  Model.prototype.clone = function () {
    const m = Object.create(Model.prototype);
    m.inDim = this.inDim; m.H = this.H; m.outDim = this.outDim;
    m.W1 = this.W1.slice(); m.b1 = this.b1.slice(); m.W2 = this.W2.slice(); m.b2 = this.b2.slice();
    return m;
  };
  Model.prototype.forward = function (x, h, z) {
    const { inDim, H, outDim, W1, b1, W2, b2 } = this;
    for (let j = 0; j < H; j++) {
      let s = b1[j];
      const o = j * inDim;
      for (let i = 0; i < inDim; i++) s += W1[o + i] * x[i];
      h[j] = Math.tanh(s);
    }
    for (let k = 0; k < outDim; k++) {
      let s = b2[k];
      const o = k * H;
      for (let j = 0; j < H; j++) s += W2[o + j] * h[j];
      z[k] = s;
    }
  };
  function Grads(m) {
    this.W1 = new Float64Array(m.W1.length); this.b1 = new Float64Array(m.b1.length);
    this.W2 = new Float64Array(m.W2.length); this.b2 = new Float64Array(m.b2.length);
  }
  Grads.prototype.zero = function () { this.W1.fill(0); this.b1.fill(0); this.W2.fill(0); this.b2.fill(0); };
  Model.prototype.backward = function (x, h, dz, g) {
    const { inDim, H, outDim, W2 } = this;
    const dh = this._dh || (this._dh = new Float64Array(H));
    dh.fill(0);
    for (let k = 0; k < outDim; k++) {
      const d = dz[k];
      if (d === 0) continue;
      g.b2[k] += d;
      const o = k * H;
      for (let j = 0; j < H; j++) { g.W2[o + j] += d * h[j]; dh[j] += d * W2[o + j]; }
    }
    for (let j = 0; j < H; j++) {
      const d = dh[j] * (1 - h[j] * h[j]);
      g.b1[j] += d;
      const o = j * inDim;
      for (let i = 0; i < inDim; i++) g.W1[o + i] += d * x[i];
    }
  };
  function Adam(m) {
    this.t = 0;
    this.s = {};
    for (const k of ['W1', 'b1', 'W2', 'b2']) this.s[k] = { m: new Float64Array(m[k].length), v: new Float64Array(m[k].length) };
  }
  Adam.prototype.step = function (model, g, lr, wd) {
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
    let sq = 0;
    for (const k of ['W1', 'b1', 'W2', 'b2']) {
      const p = model[k], gr = g[k], mm = this.s[k].m, vv = this.s[k].v;
      for (let i = 0; i < p.length; i++) {
        const gi = gr[i];
        sq += gi * gi;
        mm[i] = b1 * mm[i] + (1 - b1) * gi;
        vv[i] = b2 * vv[i] + (1 - b2) * gi * gi;
        p[i] -= lr * ((mm[i] / c1) / (Math.sqrt(vv[i] / c2) + eps) + (k[0] === 'W' ? wd * p[i] : 0));
      }
    }
    return Math.sqrt(sq);
  };

  /* ---------- task ---------- */
  function encode(a, b, A) {
    const x = new Float64Array(2 * A);
    x[a] = 1; x[A + b] = 1;
    return x;
  }

  function Lab(cfg) {
    this.cfg = Object.assign({
      A: 10, Q: 5, H: 48, sftFrac: 0.35, testFrac: 0.3, seed: 0,
      // live-adjustable
      algo: 'grpo', reward: 'verifiable', lr: 0.01, sftLr: 0.01, wd: 0.0,
      G: 8, B: 16, betaH: 0, betaKL: 0, T: 1,
    }, cfg || {});
    this.reset();
  }
  Lab.prototype.reset = function () {
    const c = this.cfg, A = c.A, Q = c.Q, V = Q * Q;
    this.V = V;
    this.rand = mulberry32(c.seed * 7919 + 13);
    this.taskRand = mulberry32(c.seed * 104729 + 7);
    const tr = this.taskRand;
    const shuffle = arr => { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(tr() * (i + 1)); const t = arr[i]; arr[i] = arr[j]; arr[j] = t; } return arr; };
    const balanced = () => { const m = []; for (let i = 0; i < A; i++) m.push(i % Q); return shuffle(m); };
    this.f = balanced(); this.g = balanced();      // the two hidden "skills"
    const N = A * A, idx = [];
    for (let i = 0; i < N; i++) idx.push(i);
    shuffle(idx);
    const nTest = Math.round(c.testFrac * N), nSft = Math.round(c.sftFrac * N);
    this.split = new Array(N);
    this.sets = { test: [], sft: [], rl: [] };
    idx.forEach((id, n) => {
      const sp = n < nTest ? 'test' : n < nTest + nSft ? 'sft' : 'rl';
      this.split[id] = sp; this.sets[sp].push(id);
    });
    this.N = N;
    this.A_ = new Int32Array(N); this.Bv = new Int32Array(N); this.Y = new Int32Array(N); this.X = new Array(N);
    for (let id = 0; id < N; id++) {
      const a = Math.floor(id / A), b = id % A;
      this.A_[id] = a; this.Bv[id] = b; this.Y[id] = this.f[a] * Q + this.g[b]; this.X[id] = encode(a, b, A);
    }
    this.inDim = 2 * A;
    this.model = new Model(this.inDim, c.H, V, this.rand);
    this.ref = null;
    this.grads = new Grads(this.model);
    this.adam = new Adam(this.model);
    this.h = new Float64Array(c.H); this.z = new Float64Array(V); this.u = new Float64Array(V); this.p = new Float64Array(V);
    this.step = 0; this.sftSteps = 0; this.rlSteps = 0; this.phase = 'init';
    this.history = this.emptyHistory();
    this.record();
  };
  Lab.prototype.label = function (k) { return Math.floor(k / this.cfg.Q) + '\u00b7' + (k % this.cfg.Q); };
  Lab.prototype.emptyHistory = function () {
    return { step: [], phase: [], acc_test: [], acc_rl: [], acc_sft: [], greedy_test: [], ent_test: [], ent_rl: [],
      kl: [], pass8_test: [], conf_wrong_test: [], reward: [], agree: [], gnorm: [] };
  };

  Lab.prototype.probsFor = function (id, out) {
    this.model.forward(this.X[id], this.h, this.z);
    const T = this.cfg.T;
    for (let k = 0; k < this.z.length; k++) this.u[k] = this.z[k] / T;
    return softmaxInto(this.u, out || new Float64Array(this.V));
  };
  Lab.prototype.allProbs = function () {
    const V = this.V, out = new Array(this.N);
    for (let id = 0; id < this.N; id++) out[id] = this.probsFor(id, new Float64Array(V));
    return out;
  };
  Lab.prototype.setStats = function (probs, set) {
    const ids = this.sets[set]; let acc = 0, greedy = 0, ent = 0, p8 = 0, cw = 0;
    if (!ids.length) return { acc: NaN, greedy: NaN, ent: NaN, pass8: NaN, confWrong: NaN };
    for (const id of ids) {
      const p = probs[id], y = this.Y[id];
      acc += p[y]; ent += entropyOf(p);
      let am = 0, mx = -1; for (let k = 0; k < p.length; k++) if (p[k] > mx) { mx = p[k]; am = k; }
      if (am === y) greedy++; else if (mx > 0.8) cw++;
      p8 += 1 - Math.pow(1 - p[y], 8);
    }
    const n = ids.length;
    return { acc: acc / n, greedy: greedy / n, ent: ent / n, pass8: p8 / n, confWrong: cw / n };
  };
  Lab.prototype.passAtK = function (set, ks) {
    const probs = this.allProbs(), ids = this.sets[set];
    return ks.map(k => { let s = 0; for (const id of ids) s += 1 - Math.pow(1 - probs[id][this.Y[id]], k); return ids.length ? s / ids.length : NaN; });
  };
  Lab.prototype.klToRef = function (probs) {
    if (!this.ref) return 0;
    const ids = this.sets.rl.length ? this.sets.rl : this.sets.sft, q = new Float64Array(this.V), u = new Float64Array(this.V);
    const h = new Float64Array(this.cfg.H), z = new Float64Array(this.V); let kl = 0;
    for (const id of ids) {
      this.ref.forward(this.X[id], h, z);
      for (let k = 0; k < z.length; k++) u[k] = z[k] / this.cfg.T;
      softmaxInto(u, q);
      const p = probs[id];
      for (let k = 0; k < p.length; k++) if (p[k] > 1e-12) kl += p[k] * (Math.log(p[k]) - Math.log(Math.max(q[k], 1e-12)));
    }
    return kl / ids.length;
  };
  Lab.prototype.record = function (extra) {
    extra = extra || {};
    const probs = this.allProbs(), t = this.setStats(probs, 'test'), r = this.setStats(probs, 'rl'), s = this.setStats(probs, 'sft');
    const H = this.history;
    H.step.push(this.step); H.phase.push(this.phase);
    H.acc_test.push(t.acc); H.acc_rl.push(r.acc); H.acc_sft.push(s.acc); H.greedy_test.push(t.greedy);
    H.ent_test.push(t.ent); H.ent_rl.push(r.ent); H.kl.push(this.klToRef(probs));
    H.pass8_test.push(t.pass8); H.conf_wrong_test.push(t.confWrong);
    H.reward.push(extra.reward == null ? NaN : extra.reward);
    H.agree.push(extra.agree == null ? NaN : extra.agree);
    H.gnorm.push(extra.gnorm == null ? NaN : extra.gnorm);
    return { test: t, rl: r, sft: s };
  };

  /* ---------- phase 1: supervised warm-up (cross-entropy on the labelled SFT prompts) ---------- */
  Lab.prototype.sftStep = function () {
    const c = this.cfg, ids = this.sets.sft, P = this.V, g = this.grads;
    if (!ids.length) return;
    this.phase = 'sft';
    g.zero();
    const dz = new Float64Array(P);
    for (const id of ids) {
      this.model.forward(this.X[id], this.h, this.z);
      softmaxInto(this.z, this.p);
      for (let k = 0; k < P; k++) dz[k] = (this.p[k] - (k === this.Y[id] ? 1 : 0)) / ids.length;
      this.model.backward(this.X[id], this.h, dz, g);
    }
    this.adam.step(this.model, g, c.sftLr, c.wd);
    this.step++; this.sftSteps++;
  };

  /* ---------- phase 2: RL ---------- */
  Lab.prototype.startRL = function () {
    if (this.phase === 'rl') return;
    this.ref = this.model.clone();
    this.adam = new Adam(this.model);
    this.phase = 'rl';
    this.rlStart = this.step;
  };
  Lab.prototype.rlStep = function () {
    const c = this.cfg, P = this.V, G = c.G, B = c.B, T = c.T, g = this.grads, rand = this.rand;
    this.startRL();
    const pool = this.sets.rl.length ? this.sets.rl : this.sets.sft;
    g.zero();
    const p = new Float64Array(P), q = new Float64Array(P), uref = new Float64Array(P), href = new Float64Array(c.H), zref = new Float64Array(P);
    const gu = new Float64Array(P), dz = new Float64Array(P), counts = new Int32Array(P);
    const ans = new Int32Array(G), rew = new Float64Array(G), adv = new Float64Array(G);
    let rSum = 0, agreeSum = 0;
    for (let n = 0; n < B; n++) {
      const id = pool[Math.floor(rand() * pool.length)];
      const x = this.X[id], y = this.Y[id];
      this.model.forward(x, this.h, this.z);
      for (let k = 0; k < P; k++) this.u[k] = this.z[k] / T;
      softmaxInto(this.u, p);
      counts.fill(0);
      for (let j = 0; j < G; j++) { ans[j] = sampleCat(p, rand); counts[ans[j]]++; }
      // reward
      let maj = 0;
      if (c.reward === 'majority') {
        let best = -1;
        for (let k = 0; k < P; k++) if (counts[k] > best || (counts[k] === best && p[k] > p[maj])) { best = counts[k]; maj = k; }
      }
      let mean = 0;
      for (let j = 0; j < G; j++) {
        rew[j] = (c.reward === 'majority' ? ans[j] === maj : ans[j] === y) ? 1 : 0;
        mean += rew[j];
        agreeSum += (rew[j] === (ans[j] === y ? 1 : 0)) ? 1 : 0;
      }
      mean /= G; rSum += mean;
      let sd = 0;
      for (let j = 0; j < G; j++) sd += (rew[j] - mean) * (rew[j] - mean);
      sd = Math.sqrt(sd / G);
      for (let j = 0; j < G; j++) {
        adv[j] = c.algo === 'reinforce' ? rew[j] : c.algo === 'baseline' ? rew[j] - mean : (rew[j] - mean) / (sd + 1e-6);
      }
      // gradient wrt u = z / T
      gu.fill(0);
      for (let j = 0; j < G; j++) {
        const A = adv[j] / (B * G);
        if (A === 0) continue;
        for (let k = 0; k < P; k++) gu[k] += -A * ((k === ans[j] ? 1 : 0) - p[k]);
      }
      if (c.betaH !== 0 || c.betaKL !== 0) {
        const H = entropyOf(p);
        let kl = 0;
        if (c.betaKL !== 0) {
          this.ref.forward(x, href, zref);
          for (let k = 0; k < P; k++) uref[k] = zref[k] / T;
          softmaxInto(uref, q);
          for (let k = 0; k < P; k++) if (p[k] > 1e-12) kl += p[k] * (Math.log(p[k]) - Math.log(Math.max(q[k], 1e-12)));
        }
        for (let k = 0; k < P; k++) {
          const lp = Math.log(Math.max(p[k], 1e-12));
          gu[k] += (c.betaH * p[k] * (lp + H)) / B;
          if (c.betaKL !== 0) gu[k] += (c.betaKL * p[k] * ((lp - Math.log(Math.max(q[k], 1e-12))) - kl)) / B;
        }
      }
      for (let k = 0; k < P; k++) dz[k] = gu[k] / T;
      this.model.backward(x, this.h, dz, g);
    }
    const gnorm = this.adam.step(this.model, g, c.lr, c.wd);
    this.step++; this.rlSteps++;
    return { reward: rSum / B, agree: agreeSum / (B * G), gnorm };
  };

  /* ---------- inspection helpers used by the UI ---------- */
  Lab.prototype.inspect = function (id) {
    const p = this.probsFor(id, new Float64Array(this.V));
    return { id, a: this.A_[id], b: this.Bv[id], y: this.Y[id], split: this.split[id], p,
      h: Array.from(this.h), z: Array.from(this.z), x: Array.from(this.X[id]), entropy: entropyOf(p) };
  };
  Lab.prototype.rollouts = function (id, G) {
    const p = this.probsFor(id, new Float64Array(this.V)), out = [], counts = new Int32Array(this.V);
    for (let j = 0; j < G; j++) { const a = sampleCat(p, this.rand); out.push(a); counts[a]++; }
    let maj = 0;
    for (let k = 1; k < counts.length; k++) if (counts[k] > counts[maj] || (counts[k] === counts[maj] && p[k] > p[maj])) maj = k;
    return { answers: out, truth: this.Y[id], majority: maj };
  };

  /* Run a whole experiment headless: SFT then RL. Calls onTick(lab) every `every` steps. */
  Lab.prototype.runAll = function (sftSteps, rlSteps, every) {
    every = every || 5;
    for (let i = 0; i < sftSteps; i++) { this.sftStep(); if ((i + 1) % every === 0) this.record(); }
    for (let i = 0; i < rlSteps; i++) { const e = this.rlStep(); if ((i + 1) % every === 0) this.record(e); }
    return this;
  };

  const API = { Lab, mulberry32, entropyOf };
  if (typeof module !== 'undefined' && module.exports) module.exports = API; else root.RLLab = API;
})(typeof self !== 'undefined' ? self : this);

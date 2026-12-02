/* Harmony and the baselines, a line-by-line port of Harmony/harmony/advantage.py (numpy) for the page's demo.
   X: array of N rows, each an array of K scores; prompts: N group keys. Returns {adv, ...intermediates}.
   The page checks this port against advantage.py on static/data/unit_checks.json (tools/make_unit_checks.py). */
(function (root) {
  'use strict';
  const EPS = 1e-6;

  // Phi^-1: Wichura's AS241 (PPND16), the algorithm and coefficients of Python's statistics.NormalDist.inv_cdf
  const horner = (c, r) => c.reduce((acc, v) => acc * r + v, 0);
  const A = [2.50908092873012267270e+3, 3.34305755835881281050e+4, 6.72657709270087008530e+4, 4.59219539315498714570e+4,
    1.37316937655094611250e+4, 1.97159095030655144270e+3, 1.33141667891784377450e+2, 3.38713287279636660800e+0];
  const B = [5.22649527885285456100e+3, 2.87290857357219426740e+4, 3.93078958000927106100e+4, 2.12137943015865958670e+4,
    5.39419602142475110770e+3, 6.87187007492057908300e+2, 4.23133307016009112520e+1, 1.0];
  const C = [7.74545014278341407640e-4, 2.27238449892691845833e-2, 2.41780725177450611770e-1, 1.27045825245236838258e+0,
    3.64784832476320460504e+0, 5.76949722146069140550e+0, 4.63033784615654529590e+0, 1.42343711074968357734e+0];
  const D = [1.05075007164441684324e-9, 5.47593808499534494600e-4, 1.51986665636164571966e-2, 1.48103976427480074590e-1,
    6.89767334985100004550e-1, 1.67638483018380384940e+0, 2.05319162663775882187e+0, 1.0];
  const E = [2.01033439929228813265e-7, 2.71155556874348757815e-5, 1.24266094738807843860e-3, 2.65321895265761230930e-2,
    2.96560571828504891230e-1, 1.78482653991729133580e+0, 5.46378491116411436990e+0, 6.65790464350110377720e+0];
  const F = [2.04426310338993978564e-15, 1.42151175831644588870e-7, 1.84631831751005468180e-5, 7.86869131145613259100e-4,
    1.48753612908506148525e-2, 1.36929880922735805310e-1, 5.99832206555887937690e-1, 1.0];
  function ppf(p) {
    const q = p - 0.5;
    if (Math.abs(q) <= 0.425) {
      const r = 0.180625 - q * q;
      return horner(A, r) * q / horner(B, r);
    }
    let r = q <= 0 ? p : 1.0 - p;
    r = Math.sqrt(-Math.log(r));
    let x;
    if (r <= 5.0) { r = r - 1.6; x = horner(C, r) / horner(D, r); }
    else { r = r - 5.0; x = horner(E, r) / horner(F, r); }
    return q < 0 ? -x : x;
  }

  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  function std(a, ddof) {
    const m = mean(a);
    return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - (ddof || 0)));
  }

  function groupIds(prompts) {
    const keys = Array.from(new Set(prompts.map(String))).sort();
    const map = new Map(keys.map((k, i) => [k, i]));
    return prompts.map(p => map.get(String(p)));
  }

  function groupsOf(gid, valid) {
    const g = new Map();
    gid.forEach((v, i) => { if (valid[i]) { if (!g.has(v)) g.set(v, []); g.get(v).push(i); } });
    return Array.from(g.keys()).sort((a, b) => a - b).map(k => g.get(k));
  }

  // u_i = (1/G) sum_j (1[x_j < x_i] + 1/2 1[x_j = x_i]) over the valid samples of each group (Eq. 2)
  function percentile(x, gid, valid) {
    const u = x.map(() => NaN);
    for (const idx of groupsOf(gid, valid)) {
      for (const i of idx) {
        let less = 0, eq = 0;
        for (const j of idx) { if (x[j] < x[i]) less++; else if (x[j] === x[i]) eq++; }
        u[i] = (less + 0.5 * eq) / idx.length;
      }
    }
    return u;
  }

  function groupCenter(x, gid, valid) {
    const out = x.map(() => 0);
    for (const idx of groupsOf(gid, valid)) {
      const m = mean(idx.map(i => x[i]));
      for (const i of idx) out[i] = x[i] - m;
    }
    return out;
  }

  function normalize(R, gid, valid) {          // Eq. (1)
    const c = groupCenter(R, gid, valid);
    const s = std(c.filter((_, i) => valid[i]), 0) + EPS;
    return c.map(v => v / s);
  }

  function paretoFront(X, gid, valid) {
    const R = X.map(() => 0);
    for (const idx of groupsOf(gid, valid)) {
      for (const i of idx) {
        let dominated = false;
        for (const j of idx) {
          const ge = X[j].every((v, k) => v >= X[i][k]);
          const gt = X[j].some((v, k) => v > X[i][k]);
          if (ge && gt) { dominated = true; break; }
        }
        R[i] = dominated ? 0 : 1;
      }
    }
    return R;
  }

  function advantage(method, prompts, X, cfg) {
    cfg = Object.assign({ weights: [], scales: [], adv_scale: 1, corrgrpo_batch_std: false, power: null }, cfg || {});
    const N = X.length, K = X[0].length;
    const gid = groupIds(prompts);
    let valid = X.map(r => r.every(Number.isFinite));
    const cnt = {};
    gid.forEach((g, i) => { if (valid[i]) cnt[g] = (cnt[g] || 0) + 1; });
    valid = valid.map((v, i) => v && cnt[gid[i]] >= 2);
    const w = Array.from({ length: K }, (_, k) => cfg.weights[k] ?? 1);
    const sc = Array.from({ length: K }, (_, k) => cfg.scales[k] ?? 1);
    const info = {};
    let adv;
    if (method === 'harmony') {
      const U = X.map(() => new Array(K));
      for (let k = 0; k < K; k++) {
        const u = percentile(X.map(r => r[k]), gid, valid);
        u.forEach((v, i) => { U[i][k] = valid[i] ? v : 0.5; });
      }
      const pw = cfg.power || new Array(K).fill(1);
      const S = U.map(r => r.reduce((s, v, k) => s + pw[k] * Math.log(v), 0));          // Eq. (3) / (7)
      const m = percentile(S, gid, valid).map((v, i) => valid[i] ? v : 0.5);           // (m_i - 1/2) / G
      const R = m.map(ppf);                                                             // Eq. (4)
      adv = normalize(R, gid, valid);
      Object.assign(info, { U, S, m, R });
    } else if (method === 'pareto') {
      const R = paretoFront(X, gid, valid);
      adv = normalize(R, gid, valid);
      info.R = R;
    } else if (method === 'weighted_sum') {
      const R = X.map((r, i) => valid[i] ? r.reduce((s, v, k) => s + w[k] * v / sc[k], 0) : 0);
      const c = groupCenter(R, gid, valid);
      const s = std(R.filter((_, i) => valid[i]), 0) + 1e-4;
      adv = c.map(v => v / s);
      info.R = R;
    } else if (method === 'gdpo' || method === 'mo_grpo') {
      const Z = X.map(() => new Array(K).fill(0));
      for (const idx of groupsOf(gid, valid)) {
        for (let k = 0; k < K; k++) {
          const v = idx.map(i => X[i][k]);
          const mu = mean(v), sd = std(v, 1) + 1e-4;
          idx.forEach((i, j) => { Z[i][k] = (v[j] - mu) / sd; });
        }
      }
      const S = Z.map(r => r.reduce((s, v, k) => s + w[k] * v, 0));
      if (method === 'mo_grpo') adv = S;
      else {
        const s = S.filter((_, i) => valid[i]);
        const mu = mean(s), sd = std(s, 1) + 1e-4;
        adv = S.map(v => (v - mu) / sd);
      }
      info.Z = Z;
    } else if (method === 'corrgrpo') {
      const Zw = X.map((r, i) => r.map((v, k) => (valid[i] ? v : 0) / sc[k] * w[k]));
      adv = X.map(() => 0);
      for (const idx of groupsOf(gid, valid)) {
        const n = idx.length;
        const mu = Array.from({ length: K }, (_, k) => mean(idx.map(i => Zw[i][k])));
        const Zc = idx.map(i => Zw[i].map((v, k) => v - mu[k]));
        const cov = Array.from({ length: K }, (_, a) => Array.from({ length: K }, (_, b) =>
          Zc.reduce((s, r) => s + r[a] * r[b], 0) / (n - 1)));
        const inv = cov.map((r, k) => r[k] > 0 ? 1 / Math.sqrt(r[k]) : 0);
        let rs = 0;
        for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) rs += cov[a][b] * inv[a] * inv[b];
        const d = Math.sqrt(Math.max(rs, 0) + 1e-6);
        idx.forEach((i, j) => { adv[i] = Zc[j].reduce((s, v) => s + v, 0) / d; });
      }
      if (cfg.corrgrpo_batch_std) {
        const s = std(adv.filter((_, i) => valid[i]), 0) + 1e-4;
        adv = adv.map(v => v / s);
      }
    } else throw new Error('unknown method ' + method);
    adv = adv.map((v, i) => valid[i] ? v * cfg.adv_scale : 0);
    return Object.assign({ adv, valid }, info);
  }

  // Harmony-lambda: one projected dual step for a target on the mean of reward k (Eq. 8), from lambda and ema
  function dualStep(X, prompts, k, target, state, eta, lamMax, emaDecay) {
    const gid = groupIds(prompts);
    const x = X.map(r => r[k]);
    const stat = mean(x);
    state.ema = state.ema == null ? stat : emaDecay * state.ema + (1 - emaDecay) * stat;
    const vars = groupsOf(gid, x.map(() => true)).map(idx => std(idx.map(i => x[i]), 1) ** 2);
    const s = Math.sqrt(mean(vars));
    const gap = (target - state.ema) / (s > 0 ? s : 1);
    state.lam = Math.min(lamMax, Math.max(0, state.lam + eta * gap));
    return state;
  }

  // run a case of unit_checks.json (built by tools/make_unit_checks.py with advantage.py)
  function runCase(c) {
    const names = Object.keys(c.scores);
    const X = c.prompts.map((_, i) => names.map(n => c.scores[n][i]));
    const cfg = {};
    if (c.cfg.weights) cfg.weights = names.map(n => c.cfg.weights[n] ?? 1);
    if (c.cfg.corrgrpo_batch_std) cfg.corrgrpo_batch_std = true;
    if (c.cfg.targets) {
      const power = names.map(() => 1);
      for (const [n, t] of Object.entries(c.cfg.targets)) {
        const st = dualStep(X, c.prompts, names.indexOf(n), t.target, { lam: 0, ema: null },
          c.cfg.eta ?? 0.3, c.cfg.lam_max ?? 2, 0.9);
        power[names.indexOf(n)] = 1 + st.lam;
      }
      cfg.power = power;
    }
    const got = advantage(c.method, c.prompts, X, cfg).adv;
    const err = Math.max(...got.map((v, i) => Math.abs(v - c.adv[i])));
    return { name: c.name, ok: err < 1e-9, err };
  }

  root.Harmony = { ppf, percentile, advantage, dualStep, runCase, groupIds };
})(typeof window !== 'undefined' ? window : globalThis);

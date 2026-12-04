"""Multi-reward advantages for group-based RL: Harmony, Harmony-lambda, and the baselines of the paper.

    from harmony import MultiRewardAdvantage, PRESETS

    est = MultiRewardAdvantage(PRESETS["harmony"], rewards=["ocr", "pickscore", "hpsv3", "clipscore"])
    adv, info = est(prompts, scores)   # once per iteration, on the whole gathered batch

prompts : [N] group key of each sample, a string or an integer (samples with the same key, e.g. the same prompt,
          form one group)
scores  : {reward name: [N]} one score per sample, in each reward's own units, higher is better; other keys are
          ignored. An [N, T] array must repeat one score along T (e.g. per timestep)
adv     : [N] float64, one advantage per sample (training scripts broadcast it over timesteps or tokens)

Harmony (method="harmony")
    u_ik = in-group percentile of r_ik                                     Eq. (2)
    S_i  = sum_k (1 + lambda_k) log u_ik     (lambda_k = 0 for Harmony)    Eq. (3), Eq. (7)
    R_i  = Phi^-1((m_i - 1/2) / G), m_i the in-group mid-rank of S_i       Eq. (4)
    A_i  = (R_i - group mean) / batch std of the centered values           Eq. (1)

Harmony-lambda (method="harmony" with `targets`): one projected dual step per iteration, before the advantage (Eq. 8)
    {reward: {"target": b}}                    E[r] >= b:  lambda <- clip(lambda + eta (b - ema(mean r)) / s, 0, lam_max)
                                               (s: in-group std of r, pooled over the batch)
    {reward: {"threshold": t, "rate": p}}      P(r >= t) >= p:  lambda <- clip(lambda + eta (p - ema(share)), 0, lam_max)

Baselines
    weighted_sum   R = sum_k w_k r_k / scale_k; (R - group mean) / (batch std of R + 1e-4)   (Flow-GRPO's tracker)
    gdpo           sum_k of per-reward in-group z-scores, then batch normalization          (GDPO)
    mo_grpo        sum_k of per-reward in-group z-scores, no batch normalization            (MO-GRPO)
    corrgrpo       centered sum / sqrt(sum of in-group correlations), optional batch std   (CorrGRPO)
    pareto         R = 1[non-dominated within the group], then Eq. (1)                      (Pareto)

Samples with a non-finite score, and groups with fewer than two valid samples, get advantage 0.
"""
from statistics import NormalDist

import numpy as np

DEFAULTS = dict(
    method="harmony",
    adv_scale=1.0,             # final multiplier of the advantage
    targets={},                # Harmony-lambda: {reward: {"target": b} or {"threshold": t, "rate": p}}, see above
    eta=0.3,                   # dual step size
    lam_max=2.0,               # cap of each lambda_k (per target: "lam_max")
    ema=0.9,                   # EMA decay of the constrained statistic
    weights={},                # weighted_sum / gdpo / mo_grpo / corrgrpo: per-reward weight (default 1)
    scales={},                 # weighted_sum / corrgrpo: per-reward divisor (default 1)
    corrgrpo_batch_std=False,  # corrgrpo: also divide by the batch std ("CorrGRPO w/ norm.")
)
METHODS = ("harmony", "weighted_sum", "gdpo", "mo_grpo", "corrgrpo", "pareto")
TARGET_KEYS = {"target", "threshold", "rate", "lam_max", "lam_init"}   # lam_init: lambda before the first step (0)
EPS = 1e-6   # Harmony's batch std; the baselines keep the 1e-4 of the code they reproduce


def _ppf(u):
    """Standard normal quantile Phi^-1, elementwise."""
    return np.vectorize(NormalDist().inv_cdf, otypes=[np.float64])(u)


def group_ids(prompts):
    _, gid = np.unique(np.asarray(prompts, dtype=object).astype(str), return_inverse=True)
    return gid.astype(np.int64)


def in_group_percentile(x, gid, mask):
    """u_i = (1/G) sum_{j in g} (1[x_j < x_i] + 1/2 1[x_j = x_i]) over the valid samples of each group (Eq. 2)."""
    u = np.full(len(x), np.nan)
    for g in np.unique(gid[mask]):
        idx = np.where(mask & (gid == g))[0]
        v = x[idx]
        less = (v[None, :] < v[:, None]).sum(1)
        eq = (v[None, :] == v[:, None]).sum(1)
        u[idx] = (less + 0.5 * eq) / len(idx)
    return u


def group_center(x, gid, mask):
    """x - in-group mean over the valid samples; 0 for invalid samples."""
    x = np.where(mask, x, 0.0)
    n = np.bincount(gid[mask], minlength=gid.max() + 1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.bincount(gid[mask], weights=x[mask], minlength=gid.max() + 1) / n
    return np.where(mask, x - mean[gid], 0.0)


def normalize(R, gid, mask):
    """Eq. (1): (R - group mean) / batch std of the centered values."""
    c = group_center(R, gid, mask)
    return c / (c[mask].std() + EPS)


class MultiRewardAdvantage:
    """One advantage per sample from K rewards: Harmony, Harmony-lambda, or a baseline (see the module docstring).

    est = MultiRewardAdvantage(cfg, rewards)
        cfg      a preset of harmony/presets.py, or a dict of DEFAULTS' keys (an unknown key is an error)
        rewards  the K reward names, read from `scores`; a cfg key "rewards" is used when this is not given

    adv, info = est(prompts, scores)
        prompts, scores, adv as in the module docstring; every reward must be higher-is-better (pass -cost)
        info  {"adv_abs_mean": mean |adv|}, and for Harmony-lambda "lambda/<reward>" (the multiplier) and
              "stat_ema/<reward>" (the smoothed statistic it tracks)

    Call it once per iteration on the whole batch, gathered from every rank and in the same order on every rank:
    Eq. (1) divides by the std of the whole batch, Harmony-lambda takes one dual step per call, and its lambda is the
    same on every rank only because every rank passes the same input. Without targets the estimator holds no state;
    with targets, save state_dict() with the training checkpoint and load_state_dict() on resume.

    Choosing Harmony-lambda's step: a "target" gap is divided by the reward's in-group std, so eta = 0.3 and
    lam_max = 2 (the text-rendering preset) carry over to other rewards; a "rate" gap is a difference of shares, in
    [-1, 1], so it takes a smaller eta and a larger cap (0.1 and 10 in the Safe RLHF preset). lam_max bounds how far
    the constrained reward can outweigh the others: its log-percentile counts at most 1 + lam_max times.
    """

    def __init__(self, cfg=None, rewards=None):
        c = dict(DEFAULTS)
        cfg = dict(cfg or {})
        unknown = sorted(set(cfg) - set(DEFAULTS) - {"rewards"})
        if unknown:
            raise ValueError(f"unknown config key(s) {unknown} (known: {sorted(DEFAULTS)} and 'rewards')")
        c.update(cfg)
        if c["method"] not in METHODS:
            raise ValueError(f"unknown method {c['method']!r} (known: {METHODS})")
        if c["targets"] and c["method"] != "harmony":
            raise ValueError("targets (Harmony-lambda) need method='harmony'")
        self.cfg = c
        self.rewards = list(rewards or c.get("rewards") or [])
        if not self.rewards:
            raise ValueError("no reward names given")
        for k, t in c["targets"].items():
            if k not in self.rewards:
                raise ValueError(f"target reward {k!r} is not a training reward")
            if set(t) - TARGET_KEYS or not ("target" in t or {"threshold", "rate"} <= set(t)):
                raise ValueError(f"target of {k!r} must be {{'target': b}} or {{'threshold': t, 'rate': p}}, "
                                 f"optionally with 'lam_max' and 'lam_init'; got {dict(t)}")
        self.w = np.array([float(c["weights"].get(k, 1.0)) for k in self.rewards])
        self.scale = np.array([float(c["scales"].get(k, 1.0)) for k in self.rewards])
        self.lam = {k: float(t.get("lam_init", 0.0)) for k, t in c["targets"].items()}
        self.ema = {k: None for k in c["targets"]}

    def __call__(self, prompts, scores):
        X = np.stack([self._column(scores, k, len(prompts)) for k in self.rewards], 1)   # [N, K]
        gid = group_ids(prompts)
        valid = np.isfinite(X).all(1)
        counts = np.bincount(gid[valid], minlength=gid.max() + 1)
        valid &= counts[gid] >= 2
        info = {}
        m = self.cfg["method"]
        if m == "harmony":
            if self.cfg["targets"]:
                self._dual_step(X, gid, valid, info)
            adv = self._harmony(X, gid, valid)
        elif m == "pareto":
            adv = normalize(self._pareto_front(X, gid, valid), gid, valid)
        elif m == "weighted_sum":
            adv = self._weighted_sum(X, gid, valid)
        elif m in ("gdpo", "mo_grpo"):
            adv = self._gdpo(X, gid, valid, batch_norm=m == "gdpo")
        else:
            adv = self._corrgrpo(X, gid, valid)
        adv = np.where(valid, adv * float(self.cfg["adv_scale"]), 0.0)
        info["adv_abs_mean"] = float(np.abs(adv[valid]).mean()) if valid.any() else 0.0
        return adv, info

    @staticmethod
    def _column(scores, k, n):
        """Scores of reward k as [n]; an [n, T] array must hold one score per row."""
        if k not in scores:
            raise KeyError(f"no scores for reward {k!r} (given: {sorted(scores)})")
        a = np.asarray(scores[k], dtype=np.float64)
        if a.ndim == 0 or a.shape[0] != n:
            raise ValueError(f"scores[{k!r}] has shape {a.shape}, expected ({n},) for {n} prompts")
        a = a.reshape(n, -1)
        if not ((a == a[:, :1]) | (np.isnan(a) & np.isnan(a[:, :1]))).all():
            raise ValueError(f"scores[{k!r}] has shape {a.shape} with different values in a row: give one score "
                             "per sample")
        return a[:, 0]

    # ---- Harmony ------------------------------------------------------------------------------------------------
    def _harmony(self, X, gid, valid):
        U = np.stack([in_group_percentile(X[:, k], gid, valid) for k in range(X.shape[1])], 1)
        U = np.where(valid[:, None], U, 0.5)
        if self.cfg["targets"]:   # Eq. (7): bargaining power 1 + lambda_k
            power = np.array([1.0 + self.lam.get(k, 0.0) for k in self.rewards])
            S = np.log(U) @ power
        else:                     # Eq. (3)
            S = np.log(U).sum(1)
        # Eq. (4); equal S share their mid-rank. S is a float sum, so two samples whose percentiles are the same up
        # to order, (u, v) and (v, u), can differ in the last bit of S and get adjacent ranks instead of their shared
        # mid-rank (half a rank each way). This needs tied rewards (e.g. OCR accuracy), and it is kept as it is: the
        # paper's runs used this code.
        R = _ppf(np.where(valid, in_group_percentile(S, gid, valid), 0.5))
        return normalize(R, gid, valid)

    def _dual_step(self, X, gid, valid, info):
        """One projected step on each lambda_k from this batch's statistic (Eq. 8)."""
        c = self.cfg
        for k, t in c["targets"].items():
            x = X[valid, self.rewards.index(k)]
            if not len(x):
                continue
            if "target" in t:    # mean of the reward
                stat = float(x.mean())
            else:                # share of samples with r >= threshold
                stat = float((x >= float(t["threshold"])).mean())
            self.ema[k] = stat if self.ema[k] is None else c["ema"] * self.ema[k] + (1 - c["ema"]) * stat
            if "target" in t:    # gap in units of the reward's in-group std, so one eta fits every reward
                g = gid[valid]
                var = [x[g == u].var(ddof=1) for u in np.unique(g)]
                s = float(np.sqrt(np.mean(var)))
                gap = (float(t["target"]) - self.ema[k]) / (s if s > 0 else 1.0)
            else:
                gap = float(t["rate"]) - self.ema[k]
            lam_max = float(t.get("lam_max", c["lam_max"]))
            self.lam[k] = min(lam_max, max(0.0, self.lam[k] + float(c["eta"]) * gap))
            info[f"lambda/{k}"] = self.lam[k]
            info[f"stat_ema/{k}"] = self.ema[k]

    # ---- baselines ----------------------------------------------------------------------------------------------
    @staticmethod
    def _pareto_front(X, gid, valid):
        R = np.zeros(len(X))
        for g in np.unique(gid[valid]):
            idx = np.where(valid & (gid == g))[0]
            S = X[idx]
            ge = (S[None, :, :] >= S[:, None, :]).all(-1)   # ge[i, j]: j >= i on every reward
            gt = (S[None, :, :] > S[:, None, :]).any(-1)    # gt[i, j]: j > i on some reward
            R[idx] = (~(ge & gt).any(1)).astype(np.float64)
        return R

    def _weighted_sum(self, X, gid, valid):
        """Flow-GRPO / DiffusionNFT's per-prompt tracker with global std: the std is that of the raw sum."""
        R = np.where(valid[:, None], X, 0.0) / self.scale @ self.w
        return group_center(R, gid, valid) / (R[valid].std() + 1e-4)

    def _gdpo(self, X, gid, valid, batch_norm=True):
        Z = np.zeros_like(X)
        for g in np.unique(gid[valid]):
            idx = np.where(valid & (gid == g))[0]
            v = X[idx]
            Z[idx] = (v - v.mean(0)) / (v.std(0, ddof=1) + 1e-4)
        S = Z @ self.w
        if not batch_norm:
            return S
        s = S[valid]
        return (S - s.mean()) / (s.std(ddof=1) + 1e-4)

    def _corrgrpo(self, X, gid, valid):
        Zw = np.where(valid[:, None], X, 0.0) / self.scale * self.w
        out = np.zeros(len(X))
        for g in np.unique(gid[valid]):
            idx = np.where(valid & (gid == g))[0]
            Zc = Zw[idx] - Zw[idx].mean(0, keepdims=True)
            cov = Zc.T @ Zc / (len(idx) - 1)
            var = np.diag(cov)
            inv = np.where(var > 0, 1.0 / np.sqrt(np.where(var > 0, var, 1.0)), 0.0)
            rho = cov * inv[:, None] * inv[None, :]          # constant rewards get zero rows / columns
            out[idx] = Zc.sum(1) / np.sqrt(max(rho.sum(), 0.0) + 1e-6)
        if self.cfg["corrgrpo_batch_std"]:
            out = out / (out[valid].std() + 1e-4)
        return out

    # ---- state of Harmony-lambda (save it with the training checkpoint to resume) ------------------------------
    def state_dict(self):
        return {"lam": dict(self.lam), "ema": dict(self.ema)}

    def load_state_dict(self, s):
        self.lam.update({k: float(v) for k, v in s.get("lam", {}).items() if k in self.lam})
        self.ema.update({k: (None if v is None else float(v)) for k, v in s.get("ema", {}).items() if k in self.ema})

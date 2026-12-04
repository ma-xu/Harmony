"""Properties of Harmony stated in the paper (Sec. 3.2 and Supp. A). Run: python -m pytest tests"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harmony import PRESETS, MultiRewardAdvantage  # noqa: E402

REWARDS = ["ocr", "pickscore", "hpsv3", "clipscore"]


def batch(seed=0, groups=8, G=24):
    rng = np.random.default_rng(seed)
    prompts = np.repeat([f"prompt {g}" for g in range(groups)], G)
    scores = {
        "ocr": np.round(rng.uniform(0, 1, groups * G), 1),   # discrete, with ties
        "pickscore": rng.normal(0.85, 0.02, groups * G),
        "hpsv3": rng.normal(10, 3, groups * G),
        "clipscore": rng.normal(1.0, 0.05, groups * G),
    }
    return prompts, scores


def harmony(prompts, scores, preset="harmony"):
    return MultiRewardAdvantage(PRESETS[preset], rewards=REWARDS)(prompts, scores)[0]


def test_zero_mean_unit_std():
    prompts, scores = batch()
    a = harmony(prompts, scores)
    for p in np.unique(prompts):
        assert abs(a[prompts == p].mean()) < 1e-12
    assert abs(a.std() - 1.0) < 1e-5


def test_unit_free():
    """Strictly increasing transforms of any reward leave the advantages unchanged."""
    prompts, scores = batch()
    t = dict(scores, pickscore=np.exp(100 * scores["pickscore"]), hpsv3=scores["hpsv3"] ** 3)
    assert np.array_equal(harmony(prompts, scores), harmony(prompts, t))


def test_symmetric():
    """Without ties, the m-th best and m-th worst samples of a group get opposite advantages."""
    prompts, scores = batch()
    scores = dict(scores, ocr=scores["ocr"] + 1e-3 * np.arange(len(prompts)))   # break the ties
    a = harmony(prompts, scores)
    for p in np.unique(prompts):
        v = np.sort(a[prompts == p])
        assert np.allclose(v, -v[::-1])


def test_pareto_dominance():
    """A sample that dominates another sample of its group gets a larger advantage."""
    prompts, scores = batch()
    a = harmony(prompts, scores)
    X = np.stack([scores[k] for k in REWARDS], 1)
    for p in np.unique(prompts):
        idx = np.where(prompts == p)[0]
        for i in idx:
            for j in idx:
                if (X[i] >= X[j]).all() and (X[i] > X[j]).any():
                    assert a[i] > a[j]


def test_lambda_zero_is_harmony():
    prompts, scores = batch()
    cfg = dict(PRESETS["harmony_lambda_ocr"], eta=0.0)   # lambda stays at 0
    a = MultiRewardAdvantage(cfg, rewards=REWARDS)(prompts, scores)[0]
    assert np.allclose(a, harmony(prompts, scores))


def test_lambda_rises_below_target_and_keeps_scale():
    prompts, scores = batch()
    est = MultiRewardAdvantage(PRESETS["harmony_lambda_ocr"], rewards=REWARDS)   # mean OCR ~0.5 < target 0.92
    a, info = est(prompts, scores)
    assert 0 < info["lambda/ocr"] <= 2.0
    assert abs(a.std() - 1.0) < 1e-5


def test_every_preset_runs():
    prompts, scores = batch()
    scores = dict(scores, harmless_reward=scores["hpsv3"] - 10)
    for name, cfg in PRESETS.items():
        rewards = REWARDS + ["harmless_reward"] if name == "harmony_lambda_safe" else REWARDS
        a, _ = MultiRewardAdvantage(cfg, rewards=rewards)(prompts, scores)
        assert a.shape == (len(prompts),) and np.isfinite(a).all()


def test_rejects_bad_input():
    """A mistyped config key, a target without its form, or scores of the wrong shape are errors, not silent changes."""
    import pytest
    prompts, scores = batch()
    with pytest.raises(ValueError, match="unknown config key"):
        MultiRewardAdvantage(dict(PRESETS["harmony"], target={"ocr": {"target": 0.9}}), rewards=REWARDS)
    with pytest.raises(ValueError, match="must be"):
        MultiRewardAdvantage(dict(method="harmony", targets={"ocr": {"rate": 0.9}}), rewards=REWARDS)
    est = MultiRewardAdvantage(PRESETS["harmony"], rewards=REWARDS)
    with pytest.raises(ValueError, match="shape"):
        est(prompts, dict(scores, ocr=scores["ocr"][:-1]))
    with pytest.raises(ValueError, match="one score per sample"):
        est(prompts, dict(scores, ocr=np.stack([scores["ocr"], scores["ocr"] + 1], 1)))
    per_step = dict(scores, ocr=np.repeat(scores["ocr"][:, None], 3, 1))   # one score repeated per timestep is fine
    assert np.array_equal(est(prompts, per_step)[0], est(prompts, scores)[0])

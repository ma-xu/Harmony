"""The verl estimator gives the same advantages as MultiRewardAdvantage. verl itself is replaced by a stub, so this
runs without it (it needs torch)."""
import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "llm")]

REGISTERED = {}
core_algos = types.ModuleType("verl.trainer.ppo.core_algos")
core_algos.register_adv_est = lambda name: (lambda fn: REGISTERED.setdefault(name, fn))
for name in ("verl", "verl.trainer", "verl.trainer.ppo"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["verl.trainer.ppo.core_algos"] = core_algos

import verl_plugin  # noqa: E402
from harmony import PRESETS, MultiRewardAdvantage  # noqa: E402

KEYS = ["helpful_reward", "harmless_reward"]


def batch(seed, prompts=16, n=8, length=5):
    rng = np.random.default_rng(seed)
    uid = np.repeat([f"uid{p}" for p in range(prompts)], n)
    comps = {"helpful_reward": rng.normal(0, 3, len(uid)), "harmless_reward": rng.normal(2, 5, len(uid))}
    extra = np.array([{"reward_extra_info": {k: float(comps[k][i]) for k in KEYS}} for i in range(len(uid))],
                     dtype=object)
    mask = torch.ones(len(uid), length)
    mask[:, -1] = 0
    return uid, comps, extra, mask


@pytest.mark.parametrize("preset", ["harmony", "harmony_lambda_safe", "mo_grpo"])
def test_plugin_matches_estimator(preset):
    fn = REGISTERED["harmony"]
    assert fn.needs_batch
    ref = MultiRewardAdvantage(PRESETS[preset], rewards=KEYS)
    cfg = {"gdpo_reward_keys": KEYS, "multireward": {"preset": preset}}
    for step in range(3):   # Harmony-lambda keeps its multiplier between steps
        uid, comps, extra, mask = batch(step)
        layout = comps if step % 2 == 0 else {"extra_fields": extra}   # both layouts verl uses
        adv, ret = fn(torch.zeros_like(mask), mask, index=uid, config=cfg, non_tensor_batch=layout)
        expected, info = ref(uid, comps)
        assert fn.metrics == {f"harmony/{k}": v for k, v in info.items()}   # what verl.patch logs
        if preset == "harmony_lambda_safe":
            assert "harmony/lambda/harmless_reward" in fn.metrics
        assert adv.shape == mask.shape and torch.equal(adv, ret)
        assert torch.allclose(adv[:, 0], torch.as_tensor(expected, dtype=torch.float32))
        assert torch.all(adv[:, -1] == 0)   # masked tokens get no advantage

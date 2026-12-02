"""verl advantage estimator "harmony": harmony.MultiRewardAdvantage (the code of the image experiments) applied to the
reward components of each response.

    VERL_USE_EXTERNAL_MODULES=verl_plugin                       (llm/ and the supp root on PYTHONPATH)
    algorithm.adv_estimator=harmony
    +algorithm.gdpo_reward_keys='[helpful_reward,harmless_reward]'   # the K components returned by compute_score
    +algorithm.multireward.preset=harmony                        # or harmony_lambda_safe (harmony/presets.py)

A group is the set of responses to one prompt (verl's uid). Each response gets one advantage, broadcast over its
tokens as in GRPO / GDPO. The components are read where verl's GDPO estimator reads them, so every method sees the
same numbers. Needs verl.patch, which passes non_tensor_batch to estimators that set `needs_batch = True`.
"""
import numpy as np
import torch
from verl.trainer.ppo.core_algos import register_adv_est

from harmony import PRESETS, MultiRewardAdvantage

_ESTIMATORS = {}   # one per (preset, components); Harmony-lambda keeps its multipliers between steps


def reward_components(non_tensor_batch, keys):
    """{key: float64 [n]} from the per-response reward info, in either layout verl uses."""
    out = {}
    for key in keys:
        if key in non_tensor_batch:
            comp = non_tensor_batch[key]
        else:
            comp = []
            for extra in non_tensor_batch["extra_fields"]:
                extra = getattr(extra, "data", extra)
                comp.append(extra["reward_extra_info"][key])
        out[key] = np.asarray(comp, dtype=np.float64).reshape(-1)
    return out


@register_adv_est("harmony")
def compute_harmony_outcome_advantage(token_level_rewards, response_mask, index=None, epsilon=1e-6, config=None,
                                      non_tensor_batch=None, batch=None, **kwargs):
    keys = list(config.get("gdpo_reward_keys"))
    preset = (config.get("multireward") or {}).get("preset", "harmony")
    if (preset, tuple(keys)) not in _ESTIMATORS:
        _ESTIMATORS[preset, tuple(keys)] = MultiRewardAdvantage(PRESETS[preset], rewards=keys)
    est = _ESTIMATORS[preset, tuple(keys)]
    adv, _ = est([str(u) for u in index], reward_components(non_tensor_batch, keys))
    advantages = torch.as_tensor(adv, dtype=torch.float32, device=response_mask.device).unsqueeze(-1) * response_mask
    return advantages, advantages


compute_harmony_outcome_advantage.needs_batch = True

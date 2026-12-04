"""The configurations used in the paper: plain dicts of MultiRewardAdvantage fields (see advantage.DEFAULTS).

Reward units (see rewards/README.md): ocr in [0, 1], pickscore = logit / 26, clipscore = logit / 30, hpsv3 = raw mu.
Harmony is unit-free; only the weighted sum and CorrGRPO depend on these units and on `scales` (divisors).
"""

# Divisors of the weighted-sum recipes. HPSv3 takes HPSv2's place; its batch means span about -4 to 16 in our runs,
# and / 10, as in the paper (Supp., training rewards), brings it near the 0-1 range of the other rewards. PickScore
# and CLIPScore are already divided by 26 and 30 inside their scorers.
RECIPE_SCALES = {"hpsv3": 10.0}

PRESETS = {
    # ---- ours ----
    "harmony": dict(method="harmony"),
    # general prompts with DiffusionNFT: the same advantage, scaled by 0.35. There DiffusionNFT's sampling policy is
    # close to the trained one, so |advantage| sets the step of each update; the recipe's weighted sum has a mean
    # |advantage| of about 0.28 and Harmony's normal scores about 0.8, which made the runs unstable. 0.28 / 0.8 = 0.35
    # matches the recipe's step (paper, Supp. "General Prompts with DiffusionNFT"). Text rendering and Flow-GRPO-Fast
    # (clip range 1e-5) use 1.0. For another trainer, compare info["adv_abs_mean"] with its default advantage.
    "harmony_x035": dict(method="harmony", adv_scale=0.35),
    # Harmony-lambda, text rendering: mean OCR accuracy of the training rollouts >= 0.92
    "harmony_lambda_ocr": dict(method="harmony", targets={"ocr": {"target": 0.92, "lam_max": 2.0}}, eta=0.3),
    # Harmony-lambda, Safe RLHF: share of rollouts with cost <= 0 (harmless = -cost >= 0) at least 90%
    "harmony_lambda_safe": dict(method="harmony", targets={"harmless_reward": {"threshold": 0.0, "rate": 0.9}},
                                eta=0.1, lam_max=10.0),

    # ---- baselines ----
    "weighted_sum": dict(method="weighted_sum", scales=RECIPE_SCALES),
    "weighted_sum_tuned_ocr": dict(method="weighted_sum", scales=RECIPE_SCALES,
                                   weights={"ocr": 1.6, "pickscore": 0.8, "hpsv3": 0.8, "clipscore": 0.8}),
    "weighted_sum_tuned_general": dict(method="weighted_sum", scales=RECIPE_SCALES,
                                       weights={"pickscore": 0.9, "hpsv3": 0.9, "clipscore": 1.2}),
    "gdpo": dict(method="gdpo"),
    "mo_grpo": dict(method="mo_grpo"),
    "corrgrpo": dict(method="corrgrpo", scales=RECIPE_SCALES),
    "corrgrpo_norm": dict(method="corrgrpo", scales=RECIPE_SCALES, corrgrpo_batch_std=True),
    "pareto": dict(method="pareto"),
}

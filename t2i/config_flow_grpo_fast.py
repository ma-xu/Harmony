"""Flow-GRPO-Fast configs of the paper (SD3.5-M, LoRA). Use from the root of the patched Flow-GRPO checkout:

    --config <Harmony>/t2i/config_flow_grpo_fast.py:<task>,<method>      e.g.  ocr,harmony

task   : ocr (text rendering) | general (general prompts)
method : a preset of harmony/presets.py

Flow-GRPO-Fast is the official recipe of each task (config/grpo.py: general_ocr_sd3, pickscore_sd3) with the changes
by which the official *_fast_nocfg recipes differ from their base recipes: no CFG, CPS sampling with noise 0.8,
training on a random window of 3 SDE steps within the first 5 of 10, no KL, clip range 1e-5. There is no official
fast recipe for text rendering, so the same changes are applied to general_ocr_sd3. Every iteration has
48 prompts x 24 images and 2 gradient updates, on 3, 4, 6, 8, 9, 12, 16, 18, 24, 32, ... GPUs (batch_layout). Only
config.multireward differs between methods.
"""
import importlib.machinery
import importlib.util
import os

import ml_collections

from harmony import PRESETS

REWARDS = {"ocr": ("ocr", "pickscore", "hpsv3", "clipscore"),
           "general": ("pickscore", "hpsv3", "clipscore")}
RECIPES = {"ocr": "general_ocr_sd3", "general": "pickscore_sd3"}
FAST_NOCFG = {
    "sample.guidance_scale": 1.0,
    "sample.eval_guidance_scale": 1.0,
    "train.cfg": False,
    "sample.noise_level": 0.8,
    "sample.sde_type": "cps",
    "sample.sde_window_size": 3,
    "sample.sde_window_range": lambda c: (0, c.sample.num_steps // 2),
    "train.beta": 0.0,
    "train.clip_range": 1e-5,
    "train.timestep_fraction": 1.0,
}
ITERATIONS = 500


def _load(name, path):
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def batch_layout(n_gpus, groups=48, k=24, prefer=9, check=True):
    """Per-GPU batch b (at most the recipe's 9) such that every sampling round holds whole groups and an iteration
    is an even number of rounds (2 gradient updates)."""
    total = groups * k
    for b in range(prefer, 0, -1):
        per_round = n_gpus * b
        if per_round % k == 0 and total % per_round == 0 and (total // per_round) % 2 == 0:
            return b, total // per_round
    if not check:
        return None
    ok = [str(n) for n in range(1, 97) if batch_layout(n, groups, k, prefer, check=False)]
    raise ValueError(f"Flow-GRPO-Fast has no batch layout for {n_gpus} GPUs; use {', '.join(ok)}")


def get_config(arg="ocr,harmony"):
    task, method = arg.split(",")
    if task not in RECIPES:
        raise ValueError(f"unknown task {task!r} (ocr | general)")
    if method not in PRESETS:
        raise ValueError(f"unknown method {method!r}; the presets of harmony/presets.py: {', '.join(PRESETS)}")
    grpo = _load("grpo_config", os.path.join(os.getcwd(), "config", "grpo.py"))
    config = getattr(grpo, RECIPES[task])()
    for key, v in FAST_NOCFG.items():
        node, leaf = key.rsplit(".", 1)
        setattr(config[node], leaf, v(config) if callable(v) else v)
    b, nb = batch_layout(int(os.environ.get("WORLD_SIZE", 8)))
    config.sample.train_batch_size = b
    config.sample.num_batches_per_epoch = nb
    config.train.batch_size = b
    config.train.gradient_accumulation_steps = nb // 2
    config.mixed_precision = "fp16"
    config.reward_fn = {k: 1.0 for k in REWARDS[task]}
    if task == "general":
        config.dataset = os.path.join(os.getcwd(), "dataset", "pickscore_sfw")
    config.prompt_fn = "general_ocr"
    config.num_epochs = ITERATIONS   # the patched loop stops after the evaluation at this iteration
    config.eval_freq = 20
    config.eval_at_start = True   # --config.eval_at_start=False skips the evaluation of the initial model (tests)
    config.save_freq = 20
    config.save_dir = f"logs/{task}_{method}"
    config.run_name = f"flow_grpo_fast_{task}_{method}"   # the script appends the start time
    config.multireward = ml_collections.ConfigDict(dict(PRESETS[method], rewards=REWARDS[task]))
    return config

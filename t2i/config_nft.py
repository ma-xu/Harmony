"""DiffusionNFT configs of the paper (SD3.5-M, LoRA). Use from the root of the patched DiffusionNFT checkout:

    --config <Harmony>/t2i/config_nft.py:<task>,<method>      e.g.  ocr,harmony   general,harmony_x035

task   : ocr (text rendering) | general (general prompts)
method : a preset of harmony/presets.py

The training recipe is the official one of each task (config/nft.py: sd3_ocr, sd3_multi_reward), built for the
actual number of GPUs so that every iteration has 48 prompts x 24 images, with the changes of the paper's setting
(README, text-to-image training: the rewards, Flow-GRPO's SFW prompts for general prompts, 500 iterations, an
evaluation and a checkpoint every 20). Only config.multireward differs between methods.
"""
import importlib.machinery
import importlib.util
import os

import ml_collections

from harmony import PRESETS

REWARDS = {"ocr": ("ocr", "pickscore", "hpsv3", "clipscore"),
           "general": ("pickscore", "hpsv3", "clipscore")}   # sd3_multi_reward's rewards, HPSv3 in place of HPSv2
# the arguments sd3_ocr / sd3_multi_reward pass to _get_config, and the fields they change afterwards
RECIPES = {
    "ocr": dict(gradient_step_per_epoch=2, dataset="ocr", after={"beta": 0.1, "decay_type": 2}),
    "general": dict(gradient_step_per_epoch=1, dataset="pickscore", after={"beta": 0.1, "sample.num_steps": 25}),
}
ITERATIONS = 500


def _load(name, path):
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _recipe(nft, r, n_gpus, task, method):
    return nft._get_config(base_model="sd3", n_gpus=n_gpus, gradient_step_per_epoch=r["gradient_step_per_epoch"],
                           dataset=r["dataset"], reward_fn={k: 1.0 for k in REWARDS[task]}, name=f"{task}_{method}")


def get_config(arg="ocr,harmony"):
    task, method = arg.split(",")
    if task not in RECIPES:
        raise ValueError(f"unknown task {task!r} (ocr | general)")
    if method not in PRESETS:
        raise ValueError(f"unknown method {method!r}; the presets of harmony/presets.py: {', '.join(PRESETS)}")
    r = RECIPES[task]
    nft = _load("nft_config", os.path.join(os.getcwd(), "config", "nft.py"))
    n_gpus = int(os.environ.get("WORLD_SIZE", 8))
    try:   # DiffusionNFT's recipe picks a per-GPU batch of at most 9 that fills whole groups of 24
        config = _recipe(nft, r, n_gpus, task, method)
    except AssertionError:
        ok = []
        for n in range(1, 97):
            try:
                _recipe(nft, r, n, task, method)
                ok.append(str(n))
            except AssertionError:
                pass
        raise ValueError(f"DiffusionNFT has no batch layout for {n_gpus} GPUs; use {', '.join(ok)}") from None
    for key, value in r["after"].items():
        node = config
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    if task == "general":   # Flow-GRPO's SFW Pick-a-Pic prompts (t2i/setup.sh copies flow_grpo/dataset/pickscore_sfw)
        config.dataset = os.path.join(os.getcwd(), "dataset", "pickscore_sfw")
    config.prompt_fn = "general_ocr"
    config.mixed_precision = "fp16"
    # the evaluation and checkpoint at the start of epoch e see the model after e iterations; the patched loop runs
    # epochs 0..num_epochs and stops after the evaluation and checkpoint of epoch num_epochs (iteration 500)
    config.num_epochs = ITERATIONS
    config.eval_freq = 20
    config.eval_at_start = True   # --config.eval_at_start=False skips the evaluation of the initial model (tests)
    config.save_freq = 20      # EMA LoRA weights, used by sample.py
    config.multireward = ml_collections.ConfigDict(dict(PRESETS[method], rewards=REWARDS[task]))
    return config

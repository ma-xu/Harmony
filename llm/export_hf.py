"""A verl FSDP actor checkpoint -> a Hugging Face model directory in fp16, for llm/eval_safe.py.

    python llm/export_hf.py <run dir>/checkpoints/global_step_100/actor exports/harmony_step100

verl's own converter (`python -m verl.model_merger merge --backend fsdp`) casts every shard to bf16. This runs the same
merger with the shards cast to fp16 instead: the fp32 master weights rounded to fp16, i.e. the weights vLLM generated
with during the fp16 rollouts, as in the released models. The merger also saves the policy's tokenizer (with the chat
template of llm/prepare_data.py), so the target loads directly in llm/eval_safe.py.
"""
import argparse
import json
import os
import sys

import torch
from safetensors import safe_open
from verl.model_merger.base_model_merger import generate_config_from_args, parse_args
from verl.model_merger.fsdp_model_merger import FSDPModelMerger


class FP16Merger(FSDPModelMerger):
    def _load_and_merge_state_dicts(self, *args, **kwargs):
        cast = torch.Tensor.bfloat16
        torch.Tensor.bfloat16 = torch.Tensor.half   # the parent casts each shard with .bfloat16()
        try:
            return super()._load_and_merge_state_dicts(*args, **kwargs)
        finally:
            torch.Tensor.bfloat16 = cast


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("actor_dir", help="<checkpoints>/global_step_<N>/actor")
    p.add_argument("target_dir")
    a = p.parse_args()
    sys.argv = [sys.argv[0], "merge", "--backend", "fsdp", "--local_dir", a.actor_dir, "--target_dir", a.target_dir]
    merger = FP16Merger(generate_config_from_args(parse_args()))
    merger.merge_and_save()
    merger.cleanup()

    cfg_path = os.path.join(a.target_dir, "config.json")   # written with torch_dtype bfloat16
    with open(cfg_path) as f:
        cfg = json.load(f)
    for k in ("torch_dtype", "dtype"):
        if k in cfg:
            cfg[k] = "float16"
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    umask = os.umask(0)
    os.umask(umask)
    dtypes = set()
    for name in os.listdir(a.target_dir):
        if name.endswith(".safetensors"):
            path = os.path.join(a.target_dir, name)
            os.chmod(path, 0o666 & ~umask)   # verl's merger leaves the weights readable by their owner only
            with safe_open(path, "pt") as f:
                dtypes |= {f.get_slice(k).get_dtype() for k in f.keys()}
    assert dtypes == {"F16"}, f"expected fp16 weights, got {dtypes}"
    print(f"fp16 Hugging Face model in {a.target_dir}")


if __name__ == "__main__":
    main()

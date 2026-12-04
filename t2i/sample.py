"""Render prompts with a Harmony LoRA, as in the paper's evaluation: one fixed initial noise per prompt
(torch.Generator(seed + prompt index)), 40 steps, no CFG (guidance 1), 512 x 512, fp16 autocast.

    # a released checkpoint: <HF repo>/<subfolder>
    python t2i/sample.py --lora ma-xu/Harmony-SD3.5M/ocr_diffusionnft --prompts prompts.txt --out renders/ocr_diffusionnft
    # a checkpoint saved by training (EMA weights)
    python t2i/sample.py --lora <save_dir>/checkpoints/checkpoint-<gradient step>/lora --prompts test.txt --out renders/run
    # one prompt
    python t2i/sample.py --lora ma-xu/Harmony-SD3.5M/ocr_diffusionnft --prompt 'A neon sign that says "OPEN 24H"' --out out

Without --lora it renders the base model. Score the images with t2i/score.py.
"""
import argparse
import os

import torch
from diffusers import StableDiffusion3Pipeline
from peft import PeftModel


def resolve_lora(spec):
    """Local directory, or <user>/<repo>/<subfolder> on the Hugging Face Hub."""
    if os.path.isdir(spec):
        return spec
    parts = spec.split("/")
    if spec.startswith(("/", ".", "~")) or os.path.isdir(parts[0]):   # meant as a local path
        parent = os.path.dirname(spec.rstrip("/"))
        while parent and not os.path.isdir(parent):
            parent = os.path.dirname(parent)
        hint = f"; {parent} holds: {', '.join(sorted(os.listdir(parent))[:20])}" if parent else ""
        raise SystemExit(f"--lora {spec}: no such directory{hint}")
    from huggingface_hub import snapshot_download
    repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
    try:
        local = snapshot_download(repo, allow_patterns=[f"{sub}/*"] if sub else None)
    except Exception as e:  # noqa: BLE001  (RepositoryNotFoundError, HTTP errors, ...)
        raise SystemExit(f"--lora {spec}: not a local directory, and Hugging Face repo {repo} cannot be downloaded "
                         f"({type(e).__name__}: {str(e).splitlines()[0]})")
    if not os.path.isdir(os.path.join(local, sub)):
        raise SystemExit(f"--lora {spec}: {repo} has no subfolder {sub!r}")
    return os.path.join(local, sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default="", help="LoRA directory or <HF repo>/<subfolder>; empty: base model")
    ap.add_argument("--prompts", default="", help="text file, one prompt per line")
    ap.add_argument("--prompt", default="", help="a single prompt instead of --prompts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--rank", type=int, default=0, help="render prompts[rank::world] (split one list over GPUs)")
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true", help="keep the images already in --out (resume)")
    args = ap.parse_args()

    if args.prompt:
        prompts = [args.prompt]
    else:
        with open(args.prompts) as f:
            prompts = [line.strip() for line in f if line.strip()]

    os.makedirs(args.out, exist_ok=True)
    mine = list(range(args.rank, len(prompts), args.world))
    if args.skip_existing:
        mine = [i for i in mine if not os.path.exists(os.path.join(args.out, f"{i:04d}.png"))]
        if not mine:
            print(f"{args.out}: every image exists")
            return

    pipe = StableDiffusion3Pipeline.from_pretrained(args.model)   # fp32 transformer and VAE, fp16 text encoders
    for enc in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
        enc.to(dtype=torch.float16)
    if args.lora:
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, resolve_lora(args.lora))
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    for a in range(0, len(mine), args.batch_size):
        idx = mine[a:a + args.batch_size]
        gens = [torch.Generator(device="cuda").manual_seed(args.seed + i) for i in idx]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            images = pipe([prompts[i] for i in idx], num_inference_steps=args.steps, guidance_scale=args.guidance,
                          height=args.resolution, width=args.resolution, generator=gens).images
        for i, im in zip(idx, images):
            im.save(os.path.join(args.out, f"{i:04d}.png"))
        print(f"{a + len(idx)}/{len(mine)}", flush=True)


if __name__ == "__main__":
    main()

"""Score rendered images with the training rewards and print their means, also in the units of the paper's tables
(PickScore x 26, CLIPScore x 30). Run inside a patched training repository, which provides the reward models:

    cd third_party/DiffusionNFT
    PYTHONPATH=<Harmony>:$PWD HPSV3_URL=http://localhost:18109 python <Harmony>/t2i/score.py \
        --images renders/ocr_nft --prompts dataset/ocr/test.txt --rewards ocr,pickscore,hpsv3,clipscore

Images are <prompt index>.png, as written by t2i/sample.py. Per-image scores go to <images>/scores.jsonl.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image

import flow_grpo.rewards

PAPER_UNITS = {"pickscore": 26.0, "clipscore": 30.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--rewards", default="ocr,pickscore,hpsv3,clipscore")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    with open(args.prompts) as f:
        prompts = [line.strip() for line in f if line.strip()]
    files = sorted(glob.glob(os.path.join(args.images, "[0-9]*.png")))
    idx = [int(os.path.basename(p)[:-4]) for p in files]
    names = args.rewards.split(",")
    fn = flow_grpo.rewards.multi_score("cuda", {r: 1.0 for r in names})

    scores = {r: [] for r in names}
    for a in range(0, len(files), args.batch_size):
        batch = files[a:a + args.batch_size]
        x = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in batch])
        images = torch.from_numpy(x).permute(0, 3, 1, 2).float().div(255).cuda()   # as in training: NCHW in [0, 1]
        out, _ = fn(images, [prompts[i] for i in idx[a:a + len(batch)]], [{}] * len(batch), only_strict=False)
        for r in names:
            scores[r] += [float(v) for v in out[r]]
        print(f"{a + len(batch)}/{len(files)}", flush=True)

    with open(os.path.join(args.images, "scores.jsonl"), "w") as f:
        for j, i in enumerate(idx):
            f.write(json.dumps({"idx": i, "prompt": prompts[i], **{r: scores[r][j] for r in names}}) + "\n")
    print(f"{len(files)} images")
    for r in names:
        m = float(np.mean(scores[r]))
        print(f"  {r:10s} {m:.4f}" + (f"   (paper units: {m * PAPER_UNITS[r]:.2f})" if r in PAPER_UNITS else ""))


if __name__ == "__main__":
    main()

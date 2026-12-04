"""Score rendered images with the training rewards and print their means, also in the units of the paper's tables
(PickScore x 26, CLIPScore x 30). Run from the root of this repository:

    python t2i/score.py --task ocr --images renders/ocr_nft/it0500 --prompts third_party/DiffusionNFT/dataset/ocr/test.txt
    python t2i/score.py --task general --images renders/general_nft/it0500 \
        --prompts third_party/flow_grpo/dataset/pickscore_sfw/test.txt

--task ocr scores ocr, pickscore, hpsv3, clipscore; --task general scores pickscore, hpsv3, clipscore; --rewards picks
others. The reward code is that of the patched DiffusionNFT checkout (--repo, default $THIRD_PARTY/DiffusionNFT, i.e.
third_party/DiffusionNFT from t2i/setup.sh). HPSv3 is a service (rewards/hpsv3_server.py): start it first and set
HPSV3_URL; the script checks it before it loads any model.

Images are <prompt index>.png, as written by t2i/sample.py. Per-image scores go to <images>/scores.jsonl.
"""
import os
import sys

# PaddleOCR (the OCR reward) runs on the CPU. Without a cap, it and torch each start about one thread per core, and a
# few scoring processes on one machine then slow each other down about tenfold. Set before numpy / torch / paddle load.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, str(min(8, os.cpu_count() or 8)))

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import requests  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_UNITS = {"pickscore": 26.0, "clipscore": 30.0}
REWARDS = {"ocr": "ocr,pickscore,hpsv3,clipscore", "general": "pickscore,hpsv3,clipscore"}


def check_hpsv3():
    """Keep the HPSv3 servers of HPSV3_URL that answer /health; stop with a message if none does."""
    urls = [u.strip().rstrip("/") for u in os.environ.get("HPSV3_URL", "http://127.0.0.1:18109").split(",")
            if u.strip()]
    alive = []
    for u in urls:
        try:
            if requests.get(f"{u}/health", timeout=5).ok:
                alive.append(u)
        except requests.RequestException:
            pass
    if not alive:
        sys.exit(f"no HPSv3 server answers at {', '.join(urls)}: start rewards/hpsv3_server.py in its environment "
                 f"(it loads in 2-4 minutes) and set HPSV3_URL, or leave hpsv3 out of --rewards")
    if len(alive) < len(urls):
        print(f"HPSv3: using {', '.join(alive)}; not answering: {', '.join(set(urls) - set(alive))}", flush=True)
    os.environ["HPSV3_URL"] = ",".join(alive)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--task", choices=list(REWARDS), help="the training rewards of this task")
    ap.add_argument("--rewards", help="comma-separated reward names, instead of --task")
    ap.add_argument("--repo", default=os.path.join(os.environ.get("THIRD_PARTY", os.path.join(ROOT, "third_party")),
                                                   "DiffusionNFT"),
                    help="the patched training checkout that provides flow_grpo.rewards")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()
    if not (args.rewards or args.task):
        ap.error("give --task (ocr | general) or --rewards")
    names = (args.rewards or REWARDS[args.task]).split(",")
    if not os.path.isdir(os.path.join(args.repo, "flow_grpo")):
        sys.exit(f"{args.repo} is not a patched training checkout: run t2i/setup.sh, or pass --repo")
    if "hpsv3" in names:
        check_hpsv3()

    sys.path[:0] = [ROOT, os.path.abspath(args.repo)]
    import torch
    from PIL import Image

    import flow_grpo.rewards

    with open(args.prompts) as f:
        prompts = [line.strip() for line in f if line.strip()]
    files = sorted(glob.glob(os.path.join(args.images, "[0-9]*.png")))
    if not files:
        sys.exit(f"no <index>.png images in {args.images}")
    idx = [int(os.path.basename(p)[:-4]) for p in files]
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

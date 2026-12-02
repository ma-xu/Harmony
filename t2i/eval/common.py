"""Shared helpers of the held-out evaluators: the rendered images of one checkpoint (<idx>.png, written by
t2i/sample.py) with their prompts, and the per-image score files <images>/scores_<name>.jsonl."""
import argparse
import glob
import json
import os


def parser(doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, nargs="+", help="one or more directories of <idx>.png")
    ap.add_argument("--prompts", required=True, help="the prompt file the images were rendered from")
    return ap


def load(images, prompts_file):
    """[(idx, prompt, path)] of the images in one directory, sorted by prompt index."""
    with open(prompts_file) as f:
        prompts = [line.strip() for line in f if line.strip()]
    files = sorted(glob.glob(os.path.join(images, "[0-9]*.png")))
    out = []
    for p in files:
        i = int(os.path.basename(p)[:-4])
        out.append((i, prompts[i], p))
    if not out:
        raise SystemExit(f"no <idx>.png in {images}")
    return out


def write(images, name, rows):
    """rows: [{"idx", "prompt", <name>: score, ...}] -> <images>/scores_<name>.jsonl; prints the mean."""
    path = os.path.join(images, f"scores_{name}.jsonl")
    with open(path + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)
    keys = [k for k in rows[0] if k not in ("idx", "prompt") and isinstance(rows[0][k], (int, float))]
    means = {k: sum(r[k] for r in rows if r[k] == r[k]) / max(1, sum(r[k] == r[k] for r in rows)) for k in keys}
    print(f"{images}: {len(rows)} images -> {path}  " + "  ".join(f"{k} {v:.4f}" for k, v in means.items()), flush=True)

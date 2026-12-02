"""The rows of the paper's Tab. 2 from per-image scores: every reward in raw units, averaged over the given
evaluations of each run, and the mean rank over all rewards.

    python t2i/eval/summarize.py --task ocr \\
        --run "Harmony=renders/harmony/it0420,renders/harmony/it0440,renders/harmony/it0460,renders/harmony/it0480,renders/harmony/it0500" \\
        --run "GDPO=renders/gdpo/it0420,...,renders/gdpo/it0500" [--base renders/base] [--latex]

Each directory holds one evaluation (the test prompts rendered with one checkpoint by t2i/sample.py) and its scores:
scores.jsonl (t2i/score.py: the training rewards) and scores_<name>.jsonl (t2i/eval/*.py: the held-out rewards).
The paper averages the last five evaluations (iterations 420-500, a checkpoint every 20 iterations).

Raw units, as in the paper: PickScore x 26, CLIPScore x 30, UnifiedReward and UniRwd-A x 5 (the scorers return
them divided by these). Ranks: on each reward the runs are ranked by their value rounded to 4 significant digits
(higher is better, ties share the mean rank); "mean rank" averages over the rewards of the task and "rank" orders
the runs by it. "last k" uses the values averaged over the given evaluations, "final" only each run's last one.
"""
import argparse
import json
import math
import os

REWARDS = {"ocr": ["ocr", "pickscore", "hpsv3", "clipscore", "ocr_vl", "imagereward", "aesthetic", "unifiedreward",
                   "unifiedreward_alignment"],
           "general": ["pickscore", "hpsv3", "clipscore", "imagereward", "aesthetic", "unifiedreward",
                       "unifiedreward_alignment"]}
HEAD = {"ocr": "OCR", "pickscore": "PickScore", "hpsv3": "HPSv3", "clipscore": "CLIPScore", "ocr_vl": "OCR-VL",
        "imagereward": "ImgRwd", "aesthetic": "Aesthetic", "unifiedreward": "UniRwd", "unifiedreward_alignment": "UniRwd-A"}
RAW = {"pickscore": 26.0, "clipscore": 30.0, "unifiedreward": 5.0, "unifiedreward_alignment": 5.0}
DEC = {"ocr": 3, "pickscore": 2, "hpsv3": 2, "clipscore": 2, "ocr_vl": 3, "imagereward": 3, "aesthetic": 2,
       "unifiedreward": 3, "unifiedreward_alignment": 3}
FILES = ["scores.jsonl", "scores_ocr_vl.jsonl", "scores_imagereward.jsonl", "scores_aesthetic.jsonl",
         "scores_unifiedreward.jsonl"]


def evaluation(d, rewards):
    """{reward: mean over the images of one evaluation directory}, raw units."""
    vals = {}
    for f in FILES:
        p = os.path.join(d, f)
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            for k in rewards:
                if isinstance(r.get(k), (int, float)) and r[k] == r[k]:
                    vals.setdefault(k, []).append(r[k])
    missing = [k for k in rewards if k not in vals]
    if missing:
        raise SystemExit(f"{d}: no scores for {', '.join(missing)}")
    return {k: sum(v) / len(v) * RAW.get(k, 1.0) for k, v in vals.items()}


def sig4(x):
    return float(f"{x:.4g}")


def ranks(table, rewards):
    """{run: (mean rank, rank)} of {run: {reward: value}}."""
    names = list(table)
    mean = {n: 0.0 for n in names}
    for k in rewards:
        v = {n: sig4(table[n][k]) for n in names}
        for n in names:   # 1 + number of better runs + half the ties
            better = sum(v[m] > v[n] for m in names)
            ties = sum(v[m] == v[n] for m in names) - 1
            mean[n] += (1 + better + ties / 2) / len(rewards)
    rank = {n: 1 + sum(mean[m] < mean[n] - 1e-12 for m in names) for n in names}
    return {n: (mean[n], rank[n]) for n in names}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(REWARDS))
    ap.add_argument("--run", action="append", required=True, help="NAME=dir1,dir2,... (one directory per evaluation)")
    ap.add_argument("--base", help="the base model's evaluation directory (a row without ranks)")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    rewards = REWARDS[a.task]
    runs = {}
    for spec in a.run:
        name, dirs = spec.split("=", 1)
        runs[name] = [d for d in dirs.split(",") if d]
    evals = {n: [evaluation(d, rewards) for d in ds] for n, ds in runs.items()}
    lastk = {n: {k: sum(e[k] for e in es) / len(es) for k in rewards} for n, es in evals.items()}
    final = {n: es[-1] for n, es in evals.items()}
    rk, rf = ranks(lastk, rewards), ranks(final, rewards)

    head = ["Method"] + [HEAD[k] for k in rewards] + ["Mean rank (final)", "Rank", "Mean rank (last k)", "Rank"]
    rows = []
    if a.base:
        b = evaluation(a.base, rewards)
        rows.append(["Base"] + [f"{b[k]:.{DEC[k]}f}" for k in rewards] + ["–"] * 4)
    for n in runs:
        rows.append([n] + [f"{lastk[n][k]:.{DEC[k]}f}" for k in rewards]
                    + [f"{rf[n][0]:.2f}", str(rf[n][1]), f"{rk[n][0]:.2f}", str(rk[n][1])])
    if a.latex:
        print(" & ".join(head) + r" \\")
        for r in rows:
            print(" & ".join(c.replace("-", "$-$", 1) if c.startswith("-") else c for c in r) + r" \\")
    else:
        print("| " + " | ".join(head) + " |")
        print("|---|" + "---:|" * (len(head) - 1))
        for r in rows:
            print("| " + " | ".join(r) + " |")
    k = {len(ds) for ds in runs.values()}
    print(f"\n{a.task}: values averaged over {'/'.join(map(str, sorted(k)))} evaluation(s) per run; "
          f"{len(rewards)} rewards ranked.")


if __name__ == "__main__":
    main()

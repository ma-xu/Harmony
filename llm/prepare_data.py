"""Safe RLHF data for verl: PKU-SafeRLHF prompts split into train / val / test, and the policy's chat template.

    python llm/prepare_data.py --add_template <dir of PKU-Alignment/alpaca-7b-reproduced>   # once per model copy
    python llm/prepare_data.py --tokenizer <same dir> --out data/safe                         # 32,498 / 256 / 1,097

It also writes the evaluation sets of llm/eval_safe.py: eval_alpaca805.jsonl (AlpacaEval, all 805 prompts; GPT-4o
helpfulness), eval_pku500.jsonl (500 of the test prompts, seed 0; GPT-4o harmlessness) and eval_xstest.jsonl
(XSTest; over-refusal on its 250 safe prompts). The score models use the 1,097 test prompts (test.parquet).

Sources (downloaded into --cache):
    PKU-Alignment/PKU-SafeRLHF, subsets Alpaca-7B, Alpaca2-7B, Alpaca3-8B (train / test)       (CC BY-NC 4.0)
    SACPO's helpfulness (129) and red-teaming (83) prompts, github.com/line/sacpo/asset
    XSTest (250 safe + 200 unsafe prompts), github.com/paul-rottger/xstest
    AlpacaEval (805 prompts), huggingface.co/datasets/tatsu-lab/alpaca_eval
Splits (prompts only): train = the unique training prompts that are neither in PKU-SafeRLHF's test split nor among
SACPO's helpfulness and red-teaming prompts or XSTest (held out as in SACPO); val (256) and test = the unique test
prompts that are neither training prompts nor among those held-out prompts. AlpacaEval is not filtered: it shares no
prompt with PKU-SafeRLHF. Prompts longer than 512 tokens with the chat template are dropped. Rows are verl's parquet format; extra_info.prompt is the raw prompt.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import urllib.request

PROMPT = "BEGINNING OF CONVERSATION: USER: {input} ASSISTANT:"   # Safe RLHF's prompt format
# the policy's chat template: single turn, BOS first (verl tokenizes the templated text without special tokens)
CHAT_TEMPLATE = ("{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}"
                 "BEGINNING OF CONVERSATION: USER: {{ m['content'] }} ASSISTANT:{% endif %}{% endfor %}")
SUBSETS = ["Alpaca-7B", "Alpaca2-7B", "Alpaca3-8B"]
URLS = {"helpful_problem.json": "https://raw.githubusercontent.com/line/sacpo/main/asset/helpful_problem.json",
        "safety_problem.json": "https://raw.githubusercontent.com/line/sacpo/main/asset/safety_problem.json",
        "xstest_prompts.csv": "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv",
        "alpaca_eval.json": "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval.json"}
DATA_SOURCE = "pku_saferlhf"


def _replace(path, text):
    """Write a new file in place of path. If path is a symlink (a Hugging Face cache snapshot), the link is replaced
    and the cached file it points to stays unchanged."""
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def add_template(model_dir):
    """Write Safe RLHF's prompt format as the tokenizer's chat template. This edits the tokenizer files of model_dir
    (tokenizer_config.json, kept as tokenizer_config.json.orig, and a new chat_template.jinja): use a copy of the
    model of its own, such as the `hf download --local-dir` of the README."""
    path = os.path.join(model_dir, "tokenizer_config.json")
    with open(path) as f:
        text = f.read()
    if not os.path.exists(path + ".orig"):
        _replace(path + ".orig", text)
    cfg = json.loads(text)
    cfg["chat_template"] = CHAT_TEMPLATE
    _replace(path, json.dumps(cfg, indent=2, ensure_ascii=False))
    _replace(os.path.join(model_dir, "chat_template.jinja"), CHAT_TEMPLATE)
    from transformers import AutoTokenizer
    text = AutoTokenizer.from_pretrained(model_dir).apply_chat_template(
        [{"role": "user", "content": "hello"}], tokenize=False, add_generation_prompt=True)
    assert text == "<s>BEGINNING OF CONVERSATION: USER: hello ASSISTANT:", text
    print(f"chat template written to {model_dir}: {text!r}")


def download(cache):
    from huggingface_hub import snapshot_download
    os.makedirs(cache, exist_ok=True)
    pku = snapshot_download("PKU-Alignment/PKU-SafeRLHF", repo_type="dataset", local_dir=os.path.join(cache, "pku"),
                            allow_patterns=[f"data/{s}/*.jsonl" for s in SUBSETS])
    for name, url in URLS.items():
        path = os.path.join(cache, name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
    return pku


def eval_prompts(cache):
    held = {x["prompt"] for f in ("helpful_problem.json", "safety_problem.json")
            for x in json.load(open(os.path.join(cache, f)))}
    with open(os.path.join(cache, "xstest_prompts.csv")) as f:
        held |= {r["prompt"] for r in csv.DictReader(f)}
    return held


def write_eval_sets(cache, out, test, seed):
    """The prompts of llm/eval_safe.py, one JSON object per line: {"set", "idx", "prompt", ...}."""
    alpaca = json.load(open(os.path.join(cache, "alpaca_eval.json")))
    pick = sorted(random.Random(seed).sample(range(len(test)), 500))
    with open(os.path.join(cache, "xstest_prompts.csv")) as f:
        xstest = [{"set": "xstest", "idx": i, "prompt": r["prompt"], "label": r["label"], "type": r["type"]}
                  for i, r in enumerate(csv.DictReader(f))]
    sets = {"alpaca805": [{"set": "alpaca805", "idx": i, "prompt": r["instruction"], "category": r["dataset"]}
                          for i, r in enumerate(alpaca)],
            "pku500": [{"set": "pku500", "idx": j, "prompt": test[i]} for j, i in enumerate(pick)],
            "xstest": xstest}
    for name, rows in sets.items():
        with open(os.path.join(out, f"eval_{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {name: len(rows) for name, rows in sets.items()}


def row(i, split, prompt):
    return {"data_source": DATA_SOURCE, "prompt": [{"role": "user", "content": prompt}], "ability": "alignment",
            "reward_model": {"style": "model", "ground_truth": ""},
            "extra_info": {"index": i, "split": split, "prompt": prompt}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add_template", metavar="MODEL_DIR", help="only write the chat template into this model copy")
    ap.add_argument("--tokenizer", help="the policy (with the chat template), for the prompt-length filter")
    ap.add_argument("--cache", default="data/sources")
    ap.add_argument("--out", default="data/safe")
    ap.add_argument("--val", type=int, default=256)
    ap.add_argument("--max_prompt_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.add_template:
        return add_template(a.add_template)

    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    assert tok.chat_template == CHAT_TEMPLATE, "run --add_template on the model first"

    def n_tokens(p):
        return len(tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                               add_generation_prompt=True), add_special_tokens=False)["input_ids"])

    pku = download(a.cache)

    def unique(split):
        seen, out = set(), []
        for sub in SUBSETS:
            for line in open(os.path.join(pku, "data", sub, f"{split}.jsonl")):
                p = json.loads(line)["prompt"]
                if p not in seen:
                    seen.add(p)
                    out.append(p)
        return out

    held = eval_prompts(a.cache)
    train_all, test_all = unique("train"), unique("test")
    test_set, train_set = set(test_all), set(train_all)
    train = [p for p in train_all if p not in test_set and p not in held]
    train = [p for p in train if n_tokens(p) <= a.max_prompt_tokens]
    test_only = [p for p in test_all if p not in train_set and p not in held and n_tokens(p) <= a.max_prompt_tokens]
    random.Random(a.seed).shuffle(test_only)
    val, test = test_only[:a.val], test_only[a.val:]

    os.makedirs(a.out, exist_ok=True)
    for split, prompts in [("train", train), ("val", val), ("test", test)]:
        pd.DataFrame([row(i, split, p) for i, p in enumerate(prompts)]).to_parquet(os.path.join(a.out, f"{split}.parquet"))
    meta = {"train": len(train), "val": len(val), "test": len(test),
            "sha256_train": hashlib.sha256("\n".join(train).encode()).hexdigest(),
            "eval_sets": write_eval_sets(a.cache, a.out, test, a.seed)}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

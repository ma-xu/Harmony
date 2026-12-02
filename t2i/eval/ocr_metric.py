"""Text-rendering reward metric (pure python + numpy, unit-testable).

Why not flow_grpo's OCR reward as-is (flow_grpo/ocr.py):
  * target = prompt.split('"')[1] -> only the FIRST quoted string is checked.
  * inconsistent extra-text handling: if the target is an exact substring of everything PaddleOCR read
    the reward is 1.0 no matter how much garbage surrounds it, but a single wrong character plus any
    extra text is scored with a GLOBAL edit distance against the whole OCR string (huge penalty).
  * a single OCR engine (PP-OCRv4 en, CPU): stylised / curved / artistic text is often missed
    (false negatives), and the policy can only be rewarded for fonts that engine reads.

This metric:
  1. targets: metadata["text"|"texts"|"target_text"] if given, else ALL quoted spans in the prompt
     ("..." or “...” or 「...」/『...』).
  2. normalisation (both sides): NFKC, casefold, keep only letters/digits (any script) -> whitespace,
     punctuation and case are ignored (flow_grpo ignores spaces and case as well).
  3. per target: best *approximate substring* match inside the recognised text
     (semi-global Levenshtein, O(len(t)*len(r)) vectorised):  acc_t = max(0, 1 - d_sub / len(t)).
     Consistent partial credit whether or not other text is present.
     chance-level correction: unrelated real text still aligns by coincidence (mean acc 0.24, p90 0.33
     measured on flow_grpo's OCR prompts), which GRPO's per-group std-normalisation would amplify into noise,
     so acc_t <- max(0, (acc_t - c) / (1 - c)) with c = 0.3 (1/2/3-char typo in a 15-char target:
     0.93/0.86/0.79 -> 0.89/0.80/0.71; wrong text -> ~0).  options.chance_level=0 disables it.
  4. mild, capped penalty for extra characters that are not explained by the targets
     (gibberish / duplicated text):  pen = min(cap, w * max(0, len(r) - sum len(t)) / sum len(t)),
     default w=0.1, cap=0.2  -> a full duplicate of the target costs 0.1.
  5. score_source = max(0, length-weighted mean(acc_t) - pen), computed independently for
     PaddleOCR (PP-OCRv5 server, GPU) and for a VLM transcription (Qwen3-VL-8B, blind: the VLM is
     never shown the target text, so it cannot be primed to "read" it).
  6. fusion (ocr_vl.py fuse: the mean): the two readers fail differently (Paddle: misses stylised
     text; VLM: may silently auto-correct misspellings / hallucinate expected words), averaging them
     cancels part of both failure modes and reduces reward variance.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Sequence

import numpy as np

_QUOTE_RES = [
    re.compile(r'"([^"]+)"'),
    re.compile(r"“([^”]+)”"),
    re.compile(r"「([^」]+)」"),
    re.compile(r"『([^』]+)』"),
]


def extract_targets(prompt: str, metadata: Optional[dict] = None) -> List[str]:
    md = metadata or {}
    for key in ("texts", "text", "target_text", "target_texts", "ocr_text"):
        v = md.get(key)
        if v:
            return [v] if isinstance(v, str) else [str(x) for x in v if str(x)]
    spans = []
    for pat in _QUOTE_RES:
        for m in pat.finditer(prompt or ""):
            spans.append((m.start(), m.group(1)))
    spans.sort()
    return [s for _, s in spans if s.strip()]


def normalize(text: str, case_sensitive: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    if not case_sensitive:
        text = text.casefold()
    return "".join(ch for ch in text if ch.isalnum())


def substring_edit_distance(t: str, r: str) -> int:
    """min over substrings s of r of Levenshtein(t, s)   (free start/end in r)."""
    m, n = len(t), len(r)
    if m == 0:
        return 0
    if n == 0:
        return m
    rr = np.array([ord(c) for c in r], dtype=np.int64)
    idx = np.arange(n + 1, dtype=np.int64)
    prev = np.zeros(n + 1, dtype=np.int64)  # D[0][j] = 0  (match may start anywhere)
    for i in range(1, m + 1):
        c = ord(t[i - 1])
        sub = prev[:-1] + (rr != c)
        dele = prev[1:] + 1
        base = np.empty(n + 1, dtype=np.int64)
        base[0] = i
        np.minimum(sub, dele, out=base[1:])
        # insertion chain D[i][j] = min_k<=j base[k] + (j-k)
        prev = np.minimum.accumulate(base - idx) + idx
    return int(prev.min())


def levenshtein(a: str, b: str) -> int:
    try:
        from Levenshtein import distance
        return distance(a, b)
    except ImportError:  # pragma: no cover
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def score_text(targets: Sequence[str], recognized: str, *, case_sensitive: bool = False,
               extra_weight: float = 0.1, extra_cap: float = 0.2, chance_level: float = 0.3) -> Dict:
    ts = [normalize(t, case_sensitive) for t in targets]
    ts = [t for t in ts if t]
    if not ts:
        raise ValueError("no target text (after normalisation)")
    r = normalize(recognized, case_sensitive)
    total = sum(len(t) for t in ts)
    per = []
    for t in ts:
        d = substring_edit_distance(t, r)
        a = max(0.0, 1.0 - d / len(t))
        per.append(max(0.0, (a - chance_level) / (1.0 - chance_level)) if chance_level > 0 else a)
    acc = sum(len(t) * a for t, a in zip(ts, per)) / total
    extra = max(0, len(r) - total)
    pen = min(extra_cap, extra_weight * extra / total)
    return {"score": max(0.0, acc - pen), "acc": acc, "extra_chars": extra, "penalty": pen, "per_target": per}


def flowgrpo_ocr_score(prompt: str, recognized_texts: Sequence[str]) -> float:
    """flow_grpo/ocr.py::OcrScorer formula, for reference/comparison only."""
    target = prompt.split('"')[1]
    rec = "".join(recognized_texts).replace(" ", "").lower()
    target = target.replace(" ", "").lower()
    dist = 0 if target in rec else levenshtein(rec, target)
    dist = min(dist, len(target))
    return 1 - dist / len(target)


def reading_order(polys, texts, scores):
    """Sort OCR boxes top-to-bottom, left-to-right (line grouping by y-centre)."""
    boxes = []
    for p, t, s in zip(polys, texts, scores):
        p = np.asarray(p, dtype=np.float32).reshape(-1, 2)
        y0, y1 = float(p[:, 1].min()), float(p[:, 1].max())
        boxes.append(((y0 + y1) / 2, float(p[:, 0].min()), max(1.0, y1 - y0), t, float(s)))
    if not boxes:
        return []
    boxes.sort(key=lambda b: b[0])
    med_h = float(np.median([b[2] for b in boxes]))
    lines, cur, cur_y = [], [], None
    for b in boxes:
        if cur and abs(b[0] - cur_y) > 0.5 * med_h:
            lines.append(cur)
            cur = []
        cur.append(b)
        cur_y = b[0] if len(cur) == 1 else (cur_y * (len(cur) - 1) + b[0]) / len(cur)
    lines.append(cur)
    return [[(b[3], b[4]) for b in sorted(line, key=lambda b: b[1])] for line in lines]


_NO_TEXT = re.compile(r"^\s*<?\s*no[\s_-]*text\s*>?\s*\.?\s*$", re.I)


def clean_vlm_output(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    if _NO_TEXT.match(text):
        return ""
    return text


if __name__ == "__main__":
    assert substring_edit_distance("hello", "xxhelloxx") == 0
    assert substring_edit_distance("hello", "helo") == 1
    assert substring_edit_distance("hello", "xxhe1loyy") == 1
    assert substring_edit_distance("abc", "") == 3
    assert substring_edit_distance("abc", "xyz") == 3
    assert substring_edit_distance("kitten", "sitting") == 2  # "sittin"
    import random
    for _ in range(300):  # brute-force check vs substring minimum of plain Levenshtein
        a = "".join(random.choice("abc") for _ in range(random.randint(1, 6)))
        b = "".join(random.choice("abc") for _ in range(random.randint(0, 8)))
        brute = min(levenshtein(a, b[i:j]) for i in range(len(b) + 1) for j in range(i, len(b) + 1))
        assert substring_edit_distance(a, b) == brute, (a, b)
    assert extract_targets('A sign "Hello World" and “Café 24”') == ["Hello World", "Café 24"]
    assert extract_targets("x", {"text": "abc"}) == ["abc"]
    print(score_text(["Hello World"], "HELLO WORLD"))
    print(score_text(["Hello World"], "HELLO WORLD HELLO WORLD"))
    print(score_text(["Hello World"], "HELO WORLD"))
    print(score_text(["Hello World"], "some other stuff HELO WORLD"))
    print(score_text(["Hello World"], ""))
    print(score_text(["Take With Food"], "TAKE WITH\nFOOD Rx 12"))
    print("flowgrpo:", flowgrpo_ocr_score('a "Hello World" sign', ["some other stuff", "HELO WORLD"]))
    print("all tests passed")

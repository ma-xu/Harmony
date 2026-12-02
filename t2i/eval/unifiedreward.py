"""UnifiedReward 2.0 (CodeGoat24/UnifiedReward-2.0-qwen3vl-8b, vLLM) of rendered images
-> <images>/scores_unifiedreward.jsonl with two scores per image:

    unifiedreward            mean(Alignment, Coherence, Style) / 5, in [0.2, 1]   (the paper's UniRwd: x 5)
    unifiedreward_alignment  Alignment / 5                                         (the paper's UniRwd-A: x 5)

    envs/eval-vllm/bin/python t2i/eval/unifiedreward.py --images renders/ocr_harmony --prompts test.txt

The prompt is UnifiedReward-2.0's official point-wise prompt for image generation
(UnifiedReward/inference_qwen/UnifiedReward-2.0-inference/point_score_ACS_image_generation.py), which asks for three
scores in [1, 5]. The model sees each image as JPEG q95, like UnifiedReward's own inference client; greedy decoding,
at most 256 new tokens. An answer without the three scores gives NaN (none in our evaluations).
"""
import base64
import io
import os
import re
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, parser, write  # noqa: E402

MODEL = "CodeGoat24/UnifiedReward-2.0-qwen3vl-8b"
REVISION = "4175e6b78d62f639282797d05ccea35d3be823cf"   # the snapshot of the paper's evaluation
PROMPT = (
    "You are presented with a generated image and its associated text caption. "
    "Your task is to analyze the image across multiple dimensions in relation to the caption. Specifically:\n"
    "Provide overall assessments for the image along the following axes (each rated from 1 to 5):\n"
    "- Alignment Score: How well the image matches the caption in terms of content.\n"
    "- Coherence Score: How logically consistent the image is (absence of visual glitches, object distortions, etc.).\n"
    "- Style Score: How aesthetically appealing the image looks, regardless of caption accuracy.\n\n"
    "Output your evaluation using the format below:\n\n"
    "Alignment Score (1-5): X\n"
    "Coherence Score (1-5): Y\n"
    "Style Score (1-5): Z\n\n"
    "Your task is provided as follows:\n"
    "Text Caption: [{prompt}]"
)
_NUM = r"\s*[:：]?\s*\**\s*([0-5](?:\.\d+)?)"
PATTERNS = {k: re.compile(rf"{k.capitalize()} Score(?:\s*\(1-5\))?" + _NUM, re.I)
            for k in ("alignment", "coherence", "style")}


def jpeg_url(path, quality=95):
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def parse(text):
    out = {}
    for k, pat in PATTERNS.items():
        m = pat.search(text or "")
        if not m:
            return None
        out[k] = float(m.group(1))
    return out


def chat(path, text):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": jpeg_url(path)}},
                                         {"type": "text", "text": text}]}]


def llm(model, revision, gpu_mem):
    from vllm import LLM
    return LLM(model=model, revision=revision, max_model_len=8192, max_num_seqs=256, max_num_batched_tokens=16384,
               limit_mm_per_prompt={"image": 1, "video": 0}, enable_prefix_caching=True, trust_remote_code=True,
               gpu_memory_utilization=gpu_mem, seed=0)


def greedy(engine, max_tokens):
    """The served defaults of the model (its generation_config), then greedy and max_tokens, as the vLLM server
    does for a request with temperature 0."""
    sp = engine.get_default_sampling_params()
    sp.temperature, sp.max_tokens = 0.0, max_tokens
    return sp


def main():
    ap = parser(__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--max_tokens", type=int, default=256)
    a = ap.parse_args()
    engine = llm(a.model, a.revision, a.gpu_mem)
    sp = greedy(engine, a.max_tokens)
    for images in a.images:
        items = load(images, a.prompts)
        outs = engine.chat([chat(f, PROMPT.format(prompt=p)) for _, p, f in items], sp, use_tqdm=False)
        rows = []
        for (i, p, _), o in zip(items, outs):
            text = o.outputs[0].text
            s = parse(text)
            nan = float("nan")
            rows.append({"idx": i, "prompt": p,
                         "unifiedreward": nan if s is None else (s["alignment"] + s["coherence"] + s["style"]) / 15,
                         "unifiedreward_alignment": nan if s is None else s["alignment"] / 5, "raw": text})
        write(images, "unifiedreward", rows)


if __name__ == "__main__":
    main()

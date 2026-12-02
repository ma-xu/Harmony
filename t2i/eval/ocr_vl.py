"""OCR-VL, the held-out text-rendering reward: two readers, scored against the quoted text of the prompt and averaged.

    envs/eval-paddle/bin/python t2i/eval/ocr_vl.py paddle --images renders/ocr_harmony --prompts test.txt
    envs/eval-vllm/bin/python   t2i/eval/ocr_vl.py vlm    --images renders/ocr_harmony --prompts test.txt
    python                      t2i/eval/ocr_vl.py fuse   --images renders/ocr_harmony --prompts test.txt

    paddle  PaddleOCR 3.7 with PP-OCRv5 server detection + recognition on the GPU     -> ocr_paddle.jsonl
    vlm     Qwen3-VL-8B-Instruct (vLLM) transcribes all text, blind: it never sees the target -> ocr_vlm.jsonl
    fuse    ocr_metric.score_text for each reader, mean of the two                    -> scores_ocr_vl.jsonl

The two readers fail differently (PaddleOCR misses stylized text; the VLM may silently correct a misspelling), and
the mean cancels part of both. ocr_metric.py has the metric: every quoted span of the prompt is a target, text is
compared after NFKC + casefold with only letters and digits kept, each target takes its best approximate substring
match (with a chance-level correction of 0.3), and a capped penalty is subtracted for extra characters. PaddleOCR
lines below a recognition confidence of 0.3 are dropped. The fuse step needs only numpy (and optionally Levenshtein).
"""
import base64
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, parser, write  # noqa: E402
import ocr_metric as M  # noqa: E402

VLM = "Qwen/Qwen3-VL-8B-Instruct"
VLM_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"   # the snapshot of the paper's evaluation
VLM_PROMPT = (
    "Transcribe all of the text that appears in this image exactly as it is written, character by character. "
    "Keep the original spelling (including any misspellings), capitalization, punctuation and line breaks. "
    "Do not correct mistakes, do not guess characters that are not legible, do not translate, and do not add "
    "any explanation or formatting. If there is no legible text in the image, output exactly: <no text>"
)
REC_SCORE_THRESH = 0.3


def run_paddle(a):
    import numpy as np
    from paddleocr import PaddleOCR
    from PIL import Image
    ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
                    text_detection_model_name="PP-OCRv5_server_det", text_recognition_model_name="PP-OCRv5_server_rec",
                    device="gpu:0")
    for images in a.images:
        items = load(images, a.prompts)
        with open(os.path.join(images, "ocr_paddle.jsonl"), "w") as f:
            for s in range(0, len(items), a.batch_size):
                batch = items[s:s + a.batch_size]
                arrs = [np.ascontiguousarray(np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1]) for _, _, p in batch]
                for (i, _, _), r in zip(batch, ocr.predict(arrs)):   # BGR uint8, as PaddleOCR expects
                    f.write(json.dumps({"idx": i, "texts": list(r["rec_texts"]),
                                        "scores": [float(x) for x in r["rec_scores"]],
                                        "polys": np.asarray(r["rec_polys"]).tolist()}, ensure_ascii=False) + "\n")
        print(f"{images}: PaddleOCR read {len(items)} images", flush=True)


def run_vlm(a):
    from PIL import Image
    from unifiedreward import greedy, llm
    engine = llm(a.model, a.revision, a.gpu_mem)
    sp = greedy(engine, 512)

    def chat(path):
        buf = io.BytesIO()   # the VLM reads JPEG q95 (Qwen3-VL reads pixel-exact synthetic PNGs worse)
        Image.open(path).convert("RGB").save(buf, format="JPEG", quality=95)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": VLM_PROMPT}]}]

    for images in a.images:
        items = load(images, a.prompts)
        outs = engine.chat([chat(p) for _, _, p in items], sp, use_tqdm=False)
        with open(os.path.join(images, "ocr_vlm.jsonl"), "w") as f:
            for (i, _, _), o in zip(items, outs):
                f.write(json.dumps({"idx": i, "text": M.clean_vlm_output(o.outputs[0].text)}, ensure_ascii=False) + "\n")
        print(f"{images}: the VLM read {len(items)} images", flush=True)


def fuse(a):
    for images in a.images:
        items = load(images, a.prompts)
        paddle = {o["idx"]: o for o in map(json.loads, open(os.path.join(images, "ocr_paddle.jsonl")))}
        vlm = {o["idx"]: o for o in map(json.loads, open(os.path.join(images, "ocr_vlm.jsonl")))}
        rows = []
        for i, p, _ in items:
            targets = M.extract_targets(p)
            if not targets or not any(M.normalize(t) for t in targets):
                rows.append({"idx": i, "prompt": p, "ocr_vl": float("nan")})
                continue
            r = paddle[i]
            keep = [(q, t, s) for q, t, s in zip(r["polys"], r["texts"], r["scores"]) if s >= REC_SCORE_THRESH]
            lines = M.reading_order([k[0] for k in keep], [k[1] for k in keep], [k[2] for k in keep])
            ptext = "\n".join(" ".join(t for t, _ in line) for line in lines)
            sp = M.score_text(targets, ptext)["score"]
            sv = M.score_text(targets, vlm[i]["text"])["score"]
            rows.append({"idx": i, "prompt": p, "ocr_vl": 0.5 * (sp + sv), "paddle": sp, "vlm": sv,
                         "paddle_text": ptext, "vlm_text": vlm[i]["text"]})
        write(images, "ocr_vl", rows)


def main():
    ap = parser(__doc__)
    ap.add_argument("step", choices=["paddle", "vlm", "fuse"])
    ap.add_argument("--batch_size", type=int, default=16, help="paddle: images per predict call")
    ap.add_argument("--model", default=VLM)
    ap.add_argument("--revision", default=VLM_REVISION)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    a = ap.parse_args()
    {"paddle": run_paddle, "vlm": run_vlm, "fuse": fuse}[a.step](a)


if __name__ == "__main__":
    main()

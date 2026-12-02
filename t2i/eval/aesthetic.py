"""Aesthetic Predictor V2.5 (SigLIP so400m + MLP head, discus0434/aesthetic-predictor-v2-5) of rendered images
-> <images>/scores_aesthetic.jsonl, on the predictor's 1-10 scale (5.5 and above is very good).

    envs/eval-aesthetic/bin/python t2i/eval/aesthetic.py --images renders/ocr_harmony --prompts test.txt

fp32 with TF32 matmuls. The head is downloaded from the predictor's GitHub release on first use (or --head <.pth>).
"""
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, parser, write  # noqa: E402

ENCODER = "google/siglip-so400m-patch14-384"
ENCODER_REVISION = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"   # the snapshot of the paper's evaluation


def main():
    ap = parser(__doc__)
    ap.add_argument("--head", default=None, help="aesthetic_predictor_v2_5.pth (default: download)")
    ap.add_argument("--batch_size", type=int, default=64)
    a = ap.parse_args()
    from aesthetic_predictor_v2_5 import convert_v2_5_from_siglip
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, processor = convert_v2_5_from_siglip(predictor_name_or_path=a.head, encoder_model_name=ENCODER,
                                                revision=ENCODER_REVISION, low_cpu_mem_usage=True,
                                                trust_remote_code=True)
    model = model.to(torch.float32).to("cuda").eval()
    for images in a.images:
        items = load(images, a.prompts)
        rows = []
        for s in range(0, len(items), a.batch_size):
            batch = items[s:s + a.batch_size]
            pv = torch.stack([processor(images=Image.open(f).convert("RGB"), return_tensors="pt").pixel_values[0]
                              for _, _, f in batch]).to("cuda", dtype=torch.float32)
            with torch.inference_mode():
                v = model(pv).logits.squeeze(-1).float().cpu().tolist()
            rows += [{"idx": i, "prompt": p, "aesthetic": float(x)} for (i, p, _), x in zip(batch, v)]
        write(images, "aesthetic", rows)


if __name__ == "__main__":
    main()

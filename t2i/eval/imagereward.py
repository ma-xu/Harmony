"""ImageReward v1.0 (THUDM, the `image-reward` package) of rendered images -> <images>/scores_imagereward.jsonl.

    envs/eval-imagereward/bin/python t2i/eval/imagereward.py --images renders/ocr_harmony --prompts test.txt

The score is ImageReward's inference_rank score per image, computed as one batched BLIP forward (the per-sample
math is the same: text padded to 35 tokens, the text encoder's CLS feature -> MLP -> (r - mean) / std), fp32 with
TF32 matmuls as in the training code. Weights are downloaded from THUDM/ImageReward on first use.
"""
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, parser, write  # noqa: E402


def main():
    ap = parser(__doc__)
    ap.add_argument("--download_root", default=os.environ.get("IMAGEREWARD_ROOT"),
                    help="where ImageReward.pt is kept (default $IMAGEREWARD_ROOT, else ~/.cache/ImageReward)")
    ap.add_argument("--batch_size", type=int, default=64)
    a = ap.parse_args()
    import ImageReward as RM
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    m = RM.load("ImageReward-v1.0", device="cuda", download_root=a.download_root).eval().to(dtype=torch.float32)
    m.requires_grad_(False)
    for images in a.images:
        items = load(images, a.prompts)
        rows = []
        for s in range(0, len(items), a.batch_size):
            batch = items[s:s + a.batch_size]
            with torch.no_grad():
                text = m.blip.tokenizer([p for _, p, _ in batch], padding="max_length", truncation=True,
                                        max_length=35, return_tensors="pt").to("cuda")
                x = torch.stack([m.preprocess(Image.open(f).convert("RGB")) for _, _, f in batch]).to("cuda")
                emb = m.blip.visual_encoder(x)
                att = torch.ones(emb.size()[:-1], dtype=torch.long, device="cuda")
                out = m.blip.text_encoder(text.input_ids, attention_mask=text.attention_mask,
                                          encoder_hidden_states=emb, encoder_attention_mask=att, return_dict=True)
                r = ((m.mlp(out.last_hidden_state[:, 0, :].float()) - m.mean) / m.std).squeeze(-1).cpu().tolist()
            rows += [{"idx": i, "prompt": p, "imagereward": float(v)} for (i, p, _), v in zip(batch, r)]
        write(images, "imagereward", rows)


if __name__ == "__main__":
    main()

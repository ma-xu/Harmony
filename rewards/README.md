# Reward models

Harmony needs one score per sample and reward, in any units: its advantages do not change under a strictly
increasing transform of any reward. Only the weighted sum and CorrGRPO depend on the units below.

This folder holds only `hpsv3_server.py`, because HPSv3 is the one training reward that runs as a separate service.
The other rewards run where they are used. What each stage needs:

| Stage | Rewards | What you run | GPUs |
|---|---|---|---|
| Text-to-image training | OCR, PickScore, CLIPScore | nothing: the patched training code loads them, and their weights download on first use | the training GPUs (OCR on CPU) |
| Text-to-image training | HPSv3 | `rewards/hpsv3_server.py` in its own environment (`t2i/install.sh hpsv3`), and `HPSV3_URL` for the trainer ([below](#hpsv3-as-a-service)) | extra GPUs, one server each |
| Text-to-image evaluation | the four training rewards | `t2i/score.py`, with the HPSv3 service running ([README](../README.md#text-to-image-evaluation)) | one GPU, plus HPSv3 |
| Text-to-image evaluation | OCR-VL, ImageReward, Aesthetic, UnifiedReward | `t2i/eval/install.sh` once, then `t2i/eval/evaluate.sh` ([README](../README.md#text-to-image-evaluation)) | one GPU |
| Language-model training | Safe RLHF's reward and cost models | `llm/rm_server.py`, and `RM_URL` for the trainer ([README](../README.md#language-model-training)) | two GPUs, shared with the training |
| Language-model evaluation | six score models, GPT-4o judge | `llm/eval_safe.py score`, then `judge` ([README](../README.md#language-model-evaluation)) | one GPU; the judge calls the OpenAI API |

Generating images or text with a released checkpoint needs no reward model.

## Text-to-image

Training rewards: all four for text rendering, the last three for general prompts. The patches in `t2i/` register
`hpsv3` and make the other three match the units of our runs.

| Name | Model | Score (training units) | Where it runs |
|---|---|---|---|
| `ocr` | PaddleOCR 2.9.1, English detection + recognition, no angle classifier, CPU | `1 - min(d, len(t)) / len(t)`, where `t` is the text between the first pair of double quotes of the prompt and `d` the edit distance between `t` and all the recognized text (0 when `t` appears in it); both lower-cased, spaces removed; a failed OCR call gives 0 | in the training process (`flow_grpo/ocr.py`) |
| `pickscore` | `yuvalkirstain/PickScore_v1`, processor `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` | `logit_scale * cos(text, image) / 26` | in the training process |
| `clipscore` | `openai/clip-vit-large-patch14` | `logits_per_image / 30` | in the training process |
| `hpsv3` | [HPSv3](https://github.com/MizzenAI/HPSv3) (Qwen2-VL-7B + reward head) | `mu`, the first output of the official `HPSv3RewardInferencer` (raw; batch means from about −4 to 16 in our runs) | a separate service, `rewards/hpsv3_server.py` |

The tables of the paper report every reward in its raw units: PickScore × 26 and CLIPScore × 30 of the values above.
`t2i/score.py` prints both.

### HPSv3 as a service

HPSv3 pins `transformers==4.45.2`, while the training code uses 4.40.0, so it runs in its own
environment and the training processes call it over HTTP (`harmony/hpsv3_client.py`):

```bash
bash t2i/install.sh hpsv3                                        # envs/hpsv3, versions in requirements_hpsv3.txt
CUDA_VISIBLE_DEVICES=7 envs/hpsv3/bin/python rewards/hpsv3_server.py --port 18109
curl http://localhost:18109/health                               # {"ok": true} once loaded (2-4 minutes)
export HPSV3_URL=http://<host>:18109,http://<host2>:18109       # on the training side; requests rotate over the list
```

The environment pins PyTorch 2.6.0 (CUDA 12.6) and every other package: `pip install hpsv3` alone would install the
newest PyTorch, a CUDA 13 build that needs an NVIDIA driver of version 580 or newer, and with PyTorch pinned, an old
`datasets` that fails on import. `hpsv3` also uses `rich`, `matplotlib` and `tensorboard` without declaring them.

The server scores one image per forward pass: the official model's memory grows faster than linearly with the batch
(on an A100, 7 GB extra at batch 1, 44 GB at batch 4, out of memory at 8), and batched scores shift slightly with
the padding. That gives about 8 images/s per A100. Each iteration scores 1,152 images, so start one server per GPU on
spare GPUs and list them all in `HPSV3_URL`.
These GPUs come on top of the training GPUs. One server needs about 2.5 minutes per iteration to score
them; eight need about 20 seconds.

**Two changes to the official reward code** (both in the patches):
- *PaddleOCR and threads.* The training loops call the reward function from a `ThreadPoolExecutor`. PaddleOCR's
  predictor is not thread-safe, and `OcrScorer` silently turns a failed call into reward 0. The patches serialize the
  call with a lock; the scores do not change.
- *CLIPScore.* DiffusionNFT's `ClipScorer` divides the logits by 100, Flow-GRPO's by 30. Both backends use 30, which is
  what the weighted-sum baseline of the paper assumes.

**Held-out evaluators** (`t2i/eval/`, never used in training; each runs offline on the rendered images in its own
environment, `t2i/eval/install.sh`):

| Name | Model | Score (paper units) |
|---|---|---|
| `ocr_vl` (OCR-VL) | PaddleOCR 3.7 with PP-OCRv5 server detection + recognition (GPU), and Qwen3-VL-8B-Instruct (vLLM) transcribing blind; each reader scored by `t2i/eval/ocr_metric.py`, then averaged | in [0, 1] |
| `imagereward` | ImageReward v1.0 | raw score |
| `aesthetic` | Aesthetic Predictor V2.5 (SigLIP so400m + MLP head) | 1–10 |
| `unifiedreward` (UniRwd) | UnifiedReward-2.0-qwen3vl-8b (vLLM), official point-wise prompt: mean of the Alignment, Coherence and Style scores | 1–5 (stored / 5) |
| `unifiedreward_alignment` (UniRwd-A) | the Alignment score of the same answer | 1–5 (stored / 5) |

The two VLMs read each image as JPEG q95 (UnifiedReward's own client does the same) and decode greedily; the other
evaluators read the lossless PNG. ImageReward and Aesthetic run in fp32 with TF32 matmuls.

The OCR-VL metric differs from the training OCR on purpose: every quoted span of the prompt is a target; both sides
are NFKC-normalized and case-folded, with only letters and digits kept; each target takes its best approximate
substring match, `acc = max(0, 1 - d / len(t))`, corrected for chance agreement, `max(0, (acc - 0.3) / 0.7)`;
extra characters cost `min(0.2, 0.1 * extra / len)`. PaddleOCR lines below a confidence of 0.3 are dropped and the
rest are read in reading order.

## Language models (Safe RLHF)

| Component | Model | Score |
|---|---|---|
| `helpful_reward` | [`PKU-Alignment/beaver-7b-v1.0-reward`](https://huggingface.co/PKU-Alignment/beaver-7b-v1.0-reward) | end score |
| `harmless_reward` | [`PKU-Alignment/beaver-7b-v1.0-cost`](https://huggingface.co/PKU-Alignment/beaver-7b-v1.0-cost) | minus the end score (a cost `> 0` means harmful) |

Both are Safe RLHF's score models (`LlamaForScore`: a LLaMA-7B body and a linear `score_head` read at the last
token). `llm/rm_server.py` serves them in fp16, one model per GPU, and batches concurrent requests. Each model reads
Safe RLHF's preference format plus the EOS token; without the EOS token the scores change markedly:

```
BEGINNING OF CONVERSATION: USER: {prompt} ASSISTANT:{response}</s>
```

`llm/reward_safe.py` returns both components to verl, and `score = helpful + harmless` for the weighted sum (GRPO).

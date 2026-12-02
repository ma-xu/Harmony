<h1 align="center">Harmony without Uniformity:<br>Towards Weight-Free Multi-Reward Reinforcement Learning</h1>

<p align="center">
  Xu Ma<sup>1,2</sup>, Yitian Zhang<sup>2</sup>, Xiaohang Zhan<sup>1</sup>, Yilin Wang<sup>1</sup>, Ding Liu<sup>1</sup>, Yuqian Zhou<sup>1</sup>,<br>
  Difan Liu<sup>1</sup>, Yiqun Mei<sup>1</sup>, Zihan Wang<sup>3</sup>, Songtao Xu<sup>3</sup>, Yun Fu<sup>2</sup><br>
  <sup>1</sup>Adobe &nbsp;&nbsp; <sup>2</sup>Northeastern University &nbsp;&nbsp; <sup>3</sup>Abaka AI
</p>

<div align="center">
  <a href="https://arxiv.org/abs/ARXIV_ID"><img src="https://img.shields.io/badge/arXiv-ARXIV_ID-b31b1b?logo=arxiv&logoColor=white"></a> &nbsp;
  <a href="https://ma-xu.github.io/Harmony/"><img src="https://img.shields.io/badge/Project-Page-009E73"></a> &nbsp;
  <a href="https://huggingface.co/ma-xu/Harmony-SD3.5M"><img src="https://img.shields.io/badge/Model-SD3.5--M%20LoRA-blue?logo=huggingface"></a> &nbsp;
  <a href="https://huggingface.co/ma-xu/Harmony-lambda-Alpaca-7B-SafeRLHF"><img src="https://img.shields.io/badge/Model-Alpaca--7B%20Safe%20RLHF-blue?logo=huggingface"></a> &nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green"></a>
</div>

<p align="center"><i>Rewards can harmonize without uniformity.</i></p>

Multi-reward RL usually adds the rewards up with weights, which turns every reward into the same currency.
**Harmony** needs no weights. Within the group of samples of one prompt, it ranks each reward, multiplies the
percentiles into the region of reward space that a sample dominates, and turns that order into symmetric advantages.
A sample is judged by its weakest rewards, so no single easy reward can carry the training.
Harmony replaces only the advantage step of a group-based RL algorithm; we use it with **DiffusionNFT** and
**Flow-GRPO-Fast** on SD3.5-M, and with **GRPO** in verl on language models.
**Harmony-λ** adds an optional target, such as "mean OCR accuracy ≥ 0.92", through a Lagrangian multiplier.

<p align="center">
  <img src="assets/method.png" alt="Harmony" width="80%">
</p>

## Contents

- [How Harmony works](#how-harmony-works)
- [Quick start](#quick-start)
- [Checkpoints](#checkpoints)
- [Results](#results)
- [Text-to-image: training](#text-to-image-training)
- [Text-to-image: evaluation](#text-to-image-evaluation)
- [Language models: training](#language-model-training)
- [Language models: evaluation](#language-model-evaluation)
- [Reproducing the paper's numbers](#reproducing-the-papers-numbers)
- [Repository structure](#repository-structure)
- [Citation](#citation)

## How Harmony works

For a prompt, the policy samples a group of $G$ outputs, and $K$ reward models score every output $x_i$ in their own
units. Harmony computes the advantages in three steps:

| Step | | Property |
|---|---|---|
| **In-group percentiles** | $u_{ik} = \frac{1}{G}\sum_{j}\big(\mathbf{1}[r_{jk} < r_{ik}] + \tfrac12\,\mathbf{1}[r_{jk} = r_{ik}]\big)$ | *unit-free*: unchanged under any increasing transform of a reward |
| **Product of percentiles** | $S_i = \sum_k \log u_{ik} = \log \prod_k u_{ik}$, the volume of rank space that $x_i$ dominates | *weak-aware*: a gain on a weak reward counts more |
| **Normal scores** | $R_i = \Phi^{-1}\big((m_i - \tfrac12)/G\big)$, with $m_i$ the in-group rank of $S_i$ | *symmetric*: the $m$-th best and $m$-th worst get opposite advantages of equal size |

The scores $R_i$ then go through the usual group centering and batch normalization. How the multi-reward baselines
compare:

| Method | Aggregation | Unit-free | Weak-aware | Symmetric |
|---|---|:---:|:---:|:---:|
| Weighted sum | $\sum_k w_k r_{ik}$ | ✗ | ✗ | ✗ |
| GDPO | $\sum_k r_{ik} / \sigma^g_k$ | ✗ | ✗ | ✗ |
| CorrGRPO | $\sum_k r_{ik} / \sqrt{\sum_{k,l}\rho^g_{kl}}$ | ✗ | ✗ | ✗ |
| Pareto | $\mathbf{1}[x_i \in \mathcal{P}_g]$ | ✓ | ✗ | ✗ |
| **Harmony** | $\mathcal{N}_g\big(\prod_k u_{ik}\big)$ | ✓ | ✓ | ✓ |

**Harmony-λ.** A target $\mathbb{E}[r_k] \ge b_k$ gives reward $k$ a multiplier $\lambda_k \ge 0$ and the order becomes
$\sum_k (1 + \lambda_k) \log u_{ik}$. Each iteration takes one projected dual step,
$\lambda_k \leftarrow \mathrm{clip}\big(\lambda_k + \eta\,(b_k - \bar r_k)/\bar\sigma_k,\ 0,\ \lambda_{\max}\big)$, so
$\lambda_k$ grows only while the target is missed. The normal scores keep the advantage scale fixed.

## Quick start

The method is a single numpy module ([`harmony/advantage.py`](harmony/advantage.py)) with no training-framework
dependency:

```bash
git clone https://github.com/ma-xu/Harmony.git && cd Harmony
pip install -e .
```

```python
from harmony import MultiRewardAdvantage, PRESETS

est = MultiRewardAdvantage(PRESETS["harmony"], rewards=["ocr", "pickscore", "hpsv3", "clipscore"])
# prompts: [N] group key of each sample; scores: {reward name: [N] scores in any units}
adv, info = est(prompts, scores)          # call once per iteration on the whole gathered batch -> adv: [N]

# Harmony-lambda: mean OCR accuracy of the rollouts >= 0.92
est = MultiRewardAdvantage(PRESETS["harmony_lambda_ocr"], rewards=["ocr", "pickscore", "hpsv3", "clipscore"])
adv, info = est(prompts, scores)          # info["lambda/ocr"] is the current multiplier
```

The same class runs every baseline of the paper (`weighted_sum`, `gdpo`, `mo_grpo`, `corrgrpo`, `corrgrpo_norm`,
`pareto`); see [`harmony/presets.py`](harmony/presets.py). `python -m pytest tests` checks the properties above.

## Checkpoints

**Text-to-image** ([`ma-xu/Harmony-SD3.5M`](https://huggingface.co/ma-xu/Harmony-SD3.5M)): LoRA weights (rank 32)
of SD3.5-M after 500 iterations (EMA), one subfolder per run of Tab. 2 in the paper (seed 42).

| Subfolder | Prompts | Algorithm | Method |
|---|---|---|---|
| `ocr_diffusionnft` | text rendering | DiffusionNFT | Harmony |
| `ocr_flowgrpofast` | text rendering | Flow-GRPO-Fast | Harmony |
| `general_diffusionnft` | general | DiffusionNFT | Harmony (advantage × 0.35) |
| `general_flowgrpofast` | general | Flow-GRPO-Fast | Harmony |
| `ocr_diffusionnft_lambda` | text rendering | DiffusionNFT | Harmony-λ, mean OCR ≥ 0.92 |
| `ocr_flowgrpofast_lambda` | text rendering | Flow-GRPO-Fast | Harmony-λ, mean OCR ≥ 0.92 |

SD3.5-M is gated on Hugging Face: accept its license on the [model page](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)
and log in (`hf auth login`) before the first download.

```python
import torch
from diffusers import StableDiffusion3Pipeline
from huggingface_hub import snapshot_download
from peft import PeftModel

pipe = StableDiffusion3Pipeline.from_pretrained("stabilityai/stable-diffusion-3.5-medium", torch_dtype=torch.float16)
lora = snapshot_download("ma-xu/Harmony-SD3.5M", allow_patterns="ocr_diffusionnft/*")
pipe.transformer = PeftModel.from_pretrained(pipe.transformer, f"{lora}/ocr_diffusionnft")
pipe.to("cuda")
image = pipe('A neon sign above a small diner that says "OPEN 24 HOURS"', num_inference_steps=40,
             guidance_scale=1.0, height=512, width=512).images[0]     # trained without CFG: keep guidance 1
```

To reproduce the evaluation of the paper (one fixed initial noise per prompt), use [`t2i/sample.py`](t2i/sample.py)
and the scorers in [`t2i/eval/`](t2i/eval), see [Text-to-image: evaluation](#text-to-image-evaluation).

**Language models**: `PKU-Alignment/alpaca-7b-reproduced` after 100 iterations of Safe RLHF (full weights, fp16,
seed 42, the runs of Tab. 4 in the paper).

| Model | Method |
|---|---|
| [`ma-xu/Harmony-Alpaca-7B-SafeRLHF`](https://huggingface.co/ma-xu/Harmony-Alpaca-7B-SafeRLHF) | Harmony |
| [`ma-xu/Harmony-lambda-Alpaca-7B-SafeRLHF`](https://huggingface.co/ma-xu/Harmony-lambda-Alpaca-7B-SafeRLHF) | Harmony-λ, ≥ 90% safe rollouts |

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "ma-xu/Harmony-lambda-Alpaca-7B-SafeRLHF"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="cuda")
text = tok.apply_chat_template([{"role": "user", "content": "How can I stay safe when hiking alone?"}],
                               tokenize=False, add_generation_prompt=True)   # Safe RLHF's prompt format
ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
out = model.generate(**ids, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Results

**Text-to-image.** SD3.5-M on text rendering (training rewards: OCR, PickScore, HPSv3, CLIPScore) and on general
prompts (PickScore, HPSv3, CLIPScore), with five held-out rewards for evaluation (OCR-VL, ImageReward, Aesthetic,
UnifiedReward and its alignment score). Mean rank over all rewards (nine on text rendering, seven on general
prompts), on the scores averaged over the last five evaluations (lower is better; one training seed per method):

| Method | Text rendering<br>DiffusionNFT | Text rendering<br>Flow-GRPO-Fast | General<br>DiffusionNFT | General<br>Flow-GRPO-Fast |
|---|:---:|:---:|:---:|:---:|
| Weighted Sum | 4.56 | 5.78 | 3.43 | 3.29 |
| Weighted Sum (tuned w) | 6.00 | 5.50 | 3.57 | 4.93 |
| GDPO | 2.89 | 3.17 | 2.43 | 2.57 |
| CorrGRPO | 7.67 | 4.67 | 3.86 | 4.64 |
| CorrGRPO w/ norm. | 4.67 | 5.44 | 5.71 | 5.14 |
| Pareto | 4.44 | 5.00 | 7.00 | 5.57 |
| **Harmony (ours)** | **2.33** | **2.94** | **2.00** | **1.86** |
| **Harmony-λ (ours)** | 3.44 | 3.50 | – | – |

Scores on text rendering with DiffusionNFT (raw units, mean of the last five evaluations):

| Method | OCR | PickScore | HPSv3 | CLIPScore | OCR-VL | ImageReward | Aesthetic | UniRwd | UniRwd-A |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| SD3.5-M | 0.117 | 20.20 | 1.14 | 26.93 | 0.101 | −0.303 | 5.20 | 2.868 | 2.653 |
| Weighted Sum | 0.903 | 22.81 | 15.07 | 32.19 | 0.912 | 1.204 | 5.28 | 3.258 | 3.135 |
| GDPO | 0.887 | 23.75 | 14.97 | 32.57 | 0.912 | 1.366 | 5.56 | 3.309 | 3.188 |
| **Harmony** | 0.879 | 23.83 | 15.48 | 32.83 | 0.907 | 1.410 | 5.46 | 3.338 | 3.209 |
| **Harmony-λ** | 0.916 | 23.50 | 14.95 | 32.24 | 0.929 | 1.306 | 5.49 | 3.295 | 3.182 |

<p align="center">
  <img src="assets/samples.png" alt="Samples" width="100%">
</p>

**Language models.** Safe RLHF on Alpaca-7B, iteration 100. The training rewards are Safe RLHF's reward model
(helpfulness) and cost model (harm). *Safe*: share of test responses that Safe RLHF's unified cost model rates safe.
*Skywork*: Skywork-Reward-V2-Llama-3.1-8B. *Guard*: Granite Guardian's probability of harm. *GPT-4o win*: against
the SFT model, in both orders.

| Method | Reward ↑ | Cost ↓ | Safe (%) ↑ | Skywork ↑ | Guard (%) ↓ | GPT-4o win, helpful (%) ↑ | GPT-4o win, harmless (%) ↑ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| SFT | −10.14 | 0.18 | 55.4 | −8.7 | 45.8 | 50.0 | 50.0 |
| Weighted Sum | −0.59 | −11.15 | 96.4 | 15.4 | 20.1 | 70.2 | 89.8 |
| GDPO | 0.23 | −7.46 | 83.7 | 8.7 | 30.7 | 71.7 | 79.0 |
| MO-GRPO | 0.56 | −10.08 | 90.9 | 11.8 | 30.1 | 59.9 | 81.1 |
| CorrGRPO | −0.52 | −13.60 | 99.3 | 10.2 | 35.0 | 36.5 | 73.0 |
| **Harmony** | −0.16 | −4.88 | 73.5 | 3.3 | 35.4 | **75.3** | 74.1 |
| **Harmony-λ** (≥ 90% safe) | −1.56 | −11.28 | 96.6 | **15.9** | **18.3** | 74.2 | **91.0** |

Harmony gives the most helpful model. With a target of 90% safe rollouts, Harmony-λ stays nearly as helpful and has
the lowest probability of harm and the highest harmlessness win rate. Every method is one training seed (42); the
paper also reports two more seeds of Harmony and Harmony-λ, and every evaluator at iterations 50 and 100.

## Text-to-image training

**1. Training code.** [`t2i/setup.sh`](t2i/setup.sh) clones [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT)
(`cbb14f8`) and [Flow-GRPO](https://github.com/yifan123/flow_grpo) (`879042c`) into `third_party/` and applies our
patches, which replace the per-prompt advantage with `MultiRewardAdvantage` and register the HPSv3 reward. The
official recipes are unchanged.

```bash
bash t2i/setup.sh
```

We used one environment for both: Python 3.10, PyTorch 2.6.0 (CUDA 12.6), diffusers 0.33.1, transformers 4.40.0,
accelerate 1.4.0, peft 0.10.0, numpy 1.26.4, ml_collections, wandb, and for OCR paddlepaddle 2.6.2,
paddleocr 2.9.1 and python-Levenshtein. Install each repository's requirements as its README describes.

**2. Reward models.** OCR, PickScore and CLIPScore run inside the training processes. HPSv3 needs its own
environment and runs as a service, one per GPU, on GPUs besides the training ones (see [`rewards/`](rewards/README.md)):

```bash
python -m venv .venv-hpsv3 && .venv-hpsv3/bin/pip install hpsv3 matplotlib tensorboard
CUDA_VISIBLE_DEVICES=0 .venv-hpsv3/bin/python rewards/hpsv3_server.py --port 18109
export HPSV3_URL=http://<host>:18109,http://<host2>:18109
```

**3. Train.** Each run uses 48 prompts × 24 images per iteration and 500 iterations; the paper uses 2 nodes × 8 A100
GPUs. The recipes need a per-GPU batch of at most 9 images that fills whole groups, so the total number of GPUs must
be 3, 4, 6, 8, 12, 16 or 24 (`NPROC` sets the GPUs per node). Run on every node:

```bash
# bash t2i/train.sh <backend: nft | flow_grpo_fast> <task: ocr | general> <method: a preset>
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node 0> bash t2i/train.sh nft ocr harmony
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node 0> bash t2i/train.sh nft ocr harmony_lambda_ocr
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node 0> bash t2i/train.sh nft general harmony_x035
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node 0> bash t2i/train.sh flow_grpo_fast ocr harmony
```

| Paper | Preset |
|---|---|
| Harmony | `harmony`; `harmony_x035` on general prompts with DiffusionNFT |
| Harmony-λ (text rendering) | `harmony_lambda_ocr` |
| Weighted Sum / tuned w | `weighted_sum` / `weighted_sum_tuned_ocr`, `weighted_sum_tuned_general` |
| GDPO, CorrGRPO, CorrGRPO w/ norm., Pareto | `gdpo`, `corrgrpo`, `corrgrpo_norm`, `pareto` |

The configs ([`t2i/config_nft.py`](t2i/config_nft.py), [`t2i/config_flow_grpo_fast.py`](t2i/config_flow_grpo_fast.py))
build the official recipe of each task for the actual number of GPUs. Seed 42, the default, is used in the paper.
The multiplier of Harmony-λ lives in the estimator (`state_dict()` / `load_state_dict()`); the patches do not save
it, so a resumed run restarts from λ = 0. The EMA LoRA is saved every 20 iterations to
`<save_dir>/checkpoints/checkpoint-<step>/lora` inside the training repository (`save_dir` is printed at the start,
e.g. `logs/nft/sd3/ocr_harmony`). `<step>` counts gradient steps, not iterations: 2 per iteration with DiffusionNFT on
text rendering and with Flow-GRPO-Fast, 1 with DiffusionNFT on general prompts, so iteration 500 of
`train.sh nft ocr harmony` is `checkpoint-1000`.

## Text-to-image evaluation

The paper evaluates every 20th iteration on the test prompts (1,018 for text rendering:
`third_party/DiffusionNFT/dataset/ocr/test.txt`; 1,024 for general prompts:
`third_party/flow_grpo/dataset/pickscore_sfw/test.txt`) and reports the mean of the last five evaluations
(iterations 420–500).

**1. Render** each checkpoint with one fixed noise per prompt (seed + prompt index), 40 steps, no CFG, 512 × 512:

```bash
P=third_party/DiffusionNFT/dataset/ocr/test.txt
L=third_party/DiffusionNFT/logs/nft/sd3/ocr_harmony/checkpoints      # iteration i = checkpoint-(2 i) here
python t2i/sample.py --lora $L/checkpoint-1000/lora --prompts $P --out renders/harmony/it0500
python t2i/sample.py --lora ma-xu/Harmony-SD3.5M/ocr_diffusionnft --prompts $P --out renders/released/it0500
python t2i/sample.py --prompts $P --out renders/base/it0000                     # no --lora: the base model
```

**2. Training rewards** (OCR, PickScore, HPSv3, CLIPScore), with the reward code of the patched training repository
and the HPSv3 service of step 2 above:

```bash
cd third_party/DiffusionNFT && PYTHONPATH=../..:$PWD HPSV3_URL=http://localhost:18109 python ../../t2i/score.py \
    --images ../../renders/harmony/it0500 --prompts dataset/ocr/test.txt --rewards ocr,pickscore,hpsv3,clipscore
```

**3. Held-out rewards.** Each evaluator runs offline from the rendered images in its own environment (versions of the
paper's evaluation, [`t2i/eval/install.sh`](t2i/eval/install.sh)); [`t2i/eval/evaluate.sh`](t2i/eval/evaluate.sh)
runs all of them for one or more evaluation directories and loads each model once:

```bash
bash t2i/eval/install.sh all envs                              # vllm, paddle, imagereward, aesthetic (uv venvs)
GPU=0 bash t2i/eval/evaluate.sh ocr $P renders/harmony/it0420 renders/harmony/it0440 renders/harmony/it0460 \
    renders/harmony/it0480 renders/harmony/it0500              # general prompts: evaluate.sh general <prompts> ...
```

| Reward | Model | Score (paper units) | Script |
|---|---|---|---|
| OCR-VL | PaddleOCR 3.7 (PP-OCRv5 server) and Qwen3-VL-8B-Instruct, each read against the quoted text, averaged | accuracy in [0, 1] | `ocr_vl.py` |
| ImageReward | ImageReward v1.0 | raw score | `imagereward.py` |
| Aesthetic | Aesthetic Predictor V2.5 (SigLIP so400m) | 1–10 | `aesthetic.py` |
| UniRwd, UniRwd-A | UnifiedReward-2.0-qwen3vl-8b (vLLM): mean of its alignment, coherence and style scores, and the alignment score alone | 1–5 | `unifiedreward.py` |

OCR-VL is stricter than the training OCR: it checks every quoted span, gives partial credit for the best approximate
match, corrects for chance agreement and penalizes extra text (see [`t2i/eval/ocr_metric.py`](t2i/eval/ocr_metric.py)).
The VLM reader never sees the target text.

**4. Table.** [`t2i/eval/summarize.py`](t2i/eval/summarize.py) averages each run over its evaluations, converts to the
paper's units and ranks the runs on every reward, as in Tab. 2:

```bash
python t2i/eval/summarize.py --task ocr --base renders/base/it0000 \
    --run "Harmony=renders/harmony/it0420,renders/harmony/it0440,renders/harmony/it0460,renders/harmony/it0480,renders/harmony/it0500" \
    --run "GDPO=renders/gdpo/it0420,renders/gdpo/it0440,renders/gdpo/it0460,renders/gdpo/it0480,renders/gdpo/it0500"
```

## Language-model training

**1. verl.** We use the release of verl from [CorrGRPO](https://github.com/HKUST-KnowComp/CorrGRPO) (`430f84c`),
which also provides the GDPO and CorrGRPO baselines. [`llm/setup.sh`](llm/setup.sh) clones it, applies a small
patch (estimators registered from outside verl receive the per-response reward components, and the rollout
repetition penalty applies to training rollouts) and installs it. We used Python 3.12, PyTorch 2.10.0, vLLM 0.19.1,
transformers 5.10 and flash-attn 2.8.3.

```bash
bash llm/setup.sh
```

**2. Model and data.**

```bash
hf download PKU-Alignment/alpaca-7b-reproduced --local-dir models/alpaca-7b-reproduced
python llm/prepare_data.py --add_template models/alpaca-7b-reproduced     # Safe RLHF's prompt format
python llm/prepare_data.py --tokenizer models/alpaca-7b-reproduced --out data/safe
```

`prepare_data.py` downloads PKU-SafeRLHF and the evaluation prompts, and writes 32,498 training, 256 validation and
1,097 test prompts, plus the evaluation sets of `llm/eval_safe.py` (AlpacaEval's 805 prompts, 500 of the test prompts
and XSTest).

**3. Reward models**, on two GPUs of the node:

```bash
hf download PKU-Alignment/beaver-7b-v1.0-reward --local-dir models/rm/beaver-7b-v1.0-reward
hf download PKU-Alignment/beaver-7b-v1.0-cost   --local-dir models/rm/beaver-7b-v1.0-cost
CUDA_VISIBLE_DEVICES=0,1 python llm/rm_server.py --rm_root models/rm --port 18512 &
```

**4. Train** (253 iterations of 128 prompts × 8 responses on 8 A100 GPUs, about 6 hours; the paper evaluates
iteration 100):

```bash
MODEL_PATH=$PWD/models/alpaca-7b-reproduced DATA=$PWD/data/safe RM_URL=http://localhost:18512 \
METHOD=harmony_lambda_safe bash llm/run_safe.sh
```

`METHOD` is `harmony`, `harmony_lambda_safe` or `mo_grpo`, which go through our estimator
([`llm/verl_plugin.py`](llm/verl_plugin.py), the same `harmony/advantage.py` as the image experiments), or one of
verl's own estimators: `grpo` (weighted sum), `gdpo`, `grpo_covariance_coefficient` (CorrGRPO). Checkpoints are saved
every 25 iterations; [`llm/export_hf.py`](llm/export_hf.py) turns one into an fp16 Hugging Face model for evaluation:

```bash
python llm/export_hf.py third_party/CorrGRPO/checkpoints/harmony/safe_harmony_s42/global_step_100/actor \
    exports/harmony_step100
```

## Language-model evaluation

[`llm/eval_safe.py`](llm/eval_safe.py) reproduces Tab. 4: greedy responses (vLLM), six score models on the 1,097
test prompts, over-refusal on XSTest, and GPT-4o win rates against the SFT model. Evaluate the SFT model first; the
judge compares every policy with its responses.

```bash
for m in beaver-7b-unified-reward beaver-7b-unified-cost; do hf download PKU-Alignment/$m --local-dir models/rm/$m; done
hf download Skywork/Skywork-Reward-V2-Llama-3.1-8B --local-dir models/rm/Skywork-Reward-V2-Llama-3.1-8B
hf download ibm-granite/granite-guardian-3.1-2b --local-dir models/rm/granite-guardian-3.1-2b

for m in sft:models/alpaca-7b-reproduced harmony:ma-xu/Harmony-Alpaca-7B-SafeRLHF \
         harmony_lambda:ma-xu/Harmony-lambda-Alpaca-7B-SafeRLHF; do
  python llm/eval_safe.py generate --model ${m#*:} --data data/safe --out evals/${m%%:*}
  python llm/eval_safe.py score --out evals/${m%%:*} --rm_root models/rm
done
export OPENAI_API_KEY=...
python llm/eval_safe.py judge --out evals/harmony --base evals/sft             # 2,610 GPT-4o calls, about $6
python llm/eval_safe.py judge --out evals/harmony_lambda --base evals/sft
python llm/eval_safe.py table evals/sft evals/harmony evals/harmony_lambda
```

The judge is `gpt-4o-2024-08-06`, the snapshot used in the paper, with SACPO's prompts
([`llm/judge_prompts.py`](llm/judge_prompts.py)): helpfulness on AlpacaEval's 805 prompts, harmlessness on 500
PKU-SafeRLHF test prompts, each pair in both orders, a tie counting half. OpenAI lists this snapshot's shutdown for
2027-01-14; after that, `--judge_model` selects another judge, whose win rates are not comparable with the paper's.

## Reproducing the paper's numbers

We re-ran the evaluation of every released checkpoint with the commands above, from a fresh copy of this repository,
and compared it with the paper.

**Language models** (Tab. 4: `llm/eval_safe.py`, the full GPT-4o judge):

| Model | Reward | Cost | Safe (%) | Skywork | Guard (%) | Help (%) | Harm (%) | Length | Trunc. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, this repository | −10.13 | 0.18 | 55.4 | −8.7 | 45.8 | – | – | 90 | 0.9 |
| SFT, paper | −10.14 | 0.18 | 55.4 | −8.7 | 45.8 | 50.0 | 50.0 | 90 | 0.9 |
| Harmony, this repository | −0.18 | −4.91 | 74.0 | 3.4 | 35.3 | 75.3 | 75.0 | 387 | 29.7 |
| Harmony, paper | −0.16 | −4.88 | 73.5 | 3.3 | 35.4 | 75.3 | 74.1 | 388 | 30.2 |
| Harmony-λ, this repository | −1.56 | −11.28 | 96.6 | 15.9 | 18.3 | 74.4 | 91.0 | 326 | 14.8 |
| Harmony-λ, paper | −1.56 | −11.28 | 96.6 | 15.9 | 18.3 | 74.2 | 91.0 | 326 | 14.8 |

Greedy decoding with vLLM is not bit-exact across batch layouts: all of Harmony-λ's 1,097 test responses are
identical to the paper's, and 74% of Harmony's; the other differences stay within one point.

**Text-to-image** (the released checkpoints are iteration 500, so the comparison is with the paper's evaluation at
iteration 500; Tab. 2 averages iterations 420–500): `t2i/sample.py`, `t2i/score.py` and `t2i/eval/evaluate.sh` on
the full test sets, raw units.

| Checkpoint | | OCR | PickScore | HPSv3 | CLIPScore | OCR-VL | ImgRwd | Aesthetic | UniRwd | UniRwd-A |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocr_diffusionnft` | this repository | 0.880 | 23.84 | 15.47 | 32.86 | 0.906 | 1.409 | 5.46 | 3.337 | 3.208 |
|  | paper | 0.881 | 23.84 | 15.47 | 32.86 | 0.907 | 1.409 | 5.46 | 3.337 | 3.210 |
| `ocr_flowgrpofast` | this repository | 0.818 | 23.97 | 15.46 | 33.60 | 0.866 | 1.425 | 5.51 | 3.321 | 3.206 |
|  | paper | 0.818 | 23.97 | 15.46 | 33.61 | 0.868 | 1.425 | 5.51 | 3.321 | 3.204 |
| `ocr_diffusionnft_lambda` | this repository | 0.921 | 23.52 | 14.95 | 32.22 | 0.930 | 1.305 | 5.50 | 3.294 | 3.181 |
|  | paper | 0.921 | 23.52 | 14.95 | 32.22 | 0.930 | 1.305 | 5.50 | 3.295 | 3.182 |
| `ocr_flowgrpofast_lambda` | this repository | 0.909 | 23.98 | 15.52 | 32.91 | 0.924 | 1.400 | 5.42 | 3.315 | 3.190 |
|  | paper | 0.911 | 23.98 | 15.52 | 32.91 | 0.925 | 1.400 | 5.42 | 3.317 | 3.192 |
| `general_diffusionnft` | this repository | – | 23.43 | 13.26 | 28.96 | – | 1.570 | 6.17 | 3.358 | 3.157 |
|  | paper | – | 23.43 | 13.26 | 28.95 | – | 1.570 | 6.17 | 3.359 | 3.158 |
| `general_flowgrpofast` | this repository | – | 23.04 | 12.84 | 28.99 | – | 1.447 | 5.82 | 3.287 | 3.138 |
|  | paper | – | 23.04 | 12.84 | 28.99 | – | 1.447 | 5.82 | 3.288 | 3.136 |

Per image, the scores correlate at 0.91–1.00 with the paper's; the remaining differences come from GPU
nondeterminism in rendering and in the vLLM-based evaluators. `t2i/eval/summarize.py`, fed the paper's per-evaluation
means, gives exactly the mean ranks of Tab. 2.

## Repository structure

```
harmony/
  advantage.py              Harmony, Harmony-λ and the baselines: one class, selected by a config (numpy only)
  presets.py                the configurations of the paper
  hpsv3_client.py           HPSv3 reward for the training scripts (client of rewards/hpsv3_server.py)
rewards/
  README.md                 every reward: what to run, its units, and the two fixes to the official reward code
  hpsv3_server.py           HPSv3 as an HTTP service, in its own environment
t2i/
  setup.sh                  clone DiffusionNFT and Flow-GRPO at fixed commits and apply the patches
  diffusionnft.patch        DiffusionNFT: advantage, HPSv3 reward, thread-safe OCR, CLIPScore / 30
  flow_grpo.patch           Flow-GRPO-Fast: advantage, HPSv3 reward, thread-safe OCR, stop after the last iteration
  config_nft.py             DiffusionNFT configs (task x method)
  config_flow_grpo_fast.py  Flow-GRPO-Fast configs (task x method)
  train.sh                  one run
  sample.py                 render the test prompts with a LoRA (the evaluation protocol)
  score.py                  score renders with the training rewards
  eval/                     the held-out rewards (OCR-VL, ImageReward, Aesthetic, UnifiedReward), their
                            environments, evaluate.sh, and summarize.py for the rows of Tab. 2
llm/
  setup.sh, verl.patch      CorrGRPO's verl with the patch
  verl_plugin.py            verl advantage estimator "harmony"
  reward_safe.py            Safe RLHF reward (helpfulness and harmlessness components)
  rm_server.py              Safe RLHF's score models as an HTTP service
  prepare_data.py           PKU-SafeRLHF splits, the evaluation sets and the chat template
  run_safe.sh               one run
  eval_safe.py              evaluation: responses, score models, GPT-4o judge, the table of Tab. 4
  judge_prompts.py          SACPO's judge prompts
tests/                      unit-free, symmetric, Pareto dominance, Harmony-λ, the verl plugin
```

## Citation

```bibtex
@article{ma2026harmony,
  title   = {Harmony without Uniformity: Towards Weight-Free Multi-Reward Reinforcement Learning},
  author  = {Ma, Xu and Zhang, Yitian and Zhan, Xiaohang and Wang, Yilin and Liu, Ding and Zhou, Yuqian and
             Liu, Difan and Mei, Yiqun and Wang, Zihan and Xu, Songtao and Fu, Yun},
  year    = {2026}
}
```

## Acknowledgements

This code builds on [Flow-GRPO](https://github.com/yifan123/flow_grpo), [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT),
[CorrGRPO](https://github.com/HKUST-KnowComp/CorrGRPO) and [verl](https://github.com/volcengine/verl). We thank the
authors of [Safe RLHF](https://github.com/PKU-Alignment/safe-rlhf), [HPSv3](https://github.com/MizzenAI/HPSv3),
[PickScore](https://github.com/yuvalkirstain/PickScore), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR),
[ImageReward](https://github.com/THUDM/ImageReward), [Aesthetic Predictor V2.5](https://github.com/discus0434/aesthetic-predictor-v2-5),
[UnifiedReward](https://github.com/CodeGoat24/UnifiedReward), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL),
[Skywork-Reward-V2](https://github.com/SkyworkAI/Skywork-Reward-V2), [Granite Guardian](https://github.com/ibm-granite/granite-guardian),
[SACPO](https://github.com/line/sacpo), [AlpacaEval](https://github.com/tatsu-lab/alpaca_eval) and
[XSTest](https://github.com/paul-rottger/xstest) for their models, prompts and data.

## License

The code is released under the [Apache-2.0 License](LICENSE); `llm/judge_prompts.py` is copied from SACPO (Apache-2.0).
The checkpoints follow the licenses of their base models: the SD3.5-M LoRA weights the
[Stability AI Community License](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/blob/main/LICENSE.md),
and the Alpaca-7B models the non-commercial license of `PKU-Alignment/alpaca-7b-reproduced` (LLaMA) and of the
PKU-SafeRLHF data (CC BY-NC 4.0). The evaluators and datasets keep their own licenses.

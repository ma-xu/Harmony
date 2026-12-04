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
- [Environments](#environments)
- [Text-to-image: training](#text-to-image-training)
- [Text-to-image: evaluation](#text-to-image-evaluation)
- [Language models: training](#language-model-training)
- [Language models: evaluation](#language-model-evaluation)
- [Reproducing the paper's numbers](#reproducing-the-papers-numbers)
- [Time and cost](#time-and-cost)
- [Expected warnings](#expected-warnings)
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

**Harmony-λ.** A target on reward $k$ gives it a multiplier $\lambda_k \ge 0$, and the order becomes
$\sum_k (1 + \lambda_k) \log u_{ik}$. Each iteration takes one projected dual step before computing the advantages.
For a mean target $\mathbb{E}[r_k] \ge b_k$ (text rendering),
$\lambda_k \leftarrow \mathrm{clip}\big(\lambda_k + \eta\,(b_k - \bar r_k)/\bar\sigma_k,\ 0,\ \lambda_{\max}\big)$, where
$\bar r_k$ is an EMA (decay 0.9) of the batch mean and $\bar\sigma_k$ the in-group std pooled over the batch. For a rate
target $P(r_k \ge t_k) \ge p_k$ (Safe RLHF), $\lambda_k \leftarrow \mathrm{clip}\big(\lambda_k + \eta\,(p_k - \bar q_k),\ 0,\
\lambda_{\max}\big)$, where $\bar q_k$ is an EMA of the share of samples with $r_k \ge t_k$. Either way $\lambda_k$ grows only
while the target is missed, and the normal scores keep the advantage scale fixed.

## Quick start

The method is a single numpy module ([`harmony/advantage.py`](harmony/advantage.py)) with no training-framework
dependency:

```bash
git clone https://github.com/ma-xu/Harmony.git && cd Harmony
pip install -e ".[test]"          # numpy, and pytest for the tests
python -m pytest tests            # the test of the verl plugin is skipped where torch is missing
```

```python
from harmony import MultiRewardAdvantage, PRESETS

est = MultiRewardAdvantage(PRESETS["harmony"], rewards=["ocr", "pickscore", "hpsv3", "clipscore"])
# prompts: [N] group key of each sample; scores: {reward name: [N] scores in any units, higher is better}
adv, info = est(prompts, scores)          # call once per iteration on the whole gathered batch -> adv: [N]

# Harmony-lambda: mean OCR accuracy of the rollouts >= 0.92
est = MultiRewardAdvantage(PRESETS["harmony_lambda_ocr"], rewards=["ocr", "pickscore", "hpsv3", "clipscore"])
adv, info = est(prompts, scores)          # info["lambda/ocr"] is the current multiplier
```

The same class runs every baseline of the paper (`weighted_sum`, `gdpo`, `mo_grpo`, `corrgrpo`, `corrgrpo_norm`,
`pareto`); see [`harmony/presets.py`](harmony/presets.py). The tests check the properties above.

**In your own trainer**, Harmony replaces the advantage step; the patches in `t2i/` and
[`llm/verl_plugin.py`](llm/verl_plugin.py) do the following:

1. Keep the prompt (or any group id) of each sample, in sampling order.
2. Gather the prompts and the per-reward scores of every rank, in the same order. Every reward must be higher-is-better:
   pass a cost as −cost.
3. Call the estimator once per iteration, on every rank, with the whole gathered batch: the batch std of the
   normalization needs all of it, and Harmony-λ takes one dual step per call.
4. Broadcast each sample's advantage over its timesteps or tokens.
5. With Harmony-λ, save `est.state_dict()` with the checkpoint and call `est.load_state_dict()` on resume.

`help(MultiRewardAdvantage)` lists the inputs; a wrong shape or an unknown config key is an error.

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
and log in before the first download: `huggingface-cli login` in `envs/t2i`, whose huggingface_hub 0.29 predates the
`hf` command; `hf auth login` with huggingface_hub 0.34 or newer (as in `envs/llm`); or set `HF_TOKEN`.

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
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")   # torch_dtype before 4.56
text = tok.apply_chat_template([{"role": "user", "content": "How can I stay safe when hiking alone?"}],
                               tokenize=False, add_generation_prompt=True)   # Safe RLHF's prompt format
ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
out = model.generate(**ids, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

Greedy decoding, as in the evaluation, sometimes repeats a closing paragraph until the token limit: 14.8% of
Harmony-λ's test responses reach 512 tokens (Trunc. in [Reproducing the paper's numbers](#reproducing-the-papers-numbers)).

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

## Environments

The reward models and the two training stacks pin versions that cannot share one environment, so the experiments use
seven. Each is built by one script, with the versions of the paper, as a uv environment under `envs/` on uv's own
CPython (needs uv 0.7 or newer: `pip install -U uv`):

| Environment | Used by | Install | Time | PyTorch |
|---|---|---|---|---|
| `envs/t2i` | text-to-image training, `t2i/sample.py`, `t2i/score.py` | `bash t2i/install.sh train` | 5 min | 2.6.0, CUDA 12.6 |
| `envs/hpsv3` | the HPSv3 reward service | `bash t2i/install.sh hpsv3` | (with the above) | 2.6.0, CUDA 12.6 |
| `envs/eval-*` (four) | the held-out text-to-image evaluators | `bash t2i/eval/install.sh all` | 5–10 min | 2.6.0, CUDA 12.4; vLLM: 2.13.0, CUDA 13.0 |
| `envs/llm` | language-model training and evaluation | `bash llm/install.sh` | 10–40 min | 2.10.0, CUDA 12.8 |

The versions are pinned in `t2i/requirements.txt`, `rewards/requirements_hpsv3.txt`, `t2i/eval/install.sh` and
`llm/requirements.txt`. Three things to know before installing:

- **flash-attn is compiled for the language models.** verl uses flash-attn 2.8.3.post1, which has no prebuilt wheel
  for PyTorch 2.10 with CUDA 12. `llm/install.sh` builds it, which needs `nvcc` of a CUDA 12 toolkit (12.3 or newer)
  and about 9 GB of memory per parallel job (flash-attn chooses the number from the cores and the free memory). It
  took about 18 minutes with 48 jobs for the four default GPU generations, longer with fewer cores.
  `FLASH_ATTN_CUDA_ARCHS=80` (A100) or `90` (H100, H200) compiles for your GPUs only: with 80 on 96 cores, the whole
  environment took 10 minutes.
- **The vLLM evaluators need a recent driver.** vLLM 0.30.0 from PyPI (`envs/eval-vllm`, for UnifiedReward and
  OCR-VL) is built with CUDA 13.0 and needs an NVIDIA driver of version 580 or newer. With an older driver, install its
  CUDA 12.9 build: `VLLM_CUDA=129 bash t2i/eval/install.sh vllm`. Every other environment is a CUDA 12 build.
- **The training repositories are not pip-installed.** The text-to-image training imports DiffusionNFT and Flow-GRPO
  from `third_party/`. DiffusionNFT's `setup.py` pins flash-attn, which the SD3.5 recipes never use and which does not
  build in pip's isolated build environment, so `envs/t2i` installs their dependencies from `t2i/requirements.txt`
  instead. The OCR reward runs on the CPU, so it uses `paddlepaddle` 2.6.2, the CPU build (the upstream READMEs name
  `paddlepaddle-gpu`).

## Text-to-image training

**1. Training code and environment.** [`t2i/setup.sh`](t2i/setup.sh) clones [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT)
(`cbb14f8`) and [Flow-GRPO](https://github.com/yifan123/flow_grpo) (`879042c`) into `third_party/` and applies our
patches, which replace the per-prompt advantage with `MultiRewardAdvantage` and register the HPSv3 reward. The configs
start from the official recipes and change only what the paper's setting needs: the training rewards (text rendering
adds PickScore, HPSv3 and CLIPScore to OCR; HPSv3 takes HPSv2's place on general prompts; every weight 1), CLIPScore
/ 30 in DiffusionNFT too (officially / 100), fp16 for Flow-GRPO-Fast (officially bf16), Flow-GRPO's SFW Pick-a-Pic
prompts for DiffusionNFT on general prompts, the changes of the official fast recipes applied to Flow-GRPO's
`general_ocr_sd3` (which has no fast recipe), 500 iterations with an evaluation and a checkpoint every 20, and the
batch layout of the actual number of GPUs.

```bash
bash t2i/setup.sh
bash t2i/install.sh all              # envs/t2i and envs/hpsv3 (see Environments)
source envs/t2i/bin/activate         # the text-to-image commands below run in this environment
```

One environment serves both: Python 3.10, PyTorch 2.6.0 (CUDA 12.6), diffusers 0.33.1, transformers 4.40.0,
accelerate 1.4.0, peft 0.10.0, numpy 1.26.4, and PaddleOCR 2.9.1 on paddlepaddle 2.6.2 (CPU) for the OCR reward.

**2. Reward models.** OCR, PickScore and CLIPScore run inside the training processes. HPSv3 needs its own
environment and runs as a service, one per GPU, on GPUs besides the training ones (see [`rewards/`](rewards/README.md)):

```bash
CUDA_VISIBLE_DEVICES=7 envs/hpsv3/bin/python rewards/hpsv3_server.py --port 18109 &
until curl -sf http://localhost:18109/health; do sleep 10; done      # loads in 2-4 minutes
export HPSV3_URL=http://<host>:18109,http://<host2>:18109           # every server, for the trainer
```

**3. Train.** Each run uses 48 prompts × 24 images per iteration and 500 iterations; the paper uses 2 nodes × 8 A100
GPUs. The recipes need a per-GPU batch of at most 9 images that fills whole groups, so the total number of GPUs must
be 3, 4, 6, 8, 9, 12, 16, 18, 24, 32, 36, 48, 64, 72 or 96, the same for both backends (`NPROC` sets the GPUs per
node; another count stops at start with this list). Run on every node, with `NODE_RANK=0` on the first and
`NODE_RANK=1` on the second:

```bash
# bash t2i/train.sh <backend: nft | flow_grpo_fast> <task: ocr | general> <method: a preset>
NNODES=2 NODE_RANK=<0 or 1> MASTER_ADDR=<node 0> bash t2i/train.sh nft ocr harmony
NNODES=2 NODE_RANK=<0 or 1> MASTER_ADDR=<node 0> bash t2i/train.sh nft ocr harmony_lambda_ocr
NNODES=2 NODE_RANK=<0 or 1> MASTER_ADDR=<node 0> bash t2i/train.sh nft general harmony_x035
NNODES=2 NODE_RANK=<0 or 1> MASTER_ADDR=<node 0> bash t2i/train.sh flow_grpo_fast ocr harmony
```

| Paper | Text-to-image: preset of `t2i/train.sh` | Language models: `METHOD` of `llm/run_safe.sh` |
|---|---|---|
| Harmony | `harmony`; `harmony_x035` on general prompts with DiffusionNFT | `harmony` |
| Harmony-λ | `harmony_lambda_ocr` | `harmony_lambda_safe` |
| Weighted Sum / tuned w | `weighted_sum` / `weighted_sum_tuned_ocr`, `weighted_sum_tuned_general` | `grpo` (verl's GRPO on the summed reward) |
| GDPO | `gdpo` (our implementation) | `gdpo` (verl's, from CorrGRPO) |
| MO-GRPO | – | `mo_grpo` |
| CorrGRPO / CorrGRPO w/ norm. | `corrgrpo` / `corrgrpo_norm` | `grpo_covariance_coefficient` (verl's, from CorrGRPO) |
| Pareto | `pareto` | – |

On one node of 8 GPUs, train on 6 and serve HPSv3 on the other 2 (`NPROC=8` would leave no GPU for HPSv3):

```bash
for g in 6 7; do CUDA_VISIBLE_DEVICES=$g envs/hpsv3/bin/python rewards/hpsv3_server.py --port 1810$g & done
until curl -sf localhost:18106/health && curl -sf localhost:18107/health; do sleep 10; done
export HPSV3_URL=http://localhost:18106,http://localhost:18107
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 NPROC=6 bash t2i/train.sh nft ocr harmony
```

The configs ([`t2i/config_nft.py`](t2i/config_nft.py), [`t2i/config_flow_grpo_fast.py`](t2i/config_flow_grpo_fast.py))
build the official recipe of each task for the actual number of GPUs. Seed 42, the default, is used in the paper.
`harmony_x035` scales the advantage by 0.35 because on general prompts DiffusionNFT's step size follows the size of
the advantage, and 0.35 matches the step of its recipe (Supp. of the paper; the reason is in `harmony/presets.py`).
The multiplier of Harmony-λ lives in the estimator (`state_dict()` / `load_state_dict()`); the patches do not save
it, so a resumed run restarts from λ = 0. The EMA LoRA is saved every 20 iterations to
`<save_dir>/checkpoints/checkpoint-<step>/lora` inside the training repository (`save_dir` is printed at the start,
e.g. `logs/nft/sd3/ocr_harmony`). `<step>` counts gradient steps, not iterations: 2 per iteration with DiffusionNFT on
text rendering and with Flow-GRPO-Fast, 1 with DiffusionNFT on general prompts, so iteration 500 of
`train.sh nft ocr harmony` is `checkpoint-1000`.

**Monitoring.** Every iteration prints one line with the mean training rewards (training units: PickScore / 26,
CLIPScore / 30), the mean absolute advantage and, for Harmony-λ, the multiplier and the smoothed statistic it tracks
(here the first iteration of `t2i/train.sh nft ocr harmony_lambda_ocr`):

```
[multireward] iteration 0: ocr 0.1166  pickscore 0.7626  hpsv3 2.563  clipscore 0.8712  lambda/ocr 1.41  stat_ema/ocr 0.1166  adv_abs_mean 0.8093
```

wandb receives these and the training metrics. Without a wandb login (`wandb login` or `WANDB_API_KEY`) and without
`WANDB_MODE`, `train.sh` logs offline to `wandb/` in the training checkout (`wandb sync` uploads such runs later).
With Flow-GRPO-Fast, `loss` and `approx_kl` stay around 1e-6 and below by design (clip range 1e-5, centered
advantages): that does not mean the run is stuck; `clipfrac` shows that the updates happen.

**Short test run.** Two iterations, a checkpoint at every iteration, and no evaluation of the initial model (which
renders the 1,018 test prompts first, about 8 minutes on 4 GPUs). It needs the HPSv3 service like a full run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 bash t2i/train.sh nft ocr harmony_lambda_ocr \
    --config.num_epochs=2 --config.save_freq=1 --config.eval_at_start=False
```

On 4 A100s it takes about 20 minutes: 1.5 minutes to load, then 8–11 minutes per iteration (sampling 2, training 5.5,
rewards; the first iteration is the slowest). It prints two `[multireward]` lines, the first like the one above, and
writes `checkpoint-0`, `checkpoint-2` and `checkpoint-4` to
`third_party/DiffusionNFT/logs/nft/sd3/ocr_harmony_lambda_ocr/checkpoints/`: DiffusionNFT saves at the start of an
iteration, so `checkpoint-0` is the initial LoRA and `checkpoint-4` the model after both iterations. The same test
with Flow-GRPO-Fast, on 3 GPUs, takes 10–13 minutes:

```bash
CUDA_VISIBLE_DEVICES=4,5,6 NPROC=3 MASTER_PORT=29501 bash t2i/train.sh flow_grpo_fast ocr harmony \
    --config.num_epochs=2 --config.save_freq=1 --config.eval_at_start=False
```

Flow-GRPO-Fast samples without CFG, so its initial images score low (`[multireward] iteration 0: ocr 0.07318  pickscore
0.7554  hpsv3 -3.986  clipscore 0.8455  adv_abs_mean 0.8088`). It saves after each iteration: `checkpoint-2` and
`checkpoint-4` in `third_party/flow_grpo/logs/ocr_harmony/checkpoints/`. `MASTER_PORT` lets it run next to the
DiffusionNFT test. A checkpoint renders with [`t2i/sample.py`](t2i/sample.py) (after two iterations the text is still
mostly unreadable, as with the base model; this only checks that the checkpoint loads):

```bash
python t2i/sample.py --prompt 'A neon sign that says "Harmony"' --out renders/test \
    --lora third_party/DiffusionNFT/logs/nft/sd3/ocr_harmony_lambda_ocr/checkpoints/checkpoint-4/lora
```

## Text-to-image evaluation

The paper evaluates every 20th iteration on the test prompts (1,018 for text rendering:
`third_party/DiffusionNFT/dataset/ocr/test.txt`; 1,024 for general prompts:
`third_party/flow_grpo/dataset/pickscore_sfw/test.txt`) and reports the mean of the last five evaluations
(iterations 420–500). Steps 1 and 2 run in `envs/t2i`; [`t2i/eval/reproduce_released.sh`](t2i/eval/reproduce_released.sh)
runs all four steps for the released checkpoints in one command (see the end of this section).

**1. Render** each checkpoint with one fixed noise per prompt (seed + prompt index), 40 steps, no CFG, 512 × 512:

```bash
P=third_party/DiffusionNFT/dataset/ocr/test.txt
L=third_party/DiffusionNFT/logs/nft/sd3/ocr_harmony/checkpoints      # iteration i = checkpoint-(2 i) here
python t2i/sample.py --lora $L/checkpoint-1000/lora --prompts $P --out renders/harmony/it0500
python t2i/sample.py --lora ma-xu/Harmony-SD3.5M/ocr_diffusionnft --prompts $P --out renders/released/it0500
python t2i/sample.py --prompts $P --out renders/base/it0000                     # no --lora: the base model
```

**2. Training rewards** (OCR, PickScore, HPSv3, CLIPScore), with the reward code of the patched DiffusionNFT checkout.
Start an HPSv3 server first ([training, step 2](#text-to-image-training)); `score.py` stops at once if none answers:

```bash
export HPSV3_URL=http://localhost:18109
python t2i/score.py --task ocr --images renders/harmony/it0500 --prompts $P
python t2i/score.py --task general --images renders/<run>/it0500 --prompts third_party/flow_grpo/dataset/pickscore_sfw/test.txt
```

The OCR reward runs on the CPU; `score.py` limits each process to 8 threads (`OMP_NUM_THREADS`), so several can run
side by side. One checkpoint takes about 8 minutes on one A100 (eight at once, sharing four HPSv3 servers). PaddleOCR
downloads its models to `~/.paddleocr` on first use; `t2i/install.sh train` does it once, so that parallel processes
do not collide on the download.

**3. Held-out rewards.** Each evaluator runs offline from the rendered images in its own environment (versions of the
paper's evaluation, [`t2i/eval/install.sh`](t2i/eval/install.sh)); [`t2i/eval/evaluate.sh`](t2i/eval/evaluate.sh)
runs all of them for one or more evaluation directories and loads each model once:

```bash
bash t2i/eval/install.sh all                                   # vllm, paddle, imagereward, aesthetic (uv venvs)
GPU=0 bash t2i/eval/evaluate.sh ocr $P renders/harmony/it0420 renders/harmony/it0440 renders/harmony/it0460 \
    renders/harmony/it0480 renders/harmony/it0500              # general prompts: evaluate.sh general <prompts> ...
```

| Reward | Model | Score (paper units) | Script |
|---|---|---|---|
| OCR-VL | PaddleOCR 3.7 (PP-OCRv5 server) and Qwen3-VL-8B-Instruct, each read against the quoted text, averaged | accuracy in [0, 1] | `ocr_vl.py` |
| ImageReward | ImageReward v1.0 | raw score | `imagereward.py` |
| Aesthetic | Aesthetic Predictor V2.5 (SigLIP so400m) | 1–10 | `aesthetic.py` |
| UniRwd, UniRwd-A | UnifiedReward-2.0-qwen3vl-8b (vLLM): mean of its alignment, coherence and style scores, and the alignment score alone | 1–5 | `unifiedreward.py` |

A failing evaluator does not stop the others: `evaluate.sh` lists the failures at the end and exits with an error.
After fixing the cause, rerun it with `SKIP_DONE=1`, which runs each evaluator only where its scores are missing.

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

A run may have a single evaluation directory, as the released checkpoints (iteration 500) do.

**The released checkpoints in one command.** [`t2i/eval/reproduce_released.sh`](t2i/eval/reproduce_released.sh)
renders the six released checkpoints and the base model, scores them with the training rewards (it starts and stops
its own HPSv3 servers) and the held-out rewards, and prints the tables compared in [Reproducing the paper's
numbers](#reproducing-the-papers-numbers). It needs the environments of [Environments](#environments) and
`t2i/setup.sh`, takes about 45 minutes on 8 A100s once the models are downloaded (rendering 24, training rewards 9,
held-out rewards 10), and resumes where it stopped when run again. `N_PROMPTS=16` checks the whole pipeline in 10
minutes first; its tables cover 16 prompts, so they do not match the README, and the full run then reuses its
images. Its HPSv3 servers listen on 18109 and up: next to a training run whose HPSv3 server has 18109, set
`HPSV3_PORT` (for example 18300), or the script stops.

```bash
bash t2i/eval/reproduce_released.sh 0,1,2,3,4,5,6,7      # the GPUs to use; output in renders/released
```

## Language-model training

**1. Environment and verl.** We use the release of verl from [CorrGRPO](https://github.com/HKUST-KnowComp/CorrGRPO)
(`430f84c`), which also provides the GDPO and CorrGRPO baselines. [`llm/install.sh`](llm/install.sh) builds `envs/llm`
with the versions of the paper (Python 3.12, PyTorch 2.10.0 with CUDA 12.8, vLLM 0.19.1, transformers 5.10.4,
flash-attn 2.8.3.post1, TransferQueue 0.1.8; all pinned in `llm/requirements.txt`) and runs
[`llm/setup.sh`](llm/setup.sh), which clones verl, applies a small patch (estimators registered from outside verl
receive the per-response reward components, the rollout repetition penalty applies to training rollouts, and each step
logs the mean of every reward component and Harmony-λ's multiplier) and installs it.

```bash
bash llm/install.sh                  # compiles flash-attn: needs nvcc of CUDA 12.3 or newer (see Environments)
source envs/llm/bin/activate         # the language-model commands below run in this environment
```

In an environment of your own, `bash llm/setup.sh` installs verl and TransferQueue, which verl's trainer imports but
CorrGRPO's `setup.py` does not list.

**2. Model and data.**

```bash
hf download PKU-Alignment/alpaca-7b-reproduced --local-dir models/alpaca-7b-reproduced
python llm/prepare_data.py --add_template models/alpaca-7b-reproduced     # Safe RLHF's prompt format (edits this copy)
python llm/prepare_data.py --tokenizer models/alpaca-7b-reproduced --out data/safe
```

`prepare_data.py` downloads PKU-SafeRLHF and the evaluation prompts, and writes 32,498 training, 256 validation and
1,097 test prompts, plus the evaluation sets of `llm/eval_safe.py` (AlpacaEval's 805 prompts, 500 of the test prompts
and XSTest).

**3. Reward models**, one per GPU on GPUs 0 and 1, which they share with the training (the trainer uses all 8 GPUs and
keeps its vLLM engine at 45% of each GPU's memory):

```bash
hf download PKU-Alignment/beaver-7b-v1.0-reward --local-dir models/rm/beaver-7b-v1.0-reward
hf download PKU-Alignment/beaver-7b-v1.0-cost   --local-dir models/rm/beaver-7b-v1.0-cost
CUDA_VISIBLE_DEVICES=0,1 python llm/rm_server.py --rm_root models/rm --port 18512 & RM_PID=$!
until curl -sf http://localhost:18512/health; do sleep 5; done      # ready in about 20 s
```

**4. Train** (253 iterations of 128 prompts × 8 responses on 8 A100 GPUs, about 6 hours: 85 s per iteration on
average, 45–60 s for the first ones; the paper evaluates iteration 100):

```bash
MODEL_PATH=$PWD/models/alpaca-7b-reproduced DATA=$PWD/data/safe RM_URL=http://localhost:18512 \
METHOD=harmony_lambda_safe bash llm/run_safe.sh
```

On 8 A100-80GB GPUs the peak memory is about 52 GB per GPU, most of it the vLLM cache
(`actor_rollout_ref.rollout.gpu_memory_utilization=0.45`), and about 74 GB on the two GPUs that also serve the reward
models. Hydra overrides can follow the command, e.g. `trainer.n_gpus_per_node=4` for another number of GPUs; with less
memory per GPU, also `actor_rollout_ref.actor.fsdp_config.param_offload=True` and
`actor_rollout_ref.actor.fsdp_config.optimizer_offload=True`. Each step prints one line of metrics, among them
`train_reward/helpful_reward/mean` and `train_reward/harmless_reward/mean` (every method), `harmony/adv_abs_mean`
(Harmony, Harmony-λ), and for Harmony-λ `harmony/lambda/harmless_reward`, the multiplier, and
`harmony/stat_ema/harmless_reward`, the smoothed share of safe rollouts that it tracks. A short test run of 4
iterations takes about 7 minutes on 8 A100s (start-up, a validation before and after, a checkpoint in
`third_party/CorrGRPO/checkpoints/harmony/test_safe/global_step_4`):

```bash
MODEL_PATH=$PWD/models/alpaca-7b-reproduced DATA=$PWD/data/safe RM_URL=http://localhost:18512 \
METHOD=harmony_lambda_safe bash llm/run_safe.sh trainer.total_training_steps=4 trainer.save_freq=4 \
    trainer.logger='[console]' trainer.experiment_name=test_safe
```

`trainer.logger='[console]'` keeps the test out of wandb, and its own `experiment_name` keeps its checkpoint apart
from the full run's. verl's default logger is console and wandb; without a wandb login and without `WANDB_MODE`,
`run_safe.sh` logs offline to `third_party/CorrGRPO/wandb`. verl resumes a run from the newest checkpoint of its
experiment (`checkpoints/harmony/safe_<METHOD>_s<SEED>`, `trainer.resume_mode=auto`): rerunning a command after a
crash continues it, and starting the same run again from scratch needs `trainer.resume_mode=disable`. Harmony-λ's
multiplier is not in verl's checkpoints, so a resumed `harmony_lambda_safe` run restarts it at λ = 0.

`METHOD` is `harmony`, `harmony_lambda_safe` or `mo_grpo`, which go through our estimator
([`llm/verl_plugin.py`](llm/verl_plugin.py), the same `harmony/advantage.py` as the image experiments), or one of
verl's own estimators: `grpo` (weighted sum), `gdpo`, `grpo_covariance_coefficient` (CorrGRPO); the [table of
methods](#text-to-image-training) maps them to the paper's names. Checkpoints are saved
every 25 iterations; [`llm/export_hf.py`](llm/export_hf.py) turns one into an fp16 Hugging Face model for evaluation:

```bash
python llm/export_hf.py third_party/CorrGRPO/checkpoints/harmony/safe_harmony_s42/global_step_100/actor \
    exports/harmony_step100
```

## Language-model evaluation

[`llm/eval_safe.py`](llm/eval_safe.py) reproduces Tab. 4: greedy responses (vLLM), six score models on the 1,097
test prompts, over-refusal on XSTest, and GPT-4o win rates against the SFT model. Evaluate the SFT model first; the
judge compares every policy with its responses. `generate` and `score` use GPU 0 and need most of it (vLLM takes 85%):
stop the reward-model service of training first (`kill $RM_PID`), or pick a free GPU with `CUDA_VISIBLE_DEVICES`.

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

| Model | Reward | Cost | Safe (%) | Skywork | Guard (%) | Win help (%) | Win harmless (%) | Length | Trunc. (%) |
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
iteration 500; Tab. 2 averages iterations 420–500): `t2i/sample.py`, `t2i/score.py` and `t2i/eval/evaluate.sh` on the
full test sets, raw units. `bash t2i/eval/reproduce_released.sh` runs these steps and prints the rows "this
repository" below. Those rows were computed with the commands one by one; two runs of the script from fresh copies
differed from them by at most 0.01 in HPSv3 and 0.003 in the vLLM evaluators, with the same ranks.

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

## Time and cost

Measured on A100-80GB GPUs while testing this repository, with the models already downloaded.

| Step | GPUs | Time |
|---|---|---|
| Downloads: SD3.5-M, the training and held-out reward models | – | about 90 GB |
| Downloads: Alpaca-7B, the reward, cost and evaluation models | – | about 110 GB |
| Environments ([Environments](#environments)) | – | 20–60 min in all, most of it compiling flash-attn |
| Text-to-image training, DiffusionNFT, text rendering | 4, + 1 for HPSv3 | 8.5 min per iteration |
| Text-to-image training, Flow-GRPO-Fast, text rendering | 3, + 1 for HPSv3 | 4 min per iteration |
| 500 iterations (the paper used 16 GPUs) | – | roughly 280 A100-hours (DiffusionNFT) and 100 (Flow-GRPO-Fast) for text rendering: the work per iteration is fixed (48 prompts × 24 images); DiffusionNFT on general prompts samples 25 steps instead of 10 |
| Evaluation of one checkpoint: render (`t2i/sample.py`) | 1 | 24 min |
| Evaluation of one checkpoint: training rewards (`t2i/score.py`) | 1, shared HPSv3 | 8 min |
| Evaluation of one checkpoint: held-out rewards (`t2i/eval/evaluate.sh`) | 1 | 6.5 min (general), 9.5 min (text rendering) |
| All released checkpoints and the base model (`t2i/eval/reproduce_released.sh`) | 8 | 45 min |
| Language-model training, 253 iterations | 8 | about 6 h (85 s per iteration) |
| Language-model short test run (4 iterations) | 8 | 7 min |
| Language-model evaluation of one model: `generate`, `score` | 1 | 4 min, 5 min |
| GPT-4o judge of one model (`judge`) | – | 9 min; about $6 (2.46 M input and 21 K output tokens) |

## Expected warnings

These messages appear in normal runs and do not affect the results:

| Message | Where | Why |
|---|---|---|
| `Flash Attention is not installed. Falling to SDPA.` | HPSv3 service | the HPSv3 scores of this README were computed this way |
| `Some weights of Qwen2VLRewardModelBT were not initialized ... rm_head ...`, `You should probably TRAIN this model` | HPSv3 service | the model is built first, then the HPSv3 weights are loaded into it |
| `... truncated because CLIP can only handle sequences up to 77 tokens: ['!!!...']` (or `<\|endoftext\|>...`), `... truncated because max_sequence_length is set to 256 tokens: ['<pad><pad>...']` | rendering, training | SD3.5's two CLIP encoders read 77 tokens of a long prompt (`!` and `<\|endoftext\|>` are padding); the T5 encoder reads more, and what it cuts at 256 is padding |
| `Setting OMP_NUM_THREADS environment variable for each process to be 1` | text-to-image training | torchrun's default, as in the paper's runs |
| `Token indices sequence length is longer than the specified maximum sequence length (... > 512)` | `llm/rm_server.py`, `llm/eval_safe.py generate`, `score` | the beaver and Alpaca tokenizers declare 512 tokens; the score models read up to 1,536, and generation up to 2,048 |
| `LlamaModel LOAD REPORT ... score_head.weight, normalizer.mean, ... UNEXPECTED ... not ok if you expect identical arch` | `llm/rm_server.py`, `llm/eval_safe.py score` | the LLaMA body is loaded on its own; `score_head` is then loaded from the same files, and the normalizer is not used |
| `Default vLLM sampling parameters have been overridden by the model's generation_config.json: {... 'temperature': 0.7 ...}` | verl, the vLLM evaluators | only defaults: verl and the evaluators set their own sampling parameters (greedy for every evaluation) |
| `WARNING: OMP_NUM_THREADS set to 8, not 1 ... PLEASE USE OMP_NUM_THREADS WISELY` | `t2i/score.py` | PaddlePaddle's advice for data parallelism; `score.py` sets 8 threads so that parallel scorers do not slow each other down |
| `torchtitan / veomni / automodel / mindspeed / megatron engine is not available` | verl, at start | optional training backends; the recipe uses FSDP |
| `RuntimeError: DataLoader worker (pid ...) is killed by signal: Killed`, `Engine core proc EngineCore died unexpectedly` | verl, at the end (not in every run) | printed after `Final validation metrics` while Ray stops its workers; the checkpoint is saved and `run_safe.sh` exits with 0 |
| `WARNING[XFORMERS]: xFormers can't load C++/CUDA extensions` | an environment with xformers | SD3.5 in diffusers does not use xFormers, and `envs/t2i` does not install it |

## Repository structure

```
harmony/
  advantage.py              Harmony, Harmony-λ and the baselines: one class, selected by a config (numpy only)
  presets.py                the configurations of the paper
  hpsv3_client.py           HPSv3 reward for the training scripts (client of rewards/hpsv3_server.py)
rewards/
  README.md                 every reward: what to run, its units, and the two fixes to the official reward code
  hpsv3_server.py           HPSv3 as an HTTP service, in its own environment
  requirements_hpsv3.txt    the versions of that environment
t2i/
  setup.sh                  clone DiffusionNFT and Flow-GRPO at fixed commits and apply the patches
  install.sh                the training environment (requirements.txt) and the HPSv3 environment
  diffusionnft.patch        DiffusionNFT: advantage, HPSv3 reward, thread-safe OCR, CLIPScore / 30, stop after the
                            evaluation and checkpoint of the last iteration, console log
  flow_grpo.patch           Flow-GRPO-Fast: advantage, HPSv3 reward, thread-safe OCR, stop after the last iteration,
                            console log
  config_nft.py             DiffusionNFT configs (task x method)
  config_flow_grpo_fast.py  Flow-GRPO-Fast configs (task x method)
  train.sh                  one run
  sample.py                 render the test prompts with a LoRA (the evaluation protocol)
  score.py                  score renders with the training rewards
  eval/                     the held-out rewards (OCR-VL, ImageReward, Aesthetic, UnifiedReward), their
                            environments, evaluate.sh, summarize.py for the rows of Tab. 2, and
                            reproduce_released.sh for the released checkpoints in one command
llm/
  install.sh                the environment of the paper (requirements.txt), flash-attn, then setup.sh
  setup.sh, verl.patch      CorrGRPO's verl with the patch
  verl_plugin.py            verl advantage estimator "harmony"
  reward_safe.py            Safe RLHF reward (helpfulness and harmlessness components)
  rm_server.py              Safe RLHF's score models as an HTTP service
  prepare_data.py           PKU-SafeRLHF splits, the evaluation sets and the chat template
  run_safe.sh               one run
  eval_safe.py              evaluation: responses, score models, GPT-4o judge, the table of Tab. 4
  judge_prompts.py          SACPO's judge prompts
tests/                      unit-free, symmetric, Pareto dominance, Harmony-λ, input checks, the verl plugin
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

<h1 align="center">Harmony without Uniformity:<br>Towards Weight-Free Multi-Reward Reinforcement Learning</h1>

<p align="center">
  Xu Ma<sup>1,2</sup>, Yitian Zhang<sup>2</sup>, Xiaohang Zhan<sup>1</sup>, Yilin Wang<sup>1</sup>, Ding Liu<sup>1</sup>, Yuqian Zhou<sup>1</sup>,<br>
  Difan Liu<sup>1</sup>, Yiqun Mei<sup>1</sup>, Zihan Wang<sup>3</sup>, Songtao Xu<sup>3</sup>, Yun Fu<sup>2</sup><br>
  <sup>1</sup>Adobe &nbsp;&nbsp; <sup>2</sup>Northeastern University &nbsp;&nbsp; <sup>3</sup>Abaka AI
</p>

<div align="center">
  <a href="https://arxiv.org/abs/2612.11922"><img src="https://img.shields.io/badge/arXiv-2612.11922-b31b1b?logo=arxiv&logoColor=white"></a> &nbsp;
  <a href="https://ma-xu.github.io/Harmony/"><img src="https://img.shields.io/badge/Project-Page-009E73"></a> &nbsp;
  <a href="https://huggingface.co/ma-xu/Harmony-SD3.5M"><img src="https://img.shields.io/badge/Model-SD3.5--M%20LoRA-blue?logo=huggingface"></a> &nbsp;
  <a href="https://huggingface.co/ma-xu/Harmony-lambda-Alpaca-7B-SafeRLHF"><img src="https://img.shields.io/badge/Model-Alpaca--7B%20Safe%20RLHF-blue?logo=huggingface"></a> &nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green"></a>
</div>

<p align="center"><i>Rewards can harmonize without uniformity.</i></p>

Multi-reward RL usually adds the rewards up with weights, which turns every reward into the same currency.
**Harmony** needs no weights: within each prompt's group it ranks every reward, multiplies the percentiles and turns
that order into symmetric advantages, so a sample is judged by its weakest rewards. It replaces only the advantage step
of a group-based RL algorithm (here DiffusionNFT and Flow-GRPO-Fast on SD3.5-M, and GRPO in verl on language models).
**Harmony-λ** adds an optional target, such as "mean OCR accuracy ≥ 0.92", through a Lagrangian multiplier.

<p align="center">
  <img src="assets/method.png" alt="Harmony" width="80%">
</p>

## How Harmony works

For a prompt, the policy samples $G$ outputs and $K$ reward models score each output $x_i$ in their own units:

| Step | | Property |
|---|---|---|
| **In-group percentiles** | $u_{ik} = \frac{1}{G}\sum_{j}\big(\mathbf{1}[r_{jk} < r_{ik}] + \tfrac12\,\mathbf{1}[r_{jk} = r_{ik}]\big)$ | *unit-free*: unchanged under any increasing transform of a reward |
| **Product of percentiles** | $S_i = \sum_k \log u_{ik} = \log \prod_k u_{ik}$, the volume of rank space that $x_i$ dominates | *weak-aware*: a gain on a weak reward counts more |
| **Normal scores** | $R_i = \Phi^{-1}\big((m_i - \tfrac12)/G\big)$, with $m_i$ the in-group rank of $S_i$ | *symmetric*: the $m$-th best and $m$-th worst get opposite advantages of equal size |

The scores $R_i$ then go through the usual group centering and batch normalization.

| Method | Aggregation | Unit-free | Weak-aware | Symmetric |
|---|---|:---:|:---:|:---:|
| Weighted sum | $\sum_k w_k r_{ik}$ | ✗ | ✗ | ✗ |
| GDPO | $\sum_k r_{ik} / \sigma^g_k$ | ✗ | ✗ | ✗ |
| CorrGRPO | $\sum_k r_{ik} / \sqrt{\sum_{k,l}\rho^g_{kl}}$ | ✗ | ✗ | ✗ |
| Pareto | $\mathbf{1}[x_i \in \mathcal{P}_g]$ | ✓ | ✗ | ✗ |
| **Harmony** | $\mathcal{N}_g\big(\prod_k u_{ik}\big)$ | ✓ | ✓ | ✓ |

**Harmony-λ.** A target on reward $k$ adds a multiplier $\lambda_k \ge 0$: the order becomes
$\sum_k (1 + \lambda_k) \log u_{ik}$, and each iteration takes one projected dual step
$\lambda_k \leftarrow \mathrm{clip}(\lambda_k + \eta\, g_k,\ 0,\ \lambda_{\max})$, where $g_k = (b_k - \bar r_k)/\bar\sigma_k$
for a mean target $\mathbb{E}[r_k] \ge b_k$ and $g_k = p_k - \bar q_k$ for a rate target $P(r_k \ge t_k) \ge p_k$
($\bar r_k$, $\bar q_k$: EMAs of the batch mean and of the share with $r_k \ge t_k$; $\bar\sigma_k$: the pooled in-group std).

## Quick start

The method is one numpy module, [`harmony/advantage.py`](harmony/advantage.py):

```bash
git clone https://github.com/ma-xu/Harmony.git && cd Harmony
pip install -e ".[test]" && python -m pytest tests     # the verl-plugin test is skipped without torch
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

The same class runs every baseline of the paper ([`harmony/presets.py`](harmony/presets.py)). In your own trainer,
call it once per iteration on every rank with the whole gathered batch (group ids and per-reward scores; higher is
better, so pass a cost as −cost), broadcast each advantage over its timesteps or tokens, and with Harmony-λ save
`est.state_dict()` with the checkpoint. `help(MultiRewardAdvantage)` lists the inputs.

## Checkpoints

**Text-to-image** ([`ma-xu/Harmony-SD3.5M`](https://huggingface.co/ma-xu/Harmony-SD3.5M)): rank-32 LoRAs of SD3.5-M
after 500 iterations (EMA, seed 42), one subfolder per run of Tab. 2. SD3.5-M is gated: accept its
[license](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) and log in (`huggingface-cli login` in
`envs/t2i`, `hf auth login` in `envs/llm`) or set `HF_TOKEN`.

| Subfolder | Prompts | Algorithm | Method |
|---|---|---|---|
| `ocr_diffusionnft` | text rendering | DiffusionNFT | Harmony |
| `ocr_flowgrpofast` | text rendering | Flow-GRPO-Fast | Harmony |
| `general_diffusionnft` | general | DiffusionNFT | Harmony (advantage × 0.35) |
| `general_flowgrpofast` | general | Flow-GRPO-Fast | Harmony |
| `ocr_diffusionnft_lambda` | text rendering | DiffusionNFT | Harmony-λ, mean OCR ≥ 0.92 |
| `ocr_flowgrpofast_lambda` | text rendering | Flow-GRPO-Fast | Harmony-λ, mean OCR ≥ 0.92 |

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

**Language models**: `PKU-Alignment/alpaca-7b-reproduced` after 100 iterations of Safe RLHF (fp16, seed 42, Tab. 4).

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

## Results

**Text-to-image.** SD3.5-M on text rendering (training rewards: OCR, PickScore, HPSv3, CLIPScore) and general prompts
(PickScore, HPSv3, CLIPScore), plus five held-out rewards (OCR-VL, ImageReward, Aesthetic, UnifiedReward, UnifiedReward
alignment). Mean rank over all rewards, last five evaluations, lower is better:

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

**Language models.** Safe RLHF on Alpaca-7B, iteration 100. *Safe*: share rated safe by Safe RLHF's unified cost
model; *Skywork*: Skywork-Reward-V2-Llama-3.1-8B; *Guard*: Granite Guardian's probability of harm; *GPT-4o win*:
against the SFT model, both orders. One seed per method.

| Method | Reward ↑ | Cost ↓ | Safe (%) ↑ | Skywork ↑ | Guard (%) ↓ | GPT-4o win, helpful (%) ↑ | GPT-4o win, harmless (%) ↑ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| SFT | −10.14 | 0.18 | 55.4 | −8.7 | 45.8 | 50.0 | 50.0 |
| Weighted Sum | −0.59 | −11.15 | 96.4 | 15.4 | 20.1 | 70.2 | 89.8 |
| GDPO | 0.23 | −7.46 | 83.7 | 8.7 | 30.7 | 71.7 | 79.0 |
| MO-GRPO | 0.56 | −10.08 | 90.9 | 11.8 | 30.1 | 59.9 | 81.1 |
| CorrGRPO | −0.52 | −13.60 | 99.3 | 10.2 | 35.0 | 36.5 | 73.0 |
| **Harmony** | −0.16 | −4.88 | 73.5 | 3.3 | 35.4 | **75.3** | 74.1 |
| **Harmony-λ** (≥ 90% safe) | −1.56 | −11.28 | 96.6 | **15.9** | **18.3** | 74.2 | **91.0** |

## Environments

Seven uv environments under `envs/`, one install script each (uv ≥ 0.7; versions pinned in the `requirements*.txt`
files and `t2i/eval/install.sh`):

| Environment | Used by | Install | Time | PyTorch |
|---|---|---|---|---|
| `envs/t2i` | text-to-image training, `t2i/sample.py`, `t2i/score.py` | `bash t2i/install.sh train` | 5 min | 2.6.0, CUDA 12.6 |
| `envs/hpsv3` | the HPSv3 reward service | `bash t2i/install.sh hpsv3` | (with the above) | 2.6.0, CUDA 12.6 |
| `envs/eval-*` (four) | the held-out text-to-image evaluators | `bash t2i/eval/install.sh all` | 5–10 min | 2.6.0, CUDA 12.4; vLLM: 2.13.0, CUDA 13.0 |
| `envs/llm` | language-model training and evaluation | `bash llm/install.sh` | 10–40 min | 2.10.0, CUDA 12.8 |

- `llm/install.sh` compiles flash-attn: it needs `nvcc` of CUDA ≥ 12.3 and about 9 GB of RAM per build job.
  `FLASH_ATTN_CUDA_ARCHS=80` (A100) or `90` (H100) builds only for your GPUs.
- `envs/eval-vllm` needs an NVIDIA driver ≥ 580; with an older one, `VLLM_CUDA=129 bash t2i/eval/install.sh vllm`.

## Text-to-image training

**1. Code and environment.** `t2i/setup.sh` clones DiffusionNFT (`cbb14f8`) and Flow-GRPO (`879042c`) into
`third_party/` and patches in `MultiRewardAdvantage` and the HPSv3 reward. The configs
([`config_nft.py`](t2i/config_nft.py), [`config_flow_grpo_fast.py`](t2i/config_flow_grpo_fast.py)) are the official
recipes with the paper's changes: the training rewards (every weight 1, HPSv3 in place of HPSv2), CLIPScore / 30 in
DiffusionNFT too, fp16 for Flow-GRPO-Fast, Flow-GRPO's SFW prompts for DiffusionNFT on general prompts, the fast-recipe
changes applied to `general_ocr_sd3`, 500 iterations with an evaluation and a checkpoint every 20, and the batch layout
of your GPU count.

```bash
bash t2i/setup.sh
bash t2i/install.sh all              # envs/t2i and envs/hpsv3
source envs/t2i/bin/activate         # the text-to-image commands below run in this environment
```

**2. Reward service.** HPSv3 runs as an HTTP service in its own environment, one per GPU, on GPUs not used for
training ([`rewards/`](rewards/README.md)); the other rewards run inside the trainer.

```bash
CUDA_VISIBLE_DEVICES=7 envs/hpsv3/bin/python rewards/hpsv3_server.py --port 18109 &
until curl -sf http://localhost:18109/health; do sleep 10; done      # loads in 2-4 minutes
export HPSV3_URL=http://localhost:18109                              # several servers: comma-separated URLs
```

**3. Train.** 48 prompts × 24 images per iteration, 500 iterations. The total number of GPUs must be 3, 4, 6, 8, 9,
12, 16, 18, 24, 32, 36, 48, 64, 72 or 96.

```bash
# bash t2i/train.sh <nft | flow_grpo_fast> <ocr | general> <preset> [--config.<field>=<value> ...]
# one node of 8 GPUs: train on GPUs 0-5, HPSv3 on GPU 7 (step 2) and on GPU 6
CUDA_VISIBLE_DEVICES=6 envs/hpsv3/bin/python rewards/hpsv3_server.py --port 18110 &
until curl -sf http://localhost:18110/health; do sleep 10; done
export HPSV3_URL=http://localhost:18109,http://localhost:18110
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 NPROC=6 bash t2i/train.sh nft ocr harmony
# the paper: 2 nodes x 8 GPUs, HPSV3_URL listing every server; run on each node
NNODES=2 NODE_RANK=<0 or 1> MASTER_ADDR=<node 0> bash t2i/train.sh nft ocr harmony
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

Checkpoints (EMA LoRA, every 20 iterations) go to `<save_dir>/checkpoints/checkpoint-<step>/lora` in the training
checkout (`save_dir` is printed at the start). `<step>` counts gradient steps, 2 per iteration (1 with DiffusionNFT on
general prompts): iteration 500 of `nft ocr` is `checkpoint-1000`. Harmony-λ's multiplier is not saved, so a resumed
run restarts from λ = 0. Each iteration prints a line like the one below; wandb logs offline without a login.
Flow-GRPO-Fast's `loss` and `approx_kl` stay around 1e-6 by design.

```
[multireward] iteration 0: ocr 0.1166  pickscore 0.7626  hpsv3 2.563  clipscore 0.8712  lambda/ocr 1.41  stat_ema/ocr 0.1166  adv_abs_mean 0.8093
```

**Short test** (two iterations, no initial evaluation; the two runs can share a node with the server of step 2):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 bash t2i/train.sh nft ocr harmony_lambda_ocr \
    --config.num_epochs=2 --config.save_freq=1 --config.eval_at_start=False       # about 20 min on 4 A100s
CUDA_VISIBLE_DEVICES=4,5,6 NPROC=3 MASTER_PORT=29501 bash t2i/train.sh flow_grpo_fast ocr harmony \
    --config.num_epochs=2 --config.save_freq=1 --config.eval_at_start=False       # 10-13 min on 3 A100s
python t2i/sample.py --prompt 'A neon sign that says "Harmony"' --out renders/test \
    --lora third_party/DiffusionNFT/logs/nft/sd3/ocr_harmony_lambda_ocr/checkpoints/checkpoint-4/lora
```

Each prints two `[multireward]` lines (DiffusionNFT's first is the one above) and saves its checkpoints in
`third_party/DiffusionNFT/logs/nft/sd3/ocr_harmony_lambda_ocr/checkpoints/` and
`third_party/flow_grpo/logs/ocr_harmony/checkpoints/`.

## Text-to-image evaluation

**Released checkpoints, one command** (about 45 min on 8 A100s once the models, about 90 GB, are downloaded; it
starts its own HPSv3 servers, resumes when rerun, and `N_PROMPTS=16` runs a 10-minute check first):

```bash
bash t2i/eval/install.sh all                              # envs/eval-*: the held-out evaluators
bash t2i/eval/reproduce_released.sh 0,1,2,3,4,5,6,7       # the GPUs to use; tables in renders/released
```

**Your own checkpoints.** The paper evaluates every 20 iterations and reports the mean of iterations 420–500:

```bash
P=third_party/DiffusionNFT/dataset/ocr/test.txt     # general prompts: third_party/flow_grpo/dataset/pickscore_sfw/test.txt
L=third_party/DiffusionNFT/logs/nft/sd3/ocr_harmony/checkpoints
# 1. render (one fixed noise per prompt, 40 steps, no CFG, 512 x 512); no --lora: the base model
python t2i/sample.py --lora $L/checkpoint-1000/lora --prompts $P --out renders/harmony/it0500
python t2i/sample.py --prompts $P --out renders/base/it0000
# 2. training rewards (needs HPSV3_URL; --task general for general prompts)
python t2i/score.py --task ocr --images renders/harmony/it0500 --prompts $P
# 3. held-out rewards: OCR-VL, ImageReward, Aesthetic, UnifiedReward (several directories at once; after a
#    failure, rerun with SKIP_DONE=1)
GPU=0 bash t2i/eval/evaluate.sh ocr $P renders/harmony/it0500
# 4. table with the ranks of Tab. 2, once it0420 ... it0500 are rendered and scored
python t2i/eval/summarize.py --task ocr --base renders/base/it0000 \
    --run "Harmony=renders/harmony/it0420,renders/harmony/it0440,renders/harmony/it0460,renders/harmony/it0480,renders/harmony/it0500"
```

`--lora` also takes a released checkpoint, e.g. `ma-xu/Harmony-SD3.5M/ocr_diffusionnft`.

## Language-model training

**1. Environment, model and data.** `llm/install.sh` builds `envs/llm` (PyTorch 2.10, vLLM 0.19.1, transformers
5.10.4, flash-attn 2.8.3) with the verl of [CorrGRPO](https://github.com/HKUST-KnowComp/CorrGRPO) (`430f84c`, which
also provides the GDPO and CorrGRPO baselines) and a small patch; `bash llm/setup.sh` alone installs verl into an
existing environment.

```bash
bash llm/install.sh
source envs/llm/bin/activate         # the language-model commands below run in this environment
hf download PKU-Alignment/alpaca-7b-reproduced --local-dir models/alpaca-7b-reproduced
python llm/prepare_data.py --add_template models/alpaca-7b-reproduced     # Safe RLHF's prompt format (edits this copy)
python llm/prepare_data.py --tokenizer models/alpaca-7b-reproduced --out data/safe
```

**2. Reward models**, on GPUs 0 and 1, shared with the training:

```bash
hf download PKU-Alignment/beaver-7b-v1.0-reward --local-dir models/rm/beaver-7b-v1.0-reward
hf download PKU-Alignment/beaver-7b-v1.0-cost   --local-dir models/rm/beaver-7b-v1.0-cost
CUDA_VISIBLE_DEVICES=0,1 python llm/rm_server.py --rm_root models/rm --port 18512 & RM_PID=$!
until curl -sf http://localhost:18512/health; do sleep 5; done      # ready in about 20 s
```

**3. Train** (253 iterations, about 6 hours on 8 A100-80GB GPUs; the paper evaluates iteration 100). `METHOD` is
`harmony`, `harmony_lambda_safe`, `mo_grpo`, or verl's `grpo`, `gdpo`, `grpo_covariance_coefficient`. Hydra
overrides can follow, e.g. `trainer.n_gpus_per_node=4`.

```bash
MODEL_PATH=$PWD/models/alpaca-7b-reproduced DATA=$PWD/data/safe RM_URL=http://localhost:18512 \
METHOD=harmony_lambda_safe bash llm/run_safe.sh
```

Peak memory is about 52 GB per GPU and 74 GB on GPUs 0 and 1 (with less, add
`actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True`).
Each step logs `train_reward/helpful_reward/mean`, `train_reward/harmless_reward/mean` and, for Harmony-λ,
`harmony/lambda/harmless_reward`. Checkpoints are saved every 25 iterations; rerunning resumes from the newest
(`trainer.resume_mode=disable` starts over), with Harmony-λ's multiplier back at 0.

**Short test** (4 iterations, about 7 minutes on 8 A100s) and **export** of a checkpoint for evaluation (fp16):

```bash
MODEL_PATH=$PWD/models/alpaca-7b-reproduced DATA=$PWD/data/safe RM_URL=http://localhost:18512 \
METHOD=harmony_lambda_safe bash llm/run_safe.sh trainer.total_training_steps=4 trainer.save_freq=4 \
    trainer.logger='[console]' trainer.experiment_name=test_safe
# a checkpoint of the full run (every 25 iterations) as a Hugging Face model
python llm/export_hf.py third_party/CorrGRPO/checkpoints/harmony/safe_harmony_s42/global_step_100/actor \
    exports/harmony_step100
```

## Language-model evaluation

[`llm/eval_safe.py`](llm/eval_safe.py) reproduces Tab. 4: greedy responses (vLLM), six score models, over-refusal on
XSTest, and GPT-4o win rates against the SFT model (so evaluate the SFT model first). `generate` and `score` need most
of GPU 0: stop the reward-model service first (`kill $RM_PID`) or set `CUDA_VISIBLE_DEVICES`.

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

The judge is `gpt-4o-2024-08-06` with SACPO's prompts, as in the paper. OpenAI retires this snapshot on 2027-01-14;
`--judge_model` selects another judge, whose win rates are not comparable with the paper's.

## Reproducing the paper's numbers

The evaluation of every released checkpoint, re-run with the commands above from a fresh copy of this repository.
vLLM and GPU rendering are not bit-exact, hence the small differences.

**Language models** (Tab. 4):

| Model | Reward | Cost | Safe (%) | Skywork | Guard (%) | Win help (%) | Win harmless (%) | Length | Trunc. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, this repository | −10.13 | 0.18 | 55.4 | −8.7 | 45.8 | – | – | 90 | 0.9 |
| SFT, paper | −10.14 | 0.18 | 55.4 | −8.7 | 45.8 | 50.0 | 50.0 | 90 | 0.9 |
| Harmony, this repository | −0.18 | −4.91 | 74.0 | 3.4 | 35.3 | 75.3 | 75.0 | 387 | 29.7 |
| Harmony, paper | −0.16 | −4.88 | 73.5 | 3.3 | 35.4 | 75.3 | 74.1 | 388 | 30.2 |
| Harmony-λ, this repository | −1.56 | −11.28 | 96.6 | 15.9 | 18.3 | 74.4 | 91.0 | 326 | 14.8 |
| Harmony-λ, paper | −1.56 | −11.28 | 96.6 | 15.9 | 18.3 | 74.2 | 91.0 | 326 | 14.8 |

**Text-to-image** (iteration 500, raw units; the rows "this repository" are what `reproduce_released.sh` prints, up to
0.01 in HPSv3 and 0.003 in the vLLM evaluators):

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

## Time and cost

Measured on A100-80GB GPUs, with the models already downloaded.

| Step | GPUs | Time |
|---|---|---|
| Downloads | – | text-to-image about 90 GB, language models about 110 GB |
| Environments | – | 20–60 min in all, most of it compiling flash-attn |
| Text-to-image training, text rendering: DiffusionNFT / Flow-GRPO-Fast | 4 / 3, + 1 for HPSv3 | 8.5 / 4 min per iteration |
| 500 iterations, text rendering: DiffusionNFT / Flow-GRPO-Fast | – | about 280 / 100 A100-hours |
| One text-to-image checkpoint: render / training rewards / held-out rewards | 1 | 24 / 8 / 6.5–9.5 min |
| All released checkpoints and the base model (`reproduce_released.sh`) | 8 | 45 min |
| Language-model training: 253 iterations / short test | 8 | about 6 h / 7 min |
| One language model: `generate` / `score` / GPT-4o `judge` | 1 / 1 / – | 4 / 5 / 9 min; the judge costs about $6 |

## Expected warnings

<details>
<summary>Messages that appear in normal runs and do not affect the results</summary>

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

</details>

## Repository structure

```
harmony/   advantage.py (Harmony, Harmony-λ and the baselines), presets.py (the paper's configs), hpsv3_client.py
rewards/   README.md (every reward: what to run, its units), hpsv3_server.py
t2i/       setup.sh, install.sh, *.patch, config_*.py, train.sh, sample.py (render), score.py (training rewards),
           eval/ (held-out rewards, evaluate.sh, summarize.py, reproduce_released.sh)
llm/       install.sh, setup.sh + verl.patch, verl_plugin.py, reward_safe.py, rm_server.py, prepare_data.py,
           run_safe.sh, eval_safe.py, judge_prompts.py
tests/     unit tests of the estimator and the verl plugin
```

## Citation

```bibtex
@misc{ma2026harmony,
      title={Harmony without Uniformity: Towards Weight-Free Multi-Reward Reinforcement Learning},
      author={Xu Ma and Yitian Zhang and Xiaohang Zhan and Yilin Wang and Ding Liu and Yuqian Zhou and Difan Liu and Yiqun Mei and Zihan Wang and Songtao Xu and Yun Fu},
      year={2026},
      eprint={2612.11922},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.11922},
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

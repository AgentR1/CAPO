<h1 align="center">CAPO: Critic-Guided Action-Aligned Policy Optimization<br>for Advancing LLM Agent Capabilities</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2604.18401"><img src="https://img.shields.io/badge/arXiv-2604.18401-b31b1b" alt="arXiv 2604.18401"></a>
  <a href="https://arxiv.org/abs/2604.18401v6"><img src="https://img.shields.io/badge/AAAI-2027-2563eb" alt="AAAI 2027"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2604.18401v6">📄 Paper</a> ·
  <a href="data/Agent-R1-data-README.md">📦 Dataset Guide</a>
</p>

## 📰 News

- **December 23, 2026** · CAPO training code and [examples](examples/) are available.
- **December 16, 2026** · The [v6 paper revision](https://arxiv.org/abs/2604.18401v6) is available.
- **December 2, 2026** · CAPO was accepted at **AAAI 2027**.

## 🌟 Overview

**CAPO** is a critic-guided reinforcement learning method for multi-turn LLM agents. At each turn, the agent uses its current observation and interaction history to generate a response, which can include reasoning and a tool call. The environment processes that response and returns feedback for the next turn. CAPO aligns credit assignment and policy updates with these interaction steps. The critic estimates the state value before each decision, and the actor updates the policy at the level of complete responses. This gives individual decisions their own learning signal, even when the task provides a reward only at the end of a trajectory.

![Overview of CAPO, including action boundaries, critic-guided credit assignment, and the length-calibrated policy ratio](assets/capo-overview.png)

<details>
<summary>Full Abstract</summary>

Reinforcement learning (RL) has become a key technique for improving the agentic capabilities of large
language models (LLMs). Although critic-free methods such as GRPO are increasingly popular, we argue that
critic-based methods remain well suited to long-horizon agentic tasks because their critic models can
assess each state and assign credit to different decisions. However, representative critic-based methods
such as PPO still organize value estimation, credit assignment, and policy updates at token granularity,
whereas the environment state changes only after the agent completes an action. In this work, we propose
CAPO, a critic-guided action-aligned policy optimization method designed to mitigate the mismatch between
optimization and decision granularity. CAPO introduces two key designs. First, it estimates the state
value at action boundaries using a critic model and assigns the advantage to the complete action rather
than individual tokens. Second, CAPO introduces a novel action-aware policy ratio that aggregates token
ratios within each action with length calibration to reduce length-dependent effects on policy updates.
These two designs achieve action-specific credit assignment and consistent policy updates while remaining
compatible with token-level gradient computation. Experiments across multi-hop QA, academic paper search,
and text-world action tasks show that CAPO outperforms a range of RL methods. Further analyses
demonstrate the effectiveness of both action-aligned designs in improving multi-turn RL training. We hope
this work provides a practical path for training more capable LLM agents.

</details>

## ⚙️ Key Features

**Why optimize complete actions?**

A search tool runs after the agent finishes generating the tool call and its arguments. The search result then becomes part of the next observation. The complete call is the decision that changes the environment state.

![Comparison of complete agent actions and token-wise policy optimization](assets/capo-granularity.png)

- **Action-level credit assignment.** The critic estimates the state value before each action. Generalized advantage estimation (GAE) runs across interaction steps and gives the tokens in each action a shared advantage.
- **Length-calibrated policy ratio.** CAPO centers token log-ratios using the batch mean, divides their sum by the square root of action length, and adds the mean back. Each action receives one weight and one clipping decision.
- **Token-level gradients.** The action-level objective backpropagates through the log-probabilities of the generated tokens.

## 🚀 Quick Start

### 1. Environment

Use a Linux CUDA environment for veRL with Python 3.10, PyTorch 2.8, vLLM 0.11, and a matching FlashAttention build. Install the veRL checkout included in this repository and the ALFWorld runtime. See the [vLLM installation guide](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html) and [dependency versions](requirements.txt).

```bash
git clone https://github.com/AgentR1/CAPO.git
cd CAPO
python -m pip install --no-deps -e ./verl
python -m pip install 'alfworld==0.4.2' 'textworld==1.7.0'
```

### 2. Data and model

Place `train.parquet`, `valid_seen.parquet`, `valid_unseen.parquet`, and `games.zip` in `data/alfworld/`, then unpack the game files. The launcher uses `Qwen/Qwen3-4B-Instruct-2507` by default. Set `ALFWORLD_MODEL_PATH` to use a local checkpoint. [Dataset download instructions](data/Agent-R1-data-README.md#download)

```bash
unzip data/alfworld/games.zip -d data/alfworld
```

### 3. Train and evaluate

Inspect the configuration, then start training with periodic evaluation on four GPUs. The command below uses console logging.

```bash
bash examples/alfworld/run_capo.sh --cfg job

bash examples/alfworld/run_capo.sh \
  'trainer.logger=["console"]' \
  actor_rollout_ref.rollout.trace.backend=null
```

Explore the training scripts for [HotpotQA](examples/hotpotqa/run_capo.sh), [PaperSearch](examples/papersearch/run_capo.sh), [WebShop](examples/webshop/run_capo.sh), and [ScienceWorld](examples/scienceworld/run_capo.sh).

## 📊 Performance

CAPO leads the compared methods on all metrics in Table 1 for both Qwen3-1.7B and Qwen3-4B-Instruct-2507.

![Table 1 comparing CAPO and baselines on HotpotQA, 2Wiki, MuSiQue, RealResearchQuery, ALFWorld, and WebShop](assets/capo-main-results.png)

*Table 1 from the CAPO paper. Main results across multi-hop QA, academic paper search, ALFWorld, and WebShop.*

<details>
<summary>Ablation and training dynamics</summary>

Removing either action-level credit assignment or action-aware policy updates reduces performance across the four benchmarks.

![CAPO ablations on HotpotQA, RealResearchQuery, ALFWorld, and WebShop](assets/capo-ablation.png)

Training curves compare reward and critic loss on HotpotQA and ALFWorld.

![Training reward and critic loss curves for CAPO and baselines](assets/capo-training-dynamics.png)

</details>

## Acknowledgement

CAPO builds on [Agent-R1](https://github.com/AgentR1/Agent-R1) for multi-turn agent training, [veRL](https://github.com/verl-project/verl) for distributed reinforcement learning, and [vLLM](https://github.com/vllm-project/vllm) for rollout generation.

## 🔖 Citation

```bibtex
@inproceedings{wang2027capo,
  title     = {{CAPO}: Critic-Guided Action-Aligned Policy Optimization for Advancing {LLM} Agent Capabilities},
  author    = {Wang, Daoyu and Li, Qingchuan and Cheng, Mingyue and Yu, Shuo and Ouyang, Jie
               and Liu, Chunli and Wang, Shijin and Liu, Qi and Chen, Enhong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

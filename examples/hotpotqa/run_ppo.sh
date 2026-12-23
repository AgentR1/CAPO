#!/usr/bin/env bash
set -euo pipefail
set -x

# 4 GPUs: training + vLLM use 0–3; each of the 4 agent workers runs BGE on its own GPU (cuda:0..3).
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export HOTPOTQA_EMBEDDING_PER_WORKER_GPU=${HOTPOTQA_EMBEDDING_PER_WORKER_GPU:-1}
export VLLM_USE_V1=1
export HYDRA_FULL_ERROR=1

PROJECT_DIR="$(pwd)"
CONFIG_PATH="$PROJECT_DIR/recipe/hotpotqa/base_faiss_cpu.yaml"
export HOTPOTQA_DATA_ROOT="${HOTPOTQA_DATA_ROOT:-$PROJECT_DIR/data/corpus/hotpotqa}"
export HOTPOTQA_CORPUS_DATA_ROOT="${HOTPOTQA_CORPUS_DATA_ROOT:-$PROJECT_DIR/data/corpus/hotpotqa_corpus}"

HOTPOTQA_MODEL_PATH=${HOTPOTQA_MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}

# Length budget (vs. Agent-R1-legacy `run_ppo_hotpotqa.sh`; semantics differ):
# - Legacy: multi-turn tokens concatenated into one trajectory → data.max_prompt_length=8192, full response=8192,
#   per-turn max_response_length_single_turn=1024.
# - This script (ARFT AgentFlow): each step rebuilds the prompt + one generate per step; the user block adds a
#   "Recent tool / format issues" section, so we use a larger prompt budget; per-step response matches legacy 1024
#   to reduce <tool_call> JSON truncation at max_tokens.

TRAIN_PATH="${HOTPOTQA_TRAIN_PATH:-$PROJECT_DIR/data/corpus/hotpotqa/train.parquet}"
VAL_PATH="${HOTPOTQA_VAL_PATH:-$PROJECT_DIR/data/corpus/hotpotqa/validation.parquet}"
# Training-time validation is deliberately in-domain only.
VAL_FILES="[\"$VAL_PATH\"]"

PROJECT_NAME="${PROJECT_NAME:-HotpotQA_ARFT}"
RUN_TIMESTAMP="$(date -u +%Y%m%d_%H%M%S)"
EXP_NAME="${EXP_NAME:-hotpotqa_ppo}"
VAL_DUMP_DIR="${HOTPOTQA_VAL_DUMP_DIR:-$PROJECT_DIR/outputs/hotpotqa_validation/$EXP_NAME}"
ROLLOUT_DUMP_DIR="${HOTPOTQA_ROLLOUT_DUMP_DIR:-$PROJECT_DIR/outputs/hotpotqa_rollout/$EXP_NAME}"
CHECKPOINT_DIR="${HOTPOTQA_CHECKPOINT_DIR:-$PROJECT_DIR/checkpoints/$PROJECT_NAME/$EXP_NAME}"
mkdir -p "$CHECKPOINT_DIR"

python3 -m agent_r1.main_agent_ppo \
    algorithm.adv_estimator=token_gae \
    data.train_files="$TRAIN_PATH" \
    data.val_files="$VAL_FILES" \
    data.train_batch_size=256 \
    data.max_prompt_length=10240 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="$HOTPOTQA_MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.agent.agent_flow_config_path="$CONFIG_PATH" \
    actor_rollout_ref.rollout.agent.num_workers=4 \
    actor_rollout_ref.rollout.agent.default_agent_flow=hotpotqa_agent \
    actor_rollout_ref.rollout.trace.token2text=True \
    actor_rollout_ref.rollout.trace.max_samples_per_step_per_worker=5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    critic.model.path="$HOTPOTQA_MODEL_PATH" \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=True \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_micro_batch_size_per_gpu=4 \
    critic.model.fsdp_config.param_offload=True \
    critic.model.fsdp_config.optimizer_offload=True \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.99 \
    reward_model.enable=False \
    custom_reward_function.path=recipe/hotpotqa/reward_fn.py \
    custom_reward_function.name=compute_score \
    trainer.critic_warmup=0 \
    trainer.logger='["console","swanlab"]' \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXP_NAME" \
    trainer.validation_data_dir="$VAL_DUMP_DIR" \
    trainer.rollout_data_dir="$ROLLOUT_DUMP_DIR" \
    trainer.default_local_dir="$CHECKPOINT_DIR" \
    trainer.resume_mode=auto \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.val_before_train=True \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.max_critic_ckpt_to_keep=2 \
    trainer.total_epochs=10 "$@"

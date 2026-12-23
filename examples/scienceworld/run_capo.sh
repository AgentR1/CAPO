#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
export EXP_NAME="${EXP_NAME:-scienceworld_capo}"

cd "$ROOT_DIR"
exec bash "$SCRIPT_DIR/run_ppo.sh" \
    algorithm.adv_estimator=gae \
    algorithm.gamma=0.99 \
    algorithm.lam=1.0 \
    algorithm.use_kl_in_reward=False \
    actor_rollout_ref.actor.policy_loss.loss_mode=capo \
    actor_rollout_ref.actor.clip_ratio_low=0.001 \
    actor_rollout_ref.actor.clip_ratio_high=0.001 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    "$@"

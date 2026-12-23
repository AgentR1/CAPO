"""CAPO policy updates using veRL's FSDP actor forwards and optimizer."""

import torch
import torch.distributed as dist

from agent_r1.policy_losses import masked_action_log_ratios
from agent_r1.workers.ppo_batching import split_micro_batches
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_corr_metrics_from_logprobs
from verl.utils.device import get_device_id, get_device_name
from verl.utils.py_functional import append_to_dict
from verl.workers.actor.dp_actor import DataParallelPPOActor


class CAPODataParallelPPOActor(DataParallelPPOActor):
    @torch.no_grad()
    def _action_batch_statistics(self, micro_batches, temperature, device):
        accelerator_ids = [] if device.type == "cpu" else [get_device_id()]
        statistics = torch.zeros(3, device=device)
        # Replay the forwards with gradients after collecting detached statistics.
        # Preserve the RNG so both forwards see the same dropout samples.
        with torch.random.fork_rng(devices=accelerator_ids, device_type=device.type):
            for micro_batch in micro_batches:
                inputs = {**micro_batch.batch.to(device), **micro_batch.non_tensor_batch}
                _, log_prob = self._forward_micro_batch(inputs, temperature=temperature)
                mask = inputs["response_mask"].bool()
                log_ratios = masked_action_log_ratios(log_prob, inputs["old_log_probs"], mask)
                statistics += torch.stack((log_ratios.sum(), mask.sum(), mask.any(dim=-1).sum()))

        world_size = 1
        if dist.is_initialized():
            dist.all_reduce(statistics)
            world_size = dist.get_world_size()
        log_ratio_sum, token_count, action_count = statistics.unbind()
        # Ulysses peers see the same actions and contribute duplicate counts.
        # The world-size multiplier also accounts for FSDP's gradient averaging.
        return {
            "log_ratio_mean": log_ratio_sum / token_count.clamp_min(1),
            "action_loss_weight": world_size / action_count.clamp_min(1),
        }

    def update_policy(self, data: DataProto):
        self.actor_module.train()
        config = self.config
        temperature = data.meta_info["temperature"]
        device = torch.device(get_device_name())
        policy_loss_fn = get_policy_loss_fn("capo")
        calculate_entropy = config.calculate_entropy or config.entropy_coeff != 0
        batch_keys = [
            "input_ids",
            "attention_mask",
            "position_ids",
            "responses",
            "response_mask",
            "old_log_probs",
            "advantages",
        ]
        if config.use_kl_loss:
            batch_keys.append("ref_log_prob")
        non_tensor_keys = ["multi_modal_inputs"] if "multi_modal_inputs" in data.non_tensor_batch else []
        data = data.select(batch_keys=batch_keys, non_tensor_batch_keys=non_tensor_keys)
        mini_batches = data.split(config.ppo_mini_batch_size)
        metrics = {"actor/pg_loss": 0.0, "actor/kl_loss": 0.0}

        for _ in range(config.ppo_epochs):
            for mini_batch in mini_batches:
                micro_batches = split_micro_batches(mini_batch, config, self.ulysses_sequence_parallel_size)
                self.actor_optimizer.zero_grad()
                batch_statistics = self._action_batch_statistics(micro_batches, temperature, device)

                for micro_batch in micro_batches:
                    inputs = {**micro_batch.batch.to(device), **micro_batch.non_tensor_batch}
                    mask = inputs["response_mask"]
                    old_log_prob = inputs["old_log_probs"]
                    entropy, log_prob = self._forward_micro_batch(
                        inputs, temperature=temperature, calculate_entropy=calculate_entropy
                    )
                    loss, micro_metrics = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=inputs["advantages"],
                        response_mask=mask,
                        config=config,
                        **batch_statistics,
                    )
                    metrics["actor/pg_loss"] += loss.detach().item()

                    if mask.any():
                        scale = len(micro_batch) / config.ppo_mini_batch_size
                        micro_metrics.update(compute_rollout_corr_metrics_from_logprobs(log_prob, old_log_prob, mask))
                        if entropy is not None:
                            entropy_loss = agg_loss(entropy, mask, config.loss_agg_mode)
                            micro_metrics["actor/entropy"] = entropy_loss.detach().item()
                            loss = loss - scale * config.entropy_coeff * entropy_loss
                        if config.use_kl_loss:
                            kld = kl_penalty(log_prob, inputs["ref_log_prob"], config.kl_loss_type)
                            kl_loss = agg_loss(kld, mask, config.loss_agg_mode) * scale
                            loss = loss + config.kl_loss_coef * kl_loss
                            metrics["actor/kl_loss"] += kl_loss.detach().item()
                            micro_metrics["actor/kl_coef"] = config.kl_loss_coef

                    if self.scaler is not None:
                        loss = self.scaler.scale(loss)
                    loss.backward()
                    append_to_dict(metrics, micro_metrics)

                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        self.actor_optimizer.zero_grad()
        return metrics

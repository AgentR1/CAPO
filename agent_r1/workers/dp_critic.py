"""CAPO critic update with masked action boundaries."""

import torch

from agent_r1.workers.ppo_batching import split_micro_batches
from verl import DataProto
from verl.trainer.ppo.core_algos import compute_value_loss
from verl.utils.device import get_device_name
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_functional import masked_mean
from verl.workers.critic.dp_critic import DataParallelPPOCritic


class CAPODataParallelPPOCritic(DataParallelPPOCritic):
    def update_critic(self, data: DataProto):
        self.critic_module.train()
        config = self.config
        device = torch.device(get_device_name())
        batch_keys = ["input_ids", "attention_mask", "position_ids", "responses", "response_mask", "values", "returns"]
        non_tensor_keys = ["multi_modal_inputs"] if "multi_modal_inputs" in data.non_tensor_batch else []
        data = data.select(batch_keys=batch_keys, non_tensor_batch_keys=non_tensor_keys)
        mini_batches = data.split(config.ppo_mini_batch_size)
        metrics = {"critic/vf_loss": 0.0}

        for _ in range(config.ppo_epochs):
            for mini_batch in mini_batches:
                micro_batches = split_micro_batches(mini_batch, config, self.ulysses_sequence_parallel_size)
                self.critic_optimizer.zero_grad()
                for micro_batch in micro_batches:
                    inputs = {**micro_batch.batch.to(device), **micro_batch.non_tensor_batch}
                    mask = inputs["response_mask"]
                    vpreds = self._forward_micro_batch(inputs)
                    if mask.any():
                        loss, clip_fraction = compute_value_loss(
                            vpreds=vpreds,
                            values=inputs["values"],
                            returns=inputs["returns"],
                            response_mask=mask,
                            cliprange_value=config.cliprange_value,
                            loss_agg_mode=config.loss_agg_mode,
                        )
                        loss = loss * (len(micro_batch) / config.ppo_mini_batch_size)
                        metrics["critic/vf_loss"] += loss.detach().item()
                        append_to_dict(
                            metrics,
                            {
                                "critic/vf_clipfrac": clip_fraction.detach().item(),
                                "critic/vpred_mean": masked_mean(vpreds, mask).detach().item(),
                            },
                        )
                    else:
                        # Keep FSDP backward collectives aligned even on an all-padding micro-batch.
                        loss = vpreds.masked_fill(~mask.bool(), 0).sum()
                    loss.backward()

                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"critic/grad_norm": grad_norm.detach().item()})

        self.critic_optimizer.zero_grad()
        return metrics

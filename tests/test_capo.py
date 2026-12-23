import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from agent_r1.policy_losses import compute_policy_loss_capo
from agent_r1.workers.dp_actor import CAPODataParallelPPOActor
from agent_r1.workers.dp_critic import CAPODataParallelPPOCritic
from verl import DataProto

CLIP = 0.001


def _actions():
    log_ratios = torch.tensor(
        [
            [0.004, 9, 9, 9],
            [-0.006, -0.004, -0.005, -0.005],
            [-0.006, 9, -0.005, 9],
            [0.002, 0.003, 0.002, 9],
            [9, 9, 9, 9],
            [-9, -9, -9, -9],
            [0.001, 0.002, 9, 9],
            [-9, -9, -9, -9],
        ]
    )
    mask = log_ratios.abs() < 1
    advantages = torch.tensor([-1.0, 2.0, -0.6, 1.5, 0.0, 0.0, -0.75, 0.0])
    return log_ratios, mask, advantages[:, None].expand_as(log_ratios)


def _reference(log_ratios, mask, advantages):
    mean = log_ratios[mask].mean().item()
    action_count = int(mask.any(dim=-1).sum())
    gradient = torch.zeros_like(log_ratios)
    objective = 0.0
    clipped_count = 0
    for row in range(len(mask)):
        tokens = log_ratios[row, mask[row]].tolist()
        if not tokens:
            continue
        advantage = advantages[row, 0].item()
        length = len(tokens)
        ratio = math.exp(mean + sum(token - mean for token in tokens) / math.sqrt(length))
        clipped_ratio = max(1 - CLIP, min(ratio, 1 + CLIP))
        if advantage * clipped_ratio < advantage * ratio:
            clipped_count += 1
        else:
            gradient[row, mask[row]] = -advantage * ratio / (action_count * math.sqrt(length))
        objective -= min(advantage * ratio, advantage * clipped_ratio) / action_count
    return objective, gradient, clipped_count / action_count


def test_capo_formula_gradient_and_clipping():
    log_ratios, mask, advantages = _actions()
    old_log_prob = torch.full_like(log_ratios, -2.0, requires_grad=True)
    log_prob = (old_log_prob.detach() + log_ratios).masked_fill(~mask, torch.nan).requires_grad_()
    config = SimpleNamespace(clip_ratio_low=CLIP, clip_ratio_high=CLIP)
    loss, metrics = compute_policy_loss_capo(old_log_prob, log_prob, advantages, mask, config=config)
    loss.backward()

    expected_loss, expected_gradient, expected_clip_fraction = _reference(log_ratios, mask, advantages)
    assert loss.item() == pytest.approx(expected_loss, abs=1e-7)
    assert metrics["actor/pg_clipfrac"] == pytest.approx(expected_clip_fraction)
    assert 0.0 < expected_clip_fraction < 1.0
    torch.testing.assert_close(log_prob.grad, expected_gradient)
    assert old_log_prob.grad is None


class _ToyActor(CAPODataParallelPPOActor):
    def __init__(self, log_prob, local_batch_size):
        self.actor_module = torch.nn.Embedding.from_pretrained(log_prob.clone(), freeze=False)
        self.actor_optimizer = torch.optim.SGD(self.actor_module.parameters(), lr=1.0)
        self.scaler = None
        self.ulysses_sequence_parallel_size = 1
        self.config = SimpleNamespace(
            ppo_mini_batch_size=local_batch_size,
            ppo_micro_batch_size_per_gpu=2,
            ppo_epochs=1,
            use_dynamic_bsz=False,
            use_kl_loss=True,
            kl_loss_type="low_var_kl",
            kl_loss_coef=0.001,
            entropy_coeff=0,
            calculate_entropy=False,
            loss_agg_mode="seq-mean-token-mean",
            clip_ratio_low=CLIP,
            clip_ratio_high=CLIP,
        )

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False):
        return None, self.actor_module(micro_batch["input_ids"][:, 0])

    def _optimizer_step(self):
        grad = self.actor_module.weight.grad
        if dist.is_initialized():
            dist.all_reduce(grad)
            grad.div_(dist.get_world_size())
        self.actor_optimizer.step()
        return grad.norm()


def _check_split_update(rank, world_size, init_method=None):
    if world_size > 1:
        dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
    try:
        log_ratios, mask, advantages = _actions()
        old_log_prob = torch.full_like(log_ratios, -2.0)
        log_prob = old_log_prob + log_ratios
        local_batch_size = len(mask) // world_size
        rows = slice(rank * local_batch_size, (rank + 1) * local_batch_size)
        actor = _ToyActor(log_prob, local_batch_size)
        batch = DataProto.from_dict(
            tensors={
                "input_ids": torch.arange(len(mask))[:, None][rows],
                "responses": torch.zeros_like(mask[rows], dtype=torch.long),
                "position_ids": torch.zeros_like(mask[rows], dtype=torch.long),
                "attention_mask": mask[rows].long(),
                "response_mask": mask[rows].long(),
                "old_log_probs": old_log_prob[rows],
                "rollout_log_probs": old_log_prob[rows],
                "ref_log_prob": log_prob[rows],
                "advantages": advantages[rows],
            },
            meta_info={"temperature": 1.0},
        )
        with patch("agent_r1.workers.dp_actor.get_device_name", return_value="cpu"):
            metrics = actor.update_policy(batch)
        loss = torch.tensor(metrics["actor/pg_loss"])
        if world_size > 1:
            dist.all_reduce(loss)
            loss.div_(world_size)
        expected_loss, expected_gradient, _ = _reference(log_ratios, mask, advantages)
        assert loss.item() == pytest.approx(expected_loss, abs=1e-7)
        assert metrics["actor/kl_loss"] == pytest.approx(0.0)
        torch.testing.assert_close(actor.actor_module.weight, log_prob - expected_gradient)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


def test_capo_accumulation_matches_full_batch():
    _check_split_update(0, 1)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_capo_two_rank_update_matches_full_batch(tmp_path):
    mp.spawn(_check_split_update, args=(2, f"file://{tmp_path / 'gloo'}"), nprocs=2)


class _ToyCritic(CAPODataParallelPPOCritic):
    def __init__(self, values):
        self.critic_module = torch.nn.Embedding.from_pretrained(values.clone(), freeze=False)
        self.critic_optimizer = torch.optim.SGD(self.critic_module.parameters(), lr=1.0)
        self.ulysses_sequence_parallel_size = 1
        self.config = SimpleNamespace(
            ppo_mini_batch_size=len(values),
            ppo_micro_batch_size_per_gpu=2,
            ppo_epochs=1,
            use_dynamic_bsz=False,
            loss_agg_mode="seq-mean-token-mean",
            cliprange_value=0.2,
        )

    def _forward_micro_batch(self, micro_batch):
        return self.critic_module(micro_batch["input_ids"][:, 0])

    def _optimizer_step(self):
        grad_norm = self.critic_module.weight.grad.norm()
        self.critic_optimizer.step()
        return grad_norm


def test_capo_critic_skips_all_padding_micro_batch():
    values = torch.tensor([[0.25, 0.0], [0.5, 0.0], [0.75, 0.0], [1.0, 0.0]])
    mask = torch.tensor([[1, 0], [1, 0], [0, 0], [0, 0]])
    critic = _ToyCritic(values)
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.arange(len(values))[:, None],
            "attention_mask": torch.ones_like(mask),
            "position_ids": torch.zeros_like(mask),
            "responses": torch.zeros_like(mask),
            "response_mask": mask,
            "values": values,
            "returns": torch.ones_like(values),
        }
    )
    with patch("agent_r1.workers.dp_critic.get_device_name", return_value="cpu"):
        metrics = critic.update_critic(batch)

    torch.testing.assert_close(critic.critic_module.weight, values + mask * (1 - values) / len(values))
    assert metrics["critic/vf_loss"] == pytest.approx((1 - values[mask.bool()]).square().sum().item() / 8)

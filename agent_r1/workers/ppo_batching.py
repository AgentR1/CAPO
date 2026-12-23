"""Micro-batch construction shared by Agent-R1's CAPO updates."""

from verl.utils.seqlen_balancing import prepare_dynamic_batch


def split_micro_batches(mini_batch, config, sequence_parallel_size):
    if config.use_dynamic_bsz:
        max_token_len = config.ppo_max_token_len_per_gpu * sequence_parallel_size
        micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
        return micro_batches
    return mini_batch.split(config.ppo_micro_batch_size_per_gpu)

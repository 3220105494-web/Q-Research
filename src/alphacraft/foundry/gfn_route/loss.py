"""Trajectory Balance loss for GFlowNet training.

TBal: (logZ + Σ log P_F - log R - Σ log P_B)²

This objective ensures the GFN samples factor expressions with
probability proportional to their IC reward.
"""

import torch
from torch import Tensor


def trajectory_balance_loss(
    logZ: Tensor,
    forward_logprobs: Tensor,
    backward_logprobs: Tensor,
    log_reward: Tensor,
) -> Tensor:
    """Compute Trajectory Balance loss.

    Args:
        logZ: scalar, learnable partition function
        forward_logprobs: (batch,) sum of log P_F along trajectory
        backward_logprobs: (batch,) sum of log P_B along trajectory
        log_reward: (batch,) log of reward for each completed expression

    Returns:
        scalar loss
    """
    residual = logZ + forward_logprobs - log_reward - backward_logprobs
    return (residual ** 2).mean()


def compute_backward_logprobs(
    model,
    trajectory: list[Tensor],
    actions: list[int],
) -> Tensor:
    """Compute backward policy log-probabilities for a completed trajectory.

    P_B(action_{t-1} | state_t): given current state, probability of the
    action that transitioned from the previous state.

    For simplicity during initial training, uses the model's backward head
    evaluated at state_t with the actual previous action as target.

    Args:
        model: TBModel instance
        trajectory: list of (1, seq_len) state tensors, one per step
        actions: list of action indices taken at each step

    Returns:
        scalar: sum of log P_B along trajectory
    """
    import torch

    logprobs = []
    for t in range(1, len(trajectory)):
        s_t = trajectory[t]
        _, b_logits = model(s_t)
        b_logits = b_logits.squeeze(0)  # (num_actions,)
        b_log_probs = torch.log_softmax(b_logits, dim=-1)
        prev_action = actions[t - 1]
        if 0 <= prev_action < len(b_log_probs):
            logprobs.append(b_log_probs[prev_action])
        else:
            logprobs.append(torch.tensor(0.0, device=b_logits.device))

    if not logprobs:
        return torch.tensor(0.0)
    return torch.stack(logprobs).sum()

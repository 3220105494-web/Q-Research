"""GFNExplorer — GFlowNet-based factor discovery loop.

Samples diverse factor expressions, evaluates IC reward, and trains
the GFN to sample proportionally to reward.
"""

import logging
from typing import Callable, Optional

import torch

from alphacraft.expression.parser import ExpressionParser
from alphacraft.memory.zoo import FactorZoo
from .env import AlphaGFN
from .model import TBModel
from .loss import trajectory_balance_loss, compute_backward_logprobs

logger = logging.getLogger(__name__)


class GFNExplorer:
    """GFlowNet factor explorer — diversity-driven alpha discovery.

    Complements the LLM route by sampling expressions from regions
    of the expression space the LLM might not consider.
    """

    def __init__(
        self,
        env: AlphaGFN,
        model: TBModel,
        zoo: FactorZoo,
        parser: ExpressionParser,
        device: str = "cpu",
    ):
        self.env = env
        self.model = model.to(device)
        self.zoo = zoo
        self.parser = parser
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def explore(
        self,
        backtest_fn: Callable[[str], dict],
        n_episodes: int = 1000,
        batch_size: int = 32,
        temperature: float = 1.0,
        seed_expressions: Optional[list[str]] = None,
    ) -> list[str]:
        """Run GFN exploration.

        Parameters
        ----------
        backtest_fn: Callable
            Function that takes expression string → dict with ic key.
        n_episodes: int
            Number of trajectories to sample.
        batch_size: int
            Training batch size.
        temperature: float
            Sampling temperature (higher = more exploration).
        seed_expressions: list[str] or None
            Seed expressions from the LLM route to bias exploration.

        Returns
        -------
        list[str]
            Factor IDs of discovered expressions.
        """
        discovered: list[str] = []
        buffer: list[tuple[str, float]] = []  # (expr_str, reward)

        logger.info("GFN exploration: %d episodes", n_episodes)

        for episode in range(n_episodes):
            # Sample one trajectory
            self.env.reset()
            traj_states: list[torch.Tensor] = []
            traj_actions: list[int] = []
            forward_logprobs: list[torch.Tensor] = []
            done = False

            while not done:
                state = self.env.get_tensor_state().unsqueeze(0).to(self.device)
                traj_states.append(state)
                mask = self.env.forward_mask()

                action, logp = self.model.sample_action(state, mask, temperature)
                traj_actions.append(action)
                reward_val, done = self.env.step(action)

                forward_logprobs.append(logp)

            expr_str = self.env.expr_string
            if expr_str is None or expr_str == "INVALID":
                continue

            # Validate with parser
            try:
                self.parser.parse(expr_str)
            except ValueError:
                continue

            # Evaluate reward — use |IC| for wider dynamic range
            # IC² → |IC|: typical IC [0.02, 0.05] → reward [0.02, 0.05]
            # vs IC² [0.0004, 0.0025] which is too compressed
            bt = backtest_fn(expr_str)
            ic = abs(bt.get("ic", 0))
            reward = ic if ic > 0.005 else 1e-4
            if reward <= 1e-4:
                continue

            buffer.append((expr_str, reward))

            # Train on batches
            if len(buffer) >= batch_size:
                self._train_on_trajectory(reward, traj_states, forward_logprobs, traj_actions)

            # Register promising factors (> 0.03 IC)
            if ic > 0.03:
                expr = self.parser.parse(expr_str)
                fid = self.zoo.register(expr, hypothesis=f"GFN discovered: {expr_str}")
                if fid not in discovered:
                    self.zoo.update_performance(
                        fid,
                        ic=bt.get("ic", 0),
                        icir=bt.get("icir", 0),
                        sharpe=bt.get("sharpe", 0),
                        rank_ic=bt.get("rank_ic", 0),
                    )
                    discovered.append(fid)

            if (episode + 1) % 200 == 0:
                logger.info(
                    "GFN episode %d/%d: discovered=%d, buffer=%d, logZ=%.3f",
                    episode + 1, n_episodes, len(discovered),
                    len(buffer), self.model.logZ.item(),
                )

        logger.info("GFN complete: %d factors from %d episodes", len(discovered), n_episodes)
        return discovered

    def _train_on_trajectory(
        self,
        reward: float,
        traj_states: list[torch.Tensor],
        forward_logprobs: list[torch.Tensor],
        traj_actions: list[int] | None = None,
    ) -> None:
        """Train the GFN on a single completed trajectory."""
        self.model.train()
        self.optimizer.zero_grad()

        if not forward_logprobs:
            return

        f_logp_sum = torch.stack(forward_logprobs).sum()
        log_r = torch.log(torch.tensor(max(reward, 1e-8), device=self.device))

        # Compute backward logprobs using the model
        if traj_states and traj_actions and len(traj_states) > 1:
            b_logp_sum = compute_backward_logprobs(
                self.model, traj_states, traj_actions,
            ).to(self.device)
        else:
            b_logp_sum = torch.tensor(0.0, device=self.device)

        loss = trajectory_balance_loss(
            self.model.logZ, f_logp_sum, b_logp_sum, log_r,
        )
        loss.backward()
        self.optimizer.step()

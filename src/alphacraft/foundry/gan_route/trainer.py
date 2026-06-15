"""GANTrainer — adversarial training loop for factor discovery.

Trains Generator and Predictor adversarially, then uses the trained
Generator to produce candidate factor expressions.
"""

import logging
from typing import Callable

import torch

from alphacraft.expression.parser import ExpressionParser
from alphacraft.memory.zoo import FactorZoo
from .generator import FactorGenerator
from .predictor import ICPredictor
from .env_wrapper import EnvWrapper

logger = logging.getLogger(__name__)


class GANTrainer:
    """Adversarial factor generation trainer."""

    def __init__(
        self,
        generator: FactorGenerator,
        predictor: ICPredictor,
        env: EnvWrapper,
        zoo: FactorZoo,
        parser: ExpressionParser,
        device: str = "cpu",
    ):
        self.generator = generator.to(device)
        self.predictor = predictor.to(device)
        self.env = env
        self.zoo = zoo
        self.parser = parser
        self.device = device

        self.g_opt = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.5, 0.9))
        self.p_opt = torch.optim.Adam(predictor.parameters(), lr=1e-4)

    def train(
        self,
        backtest_fn: Callable[[str], dict],
        n_iterations: int = 500,
        batch_size: int = 32,
        noise_dim: int = 32,
    ) -> list[str]:
        """Train the GAN and discover factors.

        Returns list of registered factor IDs.
        """
        discovered: list[str] = []

        logger.info("GAN training: %d iterations", n_iterations)

        for it in range(n_iterations):
            noise = torch.randn(batch_size, noise_dim, device=self.device)

            # ---- Train Predictor ----
            with torch.no_grad():
                tokens = self.generator.sample(noise)  # (B, L) long
            expressions = self._decode_batch(tokens)
            true_ics = []
            valid_tokens = []
            for i, expr_str in enumerate(expressions):
                try:
                    self.parser.parse(expr_str)
                    bt = backtest_fn(expr_str)
                    true_ics.append(bt.get("ic", 0))
                    valid_tokens.append(tokens[i])
                except (ValueError, Exception):
                    continue

            if len(valid_tokens) >= 4:
                valid_batch = torch.stack(valid_tokens)
                true_ic_tensor = torch.tensor(
                    true_ics, dtype=torch.float32, device=self.device
                ).unsqueeze(1)

                self.p_opt.zero_grad()
                pred_ic = self.predictor(valid_batch)
                p_loss = torch.nn.functional.mse_loss(pred_ic, true_ic_tensor)
                p_loss.backward()
                self.p_opt.step()

            # ---- Train Generator (Gumbel-Softmax for gradient) ----
            noise = torch.randn(batch_size, noise_dim, device=self.device)
            soft_tokens = self.generator.sample(noise, hard=True)  # (B, L, V)
            # Embedding lookup → (B, L, H) using soft one-hot
            emb_weight = self.generator.token_embedding.weight  # (V, H)
            soft_emb = soft_tokens @ emb_weight.unsqueeze(0)  # (B, L, H)
            # Average pool → (B, H)
            pooled = soft_emb.mean(dim=1)  # (B, H)
            # Simple MLP for IC prediction from embeddings
            self.g_opt.zero_grad()
            # Re-use predictor on soft tokens
            pred_ic = self.predictor(
                soft_tokens.argmax(dim=-1)
            )  # fallback: use hard for predictor
            g_loss = -pred_ic.mean()
            g_loss.backward()
            self.g_opt.step()

            # Register top candidates every 100 iters
            if (it + 1) % 100 == 0:
                with torch.no_grad():
                    noise = torch.randn(batch_size * 2, noise_dim, device=self.device)
                    tokens = self.generator.sample(noise)
                    pred_ics = self.predictor(tokens).squeeze()
                    top_k = min(batch_size // 2, len(pred_ics))
                    _, top_idx = pred_ics.topk(top_k)

                    for idx in top_idx:
                        expr_str = self._decode_single(tokens[idx])
                        try:
                            expr = self.parser.parse(expr_str)
                            bt = backtest_fn(expr_str)
                            ic = bt.get("ic", 0)
                            if abs(ic) > 0.02:
                                fid = self.zoo.register(expr, hypothesis=f"GAN: {expr_str}")
                                if fid not in discovered:
                                    self.zoo.update_performance(
                                        fid, ic=ic, icir=bt.get("icir", 0),
                                        sharpe=bt.get("sharpe", 0),
                                        rank_ic=bt.get("rank_ic", 0),
                                    )
                                    discovered.append(fid)
                        except Exception:
                            continue

                logger.info(
                    "GAN iter %d/%d: discovered=%d, g_loss=%.4f, p_loss=%.4f",
                    it + 1, n_iterations, len(discovered),
                    g_loss.item(), p_loss.item() if 'p_loss' in dir() else 0,
                )

        return discovered

    def _decode_batch(self, tokens: Tensor) -> list[str]:
        return [self._decode_single(tokens[i]) for i in range(tokens.shape[0])]

    def _decode_single(self, token_ids: Tensor) -> str:
        return self.env.decode(token_ids.tolist())

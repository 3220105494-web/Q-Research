"""FactorGenerator — produces token sequences representing factor expressions.

Architecture: Transformer decoder that generates expression tokens
auto-regressively, trained adversarially against the ICPredictor.
"""

import torch
import torch.nn as nn
from torch import Tensor


class FactorGenerator(nn.Module):
    """Auto-regressive generator for alpha factor expressions.

    Outputs a sequence of tokens from the action space:
    [BEG, VAR:close, ts_delta, NUM:5, SEP]
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        nhead: int = 4,
        max_len: int = 30,
        noise_dim: int = 32,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.noise_dim = noise_dim

        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, hidden_dim) * 0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim * 4,
            dropout=0.1, batch_first=True,
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_head = nn.Linear(hidden_dim, vocab_size)

        # Noise → initial memory
        self.noise_proj = nn.Linear(noise_dim, hidden_dim * max_len)

    def forward(self, noise: Tensor) -> Tensor:
        """Generate a batch of token sequences.

        Args:
            noise: (batch, noise_dim) random noise

        Returns:
            logits: (batch, max_len, vocab_size)
        """
        batch = noise.shape[0]

        # Project noise to initial memory
        mem = self.noise_proj(noise).view(batch, self.max_len, -1)  # (B, L, H)

        # Start with BEG token
        tgt = torch.zeros(batch, self.max_len, dtype=torch.long, device=noise.device)
        tgt[:, 0] = 0  # BEG

        # Causal mask
        causal_mask = torch.triu(
            torch.ones(self.max_len, self.max_len, device=noise.device) * float("-inf"),
            diagonal=1,
        )

        # Auto-regressive generation in one pass (teacher-forcing style)
        tgt_emb = self.token_embedding(tgt) + self.pos_embedding[:, :self.max_len, :]
        out = self.transformer(tgt_emb, mem, tgt_mask=causal_mask)
        logits = self.output_head(out)  # (B, L, V)
        return logits

    def sample(
        self, noise: Tensor, temperature: float = 1.0, hard: bool = False
    ) -> Tensor:
        """Sample token sequences from noise.

        Uses Gumbel-Softmax for differentiable sampling during training,
        and hard argmax for inference.

        Args:
            noise: (batch, noise_dim)
            temperature: softmax temperature
            hard: if True, use straight-through Gumbel-Softmax (training)

        Returns:
            tokens: (batch, max_len, vocab_size) if hard=True (soft one-hot)
                    (batch, max_len) long tensor if hard=False (inference)
        """
        logits = self.forward(noise)  # (B, L, V)
        if hard:
            return torch.nn.functional.gumbel_softmax(
                logits, tau=temperature, hard=True, dim=-1,
            )  # (B, L, V) one-hot with gradients
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(
            probs.view(-1, self.vocab_size), 1
        ).view(noise.shape[0], self.max_len)

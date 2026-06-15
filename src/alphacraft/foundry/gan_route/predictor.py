"""ICPredictor — estimates IC of a factor expression from token embeddings.

Trained adversarially: the Generator tries to maximize predicted IC,
the Predictor tries to estimate true IC accurately.
"""

import torch
import torch.nn as nn
from torch import Tensor


class ICPredictor(nn.Module):
    """Predict IC (Information Coefficient) from token sequences.

    Architecture: embedding → 1D conv layers → MLP → scalar IC.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 128,
        num_conv_layers: int = 3,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)

        convs = []
        for i in range(num_conv_layers):
            in_ch = hidden_dim if i == 0 else hidden_dim
            convs.append(
                nn.Conv1d(in_ch, hidden_dim, kernel_size, padding=kernel_size // 2)
            )
            convs.append(nn.ReLU())
        self.conv_stack = nn.Sequential(*convs)

        self.mlp = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        """Predict IC for a batch of token sequences.

        Args:
            tokens: (batch, seq_len) long tensor

        Returns:
            ic_pred: (batch, 1) predicted IC values
        """
        x = self.embedding(tokens)  # (B, L, H)
        x = x.transpose(1, 2)  # (B, H, L) for Conv1d
        x = self.conv_stack(x)  # (B, H, L)
        return self.mlp(x)  # (B, 1)

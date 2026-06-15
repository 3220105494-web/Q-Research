"""TBModel — Trajectory Balance policy network for GFlowNet factor discovery.

Architecture:
- Embedding layer (num_actions → hidden_dim)
- 2-layer LSTM for sequential expression context
- Forward policy head: P_F(action | state)
- Backward policy head: P_B(action | next_state)
- Learnable logZ (partition function estimate)
"""

import torch
import torch.nn as nn
from torch import Tensor


class TBModel(nn.Module):
    """Trajectory Balance model for alpha factor generation."""

    def __init__(
        self,
        num_actions: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(num_actions, hidden_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)

        # Forward policy
        self.forward_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )
        # Backward policy
        self.backward_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )
        # Learnable logZ
        self.logZ = nn.Parameter(torch.tensor(0.0))

    def forward(self, state: Tensor) -> tuple[Tensor, Tensor]:
        """Forward pass.

        Args:
            state: (batch, seq_len) padded token indices

        Returns:
            forward_logits: (batch, num_actions)
            backward_logits: (batch, num_actions)
        """
        # Embed
        x = self.embedding(state)  # (B, L, H)
        x = self.dropout(x)

        # LSTM
        lstm_out, _ = self.lstm(x)  # (B, L, H)

        # Take last output
        h = lstm_out[:, -1, :]  # (B, H)

        f_logits = self.forward_head(h)
        b_logits = self.backward_head(h)
        return f_logits, b_logits

    def sample_action(
        self,
        state: Tensor,
        mask: Tensor,
        temperature: float = 1.0,
    ) -> tuple[int, Tensor]:
        """Sample an action from the forward policy with mask.

        Args:
            state: (1, seq_len) padded token indices
            mask: (num_actions,) float mask (1=allowed, 0=blocked)

        Returns:
            action: int
            log_prob: scalar tensor
        """
        f_logits, _ = self.forward(state)  # (1, num_actions)
        f_logits = f_logits.squeeze(0) / temperature

        # Apply mask
        f_logits = f_logits.masked_fill(mask == 0, float("-inf"))

        # Guard against all-masked (NaN) case
        if (mask == 0).all():
            probs = mask / mask.sum()  # uniform over valid actions
        else:
            probs = torch.softmax(f_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return int(action.item()), log_prob

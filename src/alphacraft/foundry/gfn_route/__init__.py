"""GFlowNet route — diverse factor generation via generative flow networks.

GFlowNets sample factor expressions proportional to their IC reward,
naturally producing diverse candidates instead of converging to a single
optimum like standard RL.

Architecture:
- AlphaGFN: expression-building environment (RPN stack machine)
- TBModel: forward/backward policy networks (LSTM + MLP + learnable logZ)
- TrajectoryBalance: loss that ensures P(expression) ∝ reward
- GFNExplorer: main loop that samples, evaluates, and trains
"""

from .explorer import GFNExplorer
from .env import AlphaGFN

__all__ = ["GFNExplorer", "AlphaGFN"]

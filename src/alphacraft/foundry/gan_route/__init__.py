"""GAN route — adversarial factor discovery via Generator + Predictor.

The Generator learns to produce high-IC factor expressions; the
Predictor learns to estimate IC from expression embeddings. Trained
adversarially, and a Masker enforces syntactic validity.

Inspired by AlphaForge (AAAI 2025).
"""

from .generator import FactorGenerator
from .predictor import ICPredictor
from .trainer import GANTrainer

__all__ = ["FactorGenerator", "ICPredictor", "GANTrainer"]

"""flung-fast: 2× faster sampling for Black Forest Labs' FLUNG-8B, without training."""

from .lora import load_adapter
from .sampler import generate, prepare

__all__ = ["generate", "prepare", "load_adapter"]
__version__ = "0.1.0"

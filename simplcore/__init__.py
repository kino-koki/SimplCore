"""SimplCore v0.5 — A2.0 full-stack TS2SC migration.

Attention-free O(L log L) spectral backbone + CAMM-Exact retrieval +
weight-shared loop. Stages ①② are gradient-free tensor algebra; stage ③
real-activation mixer distillation is MANDATORY; stage ④ capability
verification decides whether the model is usable.
"""
from .config import SimplCoreConfig

__version__ = "0.5.0-a2"
__all__ = ["SimplCoreConfig", "__version__"]

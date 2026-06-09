"""
stage2/__init__.py — Reelforge Engine Stage 2 Package
Saliency Scoring and Heuristic Filtering
"""

from .synchronizer import Synchronizer
from .pre_filter import PreFilter

__all__ = [
    "Synchronizer",
    "PreFilter",
]

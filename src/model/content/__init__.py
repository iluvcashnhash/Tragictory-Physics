"""Lessons, one module per topic, in folders named after programme sections."""
from .registry import CONTENT_REGISTRY, load_lessons

load_lessons()

__all__ = ["CONTENT_REGISTRY"]

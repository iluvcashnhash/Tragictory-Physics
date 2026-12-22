"""Laboratory catalogue, keyed by lesson title."""
from . import guides, school, university
from .core import Experiment, Guide

EXPERIMENTS: dict[str, Experiment] = {
    item.title: item for item in (*school.EXPERIMENTS, *university.EXPERIMENTS)
}
GUIDES: dict[str, Guide] = {item.title: item for item in guides.GUIDES} | EXPERIMENTS

__all__ = ["EXPERIMENTS", "GUIDES", "Experiment", "Guide"]

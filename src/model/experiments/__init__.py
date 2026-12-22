"""Laboratory catalogue, keyed by lesson slug.

Every module of this package that defines ``EXPERIMENTS`` contributes its works.
"""
from importlib import import_module
from pkgutil import iter_modules

from .core import Experiment

EXPERIMENTS: dict[str, Experiment] = {}
for _module in iter_modules(__path__, __name__ + "."):
    for _item in getattr(import_module(_module.name), "EXPERIMENTS", ()):
        if _item.slug in EXPERIMENTS:
            raise ValueError(f"Опыт {_item.slug} описан дважды")
        EXPERIMENTS[_item.slug] = _item

__all__ = ["EXPERIMENTS", "Experiment"]

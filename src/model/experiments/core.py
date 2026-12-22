"""Vocabulary of a laboratory experiment. Nothing here depends on Qt.

A ``Guide`` is the assignment and the journal of any experiment. An
``Experiment`` adds adjustable parameters and a model; the generic bench in
``src/view/bench.py`` can then run it without any dedicated interface code.
"""
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

G = 9.81

BLUE = "#7bb9ff"
YELLOW = "#ffcb71"
GREEN = "#4fe7c7"
VIOLET = "#b199ff"
GREY = "#6f83a3"


@dataclass(frozen=True)
class Quantity:
    """A journal column. ``error`` is the relative error of the instrument."""
    key: str
    label: str
    unit: str = ""
    error: float = 0.0

    @property
    def heading(self) -> str:
        return f"{self.label}, {self.unit}" if self.unit else self.label


@dataclass(frozen=True)
class Parameter:
    """A value the reader sets. ``choices`` turns the slider into a list."""
    key: str
    label: str
    unit: str
    minimum: float
    maximum: float
    default: float
    step: float
    choices: tuple[tuple[str, float], ...] = ()


@dataclass
class Body:
    """A moving point: coordinates for every moment of ``Run.time``."""
    x: np.ndarray
    y: np.ndarray
    color: str = YELLOW
    size: int = 18
    trail: bool = False


@dataclass
class Line:
    """A polyline: shape ``(K,)`` when fixed, ``(len(time), K)`` when moving."""
    x: np.ndarray
    y: np.ndarray
    color: str = GREY
    width: float = 2
    dash: bool = False


@dataclass
class Curve:
    """A graph drawn against ``Run.time``."""
    label: str
    y: np.ndarray
    color: str = BLUE


@dataclass
class Run:
    """Everything the bench shows for one set of parameters.

    ``results`` holds exact values; ``None`` means the quantity does not exist
    for these parameters (for example, the falling time of balanced weights).
    ``playback`` is the duration of the animation in seconds of real time.
    """
    time: np.ndarray
    results: dict[str, float | None]
    bodies: list[Body] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    curves: list[Curve] = field(default_factory=list)
    curve_label: str = ""
    note: str = ""
    playback: float | None = None

    @property
    def animation_seconds(self) -> float:
        return self.playback or float(np.clip(self.time[-1] - self.time[0], 2, 12))


@dataclass(frozen=True)
class Guide:
    """Assignment: ``title`` equals the lesson title, ``axes`` are suggested.

    An axis is ``(column key, transform)``, see ``lab_analysis.TRANSFORMS``.
    """
    title: str
    goal: str
    steps: tuple[str, ...]
    columns: tuple[Quantity, ...]
    question: str
    axes: tuple[tuple[str, str], tuple[str, str]] | None = None


@dataclass(frozen=True)
class Experiment(Guide):
    parameters: tuple[Parameter, ...] = ()
    model: Callable[[Mapping[str, float]], Run] | None = None
    equal_axes: bool = True
    axis_labels: tuple[str, str] = ("x, м", "y, м")

    def defaults(self) -> dict[str, float]:
        return {p.key: p.default for p in self.parameters}

    def run(self, **values: float) -> Run:
        """Run the model with defaults for everything not given."""
        return self.model(self.defaults() | values)


def integrate(derivative, state, time: np.ndarray) -> np.ndarray:
    """Classical fourth-order Runge–Kutta on a given grid."""
    states = np.empty((len(time), *np.shape(state)))
    states[0] = state
    for i, h in enumerate(np.diff(time)):
        s = states[i]
        k1 = derivative(s)
        k2 = derivative(s + h / 2 * k1)
        k3 = derivative(s + h / 2 * k2)
        k4 = derivative(s + h * k3)
        states[i + 1] = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return states

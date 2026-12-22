"""Vocabulary of a laboratory experiment. Nothing here depends on Qt.

An ``Experiment`` joins an assignment, a journal, adjustable parameters and a
model. The model turns parameters into a ``Run``: everything the generic bench in
``src/view/bench.py`` has to draw. No experiment needs interface code of its own.

A ``Run`` whose ``time`` has a single moment is a still picture: a ray diagram,
a field map or a characteristic. The bench then hides the play button.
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
RED = "#ff8a7a"
WHITE = "#ebf3ff"

STILL = np.zeros(1)


@dataclass(frozen=True)
class Quantity:
    """A journal column. ``error`` is the relative error of the instrument.

    ``named`` columns show the chosen list entry («Диполь») instead of its number.
    """
    key: str
    label: str
    unit: str = ""
    error: float = 0.0
    named: bool = False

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
class Cloud:
    """Many equal points, such as molecules: shape ``(len(time), N)`` or ``(N,)``."""
    x: np.ndarray
    y: np.ndarray
    color: str = BLUE
    size: int = 6


@dataclass
class Heatmap:
    """A field of values on a grid: ``(rows, columns)`` or ``(len(time), rows, columns)``.

    Row 0 is at the lowest ``y``. ``limits`` fixes the colours; a symmetric range
    around zero shows negative values blue and positive ones yellow.
    """
    values: np.ndarray
    x: tuple[float, float]
    y: tuple[float, float]
    limits: tuple[float, float] | None = None


@dataclass
class Label:
    """A short fixed caption on the scene, centred at the point."""
    text: str
    x: float
    y: float
    color: str = WHITE


@dataclass
class Curve:
    """A graph. ``x`` defaults to ``Run.time``; give it for any other abscissa."""
    label: str
    y: np.ndarray
    color: str = BLUE
    x: np.ndarray | None = None
    points: bool = False


@dataclass
class Run:
    """Everything the bench shows for one set of parameters.

    ``results`` holds exact values; ``None`` means the quantity does not exist
    for these parameters (for example, the falling time of balanced weights).
    ``marker`` is the working point on a graph whose abscissa is not time.
    ``playback`` is the duration of the animation in seconds of real time.
    ``view`` fixes the visible area as ``((x0, x1), (y0, y1))``.
    """
    time: np.ndarray
    results: dict[str, float | None]
    bodies: list[Body] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    clouds: list[Cloud] = field(default_factory=list)
    heatmaps: list[Heatmap] = field(default_factory=list)
    labels: list[Label] = field(default_factory=list)
    curves: list[Curve] = field(default_factory=list)
    curve_axis: str = "t, с"
    marker: float | None = None
    note: str = ""
    playback: float | None = None
    view: tuple[tuple[float, float], tuple[float, float]] | None = None

    @property
    def still(self) -> bool:
        return len(self.time) == 1

    @property
    def animation_seconds(self) -> float:
        return self.playback or float(np.clip(self.time[-1] - self.time[0], 2, 12))


@dataclass(frozen=True)
class Experiment:
    """One laboratory work, attached to the lesson with the same ``slug``.

    ``axes`` suggests the graph of the journal: ``((column, transform) for the
    horizontal axis, the same for the vertical one)``, see ``lab_analysis``.

    Three texts explain the work to somebody who sees it for the first time.
    ``scene`` names every object, colour and arrow on the screen and says what
    the graph below shows. ``idea`` tells which law is tested and why this
    measurement tests it. ``explanation`` is opened after the work: the expected
    result with numbers, the reason for it and the answer to ``question``.
    """
    slug: str
    goal: str
    steps: tuple[str, ...]
    columns: tuple[Quantity, ...]
    question: str
    axes: tuple[tuple[str, str], tuple[str, str]]
    parameters: tuple[Parameter, ...]
    model: Callable[[Mapping[str, float]], Run]
    equal_axes: bool = True
    axis_labels: tuple[str, str] = ("x, м", "y, м")
    scene: str = ""
    idea: str = ""
    explanation: str = ""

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

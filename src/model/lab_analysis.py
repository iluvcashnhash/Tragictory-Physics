"""Statistics of the laboratory journal: linearisation, fit and mean value."""
from dataclasses import dataclass
import math
from statistics import fmean, stdev

import numpy as np

# Axis transforms that straighten the usual dependencies of the course.
TRANSFORMS = {
    "x": lambda x: x,
    "x²": lambda x: x**2,
    "x³": lambda x: x**3,
    "√x": lambda x: math.sqrt(x),
    "1/x": lambda x: 1 / x,
    "1/x²": lambda x: 1 / x**2,
    "ln x": lambda x: math.log(x),
    "sin x°": lambda x: math.sin(math.radians(x)),
}


@dataclass(frozen=True)
class Fit:
    """Line ``y = slope·x + intercept``; errors need at least three points."""
    slope: float
    intercept: float
    slope_error: float | None
    intercept_error: float | None


def transform(name: str, value: float) -> float | None:
    """Apply an axis transform; None where it is undefined."""
    try:
        result = TRANSFORMS[name](value)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def fit_line(x, y) -> Fit:
    """Least squares with standard errors.

    Raises:
        ValueError: with a message for the reader when a line cannot be drawn.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    with np.errstate(over="ignore", invalid="ignore"):
        return _fit(x, y)


def _fit(x: np.ndarray, y: np.ndarray) -> Fit:
    if len(x) < 2:
        raise ValueError("Для прямой нужны хотя бы две точки.")
    spread = ((x - x.mean()) ** 2).sum()
    if spread <= 1e-20 * max(1e-280, (x**2).sum()):
        raise ValueError("Измените величину по горизонтальной оси: сейчас все значения одинаковы.")
    if not (np.isfinite(spread) and np.isfinite(((y - y.mean()) ** 2).sum())):
        raise ValueError("Числа слишком велики для построения прямой.")
    slope = ((x - x.mean()) * (y - y.mean())).sum() / spread
    intercept = y.mean() - slope * x.mean()
    if len(x) < 3:
        return Fit(float(slope), float(intercept), None, None)
    variance = ((y - slope * x - intercept) ** 2).sum() / (len(x) - 2)
    return Fit(float(slope), float(intercept), math.sqrt(variance / spread),
               math.sqrt(variance * (1 / len(x) + x.mean() ** 2 / spread)))


def mean_and_error(values) -> tuple[float, float | None]:
    """Mean and its standard error, or None for a single value."""
    values = list(values)
    try:
        return fmean(values), stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    except OverflowError:
        return math.nan, None


def format_number(value: float | None, digits: int = 4) -> str:
    """Short decimal with a comma, suitable for the table and for re-reading."""
    if value is None or not math.isfinite(value):
        return "—"
    if 1e4 <= abs(value) < 1e7:
        # Four significant digits, but written out: 12 340 rather than 1,234·10^4.
        return f"{float(f'{value:.{digits}g}'):,.0f}".replace(",", "\u00a0")
    return f"{value:.{digits}g}".replace(".", ",").replace("e", "·10^").replace("^+", "^").replace("^0", "^")\
        .replace("^-0", "^-")


def with_unit(value: float | None, unit: str) -> str:
    """``5 м``, but ``5·10⁶ м/с`` for units that begin with a power of ten."""
    text = format_number(value)
    if value is None or not unit:
        return text
    if unit.startswith("1/") and unit[2:].rstrip("²³").isalpha():
        # «5 с⁻¹» reads better than «5 1/с» next to a number.
        power = {"²": "⁻²", "³": "⁻³"}.get(unit[-1], "⁻¹")
        return f"{text} {unit[2:].rstrip('²³')}{power}"
    scaled = unit.lstrip("·")
    return f"{text}·{scaled}" if scaled.startswith("10") else f"{text} {unit}"


def format_measured(value: float, error: float | None) -> str:
    """``9,81 ± 0,03`` with the error rounded to two significant digits."""
    if not error or not math.isfinite(error):
        return format_number(value)
    decimals = max(0, 1 - math.floor(math.log10(error)))
    if decimals > 8 or abs(value) >= 1e7:
        return f"{format_number(value)} ± {format_number(error, 2)}"
    return f"{value:.{decimals}f} ± {error:.{decimals}f}".replace(".", ",")

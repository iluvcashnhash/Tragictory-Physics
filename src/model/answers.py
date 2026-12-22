"""Read a number the way a person types it and compare it with the answer."""
import math
import re

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_DECIMAL = r"\d+(?:\.\d*)?|\.\d+"
_NUMBER = re.compile(
    rf"(?P<sign>[+-]?)(?:(?P<mantissa>{_DECIMAL})(?:e(?P<e>[+-]?\d+)|[*]10\^(?P<power>[+-]?\d+))?"
    rf"|10\^(?P<bare>[+-]?\d+))"
)


def parse_number(text) -> float | None:
    """Accept ``1,5``, ``1 200``, ``1,5·10^3``, ``2·10⁵``, ``1.5e3`` and ``3/4``.

    Returns None for anything else, including infinities and stray units.
    """
    if not isinstance(text, str) or len(text) > 60:
        return None
    text = re.sub(r"10([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "10^" + m[1].translate(_SUPERSCRIPTS), text)
    text = re.sub(r"\s", "", text).lower().replace(",", ".")
    text = re.sub("[−–—]", "-", text)
    text = re.sub("[·×x⋅хX](?=10\\^)", "*", text)
    text = re.sub(r"\^\(([+-]?\d+)\)", r"^\1", text)
    if text.count("/") == 1:
        top, bottom = (parse_number(part) for part in text.split("/"))
        return top / bottom if top is not None and bottom else None
    match = _NUMBER.fullmatch(text)
    if not match:
        return None
    exponent = match["e"] or match["power"] or match["bare"] or "0"
    if len(exponent) > 5:
        return None
    value = float(f"{match['mantissa'] or 1}e{exponent}")
    if not math.isfinite(value):
        return None
    return -value if match["sign"] == "-" else value


def is_correct(expected: float, given: float, tolerance: float) -> bool:
    """Relative comparison; a zero answer has to be exactly zero."""
    return math.isclose(expected, given, rel_tol=0, abs_tol=abs(expected) * tolerance)

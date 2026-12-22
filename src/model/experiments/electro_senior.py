"""Senior-school electromagnetism: capacitors, sources, diodes, coils, circuits, waves."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap,
    Label, Line, Parameter, Quantity, Run,
)

EPSILON_0 = 8.8541878128e-12
CHARGE = 1.602176634e-19
BOLTZMANN = 1.380649e-23
LIGHT = 299792458.0
DALTON = 1.66053907e-27


def comma(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def along(path: np.ndarray, share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points of a closed polyline ``(K, 2)`` at the given shares of its length."""
    closed = np.vstack([path, path[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    place = share % 1 * s[-1]
    return np.interp(place, s, closed[:, 0]), np.interp(place, s, closed[:, 1])


def polyline(points, color=WHITE, width=2.0, dash=False) -> Line:
    """Fixed line through points; ``None`` breaks it."""
    x, y = np.array([(math.nan, math.nan) if p is None else p for p in points], float).T
    return Line(x, y, color, width, dash)


def box(x: float, y: float, w: float, h: float, color=WHITE) -> Line:
    return polyline([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2),
                     (x - w / 2, y + h / 2), (x - w / 2, y - h / 2)], color, 3)


def coil(x: float, bottom: float, top: float, turns: int = 5, color=BLUE) -> Line:
    """Vertical row of half-circles, the usual symbol of an inductor."""
    angle = np.linspace(-math.pi / 2, math.pi / 2, 16)
    radius = (top - bottom) / turns / 2
    centres = bottom + radius * (2 * np.arange(turns) + 1)
    return Line(x + 1.2 * radius * np.tile(np.cos(angle), turns),
                (centres[:, None] + radius * np.sin(angle)).ravel(), color, 3)


# --- Capacitor ---------------------------------------------------------------------------------

FILLERS = (("Воздух", 1.0), ("Парафин", 2.2), ("Стекло", 7.0))
START_GAP = 2.0  # mm


def capacitance(area: float, gap: float, epsilon: float) -> float:
    """Flat capacitor without edge effects: cm² and mm in, farads out."""
    return EPSILON_0 * epsilon * area * 1e-4 / (gap * 1e-3)


def plate_capacitor(p) -> Run:
    """Flat capacitor kept at a constant voltage or disconnected with a constant charge."""
    area, gap, epsilon, start, linked = (p[k] for k in ("S", "d", "eps", "U0", "linked"))
    c = capacitance(area, gap, epsilon)
    first = capacitance(area, START_GAP, 1)
    charge = c * start if linked else first * start
    voltage = charge / c
    gaps = np.linspace(1, 10, 181)
    capacities = capacitance(area, gaps, epsilon)
    energy = 100 * (capacities / first if linked else first / capacities)
    half = math.sqrt(area) / 2
    # Symbols of charge show its surface density (8 pairs for 50 kV/m in air), lines show the field.
    marks = int(np.clip(round(8 * charge / (area * 1e-4) / (EPSILON_0 * 5e4)), 1, 40))
    places = half * (2 * np.arange(marks) + 1 - marks) / marks
    strength = voltage / gap  # kV/m
    count = int(np.clip(round(strength / 10), 1, 40))
    columns = half * (2 * np.arange(count) + 1 - count) / count
    field, tips = [], []
    for x in columns:
        field += [(x, 0), (x, gap), None]
        tips += [(x - 0.12, gap / 2 + 0.15), (x, gap / 2 - 0.15), (x + 0.12, gap / 2 + 0.15), None]
    lines = [polyline(field, GREY, 1), polyline(tips, GREY, 2)]
    lines += [polyline([(-half, gap), (half, gap)], YELLOW, 6), polyline([(-half, 0), (half, 0)], BLUE, 6)]
    if linked:
        lines += [polyline([(0, gap), (0, 11.2), (13, 11.2), (13, 5.8)], WHITE),
                  polyline([(0, 0), (0, -1.2), (13, -1.2), (13, 5.2)], WHITE),
                  polyline([(12, 5.8), (14, 5.8)], WHITE, 3), polyline([(12.5, 5.2), (13.5, 5.2)], WHITE, 6)]
    return Run(
        STILL, {"C": c * 1e12, "U": voltage, "q": charge * 1e9, "E": strength,
                "W": charge * voltage / 2 * 1e9},
        heatmaps=[Heatmap(np.ones((2, 2)), (-half, half), (0, gap), (0, 5))] if epsilon > 1 else [],
        lines=lines,
        clouds=[Cloud(places, np.full(marks, gap + 0.35), YELLOW, 7),
                Cloud(places, np.full(marks, -0.35), BLUE, 7)],
        labels=[Label("+q", -half - 1, gap, YELLOW), Label("−q", -half - 1, 0, BLUE)],
        curves=[Curve("ёмкость, пФ", capacities * 1e12, x=gaps),
                Curve("энергия, % от начальной", energy, YELLOW, gaps)],
        curve_axis="расстояние d, мм", marker=gap, view=((-14.5, 14.5), (-2, 12)),
        note=("Источник поддерживает напряжение, заряд меняется вместе с ёмкостью. "
              if linked else "Конденсатор зарядили при d = 2 мм без диэлектрика и отключили: заряд постоянен. ")
        + "Начальная энергия — при d = 2 мм и воздухе. Зазор показан в увеличенном масштабе.",
    )


# --- Source with internal resistance -------------------------------------------------------------

def real_source(p) -> Run:
    """Source with internal resistance loaded by a rheostat."""
    emf, inner, load = p["emf"], p["r"], p["R"]
    current = emf / (inner + load)
    loads = np.linspace(0, 20, 401)
    t = np.linspace(0, 10, 400)
    loop = np.array([(-4, -2), (-4, 2), (4, 2), (4, -2)], float)
    share = 0.35 * current * inner / emf * t  # the short-circuit current moves fastest
    dots = along(loop, np.arange(24) / 24 + share[:, None])
    power = 100 * 4 * inner * loads / (inner + loads) ** 2
    slider = -1 + 2 * load / 20
    return Run(
        t, {"I": current, "U": current * load, "P": current**2 * load, "eta": 100 * load / (inner + load)},
        lines=[polyline([(-4, 0.15), (-4, 2), (4, 2), (4, 1.1)]), polyline([(4, -1.1), (4, -2), (-4, -2), (-4, -0.15)]),
               polyline([(-4.6, 0.15), (-3.4, 0.15)], YELLOW, 3), polyline([(-4.3, -0.15), (-3.7, -0.15)], YELLOW, 7),
               box(4, 0, 0.7, 2.2, GREEN), polyline([(3.65, slider), (4.35, slider)], GREEN, 6),
               polyline([(-5.2, -1), (-2.8, -1), (-2.8, 1), (-5.2, 1), (-5.2, -1)], GREY, 1.5, dash=True)],
        clouds=[Cloud(*dots, BLUE, 8)],
        labels=[Label("ℰ, r", -2.2, 0, YELLOW), Label("R", 3.2, 0, GREEN),
                Label(f"U = {comma(current * load)} В", 0, 0.5), Label(f"I = {comma(current)} А", 0, -0.5, BLUE)],
        curves=[Curve("полезная мощность, % от наибольшей", power, GREEN, loads),
                Curve("КПД, %", 100 * loads / (inner + loads), YELLOW, loads)],
        curve_axis="внешнее сопротивление R, Ом", marker=load, view=((-6, 6), (-2.6, 2.6)), playback=10,
        note="Короткое замыкание: ток ограничен только внутренним сопротивлением." if load == 0 else
        "Внешнее сопротивление равно внутреннему: полезная мощность наибольшая, КПД 50 %."
        if abs(load - inner) < 1e-9 else "Скорость точек — доля от тока короткого замыкания.",
    )


# --- Diode -----------------------------------------------------------------------------------------

# Saturation current at 20 °C (A), band gap (eV), contact potential used for the picture (V).
DIODES = ((1e-14, 1.12, 0.95), (1e-6, 0.66, 0.5))
ROOM = 293.15


def saturation_current(kind: int, kelvin: float) -> float:
    base, gap, _ = DIODES[kind]
    return base * (kelvin / ROOM) ** 3 * math.exp(gap * CHARGE / BOLTZMANN * (1 / ROOM - 1 / kelvin))


def diode_voltage(source: float, resistance: float, saturation: float, thermal: float) -> float:
    """Solve source = u + R·Is·(exp(u/φ) − 1); the right side grows, so bisection is safe."""
    low, high = min(source, 0.0), max(source, 0.0)
    high = min(high, thermal * math.log1p(high / (resistance * saturation)))
    for _ in range(80):
        middle = (low + high) / 2
        if middle + resistance * saturation * math.expm1(middle / thermal) > source:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def diode(p) -> Run:
    """Ideal p–n junction in series with a resistor."""
    kind, source, resistance = int(p["kind"]), p["source"], p["R"]
    kelvin = p["temp"] + 273.15
    thermal = BOLTZMANN * kelvin / CHARGE
    saturation = saturation_current(kind, kelvin)
    u = diode_voltage(source, resistance, saturation, thermal)
    current = saturation * math.expm1(u / thermal)
    top = max(1.5 * abs(current), 1e-3)
    last = thermal * math.log1p(top / saturation)
    voltages = np.unique(np.concatenate([np.linspace(min(-0.5, 1.1 * u), 0, 60), np.linspace(0, last, 240)]))
    load_line = (source - voltages) / resistance
    load_line = np.where(np.abs(load_line) <= top, load_line, np.nan)
    width = 0.5 * math.sqrt(max(0.03, DIODES[kind][2] - u) / DIODES[kind][2])
    t = np.linspace(0, 8, 320)
    n = 60
    random = np.random.default_rng(3)
    place, height = random.permutation(n) / n, random.uniform(-0.85, 0.85, n)
    pace = 0.0 if u <= 0 else 0.1 * math.log1p(max(current, 0) / 1e-6) / math.log(1e4)
    reach = 4 + (1.2 if pace else -width)  # injected carriers cross the layer before recombining
    shift = reach * ((place + pace * t[:, None]) % 1)
    carriers = np.tile(height, (len(t), 1))
    direct = "прямое" if u > 0 else "обратное" if u < 0 else "нулевое"
    return Run(
        t, {"U": u, "I": current * 1000},
        lines=[polyline([(-4, -1), (4, -1), (4, 1), (-4, 1), (-4, -1)], WHITE, 3),
               polyline([(-width, -1), (-width, 1), None, (width, -1), (width, 1)], RED, 2, dash=True),
               polyline([(-5, 0), (-4, 0), None, (4, 0), (5, 0)], WHITE, 3)],
        clouds=[Cloud(-4 + shift, carriers, YELLOW, 8), Cloud(4 - shift, -carriers, BLUE, 8)],
        labels=[Label("p: дырки", -2.5, 1.3, YELLOW), Label("n: электроны", 2.5, 1.3, BLUE),
                Label("запирающий слой", 0, -1.3, RED)],
        curves=[Curve("ток диода, мА", saturation * np.expm1(voltages / thermal) * 1000, YELLOW, voltages),
                Curve("нагрузочная прямая, мА", load_line * 1000, GREY, voltages)],
        curve_axis="напряжение на диоде U, В", marker=u, view=((-5.2, 5.2), (-1.8, 1.8)), playback=8,
        note=f"Напряжение {direct}. Рабочая точка — пересечение кривой с нагрузочной прямой. "
             "Движение носителей и толщина слоя показаны условно, пробой не учтён.",
    )


# --- Charge in magnetic and electric fields --------------------------------------------------------

PARTICLES = (("Протон", 0.0), ("Дейтрон", 1.0), ("Альфа-частица", 2.0), ("Ион лития-7 (+1)", 3.0))
# Mass in daltons and charge number.
NUCLEI = ((1.007276, 1), (2.013553, 1), (4.001506, 2), (7.015455, 1))


def charge_in_fields(p) -> Run:
    """Positive particle in a uniform B along z and E along y; exact solution."""
    mass, number = NUCLEI[int(p["kind"])]
    field = p["B"]
    omega = number * CHARGE * field / (mass * DALTON)
    speed, angle = p["v"] * 1e5, math.radians(p["angle"])
    across, forward = speed * math.sin(angle), speed * math.cos(angle) if p["angle"] < 90 else 0.0
    drift = p["E"] * 1e3 / field
    rest = across - drift  # velocity of rotation in the drifting frame
    if abs(rest) < 1e-9 * speed:
        rest = 0.0
    period = 2 * math.pi / omega
    t = np.linspace(0, 2 * period, 600)
    x = 100 * (drift * t + rest / omega * np.sin(omega * t))
    y = 100 * rest / omega * (np.cos(omega * t) - 1)
    z = 100 * forward * t
    side = p["side"] > 0
    horizontal = z if side else x
    size = max(np.ptp(horizontal), 2.2 * np.ptp(y), 20 * across / omega)
    middle, centre = (horizontal.min() + horizontal.max()) / 2, (y.min() + y.max()) / 2
    left, right = middle - 0.6 * size, middle + 0.6 * size
    rows = np.linspace(centre - 0.26 * size, centre + 0.26 * size, 6)
    if side:
        marks = polyline([q for row in rows for q in ((left, row), (right, row), None)], GREY, 1)
        clouds, caption = [], "B →"
    else:
        columns = np.linspace(left, right, 13)[1:-1]
        gx, gy = np.meshgrid(columns, rows)
        marks = polyline([(left, centre), (left, centre)], GREY, 1)
        clouds, caption = [Cloud(gx.ravel(), gy.ravel(), GREY, 4)], "B к нам"
    vx, vy = drift + rest * np.cos(omega * t), -rest * np.sin(omega * t)
    energy = mass * DALTON * (vx**2 + vy**2 + forward**2) / 2 / CHARGE / 1000
    straight = " Сила Лоренца уравновешивает электрическую: поперечных отклонений нет." if not rest else ""
    return Run(
        t * 1e9, {"R": 100 * abs(rest) / omega, "T": period * 1e9, "h": 100 * forward * period,
                  "drift": drift / 1e5},
        bodies=[Body(horizontal, y, YELLOW, 14, trail=True)],
        lines=[marks, Line(horizontal, y, BLUE, 1, dash=True)], clouds=clouds,
        labels=[Label(caption, left + 0.08 * size, centre + 0.3 * size, WHITE)]
        + ([Label("E ↑", right - 0.08 * size, centre + 0.3 * size, GREEN)] if p["E"] else []),
        curves=[Curve("x, см", x), Curve("y, см", y, YELLOW), Curve("z (вдоль B), см", z, VIOLET),
                Curve("энергия, кэВ", energy, GREEN)][:4 if p["E"] else 3],
        curve_axis="t, нс", playback=8,
        view=((left, right), (centre - 0.34 * size, centre + 0.34 * size)),
        note=("Вид сбоку: поле B направлено вправо. " if side else "Вид вдоль поля: B направлено на нас. ")
        + "Показаны два периода." + straight,
    )


# --- Inductor ------------------------------------------------------------------------------------------

def inductor_switching(p) -> Run:
    """A coil with resistance R is connected to a source, then discharges through R2."""
    emf, r, inductance, bypass = p["emf"], p["R"], p["L"], p["R2"]
    tau, tau2 = inductance / r, inductance / (r + bypass)
    opening, end = 5 * tau, 8 * tau
    t = np.concatenate([np.linspace(0, opening, 300), opening + (end - opening) * np.linspace(0, 1, 201)[1:]**2])
    limit = emf / r
    top = limit * -math.expm1(-5)
    on = t <= opening
    current = np.where(on, -limit * np.expm1(-t / tau), top * np.exp(-np.maximum(t - opening, 0) / tau2))
    passed = np.concatenate([[0], np.cumsum((current[1:] + current[:-1]) / 2 * np.diff(t))]) / (limit * tau)
    n = 24
    outer = np.array([(-4, -2), (-4, 2), (4, 2), (4, -2)], float)
    inner = np.array([(0, -2), (0, 2), (4, 2), (4, -2)], float)
    share = np.arange(n) / n + 0.5 * passed[:, None]
    first, second = along(outer, share), along(inner, share)
    dots = [np.where(on[:, None], a, b) for a, b in zip(first, second)]
    switch = np.where(on[:, None], [2.0, 2.0], [2.0, 2.7])
    energy = inductance * current**2 / 2
    return Run(
        t * 1000, {"tau": tau * 1000, "I": top, "W": inductance * top**2 / 2, "Umax": top * bypass},
        lines=[polyline([(-4, 0.15), (-4, 2), (-2.6, 2)]), polyline([(-1.4, 2), (4, 2), (4, 1.6)]),
               Line(np.array([-2.6, -1.5]), switch, YELLOW, 4),
               polyline([(4, -1.5), (4, -2), (-4, -2), (-4, -0.15)]), polyline([(4, 0.1), (4, -0.4)]),
               polyline([(-4.6, 0.15), (-3.4, 0.15)], YELLOW, 3), polyline([(-4.3, -0.15), (-3.7, -0.15)], YELLOW, 7),
               coil(4, 0.1, 1.6), box(4, -0.95, 0.5, 1.1, WHITE), box(0, 0, 0.5, 1.6, GREEN),
               polyline([(0, 2), (0, 0.8), None, (0, -0.8), (0, -2)])],
        heatmaps=[Heatmap((current / limit)[:, None, None] * np.array([[.4, .8, 1, .8, .4]]),
                          (3.4, 3.9), (0.1, 1.6), (0, 1.6))],
        clouds=[Cloud(*dots, BLUE, 8)],
        labels=[Label("ℰ", -3, 0, YELLOW), Label("ключ", -2, 1.5, YELLOW), Label("L", 5, 0.85, BLUE),
                Label("R", 5, -0.95), Label("R₂", 0.9, 0, GREEN)],
        curves=[Curve("ток катушки, % от ℰ/R", 100 * current / limit),
                Curve("энергия поля, % от LI²/2", 100 * energy / (inductance * limit**2 / 2), YELLOW)],
        curve_axis="t, мс", view=((-6, 6), (-2.7, 3)), playback=10,
        note="Ключ замкнут в момент t = 0 и разомкнут через 5τ. "
             f"После размыкания ток идёт через R₂ и спадает с постоянной времени {comma(tau2 * 1000, 1)} мс. "
             "Небольшой ток через R₂ при замкнутом ключе точками не показан.",
    )


# --- Oscillating circuit --------------------------------------------------------------------------------

def discharge(beta: float, omega0: float, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Charge and current (per initial charge) of a series RLC circuit in any regime."""
    square = omega0**2 - beta**2
    root = math.sqrt(abs(square))
    if root < 1e-6 * omega0:
        decay = np.exp(-beta * t)
        return decay * (1 + beta * t), -omega0**2 * t * decay
    if square > 0:
        decay, c, s = np.exp(-beta * t), np.cos(root * t), np.sin(root * t) / root
        return decay * (c + beta * s), -omega0**2 * decay * s
    slow = np.exp(-omega0**2 / (beta + root) * t)  # β − root without loss of accuracy
    fast = np.exp(-(beta + root) * t)
    s = (slow - fast) / (2 * root)
    return (slow + fast) / 2 + beta * s, -omega0**2 * s


def lc_circuit(p) -> Run:
    """Charged capacitor discharging through a coil with resistance."""
    inductance, capacity, r, start = p["L"] * 1e-3, p["C"] * 1e-6, p["R"], p["U0"]
    omega0, beta = 1 / math.sqrt(inductance * capacity), r / (2 * inductance)
    ringing = beta < omega0
    ideal = 2 * math.pi / omega0
    period = 2 * math.pi / math.sqrt(omega0**2 - beta**2) if ringing else None
    end = 5 * ideal if ringing else max(5 * ideal, 4 * r * capacity)
    t = np.linspace(0, end, 1000)
    q, i = discharge(beta, omega0, t)
    electric, magnetic = q**2, (i / omega0) ** 2
    lost = np.maximum(0, 1 - electric - magnetic)
    bars, labels = [], []
    for x, share, color, name in ((3.2, electric, YELLOW, "поле C"), (4.7, magnetic, BLUE, "поле L"),
                                  (6.2, lost, RED, "тепло")):
        level = -1.5 + 3 * share
        low = np.full_like(level, -1.5)
        bars += [Line(np.array([x - .4, x - .4, x + .4, x + .4]), np.stack([low, level, level, low], 1), color, 4),
                 polyline([(x - .4, 1.5), (x + .4, 1.5)], GREY, 1, dash=True)]
        labels.append(Label(name, x, -1.9, color))
    n = 9
    place = np.linspace(-3.8, -2.2, n)
    # Positive marks sit on the plate that is charged positively at the moment.
    offset = np.where(q >= 0, 1, -1)[:, None] * 0.55 * np.ones(n)
    visible = np.abs(q)[:, None] * n > np.arange(n)
    order = np.argsort(np.abs(place + 3))
    spots = np.empty((len(t), n))
    spots[:, order] = np.where(visible, place[order], -3)
    peak = start * capacity * np.abs(i).max()
    ratio = beta * period if ringing else None
    return Run(
        t * 1000, {"T": None if period is None else period * 1000, "T0": ideal * 1000,
                   "Im": peak * 1000, "delta": ratio},
        lines=[polyline([(-3, 0.25), (-3, 1.5), (0.5, 1.5), (0.5, 0.9)]),
               polyline([(0.5, -0.9), (0.5, -1.5), (-1.8, -1.5)]) if r else
               polyline([(0.5, -0.9), (0.5, -1.5), (-3, -1.5), (-3, -0.25)]),
               *([box(-1.3, -1.5, 1, 0.4), polyline([(-1.8, -1.5), (-3, -1.5), (-3, -0.25)])] if r else []),
               polyline([(-4, 0.25), (-2, 0.25), None, (-4, -0.25), (-2, -0.25)], WHITE, 5),
               coil(0.5, -0.9, 0.9), *bars],
        heatmaps=[Heatmap((i / omega0)[:, None, None] * np.array([[.5, .8, 1, .8, .5]]),
                          (-0.15, 0.4), (-0.9, 0.9), (-1.3, 1.3))],
        clouds=[Cloud(spots, offset, YELLOW, 8), Cloud(spots, -offset, BLUE, 8)],
        labels=[Label("C", -4.6, 0), Label("L", 1.4, 0, BLUE), *labels,
                *([Label("R", -1.3, -2.0)] if r else [])],
        curves=[Curve("заряд, % от q₀", 100 * q, YELLOW), Curve("ток, % от q₀ω₀", 100 * i / omega0)],
        curve_axis="t, мс", playback=10, view=((-5.4, 7), (-2.5, 2.2)),
        note=("Энергия переходит от конденсатора к катушке и обратно." if ringing else
              "Сопротивление не меньше 2√(L/C): разряд апериодический, колебаний нет."),
    )


# --- Alternating current ----------------------------------------------------------------------------------

def series_rlc(p) -> Run:
    """Steady current of a series circuit with rotating phasors; voltages are effective values."""
    u, r, inductance, capacity, f = p["U"], p["R"], p["L"] * 1e-3, p["C"] * 1e-6, p["f"]
    omega = 2 * math.pi * f
    xl, xc = omega * inductance, 1 / (omega * capacity)
    x = xl - xc
    z = math.hypot(r, x)
    current, phase = u / z, math.atan2(x, r)
    ur, ul, uc = (current * k * math.sqrt(2) for k in (r, xl, xc))
    peak = u * math.sqrt(2)
    size = max(ur, ul, uc, peak)
    t = np.linspace(0, 2 / f, 360)
    turn = omega * t
    cos, sin = np.cos(turn), np.sin(turn)

    def arrow(along0, side0, along1, side1, color, width=4):
        """Rotating arrow given by components along the current and 90° ahead of it."""
        length = math.hypot(along1 - along0, side1 - side0)
        nx, ny = ((along1 - along0) / length, (side1 - side0) / length) if length > 1e-9 * size else (0, 0)
        tip = min(0.09 * size, 0.4 * length)
        a = np.array([along0, along1, along1 - tip * (nx + ny / 2), along1, along1 - tip * (nx - ny / 2)])
        b = np.array([side0, side1, side1 - tip * (ny - nx / 2), side1, side1 - tip * (ny + nx / 2)])
        return Line(a * cos[:, None] - b * sin[:, None], a * sin[:, None] + b * cos[:, None], color, width)

    first, last = 1.35 * size, 4.6 * size
    wave = first + (last - first) * t / t[-1]
    # The current has its own scale: its amplitude is drawn as 0.6 of the picture.
    voltage, flow = peak * np.sin(turn + phase), 0.6 * size * np.sin(turn)
    circle = np.linspace(0, 2 * math.pi, 100)
    resonance = 1 / (2 * math.pi * math.sqrt(inductance * capacity))
    f_grid = np.unique(np.append(np.linspace(10, 500, 491), np.clip(resonance, 10, 500)))
    w = 2 * math.pi * f_grid
    currents = u / np.hypot(r, w * inductance - 1 / (w * capacity))
    if abs(x) < 0.03 * r:
        state = "Резонанс: ток совпадает по фазе с напряжением."
    else:
        state = "Ток отстаёт от напряжения." if x > 0 else "Ток опережает напряжение."
    return Run(
        t * 1000, {"I": current, "X": x, "phi": math.degrees(phase), "UR": current * r, "UL": current * xl,
                   "UC": current * xc, "P": current**2 * r},
        bodies=[Body(wave, voltage, YELLOW, 11), Body(wave, flow, BLUE, 11)],
        lines=[Line(size * np.cos(circle), size * np.sin(circle), GREY, 1, dash=True),
               polyline([(-1.2 * size, 0), (1.2 * size, 0), None, (first, 0), (last, 0)], GREY, 1),
               Line(wave, voltage, YELLOW, 2), Line(wave, flow, BLUE, 2),
               arrow(0, 0, ur, 0, WHITE), arrow(ur, 0, ur, ul, GREEN), arrow(ur, ul, ur, ul - uc, VIOLET),
               arrow(0, 0, peak * math.cos(phase), peak * math.sin(phase), YELLOW, 5)],
        labels=[Label("R — белый", -1.05 * size, 1.3 * size, WHITE), Label("L — зелёный", 0.05 * size, 1.3 * size, GREEN),
                Label("C — фиолетовый", 1.35 * size, 1.3 * size, VIOLET), Label("u(t)", 2.9 * size, 1.3 * size, YELLOW),
                Label("i(t)", 3.7 * size, 1.3 * size, BLUE)],
        curves=[Curve("действующий ток, А", currents, x=f_grid)], curve_axis="частота, Гц", marker=f,
        view=((-1.7 * size, 4.8 * size), (-1.5 * size, 1.5 * size)), playback=10,
        note=f"{state} Резонансная частота {comma(resonance, 1)} Гц. "
             "Жёлтая стрелка — напряжение источника, сумма остальных. Масштаб i(t) свой.",
    )


# --- Electromagnetic wave --------------------------------------------------------------------------------------

WINDOW = 3.0  # m


def plane_wave(p) -> Run:
    """Linearly polarised plane wave in a transparent medium with μ = 1."""
    f, epsilon, field = p["f"] * 1e6, p["eps"], p["E0"]
    index = math.sqrt(epsilon)
    speed = LIGHT / index
    wave = speed / f
    t = np.linspace(0, 10e-9, 300)
    x = np.linspace(0, WINDOW, 800)
    comb = np.linspace(0, WINDOW, max(41, int(8 * WINDOW / wave) + 1))

    def value(place):
        return np.cos(2 * math.pi * (place - speed * t[:, None]) / wave)

    def teeth(ends_x, ends_y):
        """Vertical or slanting strokes from the axis to the curve, broken by NaN."""
        gap = np.full(ends_y.shape, np.nan)
        base = np.broadcast_to(comb, ends_y.shape)
        rows = len(t), -1
        return (np.stack([base, ends_x, gap], 2).reshape(rows), np.stack([0 * base, ends_y, gap], 2).reshape(rows))

    slant, drop = min(0.12, 0.1 * wave), 0.55  # B points at the viewer: down and left on the picture
    e, strokes = value(x), value(comb)
    crest = speed * t
    inside = np.minimum(crest, WINDOW)
    probe = np.cos(2 * math.pi * f * t)
    return Run(
        t * 1e9, {"wave": wave, "B0": field / speed * 1e9, "S": EPSILON_0 * epsilon * speed * field**2 / 2 * 1000},
        bodies=[Body(inside, 0 * t + 1, WHITE, 10)],
        lines=[polyline([(-0.1, 0), (WINDOW + 0.12, 0)], GREY, 2),
               Line(x, np.cos(2 * math.pi * (x - LIGHT * t[:, None]) * f / LIGHT), GREY, 1, dash=True),
               Line(*teeth(np.broadcast_to(comb, strokes.shape), strokes), YELLOW, 1),
               Line(*teeth(comb - slant * strokes, -drop * strokes), BLUE, 1),
               Line(x, e, YELLOW, 3), Line(x - slant * e, -drop * e, BLUE, 3)],
        labels=[Label("E", 0.05, 1.35, YELLOW), Label("B (к нам)", 0.45, 1.35, BLUE),
                Label("v →", WINDOW, 1.35, WHITE)],
        curves=[Curve("E и B в точке x = 0, % от амплитуды", 100 * probe, YELLOW),
                Curve("плотность энергии, % от наибольшей", 100 * probe**2, GREEN)],
        curve_axis="t, нс", view=((-0.2, WINDOW + 0.2), (-1.6, 1.6)), playback=10,
        note=f"Скорость волны {comma(speed / 1e8)}·10⁸ м/с. Белая точка едет вместе с гребнем"
             + (" и дошла до края окна." if crest[-1] >= WINDOW else ".")
             + (" Серый пунктир — волна той же частоты в вакууме." if epsilon > 1 else ""),
    )


EXPERIMENTS = (
    Experiment(
        "electro.capacitors",
        "Проверить формулу ёмкости плоского конденсатора и выяснить, как меняется его энергия при раздвигании пластин.",
        ("Оставьте источник подключённым. Меняйте расстояние от 1 до 10 мм и записывайте ёмкость.",
         "Постройте график C от 1/d и найдите ε₀ по наклону, равному ε₀S.",
         "Вставьте стекло и сравните ёмкость, заряд и поле с воздушным конденсатором.",
         "Отключите источник и повторите опыт. Сравните, как меняются U, E и W."),
        (Quantity("d", "d", "мм"), Quantity("S", "S", "см²"), Quantity("eps", "ε"),
         Quantity("C", "C", "пФ", 0.01), Quantity("U", "U", "В", 0.005), Quantity("q", "q", "нКл", 0.01),
         Quantity("E", "E", "кВ/м"), Quantity("W", "W", "нДж")),
        "Почему при раздвигании пластин энергия заряженного отключённого конденсатора растёт, а подключённого к источнику — убывает?",
        (("d", "1/x"), ("C", "x")),
        (Parameter("d", "Расстояние между пластинами", "мм", 1, 10, 2, 0.5),
         Parameter("S", "Площадь пластины", "см²", 50, 400, 200, 10),
         Parameter("eps", "Между пластинами", "", 1, 7, 1, 1, FILLERS),
         Parameter("U0", "Напряжение источника", "В", 10, 300, 100, 10),
         Parameter("linked", "Источник", "", 0, 1, 1, 1, (("Подключён", 1.0), ("Отключён после зарядки", 0.0)))),
        plate_capacitor, equal_axes=False, axis_labels=("ширина пластины, см", "зазор, мм"),
    ),
    Experiment(
        "electro.emf",
        "Найти ЭДС и внутреннее сопротивление источника по показаниям амперметра и вольтметра.",
        ("Меняйте внешнее сопротивление и запишите не меньше шести пар I и U.",
         "Постройте график U от I. Он пересекает ось U при U = ℰ, а его наклон равен −r.",
         "Найдите сопротивление, при котором полезная мощность наибольшая, и запишите КПД.",
         "Установите R = 0 и измерьте ток короткого замыкания."),
        (Quantity("R", "R", "Ом"), Quantity("I", "I", "А", 0.005), Quantity("U", "U", "В", 0.005),
         Quantity("P", "P полезная", "Вт"), Quantity("eta", "КПД", "%")),
        "Чему равны ЭДС и внутреннее сопротивление? Выгодно ли питать прибор в режиме наибольшей мощности?",
        (("I", "x"), ("U", "x")),
        (Parameter("R", "Внешнее сопротивление", "Ом", 0, 20, 4, 0.5),
         Parameter("emf", "ЭДС источника", "В", 1, 12, 6, 0.5),
         Parameter("r", "Внутреннее сопротивление", "Ом", 0.5, 5, 1, 0.5)),
        real_source, axis_labels=("", ""),
    ),
    Experiment(
        "electro.semiconductors",
        "Снять вольт-амперную характеристику диода и найти по ней отношение постоянной Больцмана к элементарному заряду.",
        ("Для кремниевого диода меняйте напряжение источника от 0,7 до 5 В и сопротивление резистора. Запишите не меньше восьми пар U и I.",
         "Постройте график ln I от U. При U намного больше 0,03 В его наклон равен e/kT.",
         "Вычислите k/e, взяв температуру в кельвинах.",
         "Смените полярность источника и запишите обратный ток.",
         "Повторите измерения при другой температуре и для германия."),
        (Quantity("source", "ℰ", "В"), Quantity("R", "R", "Ом"), Quantity("temp", "t", "°C"),
         Quantity("U", "U", "В", 0.001), Quantity("I", "I", "мА", 0.01)),
        "Почему при нагревании обратный ток растёт, а прямое напряжение при том же токе падает?",
        (("U", "x"), ("I", "ln x")),
        (Parameter("source", "Напряжение источника", "В", -5, 5, 2, 0.1),
         Parameter("R", "Сопротивление резистора", "Ом", 100, 10000, 500, 100),
         Parameter("temp", "Температура диода", "°C", -20, 80, 20, 5),
         Parameter("kind", "Материал", "", 0, 1, 0, 1, (("Кремний", 0.0), ("Германий", 1.0)))),
        diode, axis_labels=("", ""),
    ),
    Experiment(
        "electro.charged-motion",
        "Проверить зависимость радиуса и периода обращения частицы от скорости и магнитного поля, получить винтовую линию и дрейф.",
        ("Установите E = 0 и угол 90°. Меняйте B и записывайте радиус и период.",
         "Постройте график R от 1/B и найдите по наклону отношение массы к заряду.",
         "Меняйте скорость и убедитесь, что период от неё не зависит.",
         "Уменьшите угол до 60°, выберите вид сбоку и запишите шаг винта.",
         "Верните угол 90°, включите поле E и подберите скорость, при которой частица летит прямо."),
        (Quantity("B", "B", "Тл"), Quantity("v", "v", "10⁵ м/с"), Quantity("angle", "α", "°"),
         Quantity("E", "E", "кВ/м"), Quantity("R", "R", "см", 0.01), Quantity("T", "T", "нс", 0.005),
         Quantity("h", "шаг h", "см", 0.01), Quantity("drift", "E/B", "10⁵ м/с")),
        "Почему период не зависит от скорости? Что общего у частиц, которые летят через скрещённые поля по прямой?",
        (("B", "1/x"), ("R", "x")),
        (Parameter("kind", "Частица", "", 0, 3, 0, 1, PARTICLES),
         Parameter("v", "Скорость", "10⁵ м/с", 1, 50, 10, 1),
         Parameter("B", "Магнитная индукция", "Тл", 0.1, 2, 0.5, 0.05),
         Parameter("angle", "Угол между скоростью и полем", "°", 30, 90, 90, 5),
         Parameter("E", "Электрическое поле", "кВ/м", 0, 1000, 0, 50),
         Parameter("side", "Вид", "", 0, 1, 0, 1, (("Вдоль поля B", 0.0), ("Сбоку", 1.0)))),
        charge_in_fields, axis_labels=("см", "y, см"),
    ),
    Experiment(
        "electro.self-induction",
        "Исследовать нарастание и спад тока в катушке и найти её индуктивность.",
        ("Запустите опыт и найдите на графике момент, когда ток достигает 63 % наибольшего.",
         "Меняйте индуктивность и запишите постоянную времени τ для пяти значений.",
         "Постройте график τ от L. Его наклон равен 1/R.",
         "Меняйте R₂ и сравните напряжение при размыкании с ЭДС источника.",
         "Сравните энергию поля при токах, отличающихся вдвое."),
        (Quantity("emf", "ℰ", "В"), Quantity("R", "R", "Ом"), Quantity("L", "L", "Гн"),
         Quantity("R2", "R₂", "Ом"), Quantity("tau", "τ", "мс", 0.01), Quantity("I", "I до размыкания", "А", 0.005),
         Quantity("W", "W поля", "Дж"), Quantity("Umax", "U на R₂", "В", 0.01)),
        "Откуда берётся напряжение, во много раз большее ЭДС источника? Куда уходит энергия поля?",
        (("L", "x"), ("tau", "x")),
        (Parameter("emf", "ЭДС источника", "В", 1, 24, 12, 1),
         Parameter("R", "Сопротивление катушки", "Ом", 2, 50, 10, 1),
         Parameter("L", "Индуктивность", "Гн", 0.1, 5, 1, 0.1),
         Parameter("R2", "Сопротивление R₂", "Ом", 10, 500, 100, 10)),
        inductor_switching, axis_labels=("", ""),
    ),
    Experiment(
        "electro.lc-circuit",
        "Проверить формулу Томсона и увидеть, как сопротивление гасит колебания.",
        ("Установите R = 0 и запишите период для пяти значений ёмкости.",
         "Постройте график T² от C и найдите индуктивность по наклону 4π²L.",
         "Увеличивайте R и следите за логарифмическим декрементом.",
         "Найдите сопротивление, при котором колебания исчезают, и сравните его с 2√(L/C)."),
        (Quantity("L", "L", "мГн"), Quantity("C", "C", "мкФ"), Quantity("R", "R", "Ом"),
         Quantity("U0", "U₀", "В"), Quantity("T", "T", "мс", 0.005), Quantity("T0", "2π√(LC)", "мс"),
         Quantity("Im", "I наибольший", "мА", 0.01), Quantity("delta", "декремент")),
        "В какие моменты вся оставшаяся энергия сосредоточена в катушке? Как заметить потери по графику?",
        (("C", "x"), ("T", "x²")),
        (Parameter("L", "Индуктивность", "мГн", 1, 100, 10, 1),
         Parameter("C", "Ёмкость", "мкФ", 0.1, 10, 1, 0.1),
         Parameter("R", "Сопротивление", "Ом", 0, 400, 10, 5),
         Parameter("U0", "Начальное напряжение", "В", 5, 100, 20, 5)),
        lc_circuit, axis_labels=("", ""),
    ),
    Experiment(
        "electro.ac",
        "Снять резонансную кривую последовательной цепи и проверить закон Ома для переменного тока.",
        ("Меняйте частоту и найдите резонанс: сдвиг фаз равен нулю.",
         "Запишите ток на шести частотах по обе стороны от резонанса.",
         "Постройте график 1/I² от X². Он пересекает вертикальную ось в точке R²/U², наклон равен 1/U².",
         "Сравните напряжения на катушке и конденсаторе с напряжением источника.",
         "Увеличьте R и сравните форму резонансной кривой."),
        (Quantity("f", "f", "Гц"), Quantity("R", "R", "Ом"), Quantity("X", "X = X_L − X_C", "Ом"),
         Quantity("I", "I", "А", 0.005), Quantity("phi", "φ", "°"), Quantity("UR", "U_R", "В", 0.005),
         Quantity("UL", "U_L", "В", 0.005), Quantity("UC", "U_C", "В", 0.005), Quantity("P", "P", "Вт")),
        "Почему сумма показаний вольтметров на трёх элементах больше напряжения источника? Нарушается ли закон сохранения энергии при резонансе?",
        (("X", "x²"), ("I", "1/x²")),
        (Parameter("f", "Частота", "Гц", 10, 500, 100, 1),
         Parameter("R", "Сопротивление", "Ом", 5, 200, 40, 5),
         Parameter("L", "Индуктивность", "мГн", 10, 500, 100, 10),
         Parameter("C", "Ёмкость", "мкФ", 1, 100, 10, 1),
         Parameter("U", "Действующее напряжение", "В", 5, 50, 20, 5)),
        series_rlc, axis_labels=("", "напряжение, В"),
    ),
    Experiment(
        "electro.maxwell",
        "Измерить длину электромагнитной волны и найти её скорость в вакууме и в веществе.",
        ("Установите ε = 1 и запишите длину волны для пяти частот.",
         "Постройте график λ от 1/f. Его наклон равен скорости волны.",
         "Повторите измерения при ε = 4 и сравните скорости.",
         "Проверьте, что отношение E₀/B₀ равно скорости волны.",
         "Удвойте E₀ и посмотрите, во сколько раз выросла интенсивность."),
        (Quantity("f", "f", "МГц"), Quantity("eps", "ε"), Quantity("E0", "E₀", "В/м"),
         Quantity("wave", "λ", "м", 0.01), Quantity("B0", "B₀", "нТл", 0.01),
         Quantity("S", "интенсивность", "мВт/м²")),
        "Как скорость волны зависит от диэлектрической проницаемости? Меняется ли частота волны в веществе?",
        (("f", "1/x"), ("wave", "x")),
        (Parameter("f", "Частота", "МГц", 100, 500, 200, 10),
         Parameter("eps", "Проницаемость среды ε", "", 1, 9, 1, 0.5),
         Parameter("E0", "Амплитуда E₀", "В/м", 1, 100, 10, 1)),
        plane_wave, equal_axes=False, axis_labels=("x, м", "E/E₀"),
    ),
)

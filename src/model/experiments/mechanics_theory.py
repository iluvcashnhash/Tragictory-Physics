"""Analytical mechanics, waves in solids and thermodynamic equilibrium."""
import math

import numpy as np

from .core import (
    BLUE, G, GREEN, GREY, RED, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Label,
    Line, Parameter, Quantity, Run, integrate,
)

R = 8.314


def comma(value: float, digits: int = 3) -> str:
    """Short decimal for notes."""
    return f"{value:.{digits}g}".replace(".", ",")


def tidy(value: float) -> float:
    """Remove the noise of integration and the sign of zero."""
    return round(float(value), 4) + 0.0


def segment(x0, y0, x1, y1, color=GREY, width=2, dash=False) -> Line:
    return Line(np.array([x0, x1], float), np.array([y0, y1], float), color, width, dash)


def polygon_area(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Area inside closed curves whose points run along the last axis."""
    return np.abs((x * np.roll(y, -1, -1) - np.roll(x, -1, -1) * y).sum(-1)) / 2


# --- Principle of least action ------------------------------------------------

BALL, SPRING = 0, 1
SPRING_PERIOD, SPRING_START = 3.0, 1.5  # s, m


def true_history(system: int, tau: float, t: np.ndarray) -> np.ndarray:
    """Real motion: a ball coming back after τ, or a load released from rest on a spring."""
    if system == BALL:
        return G / 2 * t * (tau - t)
    return SPRING_START * np.cos(2 * math.pi / SPRING_PERIOD * t)


def action(system: int, m: float, tau: float, a: float, n: int, points: int = 2001) -> float:
    """∫(T − U)dt along the real motion bent by a·sin(nπt/τ), by Simpson's rule."""
    t = np.linspace(0, tau, points)
    bend = n * math.pi / tau
    x = true_history(system, tau, t) + a * np.sin(bend * t)
    v = a * bend * np.cos(bend * t)
    if system == BALL:
        lagrangian = m * (v + G / 2 * (tau - 2 * t)) ** 2 / 2 - m * G * x
    else:
        w = 2 * math.pi / SPRING_PERIOD
        lagrangian = m * (v - SPRING_START * w * np.sin(w * t)) ** 2 / 2 - m * w**2 * x**2 / 2
    weights = np.where(np.arange(points) % 2, 4.0, 2.0)
    weights[[0, -1]] = 1
    return float((weights * lagrangian).sum() * t[1] / 3)


def least_action(p) -> Run:
    """Trial histories with fixed ends compared with the real motion."""
    system, m, tau, a, n = int(p["system"]), p["m"], p["tau"], p["a"], int(p["n"])
    t = np.linspace(0, tau, 241)
    real = true_history(system, tau, t)
    wave = np.sin(n * math.pi * t / tau)
    best, value = action(system, m, tau, 0, n), action(system, m, tau, a, n)
    curvature = action(system, m, tau, 1, n) - best  # the action is exactly quadratic in a
    places = np.linspace(-2, 2, 81)
    kind = 0 if abs(curvature) < 1e-6 * m else math.copysign(1, curvature)
    note = ("Действие не изменилось: по истечении τ все такие движения сходятся, и каждое возможно на самом деле."
            if not kind else
            "Для этого семейства действие настоящего движения наименьшее." if kind > 0 else
            "τ больше полупериода: действие настоящего движения уже не минимально, но по-прежнему стационарно.")
    low = min(real.min(), 0) - 2.3
    high = max(real.max(), 0) + 2.3
    return Run(
        t, {"S": value, "dS": value - best},
        bodies=[Body(t, real, GREEN, 15), Body(t, real + a * wave, YELLOW, 15)],
        lines=[Line(t, real + size * wave, "#33456a", 1) for size in (-2, -1, 1, 2)]
        + [Line(t, real, GREEN, 3), Line(t, real + a * wave, YELLOW, 3, a == 0)],
        curves=[Curve("S(a), Дж·с", best + curvature * places**2, YELLOW, places),
                Curve("S настоящего движения", 0 * places + best, GREEN, places)],
        curve_axis="отклонение a, м", marker=a, note=note,
        view=((-0.03 * tau, 1.03 * tau), (low, high)), playback=4,
    )


# --- Noether's theorem --------------------------------------------------------

STRAIGHT, FLAT, BEADS, SCREW = range(4)
TUBE_MASS, TUBE_K, TUBE_SHIFT = 0.1, 4.0, 0.06  # kg, N/m, m


def tube_energy(field: int, pitch: float, x, y, z):
    """Potential energy of the four elastic channels stretched along z."""
    wave = 2 * math.pi / pitch
    if field == FLAT:
        return TUBE_K * (x * x + 1.6 * y * y) / 2
    if field == BEADS:
        return TUBE_K * (x * x + y * y) * (1 + 0.5 * np.cos(wave * z)) / 2
    shift = TUBE_SHIFT if field == SCREW else 0.0
    return TUBE_K * ((x - shift * np.cos(wave * z)) ** 2 + (y - shift * np.sin(wave * z)) ** 2) / 2


def tube_path(field: int, pitch: float, pump: float, time: np.ndarray, spin: float) -> np.ndarray:
    """Coordinates and velocities; ``pump`` makes the stiffness oscillate in time."""
    wave, rate = 2 * math.pi / pitch, TUBE_K / TUBE_MASS
    cos, sin = math.cos, math.sin
    shift = TUBE_SHIFT if field == SCREW else 0.0

    def derivative(s, t):
        x, y, z, vx, vy, vz = s
        k = rate * (1 + pump * sin(5.0 * t))
        if field == FLAT:
            return vx, vy, vz, -k * x, -1.6 * k * y, 0.0
        if field == BEADS:
            grow = 1 + 0.5 * cos(wave * z)
            return vx, vy, vz, -k * grow * x, -k * grow * y, k * 0.25 * wave * sin(wave * z) * (x * x + y * y)
        cx, cy = shift * cos(wave * z), shift * sin(wave * z)
        # The force along z follows from the turn of the channel's centre.
        return vx, vy, vz, -k * (x - cx), -k * (y - cy), -k * wave * (x * cy - y * cx)

    state = (0.12, 0.0, 0.0, 0.0, spin, 0.45)
    path = [state]
    h = float(time[1] - time[0])
    for t in time[:-1].tolist():
        s = path[-1]
        k1 = derivative(s, t)
        k2 = derivative([q + h / 2 * k for q, k in zip(s, k1)], t + h / 2)
        k3 = derivative([q + h / 2 * k for q, k in zip(s, k2)], t + h / 2)
        k4 = derivative([q + h * k for q, k in zip(s, k3)], t + h)
        path.append(tuple(q + h / 6 * (a + 2 * b + 2 * c + d) for q, a, b, c, d in zip(s, k1, k2, k3, k4)))
    return np.array(path)


def noether(p) -> Run:
    """Which of E, P and M survive in channels of different symmetry."""
    field, pitch, pump = int(p["field"]), p["b"], p["pump"]
    t = np.linspace(0, p["t"], 1201)
    x, y, z, vx, vy, vz = tube_path(field, pitch, pump, t, p["spin"]).T
    momentum = TUBE_MASS * vz
    spin = TUBE_MASS * (x * vy - y * vx)
    energy = (TUBE_MASS * (vx**2 + vy**2 + vz**2) / 2
              + tube_energy(field, pitch, x, y, z) * (1 + pump * np.sin(5.0 * t)))
    d_p, d_m = momentum - momentum[0], spin - spin[0]
    joint = d_m + pitch * d_p / (2 * math.pi)
    low, high = min(z.min(), 0) - 0.05, max(z.max(), 1.0) + 0.05
    centre = (low + high) / 2
    axis = np.linspace(low, high, 500)
    turn = 2 * math.pi * axis / pitch
    ring = np.linspace(0, 2 * math.pi, 60)
    down = -0.62
    if field == SCREW:
        guide = [Line(axis, TUBE_SHIFT * np.cos(turn), VIOLET, 3)]
        end = (TUBE_SHIFT * np.cos(ring), TUBE_SHIFT * np.sin(ring))
    elif field == BEADS:
        width = 0.16 / np.sqrt(1 + 0.5 * np.cos(turn))
        guide = [Line(axis, side * width, VIOLET) for side in (-1, 1)]
        end = (0.16 * np.cos(ring), 0.16 * np.sin(ring))
    else:
        guide = [segment(low, side * 0.16, high, side * 0.16, VIOLET) for side in (-1, 1)]
        end = (0.16 * np.cos(ring), 0.16 / math.sqrt(1.6 if field == FLAT else 1) * np.sin(ring))
    names = {STRAIGHT: "Прямой круглый жёлоб: сохраняются и Pz, и Mz.",
             FLAT: "Сплюснутый жёлоб: сдвиг вдоль z — симметрия, поворот — нет.",
             BEADS: "Жёлоб с перетяжками: поворот — симметрия, сдвиг — нет.",
             SCREW: "Винт: порознь Pz и Mz меняются, но ΔMz + bΔPz/2π = 0."}
    unit = 1e-3
    return Run(
        t, {"dE": tidy(100 * (energy[-1] / energy[0] - 1)), "dP": tidy(d_p[-1] / unit), "dM": tidy(d_m[-1] / unit),
            "dI": tidy(joint[-1] / unit)},
        bodies=[Body(z, x, YELLOW, 14, trail=True), Body(centre + y, down + x, YELLOW, 14, trail=True)],
        lines=[segment(low, 0, high, 0, dash=True), *guide,
               Line(centre + end[1], down + end[0], VIOLET, 3 if field == SCREW else 2)],
        labels=[Label("вид сбоку", low + 0.18, 0.3), Label("вид вдоль оси z", centre - 0.55, down)],
        curves=[Curve("ΔMz, 10⁻³ кг·м²/с", d_m / unit, BLUE),
                Curve("bΔPz/2π, 10⁻³ кг·м²/с", d_p * pitch / (2 * math.pi) / unit, YELLOW),
                Curve("сумма", joint / unit, GREEN)],
        note=names[field] + (" Жёсткость меняется со временем, поэтому энергия не сохраняется." if pump else
                             " Поле не зависит от времени: энергия постоянна."),
        view=((low, high), (-0.85, 0.38)), playback=10,
    )


# --- Central field ------------------------------------------------------------

def central_potential(n: float, r):
    """Attraction F = (r/1 m)^(n−1) N; the potential is logarithmic at n = 0."""
    return np.log(r) if n == 0 else r**n / n


def turning_points(n: float, v: float) -> tuple[float, float]:
    """Both turning points for a start at r = 1 m across the radius; one of them is the start."""
    energy = v * v / 2 + float(central_potential(n, 1.0))

    def excess(r):
        return energy - float(central_potential(n, r)) - v * v / (2 * r * r)

    # The other root lies on the side to which the radial force pushes the body.
    near = 1 + 1e-7 * math.copysign(1, v - 1)
    far = near
    while excess(far) > 0:
        far *= 1.2 if v > 1 else 1 / 1.2
    for _ in range(80):
        middle = (near + far) / 2
        near, far = (middle, far) if excess(middle) > 0 else (near, middle)
    return (1.0, near) if v > 1 else (near, 1.0)


def apsidal_angle(n: float, v: float) -> float:
    """Turn of the radius vector between two passages of the nearest point, in revolutions."""
    low, high = turning_points(n, v)
    energy = v * v / 2 + float(central_potential(n, 1.0))
    # In u = 1/r the ends are simple roots, removed by the Chebyshev nodes.
    count = 400
    angle = (np.arange(count) + 0.5) * math.pi / count
    u = (1 / low + 1 / high) / 2 + (1 / low - 1 / high) / 2 * np.cos(angle)
    under = 2 * (energy - central_potential(n, 1 / u)) - (v * u) ** 2
    weight = (1 / low - u) * (u - 1 / high)
    return float((v * np.sqrt(weight / under)).sum() / count)


def central_field(p) -> Run:
    """Orbit in an attractive field U ∝ rⁿ and its effective potential."""
    n, v = p["n"], p["v"]
    steps, end = 6000, p["t"]
    h = end / steps
    x, y, vx, vy = 1.0, 0.0, 0.0, v
    path = [(x, y)]
    power = (n - 2) / 2

    def force(a, b):
        f = -(a * a + b * b) ** power
        return f * a, f * b

    for _ in range(steps):
        a1, b1 = force(x, y)
        x2, y2, u2, w2 = x + h / 2 * vx, y + h / 2 * vy, vx + h / 2 * a1, vy + h / 2 * b1
        a2, b2 = force(x2, y2)
        x3, y3, u3, w3 = x + h / 2 * u2, y + h / 2 * w2, vx + h / 2 * a2, vy + h / 2 * b2
        a3, b3 = force(x3, y3)
        x4, y4, u4, w4 = x + h * u3, y + h * w3, vx + h * a3, vy + h * b3
        a4, b4 = force(x4, y4)
        x, y = x + h / 6 * (vx + 2 * u2 + 2 * u3 + u4), y + h / 6 * (vy + 2 * w2 + 2 * w3 + w4)
        vx, vy = vx + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4), vy + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        path.append((x, y))
    path = np.array(path[::5])
    t = np.linspace(0, end, len(path))
    circle = abs(v - 1) < 1e-9
    low, high = (1.0, 1.0) if circle else turning_points(n, v)
    turn = None if circle else apsidal_angle(n, v)
    ring = np.linspace(0, 2 * math.pi, 100)
    energy = v * v / 2 + float(central_potential(n, 1.0))
    r = np.linspace(max(0.75 * low, 0.1), 1.25 * high, 300)
    well = central_potential(n, r) + v * v / (2 * r * r)
    top = energy + 0.8 * (energy - well.min()) + 0.05
    closed = turn is not None and min(abs(turn * k - round(turn * k)) for k in (1, 2)) < 1e-6
    size = 1.12 * high
    return Run(
        t, {"rmin": low, "rmax": high, "turn": turn},
        bodies=[Body(0 * t, 0 * t, WHITE, 12), Body(path[:, 0], path[:, 1], YELLOW, 16, trail=True)],
        lines=[Line(low * np.cos(ring), low * np.sin(ring), BLUE, dash=True),
               Line(high * np.cos(ring), high * np.sin(ring), VIOLET, dash=True),
               Line(np.column_stack([0 * t, path[:, 0]]), np.column_stack([0 * t, path[:, 1]]))],
        curves=[Curve("U эфф, Дж", np.where(well <= top, well, np.nan), YELLOW, r),
                Curve("полная энергия E, Дж", 0 * r + energy, GREEN, r)],
        curve_axis="расстояние до центра r, м", marker=1.0,
        note="Окружность: расстояние до центра не меняется, поворот орбиты определить нельзя." if circle else
        "Орбита замкнута." if closed else "Орбита не замыкается и рисует розетку.",
        view=((-2 * size, 2 * size), (-size, size)), playback=12,
    )


# --- Small oscillations -------------------------------------------------------

DALTON = 1.66054e-27
BOND = 116.0  # pm


def triatomic(p) -> Run:
    """Longitudinal vibrations of a linear symmetric molecule and their decomposition."""
    side, middle, k = p["m"], p["M"], p["k"]
    unit = 1e-15**2 / DALTON  # time in fs, masses in daltons
    slow = math.sqrt(k * unit / side)
    fast = math.sqrt(k * unit * (1 / side + 2 / middle))
    t = np.linspace(0, 100, 1001)
    a = 26.0
    start = np.array({0: (-a, 0, a), 1: (a, -2 * a * side / middle, a), 2: (a, 0, 0)}[int(p["start"])], float)
    if p["start"] == 1:
        start *= min(1, 45 / abs(start[1]))
    whole = (side * (start[0] + start[2]) + middle * start[1]) / (2 * side + middle)
    odd = (start[2] - start[0]) / 2
    even = (start[0] + start[2]) / 2 - whole
    first = np.outer(np.cos(slow * t), odd * np.array([-1, 0, 1]))
    second = np.outer(np.cos(fast * t), even * np.array([1, -2 * side / middle, 1]))
    rest = np.array([-BOND, 0, BOND])
    rows = ((first + second + whole, 2.0), (first, 1.0), (second, 0.0))
    zigzag = np.array([0, 0, *([0.09, -0.09] * 4), 0, 0])
    share = np.concatenate([[0, 0.15], np.linspace(0.2, 0.8, 8), [0.85, 1]])
    lines, bodies = [], []
    for x0 in rest:
        lines.append(segment(x0, -0.35, x0, 2.35, "#33456a", 1, True))
    sizes = [round(12 + 3.2 * mass ** (1 / 2.2)) for mass in (side, middle, side)]
    for shift, level in rows:
        x = rest + shift
        for i in (0, 1):
            lines.append(Line(x[:, i:i + 1] + (x[:, i + 1] - x[:, i])[:, None] * share, level + zigzag, GREY, 2))
        bodies += [Body(x[:, i], 0 * t + level, (YELLOW, RED, BLUE)[i], min(sizes[i], 48)) for i in range(3)]
    move = rows[0][0]
    return Run(
        t, {"nu1": 1000 * slow / (2 * math.pi), "nu2": 1000 * fast / (2 * math.pi)},
        bodies=bodies, lines=lines,
        labels=[Label("движение", -225, 2), Label("мода 1", -225, 1), Label("мода 2", -225, 0)],
        curves=[Curve("левый атом, пм", move[:, 0], YELLOW), Curve("средний, пм", move[:, 1], RED),
                Curve("правый, пм", move[:, 2], BLUE)],
        curve_axis="t, фс",
        note="Смещения преувеличены. Верхний ряд — сумма двух нижних"
             + (f" и общего сдвига на {comma(whole)} пм: это мода с нулевой частотой." if abs(whole) > 1e-9 else "."),
        view=((-260, 200), (-0.5, 2.5)), playback=12,
    )


# --- Poisson brackets and Liouville's theorem ----------------------------------

def phase_drop(p) -> Run:
    """A drop of initial states of a pendulum (1 kg, 1 m) carried by the phase flow."""
    nonlinear, gamma, radius = p["system"] == 0, p["gamma"], p["r"]
    t = np.linspace(0, p["t"], 401)
    angle = np.linspace(0, 2 * math.pi, 600, endpoint=False)
    rng = np.random.default_rng(3)
    inside = np.sqrt(rng.random(250)) * np.exp(2j * math.pi * rng.random(250))
    points = np.concatenate([np.exp(1j * angle), inside, [0]]) * radius
    w = math.sqrt(G)
    state = np.array([math.radians(p["angle"]) + points.real, w * points.imag])
    pull = np.sin if nonlinear else (lambda q: q)
    path = integrate(lambda s: np.array([s[1], -G * pull(s[0]) - gamma * s[1]]), state, t)
    q, v = path[:, 0], path[:, 1]
    edge_q, edge_v = q[:, :600], v[:, :600]
    area = polygon_area(edge_q, edge_v)
    lines = []
    for limit in (0.5, 1.0, 1.5, 2.0, 2.6):
        theta = limit * np.sin(np.linspace(-math.pi / 2, math.pi / 2, 100))
        rate = (np.sqrt(2 * G * np.maximum(np.cos(theta) - math.cos(limit), 0)) if nonlinear
                else w * np.sqrt(np.maximum(limit**2 - theta**2, 0)))
        lines += [Line(theta, rate, "#33456a", 1), Line(theta, -rate, "#33456a", 1)]
    lines += [Line(np.append(edge_q[0], edge_q[0, 0]), np.append(edge_v[0], edge_v[0, 0]), GREY, 2, True),
              Line(np.column_stack([edge_q, edge_q[:, :1]]), np.column_stack([edge_v, edge_v[:, :1]]),
                   GREEN, 2)]
    return Run(
        t, {"G0": area[0], "G": area[-1], "ratio": area[-1] / area[0], "dq": float(np.ptp(edge_q[-1]))},
        bodies=[Body(q[:, -1], v[:, -1], YELLOW, 10)], lines=lines,
        clouds=[Cloud(q[:, 600:-1], v[:, 600:-1], BLUE, 4)],
        labels=[Label("начало", math.radians(p["angle"]), 1.35 * w * radius + 0.9, GREY)],
        curves=[Curve("площадь капли Γ, Дж·с", area, GREEN),
                Curve("Γ₀·exp(−γt)", area[0] * np.exp(-gamma * t), YELLOW),
                Curve("ширина капли Δθ, рад", np.ptp(edge_q, axis=1), BLUE)],
        note="Трения нет: форма меняется, площадь постоянна." if not gamma else
        "Трение сжимает каплю: теорема Лиувилля к такой системе неприменима.",
        view=((-3.2, 3.2), (-9.5, 9.5)), playback=10,
    )


# --- Canonical transformations -------------------------------------------------

SWAP, ACTION, AMPLITUDE, STRETCH, SQUEEZE = range(1, 6)  # numbers shown in the journal
MAPS = {
    SWAP: lambda q, p, turn: (p, -q),
    ACTION: lambda q, p, turn: (turn, (q * q + p * p) / 2),
    AMPLITUDE: lambda q, p, turn: (turn, np.hypot(q, p)),
    STRETCH: lambda q, p, turn: (2 * q, p),
    SQUEEZE: lambda q, p, turn: (2 * q, p / 2),
}


def canonical_map(p) -> Run:
    """A drop of oscillator states (m = ω = 1) drawn in old and in new variables."""
    kind, amplitude, size = int(p["map"]), p["A"], p["s"]
    change = MAPS[kind]
    t = np.linspace(0, 2 * math.pi, 301)
    ring = np.linspace(0, 2 * math.pi, 241)
    # The drop turns clockwise as a whole; its phase Q is counted from the axis p.
    drop = amplitude + size * np.exp(1j * ring)
    q = np.abs(drop) * np.sin(np.angle(drop) + t[:, None])
    v = np.abs(drop) * np.cos(np.angle(drop) + t[:, None])
    turn = np.angle(drop) + t[:, None]
    new_q, new_p = change(q, v, turn)
    centre = (amplitude * np.sin(t), amplitude * np.cos(t))
    path_q, path_p = change(*centre, t)
    old_area = float(polygon_area(q[0, :-1], v[0, :-1]))
    new_area = float(polygon_area(new_q[0, :-1], new_p[0, :-1]))

    def ratio(radius):
        shape = amplitude + radius * np.exp(1j * ring[:-1])
        a, b = change(shape.imag, shape.real, np.angle(shape))
        return float(polygon_area(a, b))

    phase = kind in (ACTION, AMPLITUDE)
    right = 8.2 if phase else 11.5
    base = -3.2 if phase else 0.0
    sizes = np.linspace(0.05, 0.8, 16)
    old = polygon_area(*(lambda c: (c.imag, c.real))(sizes[:, None] * np.exp(1j * ring[:-1])))
    new = np.array([ratio(s) for s in sizes])
    jacobian = {SWAP: 1.0, ACTION: 1.0, AMPLITUDE: 1 / amplitude, STRETCH: 2.0, SQUEEZE: 1.0}[kind]
    canonical = kind not in (AMPLITUDE, STRETCH)
    ends = 7.4 if phase else 6.6 if kind != SWAP else 3.6
    lines = [segment(-3.6, 0, 3.6, 0, "#3d5075", 1), segment(0, -3.6, 0, 3.6, "#3d5075", 1),
             segment(right + (0 if phase else -ends), base, right + ends, base, "#3d5075", 1),
             segment(right, -3.6 if not phase else base, right, 3.6, "#3d5075", 1),
             Line(amplitude * np.sin(ring), amplitude * np.cos(ring), GREY, dash=True),
             Line(right + path_q, base + path_p, GREY, dash=True),
             Line(q, v, GREEN, 3), Line(right + new_q, base + new_p, YELLOW, 3)]
    return Run(
        t, {"old": old_area, "new": new_area, "J": jacobian},
        bodies=[Body(centre[0], centre[1], GREEN, 9), Body(right + path_q, base + path_p, YELLOW, 9)],
        lines=lines,
        labels=[Label("q", 3.9, 0), Label("p", 0.3, 3.5), Label("Q", right + ends + 0.35, base),
                Label("P", right + 0.35, 3.5)],
        curves=[Curve("новая площадь", new, YELLOW, old), Curve("если преобразование каноническое", old, GREEN, old)],
        curve_axis="площадь капли в старых переменных", marker=old_area,
        note=("Преобразование каноническое: площади слева и справа равны." if canonical else
              "Преобразование не каноническое: площадь справа другая.")
        + (" Траектория справа — горизонтальная прямая: P сохраняется." if phase else ""),
        view=((-4.2, 19), (-4, 4)), playback=9,
    )


# --- Adiabatic invariant --------------------------------------------------------

BOB = 1.0  # kg


def slow_pendulum(p) -> Run:
    """Pendulum whose thread is pulled through a hole: E changes, E/ω survives."""
    start, end, ramp = p["L0"], p["L1"], p["tau"]
    before, after = 2.0, 4.0
    total = before + ramp + after
    count = 1500
    h = total / count
    phase = math.radians(p["phase"])
    amplitude = math.radians(p["a0"])
    w0, w1 = math.sqrt(G / start), math.sqrt(G / end)

    def length(t):
        if t <= before:
            return start
        if t >= before + ramp:
            return end
        return start + (end - start) * (t - before) / ramp

    def derivative(t, angle, momentum):
        size = length(t)
        return momentum / (BOB * size * size), -BOB * G * size * angle

    # The given phase belongs to the moment when the pull begins.
    angle = amplitude * math.cos(phase - w0 * before)
    momentum = -amplitude * w0 * BOB * start**2 * math.sin(phase - w0 * before)
    path = [(angle, momentum)]
    t = np.linspace(0, total, count + 1)
    for now in t[:-1].tolist():
        a, b = path[-1]
        a1, b1 = derivative(now, a, b)
        a2, b2 = derivative(now + h / 2, a + h / 2 * a1, b + h / 2 * b1)
        a3, b3 = derivative(now + h / 2, a + h / 2 * a2, b + h / 2 * b2)
        a4, b4 = derivative(now + h, a + h * a3, b + h * b3)
        path.append((a + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4), b + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)))
    angle, momentum = np.array(path).T
    sizes = np.interp(t, [before, before + ramp], [start, end])
    energy = momentum**2 / (2 * BOB * sizes**2) + BOB * G * sizes * angle**2 / 2
    rate = np.sqrt(G / sizes)
    invariant = energy / rate
    final = math.sqrt(2 * energy[-1] / (BOB * G * end))
    x, y = sizes * np.sin(angle), -sizes * np.cos(angle)
    # Phase plane on the right: the first ellipse is drawn as a circle.
    ring = np.linspace(0, 2 * math.pi, 100)
    kick = amplitude * w0 * BOB * start**2
    unit, cx, cy = 0.45, 2.1, -1.05
    height = final * w1 * BOB * end**2 / kick
    grow = max(final / amplitude, height, 1.0)
    unit = min(unit, 0.95 / grow)
    lines = [segment(-0.9, 0, -0.03, 0, WHITE, 4), segment(0.03, 0, 0.9, 0, WHITE, 4),
             Line(np.column_stack([0 * t, x]), np.column_stack([0 * t, y]), WHITE),
             segment(0, 0, 0, -max(start, end), "#33456a", 1, True),
             segment(cx - 1, cy, cx + 1, cy, "#3d5075", 1), segment(cx, cy - 1, cx, cy + 0.9, "#3d5075", 1),
             Line(cx + unit * np.cos(ring), cy + unit * np.sin(ring), GREY, 2, True),
             Line(cx + unit * final / amplitude * np.cos(ring), cy + unit * height * np.sin(ring), GREEN)]
    change = invariant[-1] / invariant[0] - 1
    return Run(
        t, {"w1": w1, "E1": 1000 * energy[-1], "I": 1000 * invariant[-1], "A1": math.degrees(final),
            "dI": 100 * change},
        bodies=[Body(x, y, YELLOW, 22), Body(cx + unit * angle / amplitude, cy + unit * momentum / kick, YELLOW, 11)],
        lines=lines,
        labels=[Label("θ", cx + 1.08, cy), Label("p", cx, cy + 1.0)],
        curves=[Curve("E/E₀", energy / energy[0], YELLOW), Curve("ω/ω₀", rate / w0, BLUE),
                Curve("I/I₀", invariant / invariant[0], GREEN)],
        note=f"Длина менялась за {comma(ramp / (2 * math.pi / w0))} начального периода. "
             + ("Действие I = E/ω почти сохранилось." if abs(change) < 0.03 else
                "Изменение было недостаточно медленным: действие I = E/ω заметно изменилось."),
        view=((-1.05, 3.3), (-2.15, 0.12)), playback=min(14, total),
    )


# --- Waves in an elastic medium --------------------------------------------------

# Density in kg/m³ and Lamé coefficients in GPa, rounded reference values.
MEDIA = (("Гранит", 2700, 30.0, 30.0), ("Перидотит, верхняя мантия", 3300, 76.0, 68.0),
         ("Лёд", 917, 6.6, 3.3), ("Вода", 1000, 2.2, 0.0))
FIELD, PULSE = 220.0, 14.0  # km


def wave_speeds(medium: int) -> tuple[float, float]:
    """Longitudinal and transverse speeds in km/s."""
    _, rho, lam, mu = MEDIA[medium]
    return math.sqrt((lam + 2 * mu) * 1e9 / rho) / 1000, math.sqrt(mu * 1e9 / rho) / 1000


def pulse(s):
    """A smooth jolt with its centre at s = 0; ``s`` in pulse widths."""
    return (1 - 2 * s * s) * np.exp(-s * s)


def seismic_waves(p) -> Run:
    """Plane jolt at x = 0 that sends a longitudinal and a transverse pulse."""
    medium, station = int(p["medium"]), p["x"]
    fast, slow = wave_speeds(medium)
    push, shear = p["push"], p["shear"] if slow else 0.0
    end = 1.15 * FIELD / (slow or fast)
    t = np.linspace(0, end, 260)
    columns = np.linspace(2, FIELD - 2, 90)
    levels = np.linspace(-20, 20, 7)
    x0, y0 = (g.ravel() for g in np.meshgrid(columns, levels))

    def displacement(x):
        along = push * pulse((x - fast * t[:, None]) / (PULSE / 2))
        across = shear * pulse((x - slow * t[:, None]) / (PULSE / 2)) if slow else 0 * along
        return along, across

    along, across = displacement(x0[None, :])
    seen_x, seen_y = displacement(np.array([[station]]))
    lines = [segment(station, -30, station, 30, WHITE, 1, True), segment(0, -26, 0, 26, RED, 5)]
    labels = [Label("очаг", 7, 32, RED), Label("станция", min(station, 205), -33)]
    front = fast * t
    lines.append(Line(np.column_stack([front, front]), np.tile([-25.0, 25.0], (len(t), 1)), YELLOW, 2))
    if slow:
        front = slow * t
        lines.append(Line(np.column_stack([front, front]), np.tile([-25.0, 25.0], (len(t), 1)), GREEN, 2))
    return Run(
        t, {"tp": station / fast, "ts": station / slow if slow else None,
            "lag": station / slow - station / fast if slow else None, "cl": fast, "ct": slow or None},
        bodies=[Body(station + 2.4 * seen_x[:, 0], 5.5 * seen_y[:, 0], WHITE, 15)],
        clouds=[Cloud(x0 + 2.4 * along, y0 + 5.5 * across, BLUE, 4)], lines=lines, labels=labels,
        curves=[Curve("смещение вдоль луча (P)", seen_x[:, 0], YELLOW),
                Curve("смещение поперёк луча (S)", seen_y[:, 0], GREEN)],
        note="В жидкости μ = 0: поперечной волны нет, пришла только продольная." if not slow else
        f"Волны P и S идут со скоростями {comma(fast)} и {comma(slow)} км/с. Смещения сильно преувеличены.",
        view=((-6, FIELD + 4), (-39, 39)), playback=12,
    )


# --- Thermodynamic potentials -----------------------------------------------------

FIRST_VOLUME = 10.0  # litres


def piston_energy(t: float, outside: float, v):
    """Changes of F and of Φ = F + p₀V from 10 l for one mole of an ideal gas, kJ."""
    free = -R * t * np.log(np.asarray(v, float) / FIRST_VOLUME) / 1000
    return free, free + outside * (v - FIRST_VOLUME) / 1000


def piston(p) -> Run:
    """Gas in a thermostat under a piston: release leads to the minimum of F + p₀V."""
    temperature, outside, v0 = p["T"], p["p0"], p["V"]
    best = R * temperature / outside
    t = np.linspace(0, 8, 1601)
    # Strong friction in the piston: the speed is proportional to the pressure difference.
    volume = integrate(lambda s: 40 * (best / s - 1), np.array([v0]), t)[:, 0]
    free, total = piston_energy(temperature, outside, v0)
    pressure = R * temperature / v0
    v = np.linspace(4, 60, 250)
    curve_f, curve_g = piston_energy(temperature, outside, v)
    ground = float(piston_energy(temperature, outside, best)[1])
    scale = 1.35
    limit = 9.5

    def height(value):
        return 5.3 + scale * (value - ground)

    drawn = height(curve_g)
    rng = np.random.default_rng(5)
    count = 60
    phase, speed = 2 * rng.random((2, count)), rng.uniform(0.5, 1.3, (2, count)) * math.sqrt(temperature / 300)
    fold = [np.abs((phase[i] + speed[i] * t[:, None] * 0.5) % 2 - 1) for i in (0, 1)]
    ball = height(piston_energy(temperature, outside, volume)[1])
    lines = [Line(np.array([64, 0, 0, 64.0]), np.array([0, 0, 3, 3.0]), WHITE, 3),
             Line(np.column_stack([volume, volume]), np.tile([0.0, 3.0], (len(t), 1)), YELLOW, 7),
             Line(np.column_stack([volume, volume + 9]), np.tile([1.5, 1.5], (len(t), 1)), WHITE, 3),
             Line(v, np.where(drawn < limit, drawn, np.nan), GREEN, 3),
             Line(np.column_stack([volume, volume]), np.column_stack([0 * t + 3, ball]), GREY, 1, True),
             segment(best, 3, best, 5.3, VIOLET, 2, True)]
    return Run(
        t, {"dF": float(free) + 0.0, "dG": float(total) + 0.0, "p": pressure},
        bodies=[Body(volume, ball, YELLOW, 18)], lines=lines,
        clouds=[Cloud(0.6 + (volume[:, None] - 1.8) * fold[0], 0.2 + 2.6 * fold[1], BLUE, 6)],
        curves=[Curve("ΔF, кДж", curve_f, BLUE, v), Curve("ΔΦ = ΔF + p₀ΔV, кДж", curve_g, GREEN, v)],
        curve_axis="объём V, л", marker=v0,
        note="Поршень уже в равновесии: Φ минимальна." if abs(v0 - best) < 0.3 else
        ("Газ давит слабее атмосферы и груза: " if pressure < outside else "Газ давит сильнее, чем атмосфера и груз: ")
        + "отпущенный поршень придёт туда, где Φ наименьшая (фиолетовый пунктир).",
        view=((-2, 67), (-0.5, limit)), playback=6,
    )


# --- Phase equilibrium --------------------------------------------------------------

# Antoine constants (mm Hg, °C) fitted to measured vapour pressure; molar mass in g/mol.
LIQUIDS = (("Вода", 8.07131, 1730.63, 233.426, 18.02), ("Этанол", 8.20417, 1642.89, 230.3, 46.07),
           ("Ацетон", 7.11714, 1210.595, 229.664, 58.08))
SAMPLE = 10.0  # g


def saturated_pressure(liquid: int, celsius):
    """Vapour pressure over the liquid, kPa."""
    _, a, b, c, _ = LIQUIDS[liquid]
    return 10 ** (a - b / (c + celsius)) * 0.133322


def vapour(p) -> Run:
    """Sealed cylinder with 10 g of a liquid and its own vapour, no air."""
    liquid, celsius, volume = int(p["liquid"]) - 1, p["t"], p["V"]
    molar = LIQUIDS[liquid][4]
    kelvin = celsius + 273.15
    ideal = SAMPLE / molar * R * kelvin / volume  # if everything has evaporated, kPa
    full = float(saturated_pressure(liquid, celsius))
    pressure = min(full, ideal)
    left = SAMPLE * (1 - pressure / ideal)
    t = np.linspace(0, 8, 401)
    count = int(np.clip(round(50 * pressure / kelvin * volume), 4, 700))
    rng = np.random.default_rng(8)
    top = 1 + volume * 0.45
    level = 0.9 * left / SAMPLE
    speed = 0.9 * math.sqrt(kelvin / 300 * 18 / molar)
    phase, rate = rng.random((2, count)) * 2, rng.uniform(0.4, 1.2, (2, count)) * speed
    x = np.abs((phase[0] + rate[0] * t[:, None]) % 2 - 1) * 5.6 + 0.2
    y = level + 0.15 + np.abs((phase[1] + rate[1] * t[:, None]) % 2 - 1) * (top - level - 0.45)
    span = next(limit for limit in (5, 20, 100, 400) if pressure <= limit)
    column = 9.6 * pressure / span
    marks = [span * i / 4 for i in range(5)]
    water = np.linspace(0.05, 0.95, 30) * 6
    lines = [Line(np.array([0, 0, 6, 6.0]), np.array([11, 0, 0, 11.0]), WHITE, 3),
             segment(0.1, top, 5.9, top, YELLOW, 7), segment(3, top, 3, top + 1.4, YELLOW, 4),
             segment(9, 0, 9, 9.6, "#33456a", 12)]
    if column > 0.02:
        lines.append(segment(9, 0, 9, column, RED, 8))
    lines += [segment(9.3, 9.6 * mark / span, 9.7, 9.6 * mark / span, GREY) for mark in marks]
    clouds = [Cloud(x, y, BLUE, 5)]
    if left > 1e-6:
        deep = np.linspace(0.12, 1, max(2, round(6 * left / SAMPLE))) * level
        gx, gy = (g.ravel() for g in np.meshgrid(water, deep))
        clouds.append(Cloud(gx, gy, "#4b86d8", 8))
        lines.append(segment(0.1, level + 0.05, 5.9, level + 0.05, BLUE, 3))
    grid = np.linspace(0, 110, 200)
    curve = saturated_pressure(liquid, grid)
    actual = np.minimum(curve, SAMPLE / molar * R * (grid + 273.15) / volume)
    return Run(
        t, {"T": kelvin, "p": pressure, "left": left},
        bodies=[], lines=lines, clouds=clouds,
        labels=[Label("манометр", 9, 10.4),
                *(Label(f"{comma(mark)} кПа", 10.9, 9.6 * mark / span, GREY) for mark in marks)],
        curves=[Curve("насыщенный пар, кПа", curve, GREEN, grid), Curve("давление в цилиндре, кПа", actual, YELLOW, grid)],
        curve_axis="температура t, °C", marker=celsius,
        note="Жидкость и пар в равновесии: давление зависит только от температуры." if left > 1e-6 else
        "Жидкость испарилась полностью: пар ненасыщенный, его давление меньше давления насыщенного.",
        view=((-5, 16), (-0.4, 11.3)), playback=8,
    )


EXPERIMENTS = (
    Experiment(
        slug="mechanics.least-action",
        goal="Сравнить действие настоящего движения с действием придуманных и выяснить, чем выделяется настоящее.",
        steps=("Выберите систему «Мяч, брошенный вверх», массу 0,5 кг, длительность 2 с, один изгиб. Нажмите «Запустить» и сравните два движения.",
               "Ставьте «Отклонение a» равным 0; 0,5; 1; 1,5 и 2 м, каждый раз нажимая «Записать в журнал».",
               "Постройте график S от a². Наклон должен быть равен π²m/(4τ), а отрезок на оси S — действию настоящего полёта −mg²τ³/24.",
               "Удалите старые строки журнала, поставьте «Число изгибов» 2 и повторите серию. Во сколько раз вырос наклон?",
               "Выберите «Груз на пружине, период 3 с», один изгиб и длительность 1 с, затем 1,5 с и 2 с. Для каждой длительности снимите новую серию по a, удалив старые строки, и запишите знак наклона."),
        columns=(Quantity("tau", "τ", "с"), Quantity("n", "изгибов"), Quantity("a", "a", "м"),
                 Quantity("S", "S", "Дж·с"), Quantity("dS", "S − S₀", "Дж·с")),
        question="Почему график S(a) симметричен и у настоящего движения горизонтален? Всегда ли действие наименьшее?",
        axes=(("a", "x²"), ("S", "x")),
        parameters=(Parameter("system", "Система", "", 0, 1, 0, 1,
                              (("Мяч, брошенный вверх", BALL), ("Груз на пружине, период 3 с", SPRING))),
                    Parameter("a", "Отклонение a", "м", -2, 2, 1, 0.1),
                    Parameter("n", "Число изгибов", "", 1, 3, 1, 1),
                    Parameter("tau", "Длительность τ", "с", 1, 3, 2, 0.1),
                    Parameter("m", "Масса", "кг", 0.1, 1, 0.5, 0.1)),
        model=least_action, equal_axes=False, axis_labels=("время t, с", "положение x, м"),
        scene="По горизонтали отложено время, по вертикали — положение тела. Зелёная линия и зелёная точка — настоящее движение по законам Ньютона. Жёлтые — придуманное движение, которое начинается и кончается там же и тогда же. Тёмные линии — другие члены этого семейства. На нижнем графике жёлтая кривая — действие S в зависимости от отклонения a, зелёная прямая — действие настоящего движения, белая вертикаль отмечает выбранное a.",
        idea="Действие S — это сумма величин (T − U)·Δt за всё движение. Мы искажаем настоящее движение на a·sin(nπt/τ), не трогая концов, и вычисляем S. Если настоящее движение стационарно, члена, пропорционального a, не будет, и изменение действия начнётся с a². Поэтому график S от a² — прямая, её отрезок на оси равен действию настоящего движения, а знак наклона показывает, минимум это или нет.",
        explanation="Для мяча (m = 0,5 кг, τ = 2 с, один изгиб) прямая имеет вид S = −16,04 + 0,617·a². При двух изгибах наклон вчетверо больше: 2,467. Он положителен, потому что лишняя кинетическая энергия изгиба всегда увеличивает действие. Для пружины наклон равен +0,685 при τ = 1 с, нулю при τ = 1,5 с (половина периода) и −0,480 при τ = 2 с.\n\nОтвет: в первом порядке по a действие не меняется, поэтому вершина параболы приходится на настоящее движение. Но это не всегда минимум: за время больше половины периода действие вдоль некоторых искажений убывает. Типичная ошибка — считать, что природа обязана минимизировать S; требуется лишь стационарность. Действие здесь вычислено, а не измерено прибором.",
    ),
    Experiment(
        slug="mechanics.noether",
        goal="По виду поля предсказать, какие величины сохраняются, и найти сохраняющуюся комбинацию для винтового поля.",
        steps=("Поставьте «Раскачка поля» 0, «Время наблюдения» 6 с, «Шаг b» 0,5 м. Переберите четыре жёлоба и для каждого запишите, что изменилось: ΔE, ΔPz или ΔMz.",
               "Удалите старые строки журнала. Выберите «Винтовой» жёлоб и записывайте измерения при времени наблюдения 1, 2, 3, 4, 5, 6, 7 и 8 с.",
               "Постройте график ΔMz от ΔPz. Точки должны лечь на прямую с наклоном −b/2π.",
               "Удалите старые строки и повторите серию при b = 1 м. Сравните наклоны.",
               "Верните b = 0,5 м и время 6 с, поставьте «Раскачка поля» 0,3. Какая величина перестала сохраняться, а какая комбинация уцелела?"),
        columns=(Quantity("b", "b", "м"), Quantity("t", "t", "с"), Quantity("dE", "ΔE/E", "%"),
                 Quantity("dP", "ΔPz", "10⁻³ кг·м/с", 0.005), Quantity("dM", "ΔMz", "10⁻³ кг·м²/с", 0.005),
                 Quantity("dI", "ΔMz + bΔPz/2π", "10⁻³ кг·м²/с")),
        question="Какое преобразование не меняет винтовой жёлоб и как из него получить сохраняющуюся величину?",
        axes=(("dP", "x"), ("dM", "x")),
        parameters=(Parameter("field", "Форма жёлоба", "", 0, 3, SCREW, 1,
                              (("Прямой круглый", STRAIGHT), ("Прямой сплюснутый", FLAT),
                               ("Круглый с перетяжками", BEADS), ("Винтовой", SCREW))),
                    Parameter("b", "Шаг b", "м", 0.3, 1, 0.5, 0.1),
                    Parameter("t", "Время наблюдения", "с", 1, 10, 6, 0.5),
                    Parameter("spin", "Поперечная скорость на старте", "м/с", -0.6, 0.6, 0.3, 0.1),
                    Parameter("pump", "Раскачка поля", "", 0, 0.4, 0, 0.1)),
        model=noether, axis_labels=("z, м", "x, м"),
        scene="Тело массой 0,1 кг летит вдоль оси z в упругом жёлобе, который притягивает его к своей середине. Вверху вид сбоку, внизу вид вдоль оси z. Жёлтая точка — тело, жёлтая линия — его след, фиолетовым показан жёлоб: у винтового это линия дна, у остальных — линия равной энергии. Серый пунктир — ось z. Нижний график: изменение момента импульса (синий), импульса, умноженного на b/2π (жёлтый), и их сумма (зелёная); белая вертикаль — текущий момент.",
        idea="По теореме Нётер каждому непрерывному преобразованию, которое не меняет поле, отвечает сохраняющаяся величина: сдвигу вдоль z — импульс Pz, повороту вокруг z — момент Mz, сдвигу во времени — энергия. Винт не переходит в себя ни при сдвиге, ни при повороте, но переходит при повороте на угол ε вместе со сдвигом на bε/2π. Значит, должна сохраняться сумма Mz + bPz/2π, то есть ΔMz = −(b/2π)·ΔPz: прямая с наклоном −b/2π.",
        explanation="В прямом круглом жёлобе сохраняются E, Pz и Mz, в сплюснутом — E и Pz, в жёлобе с перетяжками — E и Mz, в винтовом — E и сумма Mz + bPz/2π. Для винта с b = 0,5 м за 6 с ΔPz = −20,7, а ΔMz = +1,64 (в единицах 10⁻³), отношение −0,0796 м = −b/2π. При b = 1 м наклон −0,159 м.\n\nВинтовой жёлоб переходит в себя при повороте на угол ε вместе со сдвигом на bε/2π, поэтому складываются обе величины: Mz и bPz/2π. Раскачка жёсткости нарушает однородность времени: за 6 с энергия меняется на 86 %, но сумма Mz + bPz/2π остаётся постоянной, потому что винтовая симметрия цела. Типичная ошибка — думать, что без трения сохраняется всё сразу. Каждая симметрия охраняет только свою величину. Сами движения рассчитаны по законам Ньютона, теорема в расчёт не заложена.",
    ),
    Experiment(
        slug="mechanics.central-field",
        goal="Измерить поворот орбиты за одно радиальное колебание и найти поля, в которых орбиты замкнуты.",
        steps=("Поставьте «Показатель n» 1, «Начальная скорость» 1,3 м/с, «Время наблюдения» 30 с и нажмите «Запустить». Найдите на нижнем графике точки поворота: там U эфф = E.",
               "Поставьте скорость 1,05 м/с — орбита почти круговая. Запишите измерения для n = −1; 0; 1; 2; 3; 4.",
               "Постройте график 1/Φ² от n, где Φ — поворот в оборотах. Сравните прямую с формулой 1/Φ² = n + 2.",
               "Удалите старые строки журнала, поставьте скорость 0,5 м/с и повторите серию. При каких n поворот не изменился?",
               "Установите скорость 1 м/с и посмотрите, где на нижнем графике лежит линия энергии."),
        columns=(Quantity("n", "n"), Quantity("v", "v", "м/с"), Quantity("rmin", "r min", "м", 0.002),
                 Quantity("rmax", "r max", "м", 0.002), Quantity("turn", "Φ", "об.", 0.002)),
        question="В каких полях любая ограниченная орбита замкнута и почему планеты движутся по эллипсам, а не по розеткам?",
        axes=(("n", "x"), ("turn", "1/x²")),
        parameters=(Parameter("n", "Показатель n в законе U ∝ rⁿ", "", -1, 4, 1, 0.5),
                    Parameter("v", "Начальная скорость", "м/с", 0.5, 1.3, 1.3, 0.05),
                    Parameter("t", "Время наблюдения", "с", 5, 60, 30, 5)),
        model=central_field,
        scene="Белая точка — центр притяжения, жёлтая — тело массой 1 кг со следом, серая линия соединяет их. Тело стартует справа, на расстоянии 1 м, поперёк радиуса. Синий и фиолетовый пунктир — наименьшее и наибольшее расстояния до центра: орбита не выходит из этого кольца. На нижнем графике жёлтая кривая — эффективный потенциал, зелёная прямая — полная энергия. Они пересекаются в точках поворота. Белая вертикаль отмечает начальное расстояние.",
        idea="Сила притяжения равна rⁿ⁻¹ Н (r в метрах), при этом U пропорциональна rⁿ, а при n = 0 — логарифму r. Радиальное движение — это колебания в яме эффективного потенциала. Угол Φ, на который тело обходит центр между двумя ближайшими точками, решает, замкнётся ли орбита. Для почти круговой орбиты частота радиальных колебаний в √(n + 2) раз больше частоты обращения, поэтому 1/Φ² = n + 2: прямая с наклоном 1 и отрезком 2.",
        explanation="При v = 1,05 м/с получаются Φ = 1; 0,707; 0,577; 0,500; 0,447; 0,408 оборота для n от −1 до 4. Прямая имеет наклон 1,00 и отрезок 2,00. При v = 0,5 м/с почти все значения сдвинулись (для n = 1 стало 0,569, для n = 4 — 0,418), и только при n = −1 и n = 2 остались ровно 1 и 1/2.\n\nЭто и есть теорема Бертрана: все ограниченные орбиты замкнуты лишь при U ∝ −1/r и U ∝ r². Поле тяготения Солнца — первый случай, поэтому орбиты планет очень близки к неподвижным эллипсам, а малые добавки к полю видны как медленный поворот эллипса. Типичная ошибка — считать точку поворота остановкой: там равна нулю только радиальная скорость.",
    ),
    Experiment(
        slug="mechanics.small-oscillations",
        goal="Разложить колебания трёхатомной молекулы на моды и по двум частотам найти жёсткость связи.",
        steps=("Поставьте массы 16 и 12 а. е. м., жёсткость 1600 Н/м (модель CO₂). Переключая «Начальное смещение», посмотрите на симметричную и антисимметричную моды.",
               "Выберите «Сдвинут только левый атом». Сравните верхний ряд с двумя нижними.",
               "Меняйте «Масса среднего атома» M: 4, 6, 8, 12, 20, 40 — и записывайте частоты.",
               "Постройте график ν₂² от 1/M. По наклону найдите жёсткость: k = 0,0328 · наклон (Н/м).",
               "Продлите прямую до 1/M = 0 и сравните отрезок с ν₁². Запишите ещё частоты при другой массе крайних атомов."),
        columns=(Quantity("m", "m крайних", "а. е. м."), Quantity("M", "M среднего", "а. е. м."),
                 Quantity("k", "k", "Н/м"), Quantity("nu1", "ν₁", "ТГц", 0.002), Quantity("nu2", "ν₂", "ТГц", 0.002)),
        question="Почему частота ν₁ не зависит от массы среднего атома? Куда делась третья частота?",
        axes=(("M", "1/x"), ("nu2", "x²")),
        parameters=(Parameter("start", "Начальное смещение", "", 0, 2, 2, 1,
                              (("Симметричная мода 1", 0), ("Антисимметричная мода 2", 1),
                               ("Сдвинут только левый атом", 2))),
                    Parameter("M", "Масса среднего атома", "а. е. м.", 4, 40, 12, 1),
                    Parameter("m", "Масса крайних атомов", "а. е. м.", 1, 40, 16, 1),
                    Parameter("k", "Жёсткость связи", "Н/м", 200, 2000, 1600, 100)),
        model=triatomic, equal_axes=False, axis_labels=("x, пм", ""),
        scene="Три шарика — атомы линейной молекулы: крайние (жёлтый и синий) одинаковы, средний красный. Серые пружины изображают связи, пунктир — положения равновесия. Верхний ряд — движение молекулы. Два нижних ряда — его составляющие: в моде 1 крайние атомы движутся навстречу, средний стоит; в моде 2 крайние идут в одну сторону, средний — в другую. На нижнем графике — смещения трёх атомов, белая вертикаль показывает текущий момент.",
        idea="Любое малое колебание — сумма нормальных мод, у каждой своя частота. Для этой молекулы ω₁² = k/m и ω₂² = k(1/m + 2/M). Поэтому ν₂² линейно зависит от 1/M: наклон равен 2k/(4π²), а отрезок на оси совпадает с ν₁². По таким частотам, найденным из инфракрасных спектров, химики определяют жёсткость связей.",
        explanation="При m = 16, M = 12 и k = 1600 Н/м частоты равны 39,1 и 74,8 ТГц. График ν₂² от 1/M — прямая с наклоном 48 800 ТГц²·а. е. м. (это и даёт k = 1600 Н/м) и отрезком 1525 ТГц² = ν₁².\n\nВ моде 1 средний атом покоится, поэтому его масса ни на что не влияет. Третья частота равна нулю: ей отвечает сдвиг молекулы целиком, поэтому при толчке одного атома моды колеблются вокруг смещённых положений. Модель рассматривает только движение вдоль оси и связи между соседями. У настоящей CO₂ измеренные частоты 41,6 и 70,4 ТГц: связи влияют друг на друга, и одной жёсткостью обе частоты точно не описать. Типичная ошибка — приписывать каждую частоту отдельному атому.",
    ),
    Experiment(
        slug="mechanics.poisson",
        goal="Проследить за каплей начальных состояний на фазовой плоскости и проверить теорему Лиувилля.",
        steps=("Выберите «Маятник», трение γ = 0, начальный угол 60°, радиус капли 0,4 рад, время наблюдения 10 с. Нажмите «Запустить» и следите за формой капли.",
               "Запишите площадь Γ при времени наблюдения 2, 4, 6, 8 и 10 с. Меняется ли она? А ширина капли?",
               "Удалите старые строки журнала, поставьте «Трение γ» 0,2 1/с и повторите пять измерений.",
               "Постройте график ln Γ от t. Наклон должен быть равен −γ.",
               "Выберите «Груз на пружине» при γ = 0. Чем отличается движение капли?"),
        columns=(Quantity("gamma", "γ", "1/с"), Quantity("t", "t", "с"), Quantity("G0", "Γ₀", "Дж·с"),
                 Quantity("G", "Γ", "Дж·с", 0.005), Quantity("dq", "ширина Δθ", "рад", 0.005)),
        question="Почему капля маятника закручивается, а капля груза на пружине — нет? Куда девается площадь при трении?",
        axes=(("t", "x"), ("G", "ln x")),
        parameters=(Parameter("system", "Система", "", 0, 1, 0, 1, (("Маятник", 0), ("Груз на пружине", 1))),
                    Parameter("gamma", "Трение γ", "1/с", 0, 0.5, 0.2, 0.05),
                    Parameter("angle", "Начальный угол", "°", 0, 110, 60, 5),
                    Parameter("r", "Радиус капли", "рад", 0.1, 0.5, 0.4, 0.05),
                    Parameter("t", "Время наблюдения", "с", 1, 12, 10, 1)),
        model=phase_drop, equal_axes=False, axis_labels=("угол θ, рад", "импульс p, кг·м²/с"),
        scene="Каждая точка плоскости — состояние маятника: по горизонтали угол, по вертикали обобщённый импульс (груз 1 кг, длина 1 м). Синие точки — 250 маятников с немного разным началом, зелёная линия — граница капли, серый пунктир — её начальное положение, жёлтая точка — середина капли. Тёмные линии — траектории без трения. Нижний график: площадь капли (зелёная), закон Γ₀·exp(−γt) (жёлтая), ширина капли (синяя); белая вертикаль — текущий момент.",
        idea="Скорость изменения фазового объёма определяется дивергенцией фазовой скорости. По уравнениям Гамильтона она равна нулю, поэтому площадь капли сохраняется при любой деформации. Вязкое трение −γp добавляет дивергенцию −γ, одинаковую во всех точках, и площадь убывает по закону Γ₀·exp(−γt). Тогда ln Γ линейно зависит от времени, а наклон равен −γ. Площадь измеряется по движущейся границе, а не по формуле.",
        explanation="При радиусе 0,4 рад начальная площадь 1,57 Дж·с. Без трения она остаётся той же с точностью лучше 0,1 %, хотя капля вытягивается в изогнутую полосу. При γ = 0,2 1/с график ln Γ — прямая с наклоном −0,200, за 10 с площадь падает до 0,21 Дж·с.\n\nПериод маятника растёт с амплитудой: внешние точки отстают, и капля закручивается. У груза на пружине период один для всех, поэтому капля вращается целиком. С трением система не гамильтонова: энергия уходит в тепло, и все состояния стягиваются к покою. Теорема говорит о полном описании; если учесть и молекулы среды, противоречия нет. Типичная ошибка — ждать сохранения формы или ширины: постоянна только площадь.",
    ),
    Experiment(
        slug="mechanics.canonical",
        goal="Проверить каноничность пяти замен переменных по тому, как они меняют площадь на фазовой плоскости.",
        steps=("Выберите «Q — фаза, P = (q² + p²)/2», амплитуду 2, размер капли 0,5. Нажмите «Запустить» и сравните движение слева и справа.",
               "Меняйте «Размер капли»: 0,2; 0,3; 0,4; 0,5; 0,6 — и записывайте обе площади.",
               "Постройте график новой площади от старой. Наклон равен скобке Пуассона {Q, P}.",
               "Повторите серию для замен «Q = 2q, P = p» и «Q = 2q, P = p/2», каждый раз удаляя старые строки журнала. Какая из них каноническая?",
               "Выберите «Q — фаза, P — амплитуда» и сравните наклоны при амплитудах 1,5 и 2,5: это тоже две отдельные серии."),
        columns=(Quantity("map", "замена", named=True), Quantity("A", "амплитуда"), Quantity("s", "размер"),
                 Quantity("old", "площадь в (q, p)", "", 0.003), Quantity("new", "площадь в (Q, P)", "", 0.003),
                 Quantity("J", "{Q, P}")),
        question="Почему импульсом для фазы служит половина квадрата амплитуды, а не сама амплитуда?",
        axes=(("old", "x"), ("new", "x")),
        parameters=(Parameter("map", "Замена переменных", "", 1, 5, ACTION, 1,
                              (("Q = p, P = −q", SWAP), ("Q — фаза, P = (q² + p²)/2", ACTION),
                               ("Q — фаза, P — амплитуда", AMPLITUDE), ("Q = 2q, P = p", STRETCH),
                               ("Q = 2q, P = p/2", SQUEEZE))),
                    Parameter("A", "Амплитуда", "", 1, 2.5, 2, 0.1),
                    Parameter("s", "Размер капли", "", 0.1, 0.8, 0.5, 0.1)),
        model=canonical_map, axis_labels=("безразмерные единицы: m = 1, ω = 1", ""),
        scene="Слева фазовая плоскость осциллятора в старых переменных q и p, справа — те же состояния в новых переменных Q и P; масштаб одинаковый. Зелёный контур — капля начальных состояний, жёлтый — её образ, серый пунктир — траектория середины капли. На нижнем графике жёлтая линия — новая площадь в зависимости от старой, зелёная — случай равных площадей. Белая вертикаль отмечает выбранную каплю. Если преобразование каноническое, линии совпадают.",
        idea="При одной степени свободы замена каноническая тогда и только тогда, когда скобка {Q, P} равна 1. Эта скобка — якобиан замены: она показывает, во сколько раз меняется площадь маленькой фигуры. Поэтому отношение площадей на графике даёт {Q, P} без вычисления производных. Наклон 1 означает, что уравнения движения и в новых переменных имеют гамильтонову форму с прежней функцией H.",
        explanation="Наклон равен 1 для замен Q = p, P = −q, для фазы с действием и для Q = 2q, P = p/2: они канонические. Для Q = 2q, P = p наклон 2. Для пары «фаза — амплитуда» он близок к 1/A: 0,51 при A = 2, 0,68 при A = 1,5 и 0,40 при A = 2,5; небольшой избыток возникает из-за конечного размера капли.\n\nПлощадь кольца между амплитудами A и A + dA равна 2πA·dA, то есть 2π·d(A²/2). Чтобы полоса ширины 2π по фазе имела ту же площадь, импульсом нужно взять P = A²/2 — это действие E/ω. Тогда H = ωP, фаза растёт равномерно, а P постоянно. Типичная ошибка: амплитуда тоже сохраняется, и картина справа выглядит простой, но преобразование от этого не становится каноническим.",
    ),
    Experiment(
        slug="mechanics.hamilton-jacobi",
        goal="Проверить, что при медленном изменении длины маятника сохраняется не энергия, а действие E/ω.",
        steps=("Поставьте начальную длину 1 м, конечную 0,5 м, время изменения 20 с, амплитуду 4°, фазу 90°. Нажмите «Запустить».",
               "Меняйте «Конечная длина»: 0,25; 0,4; 0,6; 1; 1,5; 2 м — и записывайте конечные частоту и энергию.",
               "Постройте график E от ω. Прямая должна пройти почти через начало координат, наклон — действие I.",
               "Поставьте конечную длину 0,25 м и уменьшайте «Время изменения длины» от 20 до 1 с. Когда I меняется больше чем на 10 %?",
               "При времени 1 с сравните изменение I для фаз 0° и 90°."),
        columns=(Quantity("L1", "L₁", "м"), Quantity("tau", "τ", "с"), Quantity("w1", "ω₁", "рад/с", 0.002),
                 Quantity("E1", "E₁", "мДж", 0.005), Quantity("I", "I", "мДж·с", 0.005),
                 Quantity("A1", "θ₁", "°", 0.005), Quantity("dI", "ΔI/I", "%")),
        question="Откуда берётся прибавка энергии, когда нить втягивают? Почему при быстром рывке ответ зависит от фазы?",
        axes=(("w1", "x"), ("E1", "x")),
        parameters=(Parameter("L1", "Конечная длина", "м", 0.25, 2, 0.5, 0.05),
                    Parameter("tau", "Время изменения длины", "с", 0.5, 40, 20, 0.5),
                    Parameter("L0", "Начальная длина", "м", 0.5, 2, 1, 0.1),
                    Parameter("a0", "Начальная амплитуда", "°", 1, 5, 4, 0.5),
                    Parameter("phase", "Фаза в начале втягивания", "°", 0, 180, 90, 15)),
        model=slow_pendulum, axis_labels=("м", "м"),
        scene="Слева маятник массой 1 кг: нить проходит через отверстие в потолке, её втягивают или отпускают. Справа фазовая плоскость (θ, p): жёлтая точка — состояние маятника, серый пунктир — эллипс до изменения длины, зелёный — после. Масштаб выбран так, что первый эллипс выглядит окружностью. Нижний график: отношения к начальным значениям: энергия колебаний (жёлтая), частота (синяя) и действие I = E/ω (зелёная). Энергия отсчитана от нижней точки, подъём самого груза в неё не входит; белая вертикаль — текущий момент.",
        idea="Действие I — площадь фазовой траектории, делённая на 2π; для малых колебаний I = E/ω. Если параметр меняется медленно по сравнению с периодом, действие почти постоянно, хотя и энергия, и частота меняются. Тогда для любых конечных длин E = I·ω: точки ложатся на прямую через начало координат, а наклон равен I. На фазовой плоскости эллипс вытягивается, но его площадь остаётся прежней.",
        explanation="Наклон графика — 7,6 мДж·с, отрезок близок к нулю. При укорочении вчетверо частота и энергия удваиваются, а амплитуда растёт как длина в степени −3/4: от 4° до 11,3°. За 20 с действие меняется примерно на 1 %, за 1 с — на +44 % при фазе 90° и на −23 % при фазе 0°. Порог 10 % пройден уже при 2–2,5 с, то есть около начального периода 2 с. Дальше ошибка растёт не плавно: она зависит и от фазы, на которой закончилось втягивание.\n\nСила, втягивающая нить, работает против натяжения. В нижней точке оно больше (нужно и центростремительное ускорение), чем в крайних. Медленное втягивание усредняет натяжение по многим периодам, а при рывке важно, где застали маятник. Типичная ошибка — считать, что без трения сохранится энергия. Колебания считаются малыми; при быстром рывке амплитуда может превысить 30°, и модель даёт лишь оценку.",
    ),
    Experiment(
        slug="mechanics.continuum",
        goal="Измерить скорости продольной и поперечной волн и научиться определять расстояние до очага по запаздыванию.",
        steps=("Выберите «Гранит», станцию на 100 км, продольный и поперечный толчок 1. Нажмите «Запустить» и найдите на сейсмограмме два вступления.",
               "Меняйте «Расстояние до станции»: 20, 60, 100, 150, 200 км — и записывайте времена.",
               "Постройте график запаздывания от расстояния. Наклон равен 1/c_t − 1/c_l.",
               "Выберите по журналу оси «t продольной» и «t поперечной» от расстояния: обратные наклоны — скорости c_l и c_t.",
               "Повторите для перидотита и льда, перед каждой средой удаляя старые строки журнала. Затем выберите воду: какая волна исчезла?"),
        columns=(Quantity("x", "расстояние", "км"), Quantity("tp", "t продольной", "с", 0.003),
                 Quantity("ts", "t поперечной", "с", 0.003), Quantity("lag", "запаздывание", "с", 0.005)),
        question="На сейсмограмме в граните поперечная волна пришла на 19 с позже продольной. Каково расстояние до очага?",
        axes=(("x", "x"), ("lag", "x")),
        parameters=(Parameter("medium", "Среда", "", 0, 3, 0, 1,
                              tuple((name, i) for i, (name, *_) in enumerate(MEDIA))),
                    Parameter("x", "Расстояние до станции", "км", 20, 200, 100, 5),
                    Parameter("push", "Продольный толчок", "", 0, 1.5, 1, 0.1),
                    Parameter("shear", "Поперечный толчок", "", 0, 1.5, 1, 0.1)),
        model=seismic_waves, equal_axes=False, axis_labels=("x, км", ""),
        scene="Синие точки — частицы среды, красная полоса слева — очаг, толкнувший среду. Жёлтая вертикаль — середина продольной волны P: частицы в ней сдвигаются вдоль луча, и видны сгущения. Зелёная — середина поперечной волны S: частицы сдвигаются поперёк, и ряды изгибаются. Белая точка на пунктире — сейсмическая станция. Нижний график — запись станции: смещение вдоль луча (жёлтое) и поперёк (зелёное); белая вертикаль — текущий момент.",
        idea="В упругом теле есть две волны: c_l = √((λ + 2μ)/ρ) и c_t = √(μ/ρ). Первая связана со сжатием и сдвигом, вторая только со сдвигом, поэтому она медленнее. Обе вышли одновременно, и запаздывание S относительно P пропорционально пути: Δt = x·(1/c_t − 1/c_l). Наклон прямой зависит только от среды, и по одной станции можно узнать расстояние до очага, не зная момента толчка.",
        explanation="Для гранита скорости 5,77 и 3,33 км/с, наклон 0,127 с/км, при 100 км запаздывание 12,7 с. Значит, запаздыванию 19 с отвечает 19/0,127 ≈ 150 км. Для перидотита скорости 8,02 и 4,54 км/с, наклон 0,0955 с/км, для льда 3,79 и 1,90 км/с и 0,264 с/км.\n\nВ воде μ = 0: сдвигу она не сопротивляется, и поперечной волны нет. Так по исчезновению S-волн за ядром Земли поняли, что внешнее ядро жидкое. Расстояние по одной станции не даёт направления: чтобы найти очаг, нужны три станции. Модель берёт плоскую волну в однородной среде без затухания, свойства сред округлены, а смещения увеличены в тысячи раз. Типичная ошибка — считать, что частицы летят вместе с волной: они лишь качнулись и вернулись.",
    ),
    Experiment(
        slug="thermal.potentials",
        goal="Найти равновесие поршня по минимуму термодинамического потенциала и измерить изменение свободной энергии газа.",
        steps=("Поставьте температуру 300 К, внешнее давление 100 кПа, объём 10 л. Нажмите «Запустить» и посмотрите, где остановится поршень.",
               "Меняйте «Начальный объём»: 5, 10, 20, 30, 40, 50 л — и записывайте ΔF и ΔΦ.",
               "Постройте график ΔF от ln V. Наклон равен −RT; найдите R.",
               "Подберите объём, при котором ΔΦ наименьшее. Сравните давление газа с внешним.",
               "Удалите старые строки журнала и повторите серию при 450 К. Затем поднимите внешнее давление до 200 кПа: куда сместился минимум ΔΦ?"),
        columns=(Quantity("T", "T", "К"), Quantity("p0", "p₀", "кПа"), Quantity("V", "V", "л"),
                 Quantity("p", "p газа", "кПа", 0.005), Quantity("dF", "ΔF", "кДж", 0.005),
                 Quantity("dG", "ΔΦ", "кДж", 0.005)),
        question="Почему минимальна не F, а Φ = F + p₀V? Какую наибольшую полезную работу можно получить, отпустив поршень от 10 л?",
        axes=(("V", "ln x"), ("dF", "x")),
        parameters=(Parameter("V", "Начальный объём", "л", 4, 60, 10, 1),
                    Parameter("T", "Температура термостата", "К", 250, 450, 300, 10),
                    Parameter("p0", "Внешнее давление", "кПа", 70, 250, 100, 5)),
        model=piston, equal_axes=False, axis_labels=("объём V, л", ""),
        scene="Внизу цилиндр с молем идеального газа в термостате: синие точки — молекулы, жёлтая вертикаль — поршень, на который снаружи давит p₀. Правый конец цилиндра открыт. Над ним зелёная кривая: потенциал Φ = F + p₀V для каждого положения поршня. Жёлтый шарик скользит по ней вместе с поршнем, фиолетовый пунктир отмечает минимум. Нижний график — ΔF (синяя) и ΔΦ (зелёная), отсчитанные от объёма 10 л; белая вертикаль — начальный объём.",
        idea="При постоянной температуре обратимая работа газа равна убыли свободной энергии F. Для моля идеального газа ΔF = −RT·ln(V/10 л), поэтому ΔF прямо пропорциональна ln V, а наклон равен −RT. Если же поршень отпущен и снаружи постоянное давление, убывать должна сумма F + p₀V. Её производная −p + p₀ обращается в нуль там, где давления равны: минимум Φ и есть равновесие. В равновесии Φ совпадает с энергией Гиббса газа.",
        explanation="При 300 К наклон ΔF от ln V равен −2,49 кДж, откуда R = 2494/300 = 8,31 Дж/(моль·К); при 450 К наклон −3,74 кДж. Минимум ΔΦ при 300 К и 100 кПа лежит у 24,9 л, там давление газа как раз 100 кПа. При 200 кПа и той же температуре он у 12,5 л.\n\nСама F убывает при любом расширении, и газ расширялся бы без конца. Но при этом он отодвигает атмосферу, совершая работу p₀ΔV, поэтому полезной остаётся только убыль Φ. От 10 л до равновесия она равна 0,79 кДж: это предел, достижимый лишь в обратимом процессе. В опыте поршень движется с трением, и вся эта энергия уходит в тепло. Типичная ошибка — искать минимум внутренней энергии: у идеального газа при постоянной T она вообще не меняется.",
    ),
    Experiment(
        slug="thermal.phase-equilibrium",
        goal="Проверить, что давление насыщенного пара зависит только от температуры, и найти по нему теплоту испарения.",
        steps=("Выберите воду, температуру 70 °C и объём 5 л. Меняйте «Объём под поршнем» от 1 до 10 л и следите за манометром и уровнем жидкости.",
               "Верните объём 5 л и записывайте давление при 10, 25, 40, 55, 70, 85 и 100 °C.",
               "Постройте график ln p от 1/T (T в кельвинах). Наклон равен −L/R, где R = 8,314 Дж/(моль·К).",
               "Удалите старые строки журнала, выберите ацетон, поставьте объём 1 л и повторите серию. У какой жидкости молекулы связаны прочнее?",
               "Для воды при 100 °C увеличивайте объём до 20 л. Заметьте, когда жидкость исчезла и давление стало падать."),
        columns=(Quantity("liquid", "вещество", named=True), Quantity("t", "t", "°C"), Quantity("T", "T", "К"),
                 Quantity("V", "V", "л"), Quantity("p", "p", "кПа", 0.005), Quantity("left", "жидкость", "г", 0.01)),
        question="Почему, пока есть жидкость, давление не зависит от объёма? Чему равна молярная теплота испарения воды?",
        axes=(("T", "1/x"), ("p", "ln x")),
        parameters=(Parameter("liquid", "Вещество", "", 1, 3, 1, 1,
                              tuple((name, i) for i, (name, *_) in enumerate(LIQUIDS, 1))),
                    Parameter("t", "Температура", "°C", 10, 100, 70, 1),
                    Parameter("V", "Объём под поршнем", "л", 1, 20, 5, 1)),
        model=vapour, equal_axes=False, axis_labels=("", ""),
        scene="В цилиндре под жёлтым поршнем 10 г вещества без воздуха: внизу жидкость (плотные голубые точки), над ней пар. Число точек пара пропорционально числу молекул. Красный столбик справа — манометр; его шкала переключается, чтобы показание было видно. На нижнем графике зелёная кривая — давление насыщенного пара, жёлтая — давление в этом цилиндре: когда вся жидкость испарилась, она отходит вниз. Белая вертикаль — выбранная температура.",
        idea="Жидкость и пар в равновесии, когда их химические потенциалы равны. Это одно условие на p и T, поэтому каждой температуре отвечает единственное давление. Уравнение Клапейрона — Клаузиуса для разреженного пара даёт d(ln p)/d(1/T) = −L/R. Значит, график ln p от 1/T — почти прямая, и по её наклону можно найти теплоту испарения L без калориметра. Давления взяты из формулы Антуана, подобранной по измерениям реальных веществ.",
        explanation="Для воды наклон равен −5190 К, то есть L = 5190·8,314 ≈ 43 кДж/моль; для ацетона −3730 К и 31 кДж/моль. По таблицам у воды от 44 кДж/моль при 25 °C до 40,7 при 100 °C: наклон даёт среднее, поэтому график чуть изогнут.\n\nЕсли увеличить объём, часть жидкости испарится и давление вернётся к прежнему: оно задано равенством химических потенциалов, а не количеством вещества. При 70 °C вода даёт 31 кПа и при 1 л, и при 10 л. Но 10 г воды при 100 °C хватает почти до 17 л, дальше пар ненасыщенный и подчиняется уравнению идеального газа. Ошибки, которые встречаются чаще всего: подставить температуру в градусах Цельсия или взять L на килограмм вместе с молярной R.",
    ),
)

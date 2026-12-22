"""Similarity, curvilinear motion, potential wells, rotation, damping, elasticity, viscosity."""
import math

import numpy as np

from .core import (
    BLUE, G, GREEN, GREY, RED, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Label,
    Line, Parameter, Quantity, Run, integrate,
)

CIRCLE = np.linspace(0, 2 * math.pi, 61)


def arrow(x, y, dx, dy, color: str, head: float, width: float = 3) -> Line:
    """Arrow from (x, y) by (dx, dy); any argument may depend on time."""
    x, y, dx, dy = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, y, dx, dy)))
    length = np.hypot(dx, dy)
    size = np.minimum(head, 0.4 * length) / np.where(length > 0, length, 1)
    ux, uy = size * dx, size * dy
    tx, ty = x + dx, y + dy
    return Line(np.stack([x, tx, tx - ux - uy / 2, tx, tx - ux + uy / 2], -1),
                np.stack([y, ty, ty - uy + ux / 2, ty, ty - uy - ux / 2], -1), color, width)


# --- Similarity: drag of a sphere -------------------------------------------------

FLUIDS = (("Воздух", 0), ("Вода", 1), ("Глицерин", 2))
FLUID_DATA = ((1.2, 1.8e-5), (1000.0, 1.0e-3), (1260.0, 1.4))  # density, kg/m³; viscosity, Pa·s


def drag_coefficient(re):
    """Clift–Gauvin fit of measurements for a smooth sphere, Re < 3·10⁵."""
    re = np.asarray(re, float)
    return 24 / re * (1 + 0.15 * re**0.687) + 0.42 / (1 + 42500 * re**-1.16)


def stream_function(x, y, creeping: float):
    """Axisymmetric flow past a unit sphere: mixture of the Stokes and ideal solutions."""
    r = np.maximum(np.hypot(x, y), 1)
    return y**2 / 2 * (1 - creeping * (1.5 / r - 0.5 / r**3) - (1 - creeping) / r**3)


def similarity(p) -> Run:
    """Sphere in a uniform flow of a chosen fluid."""
    density, viscosity = FLUID_DATA[int(p["fluid"])]
    d, v = p["d"] / 1000, p["v"]
    re = density * v * d / viscosity
    drag = float(drag_coefficient(re))
    force = drag * density * v**2 / 2 * math.pi * d**2 / 4
    radius = 0.4 + 0.6 * math.log(p["d"] / 2) / math.log(50)
    wake = float(np.clip(math.log(re / 20) / math.log(50), 0, 1)) if re > 20 else 0.0
    t = np.linspace(0, 6, 360)
    speed = 1 + 2 * math.log(v / 0.01) / math.log(300)
    creeping = 1 / (1 + re / 10)

    # Streamlines: at every x the height with the given value of the stream function.
    x = np.linspace(-6, 6, 241) / radius
    heights = np.arange(0.15, 3.3, 0.45) / radius
    low, high = np.zeros((len(heights), len(x))), np.full((len(heights), len(x)), 12 / radius)
    target = stream_function(-1e3, heights, creeping)[:, None]
    for _ in range(40):
        middle = (low + high) / 2
        below = stream_function(x, middle, creeping) < target
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    rise = np.clip((x - 0.3) / 0.7, 0, 1)
    y = np.sqrt(low**2 + (0.75 * wake * rise * rise * (3 - 2 * rise)) ** 2)
    lines = [Line(x * radius, sign * row * radius, "#2f5f96", 1.5) for row in y for sign in (1, -1)]
    clouds = []
    for i, row in enumerate(y):
        # A tracer needs longer where the tube of flow is wide.
        slow = np.clip((row / heights[i]) ** 2, 0.4, 6)
        clock = np.concatenate([[0], np.cumsum((slow[1:] + slow[:-1]) / 2 * np.diff(x * radius))]) / speed
        start = np.linspace(0, 1, 7)[:-1] * clock[-1] + 0.4 * i
        moment = (start + t[:, None]) % clock[-1]
        px = np.interp(moment, clock, x * radius)
        py = np.interp(px, x * radius, row * radius)
        clouds += [Cloud(px, py, BLUE, 5), Cloud(px, -py, BLUE, 5)]
    if re > 300:  # shed vortices are drawn schematically
        phase = np.arange(14) / 14
        run = (phase + speed * t[:, None] / 9) % 1
        clouds.append(Cloud(radius * 1.1 + run * 5, radius * 0.55 * np.sin(2 * math.pi * 3 * phase)
                            * (0.6 + 0.4 * np.cos(9 * run)), VIOLET, 7))
    elif re > 25:  # attached vortex ring
        length = radius * (0.5 + 1.5 * wake)
        spin = CIRCLE[:-1:10] + 2 * speed * t[:, None]
        for sign in (1, -1):
            clouds.append(Cloud(radius + length / 2 + 0.45 * length * np.cos(spin),
                                sign * radius * (0.38 + 0.27 * np.sin(spin)), VIOLET, 6))
    for share in (1, 0.75, 0.5, 0.25):
        lines.append(Line(share * radius * np.cos(CIRCLE), share * radius * np.sin(CIRCLE), WHITE, 5))
    size = 0.8 + 1.7 * np.clip((math.log10(force) + 7) / 8, 0, 1)
    lines.append(arrow(0.0, 0.0, size + radius, 0.0, YELLOW, 0.35, 4))
    axis = np.linspace(math.log(0.01), math.log(3e5), 160)
    regime = ("вязкое обтекание без следа" if re < 25 else "за шаром вихревое кольцо" if re < 300
              else "за шаром вихревой след")
    return Run(
        t, {"Re": re, "F": force * 1000, "C": drag}, lines=lines, clouds=clouds,
        labels=[Label("F", size + radius + 0.3, 0.32, YELLOW), Label(regime, 0, -3.45, GREY)],
        curves=[Curve("ln C: опытная кривая для шара", np.log(drag_coefficient(np.exp(axis))), BLUE, axis),
                Curve("ваш опыт", np.array([math.log(drag)]), YELLOW, np.array([math.log(re)]), True)],
        curve_axis="ln Re", marker=math.log(re),
        note="Размер шара, стрелка силы и скорость частиц показаны в условном масштабе."
        + (" Re < 1: преобладает вязкость." if re < 1 else ""),
        view=((-6, 6), (-3.7, 3.4)), playback=6,
    )


# --- Curvilinear motion -------------------------------------------------------------

def ellipse_radius(a: float, b: float, angle):
    """Radius of curvature at the point (a·cos, b·sin)."""
    return (a**2 * np.sin(angle) ** 2 + b**2 * np.cos(angle) ** 2) ** 1.5 / (a * b)


def curved_track(p) -> Run:
    """Car on an elliptic track with a constant tangential acceleration."""
    a, b, v0, along = p["a"], p["b"], p["v"], p["at"]
    start = math.radians(p["place"])
    end = min(8.0, v0 / -along) if along < 0 else 8.0
    t = np.linspace(0, end, 500)
    speed = np.maximum(v0 + along * t, 0)
    path = v0 * t + along * t**2 / 2
    # Path length as a function of the parameter of the ellipse.
    angles = np.linspace(start, start + 2 * math.pi, 8001)
    rate = np.hypot(a * np.sin(angles), b * np.cos(angles))
    lengths = np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(angles))])
    turns = np.floor(path / lengths[-1])
    angle = np.interp(path - turns * lengths[-1], lengths, angles)
    x, y = a * np.cos(angle), b * np.sin(angle)
    norm = np.hypot(a * np.sin(angle), b * np.cos(angle))
    tx, ty = -a * np.sin(angle) / norm, b * np.cos(angle) / norm
    normal = speed**2 / ellipse_radius(a, b, angle)
    radius = float(ellipse_radius(a, b, start))
    cx, cy = x[0] - radius * ty[0], y[0] + radius * tx[0]
    view_x, view_y = a + 16, b + 14
    circle = np.linspace(0, 2 * math.pi, 400)
    ox, oy = cx + radius * np.cos(circle), cy + radius * np.sin(circle)
    outside = (np.abs(ox) > view_x) | (np.abs(oy) > view_y)
    ox[outside] = oy[outside] = np.nan
    scale = 22 / max(float(normal.max()), abs(along), 4.0)
    lines = [Line(ox, oy, GREEN, 2, True),
             Line(a * np.cos(CIRCLE), b * np.sin(CIRCLE), GREY, 6),
             arrow(x, y, 0.8 * speed * tx, 0.8 * speed * ty, BLUE, 3),
             arrow(x, y, -scale * normal * ty, scale * normal * tx, YELLOW, 3)]
    if along:
        lines.append(arrow(x, y, scale * along * tx, scale * along * ty, RED, 3))
    first = v0**2 / radius
    total = math.hypot(first, along)
    out = 6.5
    return Run(
        t, {"an": first, "acc": total}, bodies=[Body(x, y, WHITE, 14)],
        lines=lines, clouds=[Cloud(x[:1], y[:1], GREEN, 20)],
        labels=[Label("P", x[0] + out * ty[0], y[0] - out * tx[0], GREEN)],
        curves=[Curve("нормальное, м/с²", normal, YELLOW),
                Curve("касательное, м/с²", np.full_like(t, along), RED),
                Curve("полное, м/с²", np.hypot(normal, along), WHITE)],
        note="В таблицу попадают значения в точке P, то есть в начальный момент."
        + (" Ускорение больше 1g: обычные шины машину здесь не удержат." if total > G else "")
        + (" Машина тормозит до остановки." if along < 0 and end < 8 else ""),
        view=((-view_x, view_x), (-view_y, view_y)), playback=max(end, 2.0),
    )


# --- Potential wells ------------------------------------------------------------------

WELLS = (("Парабола: U = k·x²", 2), ("Четвёртая степень: U = k·x⁴", 4), ("Уголок: U = k·|x|", 1),
         ("Две ямы: U = k·(x² − 1)²", 0))


def well(kind: int, k: float, x):
    """Potential energy, J; ``kind`` is the power, 0 stands for the double well."""
    return k * (x * x - 1) ** 2 if kind == 0 else k * np.abs(x) ** kind


def well_period(kind: int, k: float, m: float, energy: float) -> float | None:
    """Exact period; None on the separatrix of the double well."""
    if kind:
        s = 1 / kind
        return (2 * math.sqrt(2 * math.pi * m / energy) * (energy / k) ** s
                * math.gamma(1 + s) / math.gamma(0.5 + s))
    share = math.sqrt(energy / k)
    if abs(share - 1) < 1e-9:
        return None
    # x² = 1 + share·cos ψ removes the singularity at the turning points.
    limit = math.pi if share < 1 else math.acos(-1 / share)
    u = (np.arange(4000) + 0.5) / 4000
    psi = limit * (1 - u * u)
    integral = float((2 * u * limit / np.sqrt(1 + share * np.cos(psi))).mean())
    return (1 if share < 1 else 2) * math.sqrt(m / (2 * k)) * integral


def potential_well(p) -> Run:
    """Particle released at rest from the right turning point."""
    kind, k, m, energy = int(p["kind"]), p["k"], p["m"], p["E"]
    edge = (energy / k) ** (1 / kind) if kind else math.sqrt(1 + math.sqrt(energy / k))
    period = well_period(kind, k, m, energy)

    def force(x):
        if kind == 0:
            return -4 * k * x * (x * x - 1)
        return -math.copysign(kind * k * abs(x) ** (kind - 1), x) if x else 0.0

    t = np.linspace(0, 8, 1601)
    h = t[1]
    x, v = np.empty_like(t), np.empty_like(t)
    x[0], v[0] = q, u = edge, 0.0
    a = force(q) / m
    for i in range(1, len(t)):  # velocity Verlet: energy does not drift
        for _ in range(8):
            u += a * h / 16
            q += u * h / 8
            a = force(q) / m
            u += a * h / 16
        x[i], v[i] = q, u
    top = max(1.5 * energy, 1.35 * k if kind == 0 else 0)
    wide = max(1.5, 1.2 * edge)
    grid = np.linspace(-wide, wide, 401)
    shape = well(kind, k, grid)
    shape[shape > top] = np.nan
    middle, half = -0.62 * top, 0.42 * top
    fastest = math.sqrt(2 * max(energy, k if kind == 0 else 0) / m)
    left = -edge if kind or energy >= k else math.sqrt(1 - math.sqrt(energy / k))

    def loop(level, low, high):
        s = (low + high) / 2 - (high - low) / 2 * np.cos(np.linspace(0, math.pi, 200))
        w = np.sqrt(np.maximum(2 / m * (level - well(kind, k, s)), 0)) / fastest * half
        return np.concatenate([s, s[::-1]]), middle + np.concatenate([w, -w[::-1]])

    lines = [Line(np.array([-wide, wide]), np.full(2, middle), GREY, 1),
             Line(np.zeros(2), np.array([middle - half * 1.1, middle + half * 1.1]), GREY, 1)]
    if kind == 0:
        lines.append(Line(*loop(k, -math.sqrt(2), math.sqrt(2)), VIOLET, 2, True))
    lines += [Line(*loop(energy, left, edge), GREEN, 2), Line(grid, shape, WHITE, 3),
              Line(np.array([-wide, wide]), np.full(2, energy), YELLOW, 2, True)]
    lines += [Line(np.full(2, s), np.array([middle, energy]), GREY, 1, True) for s in (left, edge)]
    height = well(kind, k, x)
    lines.append(Line(np.column_stack([x, x]), np.column_stack([height, np.maximum(energy, height)]), RED, 4))
    note = ("Энергия равна высоте барьера: тело подходит к вершине бесконечно долго, периода нет."
            if period is None else
            "Энергии не хватает на барьер: тело заперто в правой яме." if kind == 0 and energy < k else
            "Энергия выше барьера: тело проходит обе ямы." if kind == 0 else
            "Красный отрезок — кинетическая энергия.")
    return Run(
        t, {"T": period, "x2": edge, "vmax": math.sqrt(2 * energy / m)},
        bodies=[Body(x, height, YELLOW, 18), Body(x, middle + v / fastest * half, GREEN, 12)], lines=lines,
        labels=[Label("E", -wide * 0.97, energy + 0.07 * top, YELLOW),
                Label("v = 0", -0.94 * wide, middle + 0.07 * top, GREY)],
        curves=[Curve("координата x, м", x, YELLOW), Curve("скорость v, м/с", v, GREEN)],
        note=note, view=((-wide * 1.02, wide * 1.02), (middle - half * 1.15, top)), playback=8,
    )


# --- Angular momentum -------------------------------------------------------------------

def string_ball(p) -> Run:
    """Ball on a thread that is pulled through a hole in a table between 2 and 4 s."""
    m, r1, r2, w1, torque = p["m"] / 1000, p["r1"], p["r2"], p["w1"], p["M"] / 1000
    t = np.linspace(0, 7, 1401)
    s = np.clip((t - 2) / 2, 0, 1)
    r = r1 + (r2 - r1) * s**3 * (10 - 15 * s + 6 * s * s)
    first = m * r1**2 * w1
    momentum = np.maximum(first - torque * t, 0)
    w = momentum / (m * r * r)
    angle = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(t))])
    radial = np.gradient(r, t)
    energy = m * ((w * r) ** 2 + radial**2) / 2
    x, y = r * np.cos(angle), r * np.sin(angle)
    last = float(w[-1])
    lines = [Line(r1 * np.cos(CIRCLE), r1 * np.sin(CIRCLE), GREY, 1, True),
             Line(r2 * np.cos(CIRCLE), r2 * np.sin(CIRCLE), GREEN, 1, True),
             Line(0.025 * np.cos(CIRCLE), 0.025 * np.sin(CIRCLE), GREY, 3)]
    # The sector swept during the last 0.15 s has the same area while L is constant.
    back = np.maximum(np.arange(len(t))[:, None] - np.linspace(30, 0, 11).astype(int), 0)
    lines.append(Line(np.column_stack([0 * t, x[back], 0 * t]), np.column_stack([0 * t, y[back], 0 * t]), YELLOW, 2))
    lines.append(Line(np.column_stack([0 * t, x]), np.column_stack([0 * t, y]), WHITE, 2))
    reach = 0.09 * w * r
    lines.append(arrow(x, y, -reach * np.sin(angle), reach * np.cos(angle), BLUE, 0.06))
    edge = 1.2
    return Run(
        t, {"w2": last if last > 0 else None, "L2": 1000 * float(momentum[-1]),
            "K1": 1000 * float(energy[0]), "K2": 1000 * float(energy[-1])},
        bodies=[Body(x, y, YELLOW, 20)], lines=lines,
        labels=[Label("нить уходит в отверстие", 0, -edge * 0.94, GREY)],
        curves=[Curve("ω, рад/с", w, BLUE), Curve("L/L₁", momentum / first, GREEN),
                Curve("K/K₁", energy / energy[0], YELLOW)],
        note="Трение остановило шарик раньше конца опыта." if last <= 0 else
        "Трение создаёт момент силы, поэтому L убывает." if torque else
        "Нить подтягивают с 2-й по 4-ю секунду. Сила нити направлена к центру, и её момент равен нулю."
        if r1 > r2 else "Нить не укорачивается, ничего не меняется." if r1 == r2 else
        "Нить отпускают с 2-й по 4-ю секунду: шарик удаляется и замедляется.",
        view=((-edge * 1.5, edge * 1.5), (-edge, edge)), playback=9,
    )


# --- Moment of inertia --------------------------------------------------------------------

ROD, ROD_MASS = 0.6, 0.120  # length, m, and mass, kg


def torsion_inertia(m: float, d: float, radius: float) -> float:
    """Rod and two discs with centres at the distance d from the wire."""
    return ROD_MASS * ROD**2 / 12 + 2 * (m * radius**2 / 2 + m * d * d)


def torsion_pendulum(p) -> Run:
    """Horizontal rod with two discs on a vertical wire, seen from above."""
    m, d, radius, stiff = p["m"] / 1000, p["d"] / 100, p["R"] / 100, p["kappa"] / 1000
    inertia = torsion_inertia(m, d, radius)
    period = 2 * math.pi * math.sqrt(inertia / stiff)
    t = np.linspace(0, 12, 900)
    start = math.radians(40)
    angle = start * np.cos(2 * math.pi * t / period)
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]

    def turned(x, y, color, width):
        return Line(x * c - y * s, x * s + y * c, color, width)

    half = ROD / 2
    lines = [Line(0.4 * np.cos(np.linspace(-start, start, 30)), 0.4 * np.sin(np.linspace(-start, start, 30)), GREY, 2),
             Line(np.array([0, 0.4]), np.zeros(2), GREY, 1, True),
             turned(np.array([-half, half, half, -half, -half]), 0.008 * np.array([-1, -1, 1, 1, -1]), WHITE, 3)]
    for side in (-1, 1):
        for share in (1, 0.66, 0.33):
            lines.append(turned(side * d + share * radius * np.cos(CIRCLE), share * radius * np.sin(CIRCLE),
                                BLUE if side > 0 else GREEN, 3))
    lines.append(turned(np.array([0, d]), np.array([-0.03, -0.03]), YELLOW, 3))
    lines.append(Line(np.column_stack([0.36 * c, 0.4 * c]), np.column_stack([0.36 * s, 0.4 * s]), RED, 3))
    return Run(
        t, {"T": period, "I": 1000 * stiff * period**2 / (4 * math.pi**2)},
        bodies=[Body(0 * t, 0 * t, RED, 12)], lines=lines,
        labels=[Label("проволока", 0, 0.1, RED), Label("40°", 0.44, 0.27, GREY), Label("−40°", 0.44, -0.27, GREY)],
        curves=[Curve("угол поворота, °", np.degrees(angle), YELLOW)],
        note="Вид сверху. Жёлтый отрезок — расстояние d от проволоки до центра груза. Затухание не учтено.",
        view=((-0.5, 0.5), (-0.32, 0.32)), playback=12,
    )


# --- Gyroscope -------------------------------------------------------------------------------

WHEEL, WHEEL_MASS = 0.10, 0.5  # uniform disc: radius, m, and mass, kg
SPIN_INERTIA = WHEEL_MASS * WHEEL**2 / 2


def precession_rate(spin: float, arm: float, tilt: float) -> float:
    """Slow root of I₁cosθ·Ω² − I₃ω₃·Ω + mgl = 0."""
    momentum, weight = SPIN_INERTIA * spin, WHEEL_MASS * G * arm
    cross = SPIN_INERTIA / 2 + WHEEL_MASS * arm**2
    return 2 * weight / (momentum + math.sqrt(momentum**2 - 4 * cross * weight * math.cos(tilt)))


def released_top(spin: float, arm: float, tilt: float, t: np.ndarray) -> np.ndarray:
    """Heavy top released with a motionless axis: columns θ, θ', φ."""
    momentum, weight = SPIN_INERTIA * spin, WHEEL_MASS * G * arm
    cross = SPIN_INERTIA / 2 + WHEEL_MASS * arm**2
    vertical = momentum * math.cos(tilt)

    def derivative(theta, rate):
        sin, cos = math.sin(theta), math.cos(theta)
        turn = (vertical - momentum * cos) / (cross * sin * sin)
        return rate, sin * (cross * turn * turn * cos - momentum * turn + weight) / cross, turn

    out = np.empty((len(t), 3))
    a, b, c = tilt, 0.0, 0.0
    out[0] = a, b, c
    h = t[1] - t[0]
    for i in range(1, len(t)):
        k1 = derivative(a, b)
        k2 = derivative(a + h / 2 * k1[0], b + h / 2 * k1[1])
        k3 = derivative(a + h / 2 * k2[0], b + h / 2 * k2[1])
        k4 = derivative(a + h * k3[0], b + h * k3[1])
        a += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        b += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        c += h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        out[i] = a, b, c
    return out


def gyroscope(p) -> Run:
    """Spinning disc on an axle, one end of which rests on a stand."""
    spin, arm, tilt, free = p["w"], p["l"] / 100, math.radians(p["tilt"]), p["start"] > 0
    t = np.linspace(0, 6, 3001 if free else 721)
    if free:
        path = released_top(spin, arm, tilt, t)
        theta, phi = path[:, 0], path[:, 2]
        rate = float(phi[-1] / t[-1])
        theta, phi, t = theta[::4], phi[::4], t[::4]
    else:
        rate = precession_rate(spin, arm, tilt)
        theta, phi = np.full_like(t, tilt), rate * t
    sin, cos = np.sin(theta), np.cos(theta)
    e = np.stack([sin * np.cos(phi), sin * np.sin(phi), cos], -1)  # along the axle
    side = np.stack([-np.sin(phi), np.cos(phi), 0 * phi], -1)  # horizontal, along the moment of gravity
    up = np.cross(e, side)
    sink = math.radians(24)

    def screen(points):
        """Centimetres in space → oblique view slightly from above."""
        return points[..., 0], points[..., 2] * math.cos(sink) + points[..., 1] * math.sin(sink)

    hub = 100 * arm * e
    around = hub[:, None] + 100 * WHEEL * (np.cos(CIRCLE)[:, None] * side[:, None]
                                           + np.sin(CIRCLE)[:, None] * up[:, None])
    own = spin / 25 * t
    lines = [Line(np.array([0, 0]), np.array([0, -17]), GREY, 5), Line(np.array([-6, 6]), np.array([-17, -17]), GREY, 5),
             Line(*screen(around), WHITE, 4)]
    for shift in (0, math.pi / 2):
        spoke = 100 * WHEEL * (np.cos(own + shift)[:, None] * side + np.sin(own + shift)[:, None] * up)
        a, b = screen(hub - spoke), screen(hub + spoke)
        lines.append(Line(np.column_stack([a[0], b[0]]), np.column_stack([a[1], b[1]]), GREY, 2))
    tip = 100 * (arm + 0.05) * e
    tx, ty = screen(tip)
    zero = np.zeros_like(tx)
    lines.append(Line(np.column_stack([zero, tx]), np.column_stack([zero, ty]), WHITE, 5))
    ex, ey = screen(0.05 * spin * e)
    lines.append(arrow(tx, ty, ex, ey, BLUE, 1.6))
    mx, my = screen(0.6 * 100 * arm * sin[:, None] * side)
    lines.append(arrow(tx, ty, mx, my, YELLOW, 1.6))
    return Run(
        t, {"Omega": rate, "Tp": 2 * math.pi / rate}, bodies=[Body(tx, ty, GREEN, 9, trail=True)], lines=lines,
        labels=[Label("подставка", 12, -17, GREY)],
        curves=[Curve("поворот оси вокруг вертикали, °", np.degrees(phi), YELLOW),
                Curve("угол оси с вертикалью, °", np.degrees(theta), GREEN)],
        note="Ось отпустили без толчка: она опускается, подхватывает прецессию и дрожит — это нутация."
        if free else "Ось сразу толкнули с нужной скоростью, поэтому нутации нет."
        + (" Чем медленнее вращение, тем быстрее прецессия." if spin < 90 else ""),
        view=((-34, 34), (-19, 21)), playback=12,
    )


# --- Damped oscillations ------------------------------------------------------------------------

SWING = 0.10  # initial deviation, m


def power_width(rate: float, beta: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Resonance curve of the absorbed power (peak = 1) and its width at half height."""
    w = np.linspace(0, 2 * rate, 4001)
    power = (2 * beta * w) ** 2 / ((rate**2 - w**2) ** 2 + (2 * beta * w) ** 2)
    above = np.nonzero(power >= 0.5)[0]

    def crossing(i):
        return float(w[i] + (0.5 - power[i]) / (power[i + 1] - power[i]) * (w[1] - w[0]))

    high = above[-1]
    if high + 1 < len(w):
        right = crossing(high)
    else:  # a very wide curve is still above one half at the edge of the graph
        right = beta + math.sqrt(beta**2 + rate**2)
    return w, power, right - crossing(above[0] - 1)


def decay(p) -> Run:
    """Load on a spring released from rest in a viscous liquid."""
    m, k, r, count = p["m"] / 1000, p["k"], p["r"], int(p["N"])
    rate, beta = math.sqrt(k / m), r / (2 * m)
    own = math.sqrt(rate**2 - beta**2)
    period = 2 * math.pi / own
    t = np.linspace(0, 20 * period, 1601)
    # Released at rest: maxima repeat exactly after the period.
    x = SWING * np.exp(-beta * t) * (np.cos(own * t) + beta / own * np.sin(own * t)) * 100
    reached = SWING * 100 * math.exp(-beta * period * count)
    left, right, hang = 0.0, 20.0, -3.0
    paper = left + t / period
    seen = np.arange(len(t)) <= np.arange(len(t))[:, None]
    step = 4
    trace = np.where(seen[:, ::step], x[::step], np.nan)
    trace[:, 0] = x[0]
    turns = 12
    zig = np.linspace(0, 1, 2 * turns + 2)
    wave = np.where(np.arange(len(zig)) % 2, 0.35, -0.35)
    wave[[0, -1]] = 0
    lines = [Line(hang + np.array([-1.2, 1.2]), np.array([26, 26]), GREY, 5),
             Line(np.broadcast_to(hang + wave, (len(t), len(zig))), 26 + (x[:, None] + 1.5 - 26) * zig, WHITE, 2),
             Line(hang + np.array([-1.3, -1.3, 1.3, 1.3]), np.array([13, -14, -14, 13]), GREY, 2),
             Line(hang + np.array([-1.3, 1.3]), np.array([12, 12]), BLUE, 3),
             Line(np.array([left, right + 0.5]), np.zeros(2), GREY, 1),
             Line(np.broadcast_to(paper[::step], trace.shape), trace, YELLOW, 2)]
    fall = SWING * 100 * np.exp(-beta * t)
    lines += [Line(paper, side * fall, GREEN, 2, True) for side in (1, -1)]
    lines.append(Line(np.full(2, left + count), np.array([-14, 13]), RED, 1, True))
    w, power, width = power_width(rate, beta)
    visible = reached >= 0.005
    return Run(
        t, {"A": reached if visible else None, "T": period, "width": width},
        bodies=[Body(0 * t + hang, x, YELLOW, 26)], lines=lines,
        clouds=[Cloud(np.array([left + count]), np.array([reached]), RED, 11)],
        labels=[Label(f"N = {count}", left + count + (1.3 if count < 18 else -1.4), 16, RED)],
        curves=[Curve("поглощаемая мощность (доля максимума)", power, BLUE, w),
                Curve("половина максимума", np.full(2, 0.5), RED, np.array([w[0], w[-1]]))],
        curve_axis="частота вынуждающей силы ω, рад/с",
        note="Груз и запись движутся вместе: на ленте отложено число прошедших колебаний."
        if visible else "К этому моменту колебания затихли: амплитуда меньше 0,05 мм, прибор её не различает.",
        view=((-5, 21), (-15.5, 27)), playback=10,
    )


# --- Bending of a beam ------------------------------------------------------------------------------

METALS = (("Сталь", 0), ("Медь", 1), ("Алюминий", 2), ("Стекло", 3))
METAL_DATA = ((200e9, 250e6), (120e9, 70e6), (70e9, 100e6), (70e9, 50e6))  # E and strength, Pa


def cantilever(p) -> Run:
    """Beam clamped at one end with a load at the other; the load grows slowly."""
    young, strength = METAL_DATA[int(p["material"])]
    length, force, b, h = p["l"] / 100, p["F"], p["b"] / 1000, p["h"] / 1000
    second = b * h**3 / 12
    stress = 6 * force * length / (b * h * h)
    share = min(1.0, strength / stress)
    fails = share < 1
    sag = 1000 * force * length**3 / (3 * young * second)
    t = np.linspace(0, 4, 200)
    load = np.minimum(np.clip(t / 2.5, 0, 1), share)
    x = np.linspace(0, length, 60)
    form = 1000 * force * x**2 * (3 * length - x) / (6 * young * second)
    y = -load[:, None] * form
    half = 500 * h
    deepest = sag * share
    unit = max(deepest + half, 25.0)
    end = y[:, -1]
    lines = [Line(np.array([0, 0]), np.array([-1.1 * unit, 0.9 * unit]), GREY, 8),
             Line(np.array([0, 1.08]), np.zeros(2), GREY, 1, True),
             Line(np.broadcast_to(x, y.shape), y + half, WHITE, 3), Line(np.broadcast_to(x, y.shape), y - half, WHITE, 3),
             Line(np.full((len(t), 2), length), np.column_stack([end - half, end + half]), WHITE, 3),
             Line(np.broadcast_to(x, y.shape), y, VIOLET, 1, True),
             Line(np.full((len(t), 2), length + 0.03), np.column_stack([0 * end, end]), YELLOW, 3)]
    long = 0.5 * unit * load / share
    top = end + half
    lines.append(Line(np.stack([0 * t + length, 0 * t + length, length - 0.012 * (load > 0), 0 * t + length,
                                length + 0.012 * (load > 0)], -1),
                      np.stack([top + long, top, top + 0.35 * long, top, top + 0.35 * long], -1), RED, 3))
    along = np.linspace(0, length, 50)
    acting = stress / 1e6 * (1 - along / length)
    limit = strength / 1e6
    return Run(
        t, {"y": None if fails else sag, "sigma": None if fails else stress / 1e6},
        lines=lines,
        labels=[Label("заделка", 0.05, 0.98 * unit, GREY), Label("F", length - 0.035, 0.45 * unit, RED),
                Label("y", length + 0.055, -0.5 * deepest if deepest > 0.15 * unit else 0.15 * unit, YELLOW)],
        curves=[Curve("напряжение у верхней стороны, МПа", acting, BLUE, along),
                Curve("предел для материала, МПа", np.full(2, limit), RED, np.array([0, length]))],
        curve_axis="расстояние от заделки, м",
        note=("Стекло сломалось бы у заделки при меньшей силе: прогиб измерить нельзя." if fails and p["material"] == 3
              else "Предел упругости превышен: балка у заделки согнулась бы необратимо, закон Гука не действует." if fails
              else "Прогиб больше десятой доли длины: формула малых прогибов уже неточна." if sag > 100 * length
              else "Вертикальный масштаб в миллиметрах, горизонтальный в метрах: прогиб на рисунке увеличен."),
        view=((-0.03, 1.12), (-1.15 * unit, 1.1 * unit)), playback=4,
    )


# --- Viscous flow ------------------------------------------------------------------------------------

LIQUIDS = (("Вода", 0), ("Масло, η = 0,1 Па·с", 1), ("Глицерин", 2))
LIQUID_DATA = ((1000.0, 1.0e-3), (900.0, 0.10), (1260.0, 1.4))


def pipe_speed(density: float, viscosity: float, radius: float, drop: float, length: float):
    """Mean speed and regime: 0 laminar, 1 transitional (no speed), 2 turbulent by Blasius."""
    speed = drop * radius**2 / (8 * viscosity * length)
    if density * speed * 2 * radius / viscosity <= 2300:
        return speed, 0
    d = 2 * radius
    speed = (2 * drop * d / (length * 0.3164 * density) * (density * d / viscosity) ** 0.25) ** (4 / 7)
    return (speed, 2) if density * speed * d / viscosity >= 4000 else (None, 1)


def pipe_flow(p) -> Run:
    """Liquid in a horizontal round pipe with dye marks."""
    density, viscosity = LIQUID_DATA[int(p["liquid"])]
    radius, drop, length = p["R"] / 1000, p["dp"], p["L"]
    mean, regime = pipe_speed(density, viscosity, radius, drop, length)
    shown = mean or drop * radius**2 / (8 * viscosity * length)
    r = np.linspace(-1, 1, 121)
    profile = (2 * (1 - r**2) if regime == 0 else 60 / 49 * np.maximum(1 - np.abs(r), 0) ** (1 / 7))
    window = 10.0  # visible part of the pipe, cm
    fastest = 100 * shown * profile.max()
    t = np.linspace(0, 1.1 * window / fastest, 400)
    lanes = np.linspace(-1, 1, 41)
    pace = np.interp(lanes, r, profile) * 100 * shown
    x = 0.4 + pace * t[:, None]
    y = np.broadcast_to(lanes * p["R"], x.shape)
    if regime:
        kick = np.random.default_rng(5).uniform(0, 2 * math.pi, (2, 41))
        run = x / 1.2
        y = y * (1 - 0.12 * np.minimum(run, 1) * (1 + np.sin(5 * run + kick[0])))
        x = x + 0.35 * np.minimum(run, 1) * np.sin(4 * run + kick[1])
    inside = np.where(x <= window, x, np.nan)
    ends = np.array([0, window])
    lines = [Line(ends, np.full(2, side * p["R"]), WHITE, 5) for side in (1, -1)]
    lines.append(Line(ends, np.zeros(2), GREY, 1, True))
    lines.append(Line(inside, y, YELLOW, 3 if regime == 0 else 1))
    drift = np.random.default_rng(3).uniform(size=(2, 60))
    level = 1.9 * drift[1] - 0.95
    flow = np.interp(level, r, profile) * 100 * shown
    place = (drift[0] * window + flow * t[:, None]) % window
    height = level * p["R"] * (1 + (0.05 * np.sin(6 * place + 9 * drift[0]) if regime else 0 * place))
    clouds = [Cloud(place, height, BLUE, 5)]
    lines.append(arrow(0.3, 3.75, 1.6, 0.0, GREEN, 0.3))
    names = ("слоистое (ламинарное) течение", "переходный режим", "турбулентное течение")
    flowing = None if mean is None else math.pi * radius**2 * mean
    axis = np.linspace(-p["R"], p["R"], 121)
    return Run(
        t, {"Q": None if mean is None else flowing * 1e6, "v": None if mean is None else 100 * mean,
            "Re": None if mean is None else density * mean * 2 * radius / viscosity},
        lines=lines, clouds=clouds,
        labels=[Label(names[regime], 6, 3.75, (GREEN, RED, RED)[regime])],
        curves=[Curve("скорость слоя, см/с", 100 * shown * profile, YELLOW, axis),
                Curve("средняя скорость, см/с", np.full(2, 100 * shown), GREEN, axis[[0, -1]])],
        curve_axis="расстояние от оси, мм",
        note=("Течение слоистое, действует формула Пуазейля." if regime == 0 else
              "Переходный режим: расход неустойчив и заранее не предсказывается. Картина условная." if regime == 1 else
              "Поток турбулентный: расход рассчитан по опытной формуле Блазиуса, вихри показаны условно."),
        view=((-0.2, 10.2), (-4.2, 4.2)), playback=8,
    )


# --- Bead on a rotating hoop ----------------------------------------------------------------------------

HOOP_DAMPING = 1.5  # 1/s


def hoop_bead(p) -> Run:
    """Bead with one degree of freedom on a hoop turned by a motor about its vertical diameter."""
    radius, w, m = p["R"] / 100, p["w"], p["m"] / 1000
    t = np.linspace(0, 10, 1001)
    pull = G / radius
    path = integrate(lambda s: np.array([s[1], (w * w * math.cos(s[0]) - pull) * math.sin(s[0])
                                         - 2 * HOOP_DAMPING * s[1]]),
                     np.array([math.radians(p["start"]), 0.0]), t)
    theta = path[:, 0]
    cosine = min(1.0, pull / w**2)
    rest = math.acos(cosine)
    x, y = 100 * radius * np.sin(theta), -100 * radius * np.cos(theta)
    size = 100 * radius
    far = 66.0
    turn = w * t
    lines = [Line(size * np.cos(CIRCLE), size * np.sin(CIRCLE), WHITE, 4),
             Line(np.zeros(2), np.array([-34, 34]), GREY, 2, True),
             Line(np.column_stack([0 * t, x]), np.column_stack([0 * t, y]), VIOLET, 2),
             Line(np.array([0, size * math.sin(rest)]), np.array([0, -size * math.cos(rest)]), GREEN, 2, True),
             Line(far + size * np.cos(CIRCLE), size * np.sin(CIRCLE), GREY, 1, True),
             Line(np.column_stack([far - size * np.cos(turn), far + size * np.cos(turn)]),
                  np.column_stack([-size * np.sin(turn), size * np.sin(turn)]), WHITE, 4)]
    angle = np.linspace(0, math.pi, 181)
    gravity = 1000 * m * G * radius * np.sin(angle)
    inertia = 1000 * m * radius**2 * w**2 * np.sin(angle) * np.cos(angle)
    near = abs(w * w - pull) < 0.15 * pull
    return Run(
        t, {"theta": math.degrees(rest), "cos": cosine},
        bodies=[Body(x, y, YELLOW, 20), Body(far + x * np.cos(turn), x * np.sin(turn), YELLOW, 14)], lines=lines,
        labels=[Label("вид спереди, вместе с обручем", 0, 38, GREY), Label("вид сверху", far, 38, GREY)],
        curves=[Curve("момент тяжести, мН·м", gravity, YELLOW, np.degrees(angle)),
                Curve("момент центробежной силы, мН·м", inertia, BLUE, np.degrees(angle))],
        curve_axis="угол θ, °", marker=math.degrees(rest),
        note=("Обруч вращается медленно: устойчиво только нижнее положение." if rest == 0 else
              "Нижнее положение стало неустойчивым, бусинка поднимается по обручу.")
        + (" Вблизи порога она устанавливается очень медленно." if near else ""),
        view=((-36, 100), (-36, 42)), playback=10,
    )


EXPERIMENTS = (
    Experiment(
        "intro.dimensions", "Убедиться, что сопротивление шара в любой жидкости описывает одна кривая.",
        ("Выберите жидкость «Глицерин», «Диаметр шара» 10 мм, «Скорость потока» 0,01 м/с. Запишите опыт.",
         "Записывайте опыты при скоростях 0,02; 0,04; 0,07 и 0,11 м/с. Постройте график ln C от ln Re и найдите наклон.",
         "Сравните два разных опыта с почти равными Re: глицерин, 100 мм, 0,22 м/с и вода, 2 мм, 0,01 м/с. "
         "Сопоставьте C и силы.",
         "Испытайте модель: вода, 20 мм, 1 м/с. Затем «натуру»: воздух, 100 мм, 3 м/с. Сравните Re, C и F.",
         "Найдите отношение сил в последней паре и сравните его с отношением ρν² для воздуха и воды."),
        (Quantity("d", "d", "мм"), Quantity("v", "v", "м/с"), Quantity("Re", "Re"),
         Quantity("F", "F", "мН", 0.01), Quantity("C", "C", "", 0.01)),
        "Почему опыт с маленьким шаром в воде позволяет предсказать силу на большой шар в воздухе?",
        (("Re", "ln x"), ("C", "ln x")),
        (Parameter("fluid", "Среда", "", 0, 2, 2, 1, FLUIDS),
         Parameter("d", "Диаметр шара", "мм", 2, 100, 10, 2),
         Parameter("v", "Скорость потока", "м/с", 0.01, 3, 0.01, 0.01)),
        similarity, axis_labels=("", ""),
        scene="Белый шар закреплён в потоке, который набегает слева. Синие линии показывают пути жидкости, синие точки — "
        "её частицы. Фиолетовые точки за шаром изображают вихри, они появляются при больших Re. Жёлтая стрелка F — сила "
        "сопротивления. Размеры и вихри условны.\n\nНа нижнем графике голубая кривая построена по опытной формуле для "
        "гладкого шара. Жёлтая точка и вертикальная черта отмечают ваш опыт.",
        idea="Сила зависит от четырёх величин: d, v, ρ и η. Анализ размерностей оставляет одну связь двух безразмерных "
        "чисел: C = F / (ρv²/2 · πd²/4) и Re = ρvd/η. Значит, все опыты обязаны лечь на одну кривую. При малых Re "
        "плотность не важна, F ~ ηvd, и тогда C ~ 1/Re. В логарифмических осях это прямая с наклоном −1.",
        explanation="В глицерине наклон получается около −0,95. Предел −1 относится к Re намного меньше 1: там C = 24/Re. "
        "Уже при Re около 1 инерция жидкости заметна и слегка уменьшает наклон.\n\n"
        "При Re ≈ 20 в глицерине и в воде C ≈ 2,6, хотя силы отличаются больше чем в миллион раз. Для модели и натуры "
        "Re = 20000 и C ≈ 0,46. Сила в воде 72 мН, в воздухе 19 мН. Их отношение 0,27 равно отношению ρν², оно не "
        "зависит от размеров. Поэтому силу на натуру находят пересчётом.\n\n"
        "Частая ошибка — сохранить скорость, а не Re. Кривая верна для гладкого шара при Re до 300 000; саму её "
        "размерности не дают, она взята из опытов.",
    ),
    Experiment(
        "mechanics.curvilinear", "Найти радиус кривизны трассы по показаниям датчика ускорения.",
        ("Установите «Полуось a» 50 м, «Полуось b» 30 м, «Место точки P» 0°, «Касательное ускорение» 0. "
         "Запишите опыт при «Скорости в точке P» 5 м/с.",
         "Повторите для скоростей 8, 11, 14 и 17 м/с. Постройте график aₙ от v²: наклон равен 1/ρ.",
         "Найдите ρ и сравните с расстоянием от P до центра зелёной окружности.",
         "Удалите старые строки журнала, переставьте точку P на 90° и повторите пять измерений. Как изменился радиус?",
         "Верните 0° и скорость 10 м/с, задайте касательное ускорение 3 м/с². Проверьте, что a² = aₙ² + a_τ²."),
        (Quantity("a", "полуось a", "м"), Quantity("b", "полуось b", "м"), Quantity("place", "место P", "°"),
         Quantity("v", "v", "м/с"), Quantity("at", "a_τ", "м/с²"), Quantity("an", "aₙ", "м/с²", 0.01),
         Quantity("acc", "a", "м/с²", 0.01)),
        "Где трасса искривлена сильнее? Может ли полное ускорение быть нулевым на повороте?",
        (("v", "x²"), ("an", "x")),
        (Parameter("a", "Полуось a", "м", 20, 60, 50, 5),
         Parameter("b", "Полуось b", "м", 15, 40, 30, 5),
         Parameter("place", "Место точки P", "°", 0, 90, 0, 15),
         Parameter("v", "Скорость в точке P", "м/с", 5, 20, 11, 1),
         Parameter("at", "Касательное ускорение", "м/с²", -3, 3, 0, 0.5)),
        curved_track,
        scene="Белая точка — машина на серой овальной трассе, вид сверху. Голубая стрелка — скорость, жёлтая — "
        "нормальное ускорение, красная — касательное. Зелёная точка P — место измерения, оттуда машина стартует. "
        "Зелёный пунктир — окружность, которая лучше всего прилегает к трассе в P.\n\nНижний график — те же "
        "ускорения и полное (белое; без касательного оно закрывает жёлтое). Вертикальная черта — текущий момент.",
        idea="Нормальное ускорение поворачивает скорость: aₙ = v²/ρ. В одной и той же точке трассы радиус кривизны ρ "
        "постоянен, поэтому график aₙ от v² — прямая через начало координат, а её наклон равен 1/ρ. Так датчик "
        "ускорения измеряет форму дороги. Касательное ускорение меняет только величину скорости и на aₙ в точке P не влияет.",
        explanation="В точке 0° наклон равен 0,0556 1/м, то есть ρ = 18 м. В точке 90° наклон 0,012 1/м и ρ ≈ 83 м. "
        "Это совпадает с формулами для эллипса: b²/a = 900/50 и a²/b = 2500/30. На узком конце овала трасса искривлена "
        "сильнее всего.\n\nПри v = 10 м/с и a_τ = 3 м/с² получаются aₙ = 5,6 м/с² и a = 6,3 м/с². На повороте полное "
        "ускорение не равно нулю, пока машина движется.\n\nТипичная ошибка — подставить вместо ρ расстояние до центра "
        "овала: в точке 0° это 50 м, а радиус кривизны только 18 м.",
    ),
    Experiment(
        "mechanics.potential", "Узнать форму потенциальной ямы по тому, как период зависит от энергии.",
        ("Выберите «Форма ямы: Четвёртая степень», «Коэффициент k» 1, «Масса тела» 0,5 кг, «Полная энергия E» 0,2 Дж. "
         "Запустите движение и запишите опыт.",
         "Повторите для E = 0,5; 1; 2 и 3 Дж. Постройте график ln T от ln E и найдите наклон.",
         "Удалите старые строки журнала. Снимите такие же пять точек для ямы «Парабола» и найдите наклон. Так же поступите с ямой «Уголок».",
         "Выберите «Две ямы» и меняйте E от 0,1 до 3 Дж. Что происходит возле E = 1 Дж?",
         "Сравните зелёную замкнутую линию при E = 0,9 и 1,1 Дж."),
        (Quantity("k", "k"), Quantity("m", "m", "кг"), Quantity("E", "E", "Дж"),
         Quantity("T", "T", "с", 0.005), Quantity("x2", "точка поворота", "м", 0.005),
         Quantity("vmax", "v наибольшая", "м/с", 0.01)),
        "В какой яме период не зависит от энергии? Почему он растёт возле вершины барьера?",
        (("E", "ln x"), ("T", "ln x")),
        (Parameter("kind", "Форма ямы", "", 0, 4, 4, 1, WELLS),
         Parameter("k", "Коэффициент k", "", 1, 3, 1, 0.5),
         Parameter("m", "Масса тела", "кг", 0.1, 2, 0.5, 0.1),
         Parameter("E", "Полная энергия E", "Дж", 0.1, 3, 1, 0.1)),
        potential_well, equal_axes=False, axis_labels=("x, м", "энергия, Дж"),
        scene="Белая кривая — потенциальная энергия U(x), жёлтый пунктир — полная энергия E. Жёлтая точка движется по "
        "кривой, красный отрезок над ней — кинетическая энергия. Серый пунктир отмечает точки поворота.\n\nНиже, на том "
        "же поле, фазовая плоскость: по горизонтали x, по вертикали скорость в условном масштабе. Зелёная линия — "
        "фазовая траектория, фиолетовый пунктир — сепаратриса, он есть только у двух ям. Нижний график — x и v от времени.",
        idea="Полная энергия сохраняется, поэтому скорость в каждой точке задана разностью E − U(x), а период — формой "
        "ямы. Для ямы U = k|x|ⁿ размах растёт как E в степени 1/n, а скорость как √E. Отсюда T ~ E в степени 1/n − 1/2. "
        "В логарифмических осях это прямая, и её наклон 1/n − 1/2 выдаёт показатель n.",
        explanation="Наклон равен −0,25 для четвёртой степени, 0 для параболы и +0,5 для уголка. Только в параболической "
        "яме период не зависит от энергии: при m = 0,5 кг и k = 1 он всегда 3,14 с.\n\nВ двух ямах барьер имеет высоту "
        "k = 1 Дж. При E = 0,9 Дж период 2,3 с, тело заперто справа. При E = 1,1 Дж оно обходит обе ямы за 4,5 с. "
        "Вблизи вершины сила и скорость малы, тело там задерживается, и ровно при E = 1 Дж периода нет.\n\n"
        "Типичная ошибка — считать точку поворота положением равновесия. Скорость там нулевая, а сила нет. "
        "Трение в модели не учтено.",
    ),
    Experiment(
        "mechanics.angular-momentum", "Проверить сохранение момента импульса при укорочении нити.",
        ("Установите «Начальный радиус» 0,8 м, «Конечный радиус» 0,8 м, «Начальная скорость ω₁» 2 рад/с, "
         "«Масса шарика» 100 г, «Момент трения» 0. Запишите опыт.",
         "Уменьшайте конечный радиус: 0,7; 0,6; 0,5; 0,4 и 0,3 м. Каждый раз запускайте движение и записывайте опыт.",
         "Постройте график ω₂ от 1/r₂². Сравните наклон с ω₁r₁².",
         "Сравните кинетическую энергию K₂ с начальной K₁ при r₂ = 0,4 м. Во сколько раз она выросла?",
         "Задайте момент трения 5 мН·м и посмотрите, как меняется зелёная линия графика."),
        (Quantity("m", "m", "г"), Quantity("r1", "r₁", "м"), Quantity("r2", "r₂", "м"),
         Quantity("w1", "ω₁", "рад/с"), Quantity("w2", "ω₂", "рад/с", 0.01),
         Quantity("L2", "L₂", "г·м²/с", 0.01), Quantity("K1", "K₁", "мДж", 0.01), Quantity("K2", "K₂", "мДж", 0.01)),
        "Момент импульса сохранился, а энергия выросла. Кто совершил работу?",
        (("r2", "1/x²"), ("w2", "x")),
        (Parameter("r1", "Начальный радиус", "м", 0.3, 1, 0.8, 0.05),
         Parameter("r2", "Конечный радиус", "м", 0.3, 1, 0.4, 0.05),
         Parameter("w1", "Начальная скорость ω₁", "рад/с", 1, 4, 2, 0.5),
         Parameter("m", "Масса шарика", "г", 50, 300, 100, 10),
         Parameter("M", "Момент трения", "мН·м", 0, 10, 0, 1)),
        string_ball,
        scene="Вид сверху на гладкий стол. Жёлтый шарик вращается на белой нити, нить уходит в отверстие в центре. Серый "
        "пунктир — начальная окружность, зелёный — конечная. Голубая стрелка — скорость. Жёлтый контур — площадь, "
        "которую нить замела за последние 0,15 с.\n\nНа нижнем графике голубая линия — угловая скорость, зелёная и "
        "жёлтая — момент импульса и кинетическая энергия в долях начальных. Вертикальная черта — текущий момент.",
        idea="Сила нити направлена к центру, её плечо равно нулю, поэтому момент импульса L = mr²ω сохраняется. Тогда "
        "ω₂ = ω₁r₁²/r₂². График ω₂ от 1/r₂² должен быть прямой через начало координат, а её наклон ω₁r₁² не зависит от "
        "того, как быстро тянули нить. Если появится момент трения, L начнёт убывать.",
        explanation="Наклон равен 1,28 м²/с, это и есть 2 · 0,8². При r₂ = 0,4 м радиус уменьшился вдвое, ω выросла "
        "с 2 до 8 рад/с, а L осталась 128 г·м²/с.\n\nКинетическая энергия выросла вчетверо, с 128 до 512 мДж. Работу "
        "совершил тот, кто тянул нить: шарик при этом двигался и к центру, вдоль силы. Площадь жёлтого контура в "
        "секунду не меняется, это закон площадей.\n\nПри моменте трения 5 мН·м за 7 с момент импульса падает на 35, "
        "до 93 г·м²/с. Типичная ошибка — считать, что сохраняется скорость или энергия. Размеры шарика в модели не учтены.",
    ),
    Experiment(
        "mechanics.moment-of-inertia", "Проверить теорему Гюйгенса — Штейнера на крутильном маятнике.",
        ("Установите «Масса каждого груза» 200 г, «Радиус груза» 4 см, «Жёсткость проволоки» 50 мН·м/рад, "
         "«Расстояние до груза d» 8 см. Запустите маятник и запишите опыт.",
         "Повторите для d = 12, 16, 20 и 25 см.",
         "Постройте график I от d². Сравните наклон с суммой масс двух грузов.",
         "Найдите I при d = 0 по пересечению прямой с вертикальной осью. Почему он не равен нулю?",
         "Удалите старые строки журнала, увеличьте «Радиус груза» до 8 см и снимите прямую снова. Что изменилось: наклон или сдвиг?"),
        (Quantity("m", "m", "г"), Quantity("d", "d", "см"), Quantity("R", "R", "см"),
         Quantity("kappa", "κ", "мН·м/рад"), Quantity("T", "T", "с", 0.003), Quantity("I", "I", "г·м²", 0.006)),
        "Как по графику найти массу грузов и собственный момент инерции стержня?",
        (("d", "x²"), ("I", "x")),
        (Parameter("d", "Расстояние до груза d", "см", 8, 25, 16, 1),
         Parameter("m", "Масса каждого груза", "г", 50, 500, 200, 10),
         Parameter("R", "Радиус груза", "см", 2, 8, 4, 1),
         Parameter("kappa", "Жёсткость проволоки", "мН·м/рад", 20, 100, 50, 5)),
        torsion_pendulum,
        scene="Вид сверху. Белый стержень длиной 60 см и массой 120 г висит на вертикальной проволоке, она видна как "
        "красная точка. Зелёный и голубой диски — одинаковые грузы. Жёлтый отрезок — расстояние d. Проволока "
        "закручивается и возвращает стержень, красная метка показывает угол на шкале.\n\nНижний график — угол поворота, "
        "вертикальная черта отмечает текущий момент. Период — время между соседними максимумами.",
        idea="Период крутильных колебаний T = 2π√(I/κ), где κ — жёсткость проволоки. Измерив T, находим момент инерции: "
        "I = κT²/(4π²). По теореме Штейнера каждый груз даёт I_C + md². Поэтому график I от d² — прямая. Её наклон "
        "равен массе двух грузов, а сдвиг — моменту инерции стержня вместе с собственными моментами дисков.",
        explanation="Наклон равен 0,040 г·м²/см². Один см² — это 0,0001 м², поэтому наклон соответствует 400 г, то есть "
        "двум грузам по 200 г. Сдвиг 3,92 г·м²: стержень даёт 3,60 и два диска 2 · mR²/2 = 0,32.\n\n"
        "При R = 8 см сдвиг вырастает до 4,88 г·м², а наклон прежний: форма груза влияет только на I_C. Чтобы найти "
        "момент стержня, вычтите из сдвига собственные моменты дисков.\n\nТипичная ошибка — забыть I_C и считать груз "
        "точкой. При d = 8 см и R = 8 см диск тогда потерял бы треть своего момента. Затухание и масса проволоки не учтены.",
    ),
    Experiment(
        "mechanics.gyroscope", "Выяснить, как скорость прецессии зависит от скорости вращения и плеча.",
        ("Установите «Скорость вращения ω» 60 рад/с, «Плечо l» 10 см, «Угол оси с вертикалью» 90°, «Пуск: С толчком». "
         "Запустите волчок и запишите опыт.",
         "Повторите для ω = 80, 100, 140 и 200 рад/с. Постройте график Ω от 1/ω.",
         "Сравните наклон с mgl/I, где m = 0,5 кг, радиус диска R = 0,1 м, I = mR²/2.",
         "Верните ω = 100 рад/с и меняйте плечо: 5, 10 и 15 см. Во сколько раз изменилась Ω?",
         "Выберите «Пуск: Просто отпустить» и ω = 60 рад/с. Следите за зелёным следом конца оси."),
        (Quantity("w", "ω", "рад/с"), Quantity("l", "l", "см"), Quantity("tilt", "θ", "°"),
         Quantity("Omega", "Ω", "рад/с", 0.01), Quantity("Tp", "период прецессии", "с", 0.01)),
        "Почему быстрый гироскоп прецессирует медленнее? Почему ось не падает?",
        (("w", "1/x"), ("Omega", "x")),
        (Parameter("w", "Скорость вращения ω", "рад/с", 60, 200, 100, 5),
         Parameter("l", "Плечо l", "см", 5, 15, 10, 1),
         Parameter("tilt", "Угол оси с вертикалью", "°", 60, 120, 90, 10),
         Parameter("start", "Пуск", "", 0, 1, 0, 1, (("С толчком (без дрожания)", 0), ("Просто отпустить", 1)))),
        gyroscope, axis_labels=("x, см", ""),
        scene="Белый диск насажен на ось, один конец которой лежит на серой подставке. Мы смотрим немного сверху. Спицы "
        "нарисованы, чтобы видеть вращение, их поворот замедлен в 25 раз. Голубая стрелка — момент импульса L вдоль оси, "
        "жёлтая — момент силы тяжести M. Зелёная линия — след конца оси.\n\nНижний график показывает поворот оси вокруг "
        "вертикали и её угол с вертикалью. Вертикальная черта — текущий момент.",
        idea="Момент тяжести mgl горизонтален и перпендикулярен моменту импульса Iω. Он не роняет ось, а поворачивает "
        "вектор L вбок с угловой скоростью Ω = mgl/(Iω). Значит, график Ω от 1/ω — прямая через начало координат, "
        "её наклон равен mgl/I. Масса сокращается: у диска mgl/I = 2gl/R².",
        explanation="Наклон равен 196 рад²/с², столько же даёт 2gl/R² = 2 · 9,81 · 0,1 / 0,01. При ω = 100 рад/с "
        "Ω = 1,96 рад/с, оборот оси занимает 3,2 с. Ω пропорциональна плечу: для 5, 10 и 15 см это 0,98; 1,96 и 2,94 рад/с.\n\n"
        "Чем больше Iω, тем меньше угол, на который его поворачивает тот же момент силы. Ось не падает, потому что "
        "добавка к L направлена вбок. Вес при этом держит подставка.\n\nЕсли ось просто отпустить, она сначала "
        "опускается, а потом дрожит: это нутация. Формула Ω = mgl/(Iω) точна для горизонтальной оси. При 60° и "
        "ω = 60 рад/с прецессия на 8 % быстрее. Трение в модели не учтено.",
    ),
    Experiment(
        "mechanics.damped-driven", "Найти добротность двумя способами: по затуханию и по ширине резонанса.",
        ("Установите «Масса груза» 250 г, «Жёсткость пружины» 100 Н/м, «Сопротивление r» 0,1 кг/с, "
         "«Число колебаний N» 0. Запишите опыт.",
         "Записывайте амплитуду для N = 4, 8, 12, 16 и 20. Красная точка на ленте показывает место отсчёта.",
         "Постройте график ln A от N. Наклон без знака — логарифмический декремент θ. Вычислите Q = π/θ.",
         "По нижнему графику и столбцу Δω найдите Q = ω₀/Δω, где ω₀ = √(k/m). Сравните два значения.",
         "Удалите старые строки журнала, установите r = 0,5 кг/с и повторите для N = 0, 2, 4, 6 и 8."),
        (Quantity("m", "m", "г"), Quantity("k", "k", "Н/м"), Quantity("r", "r", "кг/с"), Quantity("N", "N"),
         Quantity("A", "A", "см", 0.01), Quantity("T", "T", "с", 0.003), Quantity("width", "Δω", "рад/с", 0.01)),
        "Почему по затуханию свободных колебаний можно предсказать остроту резонанса?",
        (("N", "x"), ("A", "ln x")),
        (Parameter("N", "Число колебаний N", "", 0, 20, 8, 1),
         Parameter("r", "Сопротивление r", "кг/с", 0.05, 1, 0.1, 0.05),
         Parameter("m", "Масса груза", "г", 100, 1000, 250, 50),
         Parameter("k", "Жёсткость пружины", "Н/м", 10, 100, 100, 5)),
        decay, equal_axes=False, axis_labels=("число колебаний", "смещение, см"),
        scene="Слева жёлтый груз висит на белой пружине в сосуде с вязкой жидкостью. Его отвели на 10 см и отпустили. "
        "Справа лента самописца: жёлтая линия — смещение груза, зелёный пунктир — огибающая. Красная точка — максимум "
        "после N колебаний, его амплитуда A идёт в журнал.\n\nНижний график — другой опыт с тем же грузом: какую "
        "мощность он поглощает под действием силы частоты ω. Ширину Δω измеряют на красной линии.",
        idea="При вязком трении амплитуда убывает по закону A = A₀·exp(−θN): за каждое колебание теряется одна и та же "
        "доля. Поэтому график ln A от N — прямая, а наклон равен −θ. Тот же коэффициент затухания β = r/2m задаёт ширину "
        "резонанса: Δω = 2β. Значит, π/θ и ω₀/Δω должны дать одну и ту же добротность Q.",
        explanation="При r = 0,1 кг/с наклон −0,0628, откуда Q = 50. Ширина резонанса 0,40 рад/с, ω₀ = 20 рад/с, и снова "
        "Q = 50. При r = 0,5 кг/с наклон −0,315, ширина 2,0 рад/с, обе оценки дают Q = 10.\n\n"
        "Обе величины определяются одним и тем же трением. Чем меньше энергии теряется за период, тем дольше живут "
        "колебания и тем уже резонанс.\n\nТипичная ошибка — взять ширину кривой амплитуды на половине высоты. "
        "Формула Q = ω₀/Δω относится к кривой мощности. Равенство Q = π/θ приближённое, при малой добротности оно "
        "нарушается. Сухое трение дало бы не экспоненту, а равномерное убывание размаха.",
    ),
    Experiment(
        "mechanics.elasticity", "Определить модуль Юнга по прогибу балки.",
        ("Выберите «Материал: Сталь», «Сила F» 5 Н, «Ширина b» 20 мм, «Высота h» 5 мм, «Длина балки» 30 см. "
         "Нажмите «Запустить» и запишите опыт.",
         "Повторите для длин 50, 70, 85 и 100 см. Постройте график y от l³.",
         "По наклону найдите E = F/(3J·наклон), где J = bh³/12. Переведите миллиметры в метры.",
         "Положите доску плашмя: длина 100 см, сила 20 Н, b = 20 мм, h = 10 мм. Затем поставьте её на ребро: "
         "b = 10 мм, h = 20 мм. Сравните прогибы.",
         "Верните длину 70 см, b = 20 мм, h = 5 мм. Для каждого материала увеличивайте силу по 1 Н, пока под "
         "ползунками не появится предупреждение."),
        (Quantity("l", "l", "см"), Quantity("F", "F", "Н"), Quantity("b", "b", "мм"), Quantity("h", "h", "мм"),
         Quantity("y", "y", "мм", 0.01), Quantity("sigma", "σ у заделки", "МПа", 0.01)),
        "Чему равен модуль Юнга? Почему доска на ребре гнётся меньше?",
        (("l", "x³"), ("y", "x")),
        (Parameter("material", "Материал", "", 0, 3, 0, 1, METALS),
         Parameter("l", "Длина балки", "см", 30, 100, 70, 5),
         Parameter("F", "Сила F", "Н", 1, 50, 5, 1),
         Parameter("b", "Ширина b", "мм", 5, 30, 20, 1),
         Parameter("h", "Высота h", "мм", 3, 30, 5, 1)),
        cantilever, equal_axes=False, axis_labels=("x, м", "прогиб, мм"),
        scene="Левый конец балки зажат в стене. Белый контур — балка сбоку, фиолетовый пунктир — её средний слой. Красная "
        "стрелка F — груз на свободном конце, он нарастает постепенно. Жёлтый отрезок — прогиб y. По вертикали "
        "миллиметры, по горизонтали метры, поэтому изгиб кажется сильнее настоящего.\n\nНа нижнем графике голубая линия — "
        "напряжение вдоль верхней стороны балки, красная — предел материала.",
        idea="При изгибе верхние слои растянуты, нижние сжаты, и закон Гука для каждого слоя даёт прогиб конца "
        "y = Fl³/(3EJ), где J = bh³/12. График y от l³ — прямая через начало координат с наклоном F/(3EJ). Силу и "
        "размеры сечения мы знаем, поэтому из наклона находим модуль Юнга E — свойство материала, а не балки.",
        explanation="Если l взята в метрах, наклон равен 40 мм/м³, то есть 0,040 1/м². В журнале длина в сантиметрах, и "
        "наклон получается 0,00004 мм/см³. J = 208 мм⁴ = 2,08·10⁻¹⁰ м⁴, поэтому E = 5/(3 · 2,08·10⁻¹⁰ · 0,04) = "
        "200 ГПа — это сталь.\n\nДоска плашмя прогнулась на 20 мм, на ребре — на 5 мм. Ширина входит в J в первой "
        "степени, а высота в третьей: 8/2 = 4 раза.\n\nТипичная ошибка — перепутать b и h: h измеряют вдоль силы. "
        "Формула верна для малых прогибов и до предела упругости. Собственный вес балки не учтён, пределы взяты "
        "приближённо: в последнем шаге сталь держит 29 Н, алюминий 11, медь 8, стекло 5 Н.",
    ),
    Experiment(
        "mechanics.viscous-flow", "Проверить закон Пуазейля и найти его границу.",
        ("Выберите «Жидкость: Вода», «Радиус трубы» 0,5 мм, «Перепад давления» 200 Па, «Длина трубы» 0,5 м. "
         "Запустите поток и запишите опыт.",
         "Повторите для радиусов 1; 1,5; 2; 2,5 и 2,8 мм. Постройте график ln Q от ln R и найдите наклон.",
         "Сравните среднюю скорость (столбец v̄) со скоростью на оси по нижнему графику.",
         "Установите R = 3 мм и увеличивайте перепад давления от 100 до 2000 Па. Что стало с окрашенной линией?",
         "При R = 3 мм и 2000 Па смените воду на глицерин. Сравните Re."),
        (Quantity("R", "R", "мм"), Quantity("dp", "Δp", "Па"), Quantity("L", "L", "м"),
         Quantity("Q", "Q", "мл/с", 0.01), Quantity("v", "v̄", "см/с", 0.01), Quantity("Re", "Re", "", 0.01)),
        "Во сколько раз упадёт расход, если радиус трубки уменьшится вдвое? При каком Re закон перестаёт действовать?",
        (("R", "ln x"), ("Q", "ln x")),
        (Parameter("liquid", "Жидкость", "", 0, 2, 0, 1, LIQUIDS),
         Parameter("R", "Радиус трубы", "мм", 0.5, 3, 1.5, 0.1),
         Parameter("dp", "Перепад давления", "Па", 50, 2000, 200, 50),
         Parameter("L", "Длина трубы", "м", 0.2, 2, 0.5, 0.1)),
        pipe_flow, equal_axes=False, axis_labels=("вдоль трубы, см", "от оси, мм"),
        scene="Участок трубы в продольном разрезе: белые линии — стенки, серый пунктир — ось. Синие точки плывут с "
        "жидкостью слева направо. Жёлтая линия — краска: в начале она пересекала трубу поперёк. Время показа подобрано "
        "под скорость потока, поэтому медленное течение ускорено.\n\nНа нижнем графике жёлтая кривая — скорость слоёв на "
        "разном расстоянии от оси, зелёная прямая — средняя скорость.",
        idea="Жидкость прилипает к стенкам, а слои трутся друг о друга, поэтому скорость на оси наибольшая. Равновесие "
        "давления и трения даёт расход Q = πR⁴Δp/(8ηL). Если прологарифмировать, получится ln Q = 4·ln R + const. "
        "Значит, наклон прямой в осях ln Q и ln R равен показателю степени. Проверяем, что он равен четырём.",
        explanation="Наклон равен 4,0. При R = 1 мм расход 0,157 мл/с, при R = 2 мм уже 2,51 мл/с, в 16 раз больше. "
        "Уменьшение радиуса вдвое снижает расход в 16 раз: и сечение меньше, и скорость меньше. Средняя скорость вдвое "
        "меньше скорости на оси.\n\nПри R = 2,8 мм Re ≈ 2200, это почти граница. Выше Re ≈ 2300 течение перестаёт "
        "быть слоистым, краска размывается, и расход растёт медленнее. В глицерине Re мал при любых положениях "
        "ползунков.\n\nТипичная ошибка — считать, что расход пропорционален сечению R². Формула не учитывает вход в "
        "трубу; порог 2300 приблизителен.",
    ),
    Experiment(
        "mechanics.generalized-coordinates", "Найти равновесие бусинки по одной обобщённой координате, не вычисляя реакций.",
        ("Установите «Радиус обруча» 20 см, «Скорость вращения ω» 5 рад/с, «Начальный угол» 20°, «Масса бусинки» 50 г. "
         "Запустите: бусинка вернётся вниз.",
         "Увеличьте ω до 7,5 рад/с, запустите и запишите опыт. Повторите для 8, 9, 10, 12 и 16 рад/с.",
         "Постройте график cos θ от 1/ω². Наклон равен g/R, найдите g.",
         "Подберите наименьшую ω, при которой бусинка уже не остаётся внизу.",
         "Измените массу бусинки. Что меняется на нижнем графике, а что нет?"),
        (Quantity("R", "R", "см"), Quantity("w", "ω", "рад/с"), Quantity("m", "m", "г"),
         Quantity("theta", "θ равновесия", "°", 0.005), Quantity("cos", "cos θ", "", 0.005)),
        "Почему угол равновесия не зависит от массы? При какой скорости нижнее положение теряет устойчивость?",
        (("w", "1/x²"), ("cos", "x")),
        (Parameter("w", "Скорость вращения ω", "рад/с", 1, 20, 9, 0.5),
         Parameter("R", "Радиус обруча", "см", 10, 30, 20, 1),
         Parameter("start", "Начальный угол", "°", 5, 170, 20, 5),
         Parameter("m", "Масса бусинки", "г", 10, 100, 50, 10)),
        hoop_bead, axis_labels=("x, см", "y, см"),
        scene="Слева белый обруч, который мотор вращает вокруг вертикального пунктира. Мы смотрим спереди и вращаемся "
        "вместе с ним. Жёлтая точка — бусинка, фиолетовая линия — её радиус, зелёный пунктир — равновесие. Угол θ "
        "отсчитан от нижней точки. Справа та же установка сверху, здесь вращение видно.\n\nНижний график — моменты "
        "тяжести и центробежной силы для разных θ. Вертикальная черта стоит в точке равновесия.",
        idea="Положение бусинки задаёт одно число, угол θ. Реакция гладкого обруча перпендикулярна ему, на возможном "
        "перемещении не совершает работы и в уравнение не входит. Остаются момент тяжести mgR·sin θ и центробежный "
        "момент mω²R²·sin θ·cos θ. Они равны, когда cos θ = g/(ω²R), поэтому график cos θ от 1/ω² — прямая с наклоном g/R.",
        explanation="Наклон равен 49 1/с², при R = 0,2 м это даёт g = 9,81 м/с². При ω = 8 рад/с бусинка встаёт под "
        "углом 40°, при 10 рад/с — 61°, при 16 рад/с — 79°. До 90° она не доходит никогда.\n\n"
        "Порог равен √(g/R) = 7,0 рад/с. Ниже него cos θ пришлось бы сделать больше единицы, поэтому устойчиво только "
        "нижнее положение, cos θ = 1. Такие точки на прямую не ложатся.\n\nМасса входит в оба момента одинаково: кривые "
        "растут вместе, а точка пересечения стоит на месте. Реакция обруча не нужна для расчёта, но мотор через неё "
        "совершает работу. Небольшое вязкое трение добавлено, чтобы бусинка успокоилась.",
    ),
)

"""School electricity: charges, circuits, fields of currents, induction, flux."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment,
    Heatmap, Label, Line, Parameter, Quantity, Run, integrate,
)

K = 8.99e9  # Coulomb constant, N·m²/C²
MU0 = 4e-7 * math.pi
EPS0 = 8.854e-12
LINE_COLOR = "#a9bcd8"


def sign_color(value: float) -> str:
    return YELLOW if value > 0 else BLUE if value < 0 else GREY


def polyline(*points: tuple[float, float], color: str = WHITE, width: float = 2) -> Line:
    x, y = np.array(points, float).T
    return Line(x, y, color, width)


def arrow(x: float, y: float, dx: float, dy: float, color: str = YELLOW, head: float = 0.3) -> Line:
    """Arrow from a point; ``head`` is the size of the tip in scene units."""
    length = math.hypot(dx, dy)
    if length < 1e-12:
        return Line(np.full(2, float(x)), np.full(2, float(y)), color, 3)
    ux, uy = dx / length, dy / length
    ex, ey = x + dx, y + dy
    side = 0.45 * head
    return polyline((x, y), (ex, ey), (ex - head * ux - side * uy, ey - head * uy + side * ux), (ex, ey),
                    (ex - head * ux + side * uy, ey - head * uy - side * ux), color=color, width=3)


def tips(x, y, ux, uy, size: float, color: str = LINE_COLOR) -> Line:
    """Many small arrow tips in one polyline with gaps."""
    x, y, ux, uy = (np.asarray(v, float) for v in (x, y, ux, uy))
    gap = np.full(len(x), np.nan)
    back_x, back_y, side = x - size * ux, y - size * uy, 0.45 * size
    return Line(np.column_stack([back_x - side * uy, x, back_x + side * uy, gap]).ravel(),
                np.column_stack([back_y + side * ux, y, back_y - side * ux, gap]).ravel(), color, 2)


def contours(values: np.ndarray, x: np.ndarray, y: np.ndarray, levels) -> tuple[np.ndarray, np.ndarray]:
    """Level lines on a grid as segments separated by NaN; each cell is two triangles."""
    gx, gy = np.meshgrid(x, y)
    corners = [(slice(None, -1), slice(None, -1)), (slice(None, -1), slice(1, None)),
               (slice(1, None), slice(1, None)), (slice(1, None), slice(None, -1))]
    data = [np.stack([a[c].ravel() for a in (gx, gy, values)]) for c in corners]
    triangles = np.stack([np.concatenate([data[i], data[j]], axis=1)
                          for i, j in ((0, 0), (1, 2), (2, 3))])  # vertex, (x, y, value), triangle
    parts = []
    for level in levels:
        above = triangles[:, 2] > level
        cut = triangles[:, :, above.any(axis=0) & ~above.all(axis=0)]
        if not cut.shape[2]:
            continue
        points, crossed = [], []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = cut[i], cut[j]
            hit = (a[2] > level) != (b[2] > level)
            share = np.where(hit, (level - a[2]) / np.where(hit, b[2] - a[2], 1), 0)
            points.append(a[:2] + share * (b[:2] - a[:2]))
            crossed.append(hit)
        # Exactly two of the three sides are crossed.
        first = np.where(crossed[0], points[0], points[1])
        second = np.where(crossed[2], points[2], points[1])
        parts.append(np.stack([first, second, np.full_like(first, np.nan)], axis=2).reshape(2, -1))
    if not parts:
        return np.full(2, np.nan), np.full(2, np.nan)
    joined = np.concatenate(parts, axis=1)
    return joined[0], joined[1]


def flow(points, speed: float, time: np.ndarray, spacing: float = 0.5) -> Cloud:
    """Dots moving along an open polyline and re-entering at its start."""
    x, y = np.array(points, float).T
    path = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    count = max(1, round(path[-1] / spacing))
    start = (np.arange(count) + 0.5) * path[-1] / count
    s = (start + speed * time[:, None]) % path[-1]
    return Cloud(np.interp(s, path, x), np.interp(s, path, y), BLUE, 7)


def coulomb(p) -> Run:
    """Two uniformly charged dielectric balls, force in millinewtons."""
    q1, q2, r = p["q1"], p["q2"], p["r"]

    def force(distance):  # nC, cm -> mN
        return K * abs(q1 * q2) * 1e-18 / (np.asarray(distance) / 100) ** 2 * 1000

    value = float(force(r))
    distances = np.linspace(5, 40, 200)
    left, right = -r / 2, r / 2
    # Cube root: even the weakest force stays visible, the strongest one fits.
    length = 7 * (value / 3.3) ** (1 / 3)
    outward = q1 * q2 > 0
    lines = [polyline((-27, -3), (27, -3), color=GREY)]
    lines += [polyline((x, -3), (x, -0.8), color=GREY) for x in (left, right)]
    if value:
        # Attracting forces are drawn one under the other: close balls leave no room between them.
        way, second = (1, -5) if outward else (-1, -7)
        lines += [arrow(left, -5, -way * length, 0, GREEN, 0.9), arrow(right, second, way * length, 0, GREEN, 0.9)]
    kind = ("Один из шариков не заряжен, сила Кулона равна нулю." if not value else
            "Одноимённые заряды отталкиваются." if outward else "Разноимённые заряды притягиваются.")
    return Run(
        STILL, {"F": value}, lines=lines,
        bodies=[Body(STILL + left, STILL, sign_color(q1), 30), Body(STILL + right, STILL, sign_color(q2), 30)],
        labels=[Label(name + (" +" if q > 0 else " −" if q < 0 else " 0"), x, 4, sign_color(q))
                for name, q, x in (("q₁", q1, left), ("q₂", q2, right))],
        curves=[Curve("сила F, мН", force(distances), x=distances)],
        curve_axis="расстояние между центрами, см", marker=r,
        note=f"{kind} Зелёные стрелки под шариками — действующие на них силы, они всегда "
             "равны по величине. Длина стрелок растёт с силой, но не пропорциональна ей.",
        view=((-27, 27), (-10, 10)),
    )


MATERIALS = (("Медь", 0.017), ("Алюминий", 0.028), ("Железо", 0.10), ("Константан", 0.50), ("Нихром", 1.1))


def meter(x: float, y: float, name: str, radius: float = 0.55) -> list:
    a = np.linspace(0, 2 * math.pi, 40)
    return [Line(x + radius * np.cos(a), y + radius * np.sin(a), WHITE)], Label(name, x, y)


def battery(x: float, y: float) -> list[Line]:
    """Cell in a horizontal wire, the positive (long) plate on the left."""
    return [polyline((x - 0.15, y - 0.6), (x - 0.15, y + 0.6), color=YELLOW, width=3),
            polyline((x + 0.15, y - 0.3), (x + 0.15, y + 0.3), color=BLUE, width=5)]


def wire_circuit(p) -> Run:
    """Current in a uniform wire; heating is ignored."""
    rho, length, area, voltage = p["rho"], p["l"], p["S"], p["U"]
    resistance = rho * length / area
    current = voltage / resistance
    t = np.linspace(0, 6, 240)
    voltages = np.linspace(0, 6, 50)
    ammeter, name_a = meter(-3.5, 0, "А")
    voltmeter, name_v = meter(0, 3.6, "В")
    turns = np.linspace(-1.6, 1.6, 400)
    count = 4 + round(length / 10)
    coil = Line(turns, 2 + 0.4 * np.sin(2 * math.pi * count * (turns + 1.6) / 3.2), YELLOW,
                1.5 + 5 * area)
    # Electrons leave the negative (right) plate of the cell.
    loop = [(0.15, -2), (3.5, -2), (3.5, 2), (-3.5, 2), (-3.5, -2), (-0.15, -2)]
    density = current / area
    return Run(
        t, {"I": current, "R": voltage / current if voltage else None},
        lines=[polyline((-0.15, -2), (-3.5, -2), (-3.5, -0.55)), polyline((-3.5, 0.55), (-3.5, 2), (-1.6, 2)),
               polyline((1.6, 2), (3.5, 2), (3.5, -2), (0.15, -2)),
               polyline((-2.3, 2), (-2.3, 3.6), (-0.55, 3.6), color=GREY),
               polyline((2.3, 2), (2.3, 3.6), (0.55, 3.6), color=GREY),
               coil, *battery(0, -2), *ammeter, *voltmeter],
        clouds=[flow(loop, 1.1 * math.sqrt(current), t)],
        labels=[name_a, name_v, Label("+", -0.6, -1.5, YELLOW), Label("−", 0.6, -1.5, BLUE),
                Label("моток проволоки", 0, 1.1, YELLOW)],
        curves=[Curve("ток I, А", voltages / resistance, x=voltages)],
        curve_axis="напряжение U, В", marker=voltage, playback=6,
        note="Синие точки — электроны, скорость их движения условна. " + (
            f"Плотность тока {density:.0f} А/мм²: настоящая проволока заметно нагрелась бы, "
            "и её сопротивление выросло бы." if density > 10 else "Нагрев проволоки не учитывается."),
        view=((-7.5, 7.5), (-3.2, 4.6)),
    )


def resistor(x: float, y: float) -> Line:
    return polyline((x - 0.8, y - 0.3), (x + 0.8, y - 0.3), (x + 0.8, y + 0.3), (x - 0.8, y + 0.3),
                    (x - 0.8, y - 0.3), color=YELLOW, width=3)


def two_resistors(p) -> Run:
    """Two resistors in series or in parallel across an ideal source."""
    r1, r2, voltage, series = p["R1"], p["R2"], p["U"], p["kind"] == 0

    def total(second):
        return r1 + second if series else r1 * second / (r1 + second)

    current = voltage / total(r2)
    if series:
        i1 = i2 = current
        u1, u2 = current * r1, current * r2
    else:
        u1 = u2 = voltage
        i1, i2 = voltage / r1, voltage / r2
    t = np.linspace(0, 6, 240)
    others = np.linspace(5, 100, 200)
    speed = 2.0  # scene units per second for one ampere
    if series:
        loop = [(0.15, -2), (4, -2), (4, 2), (-4, 2), (-4, -2), (-0.15, -2)]
        clouds = [flow(loop, speed * current, t)]
        lines = [polyline((0.15, -2), (4, -2), (4, 2), (2.6, 2)), polyline((1, 2), (-1, 2)),
                 polyline((-2.6, 2), (-4, 2), (-4, -2), (-0.15, -2)), resistor(-1.8, 2), resistor(1.8, 2)]
        labels = [Label("R₁", -1.8, 2.8, YELLOW), Label("R₂", 1.8, 2.8, YELLOW)]
    else:
        # The same spacing everywhere: at a node the speeds add up like the currents.
        clouds = [flow([(0.15, -2), (4, -2), (4, 1.5), (2.5, 1.5)], speed * current, t),
                  flow([(-2.5, 1.5), (-4, 1.5), (-4, -2), (-0.15, -2)], speed * current, t),
                  flow([(2.5, 1.5), (2.5, 2.7), (-2.5, 2.7), (-2.5, 1.5)], speed * i1, t),
                  flow([(2.5, 1.5), (2.5, 0.3), (-2.5, 0.3), (-2.5, 1.5)], speed * i2, t)]
        lines = [polyline((0.15, -2), (4, -2), (4, 1.5), (2.5, 1.5)),
                 polyline((-2.5, 1.5), (-4, 1.5), (-4, -2), (-0.15, -2)),
                 *(polyline((side * 2.5, 1.5), (side * 2.5, y), (side * 0.8, y)) for side in (1, -1)
                   for y in (2.7, 0.3)), resistor(0, 2.7), resistor(0, 0.3)]
        labels = [Label("R₁", 0, 3.5, YELLOW), Label("R₂", 0, -0.5, YELLOW)]
    return Run(
        t, {"I": current, "I1": i1, "I2": i2, "U1": u1, "U2": u2},
        lines=lines + battery(0, -2), clouds=clouds,
        labels=[*labels, Label("+", -0.6, -1.5, YELLOW), Label("−", 0.6, -1.5, BLUE)],
        curves=[Curve("общий ток, А", voltage / total(others), x=others),
                Curve("ток через R₁, А", voltage / total(others) if series else np.full(200, i1), GREEN, others)],
        curve_axis="сопротивление R₂, Ом", marker=r2, playback=6,
        note=("Через оба резистора идёт один и тот же ток." if series else
              "В узле ток делится: чем меньше сопротивление ветви, тем быстрее в ней движутся точки.")
        + " Синие точки — электроны, скорость их движения условна, но пропорциональна току.",
        view=((-7.5, 7.5), (-3, 4.2)),
    )


WIRE = 0.3  # radius of the wire, cm


def wire_field(current: float, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Field of a long thick wire at the origin, current towards the reader: A, cm -> µT."""
    square = np.maximum(np.asarray(x) ** 2 + np.asarray(y) ** 2, WIRE**2)
    # Inside the wire the enclosed current grows as r², hence the same formula with r = WIRE.
    scale = MU0 * current / (2 * math.pi) * 1e8 / square
    return -scale * np.asarray(y), scale * np.asarray(x)


def straight_wires(p) -> Run:
    """Two long wires perpendicular to the screen and a probe on the line joining them."""
    i1, i2, d, r = p["I1"], p["I2"], p["d"], p["r"]

    def field(x, y):
        a, b = wire_field(i1, x, y), wire_field(i2, np.asarray(x) - d, y)
        return a[0] + b[0], a[1] + b[1]

    x, y = np.linspace(-20, 30, 151), np.linspace(-15, 15, 91)
    gx, gy = np.meshgrid(x, y)
    bx, by = field(gx, gy)
    potential = sum(-0.5 * i * np.log(np.maximum((gx - c) ** 2 + gy**2, WIRE**2)) for i, c in ((i1, 0), (i2, d)))
    lines = []
    strongest = max(abs(i1), abs(i2))
    if strongest:
        step = 0.35 * strongest
        edge = np.floor(potential.min() / step) * step
        lines.append(Line(*contours(potential, x, y, np.arange(edge + step / 2, potential.max(), step)),
                          LINE_COLOR, 1.5))
    marks_x = np.array([0.0, 0, 0, 0, d, d, d, d])
    marks_y = np.array([4.0, 9, -4, -9, 4, 9, -4, -9])
    mx, my = field(marks_x, marks_y)
    size = np.hypot(mx, my)
    keep = size > 0.05
    if keep.any():
        lines.append(tips(marks_x[keep] + 0.5 * mx[keep] / size[keep], marks_y[keep] + 0.5 * my[keep] / size[keep],
                          mx[keep] / size[keep], my[keep] / size[keep], 1.0, WHITE))
    probe = float(field(r, 0.0)[1])
    if abs(probe) > 1e-9:
        lines.append(arrow(r, 0, 0, math.copysign(4, probe), GREEN, 1.1))
    axis = np.linspace(0.5, 30, 600)
    along = np.abs(field(axis, 0 * axis)[1])
    return Run(
        STILL, {"B": abs(probe)}, lines=lines,
        bodies=[*(Body(STILL + c, STILL, sign_color(i), 18) for i, c in ((i1, 0), (i2, d))), Body(STILL + r, STILL, GREEN, 12)],
        heatmaps=[Heatmap(np.log10(np.maximum(np.hypot(bx, by), 1)), (-20, 30), (-15, 15), (0.3, 3.2))],
        curves=[Curve("поле на прямой между проводами и за ней, мкТл", along, x=axis)],
        curve_axis="расстояние от первого провода, см", marker=r,
        note="Яркость фона — величина поля, шкала логарифмическая. Длина зелёной стрелки поле не показывает. "
             "Поле Земли (около 50 мкТл) вычтено.",
        view=((-20, 30), (-15, 15)),
    )


COIL = 0.03  # radius of the coil, m


def falling_magnet(p) -> Run:
    """Small magnet (a dipole on the axis) passing through a short coil at constant speed."""
    v, turns, moment = p["v"], p["N"], p["m"] * p["pole"]
    reach = 0.15
    t = np.linspace(0, 2 * reach / v, 500)
    z = -reach + v * t
    flux = MU0 * moment * COIL**2 / 2 / (COIL**2 + z**2) ** 1.5
    emf = 1.5 * turns * MU0 * moment * COIL**2 * z * v / (COIL**2 + z**2) ** 2.5
    peak = turns * MU0 * abs(moment) * v / COIL**2 * 0.75 * 0.8**2.5
    x = 100 * z  # scene in centimetres
    lines = []
    for reach_line in (4, 8, 16):
        a = np.linspace(0.25, math.pi - 0.25, 60)
        for side in (1, -1):
            r = reach_line * np.sin(a) ** 2
            lines.append(Line(x[:, None] + r * np.cos(a), np.tile(side * r * np.sin(a), (len(t), 1)), GREY, 1))
    angle = np.linspace(0, 2 * math.pi, 60)
    lines += [Line(shift + 0.9 * np.cos(angle), 3 * np.sin(angle), YELLOW, 3) for shift in (-0.5, 0, 0.5)]
    for ahead in (1, -1):
        north = ahead * p["pole"] > 0
        block_x = ahead * np.array([0, 1.6, 1.6, 0, 0])
        block_y = 0.6 * np.array([-1, -1, 1, 1, -1])
        lines.append(Line(x[:, None] + block_x, np.tile(block_y, (len(t), 1)), BLUE if north else RED, 5))
    # Pointer instrument above the coil; the needle turns in proportion to the EMF.
    turn = 1.1 * emf / 300
    turn = 1.1 * np.tanh(turn / 1.1)
    arc = np.linspace(-1.2, 1.2, 40)
    pivot = 6.2
    lines += [Line(4.2 * np.sin(arc), pivot + 4.2 * np.cos(arc), WHITE),
              polyline((-0.6, 2.9), (-0.6, pivot), (0.6, pivot), (0.6, 2.9), color=GREY),
              Line(np.column_stack([0 * t, 3.9 * np.sin(turn)]),
                   np.column_stack([0 * t + pivot, pivot + 3.9 * np.cos(turn)]), GREEN, 4)]
    return Run(
        t, {"E": 1000 * peak, "flux": 1e6 * float(np.abs(MU0 * moment / (2 * COIL)))}, lines=lines,
        labels=[Label("0", 0, 11, WHITE), Label("+", 5, 8.5, WHITE), Label("−", -5, 8.5, WHITE)],
        curves=[Curve("поток, условный масштаб", 1000 * peak * flux / np.abs(flux).max(), GREY),
                Curve("ЭДС катушки, мВ", 1000 * emf, YELLOW)],
        note="Синяя половина магнита — северный полюс, красная — южный. Магнит движется слева направо, "
             "поток считается положительным, если линии поля направлены вправо.",
        view=((-17, 17), (-5, 12)), playback=float(np.clip(3 / v, 2, 10)),
    )


BALL = 1.0  # radius of the charged balls, cm
HALF = 10.0  # half of the distance between them, cm


def ball_field(q: float, x, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly charged thin shell: nC, cm -> V, V/m, V/m."""
    r = np.hypot(x, y)
    potential = K * q * 1e-9 / (np.maximum(r, BALL) / 100)
    field = np.where(r >= BALL, K * q * 1e-9 / (np.maximum(r, BALL) / 100) ** 2, 0)
    safe = np.maximum(r, 1e-9)
    return potential, field * x / safe, field * y / safe


def point_charges(p) -> Run:
    """Potential map, equipotentials and field lines of two charged balls."""
    q1, q2, px, py = p["q1"], p["q2"], p["x"], p["y"]

    def total(x, y):
        return [a + b for a, b in zip(ball_field(q1, x + HALF, y), ball_field(q2, x - HALF, y))]

    x, y = np.linspace(-30, 30, 151), np.linspace(-18, 18, 91)
    gx, gy = np.meshgrid(x, y)
    potential = total(gx, gy)[0]
    ladder = np.array([50, 100, 200, 400, 800, 1600, 3200, 6400.0])
    lines = [Line(*contours(potential, x, y, [*-ladder, 0, *ladder] if q1 * q2 < 0 else [*-ladder, *ladder]),
                  VIOLET, 1.3, dash=False)]
    # Opposite charges: every line of the weaker one ends on the stronger one.
    sources = [(q, c) for q, c in ((q1, -HALF), (q2, HALF)) if q]
    if q1 * q2 < 0:
        sources = [max(sources, key=lambda s: abs(s[0]))]
    for q, centre in sources:
        count = 2 * round(abs(q)) + 6
        angles = (np.arange(count) + 0.5) * 2 * math.pi / count
        start = np.array([centre + 1.05 * BALL * np.cos(angles), 1.05 * BALL * np.sin(angles)])
        way = math.copysign(1, q)

        def direction(state):
            _, ex, ey = total(state[0], state[1])
            return way * np.array([ex, ey]) / np.maximum(np.hypot(ex, ey), 1e-9)

        track = integrate(direction, start, np.linspace(0, 90, 226))
        dead = ((np.hypot(np.abs(track[:, 0]) - HALF, track[:, 1]) < BALL)
                | (np.abs(track[:, 0]) > 30) | (np.abs(track[:, 1]) > 18))
        dead = np.maximum.accumulate(dead, axis=0)
        track = np.where(dead[:, None], np.nan, track)
        separated = np.concatenate([track, np.full((1, 2, count), np.nan)])
        lines.append(Line(separated[:, 0].T.ravel(), separated[:, 1].T.ravel(), LINE_COLOR, 1.5))
        at = track[14]  # about 5 cm along the line
        at = at[:, np.isfinite(at[0])]
        if at.shape[1]:
            _, ex, ey = total(at[0], at[1])
            size = np.maximum(np.hypot(ex, ey), 1e-9)
            lines.append(tips(at[0], at[1], ex / size, ey / size, 1.1, WHITE))
    value, ex, ey = (float(v) for v in total(np.float64(px), np.float64(py)))
    size = math.hypot(ex, ey)
    if size > 1e-6:
        lines.append(arrow(px, py, 5 * ex / size, 5 * ey / size, GREEN, 1.2))
    along = np.linspace(-30, 30, 401)
    return Run(
        STILL, {"r1": math.hypot(px + HALF, py), "r2": math.hypot(px - HALF, py), "phi": value, "E": size},
        lines=lines,
        bodies=[Body(STILL - HALF, STILL, sign_color(q1), 24), Body(STILL + HALF, STILL, sign_color(q2), 24),
                Body(STILL + px, STILL + py, GREEN, 12)],
        heatmaps=[Heatmap(np.tanh(potential / 1500), (-30, 30), (-18, 18), (-1.0, 1.0))],
        labels=[Label("q₁", -HALF, 2.4), Label("q₂", HALF, 2.4)],
        curves=[Curve("потенциал вдоль горизонтали через точку, В", total(along, np.full(401, float(py)))[0],
                      x=along)],
        curve_axis="x, см", marker=px,
        note="Зелёная стрелка показывает только направление напряжённости. Внутри шариков поле равно нулю.",
        view=((-30, 30), (-18, 18)),
    )


SHAPES = (("Сфера", 0.0), ("Куб", 1.0))


def solid_angle(shape: float, size, x):
    """Solid angle of a sphere (radius) or a cube (half-edge) seen from outside, on the axis."""
    if shape == 0:
        return 2 * math.pi * (1 - np.sqrt(np.maximum(0, 1 - (size / x) ** 2)))
    gap = x - size
    return 4 * np.arctan2(size**2, gap * np.sqrt(2 * size**2 + gap**2))


def flux_parts(shape: float, charge: float, size: float, x):
    """Flux leaving and entering a closed convex surface, V·m; nC, cm, exact."""
    x = np.asarray(x, float)
    whole = charge * 1e-9 / EPS0
    outside = x > size
    part = abs(whole) * solid_angle(shape, size, np.where(outside, x, 2 * size)) / (4 * math.pi)
    return (np.where(outside, part, max(whole, 0)), np.where(outside, -part, min(whole, 0)))


def gauss_flux(p) -> Run:
    """Flux of a point charge through a sphere or a cube."""
    q, size, x, shape = p["q"], p["R"], p["x"], p["shape"]
    on_surface = x == size
    out, into = (float(v) for v in flux_parts(shape, q, size, x))
    angles = (np.arange(24) + 0.5) * 2 * math.pi / 24
    ux, uy = np.cos(angles), np.sin(angles)
    far = 60.0
    way = math.copysign(1, q)
    lines, clouds = [], []
    if q:
        lines.append(Line(np.column_stack([np.full(24, x), x + far * ux, np.full(24, np.nan)]).ravel(),
                          np.column_stack([0 * uy, far * uy, np.full(24, np.nan)]).ravel(), LINE_COLOR, 1.3))
        lines.append(tips(x + 5.5 * ux, 5.5 * uy, way * ux, way * uy, 0.9))
        # Distances along the ray to the two intersections with the outline.
        if shape == 0:
            root = (x * ux) ** 2 - x**2 + size**2
            hit = root > 0
            root = np.sqrt(np.maximum(root, 0))
            near, last = -x * ux - root, -x * ux + root
        else:
            sides = [np.sort(np.stack([(-size - c) / u, (size - c) / u]), axis=0) for c, u in ((x, ux), (0, uy))]
            near, last = np.maximum(sides[0][0], sides[1][0]), np.minimum(sides[0][1], sides[1][1])
            hit = near < last
        for distance, sense in ((near, -way), (last, way)):
            ok = hit & (distance > 1e-9)
            if ok.any() and not on_surface:
                clouds.append(Cloud(x + (distance * ux)[ok], (distance * uy)[ok], YELLOW if sense > 0 else BLUE, 11))
    if shape == 0:
        a = np.linspace(0, 2 * math.pi, 120)
        lines.append(Line(size * np.cos(a), size * np.sin(a), GREEN, 3))
    else:
        lines.append(polyline(*((size * a, size * b) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))),
                              color=GREEN, width=3))
    places = np.linspace(0.05, 29.95, 300)
    outs, ins = flux_parts(shape, q, size, places)
    note = ("Заряд попал точно на поверхность: поток для точечного заряда здесь не определён. Сдвиньте его."
            if on_surface else "Заряд внутри: все линии пересекают поверхность в одну сторону." if x < size
            else "Заряд снаружи: каждая линия, вошедшая внутрь, выходит обратно.")
    return Run(
        STILL, {"out": None if on_surface else out, "in": None if on_surface else into,
                "flux": None if on_surface else out + into},
        lines=lines, clouds=clouds, bodies=[Body(STILL + x, STILL, sign_color(q), 20)],
        labels=[Label("поверхность", 0, -size - 1.3, GREEN)],
        curves=[Curve("полный поток, В·м", outs + ins, GREEN, places),
                Curve("вышедший поток, В·м", outs, YELLOW, places),
                Curve("вошедший поток, В·м", ins, BLUE, places)],
        curve_axis="расстояние от заряда до центра поверхности, см", marker=x,
        note=f"{note} Показано сечение через центр.",
        view=((-24, 36), (-18, 18)),
    )


EXPERIMENTS = (
    Experiment(
        "electro.coulomb", "Установить, как сила взаимодействия зарядов зависит от расстояния и величины зарядов.",
        ("Оставьте заряды 20 и 20 нКл. Запишите в журнал силу F при расстоянии между центрами 5, 8, 10, 15, 20 "
         "и 30 см.",
         "Постройте график: по вертикали F, по горизонтали r с преобразованием 1/x². Прямая через начало "
         "координат подтверждает закон обратных квадратов.",
         "Установите расстояние 10 см и заряды 10 и 10 нКл. Увеличьте первый заряд до 20 нКл, затем и второй до "
         "20 нКл. Во сколько раз каждый раз меняется сила?",
         "Установите заряд второго шарика −20 нКл и проследите, куда повернулись стрелки. Изменилась ли "
         "величина силы?"),
        (Quantity("q1", "q₁", "нКл"), Quantity("q2", "q₂", "нКл"), Quantity("r", "r", "см"),
         Quantity("F", "F", "мН", 0.02)),
        "Во сколько раз уменьшится сила, если расстояние увеличить втрое? Подтверждают ли это измерения?",
        (("r", "1/x²"), ("F", "x")),
        (Parameter("q1", "Заряд первого шарика", "нКл", -30, 30, 20, 5),
         Parameter("q2", "Заряд второго шарика", "нКл", -30, 30, 20, 5),
         Parameter("r", "Расстояние между центрами", "см", 5, 40, 15, 1)),
        coulomb, axis_labels=("см", ""),
        scene="Два заряженных шарика стоят на серых подставках. Цвет показывает знак заряда: жёлтый — плюс, "
              "голубой — минус, серый — заряда нет; он подписан и над шариком. Зелёные стрелки внизу — силы, "
              "действующие на шарики. На нижнем графике голубая кривая — сила при любом расстоянии для выбранных "
              "зарядов, белая черта — ваше расстояние между центрами.",
        idea="Кулон обнаружил, что сила пропорциональна произведению зарядов и обратно пропорциональна квадрату "
             "расстояния. На обычном графике силы от r видна кривая, и по ней трудно узнать закон. Но если по "
             "горизонтали отложить 1/r², точки лягут на прямую через начало координат. Её наклон равен k·q₁·q₂.",
        explanation="Для зарядов 20 и 20 нКл сила падает от 1,44 мН при 5 см до 0,36 мН при 10 см и 0,04 мН при "
                    "30 см. Наклон прямой около 36 мН·см². Расстояние втрое больше — сила в 3² = 9 раз меньше: "
                    "0,36 и 0,04 мН.\n\n"
                    "Если увеличить вдвое один заряд, сила растёт вдвое, если оба — вчетверо. Силы на двух "
                    "шариках всегда равны по величине, даже когда заряды разные: это частая ошибка — рисовать у "
                    "большего заряда большую силу.\n\n"
                    "Расстояние берут между центрами. Формула точна для точечных зарядов и для равномерно "
                    "заряженных шаров.",
    ),
    Experiment(
        "electro.ohm", "Проверить закон Ома и найти удельное сопротивление проволоки.",
        ("Оставьте нихром, 20 м и 0,5 мм². Запишите в журнал ток при напряжении 1, 2, 3, 4, 5 и 6 В.",
         "Постройте график: по вертикали I, по горизонтали U. Наклон прямой равен 1/R.",
         "Верните 3 В. Сравните сопротивление R при длине 20, 40 и 100 м; затем верните 20 м и сравните сечения "
         "0,1; 0,25 и 0,5 мм².",
         "Вычислите удельное сопротивление ρ = R·S/l для одной из записей и сравните с таблицей из урока.",
         "Выберите медь при тех же размерах. Почему провода делают из неё, а нагреватели — из нихрома?"),
        (Quantity("l", "l", "м"), Quantity("S", "S", "мм²"), Quantity("U", "U", "В"),
         Quantity("I", "I", "А", 0.01), Quantity("R", "R", "Ом", 0.015)),
        "Как сопротивление зависит от длины и сечения? Какое удельное сопротивление получилось?",
        (("U", "x"), ("I", "x")),
        (Parameter("rho", "Материал", "", 0, 1, 1.1, 0.1, MATERIALS),
         Parameter("l", "Длина проволоки", "м", 20, 100, 20, 5),
         Parameter("S", "Площадь сечения", "мм²", 0.1, 0.5, 0.5, 0.05),
         Parameter("U", "Напряжение", "В", 0, 6, 3, 0.5)),
        wire_circuit, axis_labels=("", ""),
        scene="Электрическая цепь: внизу источник (длинная жёлтая черта — плюс, короткая голубая — минус), "
              "вверху жёлтый моток исследуемой проволоки. Кружок «А» — амперметр, «В» — вольтметр. Чем длиннее "
              "проволока, тем больше витков, чем больше сечение, тем толще линия. Голубые точки — электроны. "
              "Нижний график — ток при любом напряжении для этой проволоки, белая черта — выбранное напряжение.",
        idea="По закону Ома ток пропорционален напряжению: I = U/R. Поэтому график I от U — прямая через нуль, а "
             "её наклон равен 1/R: чем больше сопротивление, тем положе прямая. Само сопротивление зависит от "
             "проволоки: R = ρ·l/S. Измерив R, длину l и сечение S, можно найти удельное сопротивление ρ — "
             "свойство материала.",
        explanation="Для 20 м нихрома сечением 0,5 мм² наклон около 0,0227 А/В, R = 44 Ом и ρ = 44·0,5/20 = 1,1 "
                    "Ом·мм²/м. Проволока впятеро длиннее имеет впятеро большее сопротивление (220 Ом), проволока "
                    "впятеро меньшего сечения — тоже 220 Ом.\n\n"
                    "У такой же медной проволоки R всего 0,68 Ом. Поэтому провода делают из меди: они почти не "
                    "греются. Нихром сильно сопротивляется току и подходит для нагревателей.\n\n"
                    "Типичная ошибка — думать, что сопротивление зависит от напряжения. В модели оно постоянно; "
                    "настоящая проволока при большом токе нагревается, и её сопротивление растёт.",
    ),
    Experiment(
        "electro.circuits", "Сравнить токи и напряжения при последовательном и параллельном соединении.",
        ("Оставьте последовательное соединение, R₁ = 20 Ом, R₂ = 40 Ом, 12 В. Нажмите «Запустить», сравните "
         "токи I₁, I₂ и напряжения U₁, U₂.",
         "Запишите в журнал результаты при R₂ = 10, 20, 40, 60, 80 и 100 Ом.",
         "Постройте график: по вертикали I с преобразованием 1/x, по горизонтали R₂. Разделите сдвиг на наклон "
         "— должно получиться R₁.",
         "Удалите строки журнала, выберите параллельное соединение и запишите токи при R₂ = 10, 20, 40, 60 и "
         "100 Ом.",
         "Проверьте, что I₁ + I₂ = I. Для каждой строки вычислите общее сопротивление U/I и сравните его с "
         "меньшим из двух."),
        (Quantity("R1", "R₁", "Ом"), Quantity("R2", "R₂", "Ом"), Quantity("U", "U", "В"),
         Quantity("I", "I", "А", 0.01), Quantity("I1", "I₁", "А", 0.01), Quantity("I2", "I₂", "А", 0.01),
         Quantity("U1", "U₁", "В", 0.01), Quantity("U2", "U₂", "В", 0.01)),
        "Какая величина одинакова для обоих резисторов при каждом соединении? Как меняется общий ток, если добавить резистор?",
        (("R2", "x"), ("I", "1/x")),
        (Parameter("kind", "Соединение", "", 0, 1, 0, 1, (("Последовательное", 0.0), ("Параллельное", 1.0))),
         Parameter("R1", "Сопротивление R₁", "Ом", 5, 100, 20, 5),
         Parameter("R2", "Сопротивление R₂", "Ом", 5, 100, 40, 5),
         Parameter("U", "Напряжение источника", "В", 1, 12, 12, 1)),
        two_resistors, axis_labels=("", ""),
        scene="Внизу источник (длинная жёлтая черта — плюс, короткая голубая — минус), вверху два жёлтых "
              "прямоугольника — резисторы R₁ и R₂, соединённые друг за другом или рядом. Голубые точки — "
              "электроны, их скорость пропорциональна току. На нижнем графике голубая линия — общий ток при "
              "разных R₂, зелёная — ток через R₁; при последовательном соединении они совпадают. Белая черта — "
              "выбранное R₂.",
        idea="При последовательном соединении ток один, а сопротивления складываются: I = U/(R₁ + R₂). Тогда 1/I "
             "= R₁/U + R₂/U — на графике 1/I от R₂ получается прямая. Её наклон равен 1/U, а сдвиг — R₁/U. "
             "Значит, сдвиг, делённый на наклон, даёт R₁. При параллельном соединении одинаково напряжение, а "
             "складываются токи.",
        explanation="При R₁ = 20 Ом и 12 В наклон около 0,083, сдвиг около 1,67; их отношение — 20 Ом. При R₂ = "
                    "40 Ом ток 0,2 А в обоих резисторах, а напряжения 4 и 8 В дают в сумме 12 В.\n\n"
                    "При параллельном соединении и том же R₂ на обоих по 12 В, токи 0,6 и 0,3 А, общий 0,9 А. "
                    "Общее сопротивление 12/0,9 = 13,3 Ом — меньше меньшего из двух: для тока открылся ещё один "
                    "путь. Поэтому второй резистор последовательно уменьшает ток, а параллельно — увеличивает.\n\n"
                    "Типичная ошибка — считать, что первый резистор «расходует» ток и второму достаётся меньше.",
    ),
    Experiment(
        "electro.magnetic-field", "Измерить магнитное поле прямого провода и увидеть сложение полей двух проводов.",
        ("Оставьте токи 10 и 0 А. Запишите в журнал поле B при расстоянии датчика от первого провода 2, 3, 5, "
         "8, 10 и 15 см.",
         "Постройте график: по вертикали B, по горизонтали r с преобразованием 1/x. Проходит ли прямая через "
         "нуль?",
         "Верните датчик на 5 см. Сравните поле при токе в первом проводе 5, 10 и 20 А.",
         "Верните 10 А, во втором проводе тоже установите 10 А. Расстояние между проводами 10 см, датчик на 5 "
         "см — ровно посередине. Чему равно поле?",
         "Установите во втором проводе −10 А и сравните картину линий и показание датчика."),
        (Quantity("I1", "I₁", "А"), Quantity("I2", "I₂", "А"), Quantity("d", "d", "см"),
         Quantity("r", "r", "см"), Quantity("B", "B", "мкТл", 0.02)),
        "Как поле зависит от расстояния и от тока? При каких направлениях токов поле между проводами исчезает?",
        (("r", "1/x"), ("B", "x")),
        (Parameter("I1", "Ток в первом проводе", "А", -20, 20, 10, 1),
         Parameter("I2", "Ток во втором проводе", "А", -20, 20, 0, 1),
         Parameter("d", "Расстояние между проводами", "см", 4, 20, 10, 1),
         Parameter("r", "Датчик: расстояние от первого провода", "см", 1, 25, 5, 0.5)),
        straight_wires, axis_labels=("x, см", "y, см"),
        scene="Два провода видны в разрезе: жёлтый кружок — ток к нам, голубой — от нас, серый — тока нет. "
              "Светлые кольца — магнитные линии, белые уголки — их направление. Чем светлее фон, тем сильнее "
              "поле. Зелёная точка — датчик, зелёная стрелка — направление поля в ней: туда повернётся северный "
              "конец стрелки компаса. Нижний график — поле на прямой через оба провода, белая черта — место "
              "датчика.",
        idea="Ток создаёт вокруг провода магнитное поле, линии которого — кольца. Чем дальше от провода, тем "
             "поле слабее. Если оно обратно пропорционально расстоянию, график B от 1/r будет прямой через нуль, "
             "а наклон будет расти вместе с током. От двух проводов поля складываются с учётом направления: они "
             "могут усилить или погасить друг друга.",
        explanation="При токе 10 А поле 100 мкТл на расстоянии 2 см, 40 мкТл на 5 см и 20 мкТл на 10 см: вдвое "
                    "дальше — вдвое слабее. Наклон прямой 200 мкТл·см. При 20 А поле вдвое больше, чем при 10 А.\n\n"
                    "Когда одинаковые токи текут в одну сторону, посередине между проводами поле равно нулю: "
                    "левый провод создаёт поле вверх, правый — вниз. При противоположных токах поля "
                    "складываются, и вместо 40 получается 80 мкТл.\n\n"
                    "Типичная ошибка — думать, что линии выходят из провода. Они замкнуты вокруг него. Поле "
                    "Земли, около 50 мкТл, в модели не учтено.",
    ),
    Experiment(
        "electro.induction", "Выяснить, от чего зависит ЭДС индукции в катушке, сквозь которую пролетает магнит.",
        ("Оставьте 1 м/с и 200 витков, нажмите «Запустить». Сравните серую и жёлтую кривые: когда ЭДС равна "
         "нулю?",
         "Запишите в журнал наибольшую ЭДС при скорости магнита 0,2; 0,5; 0,8; 1,2; 1,6 и 2 м/с.",
         "Постройте график: по вертикали «ЭДС наибольшая», по горизонтали v.",
         "Верните 1 м/с и сравните ЭДС при 100, 200 и 400 витках.",
         "Выберите впереди южный полюс и снова запустите опыт. Как изменился порядок отклонений стрелки?"),
        (Quantity("v", "v", "м/с"), Quantity("N", "N"), Quantity("m", "m магнита", "А·м²"),
         Quantity("flux", "Φ наибольший", "мкВб", 0.02), Quantity("E", "ЭДС наибольшая", "мВ", 0.02)),
        "Почему ЭДС равна нулю, когда магнит находится в середине катушки и поток наибольший?",
        (("v", "x"), ("E", "x")),
        (Parameter("v", "Скорость магнита", "м/с", 0.2, 2, 1, 0.1),
         Parameter("N", "Число витков", "", 50, 500, 200, 50),
         Parameter("m", "Магнитный момент (сила магнита)", "А·м²", 0.2, 1, 0.5, 0.1),
         Parameter("pole", "Впереди", "", -1, 1, 1, 2, (("Северный полюс", 1.0), ("Южный полюс", -1.0)))),
        falling_magnet, axis_labels=("x, см", ""),
        scene="Магнит летит слева направо сквозь жёлтую катушку: голубая половина — северный полюс, красная — "
              "южный, серые линии — его поле. Над катушкой прибор: зелёная стрелка отклоняется тем сильнее, чем "
              "больше ЭДС. На нижнем графике серая кривая — магнитный поток через катушку в условном масштабе, "
              "жёлтая — ЭДС в милливольтах. Белая черта — текущий момент.",
        idea="ЭДС появляется, только когда магнитный поток через катушку меняется, и она тем больше, чем быстрее "
             "он меняется. Если магнит летит вдвое быстрее, поток проходит те же значения за вдвое меньшее "
             "время. Поэтому наибольшая ЭДС пропорциональна скорости, и график ЭДС от v — прямая через нуль. "
             "Каждый виток даёт свою долю, поэтому ЭДС растёт и с числом витков.",
        explanation="При 200 витках наклон около 60 мВ на 1 м/с: 12 мВ при 0,2 м/с и 120 мВ при 2 м/с. Вдвое "
                    "больше витков — вдвое больше ЭДС.\n\n"
                    "Когда магнит в середине катушки, поток наибольший, но в этот миг он уже не растёт и ещё не "
                    "убывает: скорость его изменения равна нулю, и ЭДС тоже. До середины и после неё знаки ЭДС "
                    "противоположны. Если перевернуть магнит, оба знака меняются.\n\n"
                    "Главная ошибка — считать, что ЭДС велика там, где велик поток. Важно изменение: неподвижный "
                    "магнит в катушке не даёт ничего. Модель считает скорость магнита постоянной.",
    ),
    Experiment(
        "electro.field-potential", "Измерить потенциал и напряжённость поля одного и двух зарядов.",
        ("Установите q₁ = 5 нКл, q₂ = 0 и y = 0. Запишите потенциал при x датчика −5, −2, 0, 5, 10 и 20 см.",
         "Постройте график: по вертикали φ, по горизонтали r₁ с преобразованием 1/x. Наклон равен kq₁.",
         "Установите q₂ = −5 нКл и x = 0. Меняйте y от 0 до 15 см. Чему равен потенциал и равна ли нулю "
         "напряжённость?",
         "Верните y = 0, установите q₂ = 5 нКл и запишите φ и E точно посередине.",
         "Верните q₂ = −5 нКл. Запишите φ при x = −1 и x = 1 см и сравните |Δφ/Δx| с E при x = 0. Не забудьте "
         "перевести сантиметры в метры."),
        (Quantity("q1", "q₁", "нКл"), Quantity("q2", "q₂", "нКл"), Quantity("x", "x", "см"),
         Quantity("r1", "r₁", "см"), Quantity("r2", "r₂", "см"), Quantity("phi", "φ", "В", 0.005),
         Quantity("E", "E", "В/м", 0.01)),
        "Может ли напряжённость быть нулевой там, где потенциал не равен нулю, и наоборот?",
        (("r1", "1/x"), ("phi", "x")),
        (Parameter("q1", "Заряд q₁", "нКл", -10, 10, 5, 1),
         Parameter("q2", "Заряд q₂", "нКл", -10, 10, -5, 1),
         Parameter("x", "Датчик, координата x", "см", -25, 25, 5, 1),
         Parameter("y", "Датчик, координата y", "см", 0, 15, 8, 1)),
        point_charges, axis_labels=("x, см", "y, см"),
        scene="Два заряженных шарика q₁ (слева) и q₂ (справа). Жёлтые области — положительный потенциал, голубые "
              "— отрицательный. Фиолетовые линии — эквипотенциали, серые — линии напряжённости, белые уголки — "
              "их направление. Зелёная точка — датчик, стрелка — направление напряжённости; её длина не "
              "показывает величину. Нижний график — потенциал вдоль горизонтали через датчик, белая черта — его "
              "координата x.",
        idea="Потенциал точечного заряда φ = kq/r, поэтому график φ от 1/r₁ — прямая через нуль с наклоном kq₁. "
             "Потенциалы разных зарядов складываются как числа, а напряжённости — как векторы, поэтому нули у "
             "них бывают в разных местах. Напряжённость показывает, как быстро потенциал меняется с расстоянием: "
             "E примерно равна |Δφ/Δx|.",
        explanation="Для q₁ = 5 нКл наклон около 4495 В·см, то есть 45 В·м = kq₁. На расстоянии 5 см φ = 899 В, "
                    "на 10 см — 450 В.\n\n"
                    "Посередине между разноимёнными зарядами φ = 0, но E = 8990 В/м: поля обоих направлены в "
                    "одну сторону. Между одноимёнными наоборот: φ = 899 В, а E = 0. Значит, нуль одной величины "
                    "ничего не говорит о другой.\n\n"
                    "При x = −1 и 1 см потенциалы 91 и −91 В, отношение 182 В / 2 см = 9080 В/м — отличие от E "
                    "около 1 %, потому что поле между точками немного меняется.\n\n"
                    "Внутри шариков поле равно нулю, а потенциал постоянен.",
    ),
    Experiment(
        "electro.gauss", "Проверить теорему Гаусса для заряда внутри и снаружи замкнутой поверхности.",
        ("Оставьте сферу радиусом 10 см и расстояние от заряда до центра 4 см. Запишите полный поток при заряде "
         "−10, −5, 2, 5 и 10 нКл.",
         "Постройте график: по вертикали «Φ полный», по горизонтали q. Наклон равен 1/ε₀ (заряд в нанокулонах).",
         "Верните 5 нКл. Меняйте расстояние от заряда до центра от 0 до 9 см, затем радиус сферы от 5 до 14 см. "
         "Меняется ли поток?",
         "Установите 4 см и 10 см и замените сферу кубом. Изменился ли поток?",
         "Верните сферу и вынесите заряд наружу: расстояние 15 см. Сравните вошедший и вышедший потоки."),
        (Quantity("q", "q", "нКл"), Quantity("R", "R", "см"), Quantity("x", "x", "см"),
         Quantity("out", "Φ вышел", "В·м", 0.01), Quantity("in", "Φ вошёл", "В·м", 0.01),
         Quantity("flux", "Φ полный", "В·м", 0.01)),
        "От чего зависит поток через замкнутую поверхность? Каким получилось ε₀?",
        (("q", "x"), ("flux", "x")),
        (Parameter("q", "Заряд", "нКл", -10, 10, 5, 1),
         Parameter("x", "Расстояние от заряда до центра", "см", 0, 30, 4, 1),
         Parameter("R", "Радиус сферы или половина ребра куба", "см", 5, 14, 10, 1),
         Parameter("shape", "Поверхность", "", 0, 1, 0, 1, SHAPES)),
        gauss_flux, axis_labels=("x, см", "y, см"),
        scene="Кружок, из которого выходят лучи, — заряд: жёлтый, если он положительный, голубой, если "
              "отрицательный. Серые лучи — линии напряжённости. Зелёный контур — разрез замкнутой поверхности, "
              "сферы или куба. Жёлтые точки — места, где линии выходят наружу, голубые — где входят. На нижнем "
              "графике поток при разных положениях заряда: полный (зелёная линия), вышедший (жёлтая) и вошедший "
              "(голубая); белая черта — ваше положение.",
        idea="Поток показывает, сколько линий напряжённости проходит через поверхность наружу за вычетом "
             "вошедших. Теорема Гаусса утверждает, что полный поток равен q/ε₀, где q — заряд внутри, и не "
             "зависит ни от формы, ни от размера, ни от места заряда. Поэтому график потока от заряда — прямая "
             "через нуль, а её наклон 1/ε₀ даёт электрическую постоянную.",
        explanation="Наклон около 113 В·м на 1 нКл, то есть 1,13·10¹¹ В·м/Кл, и ε₀ = 1/(1,13·10¹¹) ≈ 8,85·10⁻¹² "
                    "Ф/м. Заряд 5 нКл создаёт поток 565 В·м через любую сферу или куб, внутри которых он "
                    "находится.\n\n"
                    "Снаружи, при x = 15 см, через сферу радиусом 10 см выходит 72 и входит −72 В·м — в сумме "
                    "нуль: каждая вошедшая линия выходит.\n\n"
                    "Типичная ошибка — решить, что при нулевом потоке нет и поля. Поле на поверхности есть, "
                    "просто вклады разных участков гасят друг друга. Если точечный заряд лежит ровно на "
                    "поверхности, поток не определён.",
    ),
)

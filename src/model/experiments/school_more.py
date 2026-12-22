"""School works for the lessons on motion, momentum, sound, engines, crystals and current."""
import math

import numpy as np

from .core import (
    BLUE, G, GREEN, GREY, RED, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Label, Line,
    Parameter, Quantity, Run,
)
from .mechanics_school import arrow

E_CHARGE = 1.602176634e-19
AVOGADRO = 6.02214076e23


def comma(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}g}".replace(".", ",")


def segment(x0, y0, x1, y1, color=GREY, width=2, dash=False) -> Line:
    """Straight stroke; an array of moments among the coordinates makes it move."""
    ends = np.broadcast_arrays(*(np.asarray(v, float) for v in (x0, x1, y0, y1)))
    return Line(np.stack(ends[:2], -1), np.stack(ends[2:], -1), color, width, dash)


def box(x0, y0, x1, y1, color=WHITE, width=2) -> Line:
    return Line(np.array([x0, x1, x1, x0, x0], float), np.array([y0, y0, y1, y1, y0], float), color, width)


def circle(x, y, radius, color=WHITE, width=2) -> Line:
    turn = np.linspace(0, 2 * np.pi, 61)
    return Line(x + radius * np.cos(turn), y + radius * np.sin(turn), color, width)


# --- Path and displacement -------------------------------------------------

def route(p) -> Run:
    """Cyclist on two straight legs with a turn between them."""
    a, b, turn = p["a"], p["b"], math.radians(p["turn"])
    first, second = 60 * a / p["v1"], 60 * b / p["v2"]  # minutes
    t = np.linspace(0, first + second, 400)
    on_first = np.minimum(t / first, 1) * a
    on_second = np.maximum(t - first, 0) / second * b
    x, y = on_first + on_second * math.cos(turn), on_second * math.sin(turn)
    end_x, end_y = round(float(x[-1]), 9), round(float(y[-1]), 9)
    away = np.hypot(x, y).round(9)
    hours = float(t[-1]) / 60
    size = max(a, end_x, 0.5 * a) - min(0, end_x)
    size = max(size, 2 * end_y, 2)
    head = 0.035 * size
    tip_x, tip_y = arrow(0 * t, 0 * t, x, y, head)
    labels = [Label("старт", 0, -0.07 * size, GREY)]
    if math.hypot(end_x, end_y) > 0.15 * size:
        length = math.hypot(end_x, end_y)
        labels.append(Label("Δr", end_x / 2 - 0.06 * size * end_y / length,
                            end_y / 2 + 0.06 * size * end_x / length + (0.02 * size if end_y < 0.1 * size else 0),
                            YELLOW))
    if end_y > 0.1 * size:
        labels.append(Label("Δy", end_x + 0.05 * size * (1 if end_x >= a - 1e-9 else -1), end_y / 2, GREEN))
    if abs(end_x) > 0.1 * size and end_y > 0.05 * size:
        labels.append(Label("Δx", end_x / 2, -0.07 * size, GREEN))
    return Run(
        t, {"l": a + b, "s": float(away[-1]), "dx": end_x, "dy": end_y,
            "vp": (a + b) / hours, "vm": float(away[-1]) / hours},
        bodies=[Body(x, y, BLUE, 18, trail=True)],
        lines=[Line(np.array([0, a, end_x]), np.array([0, 0, end_y]), GREY, 7),
               segment(0, 0, x, 0 * t, GREEN, 2, True), segment(x, 0 * t, x, y, GREEN, 2, True),
               Line(tip_x, tip_y, YELLOW, 3)],
        labels=labels,
        curves=[Curve("путь l, км", on_first + on_second, BLUE),
                Curve("модуль перемещения |Δr|, км", away, YELLOW)],
        curve_axis="t, мин", playback=6,
        note="Серая полоса — дорога. " + ("Дорога прямая: путь и модуль перемещения равны." if p["turn"] == 0
                                          else "Время на сам поворот не учтено."),
        view=((min(0, end_x) - 0.12 * size, max(a, end_x) + 0.12 * size),
              (-0.14 * size, max(end_y, 0.3 * size) + 0.1 * size)),
    )


# --- River crossing --------------------------------------------------------

def crossing(p) -> Run:
    """Boat in a uniform current, seen from the bank; a raft shows the water."""
    own, u, width, beta = p["v"], p["u"], p["d"], math.radians(p["beta"])
    along, across = u - own * math.sin(beta), own * math.cos(beta)
    end = width / across
    t = np.linspace(0, end, 400)
    x, y, raft = along * t, across * t, u * t
    low, high = min(0.0, x[-1]), max(raft[-1], x[-1], 0.0)
    middle, half = (low + high) / 2, max((high - low) / 2 + 0.35 * width, 1.25 * width)
    left, span = middle - half, 2 * half
    places_x, places_y = np.meshgrid(np.arange(18) / 18, (np.arange(5) + 0.5) / 5)
    shift = (places_x + 0.5 / 18 * (np.arange(5)[:, None] % 2)).ravel() * span
    scale = 0.13 * width  # metres on the picture for 1 m/s
    head = 0.045 * width
    vx, vy = -own * math.sin(beta) * scale, across * scale
    lines = [segment(left, 0, left + span, 0, WHITE, 4), segment(left, width, left + span, width, WHITE, 4),
             segment(0, 0, 0, width, GREY, 1, True), segment(raft, 0 * t, x, y, VIOLET, 1, True),
             Line(*arrow(x, y, vx, vy, head), BLUE, 3)]
    if u:
        lines.append(Line(*arrow(x + vx, y + vy, u * scale, 0, head), GREEN, 3))
    if math.hypot(along, across) > 0:
        lines.append(Line(*arrow(x, y, along * scale, across * scale, head), YELLOW, 3))
    return Run(
        t, {"t": end, "drift": round(float(x[-1]), 9), "vb": math.hypot(along, across)},
        bodies=[Body(raft, 0 * t, VIOLET, 14), Body(x, y, WHITE, 18, trail=True)],
        clouds=[Cloud(left + (shift + u * t[:, None]) % span, np.broadcast_to(places_y.ravel() * width, (400, 90)),
                      "#35659c", 4)],
        lines=lines,
        labels=[Label("v′ — по воде", middle - 0.62 * half, -0.15 * width, BLUE),
                Label("u — течение", middle, -0.15 * width, GREEN),
                Label("v — от берега", middle + 0.62 * half, -0.15 * width, YELLOW)],
        curves=[Curve("поперёк реки y, м", y, BLUE), Curve("вдоль берега x, м", x, YELLOW)],
        note=("Течение быстрее лодки: ни при каком курсе она не попадёт точно напротив старта." if u >= own
              else "Лодка пристала точно напротив старта." if abs(x[-1]) < 0.02 * width
              else "Лодку снесло вниз по течению." if x[-1] > 0
              else "Лодка пристала выше по течению: курс взят с запасом."),
        view=((left, left + span), (-0.25 * width, 1.5 * width)), playback=7,
    )


# --- Impulse of a force ----------------------------------------------------

def impact(p) -> Run:
    """Sled stopped by a cushion; the force is half a sine wave lasting ``dt``."""
    m, v0, stop, back = p["m"], p["v"], p["dt"], p["e"]  # stop in milliseconds
    change = m * v0 * (1 + back)
    around = max(0.5 * stop, 400 / v0)
    t = np.linspace(-around, stop + max(0.5 * stop, 250 / v0), 900)
    inside = np.clip(t, 0, stop)
    force = np.where((t >= 0) & (t <= stop), np.pi / 2 * change / stop * np.sin(np.pi * inside / stop), 0)  # kN
    speed = v0 - change / m * (1 - np.cos(np.pi * inside / stop)) / 2

    def travel(moment):
        half = moment / 2 - stop / (2 * np.pi) * np.sin(np.pi * moment / stop)
        return (v0 * moment - change / m * half) / 1000

    nose = travel(inside) + (v0 * np.minimum(t, 0) - back * v0 * np.maximum(t - stop, 0)) / 1000
    front = travel(inside)
    deepest = float(travel(np.linspace(0, stop, 2001)).max())
    wall = 1.2 * deepest + 0.15
    bends = np.linspace(0, 1, 10)
    zigzag = np.where(np.arange(10) % 2, 0.62, 0.08)
    sled = np.array([0, 0, -1.1, -1.1, 0])
    push = arrow(nose - 0.55, 0 * t + 0.95, -1.0 * force / force.max(), 0 * t, 0.09)
    moving = np.abs(speed) > 0.02 * v0
    carry = arrow(nose - 0.55, 0 * t + 1.25, np.where(moving, speed / v0, 0) + 1e-9, 0 * t, 0.09 * moving)
    left = -1.1 - around * v0 / 1000 - 0.75
    return Run(
        t, {"dp": change, "F": change / stop, "Fmax": np.pi / 2 * change / stop, "depth": 100 * deepest},
        lines=[segment(left, 0, wall + 0.25, 0, GREY, 2), segment(wall, 0, wall, 1.4, WHITE, 8),
               Line(front[:, None] + (wall - front)[:, None] * bends, np.tile(zigzag, (900, 1)), VIOLET, 3),
               segment(front, 0.03, front, 0.68, VIOLET, 5),
               Line(nose[:, None] + sled, np.array([0.06, 0.65, 0.65, 0.06, 0.06]), BLUE, 4),
               Line(*push, YELLOW, 4), Line(*carry, GREEN, 4)],
        bodies=[Body(nose - 0.55, 0 * t + 0.36, BLUE, round(14 + 0.22 * m))],
        labels=[Label("импульс p", left + 0.4, 1.25, GREEN), Label("сила F", left + 0.4, 0.95, YELLOW),
                Label("стена", wall, 1.52, WHITE)],
        curves=[Curve("сила F, кН", force, YELLOW),
                Curve("средняя сила за время удара, кН", np.where((t >= 0) & (t <= stop), change / stop, 0), BLUE)],
        curve_axis="t, мс (0 — начало удара)", playback=6,
        note="Показ замедлен. Форма импульса силы принята плавной, как половина синусоиды."
        + (" Такой удар почти мгновенный: подушка не успевает смягчить его." if stop <= 20 else ""),
        view=((left, wall + 0.3), (-0.12, 1.65)),
    )


# --- Echo ------------------------------------------------------------------

def sound_speed(celsius):
    """Ideal diatomic gas with the measured 331.3 m/s at 0 °C."""
    return 331.3 * np.sqrt(1 + celsius / 273.15)


def echo(p) -> Run:
    """A short sound returns from a flat wall that reflects everything."""
    s, speed = p["s"], float(sound_speed(p["T"]))
    back = 2 * s / speed
    t = np.linspace(0, 1.12 * back, 400)
    turn = np.radians(np.linspace(-65, 65, 61))
    radius = (speed * t)[:, None]
    lines = [segment(s, -0.36 * s, s, 0.36 * s, WHITE, 8), segment(0, 0, s, 0, GREY, 1, True)]
    for ring in range(3):
        r = np.maximum(radius - 0.025 * s * ring, 0)
        x, y = r * np.cos(turn), r * np.sin(turn)
        inside = (np.abs(y) < 0.4 * s) & (r > 0)
        near = np.where((x <= s) & inside, x, np.nan)
        far = np.where((x >= s) & inside, 2 * s - x, np.nan)
        lines += [Line(near, y, BLUE, 3 - ring), Line(far, y, YELLOW, 3 - ring)]
    position = speed * t
    return Run(
        t, {"t": back, "I": 1e6 * p["P"] / (4 * np.pi * (2 * s) ** 2)},
        bodies=[Body(0 * t, 0 * t, GREEN, 18)], lines=lines,
        labels=[Label("вы", 0, -0.09 * s, GREEN), Label("скала", 1.1 * s, 0, WHITE),
                Label("звук туда", 0.3 * s, 0.45 * s, BLUE), Label("эхо обратно", 0.72 * s, 0.45 * s, YELLOW)],
        curves=[Curve("расстояние от вас до звука, м", np.abs(np.where(position < s, position, 2 * s - position)), BLUE),
                Curve("расстояние до скалы, м", 0 * t + s, GREY)],
        note="Эхо возвращается раньше чем через 0,1 с: ухо слышит его слитно с сигналом." if back < 0.1 else
        "Показ замедлен. Эхо слышно отдельно от сигнала.",
        view=((-0.25 * s, 1.25 * s), (-0.4 * s, 0.52 * s)), playback=5,
    )


# --- Car on a bend ---------------------------------------------------------

ROADS = (("Сухой асфальт, μ = 0,6", 0.6), ("Мокрый асфальт, μ = 0,3", 0.3), ("Гололёд, μ = 0,1", 0.1))


def bend(p) -> Run:
    """Car slowly gains speed on a circular road until friction can no longer hold it."""
    radius, mu, angle = p["R"], p["mu"], math.radians(p["angle"])
    slope, sine, cosine = math.tan(angle), math.sin(angle), math.cos(angle)
    fastest = math.sqrt(G * radius * (slope + mu) / (1 - mu * slope))
    slowest = math.sqrt(G * radius * max(0, slope - mu) / (1 + mu * slope))
    path = 2 * math.pi * radius
    gain = (fastest**2 - slowest**2) / (2 * path)
    slip = (fastest - slowest) / gain
    braking = mu * G
    slide = min(fastest**2 / (2 * braking), 0.8 * radius)
    skid = (fastest - math.sqrt(max(0, fastest**2 - 2 * braking * slide))) / braking
    t = np.linspace(0, slip + skid, 1000)
    on_road = np.minimum(t, slip)
    late = np.maximum(t - slip, 0)
    turn = (slowest * on_road + gain * on_road**2 / 2) / radius
    x, y = radius * np.cos(turn), radius * np.sin(turn) + fastest * late - braking * late**2 / 2
    v = slowest + gain * on_road
    ratio = v**2 / (G * radius)  # centripetal acceleration in units of g
    friction, reaction = ratio * cosine - sine, cosine + ratio * sine
    cx, cy, unit = 2.55 * radius, -0.25 * radius, 0.6 * radius
    base, car = np.array([-0.85, 0.85]) * radius, np.array([-0.2, 0.2, 0.2, -0.2, -0.2]) * radius
    up = np.array([0.02, 0.02, 0.2, 0.2, 0.02]) * radius
    mx, my = cx - 0.11 * radius * sine, cy + 0.11 * radius * cosine
    head = 0.07 * radius
    speeds = np.linspace(0, 1.2 * fastest, 200)
    r = speeds**2 / (G * radius)
    return Run(
        t, {"vmax": fastest, "vmin": slowest, "a": fastest**2 / radius, "F": p["m"] * fastest**2 / radius},
        bodies=[Body(x, y, YELLOW, round(13 + 0.5 * p["m"]), trail=True)],
        lines=[circle(0, 0, 0.93 * radius, GREY), circle(0, 0, 1.07 * radius, GREY),
               segment(cx - 0.85 * radius * cosine, cy - 0.85 * radius * sine,
                       cx + 0.85 * radius * cosine, cy - 0.85 * radius * sine, GREY, 1, True),
               Line(cx + base * cosine, cy + base * sine, WHITE, 4),
               Line(cx + car * cosine - up * sine, cy + car * sine + up * cosine, YELLOW, 3),
               Line(*arrow(mx, my, 0, -unit, head), RED, 3),
               Line(*arrow(mx, my, -unit * reaction * sine, unit * reaction * cosine, head), BLUE, 3),
               Line(*arrow(mx, my, -unit * friction * cosine, -unit * friction * sine,
                           np.minimum(head, unit * np.abs(friction))), GREEN, 4)],
        labels=[Label("вид сверху", 0, 0, GREY), Label("разрез дороги, центр слева", cx, 1.12 * radius, GREY),
                Label("N", cx + 0.17 * radius, cy + 0.72 * radius, BLUE),
                Label("mg", cx + 0.2 * radius, cy - 0.58 * radius, RED),
                Label("трение", cx - 0.68 * radius, cy + 0.33 * radius, GREEN)],
        curves=[Curve("нужное трение, доля от N", (r * cosine - sine) / (cosine + r * sine), GREEN, speeds),
                Curve("наибольшее возможное, μ", 0 * speeds + mu, RED, speeds)],
        curve_axis="скорость v, м/с", marker=fastest, playback=10,
        note=("Скорость растёт медленно, пока машину не занесёт." if not slowest else
              "Уклон круче, чем может удержать трение: медленная машина сползла бы вниз. Поэтому разгон начат с наименьшей возможной скорости."),
        view=((-1.35 * radius, 3.55 * radius), (-1.25 * radius, 1.25 * radius)),
    )


# --- Heat engine -----------------------------------------------------------

# Efficiency of the added load, heat per second of idling (kW), heat of combustion (MJ/kg).
ENGINES = {1.0: (0.40, 15.0, 46.0), 2.0: (0.46, 10.0, 43.0)}
DOT = 1.25  # kW carried by one dot of the picture
TANK = 12.0  # kg


def engine(p) -> Run:
    """Test bench of an engine whose fuel consumption grows linearly with the load."""
    gross, idle, heat = ENGINES[p["type"]]
    power, minutes = p["P"], p["t"]
    spent = idle + power / gross  # kW of heat
    q1, work = 0.06 * spent * minutes, 0.06 * power * minutes  # MJ
    t = np.linspace(0, minutes, 360)
    phase = np.linspace(0, 8, 360)[:, None]
    noise = np.random.default_rng(4)

    def stream(kilowatts, start, finish, broad, color):
        """Dots run from start to finish; their number shows the power."""
        count = round(kilowatts / DOT)
        if not count:
            return []
        way = (phase * 0.5 + np.arange(count) / count) % 1
        lane = noise.uniform(-1, 1, count) * broad * (0.25 + 0.75 * kilowatts / 65)
        dx, dy = finish[0] - start[0], finish[1] - start[1]
        length = math.hypot(dx, dy)
        return [Cloud(start[0] + dx * way - dy / length * lane, start[1] + dy * way + dx / length * lane, color, 7)]

    left = np.clip(1 - 0.06 * spent * t / heat / TANK, 0, 1)
    crank = 2 * np.pi * phase[:, 0]
    piston = 0.25 + 0.22 * np.cos(crank)
    pin_x, pin_y = 0.24 * np.sin(crank), -0.75 + 0.22 * np.cos(crank)
    return Run(
        t, {"m": q1 / heat, "Q1": q1, "A": work, "Q2": q1 - work, "eta": 100 * work / q1},
        clouds=[*stream(spent, (0, 2.6), (0, 1.15), 0.7, RED), *stream(power, (0.9, 0), (3.6, 0), 0.7, GREEN),
                *stream(spent - power, (0, -1.25), (0, -2.6), 0.7, BLUE)],
        lines=[box(-1.6, 2.65, 1.6, 3.35, RED, 3), box(-1.6, -3.35, 1.6, -2.65, BLUE, 3),
               box(-0.85, -1.15, 0.85, 1.05, GREY, 2),
               Line(np.array([-0.4, -0.4, 0.4, 0.4]), np.array([-0.3, 0.9, 0.9, -0.3]), WHITE, 3),
               segment(-0.38, piston, 0.38, piston, YELLOW, 7),
               segment(0 * t, piston, pin_x, pin_y, WHITE, 3), circle(0, -0.75, 0.3, WHITE),
               box(3.7, -0.6, 5.7, 0.6, GREEN, 3),
               Line(np.array([-5.4, -5.4, -4, -4]), np.array([1.3, -1.5, -1.5, 1.3]), WHITE, 3),
               *(segment(x, -1.38, x, -1.38 + 2.5 * left, YELLOW, 7) for x in np.linspace(-5.27, -4.13, 11)),
               Line(np.array([-3.95, -3, -3, -1.7]), np.array([-1.3, -1.3, 3, 3]), YELLOW, 2)],
        labels=[Label("нагреватель", 0, 3, RED), Label("холодильник", 0, -3, BLUE),
                Label("генератор", 4.7, 0, GREEN), Label("топливо", -4.7, 1.75, YELLOW),
                Label("Q₁", 1.15, 1.85, RED), Label("Q₂", 1.15, -1.9, BLUE), Label("A", 2.2, 0.95, GREEN)],
        curves=[Curve("теплота топлива Q₁, МДж", q1 * t / minutes, RED),
                Curve("полезная работа A, МДж", work * t / minutes, GREEN)],
        curve_axis="t, мин", playback=8,
        note=("Холостой ход: топливо горит, а полезной работы нет." if not power else
              "Каждая точка потока переносит одинаковую мощность, 1,25 кВт."),
        view=((-6, 6.2), (-3.6, 3.6)),
    )


# --- Unit cell -------------------------------------------------------------

# Handbook values at 20 °C by molar mass (g/mol): cell edge (pm), density (g/cm³),
# expansion coefficient (1e-6 1/K), extra atoms of the cell.
METALS = {
    26.98: (404.95, 2.699, 23.1, "face"), 63.55: (361.49, 8.96, 16.5, "face"),
    107.87: (408.53, 10.49, 18.9, "face"), 196.97: (407.82, 19.30, 14.2, "face"),
    207.2: (495.08, 11.34, 28.9, "face"), 22.99: (429.06, 0.968, 71.0, "body"),
    55.85: (286.65, 7.874, 11.8, "body"), 183.84: (316.52, 19.25, 4.5, "body"),
    209.0: (335.2, 9.196, 23.5, ""),
}
METAL_CHOICES = (
    ("Алюминий", 26.98), ("Медь", 63.55), ("Серебро", 107.87), ("Золото", 196.97), ("Свинец", 207.2),
    ("Натрий", 22.99), ("Железо", 55.85), ("Вольфрам", 183.84), ("Полоний", 209.0),
)
CORNERS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
FACES = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)


def unit_cell(p) -> Run:
    """Weighing one cell of a cubic metal by its density and X-ray edge."""
    molar, celsius = p["M"], p["T"]
    edge, density, expansion, extra = METALS[molar]
    stretch = 1 + expansion * 1e-6 * (celsius - 20)
    edge, density = edge * stretch, density / stretch**3
    weight = density * edge**3 * 1e-6  # 1e-24 g
    t = np.linspace(0, 10, 300)
    turn = 0.5 + 2 * np.pi * t / 10
    lift = 0.35
    noise = np.random.default_rng(7)

    def project(points):
        """Turning cube of half-edge 1 seen slightly from above; points (..., 3)."""
        x = points[..., 0] * np.cos(turn)[:, None] - points[..., 1] * np.sin(turn)[:, None]
        depth = points[..., 0] * np.sin(turn)[:, None] + points[..., 1] * np.cos(turn)[:, None]
        return half * x, half * (points[..., 2] * math.cos(lift) + depth * math.sin(lift))

    half = edge / 2
    shake = 0.05 * math.sqrt((celsius + 273.15) / 293.15)

    def atoms(places, color, size):
        rates, phases = noise.uniform(8, 16, (2, len(places), 3))
        wobble = shake * np.sin(rates * t[:, None, None] + phases)
        return Cloud(*project(places + wobble), color, size)

    def broken(pairs):
        """Edges of the cube as one line with gaps."""
        ends = np.array(pairs, float).reshape(-1, 3)
        x, y = project(ends)
        gap = np.full((len(t), len(pairs), 1), np.nan)
        return (np.concatenate([v.reshape(len(t), -1, 2), gap], 2).reshape(len(t), -1) for v in (x, y))

    edges = [(a, b) for i, a in enumerate(CORNERS) for b in CORNERS[i + 1:] if np.abs(a - b).sum() == 2]
    clouds = [atoms(CORNERS, BLUE, 24)]
    if extra == "face":
        clouds.append(atoms(FACES, YELLOW, 24))
    elif extra == "body":
        clouds.append(atoms(np.zeros((1, 3)), YELLOW, 24))
    masses = np.array([0.0, 215.0])
    colors = (GREY, BLUE, YELLOW)
    share = 1e24 / AVOGADRO
    return Run(
        t, {"a": edge, "rho": density, "mc": weight},
        clouds=clouds, lines=[Line(*broken(edges), GREY, 3), segment(560, -edge / 2, 560, edge / 2, GREEN, 5)],
        labels=[Label(f"a = {comma(edge, 4)} пм", 760, 0, GREEN),
                Label("голубые: в вершинах", -760, 90, BLUE),
                Label({"face": "жёлтые: в центрах граней", "body": "жёлтый: в центре куба",
                       "": "других атомов нет"}[extra], -760, -30, YELLOW)],
        curves=[*(Curve(f"{n} на ячейку", n * share * masses, c, masses) for n, c in zip((1, 2, 4), colors)),
                Curve("ваш образец", np.array([weight]), GREEN, np.array([molar]), points=True)],
        curve_axis="молярная масса M, г/моль (по вертикали: масса ячейки, 10⁻²⁴ г)", marker=molar,
        note="Плотность и ребро ячейки взяты из справочников. Атомы нарисованы мелкими, а их колебания "
             "увеличены; нагревание учтено постоянным коэффициентом расширения.",
        view=((-1150, 1050), (-450, 450)), playback=10,
    )


# --- Electric current ------------------------------------------------------

COPPER = 8.5e28  # free electrons in 1 m³, as in the lesson
WIDE, TALL = 10.0, 4.0


def around(way):
    """Point of the rectangular circuit at a distance counted along the current."""
    total = 2 * (WIDE + TALL)
    corners = np.array([0, TALL, TALL + WIDE, 2 * TALL + WIDE, total])
    way = way % total
    return (np.interp(way, corners, [0, 0, WIDE, WIDE, 0]), np.interp(way, corners, [0, TALL, TALL, 0, 0]))


def current(p) -> Run:
    """Lamp, battery and two ammeters; dots are electrons of the wire."""
    amperes, seconds, area, volts = p["I"], p["t"], p["S"], p["U"]
    charge = amperes * seconds
    drift = 1000 * amperes / (E_CHARGE * COPPER * area * 1e-6)  # mm/s
    t = np.linspace(0, seconds, 400)
    count = round(28 * area)
    x, y = around(np.arange(count) / count * 28 - 8 * 8 * drift * (t / seconds)[:, None])
    wire = Line(np.array([0, 0, WIDE, WIDE, 0]), np.array([0, TALL, TALL, 0, 0]), "#2f5f9c", 4 + 4 * math.sqrt(area))
    r = 0.55
    rays = [segment(WIDE / 2 + a * 0.75, TALL + b * 0.75, WIDE / 2 + a * 1.05, TALL + b * 1.05, YELLOW, 3)
            for a, b in ((0.71, 0.71), (-0.71, 0.71), (0.71, -0.71), (-0.71, -0.71))]
    k = r * math.sqrt(0.5)
    return Run(
        t, {"q": charge, "N": charge / E_CHARGE / 1e18, "A": volts * charge, "v": drift},
        clouds=[Cloud(x, y, GREEN, 6)],
        lines=[wire, segment(WIDE / 2 - 0.28, -0.7, WIDE / 2 - 0.28, 0.7, WHITE, 3),
               segment(WIDE / 2 + 0.28, -0.35, WIDE / 2 + 0.28, 0.35, WHITE, 6),
               circle(WIDE / 2, TALL, r, YELLOW, 3), *rays,
               segment(WIDE / 2 - k, TALL - k, WIDE / 2 + k, TALL + k, YELLOW),
               segment(WIDE / 2 - k, TALL + k, WIDE / 2 + k, TALL - k, YELLOW),
               segment(-0.6, 2, 0.6, 2, RED, 4), Line(*arrow(1.2, 3.2, 1.5, 0, 0.25), BLUE, 3)],
        labels=[Label("сечение", -1.5, 2, RED), Label("ток I", 1.95, 2.8, BLUE),
                Label("+", WIDE / 2 - 0.65, 0.6), Label("−", WIDE / 2 + 0.65, 0.6),
                Label(f"U = {comma(volts)} В", WIDE / 2, 5.4, YELLOW),
                Label(f"до лампы {comma(amperes)} А", 1.7, 4.75), Label(f"после {comma(amperes)} А", 8.4, 4.75)],
        curves=[Curve("заряд через сечение q, Кл", amperes * t, RED)],
        note="Электроны (зелёные) нарисованы редкими, а их движение сильно ускорено. "
             "Ток и напряжение задаются отдельно: каждой паре значений соответствует своя лампа.",
        view=((-2.6, WIDE + 1.6), (-1, 5.9)), playback=8,
    )


# --- Joule heat ------------------------------------------------------------

WATER, HEAT_CAPACITY = 0.3, 4200.0  # kg in each glass, J/(kg·°C)


def heaters(p) -> Run:
    """Two coils in two insulated glasses, joined in series or in parallel."""
    r1, r2, volts, seconds = p["R1"], p["R2"], p["U"], 60 * p["t"]
    parallel = p["mode"] == 2
    i1, i2 = (volts / r1, volts / r2) if parallel else (volts / (r1 + r2),) * 2
    heats = [i1**2 * r1 * seconds, i2**2 * r2 * seconds]
    t = np.linspace(0, p["t"], 300)
    share = t / p["t"]
    lines, clouds, curves = [], [], []
    noise = np.random.default_rng(2)
    for side, heat, resistance, color in ((-1, heats[0], r1, YELLOW), (1, heats[1], r2, BLUE)):
        centre, rise = 2.2 * side, heat / (HEAT_CAPACITY * WATER)
        turns = 2 * round(resistance) + 2
        bends = np.linspace(-0.6, 0.6, turns + 1)
        height = np.where(np.arange(turns + 1) % 2, 0.72, 0.4)
        lines += [Line(centre + np.array([-1, -1, 1, 1]), np.array([2.2, 0, 0, 2.2]), WHITE, 3),
                  segment(centre - 0.97, 1.7, centre + 0.97, 1.7, "#3f7fd0", 2),
                  Line(centre + bends, height, color, 3)]
        tube = 3.75 * side
        lines += [box(tube - 0.13, 0, tube + 0.13, 2.4, GREY, 2),
                  segment(tube, 0.05, tube, 0.05 + 2.3 * (0.15 + 0.85 * rise * share / 40), RED, 7)]
        streams = round(heat / seconds)  # one warm trickle for every watt
        if streams:
            way = (share[:, None] * 6 + noise.uniform(0, 1, streams)) % 1
            clouds.append(Cloud(centre + noise.uniform(-0.8, 0.8, streams) + 0.05 * np.sin(12 * way),
                                0.8 + 0.85 * way, RED, 5))
        curves.append(Curve(f"температура в стакане {1 if side < 0 else 2}, °C", 20 + rise * share, color))

    def wire(*points):
        lines.append(Line(*np.array(points, float).T, GREY, 2))

    dots = []
    wire((-2.8, 0.4), (-2.8, 3.3), (-0.15, 3.3))
    wire((2.8, 0.4), (2.8, 3.3), (0.15, 3.3))
    if parallel:
        wire((1.6, 0.4), (1.6, 2.9), (-0.7, 2.9), (-0.7, 3.3))
        wire((-1.6, 0.4), (-1.6, 2.5), (0.7, 2.5), (0.7, 3.3))
        dots = [Cloud(np.array([-0.7, 0.7]), np.array([3.3, 3.3]), WHITE, 8)]
    else:
        wire((-1.6, 0.4), (-1.6, 2.6), (1.6, 2.6), (1.6, 0.4))
    lines += [segment(-0.15, 3.0, -0.15, 3.6, WHITE, 3), segment(0.15, 3.15, 0.15, 3.45, WHITE, 6)]
    return Run(
        t, {"I1": i1, "Q1": heats[0] / 1000, "I2": i2, "Q2": heats[1] / 1000},
        lines=lines, clouds=clouds + dots, curves=curves, curve_axis="t, мин",
        labels=[Label(f"{comma(volts)} В", 0, 3.85), Label(f"1: {comma(r1)} Ом", -2.2, -0.3, YELLOW),
                Label(f"2: {comma(r2)} Ом", 2.2, -0.3, BLUE),
                Label("T₁", -3.75, 2.65, RED), Label("T₂", 3.75, 2.65, RED)],
        note=("Параллельное соединение: на спиралях одинаковое напряжение. " if parallel else
              "Последовательное соединение: через спирали идёт одинаковый ток. ")
        + "В каждом стакане 300 г воды, потерь тепла нет.",
        view=((-5.2, 5.2), (-0.6, 4.1)), playback=7,
    )


# --- Current balance -------------------------------------------------------

MAGNETS = {1.0: 0.15, 2.0: 0.30, 3.0: 0.45}  # T
FRAME, SPRING, DAMPING = 0.040, 10.0, 2.5  # kg, N/m, 1/s


def balance(p) -> Run:
    """Wire frame on a spring balance between the poles; lengths of the scene are in cm."""
    amperes, length, angle = p["I"], p["l"], p["angle"]
    field = MAGNETS[p["magnet"]]
    force = field * amperes * length / 100 * math.sin(math.radians(angle))  # N, upwards
    if angle == 0:
        force = 0.0
    fast = math.sqrt(SPRING / FRAME - DAMPING**2)
    t = np.linspace(0, 2.4, 500)
    lift = force / SPRING * (1 - np.exp(-DAMPING * t) * (np.cos(fast * t) + DAMPING / fast * np.sin(fast * t)))
    y = 100 * lift
    seen = length * math.sin(math.radians(angle)) / 2
    coils = np.linspace(0, 1, 25)
    zigzag = np.zeros(25)
    zigzag[3:-3] = np.where(np.arange(19) % 2, 0.5, -0.5)
    top, hook = 13.0, 6.0
    crosses_x, crosses_y = [], []
    for cx in np.arange(-6, 7, 3):
        for cy in (-3.6, -1.2, 1.2, 3.6):
            crosses_x += [cx - 0.25, cx + 0.25, np.nan, cx - 0.25, cx + 0.25, np.nan]
            crosses_y += [cy - 0.25, cy + 0.25, np.nan, cy + 0.25, cy - 0.25, np.nan]
    side = 15.5
    turn = math.radians(angle)
    half_x, half_y = length / 2 * math.sin(turn), length / 2 * math.cos(turn)
    lines = [Line(np.array(crosses_x), np.array(crosses_y), "#58a6ff", 1), box(-7.5, -4.8, 7.5, 4.8, "#2f5f9c", 2),
             segment(-3, top, 3, top, WHITE, 5),
             Line(np.tile(zigzag, (500, 1)), (y + hook)[:, None] * coils + top * (1 - coils), WHITE, 2),
             Line(np.array([0, 0, -seen, -seen]), y[:, None] + np.array([hook, 5.4, 5.4, 0]), GREY, 2),
             Line(np.array([0, seen, seen]), y[:, None] + np.array([5.4, 5.4, 0]), GREY, 2),
             segment(-seen, y, seen, y, YELLOW, 7),
             segment(side, -4.5, side, 4.5, "#58a6ff", 2, True),
             Line(*arrow(side, 4.5, 0, 1.2, 0.8), "#58a6ff", 2),
             segment(side - half_x, -half_y, side + half_x, half_y, YELLOW, 6)]
    if abs(force) > 1e-6:
        lines.append(Line(*arrow(0, y, 0, 20 * force, min(0.6, 20 * abs(force))), GREEN, 4))
    if amperes and seen > 0.6:
        sign = math.copysign(1, amperes)
        lines.append(Line(*arrow(-sign * 1.2, -6.2, sign * 2.4, 0, 0.6), YELLOW, 2))
    weight = FRAME * G
    return Run(
        t, {"P": 1000 * (weight - force), "F": 1000 * force},
        lines=lines,
        labels=[Label("поле B от нас", -11.8, 3.6, "#58a6ff"),
                Label("ток", 2.6 if amperes and seen > 0.6 else 0, -6.2, YELLOW),
                Label("сила Ампера", -11.8, 0, GREEN), Label("динамометр", -7, 10.5),
                Label("вид сверху", side, 9.4, GREY), Label("B", side + 1.2, 6.2, "#58a6ff"),
                Label(f"α = {comma(angle)}°", side, -6.2, YELLOW)],
        curves=[Curve("показания динамометра, мН", 1000 * (weight - SPRING * lift), WHITE),
                Curve("вес рамки без тока, мН", 0 * t + 1000 * weight, GREY)],
        note=("Провод направлен вдоль линий поля: силы нет." if angle == 0 else
              "Тока нет: динамометр показывает вес рамки." if not amperes else
              "Сила направлена вверх, динамометр разгружается." if force > 0 else
              "Ток обратный: сила направлена вниз и растягивает пружину."),
        view=((-16, 23), (-7.2, 13.6)), playback=4,
    )


EXPERIMENTS = (
    Experiment(
        "mechanics.kinematics", "Сравнить путь и перемещение велосипедиста и проверить правило сложения векторов.",
        ("Поставьте «Первый участок» 4 км, «Второй участок» 3 км, «Угол поворота» 90°, скорости 30 и 15 км/ч. "
         "Нажмите «Запустить» и сравните путь l с модулем перемещения |Δr|. Запишите результат в журнал.",
         "Меняйте только «Второй участок»: 1, 2, 4, 6, 8 и 10 км. Каждый раз записывайте результат.",
         "Постройте график |Δr|² от b². Найдите наклон и точку пересечения с вертикальной осью. Сравните её с квадратом первого участка.",
         "Верните «Второй участок» 3 км и поставьте «Угол поворота» 0°, затем 180°. Что стало с путём и что с перемещением?",
         "Поставьте оба участка по 4 км. Сравните путевую скорость со средним арифметическим 22,5 км/ч."),
        (Quantity("a", "a", "км"), Quantity("b", "b", "км"), Quantity("turn", "угол", "°"),
         Quantity("l", "путь l", "км", 0.003), Quantity("s", "|Δr|", "км", 0.003),
         Quantity("dx", "Δx", "км", 0.003), Quantity("dy", "Δy", "км", 0.003),
         Quantity("vp", "v путевая", "км/ч", 0.005), Quantity("vm", "v перемещения", "км/ч", 0.005)),
        "Может ли модуль перемещения быть больше пути? Почему средняя путевая скорость на двух равных участках меньше 22,5 км/ч?",
        (("b", "x²"), ("s", "x²")),
        (Parameter("a", "Первый участок", "км", 1, 10, 4, 1), Parameter("b", "Второй участок", "км", 1, 10, 3, 1),
         Parameter("turn", "Угол поворота", "°", 0, 180, 90, 15),
         Parameter("v1", "Скорость на первом участке", "км/ч", 5, 40, 30, 5),
         Parameter("v2", "Скорость на втором участке", "км/ч", 5, 40, 15, 5)),
        route, axis_labels=("x (восток), км", "y (север), км"),
        scene="Вид сверху. Серая полоса — дорога из двух прямых участков, голубая точка — велосипедист, голубая линия "
              "за ним — пройденная траектория. Жёлтая стрелка — перемещение Δr от старта до велосипедиста, зелёные "
              "пунктиры — его проекции Δx и Δy. На нижнем графике голубая линия показывает путь, жёлтая — модуль "
              "перемещения. Белая черта отмечает текущий момент.",
        idea="Перемещение складывается из векторов обоих участков. Когда участки перпендикулярны, они служат катетами, "
             "а перемещение — гипотенузой, поэтому |Δr|² = a² + b². Значит, график |Δr|² от b² должен быть прямой с "
             "наклоном 1, а вертикальную ось она пересечёт в точке a². Путь же просто равен a + b и от поворота не зависит.",
        explanation="При a = 4 км, b = 3 км и повороте на 90° путь равен 7 км, а перемещение 5 км. Прямая |Δr|² от b² "
                    "имеет наклон около 1 и отсекает 16 км², то есть a². При угле 0° перемещение равно пути, 7 км, а при "
                    "180° только 1 км. Больше пути оно не бывает: отрезок прямой — кратчайшая линия между двумя точками."
                    "\n\nНа двух участках по 4 км путевая скорость равна 20 км/ч, а не 22,5: медленный участок занимает "
                    "вдвое больше времени. Типичная ошибка — складывать модули векторов как обычные числа. Модель не "
                    "учитывает время на торможение и разгон у поворота.",
    ),
    Experiment(
        "mechanics.relative-motion", "Проверить закон сложения скоростей на переправе и найти курс, при котором лодку не сносит.",
        ("Поставьте «Скорость лодки» 2 м/с, «Скорость течения» 0, «Ширина реки» 120 м, «Курс против течения» 0°. "
         "Нажмите «Запустить» и запишите результат.",
         "Меняйте только «Скорость течения»: 0,5; 1; 1,5; 2; 2,5 и 3 м/с. Записывайте время и снос. Меняется ли время?",
         "Постройте график сноса от скорости течения. Его наклон в секундах сравните со временем переправы.",
         "Поставьте «Скорость течения» 1 м/с и увеличивайте «Курс против течения» по 5°. Найдите угол, при котором снос равен нулю.",
         "Верните курс 0° и поставьте «Скорость лодки» 4 м/с. Во сколько раз изменились время и снос?"),
        (Quantity("v", "v′", "м/с"), Quantity("u", "u", "м/с"), Quantity("d", "ширина", "м"), Quantity("beta", "курс", "°"),
         Quantity("t", "время", "с", 0.005), Quantity("drift", "снос", "м", 0.005),
         Quantity("vb", "v от берега", "м/с", 0.005)),
        "Почему при курсе 0° течение не меняет время переправы? При каком условии лодка вообще может попасть точно напротив старта?",
        (("u", "x"), ("drift", "x")),
        (Parameter("v", "Скорость лодки", "м/с", 1.5, 5, 2, 0.5), Parameter("u", "Скорость течения", "м/с", 0, 3, 1, 0.25),
         Parameter("d", "Ширина реки", "м", 60, 200, 120, 20),
         Parameter("beta", "Курс против течения", "°", 0, 60, 0, 5)),
        crossing, axis_labels=("вдоль берега x, м", "поперёк реки y, м"),
        scene="Вид сверху, белые линии — берега, голубые точки плывут вместе с водой. Белый кружок — лодка, за ней "
              "тянется след. Фиолетовый кружок — плот, который просто несёт течение. Стрелки у лодки: голубая — "
              "скорость v′ относительно воды, зелёная — скорость течения u, жёлтая — их сумма v относительно берега. "
              "На нижнем графике видно, как растут оба смещения лодки, белая черта отмечает текущий момент.",
        idea="Проверяем закон v = v′ + u. При курсе 0° собственная скорость лодки направлена строго поперёк реки, а "
             "течение — строго вдоль. Каждое движение идёт независимо, поэтому снос равен u·t, где t = d/v′. График "
             "сноса от u — прямая из начала координат, а её наклон и есть время переправы. Обратите внимание на "
             "фиолетовый пунктир: с плота кажется, что лодка всё время уходит по одному и тому же направлению.",
        explanation="При v′ = 2 м/с и ширине 120 м переправа занимает 60 с при любом течении, и наклон графика тоже 60 с. "
                    "Течение направлено вдоль берега и поперёк реки лодку не двигает. При 4 м/с время и снос вдвое меньше: "
                    "30 с и 30 м при u = 1 м/с.\n\nСнос исчезает при курсе 30°: проекция v′ против течения равна "
                    "2·sin 30° = 1 м/с и гасит его. Платой становится время: 69 с вместо 60. Попасть точно напротив можно, "
                    "только если лодка быстрее течения. Типичная ошибка — складывать модули: скорость от берега здесь не "
                    "3 м/с, а корень из суммы квадратов, 2,24 м/с. В модели течение одинаково по всей ширине реки.",
    ),
    Experiment(
        "mechanics.momentum", "Проверить, что импульс силы равен изменению импульса тела, и выяснить, как подушка уменьшает силу удара.",
        ("Поставьте «Масса саней» 70 кг, «Скорость до удара» 10 м/с, «Длительность удара» 100 мс, «Отскок» 0. "
         "Нажмите «Запустить» и запишите результат.",
         "Меняйте только «Длительность удара»: 10, 20, 30, 50 и 150 мс. Каждый раз записывайте среднюю силу.",
         "Постройте график средней силы от 1/Δt. Наклон в кН·мс, то есть в кг·м/с, сравните с импульсом саней mv.",
         "Верните 100 мс и вдвое увеличьте «Скорость до удара», затем верните её и вдвое уменьшите «Масса саней». Как изменилась сила?",
         "Поставьте 70 кг, 10 м/с и «Отскок» 0,5. Почему сила стала больше, хотя сани те же?"),
        (Quantity("m", "m", "кг"), Quantity("v", "v", "м/с"), Quantity("dt", "Δt", "мс"), Quantity("e", "отскок"),
         Quantity("F", "F средняя", "кН", 0.01), Quantity("Fmax", "F наибольшая", "кН", 0.01),
         Quantity("dp", "|Δp|", "кг·м/с", 0.005), Quantity("depth", "сжатие", "см", 0.01)),
        "Подушка безопасности не меняет импульс, который нужно погасить. Почему же она спасает?",
        (("dt", "1/x"), ("F", "x")),
        (Parameter("m", "Масса саней", "кг", 30, 100, 70, 5), Parameter("v", "Скорость до удара", "м/с", 2, 20, 10, 1),
         Parameter("dt", "Длительность удара", "мс", 10, 150, 100, 5), Parameter("e", "Отскок", "", 0, 0.5, 0, 0.1)),
        impact, axis_labels=("x, м", ""),
        scene="Голубые сани с манекеном едут к белой стене. Перед стеной стоит фиолетовая подушка: чем она мягче, тем "
              "дольше длится удар. Зелёная стрелка — импульс саней, жёлтая — сила со стороны подушки, её длина показана "
              "в долях наибольшей силы этого удара. На нижнем графике жёлтая линия — сила в каждый момент, голубая — "
              "средняя сила. Белая черта отмечает текущий момент.",
        idea="Импульс силы равен изменению импульса: F·Δt = |Δp|. Меняем только длительность удара, а погасить нужно один "
             "и тот же импульс mv. Тогда средняя сила обратно пропорциональна Δt, и график F от 1/Δt — прямая. Её наклон "
             "равен |Δp|. На нижнем графике это площадь под жёлтой линией: площадь под голубой точно такая же.",
        explanation="Для саней 70 кг при скорости 10 м/с наклон равен 700 кг·м/с, то есть mv. За 100 мс средняя сила "
                    "7 кН, за 10 мс уже 70 кН. Подушка не уменьшает импульс, она растягивает остановку: сани проходят "
                    "50 см вместо 5, и сила становится в 10 раз меньше.\n\nСила растёт пропорционально массе и скорости. "
                    "При отскоке 0,5 сани едут назад со скоростью 5 м/с, поэтому |Δp| = 70·(10 + 5) = 1050 кг·м/с, а сила "
                    "10,5 кН. Типичная ошибка — вычесть 5 из 10, забыв, что скорость сменила знак. Настоящая сила удара "
                    "меняется не так плавно, но площадь под графиком всё равно равна |Δp|.",
    ),
    Experiment(
        "mechanics.sound", "Измерить скорость звука по эху и проверить, как она зависит от температуры.",
        ("Поставьте «Расстояние до скалы» 50 м, «Температура воздуха» 20 °C, «Мощность сигнала» 1 Вт. Нажмите "
         "«Запустить» и запишите время эха.",
         "Меняйте только «Расстояние до скалы»: 20, 80, 120, 160 и 200 м. Записывайте время каждый раз.",
         "Постройте график s от t. Удвойте наклон — получится скорость звука.",
         "Оставьте 200 м и поставьте «Температура воздуха» −40 °C, затем 40 °C. Найдите обе скорости по формуле v = 2s/t.",
         "Верните 20 °C и уменьшайте «Расстояние до скалы» по 1 м от 25 м. Когда эхо перестаёт быть слышно отдельно?",
         "Сравните интенсивность эха при расстояниях 50 и 100 м."),
        (Quantity("s", "s", "м"), Quantity("T", "температура", "°C"), Quantity("P", "P", "Вт"),
         Quantity("t", "t эха", "с", 0.005), Quantity("I", "I эха", "мкВт/м²", 0.02)),
        "Почему наклон графика вдвое меньше скорости звука? Почему эхо от близкой стены не слышно отдельно?",
        (("t", "x"), ("s", "x")),
        (Parameter("s", "Расстояние до скалы", "м", 5, 200, 50, 1),
         Parameter("T", "Температура воздуха", "°C", -40, 40, 20, 5),
         Parameter("P", "Мощность сигнала", "Вт", 0.1, 2, 1, 0.1)),
        echo, axis_labels=("x, м", "y, м"),
        scene="Зелёная точка слева — это вы с источником короткого звука, белая черта справа — отвесная скала. Голубые "
              "дуги — звук, бегущий к скале, жёлтые — отражённый звук, то есть эхо. На нижнем графике голубая линия "
              "показывает, как далеко от вас находится звук: он доходит до скалы (серая линия) и возвращается. Белая "
              "черта отмечает текущий момент.",
        idea="Звук проходит расстояние до скалы дважды, туда и обратно: 2s = v·t. Поэтому s = (v/2)·t, и график s от t — "
             "прямая, наклон которой равен половине скорости звука. Чем дальше скала, тем меньше сказывается погрешность "
             "секундомера. Температуру меняем отдельно и смотрим, стало ли время эха другим при том же расстоянии.",
        explanation="При 20 °C наклон около 172 м/с, значит скорость звука примерно 343 м/с. Двойка нужна потому, что звук "
                    "проходит путь туда и обратно; забыть о ней — самая частая ошибка. На расстоянии 200 м эхо "
                    "возвращается за 1,31 с при −40 °C и за 1,13 с при 40 °C. Это 306 и 355 м/с, то есть около 0,6 м/с на "
                    "каждый градус.\n\nБлиже 18 м эхо приходит раньше чем через 0,1 с, и ухо сливает его с самим звуком. "
                    "Вдвое дальше скала — вчетверо слабее эхо: 8 и 2 мкВт/м² для 50 и 100 м, потому что энергия "
                    "распределяется по вчетверо большей сфере. В модели скала отражает весь звук, а ветра нет.",
    ),
    Experiment(
        "mechanics.circular-dynamics", "Найти наибольшую скорость автомобиля на повороте и выяснить, что даёт наклон дороги.",
        ("Поставьте «Дорога» Сухой асфальт, «Радиус поворота» 50 м, «Наклон полотна» 0°, «Масса автомобиля» 1 т. "
         "Нажмите «Запустить» и дождитесь заноса. Запишите скорость v макс.",
         "Меняйте только «Радиус поворота»: 20, 80, 120, 160 и 200 м. Каждый раз записывайте v макс.",
         "Постройте график v² макс от R. Наклон равен μg. Найдите по нему μ и сравните с подписью дороги.",
         "Верните 50 м и поставьте «Масса автомобиля» 20 т. Изменились ли скорость заноса и сила к центру?",
         "Поставьте «Наклон полотна» 10° и снова 1 т. Насколько выросла v макс?",
         "Выберите «Дорога» Гололёд при том же наклоне. Найдите v мин и объясните, почему ехать медленнее нельзя."),
        (Quantity("R", "R", "м"), Quantity("mu", "μ дороги"), Quantity("angle", "наклон", "°"), Quantity("m", "m", "т"),
         Quantity("vmax", "v макс", "м/с", 0.005), Quantity("vmin", "v мин", "м/с", 0.005),
         Quantity("a", "a к центру", "м/с²", 0.01), Quantity("F", "сила к центру", "кН", 0.01)),
        "Какая сила удерживает машину на окружности? Почему предельная скорость не зависит от массы?",
        (("R", "x"), ("vmax", "x²")),
        (Parameter("mu", "Дорога", "", 0, 1, 0.6, 1, ROADS), Parameter("R", "Радиус поворота", "м", 20, 200, 50, 10),
         Parameter("angle", "Наклон полотна", "°", 0, 15, 0, 1), Parameter("m", "Масса автомобиля", "т", 1, 20, 1, 1)),
        bend, axis_labels=("м", "м"),
        scene="Слева вид сверху: жёлтая машина медленно разгоняется по кольцевой дороге и в конце срывается в занос. "
              "Справа разрез дороги, центр поворота слева. Стрелки: красная — сила тяжести, голубая — реакция опоры N, "
              "зелёная — трение покоя. На нижнем графике зелёная линия — какое трение нужно при каждой скорости, красная — "
              "наибольшее возможное. Белая черта стоит на скорости, при которой они сравнялись.",
        idea="Чтобы машина ехала по окружности, сумма сил к центру должна равняться mv²/R. На горизонтальной дороге её "
             "создаёт только трение покоя, а оно не больше μmg. В момент заноса mv²/R = μmg, откуда v² макс = μgR. Поэтому "
             "график v² макс от R — прямая через начало координат. Её наклон μg даёт коэффициент трения.",
        explanation="На сухом асфальте наклон около 5,9 м/с², то есть μ = 5,9 : 9,81 = 0,6. При R = 50 м занос начинается "
                    "при 17,2 м/с (62 км/ч), на мокрой дороге при 12,1 м/с. Масса не важна: у машины 20 т нужная сила в 20 "
                    "раз больше (118 кН против 5,9), но во столько же раз больше и трение.\n\nПри наклоне 10° к центру "
                    "направлена и часть реакции опоры, v макс растёт до 20,6 м/с. На льду с тем же наклоном держаться можно "
                    "только от 6,1 до 11,7 м/с: медленная машина сползёт вниз. Ошибка — рисовать «центростремительную "
                    "силу» как ещё одну: это сумма реальных сил. После срыва колёса считаются заблокированными.",
    ),
    Experiment(
        "thermal.heat-engines", "Составить энергетический баланс двигателя и выяснить, как КПД зависит от нагрузки.",
        ("Поставьте «Двигатель» Бензиновый, «Полезная мощность» 10 кВт, «Время работы» 60 мин. Нажмите «Запустить» и "
         "запишите результат.",
         "Проверьте баланс: сложите работу A и теплоту Q₂ и сравните сумму с Q₁.",
         "Меняйте только «Полезная мощность»: 0, 2, 5, 15 и 20 кВт. Каждый раз записывайте результат.",
         "Постройте график Q₁ от A. Найдите по нему, сколько теплоты уходит за час, когда двигатель не совершает полезной работы.",
         "Сравните КПД при 2 и при 20 кВт. Когда двигатель работает выгоднее?",
         "Выберите «Двигатель» Дизельный, 10 кВт. На сколько меньше топлива он сжёг?"),
        (Quantity("P", "мощность", "кВт"), Quantity("t", "время", "мин"), Quantity("m", "топливо", "кг", 0.005),
         Quantity("Q1", "Q₁", "МДж", 0.005), Quantity("A", "A", "МДж", 0.005), Quantity("Q2", "Q₂", "МДж", 0.005),
         Quantity("eta", "КПД", "%", 0.005)),
        "Почему КПД растёт с нагрузкой, но никогда не достигает 100 %?",
        (("A", "x"), ("Q1", "x")),
        (Parameter("type", "Двигатель", "", 0, 1, 1.0, 1, (("Бензиновый", 1.0), ("Дизельный", 2.0))),
         Parameter("P", "Полезная мощность", "кВт", 0, 20, 10, 1), Parameter("t", "Время работы", "мин", 10, 120, 60, 10)),
        engine, axis_labels=("", ""),
        scene="Слева бак, уровень жёлтого топлива в нём падает. В центре двигатель с поршнем. Красные точки — теплота Q₁ "
              "от нагревателя, зелёные — работа A, которая идёт к генератору, голубые — теплота Q₂, отданная холодильнику, "
              "то есть воздуху. Чем гуще поток точек, тем больше мощность. На нижнем графике красная линия — теплота "
              "сгоревшего топлива, зелёная — полезная работа. Белая черта отмечает текущий момент.",
        idea="Энергия не исчезает: вся теплота топлива Q₁ делится на работу A и отданную теплоту Q₂. Часть топлива "
             "двигатель тратит даже без нагрузки, на трение и собственный ход. Поэтому график Q₁ от A — прямая, которая "
             "начинается не с нуля: высота её начала — расход на холостой ход, а наклон показывает, сколько теплоты "
             "нужно на каждый добавленный джоуль работы. КПД равен A/Q₁.",
        explanation="За час бензиновый двигатель при 10 кВт получает 144 МДж, совершает работу 36 МДж и отдаёт 108 МДж. КПД "
                    "25 %. Прямая Q₁ от A начинается с 54 МДж, её наклон 2,5: столько джоулей теплоты нужно на каждый "
                    "добавленный джоуль работы.\n\nПри 2 кВт КПД всего 10 %, а при 20 кВт почти 31 %: расход на холостой "
                    "ход один и тот же, но приходится на большую работу. Даже без трения КПД не стал бы 100 %: газ нужно "
                    "охлаждать, чтобы вернуть поршень. Дизельный двигатель сжёг 2,7 кг вместо 3,1. Типичная ошибка — "
                    "считать Q₂ поломкой. Числа здесь модельные, но близки к настоящим; у реальных двигателей прямая "
                    "немного искривлена.",
    ),
    Experiment(
        "thermal.solids", "Определить тип кристаллической решётки металла: взвесить одну ячейку и сосчитать в ней атомы.",
        ("Поставьте «Металл» Алюминий, «Температура» 20 °C. Нажмите «Запустить», рассмотрите ячейку со всех сторон и "
         "запишите результат.",
         "Выбирайте «Металл» Медь, Серебро, Золото и Свинец. Все они построены одинаково. Записывайте каждый раз.",
         "Постройте график массы ячейки от молярной массы. Умножьте наклон на 0,602 — получится число атомов N в ячейке.",
         "Удалите старые строки журнала и повторите измерения для натрия, железа и вольфрама. Какое N получилось?",
         "Выберите «Металл» Полоний и сравните массу его ячейки с массой одного атома, 209 : 0,602 = 347 единиц.",
         "Верните алюминий и измените «Температура» от −100 до 80 °C. Что меняется: ребро, плотность или масса ячейки?"),
        (Quantity("M", "M", "г/моль"), Quantity("T", "температура", "°C"), Quantity("a", "ребро a", "пм", 0.0005),
         Quantity("rho", "ρ", "г/см³", 0.003), Quantity("mc", "масса ячейки", "·10⁻²⁴ г", 0.004)),
        "На рисунке в ячейке меди видно 14 атомов. Почему опыт даёт только 4?",
        (("M", "x"), ("mc", "x")),
        (Parameter("M", "Металл", "", 0, 1, 26.98, 1, METAL_CHOICES),
         Parameter("T", "Температура", "°C", -100, 80, 20, 20)),
        unit_cell, axis_labels=("пм", "пм"),
        scene="Медленно вращается одна кубическая ячейка кристалла. Голубые шары — атомы в вершинах, жёлтые — в центрах "
              "граней или в центре куба. Атомы дрожат: чем горячее, тем сильнее. Зелёный отрезок показывает длину ребра a "
              "в пикометрах. Внизу три прямые: какой была бы масса ячейки при 1, 2 и 4 атомах. Зелёная точка — ваш "
              "образец, белая черта отмечает его молярную массу.",
        idea="Ребро ячейки a измеряют рентгеновскими лучами, а плотность ρ — весами и мензуркой. Масса ячейки равна ρa³. "
             "С другой стороны, она равна N·M/N_A: N атомов по M/N_A каждый. Поэтому для металлов с одинаковой решёткой "
             "масса ячейки растёт пропорционально M. Наклон прямой равен N/N_A. В единицах 10⁻²⁴ г на г/моль это N/0,602.",
        explanation="Для алюминия, меди, серебра, золота и свинца наклон около 6,64, и N = 6,64·0,602 = 4: решётка "
                    "гранецентрированная. Для натрия, железа и вольфрама наклон около 3,32, N = 2: объёмноцентрированная. У "
                    "полония N = 1.\n\nНа рисунке 14 атомов меди, но атом в вершине делят 8 ячеек, а атом на грани — 2: "
                    "8/8 + 6/2 = 4. Сосчитать все видимые атомы — типичная ошибка. При нагревании ребро растёт, плотность "
                    "падает, а масса ячейки не меняется: атомов в ней столько же. Использованы справочные a и ρ. У "
                    "аморфного тела такой ячейки нет, и для него опыт невозможен.",
    ),
    Experiment(
        "electro.current", "Измерить силу тока по прошедшему заряду и выяснить, как быстро движутся электроны в проводе.",
        ("Поставьте «Сила тока» 1 А, «Время» 60 с, «Сечение провода» 1 мм², «Напряжение на лампе» 6 В. Нажмите "
         "«Запустить» и сравните ток до лампы и после неё. Запишите результат.",
         "Меняйте только «Время»: 20, 100, 160, 200 и 300 с. Записывайте прошедший заряд.",
         "Постройте график q от t. Сравните наклон с показанием амперметров.",
         "Верните 60 с и поставьте «Напряжение на лампе» 12 В. Что изменилось: заряд или работа поля?",
         "Поставьте 6 В и увеличьте «Сечение провода» до 4 мм². Как изменились густота электронов, их скорость и заряд?"),
        (Quantity("I", "I", "А"), Quantity("t", "t", "с"), Quantity("S", "S", "мм²"), Quantity("U", "U", "В"),
         Quantity("q", "заряд q", "Кл", 0.01), Quantity("N", "электронов", "·10¹⁸"),
         Quantity("A", "работа поля A", "Дж", 0.01), Quantity("v", "скорость электронов", "мм/с")),
        "Лампа расходует ток или что-то другое? Почему она загорается сразу, если электроны ползут так медленно?",
        (("t", "x"), ("q", "x")),
        (Parameter("I", "Сила тока", "А", 0.2, 3, 1, 0.1), Parameter("t", "Время", "с", 10, 300, 60, 10),
         Parameter("S", "Сечение провода", "мм²", 0.5, 4, 1, 0.5),
         Parameter("U", "Напряжение на лампе", "В", 1, 12, 6, 0.5)),
        current, axis_labels=("", ""),
        scene="Замкнутая цепь: внизу батарейка, вверху лампа (жёлтый круг с крестом). Зелёные точки — электроны в синем "
              "проводе, голубая стрелка — направление тока, электроны движутся навстречу ей. Числа над проводом — "
              "показания амперметров до лампы и после. Красная черта слева — сечение, через которое считают заряд. На "
              "нижнем графике этот заряд растёт со временем, белая черта отмечает текущий момент.",
        idea="Сила тока — это заряд, который проходит через сечение провода за одну секунду: I = q/t. Если ток постоянный, "
             "заряд растёт равномерно, и график q от t — прямая из начала координат. Её наклон и есть сила тока. "
             "Напряжение показывает другое: сколько джоулей работы совершает поле, перенося через лампу каждый кулон.",
        explanation="При токе 1 А за 60 с проходит 60 Кл, наклон графика 1 Кл/с = 1 А. Это около 375·10¹⁸ электронов. До и "
                    "после лампы ток одинаков: лампа расходует не заряд, а энергию. При 6 В поле совершает работу 360 Дж, "
                    "при 12 В уже 720 Дж, хотя заряд прежний.\n\nВ проводе 1 мм² электроны ползут со скоростью всего "
                    "0,073 мм/с. В проводе 4 мм² их вчетверо больше, и они движутся вчетверо медленнее: заряд за минуту тот "
                    "же. Лампа загорается сразу, потому что поле приводит в движение все электроны цепи почти одновременно. "
                    "Скорость рассчитана для меди, где 8,5·10²⁸ свободных электронов в 1 м³.",
    ),
    Experiment(
        "electro.joule", "Проверить закон Джоуля — Ленца: измерить теплоту двух спиралей по нагреванию воды.",
        ("Поставьте «Соединение» Последовательное, «Напряжение источника» 12 В, «Сопротивление спирали 1» 4 Ом, "
         "«Сопротивление спирали 2» 8 Ом, «Время» 5 мин. Нажмите «Запустить» и запишите результат.",
         "Меняйте только «Напряжение источника»: 9, 6 и 3 В. Записывайте ток I₁ и теплоту Q₁.",
         "Выберите «Соединение» Параллельное и повторите измерения при 3, 6, 9 и 12 В.",
         "Постройте график Q₁ от I₁². Наклон в кДж/А² умножьте на 1000 и сравните с R₁·t, где t = 300 с.",
         "По записям при 12 В сравните Q₁ и Q₂. Какая спираль греет сильнее при последовательном соединении, а какая при параллельном?"),
        (Quantity("U", "U", "В"), Quantity("R1", "R₁", "Ом"), Quantity("R2", "R₂", "Ом"), Quantity("t", "t", "мин"),
         Quantity("I1", "I₁", "А", 0.005), Quantity("Q1", "Q₁", "кДж", 0.01),
         Quantity("I2", "I₂", "А", 0.005), Quantity("Q2", "Q₂", "кДж", 0.01)),
        "Ток вырос вдвое. Во сколько раз больше теплоты выделит спираль? Почему спираль плитки горячая, а шнур почти холодный?",
        (("I1", "x²"), ("Q1", "x")),
        (Parameter("mode", "Соединение", "", 0, 1, 1.0, 1, (("Последовательное", 1.0), ("Параллельное", 2.0))),
         Parameter("U", "Напряжение источника", "В", 1, 12, 12, 1),
         Parameter("R1", "Сопротивление спирали 1", "Ом", 2, 12, 4, 1),
         Parameter("R2", "Сопротивление спирали 2", "Ом", 2, 12, 8, 1), Parameter("t", "Время", "мин", 1, 10, 5, 1)),
        heaters, axis_labels=("", ""),
        scene="Два одинаковых стакана с водой, в каждом спираль: жёлтая 1 и голубая 2. Серые линии — провода, вверху "
              "источник. Красные столбики по краям — термометры. Красные точки — тёплые струйки: чем их больше, тем больше "
              "мощность спирали. На нижнем графике видно, как растёт температура воды в каждом стакане. Белая черта "
              "отмечает текущий момент.",
        idea="Теплота, которую выделила спираль, вся идёт на нагревание воды: Q = c·m·ΔT. Так её измеряет термометр, а ток "
             "показывает амперметр. По закону Джоуля — Ленца Q = I²Rt. Сопротивление и время не меняем, поэтому график Q₁ "
             "от I₁² — прямая из начала координат. Её наклон равен R₁·t и не зависит от того, как соединены спирали.",
        explanation="Все точки ложатся на одну прямую с наклоном 1,2 кДж/А², то есть 1200 Дж/А² = 4 Ом · 300 с. Ток вдвое "
                    "больше — теплоты вчетверо больше.\n\nПри последовательном соединении и 12 В ток общий, 1 А. Спираль "
                    "1 даёт 1,2 кДж, а спираль 2 вдвое больше, 2,4 кДж: у неё больше сопротивление. При параллельном "
                    "соединении всё наоборот: 10,8 и 5,4 кДж, потому что через меньшее сопротивление идёт больший ток. "
                    "Шнур и спираль плитки соединены последовательно, но сопротивление шнура в сотни раз меньше, поэтому он "
                    "почти не греется. Ошибка — считать, что большее сопротивление всегда греет сильнее. В модели стакан не "
                    "теряет тепло, а сопротивление не меняется при нагревании.",
    ),
    Experiment(
        "electro.ampere-lorentz", "Измерить силу Ампера динамометром и определить по ней индукцию магнитного поля.",
        ("Поставьте «Магнит» № 2, «Сила тока» 0 А, «Длина провода в поле» 10 см, «Угол между проводом и полем» 90°. "
         "Запишите показания: это вес рамки.",
         "Поставьте «Сила тока» 1 А и нажмите «Запустить». Затем повторите для 2, 3, 4 и 5 А и записывайте каждый раз.",
         "Постройте график силы F от тока I. Наклон в мН/А разделите на 1000 и на длину 0,1 м. Получится индукция B в теслах.",
         "Поставьте «Сила тока» −3 А. Куда теперь направлена сила?",
         "При токе 4 А меняйте «Угол между проводом и полем»: 90°, 30° и 0°. Во сколько раз изменилась сила?",
         "Определите тем же способом индукцию магнитов № 1 и № 3. Перед каждой серией удаляйте старые строки журнала."),
        (Quantity("magnet", "магнит", named=True), Quantity("I", "I", "А"), Quantity("l", "l", "см"), Quantity("angle", "α", "°"),
         Quantity("P", "динамометр", "мН", 0.001), Quantity("F", "сила Ампера", "мН", 0.01)),
        "Почему сила исчезает, когда провод направлен вдоль линий поля? При каком токе рамка с магнитом № 2 ничего бы не весила?",
        (("I", "x"), ("F", "x")),
        (Parameter("magnet", "Магнит", "", 0, 1, 2.0, 1, (("№ 1", 1.0), ("№ 2", 2.0), ("№ 3", 3.0))),
         Parameter("I", "Сила тока", "А", -5, 5, 3, 0.5), Parameter("l", "Длина провода в поле", "см", 2, 10, 10, 1),
         Parameter("angle", "Угол между проводом и полем", "°", 0, 90, 90, 15)),
        balance, axis_labels=("см", "см"),
        scene="Жёлтый горизонтальный провод висит на рамке под пружинным динамометром. Голубые крестики — магнитное поле, "
              "направленное от вас. Жёлтая стрелка внизу — направление тока, зелёная — сила Ампера. Справа вид сверху: "
              "голубой пунктир — линия поля, жёлтый отрезок — провод под углом α к ней. На нижнем графике белая линия — "
              "показания динамометра после включения тока, серая — вес рамки без тока.",
        idea="На провод с током в магнитном поле действует сила F = BIl·sin α. Она направлена по вертикали, поэтому "
             "динамометр показывает не вес рамки, а разность веса и этой силы. Изменение показаний и есть сила Ампера. При "
             "постоянных длине и угле график F от I — прямая с наклоном B·l. Зная длину, находим индукцию поля.",
        explanation="Для магнита № 2 при l = 10 см и угле 90° наклон 30 мН/А, значит B = 0,03 : 0,1 = 0,30 Тл. У магнита "
                    "№ 1 получится 0,15 Тл, у № 3 — 0,45 Тл. При обратном токе сила направлена вниз, и динамометр "
                    "показывает больше веса.\n\nПри токе 4 А сила равна 120 мН под углом 90°, 60 мН под углом 30° и 0 "
                    "вдоль поля: важна лишь часть провода, перпендикулярная линиям. На рисунке это его видимая длина. "
                    "Рамка весит 392 мН, поэтому её вес исчез бы при 13 А. Ошибка — отсчитывать α от перпендикуляра к полю. "
                    "В модели поле однородно и действует только на заданный участок провода.",
    ),
)

"""First steps of the course: the scientific method, motion, mass, force, pressure, work, heat."""
import math

import numpy as np

from .classic import spring_shape
from .core import (
    BLUE, G, GREEN, GREY, RED, STILL, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap, Label,
    Line, Parameter, Quantity, Run, integrate,
)
from .mechanics_school import arrow
from .thermal_school import WATER_HEAT, box, comma
from .university import elliptic_k

WATER = "#2f5f9c"


def moving_box(x, y, width: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed outlines of a box whose lower edge has the middle at the moving point."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return (x[:, None] + width * np.array([-0.5, 0.5, 0.5, -0.5, -0.5]),
            y[:, None] + height * np.array([0, 0, 1, 1, 0]))


def fill(x0: float, x1: float, bottom: float, level, rows: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Dense strokes that colour a vessel up to a moving level; draw them with a thick line."""
    share = (np.arange(rows) + 0.5) / rows
    x = np.tile([x0, x1, np.nan], rows)
    y = np.repeat(bottom + (np.asarray(level)[:, None] - bottom) * share, 3, axis=1)
    return np.tile(x, (len(y), 1)), y


# Scientific method -------------------------------------------------------------------------

CONTROL = {"m": 100.0, "L": 25.0, "angle": 10.0}


def pendulum_period(length: float, degrees: float) -> float:
    """Exact period of a thread pendulum; the length is in metres."""
    return 4 * elliptic_k(math.sin(math.radians(degrees) / 2)) * math.sqrt(length / G)


def hypotheses(p) -> Run:
    """Pendulum under test beside a control one that never changes."""
    t = np.linspace(0, 8, 401)
    bodies, lines, curves = [], [], []
    for values, pivot, color, name in ((CONTROL, -1.35, BLUE, "контрольный"), (p, 0.45, YELLOW, "ваш")):
        length = values["L"] / 100
        start = math.radians(values["angle"])
        angle = integrate(lambda s: np.array([s[1], -G / length * math.sin(s[0])]), np.array([start, 0.0]), t)[:, 0]
        x, y = pivot + length * np.sin(angle), -length * np.cos(angle)
        lines.append(Line(np.column_stack([0 * t + pivot, x]), np.column_stack([0 * t, y]), WHITE))
        lines.append(Line(np.full(2, pivot), np.array([0, -length]), dash=True))
        bodies.append(Body(x, y, color, round(18 * (values["m"] / 100) ** (1 / 3))))
        curves.append(Curve(f"отклонение: {name}, °", np.degrees(angle), color))
    changed = [name for key, name in (("m", "масса"), ("L", "длина"), ("angle", "угол")) if p[key] != CONTROL[key]]
    return Run(
        t, {"T": pendulum_period(p["L"] / 100, p["angle"])},
        bodies=bodies, lines=[Line(np.array([-1.9, 2.0]), np.zeros(2), WHITE, 4), *lines],
        labels=[Label("контрольный", -1.35, 0.13, BLUE), Label("ваш маятник", 0.45, 0.13, YELLOW)],
        curves=curves, view=((-1.9, 2.1), (-2.15, 0.25)), playback=8,
        note="Маятники одинаковы. Измените что-нибудь одно." if not changed else
        f"От контрольного отличается только {changed[0]}: сравнение честное." if len(changed) == 1 else
        f"Отличаются сразу {' и '.join([', '.join(changed[:-1]), changed[-1]])}: "
        "по одному сравнению с контрольным причину не назвать.",
    )


# Average speed -----------------------------------------------------------------------------

def average_speed(p) -> Run:
    """Car that changes speed once, beside two cars with constant speeds. Kilometres and hours."""
    v1, v2, way, stop = p["v1"], p["v2"], p["s"], p["stop"] / 60
    first = way / 2 if p["mode"] == 0 else way * v1 / (v1 + v2)
    turn = first / v1
    total = turn + stop + (way - first) / v2
    mean, half = way / total, (v1 + v2) / 2
    t = np.linspace(0, max(total, way / half), 400)
    car = np.interp(t, [0, turn, turn + max(stop, 1e-9), total + 1e-9], [0, first, first, way])
    even, naive = np.minimum(mean * t, way), np.minimum(half * t, way)
    edges = np.array([-0.06, 1.06]) * way
    return Run(
        t, {"t": total},
        bodies=[Body(car, 0 * t + 3, YELLOW, 22), Body(even, 0 * t + 2, BLUE, 18), Body(naive, 0 * t + 1, GREY, 18)],
        lines=[*(Line(edges, np.full(2, y - 0.17), GREY, 1) for y in (1, 2, 3)),
               Line(np.zeros(2), np.array([0.6, 3.6]), WHITE), Line(np.full(2, way), np.array([0.6, 3.6]), WHITE),
               Line(np.full(2, first), np.array([2.83, 3.4]), GREEN, 2, dash=True)],
        labels=[Label(f"{comma(v1)} км/ч до черты, {comma(v2)} км/ч после неё", way / 2, 3.65, YELLOW),
                Label("постоянная скорость, равная средней", way / 2, 2.42, BLUE),
                Label("постоянная скорость, равная полусумме", way / 2, 1.42, GREY),
                Label("старт", 0, 0.42), Label("финиш", way, 0.42)],
        curves=[Curve("путь вашей машины, км", car, YELLOW), Curve("путь синей машины, км", even, BLUE)],
        curve_axis="t, ч", view=((-0.1 * way, 1.1 * way), (0.15, 4)), playback=8,
        note=("Движение равномерное: средняя скорость совпадает со скоростью машины."
              if v1 == v2 and not stop else "Жёлтая и синяя машины всегда приезжают одновременно.")
        + (" Остановка показана на границе участков." if stop else "") + " Показ ускорен.",
    )


# Inertia -----------------------------------------------------------------------------------

EMPTY_CART = 1.2  # kg, the reader has to find it
SPRING = 200.0  # N/m
SPRING_LENGTH = 0.3  # m


def spring_carts(p) -> Run:
    """Two resting carts pushed apart by a compressed light spring without friction."""
    m1, m2, squeeze = p["m1"], EMPTY_CART + p["load"], p["d"] / 100
    omega = math.sqrt(SPRING * (m1 + m2) / (m1 * m2))
    apart = squeeze * omega
    v1, v2 = apart * m2 / (m1 + m2), apart * m1 / (m1 + m2)
    end = 1.15 / max(v1, v2)
    t = np.linspace(0, end, 400)
    pushed = np.minimum(omega * t, math.pi / 2)
    grown = squeeze * (1 - np.cos(pushed)) + apart * np.maximum(0, t - math.pi / 2 / omega)
    speed = apart * np.sin(pushed)
    gap = (SPRING_LENGTH - squeeze) / 2
    left = -gap - grown * m2 / (m1 + m2)
    right = gap + grown * m1 / (m1 + m2)
    wide = 0.4
    shift, coil = spring_shape(0, 1, width=0.045, turns=7)
    stretch = np.minimum(SPRING_LENGTH, right - left)
    lines = [Line(np.array([-2, 2]), np.zeros(2), WHITE, 3),
             Line(np.full(2, -gap), np.array([0, 0.5]), dash=True), Line(np.full(2, gap), np.array([0, 0.5]), dash=True),
             Line(left[:, None] + stretch[:, None] * coil, np.tile(0.15 + shift, (len(t), 1)), GREEN),
             Line(*moving_box(left - wide / 2, 0.06, wide, 0.18), BLUE, 4),
             Line(*moving_box(right + wide / 2, 0.06, wide, 0.18), YELLOW, 4)]
    for i in range(round(p["load"] / 0.5)):
        spot = right + wide / 2 + 0.13 * (i % 3 - 1)
        lines.append(Line(*moving_box(spot, 0.25 + 0.09 * (i // 3), 0.11, 0.075), WHITE, 2))
    return Run(
        t, {"v1": v1, "v2": v2, "ratio": v1 / v2},
        bodies=[Body(x + side, 0 * t + 0.03, GREY, 9) for x in (left - wide / 2, right + wide / 2) for side in (-0.12, 0.12)],
        lines=lines,
        labels=[Label(f"эталон {comma(m1, 1)} кг", -0.95, 0.62, BLUE),
                Label("тележка неизвестной массы" + (f" + гири {comma(p['load'], 1)} кг" if p["load"] else ""), 0.8, 0.62, YELLOW)],
        curves=[Curve("скорость эталона, м/с", speed * m2 / (m1 + m2), BLUE),
                Curve("скорость второй тележки, м/с", speed * m1 / (m1 + m2), YELLOW)],
        view=((-1.75, 1.75), (-0.12, 0.75)), playback=4,
        note="Нить пережигают в начальный момент. Трения нет, пружина лёгкая. Показ замедлен."
        if end < 4 else "Нить пережигают в начальный момент. Трения нет, пружина лёгкая.",
    )


# Density -----------------------------------------------------------------------------------

SAMPLES = (("Образец А", 1), ("Образец Б", 2), ("Образец В", 3), ("Образец Г, внутри полость", 4), ("Образец Д", 5))
# Density of the substance, g/cm³, and the volume of the hidden cavity, cm³.
SAMPLE_DATA = {1: (2.7, 0.0), 2: (7.8, 0.0), 3: (11.3, 0.0), 4: (8.9, 10.0), 5: (0.6, 0.0)}
SIZES = (15.0, 20.0, 24.0, 29.0, 33.0, 38.0, 43.0, 48.0)  # cm³
BASE = 20.0  # cm², inner cross-section of the measuring cylinder


def displacement(p) -> Run:
    """Weighing a stone and lowering it into a measuring cylinder. Centimetres and grams."""
    density, cavity = SAMPLE_DATA[int(p["body"])]
    volume, before = SIZES[int(p["size"]) - 1], p["V0"]
    mass = density * (volume - cavity)
    size = (6 * volume / math.pi) ** (1 / 3)
    radius = math.sqrt(BASE / math.pi)
    floats = mass < volume
    depth = np.linspace(0, size, 400)
    pushed = math.pi * depth**2 * (1.5 * size - depth) / 3  # volume of the wet segment of a ball
    if floats:
        keep = pushed <= mass
        depth, pushed = np.append(depth[keep], np.interp(mass, pushed, depth)), np.append(pushed[keep], mass)
    levels = (before + pushed) / BASE
    t = np.linspace(0, 4, 200)
    stop = levels[-1] - depth[-1] if floats else 0.1
    bottom = 14 + (stop - 14) * (1 - np.cos(np.pi * np.minimum(t / 3, 1))) / 2
    level = np.interp(-bottom, depth - levels, levels)
    after = before + pushed[-1]
    turn = np.linspace(0, 2 * math.pi, 40)
    rough = 1 + 0.04 * np.sin(3 * turn + 1) + 0.03 * np.sin(5 * turn)
    stone_x, stone_y = size / 2 * rough * np.cos(turn), size / 2 * (1 + rough * np.sin(turn))
    marks = range(0, 251, 50)
    return Run(
        t, {"V1": float(after), "V": None if floats else volume, "m": mass},
        lines=[Line(*fill(-radius, radius, 0, level), WATER, 9),
               Line(np.array([-radius, radius]), np.column_stack([level, level]), BLUE, 2),
               Line(np.array([-radius, -radius, radius, radius]), np.array([13.2, 0, 0, 13.2]), WHITE, 3),
               *(Line(np.array([-radius, -radius + 0.7]), np.full(2, v / BASE), WHITE, 1) for v in marks),
               Line(np.array([radius, radius + 0.9]), np.full(2, before / BASE), GREEN, 2, dash=True),
               Line(np.column_stack([0 * t, 0 * t]), np.column_stack([bottom + size, 0 * t + 20])),
               Line(np.tile(stone_x, (len(t), 1)), bottom[:, None] + stone_y, YELLOW, 4),
               Line(*box(8.2, 13.8, 0, 2), WHITE, 3), Line(np.array([7.8, 14.2]), np.full(2, 2.3), WHITE, 4),
               Line(11 + stone_x, 2.45 + stone_y, YELLOW, 4)],
        labels=[*(Label(str(v), -radius - 1.0, v / BASE, GREY) for v in marks),
                Label("мл", -radius - 1.0, 13.6, GREY),
                Label(f"до: {comma(before)} мл", radius + 2.7, before / BASE, GREEN),
                Label(f"{comma(mass, 1)} г", 11, 1, WHITE), Label("весы", 11, 9, WHITE),
                Label("мензурка", -7.5, 6.5, WHITE)],
        curves=[Curve("уровень воды, мл", BASE * level, BLUE)],
        view=((-11, 16), (-0.7, 14.5)), playback=4,
        note=f"Образец плавает и вытесняет только {comma(after - before, 1)} мл воды. "
             "Это не весь его объём, поэтому V не определить." if floats else
        "Образец погружён целиком: вода поднялась на его объём. Один миллилитр равен 1 см³.",
    )


# Force of gravity --------------------------------------------------------------------------

WORLDS = (("Земля", 9.81), ("Луна", 1.62), ("Марс", 3.71), ("Планета X (выдуманная)", 6.0))


def dynamometers(p) -> Run:
    """Weight on a spring balance on another planet beside the same weight on the Earth."""
    mass, g, hand = p["m"], p["g"], p["N"]
    weight = mass * g
    shown = max(0.0, weight - hand)
    rests = hand >= weight
    lines = [Line(np.array([-15, 15]), np.zeros(2), WHITE, 4)]
    labels = []
    height = 1.1 + 1.0 * (mass / 2) ** (1 / 3)
    for x, force, pull, color, name in ((-8, mass * G, mass * G, BLUE, "Земля, без руки"),
                                        (6, shown, weight, YELLOW, "Земля" if g == G else "выбранная планета")):
        end = -2 - 0.3 * force
        lines += [Line(*spring_shape(0, end, x, 0.45, 9), WHITE, 2), Line(*box(x - height / 2, x + height / 2, end - height, end), color, 4),
                  Line(*arrow(x, end - height, 0, -0.2 * pull, min(0.7, 0.1 * pull)), color, 4),
                  Line(np.array([x + 1.5, x + 1.5]), np.array([-2, -8]), GREY, 1),
                  Line(np.array([x + 0.5, x + 1.5]), np.full(2, end), color, 2)]
        lines += [Line(np.array([x + 1.5, x + 1.9]), np.full(2, -2 - 0.3 * f), GREY, 1) for f in range(0, 21, 5)]
        labels += [Label(str(f), x + 2.6, -2 - 0.3 * f, GREY) for f in range(0, 21, 5)]
        labels += [Label("Н", x + 2.6, -1.0, GREY), Label(name, x, 0.75, color)]
    if hand:
        lines.append(Line(*arrow(6 - 1.6, end - height - 0.2 * min(hand, weight), 0, 0.2 * min(hand, weight),
                                 min(0.5, 0.1 * weight)), GREEN, 4))
        labels.append(Label("рука", 6 - 3.2, end - height - 0.1 * min(hand, weight), GREEN))
    masses = np.linspace(0, 2, 41)
    return Run(
        STILL, {"F": shown},
        lines=lines, labels=labels,
        curves=[Curve("показание на Земле без руки, Н", G * masses, BLUE, masses),
                Curve("ваше показание, Н", np.array([shown]), YELLOW, np.array([mass]), True)],
        curve_axis="масса гири, кг", marker=mass, view=((-15, 15), (-14.5, 1.5)),
        note="Рука держит гирю целиком, пружина не растянута: динамометр показывает 0." if rests else
        "Рука помогает пружине: показание меньше силы тяжести на силу руки." if hand else
        "Гиря покоится: сила пружины уравновешивает силу тяжести.",
    )


# Pressure ----------------------------------------------------------------------------------

FOAM = 10.0  # cm, thickness
STIFFNESS = 5.0  # kPa for each centimetre of depth
WIDEST = 500.0  # cm²


def pressure_on_foam(p) -> Run:
    """The same load on two supports of different area standing on elastic foam."""
    force, area = p["m"] * G, p["S"]
    pressure = force / (area / 1e4)
    t = np.linspace(0, 2, 120)
    press = (1 - np.cos(np.pi * np.minimum(t / 1.5, 1))) / 2
    places = ((-14.0, WIDEST, BLUE), (13.0, area, YELLOW))
    depths = [force / s * 10 / STIFFNESS for _, s, _ in places]  # N/cm² = 10 kPa

    def sag(x):
        """Final depth of the surface; it returns to zero within a few centimetres of an edge."""
        return np.maximum.reduce([d * np.exp(-np.maximum(0, abs(x - x0) - s / 40) / 1.2)
                                  for (x0, s, _), d in zip(places, depths)])

    x = np.linspace(-31, 31, 621)
    grains_x, grains_y = (a.ravel() for a in np.meshgrid(np.linspace(-30, 30, 41), np.linspace(0.6, 9.4, 7)))
    lines = [Line(np.tile(x, (len(t), 1)), -press[:, None] * sag(x), "#c9a45c", 3),
             Line(np.array([-31, -31, 31, 31]), np.array([0, -FOAM, -FOAM, 0]), "#c9a45c", 2),
             Line(np.array([-31, 31]), np.zeros(2), dash=True)]
    for (x0, s, color), d in zip(places, depths):
        y = -d * press
        lines += [Line(*moving_box(0 * t + x0, y, s / 20, 6), color, 4),
                  Line(*moving_box(0 * t + x0, y + 6, 9, 5), WHITE, 3),
                  Line(*arrow(x0, y + 11.4 + 0.08 * force, 0 * t, 0 * t - 0.08 * force, 1.2), color, 3)]
    areas = np.linspace(50, 500, 181)
    return Run(
        t, {"S2": area / 1e4, "p": pressure, "d": 10 * depths[1]},
        lines=lines, clouds=[Cloud(np.tile(grains_x, (len(t), 1)),
                                   grains_y - FOAM - press[:, None] * sag(grains_x) * grains_y / FOAM, "#8a7040", 5)],
        labels=[Label(f"та же нагрузка, опора {comma(WIDEST)} см²", -15, 23, BLUE),
                Label(f"{comma(p['m'], 1)} кг на опоре {comma(area)} см²", 14, 23, YELLOW),
                Label("поролон", 0, -12, "#c9a45c")],
        curves=[Curve("давление, кПа", force * 10 / areas, YELLOW, areas)], curve_axis="площадь опоры, см²", marker=area,
        view=((-33, 33), (-13.5, 25)), playback=2,
        note="Длина стрелок показывает силу: она одинакова для обеих опор. Поролон условный: "
             "глубина следа пропорциональна давлению.",
    )


# Work and power ----------------------------------------------------------------------------

MOTORS = (("Двигатель № 1", 1), ("Двигатель № 2", 2), ("Двигатель № 3", 3))
MOTOR_POWER = {1: 60.0, 2: 150.0, 3: 300.0}
REFERENCE_POWER = 100.0


def motor_lift(p) -> Run:
    """Two motors lift equal loads steadily."""
    force, height = p["m"] * G, p["h"]
    power = MOTOR_POWER[int(p["motor"])]
    work = force * height
    ends = work / power, work / REFERENCE_POWER
    t = np.linspace(0, max(ends), 300)
    size = 0.4 + 0.5 * (p["m"] / 50) ** (1 / 3)
    lines = [Line(np.array([-3.4, 3.4]), np.full(2, 11.5), WHITE, 4), Line(np.array([-3.4, 3.4]), np.zeros(2), WHITE, 3),
             Line(np.array([-2.6, 2.6]), np.full(2, height), GREEN, 2, dash=True)]
    bodies, curves = [], []
    for x, end, color, name in ((-1.5, ends[1], BLUE, "работа эталона 100 Вт, Дж"),
                                (1.5, ends[0], YELLOW, "работа вашего двигателя, Дж")):
        y = height * np.minimum(t / end, 1)
        lines += [Line(np.full(2, x), np.column_stack([y + 1.6 * size, 0 * t + 11.1]), GREY, 2),
                  Line(*moving_box(0 * t + x, y, size, 1.6 * size), color, 5)]
        bodies.append(Body(0 * t + x, 0 * t + 11.1, color, 26))
        curves.append(Curve(name, work * np.minimum(t / end, 1), color))
    return Run(
        t, {"F": force, "v": height / ends[0], "t": ends[0], "A": work},
        bodies=bodies, lines=lines, curves=curves,
        labels=[Label("эталон 100 Вт", -1.5, 12.3, BLUE), Label(f"двигатель № {int(p['motor'])}", 1.5, 12.3, YELLOW),
                Label(f"h = {comma(height)} м", 0, min(height + 0.55, 10.5), GREEN)],
        view=((-3.4, 3.4), (-0.5, 13)), playback=float(np.clip(max(ends) / 5, 3, 10)),
        note="Грузы поднимаются равномерно, трения нет, разгон не учтён. Обе работы одинаковы, различается время. "
        + ("Показ ускорен." if max(ends) > 10 else ""),
    )


# Internal energy ---------------------------------------------------------------------------

LEAD_HEAT = 130.0  # J/(kg·K)
FLIP = 24  # frames for one turn of the tube
ROOM = 20.0


def shot_tube(p) -> Run:
    """Lead shot heated by falls in a turned tube, by a heater, or by both."""
    turns, heat, mass = p["n"], p["Q"], p["m"]
    work = turns * mass * G * 1.0  # the tube is one metre long
    capacity = LEAD_HEAT * mass
    shown = round(turns / 10)
    warm = 3 if heat else 0
    seconds = shown + warm or 2
    t = np.arange(seconds * FLIP + 1) / FLIP
    turn = np.minimum(np.floor(t), max(shown - 1, 0))
    part = np.clip(t - turn, 0, 1) if shown else 0 * t
    angle = np.pi * (turn + (1 - np.cos(np.pi * np.clip(part / 0.4, 0, 1))) / 2)
    if not shown:
        angle = 0 * t
    fallen = np.clip((part - 0.4) / 0.4, 0, 1) ** 2
    side = np.where(turn % 2, -1.0, 1.0) * (1 - 2 * fallen)
    if not shown:
        side = 0 * t + 1
    down = np.array([np.sin(angle), -np.cos(angle)])
    across = np.array([np.cos(angle), np.sin(angle)])
    rng = np.random.default_rng(4)
    heap, spread = rng.uniform(0, 1.5, 70), rng.uniform(-0.8, 0.8, 70)

    def place(along, sideways):
        return (down[0][:, None] * along + across[0][:, None] * sideways,
                down[1][:, None] * along + across[1][:, None] * sideways)

    grains = place(side[:, None] * (4.75 - heap), spread[None])
    tube = place(np.array([5.0, 5, -5, -5, 5])[None], np.array([-1.0, 1, 1, -1, -1])[None])
    by_work = work * np.clip(t / shown, 0, 1) if shown else 0 * t
    by_heat = heat * np.clip((t - shown) / warm, 0, 1) if warm else 0 * t
    rise = (by_work + by_heat) / capacity
    row, column = np.divmod(np.arange(25), 5)
    phase, pace = rng.uniform(0, 2 * np.pi, (2, 25)), rng.uniform(1.5, 2.5, (2, 25))
    swing = (0.1 + 0.022 * rise)[:, None]
    atoms = [16.5 + 1.7 * column + swing * np.sin(2 * np.pi * pace[0] * t[:, None] + phase[0]),
             -3.4 + 1.7 * row + swing * np.sin(2 * np.pi * pace[1] * t[:, None] + phase[1])]
    mark = lambda celsius: -5 + (celsius - ROOM) / 3
    lines = [Line(*tube, WHITE, 3), Line(np.full(2, 9.5), np.column_stack([0 * t - 5.6, mark(ROOM + rise)]), YELLOW, 9),
             *(Line(np.array([9.9, 10.4]), np.full(2, mark(v)), GREY) for v in (20, 30, 40, 50)),
             Line(*box(15, 24.8, -4.9, 4.9), GREY, 1)]
    if heat:
        lines.append(Line(np.linspace(-3.5, 3.5, 29), -6 + 0.35 * np.sin(np.arange(29) * np.pi / 2), RED, 3))
    return Run(
        t, {"A": work, "E": work + heat, "dt": (work + heat) / capacity},
        clouds=[Cloud(*grains, "#aeb8c8", 7), Cloud(*atoms, BLUE, 13)], lines=lines,
        labels=[*(Label(f"{v} °C", 11.9, mark(v), GREY) for v in (20, 30, 40, 50)),
                Label("атомы свинца (условно)", 19.9, 5.8, BLUE),
                *([Label("нагреватель", 0, -7.1, RED)] if heat else [])],
        curves=[Curve("нагрев дроби, °C", rise, YELLOW)], curve_axis="время показа, с",
        view=((-6.5, 25.5), (-7.8, 6.8)), playback=float(seconds),
        note=("Энергия не поступает: температура не меняется." if not (work or heat) else
              "Одно движение трубки на экране заменяет 10 настоящих переворотов. " if shown else
              "Трубка неподвижна, работает только нагреватель. ")
        + ("" if not (work or heat) else "Трубка не пропускает и не забирает тепло. Размах колебаний атомов усилен."),
    )


# Combustion --------------------------------------------------------------------------------

FUELS = (("Сухие дрова", 10.0), ("Спирт", 27.0), ("Антрацит", 30.0), ("Природный газ", 44.0), ("Бензин", 46.0))
BURNERS = (("Калориметр, потерь нет", 1), ("Горелка с защитой от ветра", 2), ("Открытая горелка", 3))
EFFICIENCY = {1: 1.0, 2: 0.5, 3: 0.3}
START = 20.0


def flame(t, x0: float, y0: float, width: float, height: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Flickering tongue of fire."""
    share = np.linspace(-1, 1, 21)
    shiver = np.sin(2 * np.pi * (2.3 + seed) * t)[:, None]
    tall = height * (0.88 + 0.12 * shiver)
    x = x0 + width / 2 * share + 0.12 * width * shiver * (1 - share**2)
    return x, y0 + tall * (1 - np.abs(share) ** 0.8) * np.ones((len(t), 1))


def burner(p) -> Run:
    """Burning of a weighed portion of fuel under or inside a vessel with water."""
    fuel, mass, water = p["q"], p["m"], p["M"]
    kind = int(p["burner"])
    heat = fuel * mass * EFFICIENCY[kind]  # kJ, because MJ/kg = kJ/g
    capacity = WATER_HEAT * water / 1000
    final = START + heat / capacity
    boils = final >= 100
    minutes = mass / 6  # 0.1 g/s
    t = np.linspace(0, minutes, 240)
    now = np.minimum(START + (final - START) * t / minutes, 100)
    level = 3 + 0.9 * water
    show = 8 * t / minutes  # seconds on the screen
    bar = 1 + now / 12.5
    lines = [Line(np.array([4, 4, 14, 14]), np.array([8.6, 3, 3, 8.6]), WHITE, 4),
             Line(np.full(2, 17.0), np.column_stack([0 * t + 0.6, bar]), RED, 9),
             *(Line(np.array([17.4, 17.9]), np.full(2, 1 + v / 12.5), GREY) for v in (0, 20, 40, 60, 80, 100))]
    if kind == 1:
        base = 3.4
        lines += [Line(*box(7.2, 10.8, 3.15, 4.65), WHITE, 3)]
        lines += [Line(*flame(show, 9, base, 1.6, 1.1, 0), YELLOW, 3), Line(*flame(show, 9, base, 0.8, 0.6, 1), RED, 3)]
    else:
        lines += [Line(*flame(show, 9, 0.7, 3.6, 2.1, 0), YELLOW, 3), Line(*flame(show, 9, 0.7, 1.8, 1.2, 1), RED, 3),
                  Line(np.array([7, 7.3, 10.7, 11, 7]), np.array([0.6, -0.4, -0.4, 0.6, 0.6]), WHITE, 3)]
        if kind == 2:
            lines += [Line(np.full(2, x), np.array([-0.4, 2.7]), GREEN, 5) for x in (4.6, 13.4)]
        for y in (0.7, 1.7) if kind == 3 else (1.2,):
            lines += [Line(*arrow(6 if s < 0 else 12, y, 1.6 * s if kind == 3 else 0.9 * s, 0.5, 0.4), GREY, 3) for s in (-1, 1)]
    return Run(
        t, {"rise": float(now[-1]) - START, "Q": None if boils else heat},
        heatmaps=[Heatmap(now[:, None, None] * np.ones((1, 2, 2)), (4, 14), (3, level), (-20, 200))],
        lines=lines,
        labels=[*(Label(f"{v} °C", 19.2, 1 + v / 12.5, GREY) for v in (0, 20, 40, 60, 80, 100)),
                Label(f"вода {comma(water, 1)} кг", 9, 9.1, BLUE),
                Label(f"топливо {comma(mass)} г", 9 if kind == 1 else 1.4, 2.4 if kind == 1 else 0.1, YELLOW),
                *([Label("потери", 1.4, 3.1, GREY)] if kind > 1 else [])],
        curves=[Curve("температура воды, °C", now, RED)], curve_axis="t, мин", playback=8,
        view=((-1.5, 20.8), (-0.9, 9.9)),
        note="Вода закипела раньше, чем сгорело топливо: по термометру полученную теплоту уже не найти. "
             "Возьмите больше воды или меньше топлива." if boils else
        "Q — теплота, которую получила вода: c·M·Δt. Топливо сгорает полностью, показ ускорен.",
    )


# Boiling -----------------------------------------------------------------------------------

def vapour_pressure(celsius):
    """Saturated vapour of water, kPa (reference equation of Wagner and Pruss)."""
    kelvin = np.asarray(celsius, float) + 273.15
    s = 1 - kelvin / 647.096
    total = (-7.85951783 * s + 1.84408259 * s**1.5 - 11.7866497 * s**3 + 22.6807411 * s**3.5
             - 15.9618719 * s**4 + 1.80122502 * s**7.5)
    return 22064 * np.exp(647.096 / kelvin * total)


TABLE_T = np.linspace(40, 140, 1001)
TABLE_P = vapour_pressure(TABLE_T)


def evaporation_heat(celsius: float) -> float:
    """Specific heat of evaporation of water, kJ/kg, from steam tables."""
    return float(np.interp(celsius, (60, 70, 80, 90, 100, 110, 120, 130),
                           (2357.7, 2333.0, 2308.0, 2282.5, 2256.4, 2229.6, 2202.1, 2173.7)))


def boiling_under_bell(p) -> Run:
    """Water that already boils at a chosen pressure and slowly turns into vapour."""
    outside, power, minutes = p["p"], p["N"], p["tau"]
    point = float(np.interp(outside, TABLE_P, TABLE_T))
    heat = power * 60 * minutes / 1000
    gone = heat / evaporation_heat(point)  # kg of the initial 1 kg
    t = np.linspace(0, minutes, 300)
    top = 5.4
    level = 0.4 + (top - 0.4) * (1 - gone * t / minutes)
    show = 8 * t[:, None] / minutes
    rng = np.random.default_rng(3)
    count = round(power / 14)
    x, start, pace = rng.uniform(-3.2, 3.2, count), rng.uniform(0, 1, count), rng.uniform(0.5, 0.9, count)
    way = (start + pace * show) % 1
    bubbles = Cloud(x + 0.12 * np.sin(9 * way + 6 * start), 0.7 + (level[:, None] - 1.0) * way, WHITE, 8)
    fly = (start + 0.35 * pace * show) % 1
    vapour = Cloud(np.tile(0.9 * x, (len(t), 1)), level[:, None] + 0.3 + (8.6 - level[:, None]) * fly, "#5b7396", 4)
    bar = lambda celsius: (celsius - 40) / 10
    arch = np.linspace(0, math.pi, 40)
    grid = np.linspace(40, 125, 200)
    return Run(
        t, {"tb": point, "Q": heat, "m": 1000 * gone},
        lines=[Line(*fill(-3.6, 3.6, 0.4, level), WATER, 8), Line(np.array([-3.6, 3.6]), np.column_stack([level, level]), BLUE, 2),
               Line(np.array([-3.7, -3.7, 3.7, 3.7]), np.array([7, 0.3, 0.3, 7]), WHITE, 3),
               Line(np.concatenate([[6], 6 * np.cos(arch), [-6]]), np.concatenate([[-0.6], 7 + 3 * np.sin(arch), [-0.6]]), GREY, 3),
               Line(np.linspace(-3.4, 3.4, 29), -0.2 + 0.2 * np.sin(np.arange(29) * math.pi / 2), RED, 3),
               Line(np.array([-7, 14]), np.full(2, -0.7), GREY, 3),
               Line(np.array([6, 7.6]), np.full(2, 5.0), GREY, 6),
               Line(np.full(2, 11.0), np.array([-0.3, bar(point)]), RED, 9),
               *(Line(np.array([11.4, 11.9]), np.full(2, bar(v)), GREY) for v in range(40, 141, 20))],
        clouds=[bubbles, vapour],
        labels=[*(Label(f"{v} °C", 13.2, bar(v), GREY) for v in range(40, 141, 20)),
                Label("насос", 8.6, 5.7, WHITE), Label(f"{comma(outside)} кПа", 8.6, 4.2, WHITE),
                Label(f"нагреватель {comma(power)} Вт", 0, -1.35, RED), Label("колокол", -7.9, 7.5, GREY)],
        curves=[Curve("давление насыщенного пара, кПа", vapour_pressure(grid), BLUE, grid),
                Curve("давление под колоколом, кПа", np.full(200, outside), GREY, grid)],
        curve_axis="температура, °C", marker=point, view=((-9.5, 14.5), (-1.9, 10.4)), playback=8,
        note="Отсчёт времени начат, когда вода уже закипела; вначале её было 1 кг. Насос поддерживает давление, "
             "потерь тепла нет. Мелкие точки над водой — условные молекулы невидимого пара.",
    )


EXPERIMENTS = (
    Experiment(
        "intro.science", "Проверить три гипотезы о том, от чего зависит период маятника, меняя каждый раз только одну величину.",
        ("Нажмите «Сбросить»: масса 100 г, длина 100 см, угол 10°. Нажмите «Запустить» и сравните ваш маятник с контрольным.",
         "Гипотеза 1: «период зависит от массы». Меняйте только «Масса груза»: 50, 100, 200, 500 г. Каждый раз нажимайте «Записать в журнал».",
         "Гипотеза 2: «период зависит от угла». Верните массу 100 г и запишите период при значениях «Угол отклонения» 5°, 10°, 20° и 45°.",
         "Гипотеза 3: «период зависит от длины». Удалите из журнала старые строки, верните угол 10° и запишите период при значениях «Длина нити» 25, 50, 75, 100 и 150 см.",
         "Постройте график T от √L: по горизонтали L с преобразованием √x. Предскажите по нему период для длины 200 см.",
         "Установите 200 см и проверьте своё предсказание."),
        (Quantity("m", "m", "г"), Quantity("L", "L", "см"), Quantity("angle", "угол", "°"), Quantity("T", "T", "с", 0.003)),
        "Какие гипотезы опыт опроверг, а какую подтвердил? Почему нельзя менять массу и длину одновременно?",
        (("L", "√x"), ("T", "x")),
        (Parameter("m", "Масса груза", "г", 50, 500, 100, 50), Parameter("L", "Длина нити", "см", 25, 200, 100, 25),
         Parameter("angle", "Угол отклонения", "°", 5, 45, 10, 5)),
        hypotheses,
        scene="На одной перекладине висят два маятника. Синий — контрольный: 100 г, 25 см, угол 10°, он никогда не меняется. "
              "Жёлтый — ваш, его настраивают ползунками; чем больше масса, тем крупнее шарик. Штриховые линии показывают "
              "положения равновесия. На нижнем графике — отклонения обоих маятников, вертикальная черта отмечает текущий момент. "
              "Расстояние между соседними вершинами графика и есть период T.",
        idea="Гипотеза обязана что-то предсказывать. Если период зависит от массы, то при смене одной только массы он изменится. "
             "Так по очереди проверяют все величины, а остальные держат постоянными. Для длины ищут закон: если T растёт как "
             "квадратный корень из L, точки на графике T от √L лягут на прямую, и по ней можно предсказывать новые периоды.",
        explanation="При смене массы от 50 до 500 г период остаётся 2,01 с: гипотеза 1 опровергнута. Угол влияет очень слабо: "
                    "2,01 с при 5° и 2,09 с при 45°. А длина влияет сильно: 1,00 с при 25 см и 2,01 с при 100 см. Наклон прямой T от √L "
                    "около 0,20 с на √см, поэтому для 200 см получается 0,20 · 14,1 ≈ 2,8 с. Проверка даёт 2,84 с.\n\n"
                    "Тяжёлый груз сильнее притягивается, но его и разогнать труднее, поэтому масса не важна. Если изменить массу и длину сразу, "
                    "неизвестно, что подействовало. Предел опыта: он говорит только о проверенных длинах и углах, а сопротивления воздуха в модели нет.",
    ),
    Experiment(
        "mechanics.uniform-motion", "Измерить среднюю скорость машины и выяснить, когда она равна полусумме скоростей.",
        ("Нажмите «Сбросить»: скорости 60 и 40 км/ч, путь 120 км, дорога разделена на равные пути, остановки нет.",
         "Нажмите «Запустить» и посмотрите, какая из трёх машин приехала раньше. Нажмите «Записать в журнал».",
         "Меняйте только «Весь путь»: 40, 80, 120, 160, 200 и 240 км. Записывайте время в пути.",
         "Постройте график s от t. Наклон прямой — средняя скорость в км/ч. Сравните его с 50.",
         "Удалите строки, выберите «Как разделена дорога» — «На равные времена» и повторите шаг 3. Каким стал наклон?",
         "Верните равные пути и путь 120 км, установите «Остановка» 30 мин. Разделите путь на время: что стало со средней скоростью?"),
        (Quantity("v1", "v₁", "км/ч"), Quantity("v2", "v₂", "км/ч"), Quantity("stop", "остановка", "мин"),
         Quantity("s", "s", "км"), Quantity("t", "t", "ч", 0.005)),
        "Чему равна средняя скорость в каждом случае? Почему при равных путях она меньше полусуммы скоростей?",
        (("t", "x"), ("s", "x")),
        (Parameter("v1", "Скорость на первом участке", "км/ч", 10, 120, 60, 10),
         Parameter("v2", "Скорость на втором участке", "км/ч", 10, 120, 40, 10),
         Parameter("s", "Весь путь", "км", 20, 240, 120, 20),
         Parameter("mode", "Как разделена дорога", "", 0, 1, 0, 1, (("На равные пути", 0), ("На равные времена", 1))),
         Parameter("stop", "Остановка", "мин", 0, 60, 0, 10)),
        average_speed, equal_axes=False, axis_labels=("x, км", ""),
        scene="Три машины одновременно выезжают от старта к финишу. Жёлтая — ваша: на зелёной штриховой черте она меняет скорость. "
              "Синяя едет всё время со средней скоростью жёлтой, серая — с полусуммой двух скоростей. На нижнем графике — путь жёлтой "
              "и синей машин, вертикальная черта отмечает текущий момент. Чем круче линия, тем больше скорость.",
        idea="Средняя скорость — весь путь, делённый на всё время. Если скорости и способ деления дороги не менять, то вдвое больший "
             "путь потребует вдвое большего времени. Поэтому точки на графике s от t лежат на прямой, которая идёт из начала координат, "
             "а её наклон s/t и есть средняя скорость.",
        explanation="При скоростях 60 и 40 км/ч и равных путях наклон равен 48 км/ч: дорога в 120 км занимает 1 ч + 1,5 ч = 2,5 ч. "
                    "При равных временах наклон 50 км/ч, то есть полусумма верна. На равных путях машина дольше едет медленно, "
                    "поэтому малая скорость влияет сильнее, а серая машина приезжает раньше жёлтой.\n\n"
                    "С остановкой 30 мин время станет 3 ч, а средняя скорость 40 км/ч: стоянка входит во время. Типичная ошибка — "
                    "складывать скорости и делить на два, не проверив времена. Разгон и торможение в модели не учтены.",
    ),
    Experiment(
        "mechanics.inertia", "Найти массу тележки без весов — по скоростям после расталкивания пружиной.",
        ("Нажмите «Сбросить»: эталон 1 кг, гирь нет, пружина сжата на 5 см. Нажмите «Запустить». Какая тележка едет быстрее?",
         "Запишите скорости в журнал. Затем меняйте только «Гири на второй тележке»: 0,5; 1; 1,5; 2; 2,5 и 3 кг. Записывайте каждый опыт.",
         "Постройте график отношения v₁/v₂ от массы гирь. При эталоне 1 кг наклон равен 1.",
         "Продолжите прямую до нуля гирь. Она пересечёт вертикальную ось (это свободный член) в точке, равной массе пустой тележки в килограммах.",
         "Снимите гири и меняйте «Сжатие пружины» от 2 до 10 см. Изменяются ли скорости? А их отношение?"),
        (Quantity("m1", "m₁ эталона", "кг"), Quantity("load", "гири", "кг"), Quantity("d", "сжатие", "см"),
         Quantity("v1", "v₁", "м/с", 0.01), Quantity("v2", "v₂", "м/с", 0.01), Quantity("ratio", "v₁/v₂", "", 0.01)),
        "Какова масса пустой тележки? Почему отношение скоростей не зависит от сжатия пружины?",
        (("load", "x"), ("ratio", "x")),
        (Parameter("m1", "Масса эталона", "кг", 0.5, 3, 1, 0.5),
         Parameter("load", "Гири на второй тележке", "кг", 0, 3, 0, 0.5),
         Parameter("d", "Сжатие пружины", "см", 2, 10, 5, 1)),
        spring_carts, equal_axes=False, axis_labels=("x, м", ""),
        scene="На гладком столе стоят две тележки, между ними зажата зелёная пружина. Слева синяя тележка-эталон известной массы. "
              "Справа жёлтая: её массу надо найти, белые прямоугольники на ней — гири по 0,5 кг. Штриховые линии отмечают начальные "
              "положения. На нижнем графике — скорости обеих тележек. Вертикальная черта показывает текущий момент.",
        idea="Пружина толкает обе тележки, но более массивную разогнать труднее. Во сколько раз больше масса, во столько раз меньше "
             "скорость: v₁/v₂ = m₂/m₁. Масса m₂ складывается из массы тележки и гирь, поэтому при эталоне 1 кг отношение v₁/v₂ численно "
             "равно всей массе m₂. Его график от массы гирь — прямая, а точка без гирь даёт массу пустой тележки.",
        explanation="Без гирь скорости 0,52 и 0,44 м/с, их отношение 1,2. Значит, пустая тележка в 1,2 раза массивнее эталона: 1,2 кг. "
                    "С гирями 3 кг отношение 4,2, наклон прямой 1 (при эталоне 2 кг он был бы 0,5).\n\n"
                    "Если сжать пружину вдвое сильнее, обе скорости удвоятся, а отношение останется 1,2: пружина действует на обе тележки, "
                    "и отношение говорит только об их массах. Типичная ошибка — написать v₁/v₂ = m₁/m₂: на самом деле быстрее едет "
                    "более лёгкая тележка. Правило верно, если вначале обе тележки стояли, а трение не успело их затормозить.",
    ),
    Experiment(
        "mechanics.density", "Измерить плотность неизвестных образцов с помощью весов и мензурки.",
        ("Нажмите «Сбросить»: образец А, размер № 4, воды 120 мл. Нажмите «Запустить» и проследите за уровнем воды.",
         "Проверьте: объём V равен разности уровней после и до погружения. Запишите опыт в журнал.",
         "Меняйте «Размер образца №» от 1 до 8 и запишите не меньше шести опытов.",
         "Постройте график m от V. Наклон равен плотности в г/см³. Найдите вещество по таблице из урока.",
         "Повторите для образцов Б и В, а затем для образца Г, у которого внутри полость. Перед каждым новым образцом удаляйте старые строки.",
         "Опустите образец Д. Почему его объём так измерить нельзя?"),
        (Quantity("body", "образец", named=True), Quantity("V0", "уровень до", "мл"), Quantity("V1", "уровень после", "мл"),
         Quantity("V", "V", "см³"), Quantity("m", "m", "г", 0.005)),
        "Из каких веществ образцы А, Б и В? Как по графику заметить полость в образце Г?",
        (("V", "x"), ("m", "x")),
        (Parameter("body", "Образец", "", 0, 1, 1, 1, SAMPLES), Parameter("size", "Размер образца №", "", 1, 8, 4, 1),
         Parameter("V0", "Воды налито", "мл", 80, 180, 120, 10)),
        displacement, axis_labels=("", "см"),
        scene="Слева мензурка с делениями в миллилитрах, в неё на нити опускается жёлтый образец. Зелёная метка — уровень воды до погружения, "
              "голубая линия — уровень сейчас. Справа такой же образец лежит на весах, на них написана его масса. "
              "На нижнем графике видно, как меняется уровень воды, вертикальная черта отмечает текущий момент.",
        idea="Погружённое тело вытесняет воду, и её уровень поднимается ровно на объём тела, даже если форма неправильная. Весы дают массу. "
             "Для сплошных образцов из одного вещества масса пропорциональна объёму: m = ρV. Поэтому точки на графике m от V ложатся на прямую "
             "из начала координат, а её наклон — плотность ρ.",
        explanation="Наклоны: А — 2,7 г/см³ (алюминий), Б — 7,8 (железо), В — 11,3 (свинец). Размер меняет и массу, и объём, но не их отношение.\n\n"
                    "У образца Г наклон 8,9 г/см³, как у меди, но прямая не идёт в начало координат: масса обратилась бы в нуль при V = 10 см³. "
                    "Это и есть объём полости. Отношение m/V для одного такого тела даёт только среднюю плотность: 5,8 г/см³ для № 4.\n\n"
                    "Образец Д легче воды и плавает: № 4 вытесняет 17,4 мл, хотя его объём больше. Типичная ошибка — принять вытесненный объём за "
                    "объём плавающего тела: тогда плотность всегда получится 1 г/см³.",
    ),
    Experiment(
        "mechanics.gravity-force", "Проверить, что сила тяжести пропорциональна массе, и измерить g на разных планетах.",
        ("Нажмите «Сбросить»: Земля, гиря 1 кг, сила руки 0. Прочитайте показание динамометра и запишите его в журнал.",
         "Меняйте «Масса гири»: 0,2; 0,5; 1; 1,5 и 2 кг. Записывайте силу F.",
         "Постройте график F от m. Наклон равен g в Н/кг.",
         "Удалите строки, выберите в списке «Где проводится опыт» планету X и найдите её g таким же способом.",
         "Удалите строки, вернитесь на Землю и поставьте «Сила руки снизу» 2 Н. Запишите F для масс 0,5; 1; 1,5 и 2 кг. Что изменилось: наклон или положение прямой?"),
        (Quantity("m", "m", "кг"), Quantity("N", "сила руки", "Н"), Quantity("F", "F динамометра", "Н", 0.01)),
        "Чему равно g на Земле и на планете X? Почему рука снизу не меняет наклон прямой?",
        (("m", "x"), ("F", "x")),
        (Parameter("m", "Масса гири", "кг", 0.1, 2, 1, 0.1), Parameter("g", "Где проводится опыт", "", 0, 1, 9.81, 1, WORLDS),
         Parameter("N", "Сила руки снизу", "Н", 0, 5, 0, 0.5)),
        dynamometers, axis_labels=("", ""),
        scene="На пружинах двух динамометров висят одинаковые гири: синяя всегда на Земле, жёлтая — на выбранной вами планете. "
              "Чёрточка у конца пружины показывает силу на шкале в ньютонах. Стрелки вниз — сила тяжести, зелёная стрелка вверх — сила руки. "
              "На нижнем графике синяя прямая — показания на Земле, жёлтая точка — ваше измерение, вертикальная черта — масса гири.",
        idea="Гиря неподвижна, значит, силы уравновешены: пружина тянет вверх так же, как планета тянет вниз. Поэтому динамометр измеряет "
             "силу тяжести. Если каждый килограмм притягивается одинаково, то F = mg, график F от m — прямая из начала координат, "
             "а её наклон показывает, сколько ньютонов приходится на килограмм.",
        explanation="На Земле наклон около 9,8 Н/кг: гирю 1 кг притягивает сила 9,8 Н, гирю 2 кг — 19,6 Н. На планете X наклон 6,0 Н/кг. "
                    "На Луне та же гиря 1 кг растянет пружину силой всего 1,6 Н, хотя масса её не изменилась.\n\n"
                    "Рука с силой 2 Н сдвигает всю прямую вниз на 2 Н, а наклон остаётся 9,8: часть силы тяжести уравновешивает рука, но сама сила "
                    "тяжести прежняя. Гирю 1 кг пружина держит с силой 7,8 Н.\n\nТипичная ошибка — считать показание динамометра массой: "
                    "граммы на его шкале верны только для той планеты, где её наносили.",
    ),
    Experiment(
        "mechanics.pressure-solids", "Выяснить, как давление и глубина следа зависят от силы и площади опоры.",
        ("Нажмите «Сбросить»: нагрузка 10 кг, площадь опоры 100 см². Нажмите «Запустить» и сравните два следа.",
         "Меняйте только «Площадь опоры»: 50, 100, 150, 200, 300 и 500 см². Записывайте давление и глубину следа.",
         "Постройте график p от 1/S, где S взята в м². Наклон равен силе давления в ньютонах. Сравните его с весом 10 кг · 9,8 Н/кг.",
         "Удвойте площадь: сначала 100, затем 200 см². Во сколько раз изменились давление и глубина?",
         "Верните 100 см² и сравните «Масса нагрузки» 5 и 10 кг. Подберите площадь, при которой 10 кг оставят такой же след, как 5 кг на 100 см²."),
        (Quantity("m", "m", "кг"), Quantity("S", "S", "см²"), Quantity("S2", "S", "м²"),
         Quantity("p", "p", "Па", 0.01), Quantity("d", "глубина", "мм", 0.02)),
        "Чему равен наклон и какой смысл он имеет? Почему одинаковый груз оставляет разные следы?",
        (("S2", "1/x"), ("p", "x")),
        (Parameter("m", "Масса нагрузки", "кг", 1, 12, 10, 0.5), Parameter("S", "Площадь опоры", "см²", 50, 500, 100, 25)),
        pressure_on_foam, axis_labels=("см", "см"),
        scene="Лист поролона, на нём два одинаковых груза на плоских опорах. Синяя опора всегда 500 см², жёлтую выбираете вы. "
              "Одинаковые стрелки над грузами показывают силу давления, штриховая линия — поверхность без груза. Точки внутри поролона "
              "помогают увидеть, где он сжат. На нижнем графике — давление при разных площадях, вертикальная черта отмечает вашу опору.",
        idea="Давление — сила, которая приходится на каждый квадратный метр: p = F/S. Груз один и тот же, значит, F не меняется, а давление "
             "должно быть обратно пропорционально площади. Поэтому откладывают не S, а 1/S: точки ложатся на прямую из начала координат, "
             "и её наклон равен силе F. Глубина следа показывает давление наглядно.",
        explanation="Для груза 10 кг наклон 98 Н — это его вес. На опоре 100 см² = 0,01 м² давление 9810 Па и след 20 мм, на опоре 200 см² — "
                    "вдвое меньше: 4905 Па и 10 мм, на 500 см² — 1962 Па и 4 мм. Сила одна, но она распределена по разной площади. Такой же след, "
                    "как 5 кг на 100 см², оставят 10 кг на 200 см²: важны не сила и не площадь по отдельности, а их отношение.\n\n"
                    "Типичная ошибка — считать 1 см² равным 0,01 м². На самом деле 1 см² = 0,0001 м². Настоящий поролон сжимается пропорционально "
                    "давлению лишь приблизительно, а под краями опоры давление больше среднего.",
    ),
    Experiment(
        "mechanics.work-power", "Измерить работу при подъёме груза и найти мощность неизвестных двигателей.",
        ("Нажмите «Сбросить»: двигатель № 2, груз 20 кг, высота 5 м. Нажмите «Запустить» и сравните ваш двигатель с эталоном 100 Вт.",
         "Запишите опыт в журнал. Проверьте, что работа A равна силе F, умноженной на высоту h.",
         "Меняйте только «Высота подъёма»: 2, 4, 6, 8 и 10 м. Каждый раз записывайте время и работу.",
         "Постройте график A от t. Наклон прямой — мощность двигателя в ваттах.",
         "Добавьте в тот же журнал опыты с грузами 10 и 40 кг. Сошли ли точки с прямой?",
         "Удалите строки и найдите мощность двигателя № 1. Затем так же, снова удалив строки, — двигателя № 3."),
        (Quantity("motor", "двигатель", named=True), Quantity("m", "m", "кг"), Quantity("h", "h", "м"), Quantity("F", "F троса", "Н", 0.005),
         Quantity("t", "t", "с", 0.01), Quantity("v", "v", "м/с", 0.01), Quantity("A", "A", "Дж", 0.005)),
        "Какова мощность каждого двигателя? Что изменится, а что нет, если тот же груз поднять быстрее?",
        (("t", "x"), ("A", "x")),
        (Parameter("motor", "Двигатель", "", 0, 1, 2, 1, MOTORS), Parameter("m", "Масса груза", "кг", 10, 50, 20, 5),
         Parameter("h", "Высота подъёма", "м", 1, 10, 5, 1)),
        motor_lift, equal_axes=False, axis_labels=("", "высота, м"),
        scene="Два двигателя под потолком одновременно начинают поднимать на тросах одинаковые грузы. Синий слева — эталон мощностью 100 Вт, "
              "жёлтый справа — ваш, его мощность неизвестна. Зелёная штриховая линия — высота h, где подъём заканчивается. "
              "На нижнем графике — работа, которую двигатели уже совершили. Вертикальная черта отмечает текущий момент.",
        idea="Работа при равномерном подъёме равна силе, умноженной на путь: A = Fh. Мощность показывает, сколько работы совершается за секунду: "
             "N = A/t. Если двигатель работает с постоянной мощностью, то A = Nt. Тогда все точки на графике A от t лежат на одной прямой, "
             "какие бы грузы и высоты вы ни взяли, а наклон прямой равен N.",
        explanation="Груз 20 кг тянет трос с силой 196 Н, на высоте 5 м работа равна 981 Дж. Двигатель № 2 тратит на это 6,5 с, эталон — 9,8 с. "
                    "Наклоны: № 1 — 60 Вт, № 2 — 150 Вт, № 3 — 300 Вт. Другие грузы дают точки на той же прямой: тяжёлый груз поднимается "
                    "медленнее, но произведение силы и скорости остаётся равным мощности, N = Fv.\n\n"
                    "Если поднимать быстрее, работа не изменится, а мощность понадобится большая. Типичная ошибка — думать, что мощный двигатель "
                    "совершает при том же подъёме большую работу. Трение и разгон не учтены: реальному двигателю нужен запас.",
    ),
    Experiment(
        "thermal.thermal-motion", "Нагреть свинцовую дробь работой и теплопередачей и сравнить результаты.",
        ("Нажмите «Сбросить»: 50 переворотов, нагреватель выключен (теплота 0 Дж), масса 0,5 кг. Нажмите «Запустить» и следите за термометром.",
         "Способ 1, работа. Меняйте «Число переворотов»: 20, 40, 60, 80, 100. Записывайте нагрев в журнал.",
         "Способ 2, теплопередача. Поставьте 0 переворотов и меняйте «Теплота от нагревателя»: 100, 200, 300, 400, 500 Дж. Старые строки не удаляйте.",
         "Постройте график полученной энергии A + Q от нагрева Δt. Легли ли точки обоих способов на одну прямую?",
         "Используйте оба способа сразу: 50 переворотов и 250 Дж. Предскажите нагрев по графику и проверьте.",
         "Измените «Масса дроби» на 1 кг и нагрейте её только переворотами. Почему нагрев остался прежним?"),
        (Quantity("m", "m", "кг"), Quantity("n", "переворотов"), Quantity("A", "A", "Дж"), Quantity("Q", "Q", "Дж"),
         Quantity("E", "A + Q", "Дж"), Quantity("dt", "Δt", "°C", 0.01)),
        "Можно ли по нагретой дроби узнать, каким способом её нагрели? Сколько энергии нужно, чтобы нагреть 0,5 кг дроби на 1 °C?",
        (("dt", "x"), ("E", "x")),
        (Parameter("n", "Число переворотов", "", 0, 100, 50, 10), Parameter("Q", "Теплота от нагревателя", "Дж", 0, 500, 0, 50),
         Parameter("m", "Масса дроби", "кг", 0.2, 1, 0.5, 0.1)),
        shot_tube, axis_labels=("", ""),
        scene="Слева трубка длиной 1 м со свинцовой дробью. При перевороте дробь падает и ударяется о дно. Красная спираль под трубкой "
              "появляется, когда включён нагреватель. В середине жёлтый столбик термометра. Справа атомы свинца под «сверхмикроскопом»: "
              "чем горячее дробь, тем сильнее они колеблются. На нижнем графике — нагрев дроби, вертикальная черта отмечает текущий момент.",
        idea="Внутреннюю энергию увеличивают двумя способами: работой A и теплопередачей Q, причём ΔU = A + Q. При каждом перевороте падающая "
             "дробь теряет энергию mgh, и она вся переходит во внутреннюю. Если телу безразлично, откуда пришла энергия, то одинаковая сумма A + Q даёт "
             "одинаковый нагрев, и все точки лягут на одну прямую. Её наклон — энергия, нужная для нагревания на 1 °C.",
        explanation="Для 0,5 кг дроби наклон 65 Дж на 1 °C. За 50 переворотов сила тяжести совершает работу 245 Дж, и дробь нагревается на 3,8 °C. "
                    "Почти столько же, 3,8 °C, дают 250 Дж от нагревателя, а вместе — 7,6 °C. По результату способ не узнать: атомы просто "
                    "стали двигаться быстрее.\n\nПри нагреве переворотами масса не важна: у вдвое большей дроби вдвое больше и энергия падения, "
                    "и число атомов, между которыми она делится. Типичная ошибка — говорить, что тело «содержит теплоту»: оно обладает внутренней "
                    "энергией. В настоящем опыте нагрев меньше, потому что часть энергии уходит в трубку и воздух.",
    ),
    Experiment(
        "thermal.combustion", "Измерить удельную теплоту сгорания топлива и КПД горелок.",
        ("Нажмите «Сбросить»: спирт 10 г, вода 3 кг, калориметр без потерь. Нажмите «Запустить» и проследите за термометром.",
         "Меняйте только «Масса топлива»: 4, 8, 12, 16 и 20 г. Записывайте теплоту Q, которую получила вода.",
         "Постройте график Q от m. Наклон в кДж/г численно равен удельной теплоте сгорания q в МДж/кг.",
         "Удалите строки, выберите в списке «Установка» открытую горелку и повторите шаг 2. Наклон стал меньше.",
         "Разделите новый наклон на первый: это КПД открытой горелки. Так же найдите КПД горелки с защитой от ветра.",
         "Верните калориметр и измерьте q другого топлива. Если вода закипит, увеличьте «Масса воды»."),
        (Quantity("m", "m топлива", "г"), Quantity("M", "M воды", "кг"), Quantity("rise", "Δt", "°C", 0.01), Quantity("Q", "Q воды", "кДж", 0.01)),
        "Чему равна удельная теплота сгорания спирта? Каков КПД каждой горелки и куда девается остальная теплота?",
        (("m", "x"), ("Q", "x")),
        (Parameter("q", "Топливо", "", 0, 1, 27.0, 1, FUELS), Parameter("burner", "Установка", "", 0, 1, 1, 1, BURNERS),
         Parameter("m", "Масса топлива", "г", 2, 20, 10, 1), Parameter("M", "Масса воды", "кг", 2, 5, 3, 0.5)),
        burner, axis_labels=("", ""),
        scene="В сосуде вода, при нагревании она на рисунке светлеет. В калориметре топливо горит в закрытой камере прямо в воде. "
              "В двух других установках пламя находится под сосудом, а серые стрелки показывают потери: горячие газы греют воздух. "
              "Зелёные щитки защищают от ветра. Справа термометр. На нижнем графике — температура воды, вертикальная черта отмечает текущий момент.",
        idea="При сгорании массы m выделяется теплота qm. В калориметре вся она достаётся воде, и её находят по нагреву: Q = c·M·Δt, где "
             "c = 4200 Дж/(кг·°C). Поэтому график Q от m — прямая из начала координат с наклоном q. На горелке вода получает только долю η этой "
             "теплоты, и наклон равен η·q. Отношение двух наклонов даёт КПД.",
        explanation="Для спирта в калориметре наклон 27 кДж/г, то есть q = 27 МДж/кг: 10 г нагревают 3 кг воды на 21,4 °C. На открытой горелке наклон "
                    "8,1 кДж/г, КПД 8,1 : 27 = 0,3, или 30 %. С защитой от ветра наклон 13,5 кДж/г и КПД 50 %. Остальная теплота нагрела воздух: "
                    "она не исчезла, но бесполезна для нас.\n\nУ бензина q = 46 МДж/кг, у сухих дров 10. От массы топлива и воды q не зависит. Типичная ошибка — "
                    "искать q по нагреву на открытой горелке: получится заниженное число. КПД горелок здесь выбран для примера, в жизни он зависит "
                    "от посуды, ветра и размера пламени.",
    ),
    Experiment(
        "thermal.boiling", "Измерить удельную теплоту парообразования воды и выяснить, от чего зависит температура кипения.",
        ("Нажмите «Сбросить»: давление 100 кПа, нагреватель 500 Вт, кипение 5 мин. Нажмите «Запустить» и посмотрите, как убывает вода.",
         "Меняйте только «Время кипения»: 2, 4, 6, 8 и 10 мин. Записывайте теплоту Q и массу пара m.",
         "Постройте график Q от m. Наклон в кДж/г численно равен удельной теплоте парообразования L в МДж/кг.",
         "Верните 5 мин и меняйте «Мощность нагревателя» от 200 до 1000 Вт. Меняется ли температура кипения?",
         "Верните 500 Вт и меняйте «Давление под колоколом»: 30, 50, 100, 150, 200 кПа. Записывайте температуру кипения.",
         "Найдите на нижнем графике, где давление насыщенного пара сравнялось с давлением под колоколом. Сравните с показанием термометра."),
        (Quantity("p", "p", "кПа"), Quantity("N", "N", "Вт"), Quantity("tau", "время", "мин"), Quantity("tb", "t кипения", "°C", 0.002),
         Quantity("Q", "Q", "кДж"), Quantity("m", "m пара", "г", 0.01)),
        "Чему равна удельная теплота парообразования? Как сварить суп быстрее: прибавить огонь или поднять давление?",
        (("m", "x"), ("Q", "x")),
        (Parameter("p", "Давление под колоколом", "кПа", 30, 200, 100, 10),
         Parameter("N", "Мощность нагревателя", "Вт", 200, 1000, 500, 100),
         Parameter("tau", "Время кипения", "мин", 1, 10, 5, 1)),
        boiling_under_bell, axis_labels=("", ""),
        scene="Под стеклянным колоколом кипит вода в стакане: белые кружки — пузырьки пара, красная спираль — нагреватель. Насос справа поддерживает "
              "выбранное давление, красный столбик — термометр. Уровень воды падает, потому что она превращается в пар. На нижнем графике синяя кривая — "
              "давление насыщенного пара, серая прямая — давление под колоколом. Вертикальная черта отмечает температуру кипения.",
        idea="Пока вода кипит, её температура постоянна, и вся теплота нагревателя идёт на превращение в пар: Q = Lm. Поэтому график Q от m — прямая, "
             "а наклон равен L. Пузырёк может расти, только если давление пара в нём не меньше внешнего. Значит, кипение начинается там, где кривая "
             "насыщенного пара пересекает уровень внешнего давления.",
        explanation="При 100 кПа вода кипит при 99,6 °C, за 5 мин нагреватель 500 Вт отдаёт 150 кДж и испаряет 66 г. Наклон около 2,26 кДж/г, "
                    "то есть L ≈ 2,3 МДж/кг.\n\nПри 30 кПа, как на высочайших горах, вода кипит уже при 69 °C, а при 200 кПа, как в скороварке, — "
                    "при 120 °C. Мощность температуру не меняет: на сильном огне вода лишь быстрее выкипает. Поэтому суп быстрее сварится под "
                    "давлением, а не на большом огне.\n\nТипичная ошибка — считать, что вода всегда кипит при 100 °C. Наклон слегка зависит от давления: "
                    "чем горячее кипящая вода, тем легче оторвать молекулу.",
    ),
)

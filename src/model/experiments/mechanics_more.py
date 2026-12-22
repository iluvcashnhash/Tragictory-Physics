"""Energy, equilibrium, accelerated frames, free rotation and chaos."""
from functools import lru_cache
import math

import numpy as np

from .core import (
    BLUE, G, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Curve, Experiment, Heatmap,
    Label, Line, Parameter, Quantity, Run, integrate,
)

CYCLOID, ROUGH = 2.5, 4.0  # radius of the generating circle and length of the rough part, m
SLIDE_RATE = math.sqrt(G / (4 * CYCLOID))


def slide_profile(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Point of the cycloidal slope at the arc length ``s`` from its lowest point."""
    angle = 2 * np.arcsin(np.clip(s / (4 * CYCLOID), -1, 1))
    return CYCLOID * (angle + np.sin(angle)), CYCLOID * (1 - np.cos(angle))


def slide_motion(height: float, mu: float, end: float) -> tuple[np.ndarray, ...]:
    """Coordinate along the track, height and speed of a body released on the left slope.

    On a cycloid the acceleration is proportional to the arc length, so every
    stage has an exact solution: harmonic on slopes, uniformly slowed on the floor.
    """
    t = np.linspace(0, end, 1200)
    x, y, speed = np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)

    def slope(part, phase, amplitude, side):
        dx, dy = slide_profile(amplitude * np.cos(phase))
        x[part] = side * (ROUGH / 2 + dx)
        y[part], speed[part] = dy, amplitude * SLIDE_RATE * np.abs(np.sin(phase))

    v, side = math.sqrt(2 * G * height), -1
    now = math.pi / 2 / SLIDE_RATE
    part = t <= now
    slope(part, SLIDE_RATE * t[part], v / SLIDE_RATE, side)
    while now < end:
        a = mu * G
        stops = v**2 <= 2 * a * ROUGH
        crossing = v / a if stops else 2 * ROUGH / (v + math.sqrt(v**2 - 2 * a * ROUGH))
        part = (t > now) & (t <= now + crossing)
        tau = t[part] - now
        x[part] = side * (ROUGH / 2 - v * tau + a * tau**2 / 2)
        speed[part] = v - a * tau
        now += crossing
        if stops:
            part = t > now
            x[part] = side * (ROUGH / 2 - v**2 / (2 * a))
            break
        v, side = math.sqrt(v**2 - 2 * a * ROUGH), -side
        part = (t > now) & (t <= now + math.pi / SLIDE_RATE)
        slope(part, SLIDE_RATE * (t[part] - now) - math.pi / 2, v / SLIDE_RATE, side)
        now += math.pi / SLIDE_RATE
    return t, x, y, speed


def slide(p) -> Run:
    """Body between two smooth slopes joined by a rough horizontal floor."""
    height, mu, m = p["H"], p["mu"], p["m"]
    first = height - mu * ROUGH
    t, x, y, speed = slide_motion(height, mu, 16.0)
    sx, sy = slide_profile(np.linspace(0, 9.4, 80))
    kinetic, potential = m * speed**2 / 2, m * G * y
    size = 0.16
    lines = [Line(side * (ROUGH / 2 + sx), sy - size, WHITE, 3) for side in (-1, 1)]
    return Run(
        t, {"v": math.sqrt(2 * G * height), "h2": first if first > 0 else None,
            "path": height / mu if mu else None},
        bodies=[Body(x, y, YELLOW, 20)],
        lines=[*lines, Line(np.array([-ROUGH / 2, ROUGH / 2]), np.full(2, -size), RED if mu else WHITE, 4),
               Line(np.array([-9.5, 9.5]), np.full(2, height - size), dash=True)],
        labels=[Label("шероховатый участок 4 м" if mu else "трения нет", 0, -0.75, RED if mu else GREY)],
        curves=[Curve("кинетическая, Дж", kinetic, YELLOW), Curve("потенциальная, Дж", potential, BLUE),
                Curve("механическая, Дж", kinetic + potential, GREEN)],
        note="Механическая энергия сохраняется: тело поднимается на прежнюю высоту." if not mu else
        "Тело остановится уже при первом проходе." if first <= 0 else
        "Энергия убывает только на красном участке. Пунктир — начальная высота.",
        view=((-9.5, 9.5), (-1.2, 4.8)), playback=12,
    )


BEAM = 4.0


def arrow(x: float, y: float, length: float, color: str) -> list[Line]:
    """Vertical arrow from the point (x, y); ``length`` is negative when it points down."""
    tip, head = y + length, math.copysign(min(0.14, abs(length)), length)
    return [Line(np.array([x, x]), np.array([y, tip]), color, 3),
            Line(np.array([x - 0.05, x, x + 0.05]), np.array([tip - head, tip, tip - head]), color, 3)]


def beam_reactions(b: float, x, m: float, mass: float):
    """Reactions of the supports at 0 and b for a uniform beam with a load at x."""
    right = G * (mass * BEAM / 2 + m * x) / b
    return G * (mass + m) - right, right


def beam(p) -> Run:
    """Uniform beam lying on two supports with a load that can be moved."""
    b, x, m, mass = p["b"], p["x"], p["m"], p["M"]
    left, right = beam_reactions(b, x, m, mass)
    tips = left < -1e-9
    limit = b + mass * (b - BEAM / 2) / m
    turn = math.radians(-9) if tips else 0.0
    cos, sin = math.cos(turn), math.sin(turn)

    def place(px, py):
        px = np.asarray(px, float) - b
        py = np.asarray(py, float)
        return b + cos * px - sin * py, sin * px + cos * py

    total = G * (mass + m)
    lines = [Line(*place([0, BEAM, BEAM, 0, 0], [0, 0, 0.1, 0.1, 0]), WHITE, 3),
             Line(*place([x - 0.15, x - 0.15, x + 0.15, x + 0.15], [0.1, 0.45, 0.45, 0.1]), BLUE, 3)]
    lines += [Line(np.array([s, s - 0.12, s + 0.12, s]), np.array([0, -0.3, -0.3, 0]), GREY, 3) for s in (0, b)]
    lines.append(Line(np.array([-0.4, 4.4]), np.array([-0.3, -0.3])))
    labels = [Label("1", 0, -0.42, GREY), Label("2", b, -0.42, GREY)]
    if not tips:
        for s, force, name in ((0, left, "N₁"), (b, right, "N₂")):
            size = 1.2 * force / total
            if size > 0.02:
                lines += arrow(s, 0.1, size, YELLOW)
                labels.append(Label(name, s - 0.18, 0.1 + size, YELLOW))
        for s, force, name in ((x, m * G, "mg"), (BEAM / 2, mass * G, "Mg")):
            lines += arrow(s, 0, -1.2 * force / total, VIOLET if name == "Mg" else BLUE)
            labels.append(Label(name, s + 0.2, -1.2 * force / total, VIOLET if name == "Mg" else BLUE))
    places = np.linspace(0, BEAM, 401)
    n1, n2 = beam_reactions(b, places, m, mass)
    lies = n1 >= -1e-9
    return Run(
        STILL, {"N1": None if tips else max(left, 0.0), "N2": None if tips else right,
                "edge": limit if limit < BEAM else None},
        lines=lines, labels=labels,
        curves=[Curve("N₁, Н", np.where(lies, n1, np.nan), YELLOW, places),
                Curve("N₂, Н", np.where(lies, n2, np.nan), GREEN, places)],
        curve_axis="координата груза x, м", marker=x,
        note="Балка опрокинулась: чтобы удержать её, первая опора должна была бы тянуть вниз." if tips else
        "Первая опора уже не давит на балку: равновесие предельное." if abs(left) < 1e-9 else
        "Отсчёт координат от первой опоры. Длина стрелок пропорциональна силам.",
        view=((-0.45, 4.45), (-1.35, 1.45)),
    )


def carriage(p) -> Run:
    """Pendulum in a carriage that starts to accelerate at t = 0, seen by a passenger."""
    a, length, beta = p["a"], p["L"], p["beta"]
    t = np.linspace(0, 10, 1200)
    path = integrate(
        lambda s: np.array([s[1], -(G * math.sin(s[0]) + a * math.cos(s[0])) / length - 2 * beta * s[1]]),
        np.zeros(2), t)
    theta = path[:, 0]
    still = -math.atan2(a, G)
    felt = math.hypot(a, G)
    top, floor, radius = 1.8, -0.6, 0.25
    shift = a * t**2 / 2
    wheel = np.linspace(0, 2 * math.pi, 30)
    lines = [Line(np.array([-2.3, 2.3, 2.3, -2.3, -2.3]), np.array([floor, floor, top, top, floor]), WHITE, 3),
             Line(np.array([-3.4, 3.4]), np.full(2, floor - 2 * radius))]
    for axle in (-1.5, 1.5):
        lines.append(Line(axle + radius * np.cos(wheel), floor - radius + radius * np.sin(wheel), GREY, 3))
        spoke = -shift[:, None] / radius + np.array([0, math.pi])
        lines.append(Line(axle + radius * np.cos(spoke), floor - radius + radius * np.sin(spoke), GREY))
    # Posts beside the track run past the window opposite to the motion.
    post = (3.5 - shift) % 7 - 3.5
    lines.append(Line(np.column_stack([post, post]),
                      np.column_stack([0 * t + floor - 2 * radius, 0 * t + 2.3]), "#33456a", 5))
    lines += [Line(np.array([0, length * math.sin(still)]), np.array([top, top - length * math.cos(still)]),
                   GREEN, dash=True),
              Line(np.column_stack([0 * t, length * np.sin(theta)]),
                   np.column_stack([0 * t + top, top - length * np.cos(theta)]), WHITE)]
    if a:
        way = math.copysign(1, a)
        lines += [Line(np.array([-0.5, 0.5]) * way, np.full(2, 2.12), YELLOW, 3),
                  Line(way * np.array([0.35, 0.5, 0.35]), np.array([2.05, 2.12, 2.19]), YELLOW, 3)]
    return Run(
        t, {"alpha": math.degrees(-still), "tan": a / G, "felt": felt,
            "T": 2 * math.pi * math.sqrt(length / felt)},
        bodies=[Body(length * np.sin(theta), top - length * np.cos(theta), YELLOW, 24)], lines=lines,
        labels=[Label("ускорение вагона", way * -1.4, 2.12, YELLOW)] if a else [],
        curves=[Curve("отклонение назад, °", -np.degrees(theta), YELLOW),
                Curve("равновесие, °", np.full_like(t, math.degrees(-still)), GREEN)],
        note="Вагон движется равномерно или стоит: отличить эти состояния по маятнику нельзя." if not a else
        "До начала опыта нить висела вертикально. Зелёный пунктир — положение равновесия в вагоне.",
        view=((-3.4, 3.4), (-1.2, 2.4)), playback=10,
    )


SOLIDS = (("Книга 24 × 16 × 3 см", 0), ("Телефон 16 × 8 × 0,8 см", 1), ("Коробка 20 × 14 × 9 см", 2))
SIDES = ((24.0, 16.0, 3.0), (16.0, 8.0, 0.8), (20.0, 14.0, 9.0))


def principal_moments(sides) -> np.ndarray:
    """Moments of a uniform box per unit mass; they grow from the longest side to the shortest."""
    a, b, c = sides
    return np.array([b * b + c * c, a * a + c * c, a * a + b * b]) / 12


def free_rotation(moments, spin, end: float, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Euler's equations with the attitude: body rates ``(T, 3)`` and body axes ``(T, 3, 3)``.

    ``axes[t, i]`` is the i-th body axis in the laboratory, where the angular
    momentum points along z.
    """
    i1, i2, i3 = (float(value) for value in moments)
    c1, c2, c3 = (i2 - i3) / i1, (i3 - i1) / i2, (i1 - i2) / i3

    def derivative(s):
        w1, w2, w3, *e = s.tolist()
        rates = [c1 * w2 * w3, c2 * w3 * w1, c3 * w1 * w2]
        # The body axes turn with the body: de₁/dt = ω₃e₂ − ω₂e₃ and cyclically.
        for u, v, p, q in ((w3, w2, 3, 6), (w1, w3, 6, 0), (w2, w1, 0, 3)):
            rates += [u * e[p] - v * e[q], u * e[p + 1] - v * e[q + 1], u * e[p + 2] - v * e[q + 2]]
        return np.array(rates)

    momentum = np.asarray(moments) * spin
    up = momentum / np.linalg.norm(momentum)
    helper = np.eye(3)[int(np.argmin(np.abs(up)))]
    first = np.cross(helper, up)
    first /= np.linalg.norm(first)
    frame = np.column_stack([first, np.cross(up, first), up])  # rows are the body axes in the laboratory
    path = integrate(derivative, np.concatenate([spin, frame.ravel()]), np.linspace(0, end, count))
    return path[:, :3], path[:, 3:].reshape(count, 3, 3)


def flip_time(moments, spin) -> float:
    """Exact time between turns for a start near the middle axis with ω₃ = 0."""
    i1, i2, i3 = moments
    twice_energy = (moments * spin**2).sum()
    square = ((moments * spin) ** 2).sum()
    largest = math.sqrt((twice_energy * i3 - square) / (i1 * (i3 - i1)))
    rate = largest * math.sqrt((i3 - i1) * (i2 - i1) / (i2 * i3))
    a, b = 1.0, abs(spin[0]) / largest
    for _ in range(40):  # arithmetic–geometric mean gives the elliptic integral
        a, b = (a + b) / 2, math.sqrt(a * b)
    return float(math.pi / a / rate)


def tumbling(p) -> Run:
    """Free rotation of a box started almost exactly about one of its principal axes."""
    sides, axis, w = SIDES[int(p["body"])], int(p["axis"]) - 1, p["w"]
    tilt = math.radians(p["tilt"])
    moments = principal_moments(sides)
    spin = np.zeros(3)
    spin[axis] = w * math.cos(tilt)
    spin[1 if axis == 0 else 0] = w * math.sin(tilt)
    count = 1500
    rates, axes = free_rotation(moments, spin, 10.0, count)
    t = np.linspace(0, 10.0, count)
    ox, oy = np.array([0.94, 0.34, 0.0]), np.array([-0.12, 0.33, 0.94])  # oblique view from the front
    half = np.array(sides) / 2

    def project(points):
        """Body coordinates (K, 3) → screen coordinates (T, K)."""
        space = np.einsum("kj,tjm->tkm", np.asarray(points, float) * half, axes)
        return space @ ox, space @ oy

    ring = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1], [1, 1]])
    cover = np.column_stack([ring, np.ones(5)])
    back = np.column_stack([ring, -np.ones(5)])
    lines = [Line(np.zeros(2), np.array([-15, 17]), WHITE, dash=True),
             Line(*project(back), GREY, 2)]
    lines += [Line(*project(np.array([cover[i], back[i]])), GREY, 2) for i in range(4)]
    lines.append(Line(*project(cover), YELLOW, 4))
    tip = np.zeros((1, 3))
    tip[0, axis] = 14 / half[axis]
    tx, ty = project(tip)
    lines.append(Line(np.column_stack([0 * t, tx[:, 0]]), np.column_stack([0 * t, ty[:, 0]]), BLUE, 3))
    cosine = moments[axis] * rates[:, axis] / np.linalg.norm(moments * spin)
    middle = axis == 1
    return Run(
        t, {"T": flip_time(moments, spin) if middle else None,
            "dev": math.degrees(math.acos(float(np.clip(cosine.min(), -1, 1))))},
        bodies=[Body(tx[:, 0], ty[:, 0], BLUE, 12, trail=True)], lines=lines,
        labels=[Label("L", 1.3, 16.5)],
        curves=[Curve(f"ω{'₁₂₃'[i]}, рад/с", rates[:, i], (GREEN, BLUE, YELLOW)[i]) for i in range(3)],
        note=("Средняя ось неустойчива: тело раз за разом переворачивается. " if middle else
              "Вращение устойчиво: ось лишь слегка покачивается. ")
        + "Белый пунктир — момент импульса L.",
        view=((-24, 24), (-16, 18)), playback=10,
    )


WINDOWS = (("Вся диаграмма", 0), ("Каскад удвоений", 1), ("Окно периода 3", 2))
RANGES = (((2.5, 4.0), (0.0, 1.0)), ((3.4, 3.6), (0.3, 0.92)), ((3.82, 3.86), (0.1, 1.0)))


@lru_cache(maxsize=None)
def bifurcation_map(window: int) -> np.ndarray:
    """Density of the settled values of the logistic map, columns are values of r."""
    (r0, r1), (low, high) = RANGES[window]
    columns, rows = 480, 300
    r = np.repeat((r0 + (r1 - r0) * (np.arange(columns) + 0.5) / columns)[:, None], 6, axis=1)
    x = np.tile(np.linspace(0.13, 0.87, 6), (columns, 1))
    column = np.repeat(np.arange(columns), 6)
    counts = np.zeros(rows * columns)
    for step in range(1000):
        x = r * x * (1 - x)
        if step >= 600:
            row = np.floor((x.ravel() - low) / (high - low) * rows).astype(int)
            inside = (row >= 0) & (row < rows)
            np.add.at(counts, row[inside] * columns + column[inside], 1)
    counts = counts.reshape(rows, columns)
    return np.sqrt(counts / counts.max(axis=0).clip(1))


def lyapunov(r: float) -> float:
    """Mean of ln|f'(x)| over an ensemble of settled trajectories."""
    x = np.linspace(0.123, 0.877, 100)
    total = 0.0
    for step in range(1500):
        x = r * x * (1 - x)
        if step >= 500:
            total += np.log(np.maximum(np.abs(r * (1 - 2 * x)), 1e-12)).mean()
    return float(total / 1000)


def settled_period(r: float) -> int | None:
    """Period of the attracting cycle; None when there is no cycle up to 64."""
    x = 0.3123
    for _ in range(6000):
        x = r * x * (1 - x)
    start = x
    for period in range(1, 65):
        x = r * x * (1 - x)
        if abs(x - start) < 1e-7:
            return period
    return None


def logistic(p) -> Run:
    """Two neighbouring trajectories of x → r·x·(1 − x) on the bifurcation diagram."""
    r, window = p["r"], int(p["window"])
    steps = 100
    near, far = np.empty(steps + 1), np.empty(steps + 1)
    near[0], far[0] = p["x0"], p["x0"] + p["d"]
    for n in range(steps):
        near[n + 1] = r * near[n] * (1 - near[n])
        far[n + 1] = r * far[n] * (1 - far[n])
    apart = np.nonzero(np.abs(near - far) > 0.1)[0]
    exponent = lyapunov(r)
    # At a bifurcation the exponent vanishes and the cycle settles too slowly to be recognised.
    period = settled_period(r) if exponent < -2e-3 else None
    (r0, r1), limits = RANGES[window]
    n = np.arange(steps + 1.0)
    note = (f"Установился цикл с периодом {period}." if period else
            "Хаос: показатель Ляпунова положителен, соседние траектории расходятся." if exponent > 5e-3 else
            "Граница режимов: показатель Ляпунова близок к нулю.")
    if not r0 <= r <= r1:
        note += " Выбранное r лежит вне показанного участка диаграммы."
    return Run(
        n, {"lam": exponent, "period": period, "n": float(apart[0]) if len(apart) else None},
        bodies=[Body(np.full(steps + 1, r), near, WHITE, 13), Body(np.full(steps + 1, r), far, RED, 9)],
        lines=[Line(np.array([r, r]), np.array(limits), WHITE, 1)],
        heatmaps=[Heatmap(bifurcation_map(window), (r0, r1), limits, (0, 1))],
        curves=[Curve("xₙ", near, BLUE), Curve("второй запуск", far, RED)], curve_axis="номер шага n",
        note=note, view=((r0, r1), limits), playback=20,
    )


EXPERIMENTS = (
    Experiment(
        "mechanics.energy", "Проверить закон сохранения механической энергии и найти работу силы трения.",
        ("Поставьте «Коэффициент трения на полу» 0 и «Масса тела» 1 кг. Запишите скорость внизу для «Начальная "
         "высота» 0,5; 1; 1,5; 2; 3 и 4 м.",
         "Постройте график: v² по вертикали, H по горизонтали. Наклон равен 2g.",
         "Поставьте высоту 3 м и сравните скорость при массе 1 и 5 кг.",
         "Поставьте коэффициент трения 0,2, высоту 3 м и нажмите «Запустить». Сравните H и h₂ — высоту подъёма на "
         "другой стороне.",
         "Проверьте при трении 0,1 и 0,2, что потеря высоты H − h₂ равна μ · 4 м."),
        (Quantity("H", "H", "м"), Quantity("mu", "μ"), Quantity("m", "m", "кг"),
         Quantity("v", "v внизу", "м/с", 0.01), Quantity("h2", "h₂", "м", 0.01),
         Quantity("path", "путь до остановки", "м", 0.01)),
        "Чему равно g? Как по потере высоты найти коэффициент трения?",
        (("H", "x"), ("v", "x²")),
        (Parameter("H", "Начальная высота", "м", 0.5, 4, 3, 0.25),
         Parameter("mu", "Коэффициент трения на полу", "", 0, 0.5, 0, 0.05),
         Parameter("m", "Масса тела", "кг", 0.5, 5, 1, 0.5)),
        slide,
        scene="Жёлтый кружок съезжает с левого склона, проходит ровный участок длиной 4 м и поднимается справа. Участок "
              "белый без трения и красный с трением. Серый пунктир — начальная высота.\n\n"
              "На нижнем графике жёлтая кривая — кинетическая энергия, голубая — потенциальная, зелёная — их сумма. "
              "Вертикальная белая линия движется со временем.",
        idea="На гладком склоне потенциальная энергия mgH полностью переходит в кинетическую mv²/2. Масса сокращается: "
             "v² = 2gH, и график v² от H — прямая с наклоном 2g. Трение на полу превращает часть энергии в тепло. Его "
             "работа μmg · 4 м равна потерянной энергии, поэтому потеря высоты сразу даёт μ.",
        explanation="Наклон 19,6 м/с², и g = 9,81 м/с². С высоты 3 м скорость 7,67 м/с при любой массе.\n\n"
                    "При μ = 0,2 и H = 3 м тело поднимется справа только на 2,2 м: потеря 0,8 м = 0,2 · 4 м. При μ = 0,1 — на "
                    "2,6 м. Значит, μ = (H − h₂) : 4 м. До остановки при μ = 0,2 тело пройдёт по шероховатому полу 15 м, "
                    "пересекая его несколько раз.\n\n"
                    "Зелёная линия ступеньками спускается, когда тело на красном участке. Энергия не исчезла, а стала теплом.\n\n"
                    "Типичная ошибка — считать, что с высоты вдвое большей скорость вдвое больше. Она больше в 1,41 раза.",
    ),
    Experiment(
        "mechanics.statics", "Проверить условия равновесия балки на двух опорах.",
        ("Поставьте вторую опору на 3 м, «Масса груза» 10 кг, «Масса балки» 8 кг. Запишите силы N₁ и N₂ для "
         "«Положение груза» 0; 0,5; 1; 1,5; 2 и 3 м.",
         "Сложите N₁ и N₂ в каждой строке. Сравните сумму с полным весом (10 + 8) · 9,81 = 176,6 Н.",
         "Постройте график: N₂ по вертикали, x по горизонтали. Наклон равен mg/b = 32,7 Н/м.",
         "Поставьте вторую опору на 2,5 м. Двигайте груз вправо от 2,5 м по 0,1 м, пока балка не опрокинется. "
         "Сравните с числом «предел x»."),
        (Quantity("x", "x груза", "м"), Quantity("b", "b", "м"), Quantity("m", "m груза", "кг"),
         Quantity("M", "M балки", "кг"), Quantity("N1", "N₁", "Н", 0.01), Quantity("N2", "N₂", "Н", 0.01),
         Quantity("edge", "предел x", "м")),
        "Что показывает точка графика N₂(x) при x = 0? Чему равна N₁ в момент опрокидывания?",
        (("x", "x"), ("N2", "x")),
        (Parameter("x", "Положение груза", "м", 0, 4, 1, 0.1),
         Parameter("b", "Положение второй опоры", "м", 2, 4, 3, 0.1),
         Parameter("m", "Масса груза", "кг", 1, 20, 10, 1),
         Parameter("M", "Масса балки", "кг", 1, 20, 8, 1)),
        beam, equal_axes=False, axis_labels=("x, м", ""),
        scene="Белый прямоугольник — балка длиной 4 м на двух серых опорах 1 и 2, голубой квадрат — груз. Жёлтые стрелки "
              "вверх — силы опор N₁ и N₂. Голубая стрелка — вес груза, фиолетовая — вес балки, приложенный к её "
              "середине.\n\n"
              "На нижнем графике жёлтая прямая — N₁, зелёная — N₂ при разных положениях груза. Вертикальная белая линия "
              "отмечает груз.",
        idea="Балка неподвижна, если выполнены два условия. Силы вверх и вниз равны, и моменты сил вокруг любой точки "
             "уравновешены. Возьмём точку у первой опоры: N₂ · b = mg · x + Mg · 2 м. Отсюда N₂ растёт с x по прямой с "
             "наклоном mg/b. Сдвиг прямой — это доля веса самой балки.",
        explanation="Сумма сил всегда 176,6 Н. Наклон 32,7 Н/м, сдвиг 52,3 Н: столько вторая опора держит при x = 0, когда "
                    "груз стоит прямо над первой. Это её часть веса балки, 8 · 9,81 · 2 : 3.\n\n"
                    "При второй опоре на 2,5 м груз можно отодвинуть до 2,9 м. Там N₁ = 0, и вся нагрузка лежит на второй "
                    "опоре. На 3 м балка уже опрокидывается. Расчёт: груз отстоит от опоры на 0,4 м, середина балки на 0,5 м, "
                    "и 10 · 0,4 = 8 · 0,5.\n\n"
                    "Типичная ошибка — забыть вес балки. Опора может только толкать вверх: отрицательная N₁ означает, что "
                    "равновесия нет.",
    ),
    Experiment(
        "mechanics.non-inertial", "Превратить маятник в измеритель ускорения вагона.",
        ("Поставьте «Длина маятника» 1,5 м и «Затухание β» 0,5 1/с. Нажмите «Запустить» и дождитесь, пока маятник "
         "успокоится у зелёного пунктира.",
         "Запишите отклонение для «Ускорение вагона» −6; −3; −1,5; 1,5; 3 и 6 м/с². Минус означает ускорение влево.",
         "Постройте график: tg α по вертикали, a по горизонтали. Наклон равен 1/g.",
         "Поставьте ускорение 3 м/с² и сравните угол и период при длине 0,5 и 2 м.",
         "Уберите затухание и запустите опыт. Во сколько раз наибольшее отклонение больше угла равновесия?"),
        (Quantity("a", "a", "м/с²"), Quantity("L", "L", "м"), Quantity("alpha", "α", "°", 0.01),
         Quantity("tan", "tg α", "", 0.01), Quantity("felt", "натяжение на 1 кг", "Н", 0.01),
         Quantity("T", "T малых колебаний", "с", 0.005)),
        "Чему равно g? Почему угол не зависит от длины, а период зависит и от длины, и от ускорения?",
        (("a", "x"), ("tan", "x")),
        (Parameter("a", "Ускорение вагона", "м/с²", -8, 8, 3, 0.5),
         Parameter("L", "Длина маятника", "м", 0.5, 2, 1.5, 0.1),
         Parameter("beta", "Затухание β", "1/с", 0, 1, 0.3, 0.1)),
        carriage, axis_labels=("x в вагоне, м", "м"),
        scene="Белая рамка — вагон на серых колёсах, вы смотрите изнутри него. На белой нити висит жёлтый груз, зелёный "
              "пунктир — его положение равновесия. Жёлтая стрелка сверху — ускорение вагона. Тёмно-синий столб пробегает "
              "мимо.\n\n"
              "На нижнем графике жёлтая кривая — отклонение груза, зелёная прямая — угол равновесия. Вертикальная белая "
              "линия движется со временем.",
        idea="Когда вагон разгоняется, груз отстаёт. Пассажир объясняет это силой инерции −ma. Вместе с тяжестью mg она "
             "даёт наклонную «кажущуюся тяжесть», и нить встаёт вдоль неё: tg α = a/g. График tg α от a — прямая через "
             "ноль с наклоном 1/g. Значит, маятник измеряет ускорение, даже если не смотреть в окно.",
        explanation="При 3 м/с² угол 17,0°, tg α = 0,306; при 6 м/с² — 31,5° и 0,612. Наклон 0,102 с²/м, поэтому g = 1 : 0,102 "
                    "= 9,8 м/с².\n\n"
                    "Угол не зависит от длины: обе силы пропорциональны массе, длина в условие равновесия не входит. Период "
                    "зависит: 1,39 с при 0,5 м и 2,77 с при 2 м. Кажущаяся тяжесть √(g² + a²) чуть больше g, поэтому маятник "
                    "качается немного быстрее, чем на стоянке.\n\n"
                    "Без затухания груз пролетает равновесие и доходит до 34° — вдвое дальше. Типичная ошибка — измерить этот "
                    "первый взмах вместо угла равновесия. При постоянной скорости вагона нить висит вертикально.",
    ),
    Experiment(
        "mechanics.rigid-body", "Проверить, вокруг каких осей свободное вращение устойчиво.",
        ("Выберите «Тело»: книга. Поставьте угловую скорость 5 рад/с и отклонение ε = 1°. Запустите вращение вокруг "
         "длинной, средней и короткой стороны. Какое из них опрокидывается?",
         "Выберите среднюю сторону. Запишите время между переворотами при ε = 0,2; 0,4; 1; 2; 4 и 8°.",
         "Постройте график: T по вертикали, ln ε по горизонтали. Найдите λ = −2 : наклон.",
         "Сравните λ с формулой ω√((I₂ − I₁)(I₃ − I₂)/(I₁I₃)). Для книги при 5 рад/с она даёт 2,99 1/с.",
         "Поставьте ε = 1° и угловую скорость 10 рад/с. Во сколько раз сократилось время?"),
        (Quantity("axis", "ось", named=True), Quantity("w", "ω", "рад/с"), Quantity("tilt", "ε", "°"),
         Quantity("T", "T между переворотами", "с", 0.01), Quantity("dev", "наибольшее отклонение", "°", 0.01)),
        "Почему начальное отклонение в десять раз меньше лишь немного отодвигает переворот?",
        (("tilt", "ln x"), ("T", "x")),
        (Parameter("body", "Тело", "", 0, 2, 0, 1, SOLIDS),
         Parameter("axis", "Ось вращения", "", 1, 3, 2, 1,
                   (("Длинная сторона, I₁", 1), ("Средняя сторона, I₂", 2), ("Короткая сторона, I₃", 3))),
         Parameter("w", "Угловая скорость", "рад/с", 2, 12, 5, 0.5),
         Parameter("tilt", "Начальное отклонение ε", "°", 0.2, 10, 1, 0.2)),
        tumbling, axis_labels=("см", "см"),
        scene="Книга свободно вращается в невесомости. Жёлтый контур — передняя обложка, серый — задняя. Голубой "
              "стержень — выбранная ось тела, голубой след показывает путь его конца. Белый пунктир L — неизменный "
              "момент импульса.\n\n"
              "Нижний график — скорости вращения вокруг трёх осей: зелёная — длинной, голубая — средней, жёлтая — "
              "короткой. Вертикальная белая линия движется со временем.",
        idea="У тела три главные оси. Вокруг осей с наименьшим и наибольшим моментом инерции вращение устойчиво, вокруг "
             "средней — нет. Там малое отклонение растёт как снежный ком, в e раз за каждые 1/λ секунды. Поэтому время "
             "до переворота зависит от логарифма ε: график T от ln ε — прямая с наклоном −2/λ.",
        explanation="При ε = 1° ось длинной стороны отходит не дальше 2,2°, короткой — 0,7°, а средняя переворачивается почти "
                    "на 180° каждые 3,62 с. При ε = 0,2° время 4,69 с, при 2° — 3,16 с. Наклон −0,666 с, поэтому λ = 3,0 1/с, "
                    "как по формуле.\n\n"
                    "Отклонение в 10 раз меньше добавляет всего 1,5 с: рост идёт в геометрической прогрессии и быстро "
                    "навёрстывает разницу. При скорости 10 рад/с время вдвое меньше, 1,81 с.\n\n"
                    "Типичная ошибка — искать внешнюю силу, которая переворачивает книгу. Её нет, момент импульса постоянен. "
                    "Поэтому брошенный телефон тоже кувыркается. Сопротивление воздуха не учтено.",
    ),
    Experiment(
        "mechanics.chaos", "Проследить путь к хаосу и измерить показатель Ляпунова.",
        ("Выберите «Вся диаграмма» и ведите «Параметр r» от 2,8 вправо. Найдите значения, где период становится 2, "
         "4 и 8. Точные значения ставьте стрелками на клавиатуре.",
         "Включите участок «Каскад удвоений» и найдите r, где период становится 16. Во сколько раз отрезок с "
         "периодом 4 длиннее отрезка с периодом 8?",
         "Поставьте r = 3,9 и x₀ = 0,35. Запишите n расхождения для δ = 10⁻³, 10⁻⁴, 10⁻⁵, 10⁻⁶, 10⁻⁸ и 10⁻¹⁰.",
         "Постройте график: n по вертикали, ln δ по горизонтали. Сравните λ ≈ −1 : наклон со значением λ под "
         "графиком.",
         "Включите участок «Окно периода 3» и найдите r, при котором период равен 3."),
        (Quantity("r", "r"), Quantity("x0", "x₀"), Quantity("d", "δ"), Quantity("n", "n расхождения"),
         Quantity("period", "период"), Quantity("lam", "λ")),
        "Как надо изменить δ, чтобы удлинить прогноз вдвое? Почему это быстро становится невозможно?",
        (("d", "ln x"), ("n", "x")),
        (Parameter("r", "Параметр r", "", 2.5, 4, 3.9, 0.001),
         Parameter("x0", "Начальное значение x₀", "", 0.05, 0.95, 0.3, 0.05),
         Parameter("d", "Различие запусков δ", "", 0, 1, 1e-6, 1,
                   tuple((f"10{power}", 10.0 ** -value) for value, power in
                         ((2, "⁻²"), (3, "⁻³"), (4, "⁻⁴"), (5, "⁻⁵"), (6, "⁻⁶"), (8, "⁻⁸"), (10, "⁻¹⁰")))),
         Parameter("window", "Участок диаграммы", "", 0, 2, 0, 1, WINDOWS)),
        logistic, equal_axes=False, axis_labels=("r", "x"),
        scene="Рисунок — диаграмма отображения x → r·x·(1 − x). По горизонтали r, светлые места — значения x, к которым "
              "приходит система. Вертикальная линия стоит на вашем r. Белая и красная точки — два запуска с разницей δ.\n\n"
              "Нижний график — их значения шаг за шагом: голубая линия — первый запуск, красная — второй. Белая "
              "вертикаль показывает номер шага.",
        idea="Простое правило без случайности ведёт себя по-разному. При малом r система выбирает одно значение, затем "
             "чередует 2, 4, 8 — и приходит к хаосу. В хаосе различие двух запусков растёт примерно как δ · e^(λn). "
             "Число шагов до заметного расхождения зависит от ln δ почти по прямой с наклоном −1/λ. Величина λ — "
             "показатель Ляпунова.",
        explanation="Период 2 начинается у r = 3,000, период 4 — у 3,449, период 8 — у 3,544, период 16 — у 3,564. Отрезки "
                    "0,095 и 0,020 отличаются примерно в 4,7 раза, это близко к числу Фейгенбаума 4,67. Период 3 есть, "
                    "например, при r = 3,83.\n\n"
                    "При r = 3,9 двойники расходятся на шаге 8 для δ = 10⁻³ и на шаге 40 для 10⁻¹⁰. Наклон около −2,0, поэтому "
                    "λ ≈ 0,5; программа даёт 0,496. При другом x₀ наклон может отличаться на 20 %: рост в среднем постоянный, "
                    "но на каждом шаге разный.\n\n"
                    "Чтобы удвоить прогноз, δ нужно возвести в квадрат: вместо 10⁻⁵ взять 10⁻¹⁰. Скоро не хватит точности "
                    "никакого прибора. Типичная ошибка — называть хаос случайностью.",
    ),
)

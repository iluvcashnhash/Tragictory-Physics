"""Thermodynamics bench: processes of a gas, entropy, capillaries, speeds, cycles, diffusion."""
import math

import numpy as np

from .core import (
    BLUE, G, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Cloud, Body, Curve, Experiment,
    Heatmap, Label, Line, Parameter, Quantity, Run,
)

R = 8.314
K = 1.380649e-23
PROCESSES = (("Изобарный", 0.0), ("Изохорный", 1.0), ("Изотермический", 2.0), ("Адиабатный", 3.0))
FREEDOM = (("Одноатомный", 3.0), ("Двухатомный", 5.0))
SPEED_GASES = (("Водород H₂", 2.016), ("Гелий He", 4.003), ("Азот N₂", 28.01), ("Аргон Ar", 39.95),
               ("Ксенон Xe", 131.3))


def ru(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def fold(x: np.ndarray, length) -> np.ndarray:
    """Coordinate of a particle that bounces elastically between 0 and ``length``."""
    return length - np.abs(x % (2 * length) - length)


def gas_in_cylinder(volume: np.ndarray, bottom: float, top: float) -> tuple[list[Line], Cloud]:
    """Cylinder with a piston at ``volume`` and molecules that share the space evenly."""
    rng = np.random.default_rng(2)
    phase = np.linspace(0, 1, len(volume))[:, None]
    x, y = rng.random((2, 45))
    vx, vy = rng.normal(0, 5, (2, 45))
    height = top - bottom
    walls = Line(np.array([1.02 * volume.max(), 0, 0, 1.02 * volume.max()]),
                 np.array([top, top, bottom, bottom]), WHITE)
    piston = Line(np.column_stack([volume, volume]), np.tile([bottom, top], (len(volume), 1)), YELLOW, 6)
    cloud = Cloud(volume[:, None] * (0.03 + 0.94 * fold(x + vx * phase, 1)),
                  bottom + height * (0.08 + 0.84 * fold(y + vy * phase, 1)), BLUE, 5)
    return [walls, piston], cloud


def growing_hatch(x: np.ndarray, y: np.ndarray, frames: int, color: str) -> Line:
    """Hatching under a graph that appears together with the motion along it."""
    lines = 60
    at = np.linspace(0, 1, lines)
    source = np.linspace(0, 1, len(x))
    hx, hy = np.interp(at, source, x), np.interp(at, source, y)
    px = np.column_stack([hx, hx, np.full(lines, np.nan)]).ravel()
    py = np.column_stack([0 * hy, hy, np.full(lines, np.nan)]).ravel()
    shown = np.repeat(at, 3) <= np.linspace(0, 1, frames)[:, None] + 1e-12
    return Line(np.where(shown, px, np.nan), np.where(shown, py, np.nan), color, 1)


def gas_process(p) -> Run:
    """Quasi-static process of one mole of an ideal gas; volumes in litres, pressures in kPa."""
    kind, i, t1, ratio = int(p["kind"]), p["i"], p["T"], p["ratio"]
    v1 = 10.0
    p1 = R * t1 / v1
    share = np.linspace(0, 1, 301)
    grow = 1 + (ratio - 1) * share
    gamma = (i + 2) / i
    if kind == 0:
        volume, pressure = v1 * grow, np.full_like(grow, p1)
    elif kind == 1:
        volume, pressure = np.full_like(grow, v1), p1 * grow
    elif kind == 2:
        volume, pressure = v1 * grow, p1 / grow
    else:
        volume, pressure = v1 * grow, p1 * grow**-gamma
    temperature = pressure * volume / R
    energy = i / 2 * R * (temperature - t1)
    work = {0: R * t1 * (grow - 1), 1: 0 * grow, 2: R * t1 * np.log(grow), 3: -energy}[kind]
    heat = energy + work
    t = 6 * share
    high = 1.1 * max(pressure.max(), p1)
    right = 1.12 * max(volume.max(), 2 * v1)
    v = np.linspace(0.05 * right, right, 160)
    isotherm = R * t1 / v
    visible = isotherm <= high
    lines, cloud = gas_in_cylinder(volume, 1.12 * high, 1.5 * high)
    if kind != 1:
        lines.append(growing_hatch(volume, pressure, len(t), GREEN if ratio >= 1 else RED))
    lines += [Line(np.array([0, 0, right]), np.array([high, 0, 0]), GREY, 1.5),
              Line(v[visible], isotherm[visible], GREY, 1.5, True), Line(volume, pressure, YELLOW, 3)]
    note = ("Объём не меняется: газ не совершает работы, вся теплота идёт на внутреннюю энергию." if kind == 1 else
            "Штриховка — работа газа. Пунктир — изотерма начальной температуры." if ratio >= 1 else
            "Газ сжимают: его работа отрицательна. Пунктир — изотерма начальной температуры.")
    return Run(
        t, {"dT": temperature[-1] - t1, "T2": temperature[-1], "A": work[-1], "dU": energy[-1],
            "Q": heat[-1]},
        bodies=[Body(volume, pressure, YELLOW, 14)], lines=lines, clouds=[cloud],
        curves=[Curve("теплота Q, Дж", heat, RED), Curve("работа газа A, Дж", work, GREEN),
                Curve("изменение энергии ΔU, Дж", energy, BLUE)],
        curve_axis="время, с", note=note, playback=6, view=((-0.04 * right, right), (-0.06 * high, 1.55 * high)),
    )


def log_factorials(n: int) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])


def free_expansion(p) -> Run:
    """Collisionless argon released from the left half of a box 20 cm long."""
    n, length, height = int(p["N"]), 20.0, 10.0
    sigma = math.sqrt(K * p["T"] / (39.95 * 1.66054e-27)) / 10  # cm/ms
    rng = np.random.default_rng([int(p["trial"]), n])
    x0, y0 = rng.random(n) * length / 2, rng.random(n) * height
    vx, vy = rng.normal(0, sigma, (2, n))
    t = np.linspace(-1, 9, 501)
    free = x0 + vx * t[:, None]
    x = np.where(t[:, None] < 0, fold(free, length / 2), fold(free, length))
    y = fold(y0 + vy * t[:, None], height)
    left = (x < length / 2).sum(axis=1)
    # Equilibrium statistics from many later moments.
    late = np.linspace(10, 410, 1200)[:, None]
    shares = (fold(x0 + vx * late, length) < length / 2).mean(axis=1)
    logs = log_factorials(n)
    entropy = logs[n] - logs[left] - logs[n - left]
    wall = np.where(t < 0, height, 0.0)
    return Run(
        t, {"share": 100 * float(shares.mean()), "delta": 100 * float(shares.std()),
            "dS": n * math.log(2), "lg": -n * math.log10(2)},
        lines=[Line(np.array([0, length, length, 0, 0]), np.array([0, 0, height, height, 0]), WHITE),
               Line(np.full(2, length / 2), np.array([0, height]), GREY, 1, True),
               Line(np.full((len(t), 2), length / 2), np.column_stack([0 * wall, wall]), YELLOW, 5)],
        clouds=[Cloud(x, y, BLUE, 8 if n <= 200 else 5)],
        curves=[Curve("доля частиц слева", left / n, BLUE),
                Curve("энтропия ln Ω на частицу", entropy / n, YELLOW),
                Curve("предел ln 2", np.full_like(t, math.log(2)), GREY)],
        curve_axis="t, мс", playback=10, view=((-0.6, 20.6), (-0.5, 10.5)),
        note="Перегородку убирают при t = 0. Газ разрежен: частицы сталкиваются только со стенками.",
    )


# Surface tension N/m, density kg/m³, contact angle with clean glass.
CAPILLARY_LIQUIDS = ((0.0728, 998.0, 0.0), (0.0223, 789.0, 0.0), (0.0634, 1261.0, 0.0), (0.485, 13546.0, 140.0))


def capillary(p) -> Run:
    """Jurin height in a glass tube; the width of the drawn tube is exaggerated."""
    tension, density, angle = CAPILLARY_LIQUIDS[int(p["liquid"])]
    cosine, g = math.cos(math.radians(angle)), p["g"]

    def rise(diameter):
        return 4 * tension * cosine / (density * g * diameter / 1000) * 1000

    h, d = float(rise(p["d"])), p["d"]
    level = 100.0  # the picture is composed for |h| = 100 and scaled to millimetres at the end
    up = 1 if h > 0 else -1
    half = 6 + 5 * d
    top, bottom = (1.35, -0.45) if up > 0 else (0.5, -1.5)
    top, bottom = top * level, bottom * level
    arc = np.linspace(-1, 1, 61)

    def meniscus(centre, width, edge):
        """Circular arc through the axis point at ``edge`` with the right contact angle."""
        if abs(cosine) < 1e-9:
            return centre + width * arc, np.full_like(arc, edge)
        radius = width / abs(cosine)
        return centre + width * arc, edge + up * (radius - np.sqrt(np.maximum(radius**2 - (width * arc) ** 2, 0)))

    x, y = meniscus(0, half, up * level)
    column = np.linspace(-half, half, 17)[1:-1]
    surface = np.interp(column, x, y)
    floor = bottom + 6
    fill_x = np.column_stack([column, column, np.full(15, np.nan)]).ravel()
    fill_y = np.column_stack([np.full(15, floor), surface, np.full(15, np.nan)]).ravel()
    cx, width = 175.0, 34.0
    middle = (top + bottom) / 2
    zx, zy = meniscus(cx, width, middle)
    zoom_x = np.linspace(-width, width, 35)[1:-1]
    zoom_y = np.interp(cx + zoom_x, zx, zy)
    zoom_fill_x = np.column_stack([cx + zoom_x, cx + zoom_x, np.full(33, np.nan)]).ravel()
    zoom_fill_y = np.column_stack([np.full(33, middle - 60), zoom_y, np.full(33, np.nan)]).ravel()
    liquid = GREY if up < 0 else BLUE
    lines = [
        Line(fill_x, fill_y, liquid, 1.5), Line(x, y, liquid, 3),
        Line(np.array([-95.0, -half - 2]), np.zeros(2), liquid, 3), Line(np.array([half + 2, 95.0]), np.zeros(2), liquid, 3),
        Line(np.array([-95.0, -95, 95, 95]), np.array([12.0, bottom, bottom, 12]), WHITE),
        *[Line(np.full(2, side * (half + 1)), np.array([floor, top]), WHITE, 3) for side in (-1, 1)],
        Line(np.array([half + 4, half + 28]), np.full(2, up * level), YELLOW, 1.5, True),
        Line(np.full(2, half + 22), np.array([0, up * level]), YELLOW, 2),
        Line(zoom_fill_x, zoom_fill_y, liquid, 1.5), Line(zx, zy, liquid, 3),
        *[Line(np.full(2, cx + side * (width + 1)), np.array([middle - 60, middle + 60]), WHITE, 4) for side in (-1, 1)],
    ]
    scale = abs(h) / level
    for line in lines:
        line.x, line.y = line.x * scale, line.y * scale
    labels = [Label("h = " + ru(h, 1) + " мм", half + 52, up * level / 2, YELLOW),
              Label("мениск крупно", cx, middle + 70), Label(f"θ = {angle:.0f}°", cx, middle - 70)]
    for label in labels:
        label.x, label.y = label.x * scale, label.y * scale
    diameters = np.linspace(0.1, 2, 200)
    place = "поднялась" if up > 0 else "опустилась: жидкость не смачивает стекло"
    return Run(
        STILL, {"h": h, "rho": density, "theta": angle}, lines=lines, labels=labels,
        curves=[Curve("высота h, мм", rise(diameters), liquid, diameters)], curve_axis="диаметр трубки, мм", marker=d,
        note=f"Жидкость {place}. Высота показана в миллиметрах, ширина трубки сильно увеличена.",
        view=((-100 * scale, 225 * scale), ((bottom - 5) * scale, (top + 5) * scale)),
    )


def fraction_faster(x):
    """Share of molecules faster than ``x`` most probable speeds."""
    return math.erfc(x) + 2 * x / math.sqrt(math.pi) * math.exp(-x * x)


def maxwell_speeds(p) -> Run:
    """Molecules with Maxwellian velocities in a box 10 cm long, seen from the side."""
    molar, temperature, limit = p["M"] / 1000, p["T"], p["v"]
    top_speed = math.sqrt(2 * R * temperature / molar)
    velocity = np.random.default_rng(7).normal(0, top_speed / math.sqrt(2), (400, 3))
    speed = np.sqrt((velocity**2).sum(axis=1))
    place = np.random.default_rng(8).random((400, 2)) * (10, 5)
    t = np.linspace(0, 0.5, 501)  # ms; 1 m/s is 0.1 cm/ms
    x = fold(place[:, 0] + 0.1 * velocity[:, 0] * t[:, None], 10)
    y = fold(place[:, 1] + 0.1 * velocity[:, 1] * t[:, None], 5)
    fast = speed > limit
    clouds = [Cloud(x[:, group], y[:, group], color, 7)
              for group, color in ((~fast, BLUE), (fast, YELLOW)) if group.any()]
    v = np.linspace(0, 3.2 * top_speed, 400)
    s = v / top_speed
    density = 4 / math.sqrt(math.pi) * s**2 * np.exp(-(s**2)) / top_speed * 1000
    counts, edges = np.histogram(speed, bins=16, range=(0, 3.2 * top_speed))
    centres = (edges[1:] + edges[:-1]) / 2
    return Run(
        t, {"vp": top_speed, "mean": top_speed * 2 / math.sqrt(math.pi), "rms": top_speed * math.sqrt(1.5),
            "share": 100 * fraction_faster(limit / top_speed)},
        clouds=clouds, lines=[Line(np.array([0, 10, 10, 0, 0]), np.array([0, 0, 5, 5, 0]), WHITE)],
        curves=[Curve("f(v), 1/(км/с)", density, BLUE, v),
                Curve("400 молекул в сосуде", counts / 400 / (edges[1] - edges[0]) * 1000, YELLOW, centres, True)],
        curve_axis="скорость v, м/с", marker=limit, playback=12, view=((-0.3, 10.3), (-0.3, 5.3)),
        note="Жёлтые молекулы быстрее выбранной границы. Показаны проекции скоростей на плоскость экрана.",
    )


def heat_cycle(p) -> Run:
    """Carnot or Otto cycle of one mole of a diatomic gas on the T–S plane."""
    otto, hot, cold, r = p["kind"] == 1, p["T1"], p["T2"], p["r"]
    heat_capacity, share = 2.5 * R, np.linspace(0, 1, 100)
    v0, still = 1.0, np.ones(100)
    squeezed = cold * r**0.4
    possible = not otto or squeezed < hot
    if otto:
        # a → b compression, b → c heating, c → d expansion, d → a cooling.
        peak = hot if possible else squeezed
        exhaust = peak / r**0.4
        big, small = r * v0, v0
        volume = np.concatenate([big + (small - big) * share, small * still, small + (big - small) * share, big * still])
        temperature = np.concatenate([cold * (big / volume[:100]) ** 0.4, squeezed + (peak - squeezed) * share,
                                      peak * (small / volume[200:300]) ** 0.4, exhaust + (cold - exhaust) * share])
        entropy = np.concatenate([0 * share, heat_capacity * np.log(temperature[100:200] / squeezed),
                                  heat_capacity * math.log(peak / squeezed) * still,
                                  heat_capacity * np.log(temperature[300:] / cold)])
        q1, q2 = heat_capacity * (peak - squeezed), heat_capacity * (exhaust - cold)
    else:
        stretch = (hot / cold) ** 2.5
        stages = [v0 * r**share, v0 * r * stretch**share, v0 * r * stretch * r**-share, v0 * stretch ** (1 - share)]
        volume = np.concatenate(stages)
        jump = R * math.log(r)
        temperature = np.concatenate([hot * still, hot * stretch ** (-0.4 * share), cold * still,
                                      cold * stretch ** (0.4 * share)])
        entropy = np.concatenate([jump * share, jump * still, jump * (1 - share), 0 * share])
        q1, q2 = hot * jump, cold * jump
    pressure = R * temperature / volume  # kPa when the volume is in litres
    t = np.linspace(0, 8, 400)
    efficiency = 100 * (1 - q2 / q1) if possible and q1 > 0 else None
    span = max(float(entropy.max()), 1.0)
    high = 1.12 * max(float(temperature.max()), hot)
    # The gas column stands above the diagram, scaled to its width.
    drawn = volume / volume.max() * span
    lines, cloud = gas_in_cylinder(drawn, 1.06 * high, 1.36 * high)
    if possible:
        inner = np.linspace(0, span, 42)[1:-1]
        if otto:
            low, up = cold * np.exp(inner / heat_capacity), squeezed * np.exp(inner / heat_capacity)
        else:
            low, up = np.full(40, cold), np.full(40, hot)
        gap = np.full(40, np.nan)
        lines.append(Line(np.column_stack([inner, inner, gap]).ravel(), np.column_stack([low, up, gap]).ravel(), GREEN, 1))
    lines += [Line(np.array([0, 0, 1.1 * span]), np.array([high, 0, 0]), GREY, 1.5),
              Line(np.array([0, 1.1 * span]), np.full(2, hot), RED, 1.5, True),
              Line(np.array([0, 1.1 * span]), np.full(2, cold), BLUE, 1.5, True),
              Line(entropy, temperature, YELLOW, 3)]
    return Run(
        t, {"Q1": q1 if possible else None, "Q2": q2 if possible else None,
            "A": q1 - q2 if possible else None, "eta": efficiency, "limit": 100 * (1 - cold / hot)},
        bodies=[Body(entropy, temperature, YELLOW, 15)], lines=lines, clouds=[cloud],
        labels=[Label("T₁", 1.13 * span, hot, RED), Label("T₂", 1.13 * span, cold, BLUE)],
        curves=[Curve("давление p, кПа", pressure, YELLOW, volume)], curve_axis="объём V, л",
        note=("Зелёная площадь — работа за цикл. Вверху — цилиндр с поршнем." if possible else
              f"Уже при сжатии газ нагрелся до {squeezed:.0f} К, выше T₁: подвести теплоту нельзя, двигатель не работает."),
        playback=8, view=((-0.06 * span, 1.2 * span), (-0.05 * high, 1.4 * high)),
    )


# Rounded diffusion coefficient in air at 273 K and 100 kPa, cm²/s.
DIFFUSION_GASES = (("Водород", 0.61), ("Водяной пар", 0.22), ("Углекислый газ", 0.138))
DIFFUSION_MOLAR = {0.61: 2, 0.22: 18, 0.138: 44}
START_WIDTH = 1.0  # cm


def diffusion(p) -> Run:
    """Spreading of a thin layer of another gas in a long tube with still air."""
    rate = p["gas"] * (p["T"] / 273.15) ** 1.75 * 100 / p["p"]
    t = np.linspace(0, p["t"], 301)
    sigma = np.sqrt(START_WIDTH**2 + 2 * rate * t)
    rng = np.random.default_rng(5)
    steps = rng.normal(0, 1, (len(t), 500)) * np.sqrt(np.diff(sigma**2, prepend=0))[:, None]
    x = np.cumsum(steps, axis=0)
    y = fold(rng.random(500) * 20 + np.cumsum(rng.normal(0, 0.5, (len(t), 500)), axis=0), 20) - 10
    reach = 80.0
    axis = np.linspace(-reach, reach, 321)

    def profile(width):
        return START_WIDTH / width * np.exp(-(axis**2) / (2 * width**2))

    end = float(sigma[-1])
    peak = START_WIDTH / math.sqrt(START_WIDTH**2 + rate * t[-1] / 2)
    return Run(
        t, {"M": DIFFUSION_MOLAR[p["gas"]], "sigma": end},
        clouds=[Cloud(np.clip(x, -reach, reach), y, BLUE, 4)],
        heatmaps=[Heatmap(np.tile(np.sqrt(profile(sigma[:, None]))[:, None, :], (1, 2, 1)), (-reach, reach), (-19, -13), (0, 1))],
        lines=[*[Line(np.array([-reach, reach]), np.full(2, level), WHITE) for level in (-10.5, 10.5)],
               *[Line(np.column_stack([side * sigma, side * sigma]), np.tile([-10.5, 10.5], (len(t), 1)), YELLOW, 2, True)
                 for side in (-1, 1)]],
        labels=[Label("±σ", 0, 15, YELLOW), Label("концентрация", -reach + 14, -23)],
        curves=[Curve(label, profile(math.sqrt(START_WIDTH**2 + 2 * rate * part * t[-1])) / peak, color, axis)
                for label, part, color in (("концентрация через t/4, отн. ед.", 0.25, GREY),
                                           ("через t/2", 0.5, VIOLET), ("в конце", 1, YELLOW))],
        curve_axis="x, см", playback=8, view=((-reach - 2, reach + 2), (-28, 20)),
        note="Воздух неподвижен, конвекции нет. Начальная ширина слоя σ₀ = 1 см.",
    )


EXPERIMENTS = (
    Experiment(
        "thermal.first-law", "Измерить теплоёмкости газа и проверить первое начало термодинамики.",
        ("Оставьте изобарный процесс, одноатомный газ и 300 К. Нажмите «Запустить», затем запишите результаты "
         "при отношении V₂/V₁ = 0,5; 1,2; 1,5; 2; 2,5 и 3.",
         "Постройте график: по вертикали Q, по горизонтали ΔT. Наклон — молярная теплоёмкость Cp, ведь в "
         "цилиндре 1 моль.",
         "Удалите строки журнала, выберите изохорный процесс (теперь ползунок задаёт p₂/p₁) и повторите шаги 1 "
         "и 2. Найдите CV и разность Cp − CV.",
         "Выберите изотермический процесс и отношение 3. Сравните Q и A.",
         "Выберите адиабатный процесс с тем же отношением 3. За счёт чего газ совершил работу?"),
        (Quantity("i", "i"), Quantity("T", "T₁", "К"), Quantity("ratio", "отношение"), Quantity("dT", "ΔT", "К", 0.005),
         Quantity("A", "A", "Дж", 0.01), Quantity("dU", "ΔU", "Дж", 0.01), Quantity("Q", "Q", "Дж", 0.01)),
        "Чему равна разность Cp − CV? С какой известной постоянной она совпадает?",
        (("dT", "x"), ("Q", "x")),
        (Parameter("kind", "Процесс", "", 0, 3, 0.0, 1, PROCESSES),
         Parameter("i", "Газ", "", 3, 5, 3.0, 1, FREEDOM),
         Parameter("T", "Начальная температура", "К", 200, 500, 300, 20),
         Parameter("ratio", "V₂/V₁ (для изохоры p₂/p₁)", "", 0.5, 3, 2, 0.1)),
        gas_process, equal_axes=False, axis_labels=("V, л", "p, кПа"),
        scene="Вверху цилиндр: голубые точки — 1 моль газа, жёлтая черта — поршень. Ниже диаграмма p–V: жёлтая "
              "линия — процесс, точка — текущее состояние, серый пунктир — изотерма начальной температуры. "
              "Штриховка под линией — работа газа: зелёная при расширении, красная при сжатии. На нижнем графике "
              "— полученная теплота Q (красная линия), работа A (зелёная) и изменение энергии ΔU (голубая); "
              "белая черта — текущий момент.",
        idea="Первое начало: теплота идёт на работу и на изменение внутренней энергии, Q = A + ΔU. Если "
             "нагревать 1 моль при постоянном давлении, Q = Cp·ΔT; при постоянном объёме работы нет и Q = CV·ΔT. "
             "Поэтому график Q от ΔT — прямая через нуль, а её наклон сразу даёт молярную теплоёмкость процесса. "
             "Разность двух наклонов показывает, сколько энергии уходит на работу.",
        explanation="Для одноатомного газа Cp ≈ 20,8 и CV ≈ 12,5 Дж/(моль·К), разность 8,3 — это газовая "
                    "постоянная R. Такую работу совершает 1 моль, расширяясь при нагреве на 1 К. Для "
                    "двухатомного газа Cp ≈ 29,1, но разность та же.\n\n"
                    "При изотермическом расширении втрое Q = A = 2740 Дж, энергия не меняется. При адиабатном Q "
                    "= 0, газ совершает 1943 Дж работы за счёт внутренней энергии и остывает от 300 до 144 К.\n\n"
                    "Типичная ошибка — считать, что без теплоты температура не меняется: адиабатный процесс это "
                    "опровергает. Процессы в модели медленные, газ идеальный.",
    ),
    Experiment(
        "thermal.second-law", "Проследить за ростом энтропии и выяснить, когда отклонения от равновесия заметны.",
        ("Установите число частиц 10 и нажмите «Запустить». Возвращаются ли они все в левую половину хотя бы на "
         "мгновение?",
         "Установите 1000 частиц и запустите опыт снова. Сравните, насколько дрожит голубая кривая.",
         "Запишите в журнал δ для N = 10, 50, 100, 200, 300, 500, 700 и 1000. Для каждого N ставьте новый номер "
         "опыта.",
         "Постройте график: по вертикали «δ доли слева» с преобразованием 1/x², по горизонтали N. Прямая через "
         "нуль означает, что δ убывает как 1/√N.",
         "Сравните «lg w возврата» при N = 10 и N = 1000: это десятичный логарифм вероятности найти все частицы "
         "слева."),
        (Quantity("N", "N"), Quantity("trial", "опыт"), Quantity("share", "слева в среднем", "%"),
         Quantity("delta", "δ доли слева", "%"), Quantity("dS", "ΔS/k"), Quantity("lg", "lg w возврата")),
        "Во сколько раз уменьшается отклонение, когда частиц становится в 100 раз больше? Почему мы не видим, как воздух собирается в половине комнаты?",
        (("N", "x"), ("delta", "1/x²")),
        (Parameter("N", "Число частиц N", "", 10, 1000, 100, 10),
         Parameter("T", "Температура", "К", 100, 600, 300, 50),
         Parameter("trial", "Номер опыта", "", 1, 20, 1, 1)),
        free_expansion, axis_labels=("x, см", "y, см"),
        scene="Белая рамка — ящик, голубые точки — атомы аргона. До t = 0 все они слева от жёлтой перегородки, "
              "затем её убирают; серый пунктир отмечает середину. На нижнем графике голубая кривая — доля частиц "
              "слева, жёлтая — энтропия на одну частицу (логарифм числа способов ln Ω, делённый на N), серая "
              "прямая — её предел ln 2 ≈ 0,69. Белая черта — текущий момент.",
        idea="Равномерное распределение можно получить гораздо большим числом способов, чем скопление в одной "
             "половине, поэтому газ сам приходит к нему. Доля частиц слева продолжает колебаться около 50 %. "
             "Теория вероятностей даёт для этих отклонений δ = 50 %/√N. Тогда 1/δ² пропорционально N: в осях N и "
             "1/δ² получается прямая через нуль.",
        explanation="δ около 16 % при N = 10 и около 1,6 % при N = 1000: частиц в 100 раз больше, отклонение в "
                    "10 раз меньше. Наклон прямой около 0,0004, то есть 1/50²; разброс точек в несколько "
                    "процентов естествен, ведь δ измерено по конечному времени.\n\n"
                    "Запись lg w = −3 означает, что 10 частиц соберутся слева примерно раз на тысячу проверок. "
                    "Для 1000 частиц lg w = −301, а в комнате частиц около 10²⁷ — ждать бесполезно.\n\n"
                    "Возврат не запрещён законами механики, он лишь невероятен. Типичная ошибка — думать, что в "
                    "равновесии движение прекращается: оно продолжается, меняются только состояния частиц.",
    ),
    Experiment(
        "thermal.surface-tension", "Определить поверхностное натяжение по подъёму жидкости в капилляре.",
        ("Оставьте воду и Землю. Запишите в журнал высоту h при внутреннем диаметре 0,2; 0,4; 0,5; 0,8; 1 и 2 "
         "мм.",
         "Постройте график: по вертикали h, по горизонтали d с преобразованием 1/x.",
         "Наклон получится в мм². Умножьте его на 10⁻⁶ и найдите σ = наклон·ρg / 4 при ρ = 998 кг/м³ и g = 9,81 "
         "м/с².",
         "Удалите строки, выберите этиловый спирт (плотность 789 кг/м³) и повторите измерения.",
         "Верните диаметр 0,5 мм. Сравните воду на Земле и на Луне, затем выберите ртуть: почему высота "
         "отрицательная?"),
        (Quantity("d", "d", "мм"), Quantity("g", "g", "м/с²"), Quantity("rho", "ρ", "кг/м³"),
         Quantity("theta", "θ", "°"), Quantity("h", "h", "мм", 0.01)),
        "Какое поверхностное натяжение получилось у воды и спирта? Как изменится высота подъёма на Луне?",
        (("d", "1/x"), ("h", "x")),
        (Parameter("liquid", "Жидкость", "", 0, 3, 0.0, 1,
                   (("Вода", 0.0), ("Этиловый спирт", 1.0), ("Глицерин", 2.0), ("Ртуть", 3.0))),
         Parameter("d", "Внутренний диаметр", "мм", 0.1, 2, 0.5, 0.1),
         Parameter("g", "Место опыта", "", 1, 10, G, 1, (("Земля", G), ("Марс", 3.71), ("Луна", 1.62)))),
        capillary, axis_labels=("", "высота, мм"),
        scene="Стеклянная трубка опущена в сосуд с жидкостью. Белые линии — стекло, голубая заливка — вода, "
              "спирт или глицерин, серая — ртуть. Жёлтая стойка с пунктиром отмечает высоту h над уровнем в "
              "сосуде. Справа крупно показана поверхность жидкости в трубке — мениск — и краевой угол θ. Нижний "
              "график — высота h в зависимости от диаметра трубки, белая черта — выбранный диаметр.",
        idea="Смачивающая жидкость поднимается по стенкам, и поверхностное натяжение держит столб, пока его вес "
             "не уравновесит силу. Отсюда h = 4σ·cos θ / (ρgd): чем тоньше трубка, тем выше столб. График h от "
             "1/d — прямая через нуль, а её наклон равен 4σ·cos θ / (ρg). Зная плотность и g, находим "
             "поверхностное натяжение σ.",
        explanation="Для воды наклон около 29,7 мм², то есть 29,7·10⁻⁶ м², и σ = 29,7·10⁻⁶·998·9,81 / 4 ≈ 0,073 "
                    "Н/м. Для спирта наклон 11,5 мм², σ ≈ 0,022 Н/м.\n\n"
                    "На Луне g в 6 раз меньше, и вода в трубке 0,5 мм поднимется на 360 мм вместо 59 мм. Ртуть "
                    "не смачивает стекло (θ = 140°), мениск выпуклый, и уровень опускается: −22 мм при том же "
                    "диаметре.\n\n"
                    "Типичная ошибка — забыть перевести миллиметры в метры. Формула верна, пока диаметр много "
                    "меньше высоты столба; для 2 мм она уже приближённая.",
    ),
    Experiment(
        "thermal.maxwell-distribution", "Проверить, как скорости молекул зависят от температуры и молярной массы.",
        ("Оставьте азот и границу скорости 600 м/с, нажмите «Запустить». Запишите в журнал результаты при "
         "температурах 100, 300, 500, 700, 1000 и 1500 К.",
         "Постройте график: по вертикали «v квадратичная» с преобразованием x², по горизонтали T. Наклон равен "
         "3R/M; найдите R, взяв M = 0,028 кг/моль.",
         "Верните 300 К и сравните кривые водорода и ксенона. У какого газа разброс скоростей больше?",
         "Выберите азот и установите границу скорости 1000 м/с. Сравните долю быстрых молекул при 300 и 600 К."),
        (Quantity("M", "M", "г/моль"), Quantity("T", "T", "К"), Quantity("vp", "v вероятная", "м/с", 0.01),
         Quantity("mean", "v средняя", "м/с", 0.01), Quantity("rms", "v квадратичная", "м/с", 0.01),
         Quantity("v", "граница", "м/с"), Quantity("share", "быстрее границы", "%")),
        "Какое значение R получилось? Почему доля быстрых молекул растёт намного сильнее, чем их средняя скорость?",
        (("T", "x"), ("rms", "x²")),
        (Parameter("M", "Газ", "", 2, 132, 28.01, 1, SPEED_GASES),
         Parameter("T", "Температура", "К", 100, 1500, 300, 50),
         Parameter("v", "Граница скорости", "м/с", 0, 3000, 600, 50)),
        maxwell_speeds, axis_labels=("x, см", "y, см"),
        scene="В белом сосуде движутся 400 молекул. Жёлтые быстрее выбранной границы скорости, голубые — "
              "медленнее. На нижнем графике голубая кривая — распределение Максвелла f(v): чем она выше, тем "
              "чаще встречается такая скорость. Жёлтые точки — скорости этих 400 молекул. Белая черта — граница "
              "скорости; площадь под кривой справа от неё равна доле быстрых молекул.",
        idea="Средняя энергия молекулы зависит только от температуры: Mv²/2 = 3RT/2 для одного моля, где v — "
             "средняя квадратичная скорость. Значит, v² пропорциональна T. На графике v² от T получается прямая "
             "через нуль с наклоном 3R/M; умножив его на M/3, находим газовую постоянную. Доля быстрых молекул "
             "определяется «хвостом» кривой и растёт гораздо резче.",
        explanation="Для азота наклон около 890 м²/(с²·К). При M = 0,028 кг/моль R = 890·0,028 / 3 ≈ 8,31 "
                    "Дж/(моль·К). При 300 К средняя квадратичная скорость азота 517 м/с, водорода 1927, ксенона "
                    "239 м/с.\n\n"
                    "От 300 до 600 К средняя скорость растёт в 1,41 раза, а доля молекул быстрее 1000 м/с — с "
                    "1,1 до 13 %, в 12 раз. Граница лежит на хвосте кривой, где даже небольшое растяжение резко "
                    "увеличивает площадь. Поэтому нагрев так ускоряет испарение и химические реакции.\n\n"
                    "Типичная ошибка — брать M в граммах: наклон связан с массой в кг/моль.",
    ),
    Experiment(
        "thermal.transport", "Измерить коэффициент диффузии по расплыванию слоя газа.",
        ("Оставьте водяной пар, 293 К и 100 кПа, нажмите «Запустить». Запишите σ при времени наблюдения 20, 50, "
         "80, 120, 160 и 200 с.",
         "Постройте график: по вертикали σ с преобразованием x², по горизонтали t. Наклон равен 2D.",
         "Удалите строки, установите давление 50 кПа и повторите измерения. Как изменился D?",
         "Верните 100 кПа и время 200 с. Сравните σ у водорода и углекислого газа.",
         "Выберите водяной пар и сравните σ при температурах 253 и 373 К."),
        (Quantity("M", "M примеси", "г/моль"), Quantity("T", "T", "К"), Quantity("p", "p", "кПа"), Quantity("t", "t", "с"), Quantity("sigma", "σ", "см", 0.01)),
        "Чему равен коэффициент диффузии в см²/с? Почему он растёт, когда давление падает?",
        (("t", "x"), ("sigma", "x²")),
        (Parameter("gas", "Примесь", "", 0, 1, 0.22, 1, DIFFUSION_GASES),
         Parameter("T", "Температура", "К", 253, 373, 293, 10),
         Parameter("p", "Давление", "кПа", 50, 200, 100, 10),
         Parameter("t", "Время наблюдения", "с", 10, 200, 100, 10)),
        diffusion, axis_labels=("x, см", ""),
        scene="Вид сбоку на длинную трубку с неподвижным воздухом: белые линии — стенки, голубые точки — "
              "молекулы примеси, которые вначале собраны в тонкий слой посередине. Жёлтые пунктиры отмечают "
              "ширину слоя ±σ. Полоса ниже — концентрация: чем светлее, тем её больше. Нижний график показывает "
              "концентрацию вдоль трубки через четверть времени (серая кривая), через половину (фиолетовая) и в "
              "конце (жёлтая).",
        idea="Молекулы примеси беспорядочно блуждают между молекулами воздуха, и слой расплывается. Каждое "
             "столкновение случайно, поэтому со временем растёт пропорционально не ширина, а её квадрат: σ² = "
             "σ₀² + 2Dt. График σ² от t — прямая, наклон которой равен 2D, а отрезок на вертикальной оси — "
             "квадрат начальной ширины. Так измеряют коэффициент диффузии D.",
        explanation="Для водяного пара при 293 К и 100 кПа наклон около 0,50 см²/с, то есть D ≈ 0,25 см²/с; "
                    "сдвиг прямой близок к 1 см² — это σ₀².\n\n"
                    "При 50 кПа наклон 0,99 и D вдвое больше: воздух реже, и молекула вдвое дольше летит до "
                    "столкновения. Лёгкий водород расплывается быстрее (D ≈ 0,69), углекислый газ — медленнее "
                    "(0,16). При нагреве от 253 до 373 К D пара растёт с 0,19 до 0,38 см²/с: молекулы движутся "
                    "быстрее, а воздух разрежённее.\n\n"
                    "Типичная ошибка — ждать вдвое большей ширины за вдвое большее время: нужно вчетверо "
                    "большее. В комнате запах переносят в основном потоки воздуха, а не диффузия.",
    ),
    Experiment(
        "thermal.carnot", "Сравнить КПД циклов Карно и Отто и выяснить, от чего он зависит.",
        ("Оставьте цикл Карно, T₁ = 800 К и r = 3, нажмите «Запустить». Запишите КПД при T₂ = 200, 240, 280, "
         "320, 360 и 400 К.",
         "Постройте график: по вертикали КПД, по горизонтали T₂. Наклон равен −100 %/T₁, а прямая пересекает "
         "ось КПД при 100 %.",
         "Верните T₂ = 300 К и сравните r = 2 и r = 8. Что изменилось: КПД или работа A?",
         "Выберите цикл Отто и установите r = 2, 4, 6 и 8. Сравните КПД со значением «предел Карно».",
         "Оставьте в цикле Отто r = 8 и сравните T₁ = 800 и 1500 К. Влияет ли она на КПД?"),
        (Quantity("T1", "T₁", "К"), Quantity("T2", "T₂", "К"), Quantity("r", "r"), Quantity("Q1", "Q₁", "Дж", 0.01),
         Quantity("A", "A", "Дж", 0.01), Quantity("eta", "КПД", "%", 0.01), Quantity("limit", "предел Карно", "%")),
        "От чего зависит КПД цикла Карно, а от чего — цикла Отто? Почему второй всегда меньше?",
        (("T2", "x"), ("eta", "x")),
        (Parameter("kind", "Цикл", "", 0, 1, 0.0, 1, (("Карно", 0.0), ("Отто", 1.0))),
         Parameter("T1", "Наибольшая температура T₁", "К", 500, 1500, 800, 50),
         Parameter("T2", "Наименьшая температура T₂", "К", 200, 400, 300, 20),
         Parameter("r", "Отношение объёмов r", "", 1.5, 8, 3, 0.5)),
        heat_cycle, equal_axes=False, axis_labels=("S, Дж/К", "T, К"),
        scene="Вверху цилиндр с газом и жёлтым поршнем. Ниже диаграмма «температура — энтропия»: жёлтая линия — "
              "цикл, жёлтая точка — состояние газа. Красный пунктир — наибольшая температура T₁, голубой — "
              "наименьшая T₂. Зелёная штриховка внутри цикла — полезная работа. Нижний график — тот же цикл в "
              "осях «объём — давление». Под ним теплота нагревателя Q₁, работа A и КПД.",
        idea="На диаграмме T–S теплота равна площади под линией процесса, поэтому КПД виден глазами: это доля "
             "заштрихованной площади во всей площади под верхней линией. Для цикла Карно КПД = 1 − T₂/T₁. При "
             "неизменной T₁ график КПД от T₂ — прямая с наклоном −100 %/T₁. Для цикла Отто всё решает степень "
             "сжатия r.",
        explanation="При T₁ = 800 К наклон равен −0,125 % на кельвин, прямая пересекает ось КПД при 100 %. При "
                    "T₂ = 300 К КПД 62,5 %. Отношение объёмов меняет работу (2881 Дж при r = 2 и 8644 Дж при r = "
                    "8), но не КПД.\n\n"
                    "У цикла Отто наоборот: КПД растёт от 24 % при r = 2 до 56 % при r = 8 и не зависит от T₁. "
                    "Он всегда меньше предела Карно, потому что теплота подводится не при наивысшей температуре, "
                    "а во время нагрева, и отводится не при самой низкой.\n\n"
                    "Типичная ошибка — подставлять градусы Цельсия. Трение и потери тепла не учтены: реальный "
                    "двигатель даёт меньше.",
    ),
)

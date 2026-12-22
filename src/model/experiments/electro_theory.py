"""Experiments of theoretical electrodynamics: multipoles, Laplace's equation, radiation, waveguides."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, STILL, WHITE, YELLOW, Body, Curve, Experiment, Heatmap, Label, Line,
    Parameter, Quantity, Run,
)

C = 299792458.0
EPS0 = 8.8541878128e-12
K = 1 / (4 * math.pi * EPS0)

# Charges in units of q at positions in units of d on the horizontal axis.
MULTIPOLES = {
    0: ((1, 0.0),),
    1: ((1, 0.5), (-1, -0.5)),
    2: ((1, 1.0), (-2, 0.0), (1, -1.0)),
}
BANDS = 12
BAND_START = 0.1  # volts


def charges_potential(order: int, q: float, d: float, x, y) -> np.ndarray:
    """Exact potential of the point charges; lengths in metres, charge in coulombs."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    total = np.zeros(np.broadcast(x, y).shape)
    for share, place in MULTIPOLES[order]:
        total += K * share * q / np.maximum(np.hypot(x - place * d, y), 1e-6)
    return total


def leading_potential(order: int, q: float, d: float, r, cos: float):
    """First non-vanishing term of the multipole series."""
    shape = (1, d * cos, d**2 * (3 * cos**2 - 1))[order]
    return K * q * shape / r**(order + 1)


def multipoles(p) -> Run:
    """Potential of a charge, a dipole and a linear quadrupole against the leading term."""
    order, q, d, r = int(p["order"]), p["q"] * 1e-9, p["d"] / 100, p["r"]
    angle = math.radians(p["angle"])
    cos, sin = math.cos(angle), math.sin(angle)
    phi = float(charges_potential(order, q, d, r * cos, r * sin))
    lead = float(leading_potential(order, q, d, r, cos))

    window = ((-1.1, 1.1), (-0.25, 1.05))
    x = np.linspace(*window[0], 331)
    y = np.linspace(*window[1], 196)
    field = charges_potential(order, q, d, x[None, :], y[:, None])
    # Every band is a factor of two, so the borders are equipotentials.
    level = np.clip(np.floor(np.log2(np.maximum(np.abs(field), 1e-9) / BAND_START)) + 1, 0, BANDS)
    s = np.geomspace(0.15, 1, 200)
    exact = np.abs(charges_potential(order, q, d, s * cos, s * sin))
    first = np.abs(leading_potential(order, q, d, s, cos))
    # A white rim keeps the charges visible on a field of their own colour.
    charges = [Body(np.array([place * d]), np.zeros(1), color, size + 3 * abs(share))
               for share, place in MULTIPOLES[order]
               for color, size in ((WHITE, 13), (YELLOW if share > 0 else BLUE, 8))]
    logarithm = lambda value: np.log10(np.maximum(value, 1e-6))
    return Run(
        STILL, {"phi": abs(phi), "lead": abs(lead), "dev": 100 * (abs(phi / lead) - 1)},
        bodies=[*charges, Body(np.array([r * cos]), np.array([r * sin]), GREEN, 14)],
        lines=[Line(np.array([0, r * cos]), np.array([0, r * sin]), WHITE, 1, dash=True)],
        heatmaps=[Heatmap(np.sign(field) * level, *window, limits=(-BANDS, BANDS))],
        curves=[Curve("lg|φ| точно", logarithm(exact), YELLOW, np.log10(s)),
                Curve("lg|φ|, главный член", logarithm(first), GREEN, np.log10(s))],
        curve_axis="lg(r / 1 м)", marker=math.log10(r), view=window,
        note="Жёлтое — φ > 0, синее — φ < 0. На границе соседних полос потенциал меняется вдвое. "
             + f"В зелёной точке φ {'>' if phi > 0 else '<'} 0.",
    )


CELL = 0.5  # grid step of the box, cm


def channel_series(width: float, length: float, x, y, profile: int, terms: int = 400) -> np.ndarray:
    """Exact potential of a grounded channel whose left wall is kept at 1 V (or 1 V·sin(πy/a)).

    ``x`` is the distance from that wall; terms are written through decaying exponents only.
    """
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    n = np.arange(1, 2 * terms, 2) if profile == 0 else np.array([1])
    weight = 4 / (math.pi * n) if profile == 0 else np.ones(1)
    k = n * math.pi / width
    decay = np.exp(-k * x[..., None]) * -np.expm1(-2 * k * (length - x[..., None])) / -np.expm1(-2 * k * length)
    return (weight * decay * np.sin(k * y[..., None])).sum(-1)


def relax_channel(rows: int, columns: int, wall: np.ndarray, tolerance: float = 1e-7,
                  limit: int = 600) -> np.ndarray:
    """Successive over-relaxation in chessboard order; returns every iteration.

    ``rows`` and ``columns`` count cells, ``wall`` holds the values of the left column.
    """
    jacobi = (math.cos(math.pi / rows) + math.cos(math.pi / columns)) / 2
    omega = 2 / (1 + math.sqrt(1 - jacobi**2))
    grid = np.zeros((rows + 1, columns + 1))
    grid[:, 0] = wall
    frames = [grid.copy()]
    i, j = np.indices((rows - 1, columns - 1))
    colours = [omega * ((i + j) % 2 == colour) for colour in (0, 1)]
    inner = grid[1:-1, 1:-1]
    for _ in range(limit):
        for mask in colours:
            around = (grid[2:, 1:-1] + grid[:-2, 1:-1] + grid[1:-1, 2:] + grid[1:-1, :-2]) / 4
            inner += mask * (around - inner)
        frames.append(grid.copy())
        if np.abs(frames[-1] - frames[-2]).max() < tolerance:
            break
    return np.array(frames)


def laplace_box(p) -> Run:
    """Potential inside a long grounded channel with one wall under voltage."""
    width, length, volts, depth, profile = p["a"], p["L"], p["V0"], p["x"], int(p["profile"])
    rows, columns = round(width / CELL), round(length / CELL)
    y = np.arange(rows + 1) * CELL
    wall = np.sin(math.pi * y / width) if profile else np.ones(rows + 1)
    wall[[0, -1]] = 0 if profile else 0.5
    frames = volts * relax_channel(rows, columns, wall)
    probe = frames[:, rows // 2, round(depth / CELL)]
    exact = volts * float(channel_series(width, length, depth, width / 2, profile))
    first = volts * (1 if profile else 4 / math.pi) * math.exp(-math.pi * depth / width)
    steps = np.arange(len(frames), dtype=float)
    half = CELL / 2
    return Run(
        steps, {"phi": probe[-1], "exact": exact, "first": first},
        bodies=[Body(0 * steps + depth, 0 * steps + width / 2, WHITE, 12)],
        lines=[Line(np.array([0, length, length, 0]), np.array([0, 0, width, width]), GREY, 4),
               Line(np.zeros(2), np.array([0.3, width - 0.3]), YELLOW, 6)],
        heatmaps=[Heatmap(frames.astype(np.float32), (-half, length + half), (-half, width + half),
                          limits=(0, volts))],
        labels=[Label("V₀", -1.4, width / 2, YELLOW), Label("φ = 0", length / 2, -1.6, GREY),
                Label("φ = 0", length / 2, width + 1.6, GREY)],
        curves=[Curve("φ в точке наблюдения, В", probe, YELLOW),
                Curve("точный ряд, В", 0 * steps + exact, GREEN)],
        curve_axis="номер итерации", playback=5,
        view=((-3, length + 1.5), (-3, width + 3)),
        note=f"Сетка с шагом 0,5 см. Расчёт остановился на итерации {len(frames) - 1}, "
             "когда потенциалы перестали меняться.",
    )


def dipole_power(p0: float, omega: float) -> float:
    """Mean power of a harmonic point dipole, W."""
    return p0**2 * omega**4 / (12 * math.pi * EPS0 * C**3)


def dipole_radiation(p) -> Run:
    """Exact magnetic field of a vertical point dipole, and its mean radial energy flux."""
    omega = 2 * math.pi * p["f"] * 1e6
    p0, r, angle = p["p0"] * 1e-9, p["r"], math.radians(p["angle"])
    k, power = omega / C, dipole_power(p0, omega)
    flux = lambda theta: 3 * power / (8 * math.pi * r**2) * np.sin(theta)**2

    window = ((-12.0, 12.0), (-7.0, 7.0))
    x = np.linspace(*window[0], 240)[None, :]
    y = np.linspace(*window[1], 140)[:, None]
    distance = np.hypot(x, y)
    t = np.linspace(0, 2 / p["f"] * 1000, 61)  # two periods, ns
    phase = k * distance - omega * 1e-9 * t[:, None, None]
    # r·H in units of its far-zone amplitude at θ = 90°.
    field = -x / distance * (np.cos(phase) - np.sin(phase) / (k * distance))
    s = np.linspace(0, math.pi, 181)
    lobe = 5 * np.sin(np.linspace(0, 2 * math.pi, 241))**2
    turn = np.linspace(0, 2 * math.pi, 241)
    swing = 0.5 * np.cos(omega * 1e-9 * t)
    px, py = r * math.sin(angle), r * math.cos(angle)
    return Run(
        t, {"I": 1000 * float(flux(angle)), "P": power, "wave": C / (p["f"] * 1e6)},
        bodies=[Body(0 * t, swing, YELLOW, 13), Body(0 * t, -swing, BLUE, 13),
                Body(0 * t + px, 0 * t + py, WHITE, 13)],
        lines=[Line(lobe * np.sin(turn), lobe * np.cos(turn), GREEN, 2),
               Line(np.array([0, px]), np.array([0, py]), WHITE, 1, dash=True)],
        heatmaps=[Heatmap(np.clip(field, -1.5, 1.5).astype(np.float32), *window, limits=(-1.5, 1.5))],
        curves=[Curve("I(θ) на том же расстоянии, мВт/м²", 1000 * flux(s), GREEN, np.degrees(s))],
        curve_axis="θ, °", marker=p["angle"], playback=5, view=window,
        note="Цвет — магнитное поле поперёк рисунка, умноженное на r. Зелёная линия — диаграмма "
             "направленности. "
             + ("Прибор в волновой зоне." if k * r > 5 else
                "Прибор близко к излучателю: условие kr ≫ 1 не выполнено."),
    )


# name, m, n, field component; shapes across x (width a) and y (height b)
MODES = (
    ("TE₁₀", 1, 0, "Ey"), ("TE₂₀", 2, 0, "Ey"), ("TE₃₀", 3, 0, "Ey"),
    ("TE₀₁", 0, 1, "Ex"), ("TE₁₁", 1, 1, "Ey"), ("TM₁₁", 1, 1, "Ez"),
)
SHAPES = {"Ey": (np.sin, np.cos), "Ex": (np.cos, np.sin), "Ez": (np.sin, np.sin)}


def cutoff(m: int, n: int, a: float, b: float) -> float:
    """Critical frequency of an empty rectangular waveguide, Hz; sizes in metres."""
    return C / 2 * math.hypot(m / a, n / b)


def waveguide(p) -> Run:
    """One mode of a rectangular waveguide excited in the plane z = 0."""
    name, m, n, component = MODES[int(p["mode"])]
    a, b, f = p["a"] / 1000, p["b"] / 1000, p["f"] * 1e9
    critical = cutoff(m, n, a, b)
    ratio = (critical / f)**2
    running = ratio < 1 - 1e-9
    kz = 2 * math.pi * f / C * math.sqrt(abs(1 - ratio))

    length, gap = 0.15, 0.02
    x = np.linspace(0, a, 41)
    y = np.linspace(0, b, 41)
    z = np.linspace(0, length, 301)
    across, along = SHAPES[component]
    in_x, in_y = across(m * math.pi * x / a), along(n * math.pi * y / b)
    t = np.linspace(0, 2, 61)  # periods
    phase = 2 * math.pi * t[:, None]
    wave = np.cos(phase - kz * z) if running else np.cos(phase) * np.exp(-kz * z)
    # The longitudinal section is taken where the mode is strongest in y.
    cut = in_y[int(np.argmax(np.abs(in_y)))]
    side = (cut * in_x[None, :, None] * wave[:, None, :]).astype(np.float32)
    section = np.cos(phase)[:, :, None] * (in_x[:, None] * in_y[None, :])[None]
    mm, left = 1000, -(gap + b) * 1000
    frame = lambda x0, x1: Line(np.array([x0, x1, x1, x0, x0]), np.array([0, 0, a, a, 0]) * mm, GREY, 3)
    grid = np.linspace(1, 20, 400)
    free = 2 * math.pi * grid * 1e9 / C
    bent = np.sqrt(np.maximum(free**2 - (2 * math.pi * critical / C)**2, 0))
    alive = [f"{kind}{i}{j}" for i in range(9) for j in range(6) for kind in ("TE", "TM")
             if (i and j or kind == "TE" and i + j) and cutoff(i, j, a, b) < f]
    listed = ", ".join(alive[:6]) + ("…" if len(alive) > 6 else "")
    return Run(
        t / p["f"], {"fc": critical / 1e9, "wave": 2 * math.pi / kz * mm if running else None,
                     "vg": math.sqrt(1 - ratio) if running else None,
                     "depth": None if running or kz < 1e-3 else mm / kz},
        lines=[frame(left, left + b * mm), frame(0, length * mm)],
        heatmaps=[Heatmap(section.astype(np.float32), (left, left + b * mm), (0, a * mm), limits=(-1, 1)),
                  Heatmap(side, (0, length * mm), (0, a * mm), limits=(-1, 1))],
        labels=[Label("сечение", left + b * mm / 2, a * mm + 5, GREY),
                Label(f"{name}, {'E' + component[1]}: вид вдоль волновода", length * mm / 2, a * mm + 5, GREY)],
        curves=[Curve("волна в волноводе: k_z, рад/м", bent, YELLOW, grid),
                Curve("свободное пространство: ω/c", free, GREY, grid)],
        curve_axis="f, ГГц", marker=p["f"], playback=6,
        view=((left - 5, length * mm + 5), (-4, a * mm + 10)),
        note=("Волна бежит вправо. " if running else "Частота ниже критической: поле затухает, волны нет. ")
             + ("На этой частоте могут бежать: " + listed + "." if alive else
                "На этой частоте не бежит ни одна мода."),
    )


EXPERIMENTS = (
    Experiment(
        slug="electro.multipoles",
        goal="Измерить, как потенциал заряда, диполя и квадруполя убывает с расстоянием, и найти, "
             "где достаточно главного члена разложения.",
        steps=(
            "Выберите один заряд. Меняйте r от 0,3 до 1 м и запишите не менее пяти измерений |φ|.",
            "Постройте ln|φ| от ln r. Чему равен наклон?",
            "Очистите журнал и повторите серию для диполя, затем для квадруполя. Угол оставьте 0°.",
            "Для квадруполя поставьте прибор на расстояние 0,2 м и сравните |φ| с главным членом.",
            "При r = 0,5 м меняйте угол. Найдите направление, в котором потенциал квадруполя меняет знак.",
        ),
        columns=(
            Quantity("order", "l"), Quantity("d", "d", "см"), Quantity("r", "r", "м"),
            Quantity("angle", "θ", "°"), Quantity("phi", "|φ|", "В", 0.01),
            Quantity("lead", "|φ| главного члена", "В"), Quantity("dev", "поправка", "%"),
        ),
        question="Как показатель степени в законе φ ~ 1/rⁿ связан с номером мультиполя? При каком "
                 "отношении r/d главный член даёт потенциал квадруполя с точностью около 5 %?",
        axes=(("r", "ln x"), ("phi", "ln x")),
        parameters=(
            Parameter("order", "Система зарядов", "", 0, 2, 1, 1,
                      (("Один заряд +q", 0), ("Диполь +q, −q", 1), ("Квадруполь +q, −2q, +q", 2))),
            Parameter("q", "Заряд q", "нКл", 1, 10, 5, 1),
            Parameter("d", "Расстояние между соседними зарядами d", "см", 2, 10, 10, 1),
            Parameter("r", "Расстояние до точки r", "м", 0.15, 1, 0.5, 0.05),
            Parameter("angle", "Угол с осью θ", "°", 0, 85, 0, 5),
        ),
        model=multipoles,
    ),
    Experiment(
        slug="electro.boundary-problems",
        goal="Решить уравнение Лапласа в заземлённом жёлобе методом релаксации, сравнить с точным "
             "рядом и измерить, на какой глубине затухает поле.",
        steps=(
            "Запустите расчёт и проследите, как потенциал с левой стенки распространяется внутрь.",
            "Сравните итог релаксации с точным рядом. Насколько они расходятся?",
            "Меняйте x от 5 до 15 см и запишите не менее шести значений φ.",
            "Постройте ln φ от x. По наклону найдите глубину затухания и сравните её с a/π.",
            "Повторите серию при другой ширине a, а затем с потенциалом стенки в форме синуса.",
        ),
        columns=(
            Quantity("a", "a", "см"), Quantity("x", "x", "см"), Quantity("phi", "φ", "В", 0.005),
            Quantity("exact", "φ точно", "В"), Quantity("first", "φ одной гармоники", "В"),
        ),
        question="Как глубина затухания зависит от ширины жёлоба? Почему вдали от стенки потенциал для "
                 "постоянного V₀ убывает так же, как для синуса, но больше его в 4/π раза, а у самой "
                 "стенки закон одной экспоненты нарушается?",
        axes=(("x", "x"), ("phi", "ln x")),
        parameters=(
            Parameter("profile", "Потенциал левой стенки", "", 0, 1, 0, 1,
                      (("Постоянный V₀", 0), ("Синус V₀·sin(πy/a)", 1))),
            Parameter("V0", "Потенциал V₀", "В", 10, 200, 100, 10),
            Parameter("a", "Ширина жёлоба a", "см", 8, 20, 14, 1),
            Parameter("L", "Длина жёлоба L", "см", 20, 40, 30, 1),
            Parameter("x", "Расстояние от стенки x", "см", 1, 15, 5, 0.5),
        ),
        model=laplace_box,
        axis_labels=("x, см", "y, см"),
    ),
    Experiment(
        slug="electro.radiation",
        goal="Проверить, что мощность дипольного излучения пропорциональна четвёртой степени частоты, "
             "и снять диаграмму направленности.",
        steps=(
            "Поставьте θ = 90°, r = 6 м. Меняйте частоту и запишите не менее шести значений интенсивности.",
            "Постройте ln I от ln f и найдите показатель степени.",
            "При постоянной частоте меняйте θ от 90° до 0°. Сравните I с sin²θ.",
            "Меняйте r и проверьте закон обратных квадратов.",
            "Запустите волну при 30 и при 300 МГц. Где поле перестаёт быть похожим на бегущую волну?",
        ),
        columns=(
            Quantity("f", "f", "МГц"), Quantity("p0", "p₀", "нКл·м"), Quantity("r", "r", "м"),
            Quantity("angle", "θ", "°"), Quantity("I", "I", "мВт/м²", 0.02), Quantity("P", "P", "Вт"),
            Quantity("wave", "λ", "м"),
        ),
        question="Какой показатель степени вы получили? Куда диполь не излучает и почему? Во сколько раз "
                 "синий свет (450 нм) рассеивается молекулами сильнее красного (650 нм)?",
        axes=(("f", "ln x"), ("I", "ln x")),
        parameters=(
            Parameter("f", "Частота f", "МГц", 30, 300, 100, 10),
            Parameter("p0", "Амплитуда дипольного момента p₀", "нКл·м", 1, 10, 1, 0.5),
            Parameter("r", "Расстояние до прибора r", "м", 2, 6.5, 6, 0.5),
            Parameter("angle", "Угол с осью диполя θ", "°", 0, 90, 90, 5),
        ),
        model=dipole_radiation,
        axis_labels=("x, м", "z, м"),
    ),
    Experiment(
        slug="electro.waveguides",
        goal="Найти критическую частоту прямоугольного волновода и проверить связь длины волны в нём с "
             "частотой.",
        steps=(
            "Выберите TE₁₀ и f = 10 ГГц. Запустите волну и посмотрите, куда движутся полосы.",
            "Уменьшайте частоту, пока волна не исчезнет. Сравните эту частоту с c/2a.",
            "Запишите длину волны λ для пяти или более частот выше критической.",
            "Постройте 1/λ² от f². По наклону найдите скорость света, по отрезку — критическую частоту.",
            "Повторите для TE₂₀ или TM₁₁. Ниже критической частоты измерьте глубину затухания.",
        ),
        columns=(
            Quantity("a", "a", "мм"), Quantity("b", "b", "мм"), Quantity("f", "f", "ГГц"),
            Quantity("fc", "f кр", "ГГц"), Quantity("wave", "λ в волноводе", "мм", 0.005),
            Quantity("vg", "v гр / c"), Quantity("depth", "глубина затухания", "мм", 0.01),
        ),
        question="Почему длина волны в волноводе больше, чем в пустоте? В каком диапазоне частот по вашему "
                 "волноводу бежит только одна мода?",
        axes=(("f", "x²"), ("wave", "1/x²")),
        parameters=(
            Parameter("mode", "Мода", "", 0, 5, 0, 1,
                      tuple((mode[0], i) for i, mode in enumerate(MODES))),
            Parameter("a", "Ширина a", "мм", 20, 50, 23, 1),
            Parameter("b", "Высота b", "мм", 10, 25, 10, 1),
            Parameter("f", "Частота f", "ГГц", 2, 20, 10, 0.5),
        ),
        model=waveguide,
        axis_labels=("z, мм", "x, мм"),
    ),
)

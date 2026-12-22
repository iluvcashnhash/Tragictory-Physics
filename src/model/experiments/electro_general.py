"""Electrodynamics of the general course: images, coils, hysteresis, transients."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap,
    Label, Line, Parameter, Quantity, Run,
)

EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6
COULOMB = 1 / (4 * math.pi * EPS0)


# --- A point charge above a grounded plane -----------------------------------------------

def image_field_line(h: float, start: float) -> tuple[np.ndarray, np.ndarray]:
    """Field line leaving the charge at the angle ``start`` from the upward vertical.

    The flux through a circle around the axis is constant along a line, hence
    cos θ₁ − cos θ₂ = cos(start) − 1, where θ₁ and θ₂ are the directions from the
    charge and from its image.
    """
    end = math.acos((1 - math.cos(start)) / 2)
    second = end * np.linspace(0, 1, 90)[1:] ** 1.5
    first = np.arccos(np.clip(np.cos(second) + math.cos(start) - 1, -1, 1))
    x = 2 * h / (1 / np.tan(second) - 1 / np.tan(first))
    return np.append(0, x), np.append(h, np.maximum(x / np.tan(second) - h, 0))


def image_equipotential(h: float, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed curve 1/r₁ − 1/r₂ = level around the charge, level > 0."""
    near = (1 + level * h - math.hypot(1, level * h)) / level
    far = math.sqrt(h**2 + 2 * h / level) - h
    r1 = near + (far - near) * (1 - np.cos(np.linspace(0, math.pi, 80))) / 2
    r2 = r1 / (1 - level * r1)
    z = (r2**2 - r1**2) / (4 * h)
    x = np.sqrt(np.maximum(r1**2 - (z - h) ** 2, 0))
    return np.concatenate([x, -x[::-1]]), np.concatenate([z, z[::-1]])


def charge_above_plane(p) -> Run:
    """Potential and induced charge; lengths on the scene are in centimetres."""
    q, h, r = p["q"] * 1e-9, p["h"] / 100, p["r"] / 100
    half_width, top = 20.0, 15.0
    x = np.linspace(-half_width, half_width, 201)
    y = np.linspace(0, top, 76)
    # Values belong to the centres of the picture cells.
    gx, gy = np.meshgrid((x[1:] + x[:-1]) / 200, (y[1:] + y[:-1]) / 200)
    potential = COULOMB * q * (1 / np.hypot(gx, gy - h) - 1 / np.hypot(gx, gy + h))
    scale = COULOMB * abs(q) / h or 1.0

    lines = [Line(np.array([-half_width, half_width]), np.zeros(2), WHITE, 4)]
    ticks = np.arange(-half_width, half_width, 1.0)
    lines.append(Line(np.stack([ticks, ticks + 1, 0 * ticks + np.nan], axis=1).ravel(),
                      np.tile([-1.2, -0.1, np.nan], len(ticks)), GREY, 1))
    if q:
        for start in np.arccos(np.linspace(0.875, -0.875, 8)):
            lx, ly = image_field_line(p["h"], start)
            inside = (lx <= half_width) & (ly <= top)
            lx, ly = np.where(inside, lx, np.nan), np.where(inside, ly, np.nan)
            lines += [Line(lx, ly, GREEN, 1.5), Line(-lx, ly, GREEN, 1.5)]
        for level in (0.1, 0.25, 0.5, 1.0, 2.0):
            lx, ly = image_equipotential(p["h"], level / p["h"])
            inside = (np.abs(lx) <= half_width) & (ly <= top)
            lines.append(Line(np.where(inside, lx, np.nan), np.where(inside, ly, np.nan),
                              WHITE, 1, True))

    def density(distance):
        return -q * h / (2 * math.pi * (h**2 + distance**2) ** 1.5) * 1e9

    share = 1 - h / math.hypot(h, r)
    return Run(
        STILL,
        {"sigma": density(r), "share": 100 * share, "F": COULOMB * q**2 / (4 * h**2) * 1e6},
        bodies=[Body(np.zeros(1), np.array([p["h"]]), YELLOW if q >= 0 else BLUE, 18),
                Body(np.array([p["r"]]), np.zeros(1), RED, 12)],
        lines=lines,
        heatmaps=[Heatmap(potential, (-half_width, half_width), (0, top), (-1.5 * scale, 1.5 * scale))],
        labels=[Label("заземлённая плоскость", -half_width + 5, -2.1, GREY)],
        curves=[Curve("плотность заряда на плоскости σ, нКл/м²", density(x / 100), YELLOW, x)],
        curve_axis="расстояние от основания перпендикуляра, см", marker=p["r"],
        note="Плоскость бесконечная и соединена с землёй. Заряд любого знака притягивается к ней.",
        view=((-half_width, half_width), (-3, top)),
    )


# --- Circular coils ----------------------------------------------------------------------

def elliptic_ke(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Complete elliptic integrals K and E of the parameter m = k² < 1."""
    a, b, total, power = np.ones_like(m), np.sqrt(1 - m), m / 2, 0.5
    for _ in range(9):
        c = (a - b) / 2
        a, b = (a + b) / 2, np.sqrt(a * b)
        power *= 2
        total = total + power * c**2
    k = math.pi / (2 * a)
    return k, k * (1 - total)


def loop_field(radius: float, z, rho) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bz, Bρ and the flux function ρ·Aφ of a circular current, per μ₀I; ρ > 0."""
    outer = (radius + rho) ** 2 + z**2
    inner = (radius - rho) ** 2 + z**2
    m = 4 * radius * rho / outer
    k, e = elliptic_ke(m)
    root = np.sqrt(outer)
    bz = (k + (radius**2 - rho**2 - z**2) / inner * e) / (2 * math.pi * root)
    br = z / rho * (-k + (radius**2 + rho**2 + z**2) / inner * e) / (2 * math.pi * root)
    # ρ·Aφ = √outer·[(1 − m/2)K − E] / 2π; the difference is small near the axis.
    flux = root * ((1 - m / 2) * k - e) / (2 * math.pi)
    return bz, br, flux


def contour(x: np.ndarray, y: np.ndarray, values: np.ndarray, level: float):
    """Segments of a level line, NaN between them. Every cell is cut into two triangles."""
    rows, columns = np.indices((len(y) - 1, len(x) - 1)).reshape(2, -1)
    xs, ys = [], []
    for corners in (((0, 0), (0, 1), (1, 1)), ((0, 0), (1, 0), (1, 1))):
        px = np.stack([x[columns + dc] for _, dc in corners])
        py = np.stack([y[rows + dr] for dr, _ in corners])
        v = np.stack([values[rows + dr, columns + dc] for dr, dc in corners]) - level
        above = v > 0
        for lone in range(3):
            i, j = (lone + 1) % 3, (lone + 2) % 3
            hit = (above[lone] != above[i]) & (above[lone] != above[j])
            ends = []
            for other in (i, j):
                s = v[lone, hit] / (v[lone, hit] - v[other, hit])
                ends.append((px[lone, hit] + s * (px[other, hit] - px[lone, hit]),
                             py[lone, hit] + s * (py[other, hit] - py[lone, hit])))
            gap = np.full(hit.sum(), np.nan)
            xs.append(np.stack([ends[0][0], ends[1][0], gap], axis=1).ravel())
            ys.append(np.stack([ends[0][1], ends[1][1], gap], axis=1).ravel())
    return np.concatenate(xs), np.concatenate(ys)


def coils(p) -> Run:
    """Axial section of one coil or of a coaxial pair with equal or opposite currents."""
    radius, kind = p["R"] / 100, p["kind"]
    unit = MU0 * p["N"] * p["I"] * 1000  # mT·m
    half = p["d"] / 2 if kind else 0.0
    sources = [(-half, 1.0), (half, kind)] if kind else [(0.0, 1.0)]

    def axis(s):
        """Field on the axis at z = s·R, in mT."""
        return [sign * unit / (2 * radius) * (1 + (s - place) ** 2) ** -1.5
                for place, sign in sources]

    width, height = 2.8, 1.6
    z, rho = np.linspace(-width, width, 141), np.linspace(1e-3, height, 41)
    gz, gr = np.meshgrid(z, rho)
    bz, br, flux = (sum(sign * part for sign, part in zip([s for _, s in sources], parts))
                    for parts in zip(*(loop_field(1.0, gz - place, gr) for place, _ in sources)))
    strength = np.hypot(bz, br) * unit / radius
    top = 1.7 * unit / (2 * radius)

    lines = [Line(np.array([-width, width]) * p["R"], np.zeros(2), GREY, 1, True)]
    peak = sum(sign * loop_field(1.0, np.array([sources[0][0] - place]), np.array([0.88]))[2][0]
               for place, sign in sources)
    for share in np.linspace(0.06, 1, 8):
        for level in (share * peak, -share * peak) if kind < 0 else (share * peak,):
            lx, ly = contour(z, rho, flux, level)
            if len(lx):
                lines += [Line(lx * p["R"], ly * p["R"], GREEN, 1.3),
                          Line(lx * p["R"], -ly * p["R"], GREEN, 1.3)]
    out_of_page = [(place, side) for place, sign in sources for side in (1, -1) if sign * side > 0]
    into_page = [(place, side) for place, sign in sources for side in (1, -1) if sign * side < 0]

    s = np.linspace(-width, width, 281)
    parts = axis(s)
    curves = [Curve("поле на оси B, мТл", sum(parts), YELLOW, s * p["R"])]
    if kind:
        curves += [Curve("левая катушка", parts[0], BLUE, s * p["R"]),
                   Curve("правая катушка", parts[1], VIOLET, s * p["R"])]
    centre = sum(axis(0.0))
    return Run(
        STILL,
        {"B": sum(axis(p["z"])),
         "drop": None if kind < 0 else 100 * (sum(axis(0.25)) / centre - 1)},
        bodies=[Body(np.array([p["z"] * p["R"]]), np.zeros(1), WHITE, 12)],
        lines=lines,
        clouds=[Cloud(*(np.array(c) * p["R"] for c in zip(*places)), color, 16)
                for places, color in ((out_of_page, YELLOW), (into_page, RED))],
        heatmaps=[Heatmap(np.vstack([strength[::-1], strength]),
                          (-width * p["R"], width * p["R"]), (-height * p["R"], height * p["R"]),
                          (0, top))],
        curves=curves, curve_axis="координата на оси z, см", marker=p["z"] * p["R"],
        note="Размер рисунка меняется вместе с радиусом R: смотрите на числа по осям."
             + (" Токи противоположны: в центре поле равно нулю." if kind < 0 else ""),
        view=((-width * p["R"], width * p["R"]), (-height * p["R"], height * p["R"])),
    )


# --- Hysteresis --------------------------------------------------------------------------

# Saturation polarisation (T), width of the anhysteretic curve and mean coercive field (A/m).
MAGNETS = {1: (2.0, 20.0, 40.0), 2: (1.8, 250.0, 500.0), 3: (0.45, 20.0, 15.0)}
CELLS = 80


def langevin(x: np.ndarray) -> np.ndarray:
    small = np.abs(x) < 1e-3
    safe = np.where(small, 1.0, x)
    return np.where(small, x / 3, 1 / np.tanh(safe) - 1 / safe)


def pinned_field(h: np.ndarray, phase: np.ndarray, amplitude: float, pinning: np.ndarray):
    """Field acting on each group of domains: it lags behind H by the pinning field.

    ``phase`` counts quarters of the period from the demagnetised state; H is
    monotonic between turning points, so the dry-friction law has a closed form.
    """
    h, k = h[:, None], pinning[None, :]
    turn = np.maximum(amplitude - k, 0)
    first = np.maximum(h - k, 0)
    falling = np.minimum(turn, np.maximum(h + k, -turn))
    rising = np.maximum(-turn, np.minimum(h - k, turn))
    branch = np.floor((phase[:, None] + 1) / 2)
    return np.where(branch == 0, first, np.where(branch % 2 == 1, falling, rising))


def hysteresis(p) -> Run:
    """Domains with dry friction: J = Js·⟨L(h/a)⟩, h lags behind H by a pinning field."""
    saturation, width, coercive = MAGNETS[int(p["material"])]
    amplitude, f = p["Hm"], p["f"]
    # Pinning fields are spread evenly from zero to twice the mean value.
    pinning = 2 * coercive * (np.arange(CELLS) + 0.5) / CELLS

    def polarisation(h, phase):
        return saturation * langevin(pinned_field(h, phase, amplitude, pinning) / width).mean(axis=1)

    phase = np.linspace(0, 9, 1801)  # quarters of the period
    h = amplitude * np.sin(math.pi / 2 * phase)
    b = polarisation(h, phase) + MU0 * h
    down = np.linspace(amplitude, -amplitude, 4001)
    j_down = polarisation(down, np.full(len(down), 2.0))
    top = polarisation(np.array([amplitude]), np.array([1.0]))[0]
    coercivity = -float(np.interp(0, -j_down, down))
    remanence = float(np.interp(0, -down, j_down))
    # The loop is symmetric: its area ∮H dJ is twice the integral over the falling branch.
    middle = (down[1:] + down[:-1]) / 2
    loss = float(2 * (middle * np.diff(j_down)).sum())
    grid = np.linspace(-amplitude, amplitude, 201)
    time = phase / 4 / f * 1000
    loop = slice(200, 1001)
    return Run(
        time,
        {"Bm": top + MU0 * amplitude, "Br": remanence, "Hc": coercivity, "W": loss,
         "P": loss * f / 1000},
        bodies=[Body(h, b, YELLOW, 14, trail=True)],
        lines=[Line(np.array([-amplitude, amplitude]), np.zeros(2), GREY, 1),
               Line(np.zeros(2), np.array([-1.1, 1.1]) * (top + MU0 * amplitude), GREY, 1),
               Line(h[loop], b[loop], BLUE, 1.5, True),
               Line(grid, saturation * langevin(grid / width) + MU0 * grid, VIOLET, 1.5, True)],
        curves=[Curve("H/Hₘ", h / amplitude, BLUE), Curve("B/Bₘ", b / b.max(), YELLOW)],
        curve_axis="t, мс",
        note="Вихревые токи не учтены. Образцы модельные, с типичными для таких материалов свойствами.",
        playback=9,
    )


# --- RC circuit --------------------------------------------------------------------------

def capacitor_voltage(t: np.ndarray, emf: float, tau: float, pulse: float) -> np.ndarray:
    """Capacitor fed by pulses of equal length and pause; empty at t = 0."""
    result = np.empty_like(t)
    index = np.floor(t / pulse + 1e-9).astype(int)
    start = 0.0
    for n in range(index.max() + 1):
        target = 0.0 if n % 2 else emf
        part = index == n
        result[part] = target + (start - target) * np.exp(-(t[part] - n * pulse) / tau)
        start = target + (start - target) * math.exp(-pulse / tau)
    return result


def rc_circuit(p) -> Run:
    emf, tau, pulse = p["E"], p["R"] * p["C"], p["pulse"]  # kΩ·μF = ms
    t = np.linspace(0, 8 * pulse, 1601)[:-1]
    source = np.where(np.floor(t / pulse + 1e-9) % 2 == 0, emf, 0.0)
    u = capacitor_voltage(t, emf, tau, pulse)
    half, fade = tau * math.log(2), math.exp(-pulse / tau)

    # Charges on the wire: one step along the chain puts one more charge on a plate.
    count, plates = 18, 10
    corners = np.array([[8, 2.2], [8, 0], [0, 0], [0, 5], [8, 5], [8, 2.8]])
    lengths = np.append(0, np.cumsum(np.hypot(*np.diff(corners, axis=0).T)))
    moved = plates * u / emf
    place = (np.arange(count)[None, :] + (moved % 1)[:, None]) * lengths[-1] / count
    wire_x = np.interp(place, lengths, corners[:, 0])
    wire_y = np.interp(place, lengths, corners[:, 1])
    stored = np.floor(moved)[:, None]
    spot = 7.1 + 0.2 * np.minimum(np.arange(plates)[None, :], np.maximum(stored - 1, 0))
    hidden = stored < 1  # an empty plate: park the marks on the wire charges
    plate_x = np.where(hidden, wire_x[:, -1:], spot)
    top_y = np.where(hidden, wire_y[:, -1:], np.full(plates, 3.0))
    bottom_x = np.where(hidden, wire_x[:, :1], spot)
    bottom_y = np.where(hidden, wire_y[:, :1], np.full(plates, 2.0))
    return Run(
        t,
        {"t_half": half if half <= pulse else None,
         "umax": emf / (1 + fade), "umin": emf * fade / (1 + fade)},
        lines=[Line(corners[:, 0], corners[:, 1], GREY, 2),
               Line(np.array([7, 9.0]), np.array([2.8, 2.8]), WHITE, 4),
               Line(np.array([7, 9.0]), np.array([2.2, 2.2]), WHITE, 4),
               Line(np.array([3, 5, 5, 3, 3.0]), np.array([4.6, 4.6, 5.4, 5.4, 4.6]), WHITE, 2),
               Line(np.array([-0.5, 0.5, 0.5, -0.5, -0.5]), np.array([1.9, 1.9, 3.1, 3.1, 1.9]), WHITE, 2),
               # Voltmeters: the height of a column is the voltage.
               Line(np.array([10.5, 10.5]), np.array([0, 5.0]), GREY, 1),
               Line(np.full((len(t), 2), 10.5), np.stack([0 * u, 5 * u / emf], axis=1), YELLOW, 8),
               Line(np.array([-2, -2.0]), np.array([0, 5.0]), GREY, 1),
               Line(np.full((len(t), 2), -2.0), np.stack([0 * u, 5 * source / emf], axis=1), GREY, 8)],
        clouds=[Cloud(wire_x, wire_y, YELLOW, 7), Cloud(plate_x, top_y, YELLOW, 7),
                Cloud(bottom_x, bottom_y, BLUE, 7)],
        labels=[Label("R", 4, 6), Label("C", 9.5, 2.5), Label("генератор", 1.7, 2.5),
                Label("u на C", 10.5, 5.7, YELLOW), Label("ЭДС", -2, 5.7, GREY)],
        curves=[Curve("на конденсаторе, В", u, YELLOW), Curve("на резисторе, В", source - u, BLUE),
                Curve("ЭДС генератора, В", source, GREY)],
        curve_axis="t, мс",
        note="Наибольшее и наименьшее напряжения указаны для установившегося режима. "
             + ("За один импульс конденсатор не успевает зарядиться до половины ЭДС: "
                "удлините импульс, чтобы измерить t½." if half > pulse else
                "t½ — время первой зарядки до половины ЭДС."),
        view=((-3.2, 11.7), (-0.6, 6.4)), playback=12,
    )


EXPERIMENTS = (
    Experiment(
        "electro.conductors",
        "Проверить метод изображений: измерить силу, действующую на заряд, и наведённый заряд плоскости.",
        ("Оставьте заряд 5 нКл. Запишите силу F при высоте над плоскостью 2, 3, 4, 5, 8 и 10 см.",
         "Постройте график: по вертикали F, по горизонтали h с преобразованием 1/x². Наклон в мкН·см² умножьте "
         "на 10⁻¹⁰ и сравните с kq²/4 в Н·м².",
         "Установите r = 0 и сравните σ при высоте 2, 4 и 8 см. Во сколько раз она меняется при удвоении h?",
         "Верните h = 5 см. Увеличивайте r и найдите, внутри какого круга собрана половина наведённого заряда. "
         "Сравните с √3·h.",
         "Установите r = 0 и смените заряд на −5 нКл. Какие величины изменили знак, а какие нет?"),
        (Quantity("q", "q", "нКл"), Quantity("h", "h", "см"), Quantity("r", "r", "см"),
         Quantity("sigma", "σ", "нКл/м²", 0.01), Quantity("share", "доля заряда в круге r", "%", 0.005),
         Quantity("F", "F", "мкН", 0.01)),
        "На каком расстоянии от заряда находится «изображение»? Почему сила — притяжение при любом знаке q?",
        (("h", "1/x²"), ("F", "x")),
        (Parameter("q", "Заряд q", "нКл", -10, 10, 5, 1),
         Parameter("h", "Высота над плоскостью h", "см", 1, 12, 5, 0.5),
         Parameter("r", "Расстояние r до точки измерения", "см", 0, 20, 0, 0.5)),
        charge_above_plane, axis_labels=("x, см", "z, см"),
        scene="Белая линия с серой штриховкой — заземлённая проводящая плоскость, над ней точечный заряд q: "
              "жёлтый положительный, голубой отрицательный. Фон — потенциал, зелёные линии — линии "
              "напряжённости, белый пунктир — эквипотенциали. Красная точка на плоскости — место, где измеряют "
              "плотность наведённого заряда σ. Нижний график — σ вдоль плоскости, белая черта — расстояние r до "
              "красной точки.",
        idea="Поле заряда собирает на плоскости заряд противоположного знака. Над плоскостью его действие точно "
             "такое же, как у «изображения» — заряда −q на глубине h под ней: только так потенциал плоскости "
             "равен нулю. Расстояние до изображения 2h, поэтому сила F = kq²/(4h²). Если метод верен, график F "
             "от 1/h² — прямая через нуль с наклоном kq²/4.",
        explanation="Для 5 нКл сила 22,5 мкН при 5 см и 5,6 мкН при 10 см; наклон 562 мкН·см² = 5,62·10⁻⁸ Н·м², "
                    "что совпадает с kq²/4. Изображение лежит на 2h от заряда, на h под плоскостью.\n\n"
                    "Под зарядом σ = −318 нКл/м² при h = 5 см и меняется как 1/h². Половина наведённого заряда "
                    "собрана внутри круга радиусом между 8,5 и 9 см; теория даёт √3·h = 8,66 см.\n\n"
                    "При смене знака q меняется знак σ, а сила остаётся притяжением: изображение всегда имеет "
                    "противоположный знак, и F зависит от q².\n\n"
                    "Типичная ошибка — искать изображение на самом деле. В металле поля нет, а заряд распределён "
                    "по поверхности.",
    ),
    Experiment(
        "electro.biot-savart",
        "Измерить поле на оси катушки и найти условие однородности поля двух катушек.",
        ("Выберите «Одна катушка», датчик z/R = 0, 100 витков, 1 А. Запишите B при радиусе катушек 5, 8, 10, "
         "15, 20 и 30 см.",
         "Постройте график: по вертикали B, по горизонтали R с преобразованием 1/x. Наклон в мТл·см умножьте на "
         "10⁻⁵ и сравните с μ₀NI/2 в Тл·м.",
         "Верните 10 см и выберите «Две, токи одинаковы». Меняйте d/R: 0,5; 0,8; 0,9; 1; 1,1; 1,5; 2,5. Следите "
         "за величиной «изменение поля на 0,25R».",
         "Около d/R = 1 меняйте расстояние на 0,05 и найдите, где изменение ближе всего к нулю. Сравните с "
         "условием Гельмгольца d = R.",
         "Установите d/R = 1, выберите «Две, токи противоположны» и сравните B при z/R = 0; 0,25 и 0,5."),
        (Quantity("kind", "схема", named=True), Quantity("R", "R", "см"), Quantity("d", "d/R"), Quantity("z", "z/R"),
         Quantity("N", "N"), Quantity("I", "I", "А"), Quantity("B", "B", "мТл", 0.005),
         Quantity("drop", "изменение поля на 0,25R", "%")),
        "При каком d поле двух катушек самое однородное? Что происходит с графиком B(z), если их раздвинуть сильнее?",
        (("R", "1/x"), ("B", "x")),
        (Parameter("kind", "Схема", "", -1, 1, 0,
                   1, (("Одна катушка", 0), ("Две, токи одинаковы", 1), ("Две, токи противоположны", -1))),
         Parameter("R", "Радиус катушек R", "см", 5, 30, 10, 1),
         Parameter("d", "Расстояние между катушками d/R", "", 0.5, 2.5, 1.5, 0.05),
         Parameter("z", "Положение датчика z/R", "", -2, 2, 0, 0.05),
         Parameter("N", "Число витков в катушке", "", 10, 300, 100, 10),
         Parameter("I", "Сила тока", "А", 0.1, 5, 1, 0.1)),
        coils, axis_labels=("z, см", "ρ, см"),
        scene="Разрез катушек плоскостью через их ось. Жёлтые кружки — ток течёт к нам, красные — от нас, "
              "зелёные линии — магнитные. Чем светлее фон, тем сильнее поле. Белая точка на оси — датчик. На "
              "нижнем графике жёлтая кривая — поле вдоль оси; для двух катушек голубая и фиолетовая показывают "
              "вклад левой и правой. Белая черта — место датчика.",
        idea="По закону Био — Савара каждый элемент витка даёт вклад в поле. В центре все элементы на одном "
             "расстоянии R, и вклады складываются: B = μ₀NI/(2R). Поэтому график B от 1/R — прямая через нуль с "
             "наклоном μ₀NI/2. У двух катушек поля накладываются; между ними можно подобрать такое расстояние, "
             "что спад одного поля компенсирует рост другого.",
        explanation="При 100 витках и 1 А наклон 6,28 мТл·см = 6,28·10⁻⁵ Тл·м, ровно μ₀NI/2; для R = 10 см B = "
                    "0,628 мТл.\n\n"
                    "При d = R поле на расстоянии 0,25R от центра меняется всего на −0,42 %, у одной катушки — "
                    "на −8,7 %. Самый маленький сдвиг виден при 1,05R (+0,15 %), потому что мы сравниваем две "
                    "точки; условие Гельмгольца d = R делает поле самым плоским у самого центра.\n\n"
                    "Если раздвинуть катушки сильнее, в центре появляется провал с двумя горбами: при d = 1,5R "
                    "поле на 0,25R уже на 4,4 % больше центрального. При встречных токах в центре нуль, а рядом "
                    "поле растёт почти линейно.\n\n"
                    "В модели обмотка бесконечно тонкая.",
    ),
    Experiment(
        "electro.magnetics",
        "Снять петлю гистерезиса и измерить потери энергии на перемагничивание.",
        ("Оставьте электротехническую сталь, 200 А/м, 50 Гц и нажмите «Запустить». Найдите, где жёлтая петля "
         "пересекает ось B (остаточная индукция Bᵣ) и ось H (коэрцитивная сила Hc).",
         "Запишите мощность потерь P при частоте 50, 100, 150, 200, 300 и 400 Гц.",
         "Постройте график: по вертикали P, по горизонтали f. Наклон, умноженный на 1000, сравните с площадью "
         "петли W в Дж/м³.",
         "Верните 50 Гц. Сравните форму и площадь петли при амплитуде поля 30, 50, 100 и 200 А/м.",
         "Установите 3000 А/м и сравните три материала. Какой выбрать для трансформатора, если важны и потери, "
         "и наибольшая индукция?"),
        (Quantity("material", "материал", named=True), Quantity("Hm", "Hₘ", "А/м"), Quantity("f", "f", "Гц"),
         Quantity("Bm", "Bₘ", "Тл", 0.005), Quantity("Br", "Bᵣ", "Тл", 0.005),
         Quantity("Hc", "Hc", "А/м", 0.005), Quantity("W", "W", "Дж/м³", 0.01),
         Quantity("P", "P", "кВт/м³", 0.01)),
        "Куда уходит энергия, равная площади петли? Почему сердечники делают из магнитомягких материалов?",
        (("f", "x"), ("P", "x")),
        (Parameter("material", "Материал", "", 1, 3, 1, 1,
                   (("1. Электротехническая сталь", 1), ("2. Закалённая сталь", 2),
                    ("3. Магнитомягкий феррит", 3))),
         Parameter("Hm", "Амплитуда поля Hₘ", "А/м", 20, 3000, 200, 10),
         Parameter("f", "Частота", "Гц", 10, 400, 50, 10)),
        hysteresis, equal_axes=False, axis_labels=("H, А/м", "B, Тл"),
        scene="По горизонтали поле H, создаваемое током обмотки, по вертикали индукция B в образце. Жёлтая точка "
              "и её след — состояние образца: он стартует размагниченным и выходит на замкнутую петлю, она "
              "показана голубым пунктиром. Фиолетовый пунктир — кривая, какой она была бы без гистерезиса. На "
              "нижнем графике голубая линия — H, жёлтая — B по времени в долях от наибольших; белая черта — "
              "текущий момент.",
        idea="Границы доменов цепляются за дефекты, поэтому B отстаёт от H, и при намагничивании и "
             "размагничивании кривая идёт по разным путям. Площадь петли W — энергия, которую единица объёма "
             "превращает в тепло за один цикл. За секунду циклов f, значит, мощность потерь P = W·f: график P от "
             "f — прямая через нуль, а её наклон равен площади петли.",
        explanation="Для электротехнической стали при 200 А/м наклон 0,276 кВт/м³ на герц, то есть 276 Дж/м³ — "
                    "ровно W. Остаточная индукция 0,96 Тл, коэрцитивная сила 40 А/м. При 30 А/м петля сжимается: "
                    "W всего 7 Дж/м³.\n\n"
                    "При 3000 А/м потери закалённой стали 3210 Дж/м³, в десять раз больше, чем у "
                    "электротехнической (318); у феррита 27, но его индукция только 0,45 Тл против 1,99. Поэтому "
                    "для сетевого трансформатора берут электротехническую сталь, а закалённая годится для "
                    "постоянных магнитов.\n\n"
                    "Энергия петли уходит в тепло. Вихревые токи не учтены, в настоящем сердечнике из-за них "
                    "потери растут быстрее, чем f. Образцы модельные, с типичными свойствами.",
    ),
    Experiment(
        "electro.transients",
        "Измерить постоянную времени RC-цепи и проследить её отклик на прямоугольные импульсы.",
        ("Оставьте 10 В, 10 кОм, 10 мкФ и импульс 300 мс, нажмите «Запустить». Сравните жёлтую и голубую кривые "
         "в момент включения и в конце импульса.",
         "Запишите t½ при сопротивлении 5, 10, 15, 20, 30 и 40 кОм.",
         "Постройте график: по вертикали t½, по горизонтали R. Наклон в мс/кОм равен C·ln 2 в микрофарадах; "
         "разделите его на 0,693.",
         "Верните 10 кОм. Запустите опыт с импульсом 10 мс, затем 1000 мс. Как меняется форма напряжения на "
         "конденсаторе?",
         "Для импульсов 50, 100 и 300 мс сложите u max и u min и сравните сумму с ЭДС."),
        (Quantity("E", "ЭДС", "В"), Quantity("R", "R", "кОм"), Quantity("C", "C", "мкФ"),
         Quantity("pulse", "импульс", "мс"), Quantity("t_half", "t½", "мс", 0.01),
         Quantity("umax", "u max", "В", 0.005), Quantity("umin", "u min", "В", 0.005)),
        "Когда цепь сглаживает импульсы, а когда почти не искажает их? Какое отношение времён это определяет?",
        (("R", "x"), ("t_half", "x")),
        (Parameter("E", "ЭДС импульса", "В", 1, 20, 10, 1),
         Parameter("R", "Сопротивление", "кОм", 1, 50, 10, 1),
         Parameter("C", "Ёмкость", "мкФ", 1, 20, 10, 1),
         Parameter("pulse", "Длительность импульса и паузы", "мс", 10, 1000, 300, 10)),
        rc_circuit, axis_labels=("", ""),
        scene="Цепь из генератора, резистора R и конденсатора C. Жёлтые точки на проводе — движущийся заряд, на "
              "пластинах копятся жёлтые положительные и голубые отрицательные заряды. Серый столбик слева — ЭДС "
              "генератора, жёлтый справа — напряжение на конденсаторе. На нижнем графике жёлтая кривая — "
              "напряжение на конденсаторе, голубая — на резисторе, серая — ЭДС; белая черта — текущий момент.",
        idea="Конденсатор заряжается через резистор тем медленнее, чем больше R и C: напряжение приближается к "
             "ЭДС по экспоненте с постоянной времени τ = RC. Половины ЭДС оно достигает за t½ = RC·ln 2. Поэтому "
             "график t½ от R — прямая через нуль, а её наклон C·ln 2 даёт ёмкость. Если импульс короче τ, "
             "конденсатор не успевает зарядиться.",
        explanation="При 10 мкФ наклон 6,93 мс/кОм, а 6,93/0,693 = 10 мкФ. При 10 кОм τ = 100 мс и t½ = 69 мс.\n\n"
                    "При импульсе 10 мс напряжение колеблется лишь от 4,75 до 5,25 В — цепь сглаживает импульсы "
                    "до среднего. При 1000 мс оно успевает дойти от 0 до 10 В, и форма почти прямоугольная. Всё "
                    "решает отношение длительности импульса к RC.\n\n"
                    "Сумма наибольшего и наименьшего значений всегда равна ЭДС: зарядка и разрядка симметричны.\n\n"
                    "Типичная ошибка — искать скачок напряжения на конденсаторе. Скачком меняется напряжение на "
                    "резисторе, а заряд накапливается постепенно. Для импульсов короче t½ половина ЭДС за первый "
                    "импульс не достигается, и прибор ставит прочерк.",
    ),
)

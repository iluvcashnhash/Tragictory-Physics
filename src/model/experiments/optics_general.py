"""Bench experiments for university optics: interference, diffraction, polarisation."""
import math
from functools import lru_cache

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Curve, Experiment, Heatmap, Label,
    Line, Parameter, Quantity, Run,
)


def number(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def polyline(*points, **style) -> Line:
    """A fixed broken line through the given points."""
    x, y = np.array(points, float).T
    return Line(x, y, **style)


# --- Michelson interferometer -------------------------------------------------

def coherence(path, wave: float, spread: float):
    """|γ| of a Gaussian line; ``spread`` is its full width at half maximum.

    ``path``, ``wave`` and ``spread`` are measured in the same unit.
    """
    return np.exp(-(math.pi * path * spread / wave**2) ** 2 / (4 * math.log(2)))


def michelson(p) -> Run:
    """Rings of equal inclination while one mirror moves by ``shift`` micrometres."""
    wave, spread = p["wave"] / 1000, p["spread"] / 1000  # µm
    s = np.linspace(0, p["shift"], 500)
    start = 1000 * p["x0"]
    # Rays leaving at angle θ have the path difference 2x·cos θ.
    half_x, half_y = 0.03, 0.024
    tx, ty = np.linspace(-half_x, half_x, 90), np.linspace(-half_y, half_y, 72)
    cosine = 1 - (tx**2 + ty[:, None] ** 2) / 2
    path = 2 * (start + s)[:, None, None] * cosine
    rings = (1 + coherence(path, wave, spread) * np.cos(2 * math.pi * path / wave)) / 2
    centre = 2 * (start + s)
    signal = (1 + coherence(centre, wave, spread) * np.cos(2 * math.pi * centre / wave)) / 2
    visibility = float(coherence(2 * start, wave, spread))
    mirror = 1.9 + 0.35 * s / 10
    rows = np.ones((len(s), 1))
    return Run(
        s, {"N": 2 * p["shift"] / wave, "V": visibility, "Lc": wave**2 / spread / 1000},
        lines=[
            polyline((-2, 0), (0, 0), color=YELLOW), polyline((0, 0), (0, 1.7), color=YELLOW),
            polyline((0, 0), (0, -1.5), color=YELLOW),
            Line(np.hstack([0 * rows, mirror[:, None]]), 0 * rows * [0, 0], YELLOW),
            polyline((-0.4, -0.4), (0.4, 0.4), color=BLUE, width=4),
            polyline((-0.6, 1.7), (0.6, 1.7), color=WHITE, width=5),
            Line(mirror[:, None] * [1, 1], rows * [-0.6, 0.6], GREEN, 5),
            polyline((-0.5, -1.5), (0.5, -1.5), color=GREY, width=4),
        ],
        heatmaps=[Heatmap(rings, (3.2, 7.6), (-1.6, 1.92), (0, 1))],
        labels=[Label("источник", -1.6, 0.28), Label("зеркало 1", 0, 1.98),
                Label("зеркало 2 движется", 1.85, -0.85, GREEN), Label("экран", 0, -1.78),
                Label("картина на экране", 5.4, 2.15), Label("делитель", -0.75, -0.55, BLUE)],
        curves=[Curve("яркость в центре, доля от наибольшей", signal, YELLOW)],
        curve_axis="смещение зеркала, мкм",
        note=f"Длина когерентности {number(wave**2 / spread / 1000)} мм. "
             f"Разность хода в начале {number(2 * p['x0'])} мм. Ход зеркала на схеме увеличен.",
        playback=max(3.0, 2 * p["shift"]) if p["shift"] < 6 else 12, view=((-2.3, 7.9), (-2.1, 2.4)),
    )


# --- Single slit --------------------------------------------------------------

@lru_cache(maxsize=1)
def _fresnel_table():
    """Tables of C(u) and S(u) on [0, 30] by Simpson's rule."""
    u = np.linspace(0, 30, 30001)
    h = u[1]
    middle = u[:-1] + h / 2
    tables = []
    for f in (np.cos, np.sin):
        ends, mid = f(math.pi * u**2 / 2), f(math.pi * middle**2 / 2)
        tables.append(np.concatenate([[0], np.cumsum(h / 6 * (ends[:-1] + 4 * mid + ends[1:]))]))
    return u, *tables


def fresnel(u):
    """C(u) + i·S(u), accurate to 1e-5."""
    grid, c, s = _fresnel_table()
    size = np.abs(u)
    phase = math.pi * size**2 / 2
    far = np.maximum(size, 1)
    value = np.where(
        size < 30, np.interp(size, grid, c) + 1j * np.interp(size, grid, s),
        0.5 + 0.5j + (np.sin(phase) - 1j * np.cos(phase)) / (math.pi * far))
    return np.sign(u) * value


def slit_intensity(x, width: float, wave: float, distance):
    """Intensity behind a slit in units of the incident one, Fresnel approximation."""
    scale = np.sqrt(2 / (wave * distance))
    field = fresnel((x + width / 2) * scale) - fresnel((x - width / 2) * scale)
    return np.abs(field) ** 2 / 2


def single_slit(p) -> Run:
    """From the shadow behind the slit to the Fraunhofer pattern."""
    width, wave, length = p["b"], p["wave"] * 1e-6, 1000 * p["length"]  # mm
    minimum = wave * length / width
    half = 3.4 * minimum + 0.8 * width
    x = np.linspace(-half, half, 1601)
    screen = slit_intensity(x, width, wave, length)
    z = (np.arange(260) + 0.5) / 260 * length
    rows = np.linspace(-half, half, 261)
    beam = slit_intensity(rows[:, None], width, wave, z)
    beam = np.sqrt(beam / beam.max(axis=0))
    zone = width**2 / (4 * wave * length)  # Fresnel number for the half-width
    first = None
    if zone <= 0.125:
        fine = np.linspace(0.6 * minimum, 1.4 * minimum, 4001)
        first = float(fine[np.argmin(slit_intensity(fine, width, wave, length))])
    far = np.sinc(x / minimum) ** 2 * width**2 / (wave * length)
    strip = np.repeat(np.sqrt(np.interp(rows, x, screen) / screen.max())[:, None], 2, axis=1)
    metres = p["length"]
    return Run(
        STILL, {"x1": first, "F": zone, "I0": float(slit_intensity(0.0, width, wave, length))},
        heatmaps=[Heatmap(beam, (0, metres), (-half, half), (0, 1)),
                  Heatmap(strip, (1.06 * metres, 1.16 * metres), (-half, half), (0, 1))],
        lines=[polyline((0, width / 2), (0, half), color=WHITE, width=5),
               polyline((0, -width / 2), (0, -half), color=WHITE, width=5),
               polyline((metres, -half), (metres, half), color=GREEN)],
        labels=[Label("экран", 1.11 * metres, 1.08 * half, GREEN), Label("щель", 0, 1.08 * half)],
        curves=[Curve("формула Фраунгофера", far, GREY, x),
                Curve("интенсивность на экране, I/I₀", screen, YELLOW, x)],
        curve_axis="x, мм",
        note=f"Число Френеля b²/(4λL) = {number(zone, 3)}. "
             + ("Дальняя зона: виден первый минимум." if first else
                "Ближняя зона: чётких минимумов нет. Сузьте щель или отодвиньте экран."),
        view=((-0.05 * metres, 1.2 * metres), (-1.18 * half, 1.18 * half)),
    )


# --- Diffraction grating ------------------------------------------------------

def grating_factor(cycles, count: int):
    """sin²(πNc)/(N² sin²(πc)), where ``cycles`` is the path difference of neighbours in λ."""
    near = cycles - np.round(cycles)
    # Dirichlet kernel through sinc functions has no 0/0 at the maxima.
    return (np.sinc(count * near) / np.sinc(near)) ** 2


def grating(p) -> Run:
    """Two close spectral lines in one diffraction order."""
    count, order, wave, gap = round(p["N"]), round(p["m"]), p["wave"], p["gap"]
    period = 1000 * p["d"]  # nm
    highest = math.floor(period / (wave + gap) + 1e-9)
    beams = []
    for m in range(-highest, highest + 1):
        sine = m * wave / period
        beams.append(polyline((0, 0), (2.2 * math.sqrt(1 - sine**2), 2.2 * sine),
                              color=YELLOW if m == order else GREY, width=3 if m == order else 1.5))
    size = min(1.9, 0.5 + count * p["d"] / 4000)
    lines = [polyline((-1, 0), (0, 0), color=YELLOW),
             polyline((0, -size), (0, size), color=BLUE, width=5), *beams]
    labels = [Label("решётка", -0.55, 2.1, BLUE), Label("0", 2.38, 0, GREY)]
    view = ((-1.2, 7), (-2.4, 2.4))
    if order > highest:
        return Run(
            STILL, dict.fromkeys(("phi", "R", "min", "dip")), lines=lines,
            labels=[*labels, Label("этого порядка нет", 4.9, 0, RED)],
            curves=[Curve("интенсивность, отн. ед.", np.zeros(2), YELLOW, np.array([-1.0, 1.0]))],
            curve_axis="λ − λ₁, нм", view=view,
            note="Условие mλ < d не выполнено: sin φ получился бы больше единицы.")
    limit = wave / (order * count)
    window = max(2.2 * gap, 4 * limit)
    scale = np.linspace(-window, gap + window, 1401)
    # At the angle where λ₁ + s has its maximum, light λ has path difference m(λ₁ + s)/λ.
    one = grating_factor(order * (wave + scale) / wave, count)
    two = grating_factor(order * (wave + scale) / (wave + gap), count)
    total = one + two
    peak = float(total.max())
    middle = float(np.interp(gap / 2, scale, total))
    angle = math.degrees(math.asin(order * wave / period))
    sine = order * wave / period
    labels.append(Label(f"m = {order}", 2.2 * math.sqrt(1 - sine**2) + 0.3, 2.2 * sine, YELLOW))
    return Run(
        STILL, {"phi": angle, "R": order * count, "min": limit, "dip": middle / peak},
        lines=[*lines, polyline((3.4, -1.4), (6.8, -1.4), (6.8, 1.4), (3.4, 1.4), (3.4, -1.4))],
        heatmaps=[Heatmap(np.repeat((total / peak)[None, :], 2, axis=0), (3.4, 6.8), (-1.4, 1.4), (0, 1))],
        labels=[*labels, Label("две линии под микроскопом", 5.1, 1.75)],
        curves=[Curve("сумма", total, YELLOW, scale), Curve("λ₁", one, BLUE, scale),
                Curve("λ₂", two, VIOLET, scale)],
        curve_axis="λ − λ₁, нм", view=view,
        note=f"Ширина решётки {number(count * p['d'] / 1000)} мм. "
             + ("Линии разрешены по Рэлею." if gap >= limit else "Линии сливаются: разность λ меньше λ/(mN)."),
    )


# --- Fresnel formulas ---------------------------------------------------------

def fresnel_amplitudes(n1: float, n2: float, angle):
    """Complex r_s and r_p for E; r_p > 0 at normal incidence when n2 > n1."""
    cos1 = np.cos(angle)
    cos2 = np.sqrt(1 - (n1 / n2 * np.sin(angle)) ** 2 + 0j)
    return ((n1 * cos1 - n2 * cos2) / (n1 * cos1 + n2 * cos2),
            (n2 * cos1 - n1 * cos2) / (n2 * cos1 + n1 * cos2))


def reflection(p) -> Run:
    """Reflected and refracted shares of both polarisations at a flat boundary."""
    n1, n2, degrees = p["n1"], p["n2"], p["angle"]
    angle = math.radians(degrees)
    rs, rp = (abs(complex(r)) ** 2 for r in fresnel_amplitudes(n1, n2, angle))
    sine = n1 / n2 * math.sin(angle)
    total = sine > 1 + 1e-12
    grid = np.linspace(0, 90, 721)
    curve_s, curve_p = fresnel_amplitudes(n1, n2, np.radians(grid))
    width = lambda share: 1 + 7 * share
    dx, dy = 2 * math.sin(angle), 2 * math.cos(angle)
    # Two parallel rays, one per polarisation; their width shows the share of energy.
    lines = [polyline((-3.6, 0), (3.6, 0), color=WHITE), polyline((0, -2.1), (0, 2.1), dash=True)]
    refracted = None if total else math.asin(min(1.0, sine))
    for share, side, color in ((rs, -0.09, BLUE), (rp, 0.09, YELLOW)):
        lines.append(polyline((-dx + side, dy), (side, 0), color=color, width=8))
        if share > 1e-4:
            lines.append(polyline((side, 0), (dx + side, dy), color=color, width=width(share)))
        if not total and share < 1 - 1e-4:
            lines.append(polyline((side, 0), (2 * math.sin(refracted) + side, -2 * math.cos(refracted)),
                                  color=color, width=width(1 - share)))
    note = ("Полное внутреннее отражение: преломлённого луча нет." if total else
            "Жёлтый отражённый луч почти исчез: угол близок к углу Брюстера." if rp < 1e-3 < rs else
            "Толщина луча показывает долю энергии.")
    return Run(
        STILL, {"Rs": rs, "Rp": rp, "R": (rs + rp) / 2,
                "psi": None if total else math.degrees(refracted)},
        lines=lines,
        labels=[Label(f"n₁ = {number(n1)}", -3, 0.3), Label(f"n₂ = {number(n2)}", -3, -0.3),
                Label("синий — s, жёлтый — p", 2.4, -1.9)],
        curves=[Curve("Rₛ", np.abs(curve_s) ** 2, BLUE, grid), Curve("Rₚ", np.abs(curve_p) ** 2, YELLOW, grid)],
        curve_axis="угол падения, °", marker=degrees, note=note, view=((-3.7, 3.7), (-2.2, 2.2)),
    )


# --- Wave plate ---------------------------------------------------------------

def wave_plate(p) -> Run:
    """Polariser along x, a plate with its axis at α, an analyser near the y axis."""
    alpha = math.radians(p["alpha"])
    phase = 2 * math.pi * p["dn"] * p["d"] / (p["wave"] / 1000)
    slow, fast = math.cos(alpha), -math.sin(alpha)  # components along the axis and across it
    turn = np.linspace(0, 4 * math.pi, 400)
    along, across = slow * np.cos(turn - phase), fast * np.cos(turn)
    ex = along * math.cos(alpha) - across * math.sin(alpha)
    ey = along * math.sin(alpha) + across * math.cos(alpha)

    def passed(beta):
        """Share of light behind an analyser turned by β from the crossed position."""
        gamma = math.pi / 2 - beta - alpha  # from the crystal axis to the analyser
        return np.abs(slow * np.cos(gamma) * np.exp(1j * phase) + fast * np.sin(gamma)) ** 2

    beta = math.radians(p["beta"])
    grid = np.linspace(0, 180, 361)
    # sin 2χ = sin 2α · sin δ gives the ratio of the semi-axes tan|χ|.
    ratio = math.tan(abs(math.asin(math.sin(2 * alpha) * math.sin(phase))) / 2)
    ax, ay = 1.35 * math.sin(beta), 1.35 * math.cos(beta)
    px, py = 1.35 * math.cos(alpha), 1.35 * math.sin(alpha)
    plate = [] if p["d"] == 0 else [polyline((-px, -py), (px, py), color=VIOLET, dash=True)]
    zero = np.zeros((len(turn), 1))
    projection = ex * math.sin(beta) + ey * math.cos(beta)
    time = turn / (2 * math.pi) * p["wave"] / 299.792458  # fs
    return Run(
        time, {"I": round(float(passed(beta)), 9), "delta": math.degrees(abs(phase)),
               "ratio": ratio},
        bodies=[Body(ex, ey, YELLOW, 14, trail=True),
                Body(projection * math.sin(beta), projection * math.cos(beta), GREEN, 12)],
        lines=[polyline((-1.35, 0), (1.35, 0), color=GREY, dash=True), *plate,
               polyline((-ax, -ay), (ax, ay), color=GREEN),
               Line(np.hstack([zero, ex[:, None]]), np.hstack([zero, ey[:, None]]), YELLOW)],
        labels=[Label("поляризатор", 1.85, -0.12, GREY), Label("анализатор", 1.12 * ax, 1.12 * ay, GREEN)]
        + ([Label("ось пластинки", 1.25 * px + 0.1, 1.2 * py - 0.12, VIOLET)] if plate and p["alpha"] > 8 else []),
        curves=[Curve("без пластинки (закон Малюса)", np.sin(np.radians(grid)) ** 2, GREY, grid),
                Curve("доля прошедшего света", passed(np.radians(grid)), GREEN, grid)],
        curve_axis="угол анализатора от скрещенного положения, °", marker=p["beta"], playback=8,
        view=((-2.9, 2.9), (-1.65, 1.65)),
        note="Жёлтая точка — конец вектора E после пластинки, зелёная — часть, которую пропустит анализатор. "
             f"Разность фаз {number(math.degrees(abs(phase)), 0)}°.",
    )


# --- Spatial filtering --------------------------------------------------------

LASER, FOCUS = 0.633e-3, 200.0  # mm: helium-neon line, focal length of both lenses
PIXEL, SIZE = 0.01, 256  # mm; the field is 2.56 mm wide


def transparency(kind: int, period: float) -> np.ndarray:
    """Complex amplitude transmission of the slide."""
    axis = (np.arange(SIZE) - SIZE / 2 + 0.5) * PIXEL
    x, y = np.meshgrid(axis, axis)
    disc = np.hypot(x, y)
    # A ring with a vertical bar: the letter Ф.
    half = 0.05 if kind == 2 else 0.13  # half-width of a stroke
    letter = ((np.abs(disc - 0.48) < half) | (np.abs(x) < half) & (np.abs(y) < 0.9)).astype(float)
    window = np.maximum(np.abs(x), np.abs(y)) < 1.1
    if kind == 2:
        # A soft edge keeps the light of the frame inside the central spot.
        return np.exp(-(disc / 1.05) ** 6) * np.exp(1j * letter)
    step = round(period / PIXEL)
    ix, iy = np.meshgrid(np.arange(SIZE), np.arange(SIZE))
    bars = ix % step < step // 2
    if kind == 1:
        return window * bars * (0.25 + 0.75 * letter)
    return window * (bars & (iy % step < step // 2)).astype(float)


def spatial_filter(p) -> Run:
    """The 4f system: slide, its spectrum in the common focal plane, the image."""
    kind, mask_kind, radius = round(p["kind"]), round(p["mask"]), p["r"]
    slide = transparency(kind, p["period"] / 1000)
    spectrum = np.fft.fftshift(np.fft.fft2(slide))
    u = np.fft.fftshift(np.fft.fftfreq(SIZE, PIXEL)) * LASER * FOCUS  # mm in the focal plane
    ux, uy = np.meshgrid(u, u)
    distance = np.hypot(ux, uy)
    mask = (np.ones_like(ux, bool), distance <= radius, distance > radius,
            np.abs(uy) <= radius, np.abs(ux) <= radius)[mask_kind]
    image = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * mask))) ** 2
    power = np.abs(spectrum) ** 2
    # Spots one sample wide would be lost on the screen, so each is spread over its neighbours.
    spots = np.max([np.roll(power, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
    shown = np.clip(1 + np.log10(spots / power.max() + 1e-12) / 4, 0, 1) * np.where(mask, 1, 0.35)
    core = slice(SIZE // 2 - 100, SIZE // 2 + 100)
    part = image[core, core]
    contrast = float(part.std() / part.mean()) if part.mean() > 1e-12 else 0.0
    row = image[SIZE // 2 + 3] if kind != 1 else image[SIZE // 2]
    before = np.abs(slide[SIZE // 2 + 3 if kind != 1 else SIZE // 2]) ** 2
    axis = (np.arange(SIZE) - SIZE / 2 + 0.5) * PIXEL
    keep = np.abs(u) <= 4.2
    view = np.ix_(keep, keep)
    edge, scale = 4.2, 1 / 4.2  # the panel of the spectrum is 2 units wide
    turn = np.linspace(0, 2 * math.pi, 80)
    lines = []
    if mask_kind in (1, 2):
        lines = [Line(scale * radius * np.cos(turn), scale * radius * np.sin(turn), GREEN)]
    elif mask_kind == 3:
        lines = [polyline((-1, y), (1, y), color=GREEN) for y in (-scale * radius, scale * radius)]
    elif mask_kind == 4:
        lines = [polyline((x, -1), (x, 1), color=GREEN) for x in (-scale * radius, scale * radius)]
    top = max(float(image.max()), 1e-9)
    return Run(
        STILL, {"x1": None if kind == 2 else LASER * FOCUS / (p["period"] / 1000),
                "eta": float(power[mask].sum() / power.sum()), "K": round(contrast, 9)},
        heatmaps=[Heatmap(np.abs(slide) ** 2, (-3.3, -1.3), (-1, 1), (0, 1)),
                  Heatmap(shown[view], (u[keep][0] / edge, u[keep][-1] / edge), (-1, 1), (0, 1)),
                  Heatmap(image / top, (1.3, 3.3), (-1, 1), (0, 1))],
        lines=lines,
        labels=[Label("предмет (2,56 мм)", -2.3, 1.18), Label("фурье-плоскость (8,4 мм)", 0, 1.18, GREEN),
                Label("изображение", 2.3, 1.18)],
        curves=[Curve("предмет", before, GREY, axis), Curve("изображение", row, YELLOW, axis)],
        curve_axis="x, мм (сечение вблизи середины)",
        view=((-3.4, 3.4), (-1.15, 1.35)),
        note=("Предмет прозрачен: он меняет только фазу, поэтому глазом не виден. " if kind == 2 else "")
             + "λ = 633 нм, F = 200 мм. Яркость спектра показана в логарифмическом масштабе.",
    )


WAVE = Parameter("wave", "Длина волны", "нм", 400, 700, 600, 10)

EXPERIMENTS = (
    Experiment(
        "optics.interferometers",
        "Измерить длину волны по счёту полос и увидеть, как контраст зависит от разности хода.",
        ("Установите «Длина волны» 600 нм и «Начальная разность плеч x₀» 0. Поставьте «Смещение зеркала "
         "s» 2 мкм, нажмите «Запустить» и сосчитайте вспышки яркости в центре.",
         "Ставьте s равным 2, 4, 6, 8 и 10 мкм и записывайте число полос N.",
         "Постройте график: по горизонтали s, по вертикали N. Разделите 2 на наклон — получится длина "
         "волны в микрометрах.",
         "Удалите старые строки. Установите «Ширина спектральной линии» 0,2 нм и ставьте x₀ равным 0; "
         "0,2; 0,4; 0,6 и 0,8 мм. Записывайте контраст V.",
         "Постройте график: по горизонтали x₀ с преобразованием x², по вертикали V с преобразованием ln "
         "x.",
         "Повторите серию при ширине линии 0,1 нм, удалив прежние строки, и сравните наклоны."),
        (Quantity("wave", "λ", "нм"), Quantity("spread", "Δλ", "нм"), Quantity("x0", "x₀", "мм"),
         Quantity("shift", "s", "мкм"), Quantity("N", "N", "", 0.01), Quantity("V", "V", "", 0.02),
         Quantity("Lc", "λ²/Δλ", "мм")),
        "Почему на одну полосу зеркало сдвигается на λ/2, а не на λ? При какой разности хода полосы почти исчезают?",
        (("shift", "x"), ("N", "x")),
        (WAVE,
         Parameter("spread", "Ширина спектральной линии", "нм", 0.02, 2, 0.1, 0.02),
         Parameter("x0", "Начальная разность плеч x₀", "мм", 0, 5, 1, 0.05),
         Parameter("shift", "Смещение зеркала s", "мкм", 0.5, 10, 3, 0.5)),
        michelson, axis_labels=("схема установки", ""),
        scene=("Слева схема интерферометра Майкельсона: жёлтый луч идёт от источника к голубому делителю, "
               "оттуда к белому зеркалу 1 и зелёному зеркалу 2, а затем вниз на серый экран. После запуска "
               "зелёное зеркало медленно отъезжает. Справа крупно показаны кольца на экране: кремовый цвет — "
               "ярко, тёмно-синий — темно. Нижний график — яркость в центре колец, белая черта — текущее "
               "смещение зеркала. При x₀ = 0 колец почти нет: всё поле светлеет и темнеет сразу."),
        idea=("Две части луча проходят разные пути и складываются. Когда разность хода меняется на λ, центр "
              "один раз вспыхивает. Зеркало сдвинулось на s, а свет проходит этот отрезок туда и обратно, "
              "поэтому N = 2s/λ: прямая с наклоном 2/λ. Контраст V показывает, помнит ли свет свою фазу. Для "
              "линии гауссовой формы ln V пропорционален −x₀², и наклон тем круче, чем шире линия."),
        explanation=("При 600 нм сдвиг 6 мкм даёт 20 полос, наклон 3,33 на мкм, отсюда λ = 2/3,33 = 0,6 мкм. На одну "
                     "полосу достаточно сдвига λ/2: свет проходит лишний путь дважды.\n\n"
                     "При ширине линии 0,2 нм контраст падает от 1 до 0,50 при x₀ = 0,4 мм и до 0,06 при 0,8 мм; "
                     "наклон −4,4 на мм². При 0,1 нм наклон −1,1, вчетверо меньше. Полосы почти исчезают, когда "
                     "разность хода 2x₀ доходит до λ²/Δλ: тогда V около 0,03. Частая ошибка — принять x₀ за разность "
                     "хода, она вдвое больше. Идеальные зеркала и гауссова линия — упрощения модели."),
    ),
    Experiment(
        "optics.fresnel-fraunhofer",
        "Проследить переход от тени к дифракции Фраунгофера и измерить положение первого минимума.",
        ("Установите «Длина волны» 600 нм и «Расстояние до экрана» 2 м.",
         "Ставьте «Ширина щели» 0,1; 0,2; 0,3; 0,4; 0,5; 0,6 и 0,7 мм и записывайте координату первого "
         "минимума x₁.",
         "Постройте график: по горизонтали b с преобразованием 1/x, по вертикали x₁. Сравните наклон с "
         "λL = 0,0006 мм · 2000 мм = 1,2 мм².",
         "Увеличьте щель до 0,75 и 0,8 мм. При каком числе b²/(4λL) прибор перестаёт находить чёткий "
         "минимум?",
         "Поставьте щель 1 мм и приближайте экран: 5, 2, 1, 0,5 и 0,2 м. Сравнивайте жёлтую кривую с "
         "серой."),
        (Quantity("b", "b", "мм"), Quantity("wave", "λ", "нм"), Quantity("length", "L", "м"),
         Quantity("x1", "x₁", "мм", 0.01), Quantity("F", "b²/(4λL)"), Quantity("I0", "I/I₀ в центре", "", 0.02)),
        "Почему более узкая щель даёт более широкую картину? При каком числе Френеля исчезают чёткие минимумы?",
        (("b", "1/x"), ("x1", "x")),
        (Parameter("b", "Ширина щели", "мм", 0.05, 2, 0.4, 0.05), WAVE,
         Parameter("length", "Расстояние до экрана", "м", 0.2, 5, 2, 0.1)),
        single_slit, equal_axes=False, axis_labels=("расстояние от щели, м", "x, мм"),
        scene=("Большая карта — свет за щелью, вид сверху: слева белая преграда со щелью, справа зелёная линия "
               "экрана. Кремовое — ярко, тёмное — темно; в каждом сечении яркость отнесена к своей наибольшей. "
               "Узкая полоска справа — картина на самом экране. Масштаб по вертикали сильно растянут. На "
               "нижнем графике жёлтая кривая — точный расчёт яркости на экране, серая — формула Фраунгофера "
               "для далёкого экрана."),
        idea=("За щелью свет расходится: каждая точка щели — источник вторичных волн. Далеко от щели первый "
              "тёмный минимум там, где волны от её краёв отличаются на одну длину волны: x₁ = λL/b. График x₁ "
              "от 1/b — прямая с наклоном λL. Близко к щели это правило не работает, и картина похожа на "
              "тень. Границу между случаями задаёт число Френеля b²/(4λL)."),
        explanation=("Минимум стоит на 12 мм при b = 0,1 мм и на 1,71 мм при b = 0,7 мм. Наклон 1,2 мм² равен λL. "
                     "Чем уже щель, тем больший угол нужен, чтобы волны от её краёв разошлись на длину волны, — "
                     "поэтому картина шире.\n\n"
                     "При b = 0,75 мм число Френеля 0,117 и минимум ещё есть, при 0,8 мм — 0,133, и прибор его уже "
                     "не показывает. Граница около 1/8 принята в модели: выше неё минимумы заплывают светом. Щель 1 "
                     "мм при L = 0,2 м даёт число 2,1 — почти тень шириной 1 мм с рябью внутри. Частая ошибка — "
                     "применять x₁ = λL/b рядом с широкой щелью."),
    ),
    Experiment(
        "optics.gratings",
        "Проверить формулу решётки и выяснить, от чего зависит её разрешающая способность.",
        ("Установите число штрихов 1000, «Период решётки» 3 мкм, λ₁ = 589 нм, разность λ₂ − λ₁ = 0,6 нм.",
         "Ставьте «Порядок m» 1, 2 и 3 (можно также 4 и 5) и записывайте угол φ.",
         "Постройте график: по горизонтали m, по вертикали φ с преобразованием sin x°. Умножьте наклон "
         "на 3000 нм — это длина волны.",
         "Поставьте m = 1 и число штрихов 500. Увеличивайте его шагами по 50, пока под ползунками не "
         "появится «Линии разрешены по Рэлею». Запишите N и провал.",
         "Повторите для m = 2 и m = 3, начиная с 200 штрихов. Сравните произведения mN.",
         "Верните m = 1, N = 1000 и поставьте период 2, затем 5 мкм. Меняются ли угол φ и провал между "
         "линиями?"),
        (Quantity("N", "N"), Quantity("d", "d", "мкм"), Quantity("wave", "λ₁", "нм"),
         Quantity("gap", "λ₂ − λ₁", "нм"), Quantity("m", "m"), Quantity("phi", "φ", "°", 0.005),
         Quantity("R", "mN"), Quantity("min", "λ/(mN)", "нм"), Quantity("dip", "провал", "", 0.01)),
        "Насколько глубок провал между линиями, когда λ₂ − λ₁ = λ/(mN)? Зависит ли наименьшая различимая разность длин волн от периода решётки при заданных m и N?",
        (("m", "x"), ("phi", "sin x°")),
        (Parameter("N", "Число освещённых штрихов", "", 50, 3000, 1000, 50),
         Parameter("d", "Период решётки", "мкм", 1, 5, 3, 0.1),
         Parameter("wave", "Первая линия λ₁", "нм", 400, 700, 589, 1),
         Parameter("gap", "Разность λ₂ − λ₁", "нм", 0.1, 5, 0.6, 0.1),
         Parameter("m", "Порядок m", "", 1, 5, 1, 1)),
        grating, axis_labels=("схема установки", ""),
        scene=("Слева жёлтый луч падает на голубую решётку и расходится по порядкам: выбранный порядок жёлтый "
               "и подписан, остальные серые. Справа в рамке, словно под микроскопом, видны две близкие "
               "спектральные линии: кремовое — ярко, тёмное — темно. На нижнем графике голубая и фиолетовая "
               "кривые — линии λ₁ и λ₂ по отдельности, жёлтая — их сумма, то, что мы видим на самом деле."),
        idea=("Волны от всех штрихов усиливают друг друга, если d·sin φ = mλ. Поэтому sin φ от m — прямая с "
              "наклоном λ/d. Чем больше штрихов участвует, тем уже каждый максимум. Две линии видны отдельно, "
              "если максимум одной попадает на минимум другой: λ₂ − λ₁ = λ/(mN). Это критерий Рэлея, "
              "проверяем его по глубине провала между линиями."),
        explanation=("Углы 11,3°, 23,1° и 36,1° дают наклон 0,1963, отсюда λ = 0,1963 · 3000 = 589 нм.\n\n"
                     "Разность 0,6 нм в первом порядке различима с 1000 штрихов, во втором — с 500, в третьем — с "
                     "350. Важно произведение mN, около 1000. «Провал» — яркость посередине в долях максимума: 1 "
                     "означает, что линии слились. При 1000 штрихах он 0,78, а точно на границе Рэлея — около 0,81, "
                     "то есть ослабление на 19 %. Период на различимость не влияет: при 2 и 5 мкм провал остаётся "
                     "0,78, хотя угол меняется с 17,1° на 6,8°. Частая ошибка — считать, что разрешение даёт мелкий "
                     "период сам по себе."),
    ),
    Experiment(
        "optics.fresnel-formulas",
        "Найти угол Брюстера и сравнить отражение двух поляризаций.",
        ("Установите n₁ = 1 и n₂ = 1,5: свет падает из воздуха на стекло.",
         "Ставьте «Угол падения» 0, 10, 20 и так далее до 80° и записывайте Rₛ и Rₚ.",
         "Около 56° двигайте угол по полградуса и найдите наименьшее Rₚ. Запишите угол преломления ψ.",
         "Вычислите φ + ψ и tg φ. Сравните их с 90° и с n₂/n₁ = 1,5.",
         "Поставьте n₁ = 1,5 и n₂ = 1. Увеличивайте угол от 30° и найдите, с какого угла отражается весь "
         "свет."),
        (Quantity("n1", "n₁"), Quantity("n2", "n₂"), Quantity("angle", "φ", "°"),
         Quantity("psi", "ψ", "°", 0.002), Quantity("Rs", "Rₛ", "", 0.01), Quantity("Rp", "Rₚ", "", 0.01),
         Quantity("R", "R", "", 0.01)),
        "Почему солнечные очки с поляризатором ослабляют блики от воды? Как должен быть направлен поляризатор?",
        (("angle", "x"), ("Rp", "x")),
        (Parameter("n1", "Показатель преломления n₁", "", 1, 2.5, 1, 0.01),
         Parameter("n2", "Показатель преломления n₂", "", 1, 2.5, 1.5, 0.01),
         Parameter("angle", "Угол падения", "°", 0, 89, 45, 0.5)),
        reflection, axis_labels=("схема", ""),
        scene=("Белая линия — граница двух сред, вертикальный пунктир — перпендикуляр к ней. Сверху падают два "
               "одинаковых луча: голубой с поляризацией s (поле E перпендикулярно плоскости рисунка) и жёлтый "
               "с поляризацией p (E лежит в плоскости рисунка). Каждый делится на отражённый и преломлённый, "
               "толщина показывает долю энергии. На нижнем графике — доли отражения Rₛ и Rₚ при всех углах, "
               "белая черта — ваш угол."),
        idea=("Доля отражённого света зависит не только от угла, но и от направления поля E. Для "
              "p-поляризации есть особый угол Брюстера, когда отражённый и преломлённый лучи были бы "
              "перпендикулярны: φ + ψ = 90°, откуда tg φ = n₂/n₁. Электроны среды тогда колеблются вдоль "
              "направления отражения и в эту сторону не излучают. Прямой здесь нет: ищем минимум кривой Rₚ."),
        explanation=("При падении по нормали обе поляризации отражаются одинаково, по 4 %. Затем Rₛ растёт, а Rₚ "
                     "падает и при 56–56,5° почти равно нулю, хотя Rₛ около 15 %. Там ψ = 33,6–33,8°, сумма углов "
                     "90°, а tg 56,3° = 1,5. Из стекла в воздух весь свет отражается уже при 42° (предельный угол "
                     "41,8°).\n\n"
                     "Блик от воды поэтому почти целиком s-поляризован: поле E в нём горизонтально. Очки с "
                     "вертикальной осью пропускания гасят его, а остальной свет ослабляют примерно вдвое. Частая "
                     "ошибка — думать, что при угле Брюстера отражения нет совсем: s-волна отражается и там."),
    ),
    Experiment(
        "optics.crystals",
        "Проверить закон Малюса и превратить линейную поляризацию в круговую.",
        ("Установите «Толщина пластинки» 0: пластинки нет. Ставьте «Угол анализатора β» 10, 20, 30, 45, "
         "60 и 90° и записывайте долю света I/I₀.",
         "Постройте график: по горизонтали β с преобразованием sin x°, по вертикали I/I₀ с "
         "преобразованием √x.",
         "Выберите кварц, длину волны 590 нм, угол α = 45°. Увеличивайте толщину от 10 мкм, пока зелёная "
         "кривая внизу не станет горизонтальной (отношение b/a близко к 1).",
         "Нажмите «Запустить» и посмотрите, какую линию чертит конец вектора E.",
         "Удвойте найденную толщину. Меняйте β от 0 до 180° и найдите, при каком угле теперь темно."),
        (Quantity("d", "d", "мкм"), Quantity("dn", "nₑ − nₒ"), Quantity("wave", "λ", "нм"),
         Quantity("alpha", "α", "°"), Quantity("beta", "β", "°"), Quantity("delta", "|δ|", "°"),
         Quantity("ratio", "b/a эллипса", "", 0.01), Quantity("I", "I/I₀", "", 0.01)),
        "Чем отличается циркулярно поляризованный свет от неполяризованного, если анализатор показывает одно и то же?",
        (("beta", "sin x°"), ("I", "√x")),
        (Parameter("dn", "Материал пластинки", "", -0.172, 0.0091, 0.0091, 0.0001, (
            ("Кварц, nₑ − nₒ = +0,0091", 0.0091), ("Кальцит, nₑ − nₒ = −0,172", -0.172))),
         Parameter("d", "Толщина пластинки", "мкм", 0, 100, 10, 0.1),
         Parameter("alpha", "Угол α между поляризатором и осью", "°", 0, 90, 45, 1),
         Parameter("beta", "Угол анализатора β от скрещенного положения", "°", 0, 180, 60, 1),
         Parameter("wave", "Длина волны", "нм", 400, 700, 590, 10)),
        wave_plate, axis_labels=("E вдоль x, отн. ед.", "E вдоль y, отн. ед."),
        scene=("Свет идёт на вас. Серый пунктир — направление поляризатора, фиолетовый — ось пластинки, "
               "зелёная линия — анализатор. После запуска жёлтый отрезок — вектор E света за пластинкой, его "
               "конец чертит линию, круг или эллипс. Зелёная точка — часть колебания, которую пропустит "
               "анализатор. На нижнем графике — доля прошедшего света при разных углах анализатора: серая "
               "кривая без пластинки, зелёная с ней; белая черта — ваш угол."),
        idea=("Анализатор пропускает только проекцию вектора E на свою ось. Угол β отсчитан от скрещенного "
              "положения, поэтому I = I₀·sin²β — закон Малюса, а √I от sin β — прямая с наклоном 1. Кристалл "
              "делит свет на две волны с разными скоростями, и между ними набегает разность фаз. Она растёт с "
              "толщиной: при 90° и α = 45° поляризация становится круговой, при 180° — снова линейной, но "
              "повёрнутой."),
        explanation=("Без пластинки наклон прямой 1: при 30° проходит 0,25 света, при 90° — весь. Кварц толщиной "
                     "16,2 мкм даёт разность фаз 90°, и при любом β проходит половина света. Толщина 32,4 мкм даёт "
                     "180°: поляризация линейная, повёрнута на 90°, темно теперь при β = 90°.\n\n"
                     "Один анализатор не отличит круговую поляризацию от неполяризованного света: оба дают 0,5. Но у "
                     "круговой есть твёрдая связь фаз. Поставьте вторую четвертьволновую пластинку — круговой свет "
                     "станет линейным и его можно погасить, а неполяризованный нельзя. Частая ошибка — считать "
                     "пластинку круговой для любого цвета: толщина подобрана только для 590 нм."),
    ),
    Experiment(
        "optics.fourier-optics",
        "Увидеть спектр пространственных частот предмета и научиться изменять изображение фильтром.",
        ("Выберите предмет «Сетка» и фильтр «Без фильтра». Ставьте период 40, 60, 80, 100, 140 и 200 мкм "
         "и записывайте x₁ — расстояние от центра до первого пятна спектра.",
         "Постройте график: по горизонтали p с преобразованием 1/x, по вертикали x₁. Сравните наклон с "
         "λF = 0,633 мкм · 200 мм = 126,6 мм·мкм.",
         "Верните период 80 мкм, выберите «Круглая диафрагма радиуса r». Уменьшайте r от 2 до 1,4 мм и "
         "заметьте, когда сетка на изображении пропадает.",
         "Выберите «Горизонтальная щель», r = 0,8 мм. Какие полосы остались? Потом выберите вертикальную "
         "щель.",
         "Выберите предмет «Буква с растром», круглую диафрагму и r = 0,8 мм: полоски должны слиться в "
         "сплошную букву.",
         "Выберите прозрачную букву без фильтра, затем «Непрозрачный диск радиуса r» с r = 0,2 мм. Что "
         "появилось на изображении?"),
        (Quantity("period", "p", "мкм"), Quantity("r", "r", "мм"), Quantity("x1", "x₁", "мм", 0.01),
         Quantity("eta", "доля энергии", "", 0.01), Quantity("K", "контраст", "", 0.02)),
        "Почему изображение сетки исчезает, как только диафрагма отрезает первые максимумы?",
        (("period", "1/x"), ("x1", "x")),
        (Parameter("kind", "Предмет", "", 0, 2, 0, 1, (
            ("Сетка", 0), ("Буква с растром", 1), ("Прозрачная (фазовая) буква", 2))),
         Parameter("period", "Период сетки или растра", "мкм", 40, 200, 80, 20),
         Parameter("mask", "Фильтр", "", 0, 4, 3, 1, (
             ("Без фильтра", 0), ("Круглая диафрагма радиуса r", 1), ("Непрозрачный диск радиуса r", 2),
             ("Горизонтальная щель |y| ≤ r", 3), ("Вертикальная щель |x| ≤ r", 4))),
         Parameter("r", "Размер фильтра r", "мм", 0.1, 4, 0.8, 0.1)),
        spatial_filter, axis_labels=("предмет → фурье-плоскость → изображение", ""),
        scene=("Три квадрата слева направо: предмет, фурье-плоскость и изображение; ярче — значит больше "
               "света. Пятна в среднем квадрате — спектр предмета: в центре свет, прошедший прямо, дальше от "
               "центра — свет от мелких деталей. Зелёные линии показывают край фильтра, задержанная часть "
               "затенена. На нижнем графике — яркость вдоль горизонтали: серая линия для предмета, жёлтая для "
               "изображения."),
        idea=("Первая линза собирает свет, отклонённый предметом на один и тот же угол, в одну точку. Решётка "
              "с периодом p отклоняет свет на угол λ/p, и в фокальной плоскости появляется пятно на "
              "расстоянии x₁ = λF/p. Поэтому x₁ от 1/p — прямая с наклоном λF. Вторая линза снова складывает "
              "эти пучки в изображение. Закрыв часть пятен, мы убираем из картинки соответствующие детали."),
        explanation=("Наклон 126,6 мм·мкм равен λF; при периоде 80 мкм первое пятно на 1,58 мм. Поэтому при r = 1,6 "
                     "мм сетка ещё видна (контраст 1,19), а при 1,5 мм почти пропала (0,27). Одинокий центральный "
                     "пучок даёт ровный свет: чтобы получились полосы, он должен встретиться хотя бы с одним "
                     "боковым.\n\n"
                     "Горизонтальная щель оставляет боковые пятна слева и справа, а они отвечают за вертикальные "
                     "полосы. Прозрачная буква меняет только фазу и глазом не видна; диск убирает центральный пучок, "
                     "и буква светится на тёмном фоне. Частая ошибка — думать, что щель вырезает кусок картинки: она "
                     "убирает детали нужного направления со всего поля."),
    ),
)

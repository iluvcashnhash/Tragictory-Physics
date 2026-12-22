"""Bench experiments for school optics: ray diagrams, lenses, interference, dispersion."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Curve, Experiment, Heatmap, Label,
    Line, Parameter, Quantity, Run,
)

MEDIA = (("воздух, n = 1,00", 1.0), ("лёд, n = 1,31", 1.31), ("вода, n = 1,33", 1.33),
         ("глицерин, n = 1,47", 1.47), ("стекло, n = 1,50", 1.5), ("алмаз, n = 2,42", 2.42))


def segment(x0: float, y0: float, x1: float, y1: float, color: str = GREY, width: float = 2,
            dash: bool = False) -> Line:
    return Line(np.array([x0, x1], float), np.array([y0, y1], float), color, width, dash)


def point(x: float, y: float, color: str = YELLOW, size: int = 14) -> Body:
    return Body(np.array([x], float), np.array([y], float), color, size)


def comma(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


# --- Shadow and penumbra -------------------------------------------------------------------------

def disc_overlap(r: float, big: float, distance: np.ndarray) -> np.ndarray:
    """Share of a disc of radius ``r`` covered by a disc of radius ``big``."""
    c = np.maximum(distance, 1e-12)
    alpha = np.arccos(np.clip((c**2 + r**2 - big**2) / (2 * c * r), -1, 1))
    beta = np.arccos(np.clip((c**2 + big**2 - r**2) / (2 * c * big), -1, 1))
    area = (r**2 * (alpha - np.sin(2 * alpha) / 2) + big**2 * (beta - np.sin(2 * beta) / 2))
    return area / (math.pi * r**2)


def visible_source(y: np.ndarray, source: float, disc: float, a: float, b: float) -> np.ndarray:
    """Share of the lamp seen from the screen point at the distance ``y`` from the axis."""
    # The disc is projected from the screen point onto the plane of the lamp.
    shift, shade = np.abs(y) * a / b, disc / 2 * (a + b) / b
    if not source:
        return (shift > shade).astype(float)
    return np.clip(1 - disc_overlap(source / 2, shade, shift), 0, 1)


def shadow(p) -> Run:
    """Round flat lamp, opaque disc and screen on one axis; sizes in centimetres."""
    source, disc, a, b = p["source"], p["disc"], p["a"], p["b"]
    strip = source * b / a
    outer = disc * (a + b) / a + strip
    umbra = disc * (a + b) / a - strip
    screen, half = a + b, max(0.62 * outer, 6)
    lines = [segment(0, -source / 2, 0, source / 2, YELLOW, 6),
             segment(screen, -half, screen, half, WHITE, 3)]
    if umbra > 0:
        lines += [segment(0, s * source / 2, screen, s * umbra / 2, BLUE) for s in (1, -1)]
    elif umbra < 0:
        tip = a + disc * a / (source - disc)
        lines += [segment(0, s * source / 2, tip, 0, BLUE) for s in (1, -1)]
    if source:
        lines += [segment(0, -s * source / 2, screen, s * outer / 2, YELLOW, 1.5, True)
                  for s in (1, -1)]
    lines.append(segment(a, -disc / 2, a, disc / 2, GREEN, 6))
    grid = np.linspace(-half, half, 161)
    radius = np.hypot(grid[:, None], grid[None, :])
    left = screen + 0.15 * half + 2
    picture = Heatmap(visible_source(radius, source, disc, a, b), (left, left + 2 * half),
                      (-half, half), (0, 1))
    y = np.linspace(-half, half, 801)
    if not source:
        note = "Источник точечный: полутени нет, граница тени резкая."
    elif umbra <= 0:
        note = "Полной тени на экране нет: из любой точки видна хотя бы часть лампы."
    else:
        note = ("Между синими лучами — полная тень, до жёлтого пунктира — полутень. "
                "Справа — вид экрана спереди.")
    return Run(
        STILL, {"umbra": max(umbra, 0.0), "outer": outer, "strip": strip},
        lines=lines, heatmaps=[picture], bodies=[] if source else [point(0, 0)],
        curves=[Curve("освещённость экрана, % от незатенённой",
                      100 * visible_source(y, source, disc, a, b), YELLOW, y)],
        curve_axis="расстояние от центра экрана, см", note=note,
    )


# --- Flat mirror ---------------------------------------------------------------------------------

def flat_mirror(p) -> Run:
    """A candle in front of a flat mirror x = 0 and an eye; sizes in centimetres."""
    d, e, height = p["d"], p["e"], p["h"]
    flame = 12.0
    rise = height - flame
    hit = flame + rise * d / (d + e)
    incidence = math.degrees(math.atan2(abs(rise), d + e))
    y = np.linspace(-15, 65, 401)
    path = np.hypot(d, y - flame) + np.hypot(e, height - y)
    lines = [segment(0, -15, 0, 65, WHITE, 5),
             segment(-d, 0, -d, flame, GREEN, 5), segment(d, 0, d, flame, GREEN, 3, True)]
    for target in (hit + 9, hit - 9):
        # Other rays of the same pencil: they leave the mirror as if from the image.
        slope = (target - flame) / d
        end = -max(e, d)
        lines += [segment(-d, flame, 0, target, GREY, 1.5),
                  segment(0, target, end, target - slope * end, GREY, 1.5),
                  segment(0, target, d, flame, GREY, 1, True)]
    lines += [segment(-d, flame, 0, hit, YELLOW, 3), segment(0, hit, -e, height, YELLOW, 3),
              segment(0, hit, d, flame, YELLOW, 1.5, True),
              segment(-14, hit, 0, hit, BLUE, 1.5, True)]
    return Run(
        STILL, {"i": incidence, "r": incidence, "image": d, "path": math.hypot(d + e, rise)},
        lines=lines, bodies=[point(-d, flame), point(d, flame, GREY), point(-e, height, BLUE, 18)],
        labels=[Label("свеча", -d, -4), Label("изображение", d, -4), Label("глаз", -e, height + 5)],
        curves=[Curve("путь свеча — зеркало — глаз, см", path, BLUE, y)],
        curve_axis="высота точки на зеркале, см", marker=hit,
        note="Белая линия на графике — точка, где луч действительно отражается. "
             "Синий пунктир — перпендикуляр к зеркалу.",
    )


# --- Snell's law ---------------------------------------------------------------------------------

def refraction(p) -> Run:
    """Ray through a plane boundary inside a graduated circle of radius 10 cm."""
    n1, n2, alpha = p["n1"], p["n2"], p["alpha"]
    radius = 10.0
    ratio = n1 / n2
    chord1 = radius * math.sin(math.radians(alpha))
    passes = ratio * chord1 / radius < 1 - 1e-12
    chord2 = ratio * chord1 if passes else None
    beta = math.degrees(math.asin(ratio * chord1 / radius)) if passes else None
    depth1 = math.sqrt(radius**2 - chord1**2)
    circle = np.linspace(0, 2 * math.pi, 120)
    lines = [Line(radius * np.cos(circle), radius * np.sin(circle), GREY, 1.5),
             segment(-18, 0, 18, 0, WHITE), segment(0, -11, 0, 11, GREY, 1.5, True),
             segment(-1.1 * chord1, 1.1 * depth1, 0, 0, YELLOW, 4),
             segment(-chord1, depth1, 0, depth1, GREEN, 2, True),
             segment(0, 0, 1.1 * chord1, 1.1 * depth1, YELLOW, 1)]
    if passes:
        depth2 = math.sqrt(radius**2 - chord2**2)
        lines += [segment(0, 0, 1.1 * chord2, -1.1 * depth2, YELLOW, 4),
                  segment(chord2, -depth2, 0, -depth2, GREEN, 2, True),
                  segment(0, 0, 1.1 * chord1, -1.1 * depth1, BLUE, 1, True)]
        note = ("Зелёные отрезки — полухорды a и b. Синий пунктир — путь луча, если бы он не "
                "преломлялся. Тонкая линия — отражённый луч.")
    else:
        note = "Преломлённого луча нет: свет полностью отражается от границы."
    angles = np.linspace(0, 89.5, 360)
    sines = ratio * np.sin(np.radians(angles))
    curve = np.where(sines <= 1, np.degrees(np.arcsin(np.minimum(sines, 1))), np.nan)
    return Run(
        STILL, {"beta": beta, "a": chord1, "b": chord2},
        lines=lines, heatmaps=[Heatmap(np.array([[n2 - 1], [n1 - 1]]), (-18, 18), (-12, 12), (0, 5))],
        labels=[Label("среда 1", -14.5, 10), Label("среда 2", -14.5, -10)],
        curves=[Curve("угол преломления β, °", curve, YELLOW, angles),
                Curve("если бы луч не менял направления", angles, GREY, angles)],
        curve_axis="угол падения α, °", marker=alpha, note=note, view=((-18, 18), (-12, 12)),
    )


# --- Eye -----------------------------------------------------------------------------------------

RETINA = 17.0  # mm, the reduced eye: distance from the lens to the retina recalculated to air


def eye_state(refraction_error: float, reserve: float, lens: float, vergence, pupil: float):
    """Accommodation (D), distance to the focus (mm) and size of the spot (µm).

    ``refraction_error`` is the power of the contact lens that corrects the relaxed eye.
    ``vergence`` is 1/d in dioptres.
    """
    needed = vergence + refraction_error - lens
    used = np.clip(needed, 0, reserve)
    defocus = used - needed  # surplus of optical power, in dioptres
    focus = 1000 / (1000 / RETINA + defocus)
    return used, focus, pupil * RETINA * np.abs(defocus)


def eye(p) -> Run:
    """Reduced eye with a contact lens; true scale in millimetres."""
    vergence, pupil = 100 / p["d"], p["pupil"]
    used, focus, spot = (float(v) for v in eye_state(
        p["error"], p["reserve"], p["lens"], vergence, pupil))
    angle = np.linspace(0, 2 * math.pi, 100)
    lines = [Line(RETINA / 2 + RETINA / 2 * np.cos(angle), RETINA / 2 * np.sin(angle), GREY, 3)]
    arc = np.linspace(-0.62, 0.62, 30)
    lines.append(Line(RETINA / 2 + RETINA / 2 * np.cos(arc), RETINA / 2 * np.sin(arc), RED, 5))
    bulge = 1.2
    y = np.linspace(-4.2, 4.2, 30)
    for side in (1, -1):
        lines.append(Line(side * bulge * (1 - (y / 4.2) ** 2), y, BLUE, 2))
        lines.append(segment(0, side * pupil / 2, 0, side * 5.5, WHITE, 5))
    if p["lens"]:
        # Edges thicker than the middle for a diverging lens and the other way round.
        curve = 0.13 * p["lens"] * (1 - (y / 5) ** 2)
        lines += [Line(-2.4 - 0.9 - curve, y, GREEN, 3), Line(np.full(30, -2.4), y, GREEN, 3)]
    start = -26.0
    for share in (1, 0.5, 0, -0.5, -1):
        h = share * pupil / 2
        lines += [segment(start, h * (1 + start / (10 * p["d"])), 0, h, YELLOW, 2),
                  segment(0, h, RETINA, h * (1 - RETINA / focus), YELLOW, 2)]
        if focus > RETINA:
            lines.append(segment(RETINA, h * (1 - RETINA / focus), focus, 0, YELLOW, 1, True))
    sharp = spot < 15  # about the depth of focus of a real eye
    if sharp:
        note = "Изображение точки практически резкое: лучи сходятся на сетчатке."
    elif focus < RETINA:
        note = "Лучи сходятся перед сетчаткой: на ней получается размытое пятно."
    else:
        note = "Лучи не успевают сойтись: фокус за сетчаткой. На ней размытое пятно."
    note += f" Хрусталик добавил {comma(used)} дптр."
    grid = np.linspace(0, 10, 401)
    return Run(
        STILL, {"spot": spot, "focus": focus, "used": used},
        lines=lines, bodies=[point(focus, 0, GREEN if sharp else YELLOW, 10)],
        labels=[Label("сетчатка", 21.5, 6.5, RED), Label("зрачок", 0, 7.5)]
        + ([Label("линза", -5.5, 6.5, GREEN)] if p["lens"] else []),
        curves=[Curve("размер пятна на сетчатке, мкм",
                      eye_state(p["error"], p["reserve"], p["lens"], grid, pupil)[2], YELLOW, grid)],
        curve_axis="1/d, дптр (0 — далёкий предмет, 10 — предмет в 10 см)", marker=vergence,
        note=note, view=((-26, 28), (-10, 10)),
    )


# --- Thin lens -----------------------------------------------------------------------------------

def thin_lens(p) -> Run:
    """Image construction with three rays; sizes in centimetres."""
    focal, d, h = p["kind"] * p["focal"], p["d"], p["h"]
    image = None if d == focal else d * focal / (d - focal)
    gain = None if image is None else -image / d
    far = 130.0
    seen = image is not None and abs(image) <= far
    right = 1.3 * image if seen and image > 0 else 2.6 * p["focal"]
    right = max(right, 1.5 * p["focal"])
    left = -1.12 * max(d, 1.2 * p["focal"], -image if seen and image < 0 else 0)
    tall = max(h, abs(gain) * h if seen else 0, (right - left) * 0.1)
    lens = 1.15 * tall
    tip = 0.06 * lens * p["kind"]
    lines = [segment(left, 0, right, 0, GREY, 1.5), segment(0, -lens, 0, lens, BLUE, 3)]
    for side in (1, -1):
        lines.append(Line(np.array([-1, 0, 1]) * 0.06 * lens,
                          side * np.array([lens - tip, lens, lens - tip]), BLUE, 3))
    # Slopes after the lens of the rays that hit it at the heights h, 0 and through the focus.
    heights = [h, 0.0]
    if d != focal:
        through = h * focal / (focal - d)
        if abs(through) <= lens:
            heights.append(through)
    for y0, color in zip(heights, (YELLOW, GREEN, VIOLET)):
        slope = (y0 - h) / d - y0 / focal
        lines += [segment(-d, h, 0, y0, color), segment(0, y0, right, y0 + slope * right, color)]
        if seen and image < 0:
            lines.append(segment(0, y0, image, y0 + slope * image, color, 1.5, True))
    lines.append(segment(-d, 0, -d, h, WHITE, 5))
    if seen:
        lines.append(segment(image, 0, image, gain * h, RED, 5, image < 0))
    if image is None:
        note = "Предмет в фокусе: после линзы лучи параллельны, изображения нет."
    elif image > 0:
        size = "увеличенное" if -gain > 1 else "уменьшенное" if -gain < 1 else "в натуральную величину"
        note = f"Изображение действительное, перевёрнутое, {size}."
        if not seen:
            note += " Оно дальше края рисунка."
    else:
        note = (f"Изображение мнимое, прямое, {'увеличенное' if gain > 1 else 'уменьшенное'}. "
                "Его дают продолжения лучей (пунктир).")
        if not seen:
            note += " Оно дальше края рисунка."
    grid = np.linspace(2, 80, 1561)
    with np.errstate(divide="ignore"):
        curve = np.where(np.abs(grid - focal) > 1e-9, grid * focal / (grid - focal), np.nan)
    curve[np.abs(curve) > 100] = np.nan
    foci = [point(s * p["focal"], 0, BLUE, 9) for s in (1, -1)]
    return Run(
        STILL, {"f": image, "gain": gain},
        lines=lines, bodies=foci,
        labels=[Label("F", s * p["focal"], -0.3 * lens, BLUE) for s in (1, -1)],
        curves=[Curve("расстояние до изображения f, см", curve, RED, grid)],
        curve_axis="расстояние до предмета d, см", marker=d, note=note,
        view=((left, right), (-1.25 * lens, 1.25 * lens)),
    )


# --- Total internal reflection -------------------------------------------------------------------

def fresnel(n1: float, n2: float, degrees) -> np.ndarray:
    """Reflected share of natural (unpolarised) light at a plane boundary."""
    alpha = np.radians(np.asarray(degrees, float))
    cos1 = np.cos(alpha).astype(complex)
    cos2 = np.sqrt(1 - (n1 / n2 * np.sin(alpha)) ** 2 + 0j)
    s = (n1 * cos1 - n2 * cos2) / (n1 * cos1 + n2 * cos2)
    q = (n2 * cos1 - n1 * cos2) / (n2 * cos1 + n1 * cos2)
    return (np.abs(s) ** 2 + np.abs(q) ** 2) / 2


def total_reflection(p) -> Run:
    """A beam meets the boundary from below; line widths show the shares of energy."""
    n1, n2, alpha = p["n1"], p["n2"], p["alpha"]
    sine = n1 / n2 * math.sin(math.radians(alpha))
    critical = math.degrees(math.asin(n2 / n1)) if n1 > n2 else None
    share = float(fresnel(n1, n2, alpha))
    beta = math.degrees(math.asin(sine)) if sine < 1 else None
    x, y = 10 * math.sin(math.radians(alpha)), 10 * math.cos(math.radians(alpha))
    lines = [segment(-18, 0, 18, 0, WHITE), segment(0, -10, 0, 10, GREY, 1.5, True),
             segment(-x, -y, 0, 0, YELLOW, 9)]
    if share > 0.002:
        lines.append(segment(0, 0, x, -y, BLUE, 1 + 8 * share))
    if beta is not None:
        slope = math.radians(beta)
        lines.append(segment(0, 0, 10 * math.sin(slope), 10 * math.cos(slope), GREEN,
                             1 + 8 * (1 - share)))
    if critical is not None:
        edge = math.radians(critical)
        lines.append(segment(-10 * math.sin(edge), -10 * math.cos(edge), 0, 0, RED, 1.5, True))
    if critical is None:
        note = "Первая среда не плотнее второй: полного отражения не бывает ни при каком угле."
    elif beta is None:
        note = "Полное внутреннее отражение: преломлённого пучка нет, вся энергия возвращается."
    else:
        note = "Толщина линий показывает долю энергии. Красный пунктир — предельный угол."
    angles = np.linspace(0, 90, 721)
    curve = 100 * fresnel(n1, n2, angles)
    return Run(
        STILL, {"critical": critical, "beta": beta, "reflected": 100 * share},
        lines=lines, bodies=[point(-x, -y)],
        heatmaps=[Heatmap(np.array([[n1 - 1], [n2 - 1]]), (-18, 18), (-11, 11), (0, 5))],
        labels=[Label("среда 2", -14.5, 9), Label("среда 1", -14.5, -9.5)],
        curves=[Curve("отражённая доля, %", curve, BLUE, angles),
                Curve("прошедшая доля, %", 100 - curve, GREEN, angles)],
        curve_axis="угол падения α, °", marker=alpha, note=note, view=((-18, 18), (-11, 11)),
    )


# --- Double slit ---------------------------------------------------------------------------------

def slit_intensity(x: np.ndarray, wave: float, gap: float, width: float, distance: float,
                   slits: int) -> np.ndarray:
    """Intensity at ``x`` (mm); 1 is the centre of the pattern of a single slit.

    ``wave`` in nm, ``gap`` and ``width`` in mm, ``distance`` in m.
    """
    scale = x / (wave * 1e-3 * distance)  # x/(λL), 1/mm
    single = np.sinc(width * scale) ** 2
    return single * 4 * np.cos(math.pi * gap * scale) ** 2 if slits == 2 else single


def double_slit(p) -> Run:
    """Fraunhofer pattern of two slits on a distant screen, coordinates in millimetres."""
    slits = round(p["slits"])
    values = p["wave"], p["gap"], p["width"], p["distance"]
    wave, gap, width, distance = values
    unit = wave * 1e-3 * distance  # λL, mm²
    x = np.linspace(-30, 30, 2401)
    intensity = slit_intensity(x, *values, slits)
    curves = [Curve("интенсивность", intensity, YELLOW, x)]
    lines = []
    if slits == 2:
        curves.append(Curve("сумма двух щелей без интерференции",
                            2 * slit_intensity(x, *values, 1), GREY, x))
        spacing = unit / gap
        lines = [segment(0, -11.5, spacing, -11.5, GREEN, 4)]
        note = ("Зелёный отрезок под экраном равен расстоянию между соседними светлыми полосами. "
                "Интенсивность 1 — центр картины от одной щели.")
    else:
        spacing = None
        note = "Открыта одна щель: полосы исчезли, осталось широкое дифракционное пятно."
    return Run(
        STILL, {"spacing": spacing, "spot": 2 * unit / width},
        lines=lines, heatmaps=[Heatmap(np.sqrt(np.tile(intensity, (2, 1))), (-30, 30), (-9, 9), (0, 2))],
        curves=curves, curve_axis="координата на экране x, мм", note=note,
        view=((-30, 30), (-13, 10)),
    )


# --- Prism ---------------------------------------------------------------------------------------

# Sellmeier coefficients (B₁, B₂, B₃), (C₁, C₂, C₃) in µm² from the glass catalogues.
GLASSES = (
    ("кварцевое стекло", (0.6961663, 0.4079426, 0.8974794), (0.0684043**2, 0.1162414**2, 9.896161**2)),
    ("крон BK7", (1.03961212, 0.231792344, 1.01046945), (0.00600069867, 0.0200179144, 103.560653)),
    ("флинт F2", (1.34533359, 0.209073176, 0.937357162), (0.00997743871, 0.0470450767, 111.886764)),
    ("тяжёлый флинт SF10", (1.62153902, 0.256287842, 1.64447552),
     (0.0122241457, 0.0595736775, 147.468793)),
)
SPECTRUM = ((400, "#8a5cff"), (440, "#5b6bff"), (480, "#35b6ff"), (510, "#3fe39a"), (550, "#9be84a"),
            (580, "#ffe14d"), (610, "#ffab3d"), (650, "#ff6a4a"), (700, "#e0463c"))


def glass_index(glass: int, wave) -> np.ndarray:
    """Refractive index for a wavelength in nanometres."""
    square = (np.asarray(wave, float) / 1000) ** 2
    _, strengths, poles = GLASSES[glass]
    return np.sqrt(1 + sum(b * square / (square - c) for b, c in zip(strengths, poles)))


def prism_angles(n, apex: float, alpha: float):
    """Inner angle, exit angle and deviation in degrees; NaN for total reflection."""
    first = np.degrees(np.arcsin(math.sin(math.radians(alpha)) / n))
    sine = n * np.sin(np.radians(apex - first))
    out = np.where(np.abs(sine) < 1, np.degrees(np.arcsin(np.clip(sine, -1, 1))), np.nan)
    return first, out, alpha + out - apex


def prism(p) -> Run:
    """White beam through a prism; the length of a face is 1."""
    glass, apex, alpha, wave = round(p["glass"]), p["apex"], p["alpha"], p["wave"]
    n = float(glass_index(glass, wave))
    deviation = float(prism_angles(n, apex, alpha)[2])
    half = math.radians(apex / 2)
    left, right = np.array([-math.sin(half), -math.cos(half)]), np.array([math.sin(half), -math.cos(half)])
    entry = 0.5 * left
    # Directions as angles above the horizontal; the inner normal of the left face looks down.
    incoming = math.radians(alpha - apex / 2)
    start = entry - 1.3 * np.array([math.cos(incoming), math.sin(incoming)])
    lines = [Line(np.array([0, left[0], right[0], 0]), np.array([0, left[1], right[1], 0]), WHITE, 3),
             segment(*start, *entry, WHITE, 4)]
    blocked = 0

    def trace(index, color, thick, dash=False):
        nonlocal blocked
        first, out, turn = (float(v) for v in prism_angles(index, apex, alpha))
        leave = 0.5 * math.cos(math.radians(first)) / math.cos(math.radians(apex - first)) * right
        lines.append(segment(*entry, *leave, color, thick, dash))
        if math.isnan(out):
            blocked += 1
            return
        way = incoming - math.radians(turn)
        end = leave + 4.2 * np.array([math.cos(way), math.sin(way)])
        lines.append(segment(*leave, *end, color, thick, dash))

    for value, color in SPECTRUM:
        trace(float(glass_index(glass, value)), color, 2.5)
    trace(n, WHITE, 2, True)
    grid = np.linspace(400, 700, 301)
    curve = prism_angles(glass_index(glass, grid), apex, alpha)[2]
    if blocked == len(SPECTRUM) + 1:
        note = "Все цвета испытывают полное внутреннее отражение на второй грани. Увеличьте угол падения."
        curves = [Curve("показатель преломления", glass_index(glass, grid), BLUE, grid)]
    else:
        note = "Белый пунктир — выбранная длина волны. " + (
            "Часть спектра не выходит: полное отражение на второй грани." if blocked else
            "Углы на рисунке настоящие, без увеличения.")
        curves = [Curve("отклонение луча δ, °", curve, YELLOW, grid)]
    ends = float(curve[0]), float(curve[-1])
    return Run(
        STILL, {"delta": None if math.isnan(deviation) else deviation, "n": n,
                "spread": None if math.isnan(ends[0] + ends[1]) else ends[0] - ends[1]},
        lines=lines, curves=curves, curve_axis="длина волны, нм", marker=wave, note=note,
    )


N1, N2 = Quantity("n1", "n₁"), Quantity("n2", "n₂")
ALPHA = Quantity("alpha", "α", "°")
CENTIMETRES = ("x, см", "y, см")

EXPERIMENTS = (
    Experiment(
        "optics.light-rays",
        "Выяснить, от чего зависят размеры тени и полутени, и проверить прямолинейность распространения света.",
        ("Установите диаметр лампы 4 см, картонного диска 8 см, расстояние от лампы до диска 25 см.",
         "Отодвигайте экран от диска: от 5 до 50 см. Записывайте ширину полутени w. Нужно не меньше шести измерений.",
         "Постройте график w от b. Прямая через начало координат означает, что w во столько же раз больше, во сколько дальше экран.",
         "Сравните наклон прямой с отношением D/a.",
         "Уменьшите лампу до нуля и посмотрите, что станет с полутенью. Затем сделайте лампу больше диска и найдите, где исчезает полная тень."),
        (Quantity("source", "D", "см"), Quantity("disc", "d", "см"), Quantity("a", "a", "см"),
         Quantity("b", "b", "см"), Quantity("umbra", "полная тень", "см", 0.01),
         Quantity("outer", "тень с полутенью", "см", 0.01), Quantity("strip", "полутень w", "см", 0.015)),
        "Как ширина полутени зависит от расстояния до экрана и размера лампы? Почему отсюда следует, что лучи прямые?",
        (("b", "x"), ("strip", "x")),
        (Parameter("source", "Диаметр лампы D", "см", 0, 12, 4, 0.5),
         Parameter("disc", "Диаметр диска d", "см", 2, 12, 8, 0.5),
         Parameter("a", "От лампы до диска a", "см", 15, 50, 25, 1),
         Parameter("b", "От диска до экрана b", "см", 5, 50, 25, 1)),
        shadow, axis_labels=CENTIMETRES,
    ),
    Experiment(
        "optics.mirrors",
        "Проверить закон отражения и найти, где находится изображение в плоском зеркале.",
        ("Поставьте глаз на высоту 40 см. Запишите угол падения i и угол отражения r.",
         "Меняйте высоту глаза и расстояния. Убедитесь, что углы остаются равными в пределах погрешности.",
         "Меняйте расстояние d от свечи до зеркала и записывайте расстояние d′ от зеркала до изображения. Нужно 5–6 измерений.",
         "Постройте график d′ от d и найдите его наклон.",
         "Посмотрите на нижний график: он показывает длину пути света через разные точки зеркала. Какую точку «выбирает» свет?"),
        (Quantity("d", "d", "см"), Quantity("e", "глаз — зеркало", "см"), Quantity("h", "высота глаза", "см"),
         Quantity("i", "i", "°", 0.01), Quantity("r", "r", "°", 0.01),
         Quantity("image", "d′", "см", 0.01), Quantity("path", "путь света", "см", 0.005)),
        "Равны ли углы i и r? Чему равен наклон прямой и что он говорит о положении изображения?",
        (("d", "x"), ("image", "x")),
        (Parameter("d", "От свечи до зеркала d", "см", 10, 60, 30, 1),
         Parameter("e", "От глаза до зеркала", "см", 20, 80, 50, 1),
         Parameter("h", "Высота глаза", "см", 0, 55, 40, 1)),
        flat_mirror, axis_labels=CENTIMETRES,
    ),
    Experiment(
        "optics.refraction",
        "Найти величину, которая остаётся постоянной при преломлении, и измерить показатель преломления.",
        ("Направьте луч из воздуха в стекло. Меняйте угол падения от 10° до 80° и записывайте α, β и полухорды a и b.",
         "Проверьте, постоянно ли отношение углов α/β.",
         "Постройте график a от b. Наклон прямой — показатель преломления второй среды относительно первой.",
         "Повторите для воды и алмаза.",
         "Поменяйте среды местами. Куда теперь отклоняется луч? При каком угле преломлённый луч пропадает?"),
        (N1, N2, ALPHA, Quantity("beta", "β", "°", 0.005), Quantity("a", "a", "см", 0.005),
         Quantity("b", "b", "см", 0.005)),
        "Какое отношение постоянно: углов или полухорд? Чему оно равно для каждой пары сред?",
        (("b", "x"), ("a", "x")),
        (Parameter("n1", "Первая среда (сверху)", "", 1, 2.42, 1.0, 0.01, MEDIA),
         Parameter("n2", "Вторая среда (снизу)", "", 1, 2.42, 1.5, 0.01, MEDIA),
         Parameter("alpha", "Угол падения α", "°", 0, 85, 50, 1)),
        refraction, axis_labels=CENTIMETRES,
    ),
    Experiment(
        "optics.eye",
        "Найти дальнюю точку близорукого глаза и подобрать линзу, которая исправит зрение.",
        ("Дан глаз, которому нужна поправка −4 дптр. Уберите линзу, запас аккомодации поставьте 0, зрачок 4 мм.",
         "Меняйте расстояние до предмета от 30 до 150 см. Записывайте размер пятна на сетчатке.",
         "Постройте график размера пятна от 1/d. Продолжите прямую до пересечения с горизонтальной осью: там пятно исчезает. Это дальняя точка глаза.",
         "Установите предмет на 500 см и подберите линзу с самым маленьким пятном. Сравните её силу с 1/d дальней точки в метрах.",
         "Верните запас аккомодации 8 дптр. Какие предметы глаз теперь видит резко без линзы и с линзой?",
         "Не меняя остального, сузьте зрачок до 2 мм. Почему близорукие люди щурятся?"),
        (Quantity("error", "нужная поправка", "дптр"), Quantity("reserve", "запас аккомодации", "дптр"),
         Quantity("lens", "линза", "дптр"), Quantity("pupil", "зрачок", "мм"), Quantity("d", "d", "см"),
         Quantity("spot", "пятно", "мкм", 0.01), Quantity("focus", "фокус от хрусталика", "мм", 0.002)),
        "На каком расстоянии дальняя точка глаза? Какая линза нужна и как её сила связана с этим расстоянием?",
        (("d", "1/x"), ("spot", "x")),
        (Parameter("error", "Нужная поправка (− близорукость, + дальнозоркость)", "дптр", -6, 4, -4, 0.5),
         Parameter("reserve", "Запас аккомодации", "дптр", 0, 10, 0, 0.5),
         Parameter("lens", "Контактная линза", "дптр", -8, 6, 0, 0.5),
         Parameter("d", "Расстояние до предмета", "см", 10, 500, 60, 1),
         Parameter("pupil", "Диаметр зрачка", "мм", 2, 8, 4, 0.5)),
        eye, axis_labels=("x, мм", "y, мм"),
    ),
    Experiment(
        "optics.thin-lens",
        "Проверить формулу тонкой линзы и определить фокусное расстояние по измерениям d и f.",
        ("Возьмите собирающую линзу с фокусным расстоянием 10 см.",
         "Меняйте расстояние d от 12 до 60 см и записывайте расстояние f до изображения. Нужно не меньше шести измерений.",
         "Постройте график 1/f от 1/d. Проверьте, что наклон равен −1, и найдите F по отрезку на вертикальной оси.",
         "Подвиньте предмет ближе фокуса. Что означает отрицательное f?",
         "Замените линзу рассеивающей. Можно ли при каком-нибудь d получить действительное изображение?"),
        (Quantity("d", "d", "см"), Quantity("h", "h", "см"), Quantity("f", "f", "см", 0.01),
         Quantity("gain", "увеличение", "", 0.01)),
        "Чему равны наклон прямой и фокусное расстояние? При каких d изображение увеличенное?",
        (("d", "1/x"), ("f", "1/x")),
        (Parameter("kind", "Линза", "", -1, 1, 1, 1, (("собирающая", 1.0), ("рассеивающая", -1.0))),
         Parameter("focal", "Модуль фокусного расстояния", "см", 5, 20, 10, 0.5),
         Parameter("d", "Расстояние до предмета d", "см", 4, 60, 25, 0.5),
         Parameter("h", "Высота предмета", "см", 1, 6, 4, 0.5)),
        thin_lens, axis_labels=CENTIMETRES,
    ),
    Experiment(
        "optics.total-reflection",
        "Измерить предельный угол для разных веществ и проследить, как энергия делится между отражённым и прошедшим пучками.",
        ("Пусть свет идёт из стекла (n₁ = 1,5) в воздух (n₂ = 1). Увеличивайте угол падения и следите за долей отражённого света.",
         "Найдите угол, с которого отражается 100 %, и сравните его с предельным углом в таблице.",
         "Меняйте n₁ от 1,3 до 2,4 при n₂ = 1 и записывайте предельный угол. Нужно не меньше шести измерений.",
         "Постройте график sin α₀ от 1/n₁. Наклон прямой равен n₂.",
         "Сделайте n₂ больше n₁. Почему опыт больше не получается?"),
        (N1, N2, ALPHA, Quantity("critical", "предельный угол α₀", "°", 0.005),
         Quantity("beta", "β", "°", 0.005), Quantity("reflected", "отражено", "%", 0.01)),
        "Подтвердили ли измерения формулу sin α₀ = n₂/n₁? Плавно или скачком исчезает прошедший пучок?",
        (("n1", "1/x"), ("critical", "sin x°")),
        (Parameter("n1", "Показатель преломления n₁ (снизу)", "", 1.3, 2.5, 1.5, 0.01),
         Parameter("n2", "Показатель преломления n₂ (сверху)", "", 1, 1.6, 1, 0.01),
         Parameter("alpha", "Угол падения α", "°", 0, 89, 35, 0.5)),
        total_reflection, axis_labels=CENTIMETRES,
    ),
    Experiment(
        "optics.wave-optics",
        "Измерить длину световой волны в опыте Юнга.",
        ("Откройте обе щели. Расстояние между ними 0,2 мм, до экрана 2 м, длина волны 600 нм.",
         "Меняйте расстояние до экрана от 1 до 3 м и записывайте период полос Δx.",
         "Постройте график Δx от L. Наклон прямой, умноженный на d, даёт длину волны. Следите за единицами: Δx и d в миллиметрах, L в метрах.",
         "Меняйте длину волны, затем расстояние между щелями. Как отзывается период полос?",
         "Закройте одну щель. В каких точках экрана от этого стало светлее?"),
        (Quantity("wave", "λ", "нм"), Quantity("gap", "d", "мм"), Quantity("width", "ширина щели", "мм"),
         Quantity("distance", "L", "м"), Quantity("spacing", "Δx", "мм", 0.01),
         Quantity("spot", "центральное пятно", "мм", 0.02)),
        "Какая длина волны получилась? Почему при закрытой щели в тёмных полосах становится светлее?",
        (("distance", "x"), ("spacing", "x")),
        (Parameter("slits", "Открыто", "", 1, 2, 2, 1, (("две щели", 2.0), ("одна щель", 1.0))),
         Parameter("wave", "Длина волны λ", "нм", 400, 700, 600, 10),
         Parameter("gap", "Расстояние между щелями d", "мм", 0.1, 0.5, 0.2, 0.01),
         Parameter("width", "Ширина каждой щели", "мм", 0.02, 0.08, 0.04, 0.01),
         Parameter("distance", "Расстояние до экрана L", "м", 1, 3, 2, 0.1)),
        double_slit, axis_labels=("x, мм", "высота, мм"),
    ),
    Experiment(
        "optics.dispersion",
        "Измерить зависимость показателя преломления стекла от длины волны.",
        ("Выберите крон, преломляющий угол 60°, угол падения 50°.",
         "Меняйте длину волны от 400 до 700 нм и записывайте отклонение δ и показатель преломления n. Нужно 6–7 измерений.",
         "Постройте график n от 1/λ². Насколько хорошо точки ложатся на прямую (формула Коши)?",
         "Подберите угол падения, при котором отклонение наименьшее. Сравните углы до и после призмы.",
         "Замените крон тяжёлым флинтом (угол падения около 65°) и сравните ширину спектра.",),
        (Quantity("apex", "A", "°"), ALPHA, Quantity("wave", "λ", "нм"),
         Quantity("delta", "δ", "°", 0.001), Quantity("n", "n", "", 0.0003),
         Quantity("spread", "ширина спектра", "°", 0.01)),
        "Какой цвет преломляется сильнее? Во сколько раз флинт растягивает спектр сильнее крона?",
        (("wave", "1/x²"), ("n", "x")),
        (Parameter("glass", "Материал призмы", "", 0, 3, 1, 1,
                   tuple((item[0], float(i)) for i, item in enumerate(GLASSES))),
         Parameter("apex", "Преломляющий угол A", "°", 30, 60, 60, 1),
         Parameter("alpha", "Угол падения α", "°", 35, 80, 50, 1),
         Parameter("wave", "Длина волны λ", "нм", 400, 700, 550, 10)),
        prism, axis_labels=("x, длины грани", "y, длины грани"),
    ),
)

"""Experiments of astrophysics: planets, stars, galaxies and the whole Universe."""
from functools import lru_cache
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap,
    Label, Line, Parameter, Quantity, Run,
)
from .university import solve_kepler

NEWTON = 6.674e-11            # m³/(kg·s²)
LIGHT = 299_792.458           # km/s
SUN_MASS, SUN_RADIUS = 1.989e30, 6.957e8   # kg, m
SUN_TEMPERATURE = 5772.0      # K
EARTH_KM = 6371.0
AU_PER_YEAR = 4.74047         # km/s
HUBBLE_TIME = 977.8           # Gyr for H₀ = 1 km/(s·Mpc)

CIRCLE = np.linspace(0, 2 * math.pi, 121)


def comma(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def ring(radius: float, x: float = 0.0, y: float = 0.0, **style) -> Line:
    return Line(x + radius * np.cos(CIRCLE), y + radius * np.sin(CIRCLE), **style)


# Name, semi-major axis (AU), eccentricity, longitude of perihelion (°), direction of motion.
SOLAR_BODIES = (
    ("Меркурий", 0.387, 0.206, 77, 1), ("Венера", 0.723, 0.007, 132, 1), ("Земля", 1.000, 0.017, 103, 1),
    ("Марс", 1.524, 0.093, 336, 1), ("Церера", 2.77, 0.079, 154, 1), ("Юпитер", 5.20, 0.049, 14, 1),
    ("Сатурн", 9.58, 0.056, 93, 1), ("Уран", 19.2, 0.047, 173, 1), ("Нептун", 30.1, 0.009, 48, 1),
    ("Плутон", 39.5, 0.249, 224, 1), ("Комета Галлея", 17.8, 0.967, 170, -1),
)


def solar_system(p) -> Run:
    """Kepler motion of a chosen body together with its neighbours closer to the star."""
    mass = p["mass"]
    chosen = round(p["body"])
    name, a, e = SOLAR_BODIES[chosen][:3]
    period = math.sqrt(a**3 / mass)
    t = np.linspace(0, period, 1201)
    farthest = a * (1 + e)

    def orbit(index, turn):
        """Heliocentric coordinates for a fraction of the period counted from perihelion."""
        _, axis, ecc, perihelion, way = SOLAR_BODIES[index]
        u = solve_kepler(2 * math.pi * (turn % 1), ecc)
        x, y = axis * (np.cos(u) - ecc), way * axis * math.sqrt(1 - ecc**2) * np.sin(u)
        c, s = math.cos(math.radians(perihelion)), math.sin(math.radians(perihelion))
        return x * c - y * s, x * s + y * c

    bodies, lines, labels = [Body(0 * t, 0 * t, "#fff0a8", 20)], [], []
    neighbours = [i for i, item in enumerate(SOLAR_BODIES)
                  if 0.3 * a <= item[1] <= 1.05 * farthest and item[0] != "Комета Галлея"]
    loop = np.linspace(0, 1, 721)
    for index in {*neighbours, chosen}:
        x, y = orbit(index, loop)
        mine = index == chosen
        lines.append(Line(x, y, BLUE if mine else "#4a5e80", 2 if mine else 1.2))
        x, y = orbit(index, t / math.sqrt(SOLAR_BODIES[index][1]**3 / mass) + 0.37 * (index - chosen))
        bodies.append(Body(x, y, YELLOW if mine else GREY, 16 if mine else 9))
    u = solve_kepler(2 * math.pi * t / period, e)
    r = a * (1 - e * np.cos(u))
    speed = 2 * math.pi * AU_PER_YEAR * np.sqrt(mass * (2 / r - 1 / a))
    # Length of the ellipse in units of 2πa; the mean over a full turn converges very fast.
    turn = np.linspace(0, 2 * math.pi, 1000, endpoint=False)
    stretch = float(np.sqrt(1 - (e * np.cos(turn)) ** 2).mean())
    shown = [i for i in {*neighbours, chosen} if SOLAR_BODIES[i][1] > 0.25 * farthest or i == chosen]
    for index in shown:
        x, y = orbit(index, loop)
        side = 1 if index == chosen else -1
        place = int(np.argmax(np.hypot(x, y) if SOLAR_BODIES[index][2] > 0.5 else side * y))
        gap = side * (0.16 if SOLAR_BODIES[index][2] > 0.5 else 0.07) * farthest
        labels.append(Label(SOLAR_BODIES[index][0], x[place], y[place] + gap,
                            YELLOW if index == chosen else "#a5b5ce"))
    return Run(
        t, {"a": a, "T": period, "v": 2 * math.pi * AU_PER_YEAR * math.sqrt(mass / a) * stretch,
            "rmin": r.min(), "rmax": r.max()},
        bodies=bodies, lines=lines, labels=labels,
        curves=[Curve("скорость, км/с", speed, YELLOW)], curve_axis="t, лет",
        note=f"{name}: время показа — один оборот. Орбиты в масштабе, Солнце и планеты увеличены, "
             "наклоны орбит не показаны.",
        view=((-1.75 * farthest, 1.75 * farthest), (-1.16 * farthest, 1.16 * farthest)), playback=10,
    )


# Effective temperature (K) and lg(L/L☉) of typical main-sequence stars.
MAIN_SEQUENCE = np.array([
    (35000, 5.0), (31400, 4.65), (20600, 3.43), (15700, 2.7), (9700, 1.45), (7200, 0.85),
    (5772, 0.0), (5270, -0.35), (4440, -0.76), (3850, -1.15), (3200, -2.1), (2800, -3.0), (2500, -3.4),
])
FAMOUS = (("Солнце", 5772, 0.0), ("Сириус A", 9900, 1.4), ("Ригель", 12100, 5.1),
          ("Бетельгейзе", 3600, 5.0), ("Альдебаран", 3900, 2.64), ("Сириус B", 25000, -1.6),
          ("Проксима", 3000, -2.8))
STAR_COLORS = ((2500, "#ff9f46"), (3000, "#ffb46b"), (4000, "#ffd1a3"), (5000, "#ffe4ce"),
               (6000, "#fff3ef"), (7000, "#f5f3ff"), (10000, "#ccdbff"), (20000, "#abc6ff"),
               (35000, "#9bbcff"))


def star_color(temperature: float) -> str:
    """Approximate visible colour of a black body."""
    knots = [t for t, _ in STAR_COLORS]
    parts = [np.interp(temperature, knots, [int(c[i:i + 2], 16) for _, c in STAR_COLORS])
             for i in (1, 3, 5)]
    return "#" + "".join(f"{round(float(v)):02x}" for v in parts)


def black_body(wave_nm: np.ndarray, temperature: float) -> np.ndarray:
    """Spectral flux of a black body in terms of its maximum."""
    ratio = 1.438777e7 / (wave_nm * temperature)
    return (ratio / 4.965114) ** 5 * (math.exp(4.965114) - 1) / np.expm1(ratio)


def star(p) -> Run:
    """Luminosity by the Stefan–Boltzmann law and the place on the Hertzsprung–Russell diagram."""
    temperature, radius = p["T"], 10 ** p["lgR"]
    luminosity = radius**2 * (temperature / SUN_TEMPERATURE) ** 4
    lg_t, lg_l = math.log10(temperature), math.log10(luminosity)
    color = star_color(temperature)
    waves = np.linspace(100, 2000, 400)
    edges = np.array([4.62, 3.32])
    lines = [Line(-np.log10(MAIN_SEQUENCE[:, 0]), MAIN_SEQUENCE[:, 1], BLUE, 5)]
    labels = [Label("главная последовательность", -3.97, 3.4, BLUE)]
    for size in (-2, 0, 2):
        lines.append(Line(-edges, 2 * size + 4 * (edges - math.log10(SUN_TEMPERATURE)), "#4a5e80", 1.2, True))
    for text, size, at in (("0,01 R☉", -2, 4.55), ("1 R☉", 0, 4.55), ("100 R☉", 2, 4.5)):
        labels.append(Label(text, -at, 2 * size + 4 * (at - math.log10(SUN_TEMPERATURE)) + 0.35, GREY))
    for name, t, level in FAMOUS:
        side = -0.45 if name in ("Солнце", "Проксима", "Сириус B") else 0.45
        labels.append(Label(name, -math.log10(t), level + side, "#a5b5ce"))
    on_sequence = np.interp(lg_t, np.log10(MAIN_SEQUENCE[::-1, 0]), MAIN_SEQUENCE[::-1, 1])
    kind = ("Рядом с главной последовательностью." if abs(lg_l - on_sequence) < 0.6 else
            "Область белых карликов." if radius < 0.03 else
            "Звезда больше и ярче звёзд главной последовательности той же температуры: гигант или сверхгигант."
            if lg_l > on_sequence else "Ниже главной последовательности: таких звёзд почти нет.")
    return Run(
        STILL, {"R": radius, "L": luminosity, "wave": 2.897772e6 / temperature},
        bodies=[Body(STILL - lg_t, STILL + lg_l, color, round(14 + 5 * (p["lgR"] + 2.1)))],
        lines=lines, clouds=[Cloud(np.array([-math.log10(t) for _, t, _ in FAMOUS]),
                                   np.array([level for _, _, level in FAMOUS]), WHITE, 7)],
        labels=labels,
        curves=[Curve("спектр звезды (в долях максимума)", black_body(waves, temperature), color, waves),
                Curve("спектр Солнца", black_body(waves, SUN_TEMPERATURE), GREY, waves),
                Curve("границы видимого света", np.array([0, 1, np.nan, 0, 1]), VIOLET,
                      np.array([400, 400, 400, 750, 750.]))],
        curve_axis="длина волны, нм", marker=2.897772e6 / temperature, note=kind,
        view=((-4.65, -3.3), (-6.5, 7.5)),
    )


HUBBLE, MATTER = 70.0, 0.3
H_ALPHA, H_BETA = 656.28, 486.13


def flat_scale(ahead: np.ndarray) -> np.ndarray:
    """Scale factor of the flat Universe with matter and Λ, ``ahead`` billion years from now."""
    rate = 1.5 * math.sqrt(1 - MATTER) * HUBBLE / HUBBLE_TIME
    now = math.asinh(math.sqrt((1 - MATTER) / MATTER))
    return (np.sinh(now + rate * ahead) / math.sinh(now)) ** (2 / 3)


def hubble_law(p) -> Run:
    """Redshift of a galaxy: expansion plus its own motion along the line of sight."""
    distance, own = p["d"], p["own"]
    velocity = HUBBLE * distance + own
    shift = velocity / LIGHT
    t = np.linspace(0, 8, 240)
    scale = flat_scale(t)
    rng = np.random.default_rng(7)
    gx, gy = rng.uniform(-650, 650, 170), rng.uniform(-400, 400, 170)
    far = np.hypot(gx, gy) > 45
    gx, gy = gx[far], gy[far]
    angle = math.radians(25)
    x, y = distance * math.cos(angle) * scale, distance * math.sin(angle) * scale
    waves = np.linspace(450, 750, 1200)

    def spectrum(z):
        return (0.15 + 0.85 * np.exp(-((waves / (1 + z) - H_ALPHA) / 1.8) ** 2)
                + 0.35 * np.exp(-((waves / (1 + z) - H_BETA) / 1.8) ** 2))

    magnitude = -19.3 + 5 * math.log10(distance) + 25
    return Run(
        t, {"dist": distance, "wave": H_ALPHA * (1 + shift), "v": velocity},
        bodies=[Body(0 * t, 0 * t, BLUE, 16), Body(x, y, YELLOW, 16)],
        lines=[Line(np.column_stack([0 * t, x]), np.column_stack([0 * t, y]), YELLOW, 1.5, True)],
        clouds=[Cloud(gx * scale[:, None], gy * scale[:, None], "#8fa3c6", 5)],
        labels=[Label("наша Галактика", 0, -32, BLUE)],
        curves=[Curve("спектр галактики", spectrum(shift), YELLOW, waves),
                Curve("лабораторный спектр водорода", spectrum(0) - 0.12, GREY, waves)],
        curve_axis="длина волны, нм", marker=H_ALPHA * (1 + shift),
        note=f"Сверхновая типа Ia в этой галактике имела бы блеск {comma(magnitude, 1)}ᵐ — по нему и находят "
             "расстояние. На установке показаны ближайшие 8 млрд лет расширения.",
        view=((-640, 640), (-390, 390)), playback=7,
    )


@lru_cache(maxsize=256)
def lane_emden(n: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve θ'' + 2θ'/ξ + θⁿ = 0 up to the first zero; returns ξ, θ and −θ'."""
    def slope(xi, theta, w):  # w = −ξ²·θ'
        return -w / xi**2, xi**2 * max(theta, 0.0) ** n

    def step(xi, theta, w, h):
        a1, b1 = slope(xi, theta, w)
        a2, b2 = slope(xi + h / 2, theta + h / 2 * a1, w + h / 2 * b1)
        a3, b3 = slope(xi + h / 2, theta + h / 2 * a2, w + h / 2 * b2)
        a4, b4 = slope(xi + h, theta + h * a3, w + h * b3)
        return xi + h, theta + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4), w + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)

    xi = 0.01
    state = (xi, 1 - xi**2 / 6 + n * xi**4 / 120, xi**3 / 3 - n * xi**5 / 30)
    path = [(0.0, 1.0, 0.0), state]
    while True:
        xi, theta, w = state
        new = step(*state, 0.008 * (1 + xi))
        if new[1] <= 0:
            break
        path.append(state := new)
    for _ in range(6):  # Newton's method for the surface
        xi, theta, w = state
        state = step(*state, theta * xi**2 / w)
    path.append((state[0], 0.0, state[2]))
    xi, theta, w = np.array(path).T
    return xi, theta, np.divide(w, xi**2, out=np.zeros_like(xi), where=xi > 0)


def polytrope(p) -> Run:
    """Equilibrium of a gas sphere with P = K·ρ^(1 + 1/n)."""
    n, mass, radius = p["n"], p["M"] * SUN_MASS, p["R"] * SUN_RADIUS
    xi, theta, slope = lane_emden(n)
    surface, edge = xi[-1], slope[-1]
    concentration = surface / (3 * edge)
    mean = mass / (4 / 3 * math.pi * radius**3)
    pressure = NEWTON * mass**2 / (4 * math.pi * (n + 1) * edge**2 * radius**4)
    mu, gas = 0.61, 8.314
    central = concentration * mean
    temperature = pressure * mu * 1e-3 / (central * gas)
    r = np.linspace(0, 1, 300)
    profile = np.interp(r, xi / surface, theta)
    density = np.where(profile > 0, profile, 0) ** n if n else np.ones_like(r)
    share = np.interp(r, xi / surface, xi**2 * slope) / (surface**2 * edge)
    half = float(np.interp(0.5, share, r))
    grid = np.linspace(-1, 1, 161)
    distance = np.hypot(*np.meshgrid(grid, grid))
    maps = [Heatmap(np.interp(distance, r, values, right=0.0), (shift - 1, shift + 1), (-1, 1), (0, 1))
            for values, shift in ((density, -1.25), (profile, 1.25))]
    return Run(
        STILL, {"ratio": concentration, "rho": central / 1000, "pc": pressure / 1e15, "tc": temperature / 1e6,
                "half": half},
        heatmaps=maps,
        lines=[ring(1, -1.25, color=WHITE, width=1.5), ring(1, 1.25, color=WHITE, width=1.5),
               ring(half, -1.25, color=GREEN, dash=True), ring(half, 1.25, color=GREEN, dash=True)],
        labels=[Label("плотность ρ/ρc", -1.25, 1.14), Label("температура T/Tc", 1.25, 1.14)],
        curves=[Curve("ρ/ρc", density, YELLOW, r), Curve("T/Tc = θ", profile, RED, r),
                Curve("доля массы внутри r", share, GREEN, r)],
        curve_axis="r/R", marker=half,
        note=f"Внутри зелёного пунктира — половина массы. ξ₁ = {comma(surface, 3)}. "
             "Температура рассчитана для идеального газа с μ = 0,61.",
        view=((-2.4, 2.4), (-1.1, 1.28)),
    )


# Units of length and mass for the ideal degenerate electron gas with μₑ = 1.
ELECTRON_MASS, NUCLEON, PLANCK, LIGHT_SI = 9.10938e-31, 1.660539e-27, 1.0545718e-34, 299_792_458.0
DENSITY = NUCLEON * (ELECTRON_MASS * LIGHT_SI / PLANCK) ** 3 / (3 * math.pi**2)  # ρ = DENSITY·μₑ·x³
DWARF_LENGTH = math.sqrt(ELECTRON_MASS * LIGHT_SI**2 / (NUCLEON * 4 * math.pi * NEWTON * DENSITY))
DWARF_MASS = 4 * math.pi * DENSITY * DWARF_LENGTH**3


@lru_cache(maxsize=1)
def dwarf_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Central x = p_F/(mₑc), mass (kg) and radius (m) of cold white dwarfs with μₑ = 1.

    With y = √(1 + x²) equilibrium reads dy/dr = −m/r², dm/dr = r²x³. The variable
    s, y = y₀ − (y₀ − 1)s², runs from 0 at the centre to exactly 1 at the surface.
    """
    x0 = np.geomspace(0.08, 300, 140)
    depth = x0**2 / (1 + np.sqrt(1 + x0**2))  # y₀ − 1 without cancellation

    def derivative(s, r, m):
        drop = depth * (1 - s**2)
        x3 = np.maximum(drop * (drop + 2), 0) ** 1.5
        dr = 2 * depth * s * r**2 / m
        return dr, r**2 * x3 * dr

    s = 1e-3
    r = np.sqrt(6 * depth / x0**3) * s
    m = x0**3 * r**3 / 3
    grid = s + (1 - s) * np.linspace(0, 1, 500)
    for a, b in zip(grid[:-1], grid[1:]):
        h = b - a
        r1, m1 = derivative(a, r, m)
        r2, m2 = derivative(a + h / 2, r + h / 2 * r1, m + h / 2 * m1)
        r3, m3 = derivative(a + h / 2, r + h / 2 * r2, m + h / 2 * m2)
        r4, m4 = derivative(b, r + h * r3, m + h * m3)
        r, m = r + h / 6 * (r1 + 2 * r2 + 2 * r3 + r4), m + h / 6 * (m1 + 2 * m2 + 2 * m3 + m4)
    return x0, m * DWARF_MASS, r * DWARF_LENGTH


def white_dwarf(p) -> Run:
    """Cold white dwarf: degenerate electrons hold it up to the Chandrasekhar mass."""
    mass, mu = p["M"], p["mu"]
    x0, masses, radii = dwarf_table()
    masses, radii = masses / mu**2 / SUN_MASS, radii / mu / 1e6  # M☉, thousand km
    limit = masses[-1]
    earth = EARTH_KM / 1000
    shown = masses < 0.9995 * limit
    lines = [ring(earth, -9, color=BLUE, width=3)]
    labels = [Label("Земля", -9, 0, BLUE)]
    curve_m = np.linspace(0.1, 1.6, 200)
    # Non-relativistic law R ∝ M^(−1/3) fixed by the lightest star of the table.
    slow = radii[0] * (masses[0] / curve_m) ** (1 / 3)
    results = dict.fromkeys(("R", "rho", "rhoc", "g"))
    if mass < masses[shown][-1]:
        radius = float(np.exp(np.interp(mass, masses, np.log(radii))))
        centre = float(np.exp(np.interp(mass, masses, np.log(x0))))
        mean = mass * SUN_MASS / (4 / 3 * math.pi * (radius * 1e6) ** 3)
        results = {"R": radius, "rho": mean / 1e9, "rhoc": DENSITY * mu * centre**3 / 1e9,
                   "g": NEWTON * mass * SUN_MASS / (radius * 1e6) ** 2 / 1e6}
        lines.append(ring(radius, 9, color=YELLOW, width=3))
        labels.append(Label("белый карлик", 9, radius + 1.4, YELLOW))
        note = (f"Электроны в центре: p/(mₑc) = {comma(centre, 2)}. "
                + ("Они ультрарелятивистские, звезда близка к пределу." if centre > 3 else
                   "Релятивистская поправка заметна." if centre > 0.5 else "Они почти нерелятивистские."))
    else:
        lines.append(ring(0.012, 9, color=RED, width=4))
        labels.append(Label("равновесия нет: коллапс", 9, 1.6, RED))
        note = "Масса больше предела Чандрасекара: давление электронов не удержит такую звезду."
    return Run(
        STILL, results, lines=lines, labels=labels,
        curves=[Curve("радиус, тыс. км", radii[shown], YELLOW, masses[shown]),
                Curve("без учёта теории относительности", slow, GREY, curve_m),
                Curve(f"предел Чандрасекара {comma(limit, 2)} M☉", np.array([0, 20.]), RED,
                      np.array([limit, limit]))],
        curve_axis="масса, M☉", marker=mass, note=note,
        view=((-28, 28), (-17, 18)),
    )


LEGENDRE = np.polynomial.legendre.leggauss(60)


def friedmann(p) -> Run:
    """Universe of dust and Λ. In conformal time a'' = Ωm/2 + Ωk·a + 2ΩΛ·a³ is regular at a = 0."""
    matter, dark, hubble = p["om"], p["ol"], p["h"]
    curvature = 1 - matter - dark
    unit = HUBBLE_TIME / hubble
    s = (LEGENDRE[0] + 1) / 2  # a = s²
    age = unit * float((LEGENDRE[1] / 2 * 2 * s**2
                        / np.sqrt(matter + curvature * s**2 + dark * s**6)).sum())
    closes = turns_back(matter, dark)
    horizon, largest, step = (200.0, math.inf, 0.01) if closes else (age + 30.0, 4.0, 0.01)
    a, rate, moment, path = 0.0, 0.0, 0.0, [(0.0, 0.0)]

    def slope(a, rate):
        return rate, matter / 2 + curvature * a + 2 * dark * a**3

    collapsed = False
    while moment < horizon and a < largest:
        h = step / max(1.0, a)
        left = -2 * rate / matter  # conformal time to the collapse, where a = Ωm·left²/4
        if 0 < left <= h and a < 0.01:
            moment += unit * matter * left**3 / 12
            path.append((moment, 0.0))
            collapsed = True
            break
        k1 = slope(a, rate)
        k2 = slope(a + h / 2 * k1[0], rate + h / 2 * k1[1])
        k3 = slope(a + h / 2 * k2[0], rate + h / 2 * k2[1])
        k4 = slope(a + h * k3[0], rate + h * k3[1])
        new = a + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        middle = a + h / 2 * k2[0]  # for ∫a dη by Simpson's rule
        moment += unit * h / 6 * (a + 4 * middle + new)
        rate += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        a = new
        path.append((moment, a))
    moments, scales = np.array(path).T
    t = np.linspace(0, min(horizon, moments[-1]), 500)
    # √a is much smoother than a next to the singularity a ~ t^(2/3).
    scale = np.interp(t ** (1 / 3), moments ** (1 / 3), np.sqrt(scales)) ** 2
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-3, 3, 260), rng.uniform(-1.8, 1.8, 260)
    straight = np.where(t >= age - unit, 1 + (t - age) / unit, np.nan)
    turning = matter * 0.5 - dark
    zoom = max(1.0, scale.max() / 2.5)
    fate = ("Расширение сменится сжатием." if closes else
            "Расширение никогда не прекратится" + (" и ускоряется." if turning < 0 else "."))
    shape = ("открытая (k = −1)" if curvature > 1e-9 else "закрытая (k = +1)" if curvature < -1e-9
             else "плоская (k = 0)")
    return Run(
        t, {"ok": curvature, "age": age, "q": turning, "life": float(moments[-1]) if collapsed else None},
        bodies=[Body(0 * t, 0 * t, YELLOW, 14)],
        clouds=[Cloud(x * scale[:, None], y * scale[:, None], BLUE, 6)],
        lines=[Line(np.array([-1, 1, 1, -1, -1]) * scale[:, None],
                    np.array([-1, -1, 1, 1, -1]) * scale[:, None], GREEN)],
        curves=[Curve("масштабный фактор a(t)", scale, YELLOW),
                Curve("сегодня, a = 1", np.where(np.abs(t - age) <= 6, 1.0, np.nan), GREY),
                Curve("касательная (время 1/H₀)", np.where(straight <= max(2.0, scale.max()), straight, np.nan),
                      GREEN)],
        curve_axis="время от Большого взрыва, млрд лет",
        note=f"Модель {shape}. {fate} Излучение не учтено.",
        view=((-3.4 * zoom, 3.4 * zoom), (-2 * zoom, 2 * zoom)), playback=9,
    )


def turns_back(matter: float, dark: float) -> bool:
    """Whether Ωm/a + Ωk + ΩΛ·a² vanishes for some a > 1."""
    if dark == 0:
        return matter > 1 + 1e-9
    lowest = max(1.0, (matter / (2 * dark)) ** (1 / 3))
    return matter / lowest + 1 - matter - dark + dark * lowest**2 < -1e-12


EXPERIMENTS = (
    Experiment(
        "astro.solar-system",
        "Выяснить, как период обращения планеты и её скорость зависят от расстояния до Солнца.",
        ("Оставьте массу звезды равной массе Солнца.",
         "Запишите в журнал данные не менее шести планет — от Меркурия до Нептуна.",
         "Постройте график T² от a³ и найдите наклон прямой.",
         "Добавьте Цереру, Плутон и комету Галлея. Ложатся ли они на ту же прямую?",
         "Измените массу звезды. Что стало с периодом Земли?"),
        (Quantity("a", "a", "а. е."), Quantity("mass", "M", "M☉"), Quantity("T", "T", "год", 0.01),
         Quantity("v", "v средняя", "км/с", 0.01), Quantity("rmin", "r мин", "а. е.", 0.01),
         Quantity("rmax", "r макс", "а. е.", 0.01)),
        "Чему равно отношение T²/a³ для тел Солнечной системы? Зависит ли период от вытянутости орбиты?",
        (("a", "x³"), ("T", "x²")),
        (Parameter("body", "Небесное тело", "", 0, len(SOLAR_BODIES) - 1, 2, 1,
                   tuple((item[0], float(i)) for i, item in enumerate(SOLAR_BODIES))),
         Parameter("mass", "Масса звезды", "M☉", 0.5, 2, 1, 0.1)),
        solar_system, axis_labels=("x, а. е.", "y, а. е."),
    ),
    Experiment(
        "astro.stars",
        "Выяснить, как светимость звезды зависит от её температуры и радиуса, и научиться находить звезду на диаграмме Герцшпрунга — Рассела.",
        ("Установите радиус, равный солнечному: lg(R/R☉) = 0.",
         "Меняйте температуру от 3000 до 30 000 К и записывайте светимость и длину волны максимума спектра.",
         "Постройте график ln L от ln T. Наклон прямой — показатель степени в законе Стефана — Больцмана.",
         "При постоянной температуре меняйте радиус и найдите показатель степени для R.",
         "Подберите параметры Сириуса B и Бетельгейзе: совместите звезду с точками на диаграмме."),
        (Quantity("T", "T", "К"), Quantity("R", "R", "R☉"), Quantity("L", "L", "L☉", 0.04),
         Quantity("wave", "λ макс", "нм", 0.01)),
        "Какие показатели степени получились? Почему красный сверхгигант ярче горячего белого карлика?",
        (("T", "ln x"), ("L", "ln x")),
        (Parameter("T", "Температура поверхности", "К", 2500, 35000, 5800, 100),
         Parameter("lgR", "Радиус: lg(R/R☉)", "", -2.1, 3, 0, 0.1)),
        star, equal_axes=False, axis_labels=("−lg T (горячие звёзды слева)", "lg(L/L☉)"),
    ),
    Experiment(
        "astro.galaxies",
        "Определить постоянную Хаббла по красным смещениям галактик.",
        ("Установите собственную скорость галактики 0.",
         "Меняйте расстояние от 20 до 300 Мпк и записывайте скорость удаления. Сделайте не менее шести измерений.",
         "Постройте график v от d. Наклон прямой — постоянная Хаббла.",
         "Проверьте одну из строк: v = c(λ − λ₀)/λ₀, где λ₀ = 656,3 нм.",
         "Установите собственную скорость −600 км/с. Для каких галактик она сильнее искажает результат?"),
        (Quantity("own", "v собств.", "км/с"), Quantity("dist", "d", "Мпк", 0.05),
         Quantity("wave", "λ (Hα)", "нм", 0.0001), Quantity("v", "v", "км/с", 0.01)),
        "Чему равна постоянная Хаббла? Почему её определяют по далёким галактикам?",
        (("dist", "x"), ("v", "x")),
        (Parameter("d", "Расстояние до галактики", "Мпк", 5, 300, 100, 5),
         Parameter("own", "Собственная скорость галактики", "км/с", -600, 600, 0, 50)),
        hubble_law, axis_labels=("Мпк", "Мпк"),
    ),
    Experiment(
        "astro.stellar-structure",
        "Исследовать равновесие газового шара и оценить условия в центре звезды.",
        ("Установите n = 3, M = 1 M☉, R = 1 R☉ — модель Эддингтона для Солнца. Запишите температуру и давление в центре (1 ППа = 10¹⁵ Па).",
         "Меняйте радиус при постоянной массе и постройте график T в центре от 1/R.",
         "Верните R = 1 R☉ и выясните, как давление в центре зависит от массы.",
         "Меняйте индекс n от 0 до 4,5 и следите за отношением плотности в центре к средней."),
        (Quantity("n", "n"), Quantity("M", "M", "M☉"), Quantity("R", "R", "R☉"),
         Quantity("ratio", "ρc/ρср", "", 0.01), Quantity("rho", "ρc", "г/см³", 0.01),
         Quantity("pc", "Pc", "ППа", 0.01), Quantity("tc", "Tc", "млн К", 0.01),
         Quantity("half", "r полумассы/R", "", 0.01)),
        "Что происходит с температурой в центре, когда звезда сжимается? Как это связано с отрицательной теплоёмкостью звезды?",
        (("R", "1/x"), ("tc", "x")),
        (Parameter("n", "Индекс политропы n", "", 0, 4.5, 3, 0.1),
         Parameter("M", "Масса", "M☉", 0.1, 20, 1, 0.1),
         Parameter("R", "Радиус", "R☉", 0.1, 10, 1, 0.1)),
        polytrope, axis_labels=("в радиусах звезды", ""),
    ),
    Experiment(
        "astro.compact-objects",
        "Получить зависимость радиуса белого карлика от массы и найти предельную массу.",
        ("Выберите углеродно-кислородный состав.",
         "Для масс от 0,1 до 0,3 M☉ запишите радиусы и постройте график ln R от ln M. Сравните наклон с −1/3 — предсказанием без учёта теории относительности.",
         "Увеличивайте массу дальше. С какой массы точки уходят от прямой?",
         "Найдите наибольшую массу, при которой равновесие ещё существует.",
         "Повторите для железного ядра."),
        (Quantity("mu", "μₑ"), Quantity("M", "M", "M☉"), Quantity("R", "R", "тыс. км", 0.01),
         Quantity("rho", "ρ средняя", "т/см³", 0.02), Quantity("rhoc", "ρ в центре", "т/см³", 0.02),
         Quantity("g", "g", "млн м/с²", 0.02)),
        "Почему более тяжёлый белый карлик меньше? Отчего при некоторой массе радиус обращается в нуль?",
        (("M", "ln x"), ("R", "ln x")),
        (Parameter("M", "Масса", "M☉", 0.1, 1.6, 0.6, 0.02),
         Parameter("mu", "Состав", "", 2, 56 / 26, 2, 1,
                   (("Гелий, углерод, кислород: μₑ = 2", 2.0), ("Железо: μₑ = 56/26", 56 / 26)))),
        white_dwarf, axis_labels=("тыс. км", "тыс. км"),
    ),
    Experiment(
        "astro.cosmology",
        "Исследовать, как состав Вселенной определяет её возраст и судьбу.",
        ("Установите Ωm = 0,3 и ΩΛ = 0,7. Запишите возраст Вселенной.",
         "Меняйте H₀ и постройте график возраста от 1/H₀.",
         "При H₀ = 70 сравните возраст для моделей (1; 0), (0,3; 0) и (0,3; 0,7).",
         "Подберите состав, при котором расширение сменяется сжатием.",
         "Найдите, при каком соотношении Ωm и ΩΛ расширение сегодня ускоряется (q < 0)."),
        (Quantity("om", "Ωm"), Quantity("ol", "ΩΛ"), Quantity("h", "H₀", "км/(с·Мпк)"),
         Quantity("ok", "Ωk"), Quantity("q", "q₀"), Quantity("age", "возраст", "млрд лет", 0.005),
         Quantity("life", "время жизни", "млрд лет", 0.005)),
        "Старейшим звёздам около 13 млрд лет. Какие из моделей этому противоречат?",
        (("h", "1/x"), ("age", "x")),
        (Parameter("om", "Плотность вещества Ωm", "", 0.05, 3, 0.3, 0.05),
         Parameter("ol", "Плотность тёмной энергии ΩΛ", "", 0, 1, 0.7, 0.05),
         Parameter("h", "Постоянная Хаббла H₀", "км/(с·Мпк)", 50, 90, 70, 1)),
        friedmann, axis_labels=("x·a(t)", "y·a(t)"),
    ),
)

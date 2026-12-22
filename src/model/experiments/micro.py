"""Quantum states, nuclei and particles: works for the lessons that had none before."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap,
    Label, Line, Parameter, Quantity, Run,
)

RYDBERG = 13.605693  # eV
BOHR = 52.917721  # pm
ALPHA = 1 / 137.035999
HBARC_FM = 197.32698  # MeV·fm
GEV2_NB = 389379.37  # (ħc)² in nb·GeV²
ELECTRON = 0.51099895  # MeV
C_PM = 0.299792458  # pm/zs
HBAR_ZS = 0.65821196  # MeV·zs


def comma(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def bars(rows) -> tuple[np.ndarray, np.ndarray]:
    """One broken polyline that draws rectangles ``(x0, x1, y0, y1)``."""
    x, y = [], []
    for x0, x1, y0, y1 in rows:
        x += [x0, x0, x1, x1, x0, np.nan]
        y += [y0, y1, y1, y0, y0, np.nan]
    return np.array(x, float), np.array(y, float)


# --- Variational method: two electrons in the field of a nucleus -------------------------------

# Energy needed to remove both electrons, eV: sums of the measured ionisation energies (NIST).
IONS = {2: ("He", 79.005), 3: ("Li⁺", 198.094), 4: ("Be²⁺", 371.61), 5: ("B³⁺", 599.60),
        6: ("C⁴⁺", 882.08), 7: ("N⁵⁺", 1219.1), 8: ("O⁶⁺", 1610.7)}
SHOTS = np.random.default_rng(3)
SHOT_R = SHOTS.gamma(3, 0.5, (2, 900))  # radii of a 1s electron in units a₀/ζ
SHOT_COS, SHOT_PHI = SHOTS.uniform(-1, 1, (2, 900)), SHOTS.uniform(0, 2 * math.pi, (2, 900))
SHOT_X = SHOT_R * np.sqrt(1 - SHOT_COS**2) * np.cos(SHOT_PHI)
SHOT_Y = SHOT_R * SHOT_COS


def trial_energy(z: float, zeta):
    """Kinetic, nuclear and mutual energy (eV) of the product of two 1s functions."""
    return (2 * zeta**2 * RYDBERG, -4 * z * zeta * RYDBERG, 1.25 * zeta * RYDBERG)


def variational(p) -> Run:
    """Two-electron ion described by hydrogen-like functions of an adjustable charge."""
    z, zeta = int(p["Z"]), p["zeta"]
    name, measured = IONS[z]
    kinetic, nuclear, mutual = trial_energy(z, zeta)
    total = kinetic + nuclear + mutual
    size = BOHR / z  # the scene grows together with 1/Z
    x, y = SHOT_X * BOHR / zeta, SHOT_Y * BOHR / zeta
    scale = 2.6 * size / (4.5 * z**2 * RYDBERG)  # the bars share the picture with the atom
    left = 5.2 * size
    tops = (kinetic, nuclear, mutual, total)
    lines = []
    labels = [Label(f"атом {name}" if z == 2 else f"ион {name}", 0, -2.95 * size, WHITE)]
    for i, (value, color, text) in enumerate(zip(tops, (BLUE, RED, VIOLET, YELLOW), ("K", "Uя", "Uээ", "E"))):
        middle = left + 1.7 * size * i
        shown = float(np.clip(value * scale, -3.2 * size, 2.7 * size))
        lines += [Line(*bars([(middle - 0.4 * size, middle + 0.4 * size, 0, shown)]), color, 2),
                  Line(np.full(2, middle), np.array([0, shown]), color, 6)]
        labels.append(Label(text, middle, -0.4 * size if value > 0 else 0.4 * size, color))
    lines += [Line(np.array([left - size, left + 6.3 * size]), np.zeros(2)),
              Line(np.array([left + 4.2 * size, left + 6.2 * size]), np.full(2, -measured * scale), GREEN, 3)]
    labels.append(Label("опыт", left + 5.8 * size, (-measured * scale) - 0.35 * size, GREEN))
    t = np.arange(60.0)
    grid = np.linspace(0.3, max(1.8 * z, zeta), 200)
    note = (f"E = −{comma(-total, 1)} эВ при измеренном значении −{comma(measured, 1)} эВ. "
            if total < 0 else "Энергия положительна: при таком ζ пробное состояние хуже разделённых частиц. ")
    return Run(
        t, {"W": -total if total < 0 else None, "K": kinetic, "U": nuclear + mutual,
            "excess": (total + measured) / measured * 100},
        bodies=[Body(0 * t, 0 * t, RED, 12)]
        + [Body(x[i, :60], y[i, :60], WHITE, 11) for i in (0, 1)],
        clouds=[Cloud(x.ravel(), y.ravel(), BLUE, 3)],
        lines=lines, labels=labels,
        curves=[Curve("E(ζ), эВ", sum(trial_energy(z, grid)), YELLOW, grid),
                Curve("измеренная энергия, эВ", np.full(200, -measured), GREEN, grid)],
        curve_axis="пробный заряд ζ", marker=zeta, playback=12,
        note=note + "Синие точки — где электроны окажутся в серии измерений.",
        view=((-3.6 * size, 11.9 * size), (-3.4 * size, 3.1 * size)),
    )


# --- Identical particles in a box ----------------------------------------------------------------

STATES = (("n = 1 и n = 2", 12.0), ("n = 1 и n = 3", 13.0), ("n = 2 и n = 3", 23.0),
          ("оба в n = 1", 11.0))
KINDS = (("Фермионы, ψ₋", -1.0), ("Различимые частицы", 0.0), ("Бозоны, ψ₊", 1.0))
PAIR_D = np.linspace(0, 1, 401)
PAIR_U = (np.arange(200) + 0.5) / 200
CELLS = (np.arange(100) + 0.5) / 100


def box_state(n: int, x):
    return math.sqrt(2) * np.sin(n * math.pi * x)


def pair_density(a: int, b: int, sign: float, x, y):
    """|ψ(x₁, x₂)|² in a box of unit length; ``sign`` is the exchange symmetry."""
    first, second = box_state(a, x) * box_state(b, y), box_state(b, x) * box_state(a, y)
    if a == b:
        return first**2 if sign >= 0 else np.zeros_like(first)
    return np.maximum((first**2 + second**2) / 2 + sign * first * second, 0)


def distance_density(a: int, b: int, sign: float) -> np.ndarray:
    """Probability density of |x₁ − x₂| on the grid ``PAIR_D``."""
    x = PAIR_U[:, None] * (1 - PAIR_D)
    return 2 * pair_density(a, b, sign, x, x + PAIR_D).mean(axis=0) * (1 - PAIR_D)


def identical(p) -> Run:
    """Where two non-interacting particles are found in a box of 1 nm."""
    a, b = divmod(int(p["states"]), 10)
    sign, width = p["kind"], p["w"]
    t = np.arange(120.0)
    allowed = not (a == b and sign < 0)
    density = pair_density(a, b, sign, *np.meshgrid(CELLS, CELLS))
    axis = np.array([0.0, 1.0])
    room = 1.3 + axis
    lines = [Line(axis[0] + np.array([width, 1]), np.array([0, 1 - width]), WHITE, 1, True),
             Line(np.array([0, 1 - width]), np.array([width, 1]), WHITE, 1, True),
             Line(np.array([1.3, 1.3, 2.3, 2.3]), np.array([0.35, 0.05, 0.05, 0.35]), WHITE, 3),
             Line(1.3 + CELLS, 0.45 + 0.1 * box_state(a, CELLS)**2, YELLOW),
             Line(1.3 + CELLS, 0.75 + 0.1 * box_state(b, CELLS)**2, GREEN),
             Line(room, np.full(2, 0.45), GREY, 1), Line(room, np.full(2, 0.75), GREY, 1)]
    labels = [Label(f"занято n = {a}", 1.55, 0.69, YELLOW), Label(f"занято n = {b}", 1.55, 1.0, GREEN),
              Label("x₁", 0.94, -0.06), Label("x₂", -0.06, 0.94)]
    results = {"P": None, "d2": None}
    bodies, clouds = [], []
    curves = [Curve(name.split(",")[0].lower(), distance_density(a, b, s), color, PAIR_D)
              for (name, s), color in zip(KINDS, (BLUE, GREY, YELLOW))]
    if allowed:
        random = np.random.default_rng(int(p["seed"]))
        cells = random.choice(10000, 400, p=density.ravel() / density.sum())
        jitter = random.uniform(-0.005, 0.005, (2, 400))
        x, y = CELLS[cells % 100] + jitter[0], CELLS[cells // 100] + jitter[1]
        shown = np.minimum(np.arange(400), np.linspace(0, 399, 120).astype(int)[:, None])
        now = shown[:, -1]
        clouds = [Cloud(x[shown], y[shown], RED, 4)]
        bodies = [Body(x[now], y[now], WHITE, 12), Body(1.3 + x[now], 0 * t + 0.12, WHITE, 18),
                  Body(1.3 + y[now], 0 * t + 0.12, WHITE, 18)]
        own = distance_density(a, b, sign)
        chance = np.concatenate([[0], np.cumsum((own[1:] + own[:-1]) / 2 * np.diff(PAIR_D))])
        results = {"P": float(np.interp(width, PAIR_D, chance)) * 100,
                   "d2": float(np.trapezoid(own * PAIR_D**2, PAIR_D))}
    note = ("Одинаковые фермионы не могут занять одно состояние: ψ₋ = 0, такой пары не существует."
            if not allowed else "При равных состояниях обменного слагаемого нет: бозоны ведут себя как "
            "различимые частицы." if a == b else
            "Между пунктирными линиями частицы ближе w. Красные точки — смоделированные измерения.")
    return Run(t, results, bodies=bodies, lines=lines, clouds=clouds, labels=labels,
               heatmaps=[Heatmap(density, (0, 1), (0, 1), (0, 7))], curves=curves,
               curve_axis="расстояние |x₁ − x₂|, нм (по вертикали — плотность вероятности, 1/нм)",
               marker=width, note=note, playback=12, view=((-0.12, 2.4), (-0.1, 1.08)))


# --- Trembling motion of a Dirac electron ------------------------------------------------------

TREMBLE_T = np.linspace(0, 12, 181)
TREMBLE_N, TREMBLE_L = 512, 36.0
TREMBLE_X = (np.arange(TREMBLE_N) - TREMBLE_N // 2) * TREMBLE_L / TREMBLE_N
TREMBLE_P = 2 * math.pi * np.fft.fftfreq(TREMBLE_N, TREMBLE_L / TREMBLE_N) * C_PM * HBAR_ZS  # MeV/c


def dirac_packet(p0: float, sigma: float):
    """Densities of the whole packet and of its two energy branches, mean x and velocity.

    One-dimensional equation iħ∂ψ/∂t = (c·p·σₓ + mc²·σ_z)ψ, initial spinor (1, 1)/√2.
    """
    weight = np.exp(-((TREMBLE_P - p0) * sigma / (C_PM * HBAR_ZS)) ** 2)
    share = weight**2 / np.sum(weight**2)
    energy = np.hypot(TREMBLE_P, ELECTRON)
    nx, nz = TREMBLE_P / energy, ELECTRON / energy
    positive = np.stack([1 + nx + nz, 1 + nx - nz]) / (2 * math.sqrt(2))
    negative = np.stack([1 - nx - nz, 1 - nx + nz]) / (2 * math.sqrt(2))
    phase = np.exp(-1j * energy * TREMBLE_T[:, None] / HBAR_ZS)
    shift = weight * np.exp(-1j * TREMBLE_P * TREMBLE_X[0] / (C_PM * HBAR_ZS))
    # x grid starts at −L/2, so the inverse transform needs the phase e^{ip·x₀}.
    up = np.fft.ifft(positive[:, None] * phase * np.conj(shift), axis=2)
    down = np.fft.ifft(negative[:, None] * np.conj(phase) * np.conj(shift), axis=2)
    norm = np.sum(np.abs(up[:, 0] + down[:, 0]) ** 2) * TREMBLE_L / TREMBLE_N
    densities = [np.sum(np.abs(wave) ** 2, axis=0) / norm for wave in (up + down, up, down)]
    angle = 2 * energy * TREMBLE_T[:, None] / HBAR_ZS
    velocity = np.sum(share * (nx**2 + nz**2 * np.cos(angle)), axis=1)
    mean = C_PM * np.sum(share * (nx**2 * TREMBLE_T[:, None]
                                  + nz**2 * HBAR_ZS / (2 * energy) * np.sin(angle)), axis=1)
    return densities, mean, velocity, float(np.sum(share * nx**2)), float(np.sum(share * (1 - nx) / 2))


def dirac(p) -> Run:
    """Free electron whose state mixes both energy branches of the Dirac equation."""
    momentum, sigma = p["p"], p["sigma"]
    (whole, up, down), mean, velocity, drift, share = dirac_packet(momentum, sigma)
    energy = math.hypot(momentum, ELECTRON)
    reach = 3 * sigma + 4
    inside = np.abs(TREMBLE_X) <= reach
    x = TREMBLE_X[inside]
    scale = 0.95 * math.sqrt(2 * math.pi) * sigma
    ends = np.array([-reach, reach])
    text = -0.72 * reach
    lanes = (1.9, 0.7, 0.0)  # heights of the three base lines
    return Run(
        TREMBLE_T, {"T": math.pi * HBAR_ZS / energy, "minus": share * 100, "drift": drift},
        lines=[Line(ends, np.full(2, lane)) for lane in lanes]
        + [Line(x, lane + scale * part[:, inside], color, 3)
           for lane, part, color in zip(lanes, (whole, up, down), (YELLOW, GREEN, VIOLET))]
        + [Line(np.zeros(2), np.array([1.9, 3.0]), GREY, 1, True)],
        bodies=[Body(mean, 0 * TREMBLE_T + 1.9, WHITE, 14)],
        labels=[Label("весь пакет ψ†ψ", text, 2.35, YELLOW), Label("ветвь E > 0", text, 1.1, GREEN),
                Label("ветвь E < 0", text, 0.35, VIOLET)],
        curves=[Curve("средняя скорость, доли c", velocity, YELLOW),
                Curve("без дрожания", np.full_like(velocity, drift), GREY)],
        curve_axis="t, зс (1 зс = 10⁻²¹ с)", playback=12,
        note=f"На ветвь E < 0 приходится {comma(share * 100, 0)} % вероятности. "
             "Дрожание затухает, когда зелёный и фиолетовый пакеты расходятся. Это расчёт: у реального "
             "электрона такое движение прямо не наблюдали.",
        view=((-reach, reach), (-0.12, 3.15)),
    )


# --- Statistics of photons in one mode ---------------------------------------------------------

LIGHTS = (("Лазер (когерентное состояние)", 0.0), ("Нагретое тело (тепловой свет)", 1.0),
          ("Ровно n фотонов (состояние Фока)", 2.0))
WINDOWS = 20000


def photon_law(light: int, mean: float, eta: float, n: np.ndarray) -> np.ndarray:
    """Probability of n counts for a detector of efficiency ``eta``."""
    seen = mean * eta
    if light == 0:
        return np.exp(n * math.log(seen) - seen - np.array([math.lgamma(k + 1) for k in n]))
    if light == 1:
        return np.exp(n * math.log(seen / (1 + seen)) - math.log(1 + seen))
    total = round(mean)
    return np.array([math.comb(total, int(k)) * eta**k * (1 - eta) ** (total - k) if k <= total else 0.0
                     for k in n])


def photon_counts(light: int, mean: float, eta: float, seed: int) -> np.ndarray:
    """Counts in independent windows: the photons of the mode, each detected with probability η."""
    random = np.random.default_rng([seed, light, round(mean), round(eta * 100)])
    if light == 0:
        photons = random.poisson(mean, WINDOWS)
    elif light == 1:
        photons = random.geometric(1 / (1 + mean), WINDOWS) - 1
    else:
        photons = np.full(WINDOWS, round(mean))
    return random.binomial(photons, eta)


def photons(p) -> Run:
    """Repeated measurements of the number of photons in one mode of a resonator."""
    light, mean, eta = int(p["light"]), p["n"], p["eta"]
    counts = photon_counts(light, mean, eta, int(p["seed"]))
    average, variance = float(counts.mean()), float(counts.var())
    top = max(8, math.ceil(float(np.quantile(counts, 0.99))) + 2)
    levels = np.arange(top + 1.0)
    law = photon_law(light, mean, eta, levels)
    found = np.bincount(counts, minlength=top + 1)[:top + 1] / WINDOWS
    t = np.arange(80.0)
    first = np.minimum(counts[:80], top)
    shown = np.minimum(np.arange(80), np.arange(80)[:, None])
    wide = 34 / max(float(found.max()), 1e-9)
    ladder_x = np.tile([0, 80, np.nan], top + 1)
    x, y = bars([(86, 86 + max(wide * f, 0.01), k - 0.35, k + 0.35) for k, f in zip(levels, found)])
    return Run(
        t, {"mean": average, "F": variance / average, "var": variance},
        bodies=[Body(t, first, WHITE, 13)], clouds=[Cloud(shown, first[shown], YELLOW, 6)],
        lines=[Line(ladder_x, np.repeat(levels, 3), GREY, 1), Line(x, y, BLUE, 2),
               Line(np.array([0, 122]), np.full(2, average), GREEN, 2, True)],
        labels=[Label("измерения по очереди", 40, 1.07 * top + 0.4, YELLOW),
                Label("сколько раз встретилось", 104, 1.07 * top + 0.4, BLUE)],
        curves=[Curve("доля измерений", found, YELLOW, levels, points=True),
                Curve("теория P(n)", law, BLUE, levels)],
        curve_axis="число отсчётов n", marker=average, playback=10,
        note=f"Показаны первые 80 измерений из {WINDOWS}. Зелёный пунктир — среднее число отсчётов. "
             "Опыт смоделирован на компьютере.",
        view=((-3, 124), (-0.8, 1.13 * top + 0.8)),
    )


# --- Size of the nucleus -------------------------------------------------------------------------

# A: symbol, Z, measured root-mean-square charge radius in fm (compilation of Angeli and Marinova).
NUCLEI = {12: ("C", 6, 2.4702), 16: ("O", 8, 2.6991), 27: ("Al", 13, 3.0610), 40: ("Ca", 20, 3.4776),
          56: ("Fe", 26, 3.7377), 90: ("Zr", 40, 4.2694), 120: ("Sn", 50, 4.6519),
          197: ("Au", 79, 5.4371), 208: ("Pb", 82, 5.5012), 238: ("U", 92, 5.8571)}
FIRST_ZERO = 4.493409457909064  # tan x = x
SCREEN = np.linspace(-1, 1, 161)
SCREEN_ANGLE = 60.0  # degrees at the edge of the screen


def sphere_factor(x):
    """Diffraction by a uniform ball relative to a point: [3(sin x − x·cos x)/x³]²."""
    x = np.maximum(x, 1e-3)
    return (3 * (np.sin(x) - x * np.cos(x)) / x**3) ** 2


def packed_ball(count: int, radius: float, rng) -> np.ndarray:
    """``count`` points of a dense lattice squeezed into a ball."""
    line = np.arange(-6, 7)
    grid = np.stack(np.meshgrid(line, line, line), axis=-1).reshape(-1, 3)
    grid = grid[grid.sum(axis=1) % 2 == 0] + np.array([0.31, 0.17, 0.11])
    grid = grid + rng.normal(0, 0.22, grid.shape)
    distance = np.linalg.norm(grid, axis=1)
    order = np.argsort(distance)[:count]
    points = grid[order] / distance[order[-1]] * radius * 0.88
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    return points @ turn


def nucleus(p) -> Run:
    """Fast electrons are diffracted by a nucleus; the first dark ring gives its radius."""
    a, energy = int(p["A"]), p["E"]
    name, z, rms = NUCLEI[a]
    radius = math.sqrt(5 / 3) * rms
    k = energy / HBARC_FM
    dark = math.degrees(2 * math.asin(FIRST_ZERO / (2 * k * radius)))
    rng = np.random.default_rng(a)
    ball = packed_ball(a, radius, rng)
    proton = np.zeros(a, bool)
    proton[rng.permutation(a)[:z]] = True
    # The screen: the distance from its centre is proportional to the scattering angle.
    gx, gy = np.meshgrid(SCREEN, SCREEN)
    theta = np.radians(SCREEN_ANGLE) * np.hypot(gx, gy)
    light = np.log10(np.maximum(sphere_factor(2 * k * radius * np.sin(theta / 2)), 1e-5))
    light[np.hypot(gx, gy) > 1] = -5
    middle, half = 26.0, 9.0
    ring = np.linspace(0, 2 * math.pi, 120)
    r = half * dark / SCREEN_ANGLE
    t = np.linspace(0, 1, 121)
    start = rng.uniform(0, 1, 26)
    track = (t[:, None] * 2 + start) % 1
    height, out = rng.uniform(-1, 1, 26) * radius, rng.uniform(-1, 1, 26) * r * 1.3
    x = -15 + 32 * track
    y = np.where(x < 0, height, height + (out - height) * x / 17)
    angles = np.linspace(0, SCREEN_ANGLE, 400)
    pattern = np.log10(np.maximum(sphere_factor(2 * k * radius * np.sin(np.radians(angles) / 2)), 1e-5))
    return Run(
        t, {"theta": dark, "R": radius, "space": 4 / 3 * math.pi * radius**3 / a},
        clouds=[Cloud(x, y, GREEN, 5), Cloud(ball[~proton, 0], ball[~proton, 1], BLUE, 11),
                Cloud(ball[proton, 0], ball[proton, 1], YELLOW, 11)],
        heatmaps=[Heatmap(light, (middle - half, middle + half), (-half, half), (-4.5, 0))],
        lines=[Line(middle + r * np.cos(ring), r * np.sin(ring), WHITE, 1, True),
               Line(np.array([-radius, radius]), np.full(2, -radius - 0.7), WHITE, 2)],
        labels=[Label(f"ядро {name}-{a}, 2R", 0, -radius - 1.8), Label("электроны", -12, radius + 1.4, GREEN),
                Label(f"тёмное кольцо {comma(dark, 1)}°", middle, 9.6)],
        curves=[Curve("яркость на экране, десятичный логарифм", pattern, GREEN, angles)],
        curve_axis="угол отклонения электронов, градусы", marker=dark, playback=8,
        note="Жёлтые шарики — протоны, синие — нейтроны. Размеры ядер взяты из настоящих опытов, "
             "картина на экране рассчитана для шара с резким краем.",
        view=((-15.5, 35.5), (-10.2, 10.6)),
    )


# --- Which particle has decayed ------------------------------------------------------------------

# Parent mass, masses of the two products (GeV), names of the products, is the second one visible.
RECORDS = {
    1: (0.497611, 0.139570, 0.139570, "π⁺", "π⁻", True),
    2: (0.134977, 0.0, 0.0, "γ", "γ", True),
    3: (1.115683, 0.938272, 0.139570, "p", "π⁻", True),
    4: (3.096900, 0.105658, 0.105658, "μ⁺", "μ⁻", True),
    5: (0.139570, 0.105658, 0.0, "μ⁺", "?", False),
}
RECORD_NAMES = (("А: треки π⁺ и π⁻", 1.0), ("Б: два фотона", 2.0), ("В: треки p и π⁻", 3.0),
                ("Г: треки μ⁺ и μ⁻", 4.0), ("Д: виден только μ⁺", 5.0))


def two_body(mass: float, m1: float, m2: float, momentum: float, cosine):
    """Energies and momentum components (along and across the flight) of both products."""
    e1 = (mass**2 + m1**2 - m2**2) / (2 * mass)
    q = math.sqrt(max(e1**2 - m1**2, 0))
    gamma, boost = math.hypot(momentum, mass) / mass, momentum / mass
    sine = np.sqrt(1 - cosine**2)
    first = (gamma * e1 + boost * q * cosine, boost * e1 + gamma * q * cosine, q * sine)
    e2 = mass - e1
    second = (gamma * e2 - boost * q * cosine, boost * e2 - gamma * q * cosine, -q * sine)
    return first, second


def invariant_mass(p) -> Run:
    """A particle flies in and decays into two; the products tell its mass."""
    mass, m1, m2, name1, name2, visible = RECORDS[int(p["record"])]
    momentum = p["p"]
    turn = math.radians(p["angle"])
    (e1, x1, y1), (e2, x2, y2) = two_body(mass, m1, m2, momentum, math.cos(turn))
    seen = (e1 + e2, x1 + x2, y1 + y2) if visible else (e1, x1, y1)
    total = math.hypot(seen[1], seen[2])
    t = np.linspace(0, 1, 121)
    before, after = np.minimum(t / 0.35, 1), np.maximum((t - 0.35) / 0.65, 0)
    bodies = [Body(-6 + 6 * before, 0 * t, YELLOW, 14)]
    lines = [Line(np.array([-6, 0]), np.zeros(2), YELLOW, 2, True),
             Line(np.array([8.4, 8.4]), np.array([-4.6, 4.6]), GREY, 1)]
    labels = [Label("распавшаяся частица", -3.4, 0.8, YELLOW), Label("импульсы", 13.2, 4.3)]
    for side, x, y, color, name, real in ((1, x1, y1, BLUE, name1, True), (-1, x2, y2, GREEN, name2, visible)):
        size = math.hypot(x, y)
        far = 7.0 * min(1.0, 4.0 / max(7.0 * abs(y) / size, 1e-9)) if size > 1e-12 else 0.0
        speed = far * after
        ux, uy = (x / size, y / size) if size > 1e-12 else (1.0, 0.0)
        path = np.stack([0 * t, speed * ux], 1), np.stack([0 * t, speed * uy], 1)
        lines.append(Line(*path, color if real else GREY, 3 if real else 1, not real))
        bodies.append(Body(speed * ux, speed * uy, color if real else GREY, 11 if real else 5))
        labels.append(Label(name, 0.62 * far * ux - side * 0.55 * uy, 0.62 * far * uy + side * 0.55 * ux,
                            color if real else GREY))
    # Momenta head to tail: their sum must reproduce the momentum of the parent.
    low = min(0.0, x1, momentum)
    span = max(max(x1, momentum, 0) - low, 2.0 * abs(y1), 1e-9)
    s, ox = 7.6 / span, 9.3 - 7.6 / span * low
    lines += [Line(np.array([ox, ox + s * momentum]), np.full(2, -0.12), YELLOW, 3),
              Line(ox + s * np.array([0, x1]), s * np.array([0, y1]), BLUE, 3),
              Line(ox + s * np.array([x1, x1 + x2]), s * np.array([y1, 0]), GREEN if visible else RED,
                   3 if visible else 2, not visible)]
    labels += [Label("p до распада", ox + s * momentum / 2, -0.75, YELLOW)]
    if not visible:
        labels.append(Label("недостаёт", min(ox + s * (x1 + x2 / 2), 15.6), s * y1 + 0.6, RED))
    grid = np.linspace(0, 180, 181)
    first, second = two_body(mass, m1, m2, momentum, np.cos(np.radians(grid)))
    curves = [Curve(f"E₁ ({name1}), ГэВ", first[0], BLUE, grid)]
    if visible:
        curves += [Curve(f"E₂ ({name2}), ГэВ", second[0], GREEN, grid),
                   Curve("E₁ + E₂, ГэВ", first[0] + second[0], YELLOW, grid)]
    return Run(
        t, {"E1": e1, "E2": e2 if visible else None, "E": seen[0], "P": total,
            "M": math.sqrt(max(seen[0] ** 2 - total**2, 0))},
        bodies=bodies, lines=lines, labels=labels, curves=curves,
        curve_axis="угол вылета первой частицы θ*, градусы", marker=p["angle"], playback=5,
        note="Стрелка «p до распада» известна по магниту пучка. " + (
            "Импульсы продуктов складываются в неё точно." if visible else
            "Импульс мюона её не заменяет: красный пунктир показывает, что унесла невидимая частица."),
        view=((-6.6, 17.6), (-4.9, 4.9)),
    )


# --- Shell model of the nucleus --------------------------------------------------------------------

MU = 0.4  # weight of the l² term
SHELL_GAP = 0.35  # ħω: a wider gap is called a closed shell


def shell_levels(kappa):
    """Levels ``(N, l, 2j)`` and energies in ħω: E = N + 3/2 − κ[2l·s + μ(l² − ⟨l²⟩)]."""
    kinds = [(n, l, j) for n in range(7) for l in range(n % 2, n + 1, 2)
             for j in ((2 * l + 1, 2 * l - 1) if l else (1,))]
    n, l, j = np.array(kinds).T
    coupling = np.where(j > 2 * l, l, -(l + 1.0))
    shape = coupling + MU * (l * (l + 1) - n * (n + 3) / 2)
    return kinds, n + 1.5 - np.multiply.outer(kappa, shape)


def shells(p) -> Run:
    """Nucleons of one sort fill the levels of an average well with spin–orbit coupling."""
    kappa, count, l, a = p["kappa"], int(p["n"]), int(p["l"]), p["A"]
    quantum = 41 * a ** (-1 / 3)
    t = np.linspace(0, 1, 91)
    kinds, energies = shell_levels(kappa * np.minimum(t / 0.8, 1))
    final = energies[-1]
    order = sorted(range(len(kinds)), key=lambda i: (round(final[i], 9), kinds[i][1], -kinds[i][2]))
    places = np.array([kinds[i][2] + 1 for i in order])
    filled = np.cumsum(places)
    gaps = np.diff(final[order])
    closed = [i for i in range(len(gaps)) if gaps[i] > SHELL_GAP and filled[i] <= 126]
    last = int(np.searchsorted(filled, count))
    full = filled[last] == count
    n, orbit, j2 = kinds[order[last]]
    letters = "spdfghi"
    left, right = 3.0, 9.0
    lines, dots_x, dots_y = [], [], []
    for rank, i in enumerate(order):
        mine = kinds[i][1] == l
        color = (GREEN if kinds[i][2] > 2 * l else VIOLET) if mine else GREY
        e = energies[:, i]
        lines.append(Line(np.tile([0.0, 1.6, left, right], (len(t), 1)),
                          np.stack([0 * t + kinds[i][0] + 1.5] * 2 + [e, e], 1), color, 2 if mine else 1))
        taken = min(int(places[rank]), max(0, count - int(filled[rank] - places[rank])))
        spots = left + 0.35 + (np.arange(taken) + 0.5) * (right - left - 0.7) / 14
        dots_x.append(spots)
        dots_y.append(np.repeat(e[:, None], taken, 1))
    x = np.concatenate(dots_x)
    labels = [Label(str(filled[i]), right + 0.7, (final[order[i]] + final[order[i + 1]]) / 2, YELLOW)
              for i in closed]
    labels += [Label("без связи l·s", 0.8, 8.25), Label("со связью l·s", 6, 8.25),
               Label("магические числа", right + 1.7, 8.25, YELLOW)]
    magic = ", ".join(str(filled[i]) for i in closed)
    gap = float(gaps[last]) * quantum if full else 0.0
    grid = np.arange(1.0, 127)
    level = np.searchsorted(filled, grid)
    following = np.searchsorted(filled, grid + 1)
    step = (final[order][following] - final[order][level]) * quantum
    return Run(
        t, {"split": kappa * (2 * l + 1) * quantum, "m": 2 * l + 1, "gap": gap, "j": j2 / 2},
        lines=lines, clouds=[Cloud(np.tile(x, (len(t), 1)), np.concatenate(dots_y, 1), YELLOW, 6)],
        labels=labels,
        curves=[Curve("щель над последним нуклоном, МэВ", step, BLUE, grid)],
        curve_axis="число нуклонов одного сорта n", marker=count, playback=4,
        note=f"Большие щели над числами {magic}. Последний нуклон — в состоянии "
             f"{letters[orbit]} {j2}/2 оболочки N = {n}.",
        view=((-0.6, 12.4), (0.9, 8.7)),
    )


# --- The Z resonance -------------------------------------------------------------------------------

Z_MASS = 91.1876  # GeV
HADRONS, LEPTON, NEUTRINO = 1.7444, 0.083984, 0.16718  # partial widths, GeV


def z_width(species: float) -> float:
    return HADRONS + 3 * LEPTON + species * NEUTRINO


def z_cross_section(energy, species: float):
    """Cross-section of e⁺e⁻ → Z → hadrons in nb, lowest order with the running width."""
    s, width = np.asarray(energy) ** 2, z_width(species)
    return (12 * math.pi * GEV2_NB * LEPTON * HADRONS * s / Z_MASS**2
            / ((s - Z_MASS**2) ** 2 + (s * width / Z_MASS) ** 2))


def z_resonance(p) -> Run:
    """Collisions of electrons and positrons near the mass of the Z boson."""
    energy, species = p["E"], int(p["nu"])
    sigma, width = float(z_cross_section(energy, species)), z_width(species)
    frames, crossings = 240, 40
    t = np.linspace(0, 1, frames)
    part = t * crossings % 1
    number = np.minimum((t * crossings).astype(int), crossings - 1)
    random = np.random.default_rng(5)
    lucky, kind = random.uniform(0, 1, crossings), random.uniform(0, 1, crossings)
    angle = random.uniform(0.35, math.pi - 0.35, crossings)
    spread = random.normal(0, 0.16, (crossings, 10))
    # The chance of a visible event is proportional to the cross-section.
    happened = lucky < sigma / 50
    hadronic = kind < HADRONS / (HADRONS + 3 * LEPTON)
    size = np.clip((part - 0.4) / 0.35, 0, 1) * 3.6
    jets_x, jets_y = np.zeros((frames, 30)), np.zeros((frames, 30))
    pair_x, pair_y = np.zeros((frames, 4)), np.zeros((frames, 4))
    direction = angle[:, None] + spread + np.repeat([0, math.pi], 5)
    active = happened[number] & hadronic[number]
    jets_x[:, 1::3] = (size * active)[:, None] * np.cos(direction[number])
    jets_y[:, 1::3] = (size * active)[:, None] * np.sin(direction[number])
    active = happened[number] & ~hadronic[number]
    for column, sign in ((1, 1), (2, -1)):
        pair_x[:, column] = sign * size * active * np.cos(angle[number])
        pair_y[:, column] = sign * size * active * np.sin(angle[number])
    pair_x[:, 2], pair_y[:, 2], pair_x[:, 3], pair_y[:, 3] = 0, 0, pair_x[:, 2], pair_y[:, 2]
    beam = np.where(part < 0.4, 6.4 * (1 - part / 0.4), 0)
    ring = np.linspace(0, 2 * math.pi, 100)
    lines = [Line(4 * np.cos(ring), 4 * np.sin(ring), GREY, 4), Line(np.array([-6.6, 6.6]), np.zeros(2), GREY, 1),
             Line(jets_x, jets_y, YELLOW, 2), Line(pair_x, pair_y, GREEN, 2)]
    # The total width as a stack of partial widths.
    base, bottom, per = 12.0, -4.0, 2.7
    labels = [Label("ширина Γ, ГэВ", 13.2, 4.35)]
    height = bottom
    for text, value, color in [("адроны", HADRONS, YELLOW), ("e, μ, τ", 3 * LEPTON, GREEN)] \
            + [("ν", NEUTRINO, VIOLET)] * species:
        x, y = bars([(base, base + 2.4, height + 0.04, height + per * value - 0.04)])
        lines.append(Line(x, y, color, 2))
        if text != "ν":
            labels.append(Label(text, base + 1.2, height + per * value / 2, color))
        height += per * value
    labels += [Label(f"{species} вида ν", base + 4.0, height - per * NEUTRINO * species / 2, VIOLET),
               Label("e⁻", -5.6, 0.7, BLUE), Label("e⁺", 5.6, 0.7, RED)]
    grid = np.linspace(88, 94.4, 240)
    return Run(
        t, {"sigma": sigma, "delta": energy - 91.19, "N": float(round(sigma * 100))},
        bodies=[Body(-beam, 0 * t, BLUE, 11), Body(beam, 0 * t, RED, 11)], lines=lines, labels=labels,
        curves=[Curve(f"σ при {n} видах нейтрино, нб", z_cross_section(grid, n), color, grid)
                for n, color in ((2, GREY), (3, YELLOW), (4, VIOLET))],
        curve_axis="энергия столкновения E, ГэВ", marker=energy, playback=20,
        note="Жёлтые струи — адроны, зелёные линии — лептоны, пустое столкновение — Z не родился или "
             "распался на нейтрино. Излучение фотонов пучком до столкновения не учтено.",
        view=((-7, 17.6), (-4.6, 4.8)),
    )


# --- Muon pairs in quantum electrodynamics ------------------------------------------------------------

MUON = 0.1056584
LUMINOSITY = 10000.0  # 1/nb, that is 10 pb⁻¹


def pair_cross_section(energy: float, spin: float) -> tuple[float, float]:
    """Cross-section (nb) of e⁺e⁻ → X⁺X⁻ with the muon mass and the squared speed of X."""
    s = energy**2
    beta2 = 1 - 4 * MUON**2 / s
    if spin:
        return 4 * math.pi * ALPHA**2 / (3 * s) * math.sqrt(beta2) * (3 - beta2) / 2 * GEV2_NB, beta2
    return math.pi * ALPHA**2 / (3 * s) * beta2**1.5 * GEV2_NB, beta2


def angular_law(cosine, spin: float, beta2: float):
    """Density of cos θ normalised to one."""
    if spin:
        return (1 + cosine**2 + (1 - beta2) * (1 - cosine**2)) / (8 / 3 + (1 - beta2) * 4 / 3)
    return 0.75 * (1 - cosine**2)


def muon_pairs(p) -> Run:
    """Counting pairs born in e⁺e⁻ collisions and their directions."""
    energy, spin = p["E"], p["spin"]
    sigma, beta2 = pair_cross_section(energy, spin)
    random = np.random.default_rng([int(p["seed"]), round(energy), int(spin)])
    count = int(random.poisson(sigma * LUMINOSITY))
    grid = np.linspace(-1, 1, 401)
    law = angular_law(grid, spin, beta2)
    chance = np.concatenate([[0], np.cumsum((law[1:] + law[:-1]) / 2)])
    cosine = np.interp(random.uniform(0, chance[-1], count), chance, grid)
    middle = float(np.mean(np.abs(cosine) < 0.5)) if count else None
    edges = np.linspace(-1, 1, 21)
    found = np.histogram(cosine, edges)[0] / max(count, 1) * 10
    # The same time of work for every energy: fewer events are drawn where the cross-section is small.
    shown = int(np.clip(count // 20, 20, 260))
    frames = 160
    t = np.linspace(0, 1, frames)
    side = random.choice([-1.0, 1.0], shown)
    angle = side * np.arccos(cosine[:shown]) if count >= shown else np.zeros(shown)
    now = np.minimum((t * shown).astype(int), shown - 1)
    seen = np.minimum(np.arange(shown), now[:, None])
    dots = np.concatenate([angle[seen], angle[seen] + math.pi], 1)
    radius = 4.0
    ring = np.linspace(0, 2 * math.pi, 120)
    rays = np.array([0, math.pi / 3, 2 * math.pi / 3, math.pi, 4 * math.pi / 3, 5 * math.pi / 3])[1:]
    rays = rays[rays != math.pi]
    ray_x = np.stack([0 * rays, 4.6 * np.cos(rays), np.nan * rays], 1).ravel()
    ray_y = np.stack([0 * rays, 4.6 * np.sin(rays), np.nan * rays], 1).ravel()
    centre = 13.0
    polar = np.linspace(0, 2 * math.pi, 181)
    size = 3.4 * angular_law(np.cos(polar), spin, beta2) / 0.75
    name = "μ" if spin else "X"
    return Run(
        t, {"N": float(count), "sigma": count / LUMINOSITY, "side": middle},
        clouds=[Cloud(radius * np.cos(dots), radius * np.sin(dots), YELLOW, 6)],
        lines=[Line(np.array([-6.6, 6.6]), np.zeros(2), GREY, 2), Line(4 * np.cos(ring), 4 * np.sin(ring), GREY, 1),
               Line(ray_x, ray_y, GREY, 1, True),
               Line(np.stack([radius * np.cos(angle[now]), -radius * np.cos(angle[now])], 1),
                    np.stack([radius * np.sin(angle[now]), -radius * np.sin(angle[now])], 1), GREEN, 3),
               Line(np.array([centre - 4.2, centre + 4.2]), np.zeros(2), GREY, 1),
               Line(centre + size * np.cos(polar), size * np.sin(polar), BLUE, 3)],
        labels=[Label("e⁻ →", -5.8, 0.55, BLUE), Label("← e⁺", 5.8, 0.55, RED),
                Label("60°", 2.6, 4.45, GREY), Label("120°", -2.6, 4.45, GREY),
                Label(f"теория: доля пар {name}⁺{name}⁻ под углом θ", centre, 4.3, BLUE)],
        curves=[Curve("плотность событий", found, YELLOW, (edges[1:] + edges[:-1]) / 2, points=True),
                Curve("теория", law, BLUE, grid)],
        curve_axis="cos θ", playback=14,
        note=f"За сеанс найдено {count} пар, на схеме показаны {shown}. События смоделированы по формулам "
             "КЭД низшего порядка." + ("" if spin else " Частиц X⁺X⁻ с такой массой в природе нет: это "
                                       "проверка гипотезы о спине 0."),
        view=((-7, 17.8), (-4.8, 4.9)),
    )


SEED = Parameter("seed", "Номер серии", "", 1, 20, 1, 1)

EXPERIMENTS = (
    Experiment(
        "quantum.variational",
        "Подобрать размер электронного облака по минимуму энергии и узнать, насколько электроны заслоняют ядро друг от друга.",
        ("Установите «Заряд ядра Z» = 2 (гелий) и «Пробный заряд ζ» = 2. Запомните энергию W, которую надо затратить на отрыв двух электронов.",
         "Уменьшайте ζ шагами по 0,05, пока W не станет наибольшей: жёлтый столбик E опустится ниже всего. Нажмите «Записать в журнал».",
         "Повторите поиск для Z = 3, 4, 5, 6, 7 и 8. Начинайте с ζ = Z.",
         "Постройте график √W от Z. Разделите модуль свободного члена на наклон: получится поправка σ в формуле ζ = Z − σ.",
         "Сравните жёлтый столбик с зелёной чертой «опыт» для каждого иона. Оказался ли он хоть раз ниже?"),
        (Quantity("Z", "Z"), Quantity("zeta", "ζ"), Quantity("W", "W", "эВ", 0.0005), Quantity("K", "K", "эВ"),
         Quantity("U", "U", "эВ"), Quantity("excess", "ошибка", "%")),
        "Почему наилучшее ζ меньше заряда ядра и почему расчёт ни разу не дал энергию ниже измеренной?",
        (("Z", "x"), ("W", "√x")),
        (Parameter("Z", "Заряд ядра Z", "", 2, 8, 2, 1),
         Parameter("zeta", "Пробный заряд ζ", "", 0.5, 8.5, 2, 0.05)),
        variational, axis_labels=("x, пм", "y, пм"),
        scene="Слева красное ядро и облако двух электронов: синие точки — результаты многих измерений, белые — одно из них. "
              "Справа столбики энергии: K — кинетическая, Uя — притяжение к ядру, Uээ — отталкивание электронов, E — сумма. "
              "Зелёная черта — измеренная энергия. На нижнем графике E зависит от ζ, вертикальная линия отмечает ваше значение.",
        idea="Средняя энергия любой пробной функции не ниже энергии основного состояния. Поэтому лучшее ζ находят по "
             "минимуму E, то есть по максимуму W = −E. В минимуме W = 2·13,6 эВ·(Z − σ)², и график √W от Z — прямая. "
             "Её наклон равен √(2·13,6) ≈ 5,22, а свободный член равен −5,22·σ.",
        explanation="Прямая имеет наклон 5,22 и свободный член около −1,63, откуда σ ≈ 0,31 (точно 5/16). Для гелия лучшее ζ ≈ 1,70, "
                    "и W = 77,5 эВ вместо измеренных 79,0 эВ: ошибка 1,9 %. Для O⁶⁺ она всего 0,16 %.\n\n"
                    "Каждый электрон частично заслоняет ядро от другого, поэтому ζ < Z. Сжатие облака усиливает притяжение, "
                    "но кинетическая энергия растёт как ζ², и на минимуме они уравновешены. Ниже опыта расчёт опуститься не может: "
                    "пробная функция — смесь основного состояния с более высокими.\n\n"
                    "Частая ошибка — думать, что близкая энергия гарантирует верную волновую функцию. Ошибка энергии мала во втором порядке, "
                    "а здесь не учтено, что электроны избегают друг друга.",
    ),
    Experiment(
        "quantum.identical-particles",
        "Измерить, как часто две одинаковые частицы без взаимодействия оказываются рядом.",
        ("Выберите «Вид частиц» — фермионы, «Занятые состояния» — n = 1 и n = 2, «Расстояние w» = 0,04 нм. Нажмите «Запустить» и посмотрите, куда не попадают красные точки.",
         "Запишите вероятность P для w = 0,04; 0,06; 0,08; 0,1; 0,12 и 0,14 нм. Постройте график P от w³.",
         "Установите w = 0,1 нм и запишите P и ⟨d²⟩ для фермионов, различимых частиц и бозонов.",
         "Вычтите ⟨d²⟩ бозонов из ⟨d²⟩ фермионов и разделите на 4. Корень из результата — обменный матричный элемент |⟨1|x|2⟩| в нанометрах.",
         "Верните фермионы и выберите «оба в n = 1». Прочитайте пояснение под ползунками."),
        (Quantity("states", "состояния"), Quantity("kind", "частицы", named=True), Quantity("w", "w", "нм"),
         Quantity("P", "P", "%", 0.01), Quantity("d2", "⟨d²⟩", "нм²", 0.005)),
        "Во сколько раз вероятность встретить рядом бозоны больше, чем различимые частицы? Действует ли между фермионами сила отталкивания?",
        (("w", "x³"), ("P", "x")),
        (Parameter("kind", "Вид частиц", "", -1, 1, -1, 1, KINDS),
         Parameter("states", "Занятые состояния", "", 11, 23, 12, 1, STATES),
         Parameter("w", "Расстояние w", "нм", 0.02, 0.3, 0.1, 0.01), SEED),
        identical, axis_labels=("x₁, нм", "x₂, нм"),
        scene="Слева карта |ψ(x₁, x₂)|²: чем светлее место, тем вероятнее такая пара координат. Красные точки — смоделированные измерения, белая — последнее. "
              "Между пунктирами частицы ближе w. Справа та же пара в ящике, над ней плотности двух занятых состояний. "
              "Внизу — распределение расстояния для трёх видов частиц, вертикальная линия стоит на w.",
        idea="Функция фермионов меняет знак при перестановке, поэтому при x₁ = x₂ равна нулю. Рядом с диагональю ψ₋ растёт пропорционально расстоянию d, "
             "вероятность — как d², а сумма вероятностей от 0 до w — как w³. Прямая на графике P от w³ — признак обменной дырки. "
             "Без обмена частиц было бы P ≈ 2w/L, где L = 1 нм — ширина ящика.",
        explanation="Для фермионов в состояниях 1 и 2 график P от w³ — прямая с наклоном около 1520 %/нм³, проходящая почти через нуль. "
                    "При w = 0,1 нм P = 1,6 % у фермионов, 20 % у различимых частиц и 38 % у бозонов. При малых w бозоны встречаются рядом вдвое чаще различимых.\n\n"
                    "⟨d²⟩ равно 0,168; 0,103 и 0,038 нм², поэтому |⟨1|x|2⟩| ≈ 0,18 нм. Силы между частицами в модели нет: "
                    "расстояние меняет только симметрия ψ.\n\n"
                    "В одном состоянии двух фермионов быть не может: ψ₋ = 0. Частая ошибка — применять это к электронам с разными спинами: "
                    "у них координатная функция бывает и симметричной. При больших w кубический закон нарушается.",
    ),
    Experiment(
        "quantum.dirac",
        "По частоте дрожания электрона найти ширину щели между ветвями энергии уравнения Дирака.",
        ("Установите «Импульс p» = 0 и «Ширина пакета σ» = 2 пм. Нажмите «Запустить» и следите за белой точкой — средней координатой.",
         "На нижнем графике найдите период колебаний скорости и сравните его с величиной T. Запишите T в журнал.",
         "Запишите T для p = 0,2; 0,4; 0,6; 0,8 и 1 МэВ/c.",
         "Постройте график 1/T² от p². Извлеките корень из свободного члена и умножьте на h = 4,136 МэВ·зс: это щель 2mc².",
         "Верните p = 0 и установите σ = 0,5, затем 3 пм. Сравните, как быстро затухает дрожание."),
        (Quantity("p", "p", "МэВ/c"), Quantity("sigma", "σ", "пм"), Quantity("T", "T", "зс", 0.003),
         Quantity("minus", "доля E < 0", "%", 0.01), Quantity("drift", "v̄/c", "", 0.005)),
        "Какая энергия покоя электрона получилась? Почему дрожание прекращается, когда пакеты двух ветвей расходятся?",
        (("p", "x²"), ("T", "1/x²")),
        (Parameter("p", "Импульс p", "МэВ/c", 0, 1.5, 0, 0.05),
         Parameter("sigma", "Ширина пакета σ", "пм", 0.5, 3, 2, 0.1)),
        dirac, equal_axes=False, axis_labels=("x, пм", ""),
        scene="Вверху жёлтым показана плотность ψ†ψ всего пакета, белая точка — его середина, пунктир — место старта. "
              "Ниже тот же пакет разложен на части с положительной (зелёная) и отрицательной (фиолетовая) энергией. "
              "На графике — средняя скорость в долях c, серая линия — она же без колебаний, вертикальная линия — текущий момент.",
        idea="Начальное состояние смешивает ветви E = ±√(p²c² + m²c⁴). Фазы двух частей расходятся с частотой 2E/ħ, и средняя скорость колеблется с периодом T = h/2E. "
             "Значит, 1/T² = (2c/h)²·p² + (2mc²/h)²: график от p² — прямая. Свободный член определяется щелью 2mc², "
             "наименьшим расстоянием между ветвями.",
        explanation="Наклон около 0,234, свободный член 0,0611 зс⁻². Корень 0,247 зс⁻¹, умноженный на 4,136 МэВ·зс, даёт щель 1,02 МэВ, а энергия покоя — половину, 0,511 МэВ. "
                    "При p = 0 период T = 4,05 зс, при p = 1 МэВ/c — 1,84 зс.\n\n"
                    "Дрожание — это интерференция ветвей. Части пакета с разным знаком энергии при одном импульсе движутся в противоположные стороны. "
                    "Когда они перестают перекрываться, интерференция исчезает. Узкий пакет содержит больше разных импульсов и затухает быстрее.\n\n"
                    "Не считайте это траекторией электрона: у частицы только с E > 0 такого дрожания нет. Движение с частотой около 10²¹ Гц прямо не наблюдали, "
                    "но похожее поведение воспроизвели на ионе в ловушке.",
    ),
    Experiment(
        "quantum.field-quantization",
        "Отличить лазерный свет от теплового и от состояния с точным числом фотонов по разбросу числа отсчётов.",
        ("Выберите «Свет» — лазер, «Среднее число фотонов n» = 1, «Эффективность счётчика η» = 1. Нажмите «Запустить» и посмотрите на разброс жёлтых точек.",
         "Запишите среднее ⟨n⟩ и отношение F для n = 1, 2, 4, 6, 8, 10 и 12. Постройте график F от ⟨n⟩.",
         "Удалите старые строки журнала, выберите «Нагретое тело» и повторите те же семь измерений.",
         "Найдите наклон и свободный член новой прямой. Чем она отличается от прямой для лазера?",
         "Выберите «Ровно n фотонов», n = 4. Запишите F при η = 1, затем при η = 0,5."),
        (Quantity("light", "свет", named=True), Quantity("n", "n"), Quantity("eta", "η"), Quantity("seed", "серия"),
         Quantity("mean", "⟨n⟩"), Quantity("var", "дисперсия"), Quantity("F", "F")),
        "Какой свет ровнее всех? Почему при η = 0,5 состояние с точным числом фотонов тоже даёт разброс?",
        (("mean", "x"), ("F", "x")),
        (Parameter("light", "Свет", "", 0, 2, 1, 1, LIGHTS),
         Parameter("n", "Среднее число фотонов n", "", 1, 12, 4, 1),
         Parameter("eta", "Эффективность счётчика η", "", 0.1, 1, 1, 0.05), SEED),
        photons, equal_axes=False, axis_labels=("номер измерения", "число фотонов"),
        scene="Серые линии — ступени энергии одной моды: на ступени n в ней n фотонов. Жёлтые точки — результаты измерений по порядку, белая — последнее. "
              "Справа синие полосы показывают, как часто встретилось каждое число, зелёный пунктир — среднее. "
              "Внизу то же распределение: точки — измерения, линия — теория, вертикальная линия стоит на среднем.",
        idea="Одного среднего мало, чтобы узнать состояние поля: важен разброс. Величина F — дисперсия числа отсчётов, делённая на среднее. "
             "У независимых фотонов лазера F = 1. У теплового света дисперсия равна ⟨n⟩² + ⟨n⟩, поэтому F = ⟨n⟩ + 1: "
             "прямая с наклоном 1 и свободным членом 1. При точном числе фотонов F = 0.",
        explanation="У лазера F ≈ 1 при любом ⟨n⟩, наклон близок к нулю. У теплового света наклон и свободный член близки к 1, отклонения в несколько процентов вызваны конечным числом измерений. "
                    "Состояние Фока при η = 1 даёт F = 0, при η = 0,5 — F ≈ 0,5.\n\n"
                    "Единица в сумме ⟨n⟩ + 1 связана с отдельными фотонами, слагаемое ⟨n⟩ — с колебаниями яркости: тепловые фотоны приходят группами. "
                    "Самый ровный свет — с точным числом фотонов. Но счётчик теряет фотоны случайно, и появляется разброс 1 − η.\n\n"
                    "Частая ошибка — считать, что в лазерном луче число фотонов постоянно. Модель описывает одну моду; "
                    "у обычной лампы мод очень много, и тепловая добавка к разбросу незаметна.",
    ),
    Experiment(
        "nuclear.nucleus",
        "Измерить радиусы ядер и выяснить, как объём ядра зависит от числа нуклонов.",
        ("Установите «Ядро» — углерод-12 и «Энергия электронов» = 500 МэВ. Нажмите «Запустить».",
         "Запишите угол θ первого тёмного кольца и радиус ядра R, который прибор вычислил по этому углу.",
         "Повторите для алюминия-27, железа-56, олова-120, золота-197 и свинца-208. Как меняется кольцо?",
         "Постройте график R³ от A. Извлеките кубический корень из наклона: это R₀ в фемтометрах (1 фм = 10⁻¹⁵ м).",
         "Для свинца измените энергию с 500 на 800 МэВ. Что изменилось: угол, радиус или оба?"),
        (Quantity("A", "A"), Quantity("E", "E", "МэВ"), Quantity("theta", "θ", "°", 0.005),
         Quantity("R", "R", "фм", 0.005), Quantity("space", "объём на нуклон", "фм³", 0.015)),
        "Во сколько раз радиус свинца-208 больше радиуса алюминия-27, а число нуклонов — во сколько раз? Почему эти числа разные?",
        (("A", "x"), ("R", "x³")),
        (Parameter("A", "Ядро", "", 12, 238, 56, 1,
                   tuple((f"{word}-{a}", float(a)) for word, a in (
                       ("Углерод", 12), ("Кислород", 16), ("Алюминий", 27), ("Кальций", 40), ("Железо", 56),
                       ("Цирконий", 90), ("Олово", 120), ("Золото", 197), ("Свинец", 208), ("Уран", 238)))),
         Parameter("E", "Энергия электронов", "МэВ", 300, 800, 500, 50)),
        nucleus, axis_labels=("слева — ядро, фм; справа — экран", ""),
        scene="Слева ядро: жёлтые шарики — протоны, синие — нейтроны, белый отрезок — диаметр 2R. Зелёные точки — быстрые электроны. "
              "Справа экран: светлые кольца там, куда электроны попадают часто. Белым пунктиром обведено первое тёмное кольцо. "
              "Внизу показано, как яркость зависит от угла, вертикальная линия отмечает тёмное кольцо.",
        idea="Быстрые электроны ведут себя как волны и огибают ядро. Чем больше ядро, тем теснее кольца, поэтому по углу тёмного кольца находят радиус. "
             "Если нуклоны уложены плотно, как шарики в мешке, объём ядра пропорционален их числу A. "
             "Тогда R³ пропорционален A, график прямой, а его наклон равен R₀³.",
        explanation="Точки ложатся вблизи прямой с наклоном около 1,7 фм³. Кубический корень из него — R₀ ≈ 1,2 фм, как в уроке. "
                    "При 500 МэВ кольцо углерода видно под углом 32°, свинца — 14°.\n\n"
                    "У свинца в 7,7 раза больше нуклонов, чем у алюминия, а радиус больше только в 1,8 раза: шарики заполняют объём, "
                    "а он растёт как куб радиуса. При 800 МэВ кольцо сжимается до 9°, но R остаётся 7,1 фм: размер ядра от прибора не зависит.\n\n"
                    "Прямая не проходит точно через нуль: она пересекает ось около 16 фм³. У настоящих ядер размытый край, и у лёгких ядер он заметнее. "
                    "Ошибкой было бы ждать, что радиус пропорционален A.",
    ),
    Experiment(
        "nuclear.particles",
        "По энергиям и импульсам осколков узнать, какая частица распалась, и найти невидимого участника распада.",
        ("Выберите «Запись детектора» — «А: треки π⁺ и π⁻», установите «Импульс до распада p» = 0,5 ГэВ/c и «Угол вылета θ*» = 60°. Нажмите «Запустить».",
         "Меняйте θ* от 0 до 180°. Убедитесь, что E₁ и E₂ меняются, а сумма E остаётся прежней. Верните 60°.",
         "Запишите E и P для p = 0,1; 0,2; 0,3; 0,4; 0,5 и 0,6 ГэВ/c. Постройте график E² от P².",
         "Извлеките корень из свободного члена: это масса M в ГэВ/c². Сравните: π⁰ — 0,135, K⁰ — 0,498, Λ — 1,116, J/ψ — 3,097.",
         "Повторите шаги 3–4 для записей Б, В и Г. Перед каждой записью удаляйте старые строки журнала.",
         "Выберите запись Д и сравните P с p. Чего не хватает?"),
        (Quantity("record", "запись", named=True), Quantity("p", "p", "ГэВ/c"), Quantity("angle", "θ*", "°"),
         Quantity("E1", "E₁", "ГэВ", 0.001), Quantity("E2", "E₂", "ГэВ", 0.001), Quantity("E", "E", "ГэВ", 0.001),
         Quantity("P", "P", "ГэВ/c", 0.001), Quantity("M", "M", "ГэВ/c²", 0.002)),
        "Какие частицы распались в записях А–Г? Почему в записи Д нельзя обойтись без ещё одной частицы?",
        (("P", "x²"), ("E", "x²")),
        (Parameter("record", "Запись детектора", "", 1, 5, 1, 1, RECORD_NAMES),
         Parameter("p", "Импульс до распада p", "ГэВ/c", 0.1, 3, 0.5, 0.1),
         Parameter("angle", "Угол вылета θ*", "°", 0, 180, 60, 5)),
        invariant_mass, axis_labels=("слева — треки, справа — импульсы", ""),
        scene="Слева жёлтая частица прилетает по пунктиру и распадается. Синий и зелёный отрезки — следы продуктов, серый пунктир — невидимая частица. "
              "Справа сложены импульсы: жёлтая линия — p до распада, синяя и зелёная — импульсы продуктов. "
              "Внизу энергии продуктов при разных углах вылета θ*, который отсчитан в системе покоя распавшейся частицы. Вертикальная линия — ваш угол.",
        idea="При распаде сохраняются энергия и импульс, поэтому сумма E и сумма P продуктов такие же, как у исходной частицы. "
             "Для неё E² = P²c² + M²c⁴. Если E в ГэВ, а P в ГэВ/c, график E² от P² — прямая с наклоном 1. "
             "Свободный член равен M². Так узнают массу частицы, которая сама не оставила следа.",
        explanation="Наклон всех прямых равен 1. Свободные члены 0,248; 0,0182; 1,245 и 9,59 ГэВ² дают массы 0,498; 0,135; 1,116 и 3,097 ГэВ/c²: это K⁰, π⁰, Λ и J/ψ. "
                    "Для Б важна точность: берите малые импульсы.\n\n"
                    "Угол θ* делит энергию между продуктами по-разному, но сумма не меняется. В записи Д импульс мюона при p = 0,5 ГэВ/c и θ* = 60° равен 0,449 ГэВ/c и направлен в сторону. "
                    "Недостающий импульс унесло мюонное нейтрино: π⁺ → μ⁺ + ν.\n\n"
                    "Частая ошибка — складывать массы продуктов: два пиона дают лишь 0,279 ГэВ/c². Масса системы включает и энергию их движения относительно друг друга.",
    ),
    Experiment(
        "nuclear.nuclear-models",
        "Получить магические числа из оболочечной модели и измерить силу спин-орбитальной связи.",
        ("Установите «Связь κ» = 0, «Нуклонов одного сорта n» = 50, «Измеряемое число l» = 4, «Массовое число A» = 132. Выпишите жёлтые числа справа.",
         "Увеличивайте κ шагами по 0,01 до 0,06. Отметьте, когда исчезают 40, 70 и 112 и появляются 28, 50, 82 и 126. Нажмите «Запустить».",
         "Установите A = 17 и при κ = 0,06 запишите расщепление ΔE для l = 1, 2, 3, 4, 5 и 6.",
         "Постройте график ΔE от 2l + 1. Разделите наклон на ħω = 41/∛A ≈ 15,9 МэВ: получится κ.",
         "Установите n = 9 и l = 2. Сравните ΔE с измеренными 5,08 МэВ между уровнями 5/2⁺ и 3/2⁺ кислорода-17."),
        (Quantity("kappa", "κ"), Quantity("A", "A"), Quantity("n", "n"), Quantity("l", "l"), Quantity("m", "2l + 1"),
         Quantity("split", "ΔE", "МэВ", 0.005), Quantity("gap", "щель", "МэВ", 0.005), Quantity("j", "j")),
        "Почему без спин-орбитальной связи нет чисел 28, 50, 82 и 126? Какой спин у основного состояния кислорода-17?",
        (("m", "x"), ("split", "x")),
        (Parameter("kappa", "Связь κ", "", 0, 0.08, 0.06, 0.005),
         Parameter("n", "Нуклонов одного сорта n", "", 1, 126, 50, 1),
         Parameter("l", "Измеряемое число l", "", 1, 6, 4, 1),
         Parameter("A", "Массовое число A", "", 16, 240, 132, 1)),
        shells, equal_axes=False, axis_labels=("", "энергия, единицы ħω"),
        scene="Слева уровни осцилляторной ямы, справа — уровни со спин-орбитальной связью: при запуске она плавно включается. "
              "Цветом выделены уровни выбранного l: зелёные j = l + ½, фиолетовые j = l − ½. Жёлтые точки — нуклоны, жёлтые числа — сколько их помещается под большой щелью. "
              "Внизу энергия, которой не хватает следующему нуклону, вертикальная линия отмечает ваше n.",
        idea="Связь −ζ l·s (здесь ζ = 2κħω) опускает уровень с j = l + ½ и поднимает с j = l − ½. Расстояние между ними равно κħω(2l + 1), "
             "поэтому график ΔE от 2l + 1 — прямая через нуль, а её наклон даёт κ. Большое расщепление при больших l перестраивает оболочки, "
             "и меняются числа частиц, после которых идёт широкая щель.",
        explanation="При κ = 0 щели стоят над 2, 8, 20, 40, 70, 112, при κ = 0,06 — над 2, 8, 20, 28, 50, 82, 126, как на опыте. "
                    "Нижний подуровень с большим l отрывается и уходит к предыдущей оболочке: 40 + 10 мест уровня 1g 9/2 дают 50.\n\n"
                    "Для A = 17 наклон 0,957 МэВ, и 0,957/15,9 ≈ 0,06. При l = 2 модель даёт ΔE = 4,8 МэВ, опыт — 5,08 МэВ. "
                    "Девятый нейтрон кислорода-17 занимает d 5/2, поэтому спин ядра 5/2.\n\n"
                    "Большой здесь названа щель шире 0,35 ħω. Поправка к энергии при больших l взята одинаковой для всех оболочек, поэтому щели в МэВ приблизительны. "
                    "Не путайте: 28 или 50 — число протонов или нейтронов, а не всех нуклонов.",
    ),
    Experiment(
        "nuclear.standard-model",
        "По форме резонанса Z-бозона найти его ширину и число видов нейтрино.",
        ("Установите «Видов лёгких нейтрино» = 3 и «Энергия столкновения E» = 91,2 ГэВ. Нажмите «Запустить» и посчитайте вспышки.",
         "Запишите сечение σ и отстройку δ для E = 89,2; 89,7; 90,2; 90,7; 91,2; 91,7; 92,2; 92,7 и 93,2 ГэВ.",
         "Постройте график 1/σ от δ². Разделите свободный член на наклон, извлеките корень и умножьте на 2: это полная ширина Γ в ГэВ.",
         "Вычтите из Γ ширину распадов на адроны 1,744 ГэВ и на три пары лептонов 0,252 ГэВ. Разделите остаток на 0,167 ГэВ — ширину одного вида нейтрино.",
         "Установите 2, затем 4 вида нейтрино и запишите σ при 91,2 ГэВ. Сравните с измеренным на ускорителе LEP: 41,5 нб."),
        (Quantity("nu", "Nν"), Quantity("E", "E", "ГэВ"), Quantity("delta", "δ", "ГэВ"),
         Quantity("sigma", "σ", "нб", 0.005), Quantity("N", "событий")),
        "Сколько видов лёгких нейтрино в природе? Как удалось их сосчитать, хотя детектор их не видит?",
        (("delta", "x²"), ("sigma", "1/x")),
        (Parameter("E", "Энергия столкновения E", "ГэВ", 88.2, 94.2, 91.2, 0.1),
         Parameter("nu", "Видов лёгких нейтрино", "", 2, 4, 3, 1)),
        z_resonance, axis_labels=("слева — детектор, справа — ширина Z", ""),
        scene="В детекторе сталкиваются электроны (синие) и позитроны (красные). Жёлтые пучки следов — распад Z на адроны, зелёная линия — на пару лептонов. "
              "Справа столбик полной ширины Γ сложен из вкладов адронов, лептонов и нейтрино. "
              "Внизу сечение рождения адронов для 2, 3 и 4 видов нейтрино, вертикальная линия — ваша энергия.",
        idea="Сечение вблизи массы Z описывает резонансная кривая: σ примерно пропорционально 1/(δ² + Γ²/4), где δ = E − 91,19 ГэВ. "
             "Поэтому 1/σ от δ² — прямая, а отношение свободного члена к наклону равно Γ²/4. "
             "Каждый вид нейтрино открывает лишний путь распада и увеличивает Γ. Точки берут по обе стороны пика, чтобы погасить небольшую асимметрию.",
        explanation="Для трёх видов наклон около 0,0155, свободный член 0,0241, отсюда Γ ≈ 2,50 ГэВ. Остаток 0,50 ГэВ, делённый на 0,167, даёт 3. "
                    "При двух видах Γ ≈ 2,33 ГэВ и σ в максимуме 47,6 нб, при четырёх — 2,66 ГэВ и 36,4 нб. Значение LEP 41,5 нб соответствует трём.\n\n"
                    "Нейтрино не видны, но распады на них сокращают жизнь Z. Пик становится шире и ниже, и это заметно по видимым адронам.\n\n"
                    "Опыт считает только нейтрино легче половины массы Z, 45 ГэВ. На настоящем ускорителе пучок до столкновения излучает фотоны, пик искажается, "
                    "и поправку вносят до сравнения; здесь её нет. Число событий дано для светимости 100 нб⁻¹.",
    ),
    Experiment(
        "nuclear.qed",
        "Проверить расчёт рождения мюонных пар по одной диаграмме Фейнмана и найти постоянную α.",
        ("Установите «Рождаются» — мюоны, «Энергия столкновения √s» = 10 ГэВ, «Номер серии» = 1. Нажмите «Запустить» и смотрите, где накапливаются точки.",
         "Запишите сечение σ при √s = 6, 8, 10, 14, 20 и 30 ГэВ.",
         "Постройте график σ от 1/(√s)². Его наклон k в нб·ГэВ² связан с α: α = √(3k/(4π·389400)). Вычислите 1/α.",
         "При √s = 10 ГэВ запишите «долю поперёк» — часть пар с углом θ от 60° до 120°.",
         "Выберите «Частицы со спином 0» и запишите σ и долю поперёк при той же энергии."),
        (Quantity("spin", "спин"), Quantity("E", "√s", "ГэВ"), Quantity("seed", "серия"), Quantity("N", "N"),
         Quantity("sigma", "σ", "нб"), Quantity("side", "доля поперёк")),
        "Чем угловое распределение частиц со спином ½ отличается от частиц со спином 0? Во сколько раз упадёт число пар, если удвоить энергию?",
        (("E", "1/x²"), ("sigma", "x")),
        (Parameter("spin", "Рождаются", "", 0, 0.5, 0.5, 0.5,
                   (("Мюоны, спин ½", 0.5), ("Частицы со спином 0", 0.0))),
         Parameter("E", "Энергия столкновения √s", "ГэВ", 5, 30, 10, 1), SEED),
        muon_pairs, axis_labels=("слева — детектор, справа — теория", ""),
        scene="Слева детектор: электроны и позитроны летят навстречу вдоль серой оси, зелёная линия — последняя родившаяся пара, жёлтые точки — следы пар на стенке. "
              "Пунктиры отмечают углы 60° и 120°. Справа синяя кривая: чем дальше она от центра, тем больше пар летит в эту сторону. "
              "Внизу распределение по cos θ: точки — события, линия — теория.",
        idea="Диаграмма с одним виртуальным фотоном даёт σ = 4πα²(ħc)²/3s, где (ħc)² = 389400 нб·ГэВ². Поэтому график σ от 1/s — прямая через нуль, "
             "а наклон определяется только α. Углы проверяют спин: для мюонов плотность пропорциональна 1 + cos²θ, для частиц со спином 0 — sin²θ.",
        explanation="Наклон близок к 86,9 нб·ГэВ², отсюда 1/α ≈ 137 с точностью около процента. При 10 ГэВ σ ≈ 0,87 нб, удвоение энергии уменьшает число пар вчетверо. "
                    "Точки немного разбросаны: число событий случайно, относительный разброс около 1/√N.\n\n"
                    "Доля поперёк у мюонов около 0,41, у частиц со спином 0 — около 0,69, а их сечение вчетверо меньше. "
                    "Спин мюонов ½ направлен вдоль движения, и моменту фотона проще всего сохраниться, когда пары летят вдоль пучка.\n\n"
                    "Это низший порядок. На опыте α растёт с энергией, и сечение оказывается больше примерно на десятую часть. Ближе к 30 ГэВ заметен и обмен Z-бозоном. "
                    "Ошибка — складывать вероятности разных диаграмм: складывают амплитуды.",
    ),
)

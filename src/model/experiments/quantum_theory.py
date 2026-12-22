"""Quantum theory: wave packets, oscillators, perturbations, scattering, entanglement."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, WHITE, YELLOW, Body, Cloud, Curve, Experiment,
    Heatmap, Label, Line, Parameter, Quantity, Run,
)

HBAR = 1.054571817e-34
M_E = 9.1093837e-31
M_N = 1.67492750e-27
EV = 1.602176634e-19
# ħ/mₑ in nm²/fs, ħ²/mₑ in meV·nm², ħ in meV·fs.
DIFFUSION = HBAR / M_E * 1e3
STIFFNESS = HBAR**2 / M_E / EV * 1e21
HBAR_MEV_FS = HBAR / EV * 1e18


# --- Free Gaussian packet -------------------------------------------------------------------

def packet(x, t, sigma, k, d):
    """Normalised free packet; ``d`` is ħ/m, ``sigma`` the initial spread of x."""
    spread = 1 + 1j * d * t / (2 * sigma**2)
    phase = 1j * (k * x - d * k**2 * t / 2)
    return ((2 * math.pi * sigma**2) ** -0.25 / np.sqrt(spread)
            * np.exp(-((x - d * k * t) ** 2) / (4 * sigma**2 * spread) + phase))


def wave_packet(p) -> Run:
    """Free electron-like particle: the packet moves and spreads."""
    sigma, k, d, end = p["sigma"], p["k"], DIFFUSION / p["m"], p["t"]
    t = np.linspace(0, end, 121)
    width = np.sqrt(sigma**2 + (d * t / (2 * sigma)) ** 2)
    centre = d * k * t
    u = np.linspace(-4.5, 4.5, 1500)
    x = centre[:, None] + width[:, None] * u
    psi = packet(x, t[:, None], sigma, k, d)
    density = np.abs(psi) ** 2 * math.sqrt(2 * math.pi) * sigma
    wave = psi.real * (2 * math.pi * sigma**2) ** 0.25
    left = float((centre - 4 * width).min())
    right = float((centre + 4 * width).max())
    momentum = 1 / (2 * sigma)
    return Run(
        t, {"dx": float(width[-1]), "dp": momentum, "product": float(width[-1] * momentum),
            "x": float(centre[-1])},
        lines=[Line(np.array([left, right]), np.zeros(2)),
               Line(np.array([left, right]), np.full(2, 1.5)),
               Line(x, wave, BLUE, 1), Line(x, 1.5 + density, YELLOW, 3),
               Line(np.stack([centre - width, centre + width], axis=1), np.full((len(t), 2), 1.38), GREEN, 5)],
        bodies=[Body(centre, 0 * t + 1.5, WHITE, 10)],
        labels=[Label("|ψ|²", left + 0.03 * (right - left), 1.7, YELLOW),
                Label("Re ψ", left + 0.03 * (right - left), 0.35, BLUE)],
        curves=[Curve("Δx, нм", width, YELLOW),
                Curve("Δx без расплывания, нм", np.full_like(t, sigma), GREY)],
        curve_axis="t, фс", playback=6,
        note="Зелёный отрезок — ширина ±Δx. Высота кривых дана относительно начальной.",
        view=((left, right), (-1.1, 2.65)),
    )


# --- Harmonic oscillator --------------------------------------------------------------------

def oscillator_function(n: int, u: np.ndarray) -> np.ndarray:
    """Normalised eigenfunction of the oscillator in units of its length."""
    previous, current = np.zeros_like(u), math.pi**-0.25 * np.exp(-(u**2) / 2)
    for i in range(n):
        previous, current = current, (math.sqrt(2 / (i + 1)) * u * current
                                      - math.sqrt(i / (i + 1)) * previous)
    return current


def displaced_state(n: int, shift: float, u: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """State |n⟩ released from a displaced point; ``phase`` is ωt."""
    phase = phase[:, None]
    centre, momentum = shift * np.cos(phase), -shift * np.sin(phase)
    return (oscillator_function(n, u - centre)
            * np.exp(1j * (momentum * (u - centre / 2) - (n + 0.5) * phase)))


def quantum_oscillator(p) -> Run:
    """Electron in a parabolic quantum dot, m = 0.067 mₑ (gallium arsenide)."""
    n, quantum = int(p["n"]), p["quantum"]
    length = math.sqrt(STIFFNESS / (0.067 * quantum))
    omega = quantum / HBAR_MEV_FS
    shift = p["d"] / length
    period = 2 * math.pi / omega
    t = np.linspace(0, 2 * period, 241)
    reach = max(shift + math.sqrt(2 * n + 1) + 2, 4.5)
    u = np.linspace(-reach, reach, 400)
    psi = displaced_state(n, shift, u, omega * t)
    level = n + 0.5
    energy = level + shift**2 / 2
    top = max(reach**2 / 2, energy + 1)
    scale = 0.16 * top / 0.6
    x = u * length
    levels = np.arange(int(min(top, 40)))
    walls = np.sqrt(2 * levels + 1)
    ladder_x = np.stack([-walls, walls, np.full_like(walls, np.nan)], axis=1).ravel() * length
    ladder_y = np.repeat(levels + 0.5, 3) * quantum
    base = energy * quantum
    centre = p["d"] * np.cos(omega * t)
    spread = length * math.sqrt(level)
    return Run(
        t, {"E": base, "dx": spread, "product": level, "period": period / 1000},
        lines=[Line(x, u**2 / 2 * quantum, WHITE), Line(ladder_x, ladder_y, GREY, 1),
               Line(x, np.full_like(x, base), GREEN, 1, True),
               Line(x, base + scale * quantum * psi.real, BLUE, 1.5),
               Line(x, base + scale * quantum * np.abs(psi) ** 2, YELLOW, 3)],
        bodies=[Body(centre, centre**2 / (2 * length**2) * quantum, WHITE, 12)],
        curves=[Curve("⟨x⟩, нм", centre, YELLOW), Curve("⟨x⟩ + Δx", centre + spread, GREY),
                Curve("⟨x⟩ − Δx", centre - spread, GREY)],
        curve_axis="t, фс", playback=7,
        note="Жёлтая линия — |ψ|², синяя — Re ψ, обе отложены от средней энергии. "
             "Белая точка — классический шарик.",
        view=((-reach * length, reach * length), (-0.02 * top * quantum, 1.25 * top * quantum)),
    )


# --- Perturbation theory --------------------------------------------------------------------

BASIS = 60


def quartic_matrix(size: int = BASIS) -> np.ndarray:
    """⟨k|x⁴|n⟩ of the unit oscillator, exact inside the block."""
    lower = np.diag(np.sqrt(np.arange(1, size + 4)), 1)
    x = (lower + lower.T) / math.sqrt(2)
    return np.linalg.matrix_power(x, 4)[:size, :size]


QUARTIC = quartic_matrix()
LEVELS = np.arange(BASIS) + 0.5


def quartic_orders(n: int) -> tuple[float, float]:
    """First and second corrections to level n per λ and λ²."""
    return (0.75 * (2 * n**2 + 2 * n + 1), -(34 * n**3 + 51 * n**2 + 59 * n + 21) / 8)


def anharmonic(p) -> Run:
    """Levels of p²/2 + x²/2 + λx⁴: diagonalisation against the perturbation series."""
    n, strength = int(p["n"]), p["lam"]
    first, second = quartic_orders(n)
    # Parity splits the matrix into two independent blocks.
    block = np.arange(n % 2, BASIS, 2)
    grid = np.linspace(0, 0.3, 61)
    small = QUARTIC[np.ix_(block, block)]
    exact = np.linalg.eigvalsh(np.diag(LEVELS[block]) + grid[:, None, None] * small)[:, n // 2]
    values, vectors = np.linalg.eigh(np.diag(LEVELS[block]) + strength * small)
    energy = float(values[n // 2])
    state = vectors[:, n // 2]
    state = state * (1 if state[n // 2] >= 0 else -1)
    reach = math.sqrt(2 * n + 1) + 2.2
    x = np.linspace(-reach, reach, 400)
    functions = np.array([oscillator_function(int(k), x) for k in block[:28]])
    wave = state[:28] @ functions
    bare = oscillator_function(n, x)
    top = max(energy, 1) * 1.45 + 1.2
    scale = 0.14 * top / 0.65
    ordinary = n + 0.5
    series = ordinary + first * grid + second * grid**2
    return Run(
        STILL, {"E": energy, "E1": ordinary + first * strength,
                "E2": ordinary + first * strength + second * strength**2,
                "err": ordinary + first * strength - energy},
        lines=[Line(x, np.where(x**2 / 2 > 1.1 * top, np.nan, x**2 / 2), GREY, 2, True),
               Line(x, np.where(x**2 / 2 + strength * x**4 > 1.1 * top, np.nan,
                                x**2 / 2 + strength * x**4), WHITE),
               Line(x, np.full_like(x, ordinary), GREY, 1, True), Line(x, np.full_like(x, energy), BLUE, 1),
               Line(x, ordinary + scale * bare, GREY, 2, True), Line(x, energy + scale * wave, YELLOW, 3)],
        curves=[Curve("точная энергия", exact, YELLOW, x=grid),
                Curve("1-й порядок", ordinary + first * grid, BLUE, x=grid),
                Curve("2-й порядок", np.where(series > 0, series, np.nan), RED, x=grid)],
        curve_axis="λ", marker=strength,
        note="Пунктир — осциллятор без возмущения, сплошные линии — с возмущением. "
             "Энергия дана в единицах ħω.",
        view=((-reach, reach), (-0.05 * top, top)),
    )


# --- Partial waves --------------------------------------------------------------------------

def spherical_neumann(count: int, z) -> np.ndarray:
    """y₀…y_{count−1}: the upward recurrence is stable."""
    z = np.asarray(z, float)
    y = np.empty((count + 1, *z.shape))
    y[0], y[1] = -np.cos(z) / z, -np.cos(z) / z**2 - np.sin(z) / z
    for l in range(1, count):
        y[l + 1] = (2 * l + 1) / z * y[l] - y[l - 1]
    return y[:count]


def spherical_bessel(count: int, z) -> np.ndarray:
    """j₀…j_{count−1}: Miller's downward recurrence, normalised by Σ(2l+1)j² = 1."""
    z = np.asarray(z, float)
    start = max(count, int(z.max())) + 25
    above, current = np.zeros_like(z), np.full_like(z, 1e-30)
    total = np.zeros_like(z)
    j = np.zeros((count, *z.shape))
    for l in range(start, -1, -1):
        if l < count:
            j[l] = current
        total = total + (2 * l + 1) * current**2
        if l:
            above, current = current, (2 * l + 1) / z * current - above
            large = np.abs(current) > 1e100
            if large.any():
                factor = np.where(large, 1e-100, 1.0)
                above, current, total = above * factor, current * factor, total * factor**2
                j = j * factor
    # The recurrence fixes j up to a sign; take it from j₀ or j₁, whichever is larger.
    j0, j1 = np.sin(z) / z, np.sin(z) / z**2 - np.cos(z) / z
    raw1 = j[1] if count > 1 else j[0]
    use0 = np.abs(j0) >= np.abs(j1)
    sign = np.where(use0, np.sign(j0) * np.sign(j[0]), np.sign(j1) * np.sign(raw1))
    return j * sign / np.sqrt(total)


def legendre(count: int, x) -> np.ndarray:
    x = np.asarray(x, float)
    values = np.ones((max(count, 2), *x.shape))
    values[1] = x
    for l in range(1, count - 1):
        values[l + 1] = ((2 * l + 1) * x * values[l] - l * values[l - 1]) / (l + 1)
    return values[:count]


def hard_sphere_waves(ka: float) -> tuple[int, np.ndarray]:
    """Number of partial waves and coefficients of the outgoing waves.

    ``c = j_l(ka)/h_l(ka)`` with h = j + iy, so that sin²δ = |c|² and e^{iδ}sin δ = i·c.
    """
    count = int(ka + 4 * ka ** (1 / 3)) + 4
    j, y = spherical_bessel(count, ka), spherical_neumann(count, ka)
    return count, j / (j + 1j * y)


SPHERE_X = np.linspace(-6, 6, 193)
SPHERE_Y = np.linspace(-3, 3, 97)


def hard_sphere(p) -> Run:
    """Neutron wave scattered by an impenetrable sphere, summed over partial waves."""
    radius, energy, angle = p["a"], p["E"], math.radians(p["theta"])
    k = math.sqrt(2 * M_N * energy * 1e6 * EV) / HBAR * 1e-15
    ka = k * radius
    count, c = hard_sphere_waves(ka)
    weights = 2 * np.arange(count) + 1
    total = 4 * math.pi / k**2 * float(np.sum(weights * np.abs(c) ** 2))

    def cross_section(theta):
        amplitude = np.tensordot(weights * 1j * c, legendre(count, np.cos(theta)), 1) / k
        return np.abs(amplitude) ** 2

    # Field outside the sphere, coordinates in units of the radius; the wave runs along x.
    gx, gy = np.meshgrid(SPHERE_X, SPHERE_Y)
    r = np.hypot(gx, gy)
    outside = r > 1
    rho, cosine = ka * r[outside], gx[outside] / r[outside]
    wave = np.exp(1j * rho * cosine)
    y = spherical_neumann(count, rho)
    j = spherical_bessel(count, rho)
    waves = 1j ** np.arange(count) * weights * c
    # Far waves with l > ρ are huge in y but tiny in c: the products stay finite.
    wave = wave - np.einsum("l,lp,lp->p", waves, j + 1j * y, legendre(count, cosine))
    field = np.zeros(r.shape, complex)
    field[outside] = wave
    phase = np.linspace(0, 2 * math.pi, 49)
    speed = HBAR * k * 1e15 / (2 * M_N)
    omega = speed * k * 1e15
    frames = (field.real[None] * np.cos(phase)[:, None, None]
              + field.imag[None] * np.sin(phase)[:, None, None])
    circle = np.linspace(0, 2 * math.pi, 100)
    thetas = np.linspace(0, math.pi, 361)
    classical = radius**2 / 4
    ratio = cross_section(thetas) / classical
    beam = np.array([1.0, 3.6]) * radius
    return Run(
        phase / omega * 1e21, {"ka": ka, "sigma": total, "ratio": total / (math.pi * radius**2),
                               "ds": float(cross_section(np.array([angle]))[0]),
                               "delta": math.degrees(-ka)},
        heatmaps=[Heatmap(frames, (-6 * radius, 6 * radius), (-3 * radius, 3 * radius), (-2, 2))],
        lines=[Line(radius * np.cos(circle), radius * np.sin(circle), WHITE, 3),
               Line(beam * math.cos(angle), beam * math.sin(angle), GREEN, 3)],
        curves=[Curve("lg отношения к классическому сечению", np.log10(np.maximum(ratio, 1e-6)),
                      YELLOW, x=np.degrees(thetas)),
                Curve("классический шар: a²/4", np.zeros(2), GREY, x=np.array([0.0, 180.0]))],
        curve_axis="угол рассеяния θ, °", marker=p["theta"], playback=3,
        note="Волна приходит слева. Цвет — Re ψ, зелёный луч — направление на детектор. "
             f"Учтено парциальных волн: {count}.",
        view=((-6 * radius, 6 * radius), (-3 * radius, 3 * radius)),
    )


# --- Entangled photons ----------------------------------------------------------------------

PAIRS = 24


def bell_pairs(p) -> Run:
    """Polarisation of photon pairs p·|Φ⁺⟩⟨Φ⁺| + (1 − p)/4 behind two analysers."""
    share, step = p["p"], math.radians(p["theta"])

    def bell(theta):
        return share * (3 * np.cos(2 * theta) - np.cos(6 * theta))

    correlation = share * math.cos(2 * step)
    # One fixed sequence of pairs: the partner agrees with probability (1 + E)/2.
    random = np.random.default_rng(7)
    left = random.random(PAIRS) < 0.5
    right = np.where(random.random(PAIRS) < (1 + correlation) / 2, left, ~left)
    t = np.linspace(0, PAIRS + 2, 40 * (PAIRS + 2) // 4 + 1)
    age = np.clip(t[:, None] - np.arange(PAIRS), 0, None)
    path = np.minimum(2.2 * age, 4.0)
    offset = np.clip(path - 2, 0, 2) * 0.55
    stack = 0.075 * np.arange(PAIRS)

    def cloud(side, up, color):
        sign = np.where(up, 1.0, -1.0)
        arrived = path >= 4
        x = side * np.where(arrived, 4.15 + stack, path)
        y = sign * offset
        return Cloud(np.where(age > 0, x, 0.0), np.where(age > 0, y, 0.0), color, 9)

    lines = [Line(np.array([-2.0, 2.0]), np.zeros(2))]
    for side, angle in ((-1, 0.0), (1, step)):
        for up in (1, -1):
            lines.append(Line(side * np.array([2.0, 4.0, 6.1]), up * np.array([0, 1.1, 1.1])))
        # The analyser is drawn as its axis seen along the beam.
        dx, dy = 0.45 * math.sin(angle), 0.45 * math.cos(angle)
        circle = np.linspace(0, 2 * math.pi, 60)
        lines.append(Line(side * 2 + 0.45 * np.cos(circle), 0.45 * np.sin(circle), GREY, 1))
        lines.append(Line(side * 2 + np.array([-dx, dx]), np.array([-dy, dy]), GREEN, 4))
    angles = np.linspace(0, 90, 181)
    return Run(
        t, {"E": correlation, "S": float(bell(step)), "purity": (1 + 3 * share**2) / 4,
            "tangle": max(0.0, (3 * share - 1) / 2)},
        bodies=[Body(0 * t, 0 * t, WHITE, 20)], lines=lines,
        clouds=[cloud(-1, left, YELLOW), cloud(1, right, BLUE)],
        labels=[Label("источник", 0, -0.4), Label("a", -2, 0.75, GREEN), Label("b", 2, 0.75, GREEN),
                Label("+1", -5.1, 1.5), Label("−1", -5.1, -1.5), Label("+1", 5.1, 1.5),
                Label("−1", 5.1, -1.5)],
        curves=[Curve("S(θ)", bell(np.radians(angles)), YELLOW, x=angles),
                Curve("граница |S| = 2", np.array([2, 2, np.nan, -2, -2]), RED,
                      x=np.array([0.0, 90, 90, 0, 90]))],
        curve_axis="θ, °", marker=p["theta"], playback=10,
        note=("Граница |S| ≤ 2 нарушена: заранее заданные локальные ответы исключены."
              if abs(bell(step)) > 2 + 1e-9 else "Граница |S| ≤ 2 не нарушена.")
        + f" На рисунке первые {PAIRS} пары.",
        view=((-6.4, 6.4), (-1.9, 1.9)),
    )


EXPERIMENTS = (
    Experiment(
        "quantum.operators",
        "Проверить соотношение неопределённостей и закон расплывания свободного волнового пакета.",
        ("Установите σ₀ = 0,5 нм и k₀ = 3 нм⁻¹. Запустите движение.",
         "Запишите Δx для пяти значений времени.",
         "Постройте график Δx² от t² и найдите наклон.",
         "Сравните наклон с (ħ/(2mσ₀))². Для электрона ħ/m = 0,1158 нм²/фс.",
         "Увеличьте σ₀ вдвое и сравните поздние ширины. Какой пакет расплывается быстрее?"),
        (Quantity("sigma", "σ₀", "нм"), Quantity("k", "k₀", "нм⁻¹"), Quantity("m", "m", "mₑ"),
         Quantity("t", "t", "фс"), Quantity("dx", "Δx", "нм", 0.01), Quantity("dp", "Δp/ħ", "нм⁻¹", 0.01),
         Quantity("product", "Δx·Δp/ħ"), Quantity("x", "⟨x⟩", "нм", 0.01)),
        "Влияет ли начальная скорость на расплывание? Когда произведение Δx·Δp равно ħ/2 и почему потом оно растёт?",
        (("t", "x²"), ("dx", "x²")),
        (Parameter("sigma", "Начальная ширина σ₀", "нм", 0.3, 2, 0.5, 0.1),
         Parameter("k", "Среднее волновое число k₀", "нм⁻¹", 0, 5, 3, 0.5),
         Parameter("m", "Масса частицы", "mₑ", 0.5, 5, 1, 0.5),
         Parameter("t", "Время наблюдения", "фс", 1, 20, 10, 1)),
        wave_packet, equal_axes=False, axis_labels=("x, нм", ""),
    ),
    Experiment(
        "quantum.harmonic-oscillator",
        "Найти энергию кванта и сравнить стационарные и колеблющиеся состояния электрона в параболической квантовой точке.",
        ("Установите начальный сдвиг 0. Запишите энергию для n = 0…5.",
         "Постройте график E от n. Наклон равен ħω, отрезок на оси — ħω/2.",
         "Верните n = 0 и сдвиньте пакет на 20 нм. Проверьте, меняется ли его ширина.",
         "Сравните движение пакета с белым шариком и измерьте период.",
         "Увеличьте ħω в 4 раза и сравните ширину Δx."),
        (Quantity("n", "n"), Quantity("quantum", "ħω", "мэВ"), Quantity("d", "сдвиг", "нм"),
         Quantity("E", "⟨E⟩", "мэВ", 0.005), Quantity("dx", "Δx", "нм", 0.01),
         Quantity("product", "Δx·Δp/ħ"), Quantity("period", "T", "пс", 0.005)),
        "Почему при нулевом сдвиге |ψ|² не движется? Чему равна энергия нулевых колебаний?",
        (("n", "x"), ("E", "x")),
        (Parameter("n", "Номер состояния n", "", 0, 6, 0, 1),
         Parameter("d", "Начальный сдвиг", "нм", 0, 40, 20, 1),
         Parameter("quantum", "Энергия кванта ħω", "мэВ", 2, 20, 5, 0.5)),
        quantum_oscillator, equal_axes=False, axis_labels=("x, нм", "энергия, мэВ"),
    ),
    Experiment(
        "quantum.perturbation",
        "Определить, при какой силе возмущения λx⁴ теория возмущений перестаёт описывать уровни осциллятора.",
        ("Для n = 0 запишите точную энергию при λ от 0,002 до 0,02.",
         "Постройте график ошибки первого порядка от λ². Наклон немного меньше 21/8 ≈ 2,6: к этому числу он стремится при λ → 0.",
         "Найдите λ, при котором второй порядок становится хуже первого.",
         "Повторите для n = 3 и сравните допустимые λ."),
        (Quantity("n", "n"), Quantity("lam", "λ"), Quantity("E", "E точная", "ħω"),
         Quantity("E1", "E, 1-й порядок", "ħω"), Quantity("E2", "E, 2-й порядок", "ħω"),
         Quantity("err", "ошибка 1-го порядка", "ħω")),
        "Почему для высоких уровней приближение портится раньше? Почему вторая поправка отрицательна?",
        (("lam", "x²"), ("err", "x")),
        (Parameter("n", "Номер уровня n", "", 0, 5, 0, 1),
         Parameter("lam", "Сила возмущения λ", "", 0, 0.3, 0.02, 0.002)),
        anharmonic, equal_axes=False, axis_labels=("x, осцилляторные длины", "энергия, ħω"),
    ),
    Experiment(
        "quantum.scattering",
        "Измерить сечение рассеяния нейтронов на непроницаемом шаре для длинных и коротких волн.",
        ("Установите энергию 0,1 МэВ. Запишите σ для пяти радиусов от 1 до 5 фм.",
         "Постройте график σ от a². Сравните наклон с 4π.",
         "Установите a = 10 фм и увеличивайте энергию до 20 МэВ. К чему стремится σ/(πa²)?",
         "Поворачивайте детектор и сравните рассеяние вперёд и назад при малых и больших энергиях."),
        (Quantity("a", "a", "фм"), Quantity("E", "E", "МэВ"), Quantity("ka", "ka"),
         Quantity("sigma", "σ", "фм²", 0.01), Quantity("ratio", "σ/(πa²)", "", 0.01),
         Quantity("delta", "δ₀", "°"), Quantity("theta", "θ", "°"),
         Quantity("ds", "dσ/dΩ", "фм²/ср", 0.02)),
        "Почему сечение не равно площади шара? Где на картине волн видна тень?",
        (("a", "x²"), ("sigma", "x")),
        (Parameter("a", "Радиус шара a", "фм", 1, 10, 4, 0.5),
         Parameter("E", "Энергия нейтрона", "МэВ", 0.1, 20, 5, 0.1),
         Parameter("theta", "Угол детектора θ", "°", 0, 180, 40, 5)),
        hard_sphere, axis_labels=("x, фм", "y, фм"),
    ),
    Experiment(
        "quantum.density-matrix",
        "Проверить неравенство Белла (CHSH) на парах фотонов и найти долю запутанных пар, нужную для его нарушения.",
        ("Углы анализаторов: a = 0, b = θ, a′ = 2θ, b′ = 3θ. Установите p = 1 и найдите θ с наибольшим S.",
         "При θ = 22,5° запишите S для пяти значений p.",
         "Постройте график S от p. Сравните наклон с 2√2.",
         "По графику найдите p, при котором S = 2.",
         "Найдите p, при котором состояние уже запутано, но граница ещё не нарушена."),
        (Quantity("p", "p"), Quantity("theta", "θ", "°"), Quantity("E", "E(a, b)", "", 0.01),
         Quantity("S", "S", "", 0.01), Quantity("purity", "Tr ρ²", "", 0.01),
         Quantity("tangle", "мера запутанности C")),
        "Какое предположение о природе исключают измерения с |S| > 2? Можно ли с помощью этих пар передать сообщение?",
        (("p", "x"), ("S", "x")),
        (Parameter("p", "Доля запутанных пар p", "", 0, 1, 1, 0.05),
         Parameter("theta", "Угол между соседними осями θ", "°", 0, 90, 22.5, 2.5)),
        bell_pairs, axis_labels=("", ""),
    ),
)

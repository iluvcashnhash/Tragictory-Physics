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
        note="|ψ|² и Re ψ отложены от средней энергии. Масса электрона в арсениде галлия — 0,067mₑ.",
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
        ("Поставьте «Начальная ширина σ₀» 0,5 нм, «Среднее волновое число k₀» 3 нм⁻¹, «Масса частицы» 1 "
         "mₑ, «Время наблюдения» 20 фс. Нажмите «Запустить».",
         "Запишите Δx для времени наблюдения 4, 8, 12, 16 и 20 фс.",
         "В журнале постройте Δx² от t². Сравните наклон с (ħ/(2mσ₀))², где для электрона ħ/m = 0,1158 "
         "нм²/фс.",
         "При t = 10 фс поставьте k₀ = 0, затем 5 нм⁻¹. Меняется ли Δx? А ⟨x⟩?",
         "Поставьте t = 20 фс и сравните Δx при σ₀ = 0,5 и 1 нм. Какой пакет в конце шире?"),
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
        scene=(
            "Жёлтый холм вверху — вероятность найти частицу, белая точка — его середина, зелёный отрезок "
            "под ним — ширина от −Δx до +Δx. Голубая волна внизу — действительная часть волновой функции. "
            "Всё движется вправо и расплывается.\n\nНа нижнем графике жёлтая линия показывает, как растёт "
            "ширина Δx, серая — какой она была бы без расплывания. Белая вертикальная линия движется "
            "вместе со временем."
        ),
        idea=(
            "Чем точнее известно место частицы, тем менее определён её импульс: Δx·Δp не меньше ħ/2. Если "
            "импульс неточен, разные части волны движутся с разной скоростью и пакет расширяется.\n\nДля "
            "такого пакета Δx² = σ₀² + (Δp·t/m)². Поэтому график Δx² от t² — прямая: сдвиг равен σ₀², а "
            "наклон — квадрату разброса скоростей."
        ),
        explanation=(
            "При σ₀ = 0,5 нм наклон равен 0,0134 нм²/фс² — это (0,1158/(2·0,5))², сдвиг равен 0,25 нм². К "
            "20 фс ширина растёт с 0,5 до 2,37 нм. Пакет с σ₀ = 1 нм к этому времени уже: 1,53 нм. Узкий "
            "пакет имеет больший разброс импульса и расплывается быстрее.\n\nНачальная скорость на ширину не "
            "влияет: при любом k₀ через 10 фс Δx = 1,26 нм, меняется только ⟨x⟩.\n\nПроизведение Δx·Δp равно "
            "ħ/2 лишь при t = 0. Потом Δx растёт, а Δp у свободной частицы постоянно. Частая ошибка — "
            "думать, что расплывается сам электрон: растёт неопределённость его места."
        ),
    ),
    Experiment(
        "quantum.harmonic-oscillator",
        "Найти энергию кванта и сравнить стационарные и колеблющиеся состояния электрона в параболической квантовой точке.",
        ("Поставьте «Начальный сдвиг» 0 и «Энергия кванта ħω» 5 мэВ. Запишите в журнал шесть измерений: "
         "«Номер состояния n» 0, 1, 2, 3, 4, 5.",
         "Постройте E от n. Наклон равен ħω, сдвиг прямой — ħω/2.",
         "При n = 0 и сдвиге 0 нажмите «Запустить». Движется ли жёлтая кривая?",
         "Поставьте сдвиг 20 нм и запустите снова. Сравните движение жёлтого холма с белым шариком и "
         "найдите период по нижнему графику.",
         "Сравните ширину Δx при ħω = 5 и 20 мэВ."),
        (Quantity("n", "n"), Quantity("quantum", "ħω", "мэВ"), Quantity("d", "сдвиг", "нм"),
         Quantity("E", "⟨E⟩", "мэВ", 0.005), Quantity("dx", "Δx", "нм", 0.01),
         Quantity("product", "Δx·Δp/ħ"), Quantity("period", "T", "пс", 0.005)),
        "Почему при нулевом сдвиге |ψ|² не движется? Чему равна энергия нулевых колебаний?",
        (("n", "x"), ("E", "x")),
        (Parameter("n", "Номер состояния n", "", 0, 6, 0, 1),
         Parameter("d", "Начальный сдвиг", "нм", 0, 40, 20, 1),
         Parameter("quantum", "Энергия кванта ħω", "мэВ", 2, 20, 5, 0.5)),
        quantum_oscillator, equal_axes=False, axis_labels=("x, нм", "энергия, мэВ"),
        scene=(
            "Белая парабола — энергетическая яма, серые черты в ней — разрешённые уровни. Жёлтый холм "
            "показывает, где находят электрон, голубая линия — действительную часть его волны, зелёный "
            "пунктир — среднюю энергию. Белый шарик скользит по яме как обычное тело.\n\nНа нижнем графике "
            "жёлтая линия — среднее положение электрона, две серые — его разброс ±Δx, белая вертикальная —"
            " текущий момент."
        ),
        idea=(
            "Осциллятор — это частица, которую возвращает сила, пропорциональная смещению, как шарик на "
            "пружине. В квантовом осцилляторе уровни идут ровной лестницей: Eₙ = ħω(n + 1/2).\n\nПоэтому "
            "график E от n — прямая. Наклон равен энергии кванта ħω, а сдвиг ħω/2 показывает, что даже в "
            "самом низком состоянии энергия не равна нулю."
        ),
        explanation=(
            "При ħω = 5 мэВ наклон 5 мэВ, сдвиг 2,5 мэВ — это энергия нулевых колебаний ħω/2. Полностью "
            "остановить электрон нельзя: тогда были бы точно известны и место, и скорость.\n\nПри нулевом "
            "сдвиге состояние стационарно: волна колеблется, но |ψ|² стоит на месте. При сдвиге 20 нм холм"
            " качается точно вместе с шариком, период 827 фс, ширина 10,7 нм не меняется. При ħω = 20 мэВ "
            "яма круче, и Δx вдвое меньше: 5,3 нм.\n\nСтройте лестницу E(n) только при нулевом сдвиге. Сдвиг "
            "добавляет энергию: при 20 нм и n = 0 она равна 6,9 мэВ."
        ),
    ),
    Experiment(
        "quantum.perturbation",
        "Определить, при какой силе возмущения λx⁴ теория возмущений перестаёт описывать уровни осциллятора.",
        ("Поставьте «Номер уровня n» 0. Меняйте «Сила возмущения λ» от 0 до 0,3 и следите, как расходятся "
         "кривые на нижнем графике.",
         "Запишите в журнал пять измерений: λ = 0,004; 0,008; 0,012; 0,016 и 0,02.",
         "Постройте ошибку 1-го порядка от λ². Сравните наклон с теоретическим 21/8 ≈ 2,6 для очень малых "
         "λ.",
         "Увеличивайте λ от 0,1 шагами по 0,002. Найдите значение, при котором 2-й порядок окажется дальше"
         " от точной энергии, чем 1-й.",
         "Поставьте n = 3 и повторите поиск, начиная с λ = 0,04."),
        (Quantity("n", "n"), Quantity("lam", "λ"), Quantity("E", "E точная", "ħω"),
         Quantity("E1", "E, 1-й порядок", "ħω"), Quantity("E2", "E, 2-й порядок", "ħω"),
         Quantity("err", "ошибка 1-го порядка", "ħω")),
        "Почему для высоких уровней приближение портится раньше? Почему вторая поправка отрицательна?",
        (("lam", "x²"), ("err", "x")),
        (Parameter("n", "Номер уровня n", "", 0, 5, 0, 1),
         Parameter("lam", "Сила возмущения λ", "", 0, 0.3, 0.02, 0.002)),
        anharmonic, equal_axes=False, axis_labels=("x, осцилляторные длины", "энергия, ħω"),
        scene=(
            "Серый пунктир — яма обычного осциллятора, его уровень и волна. Белая линия — яма с добавкой "
            "λx⁴: её стенки круче. Голубая линия — новый точный уровень, жёлтая кривая — новая волновая "
            "функция.\n\nНа нижнем графике энергия уровня при разных λ: жёлтая линия — точный расчёт, голубая"
            " — первый порядок, красная — второй. Белая вертикальная линия отмечает выбранное λ."
        ),
        idea=(
            "Точно решить задачу часто нельзя. Тогда берут похожую решённую задачу и добавляют поправки: "
            "первую ~λ, вторую ~λ². Такой способ называется теорией возмущений.\n\nПервый порядок не "
            "учитывает поправку ~λ². Поэтому его ошибка при малых λ пропорциональна λ², а график ошибки от"
            " λ² — почти прямая. Её наклон показывает размер второй поправки."
        ),
        explanation=(
            "Для n = 0 наклон получается около 2,3. Он меньше 2,6, потому что при λ до 0,02 уже заметна "
            "третья поправка; чем меньше λ, тем ближе наклон к 2,6.\n\nВторой порядок становится хуже первого"
            " при λ ≈ 0,16 для n = 0 и уже при 0,058 для n = 3. Волна высокого уровня шире и заходит туда,"
            " где x⁴ велико, поэтому возмущение для неё сильнее.\n\nВторая поправка основного уровня "
            "отрицательна: волна перестраивается, немного сжимается и снижает энергию. Первый порядок "
            "этого не видит и завышает ответ.\n\nЧастая ошибка — считать, что больше поправок всегда лучше. "
            "При большом λ красная линия даже идёт вниз."
        ),
    ),
    Experiment(
        "quantum.scattering",
        "Измерить сечение рассеяния нейтронов на непроницаемом шаре для длинных и коротких волн.",
        ("Поставьте «Радиус шара a» 4 фм, «Энергия нейтрона» 5 МэВ и нажмите «Запустить». Найдите за шаром"
         " ослабленную волну — тень.",
         "Поставьте энергию 0,1 МэВ. Запишите σ для радиусов 1, 2, 3, 4 и 5 фм.",
         "В журнале постройте σ от a² и сравните наклон с 4π ≈ 12,6.",
         "Поставьте a = 10 фм и посмотрите σ/(πa²) при энергии 0,1; 1; 5; 10 и 20 МэВ.",
         "При a = 10 фм и энергии 20 МэВ сравните dσ/dΩ для «Угол детектора θ» 0 и 180°. Повторите при 0,1"
         " МэВ."),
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
        scene=(
            "Нейтронная волна приходит слева и огибает твёрдый шар, белый круг. Жёлтые и голубые полосы — "
            "гребни и впадины волны, тёмные места — где волна слаба. Зелёный луч показывает направление на"
            " детектор.\n\nНижний график: жёлтая кривая — во сколько раз (в логарифмах) рассеяние под каждым "
            "углом сильнее, чем у обычного шарика; серая линия на нуле — обычный шарик. Белая вертикальная"
            " линия отмечает угол детектора."
        ),
        idea=(
            "Сечение σ — это площадь мишени, которую «видит» летящая частица. Для пули она равна площади "
            "круга πa². Но нейтрон — волна, и он огибает шар.\n\nЕсли волна намного длиннее шара, σ = 4πa². "
            "Поэтому при малой энергии график σ от a² почти прямая с наклоном около 4π. Сравнение σ с πa² "
            "показывает, насколько важны волновые свойства."
        ),
        explanation=(
            "При 0,1 МэВ наклон равен 12,1 — чуть меньше 4π ≈ 12,6, так как ka не равно нулю (0,35 при a ="
            " 5 фм). Сечение почти вчетверо больше площади круга: длинная волна чувствует шар со всех "
            "сторон.\n\nПри a = 10 фм и 20 МэВ σ/(πa²) = 2,4 и медленно стремится к 2, а не к 1. Одну площадь"
            " πa² дают отражённые волны, ещё одну — волны, которые гасят исходную за шаром и создают тень."
            " Тень видна справа от шара.\n\nПоэтому при 20 МэВ вперёд рассеивается примерно в 150 раз больше,"
            " чем назад (3876 и 25 фм²/ср), при 0,1 МэВ — лишь в 3,7 раза. Модель считает шар "
            "непроницаемым, настоящее ядро нейтроны частично поглощает."
        ),
    ),
    Experiment(
        "quantum.density-matrix",
        "Проверить неравенство Белла (CHSH) на парах фотонов и найти долю запутанных пар, нужную для его нарушения.",
        ("Поставьте «Доля запутанных пар p» 1 и «Угол между соседними осями θ» 22,5°. Нажмите «Запустить» "
         "и сравните, как часто левый и правый фотоны попадают в одинаковые каналы.",
         "Меняйте θ от 0 до 90° и найдите угол с наибольшим S. Оси анализаторов в четырёх сериях: a = 0, b"
         " = θ, a′ = 2θ, b′ = 3θ.",
         "Верните 22,5° и запишите S для p = 0,2; 0,4; 0,6; 0,8 и 1.",
         "В журнале постройте S от p. По прямой найдите p, при котором S = 2.",
         "Поставьте p = 0,5. Проверьте: мера запутанности C больше нуля, а S меньше 2."),
        (Quantity("p", "p"), Quantity("theta", "θ", "°"), Quantity("E", "E(a, b)", "", 0.01),
         Quantity("S", "S", "", 0.01), Quantity("purity", "Tr ρ²", "", 0.01),
         Quantity("tangle", "мера запутанности C")),
        "Какое предположение о природе исключают измерения с |S| > 2? Можно ли с помощью этих пар передать сообщение?",
        (("p", "x"), ("S", "x")),
        (Parameter("p", "Доля запутанных пар p", "", 0, 1, 1, 0.05),
         Parameter("theta", "Угол между соседними осями θ", "°", 0, 90, 22.5, 2.5)),
        bell_pairs, axis_labels=("", ""),
        scene=(
            "Белый кружок — источник, он испускает фотоны парами: жёлтый летит влево, голубой вправо. На "
            "пути стоят анализаторы a и b, зелёные чёрточки — их оси. Каждый фотон уходит в верхний канал "
            "(+1) или в нижний (−1).\n\nНа нижнем графике жёлтая кривая — величина S для разных углов, "
            "красные линии — границы 2 и −2 для «обычных» частиц. Белая вертикальная линия отмечает "
            "выбранный угол."
        ),
        idea=(
            "Можно думать, что фотоны заранее «договорились» об ответах при вылете. Тогда величина S, "
            "составленная из совпадений при четырёх сочетаниях осей, не превысит 2 — это неравенство "
            "Белла.\n\nЗапутанные пары дают до 2√2 ≈ 2,83. Если к ним подмешаны случайные пары, S "
            "пропорциональна доле p. График S от p — прямая через нуль с наклоном 2√2."
        ),
        explanation=(
            "Наибольшее S = 2,83 получается при θ = 22,5°. Наклон S от p тоже 2,83, граница S = 2 "
            "достигается при p = 0,71.\n\nЗначит, при p больше 0,71 нельзя считать, что у каждого фотона были"
            " готовые ответы, не зависящие от далёкого прибора.\n\nПри p = 0,5 S = 1,41, но C = 0,25: пары "
            "запутаны, хотя этот опыт нарушения не показывает. Запутанность появляется уже при p больше "
            "1/3.\n\nСообщение так передать нельзя. Каждый наблюдатель видит случайные +1 и −1 поровну, связь"
            " заметна только при сравнении записей. Не судите о S по 24 парам на экране: их слишком мало, "
            "а S рассчитано для очень большого числа пар."
        ),
    ),
)

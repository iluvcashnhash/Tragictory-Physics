"""Bench experiments for real gases and statistical physics."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap,
    Label, Line, Parameter, Quantity, Run,
)

K = 1.380649e-23
K_MEV = 0.08617333  # Boltzmann's constant, meV/K

# --- Van der Waals gas -------------------------------------------------------

# Critical temperature, K, and pressure, MPa.
FLUIDS = (("Углекислый газ", 304.1, 7.38), ("Азот", 126.2, 3.39), ("Вода", 647.1, 22.06),
          ("Ксенон", 289.7, 5.84))


def vdw_pressure(t, v):
    """Reduced equation of state: all quantities in units of critical values."""
    return 8 * t / (3 * v - 1) - 3 / v**2


def vdw_coexistence(y):
    """Exact binodal; ``y`` is half the entropy jump per particle divided by k.

    Equal pressures and chemical potentials of both phases reduce to one
    function f(y), so the curve needs no iterations.

    Returns:
        Reduced temperature, pressure, liquid and gas volumes.
    """
    y = np.asarray(y, float)
    small = y < 0.02
    safe = np.where(small, 1.0, y)
    f = np.where(small, (1 - y**2 / 10) / 2,
                 (safe * np.cosh(safe) - np.sinh(safe)) / (np.sinh(safe) * np.cosh(safe) - safe))
    g = 1 + 2 * f * np.cosh(y) + f**2
    t = 27 / 4 * f * (f + np.cosh(y)) / g**2
    p = 27 * f**2 * (1 - f**2) / g**2
    return t, p, (1 + np.exp(-y) / f) / 3, (1 + np.exp(y) / f) / 3


def vdw_saturation(t: float) -> tuple[float, float, float] | None:
    """Pressure and both volumes at the reduced temperature; None above critical."""
    if t >= 1:
        return None
    low, high = 0.0, 40.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if vdw_coexistence(middle)[0] > t else (low, middle)
    return tuple(float(x) for x in vdw_coexistence(low)[1:])


def van_der_waals(p) -> Run:
    """A cylinder with a real gas compressed at a constant temperature."""
    _, critical_t, critical_p = FLUIDS[int(p["fluid"])]
    t, v = p["t"], p["v"]
    phases = vdw_saturation(t)
    volumes = np.geomspace(0.36, 8, 400)
    isotherm = vdw_pressure(t, volumes)
    real, pressure, liquid = isotherm, vdw_pressure(t, v), None
    if phases:
        saturated, v_liquid, v_gas = phases
        real = np.where((volumes > v_liquid) & (volumes < v_gas), saturated, isotherm)
        liquid = min(1.0, max(0.0, (v_gas - v) / (v_gas - v_liquid)))
        if 0 < liquid < 1:
            pressure = saturated
    t_line, p_line, v_left, v_right = vdw_coexistence(np.linspace(0, 4, 120))
    binodal_v = np.concatenate([v_left[::-1], v_right[1:]])
    binodal_p = np.concatenate([p_line[::-1], p_line[1:]])
    inside = binodal_v <= 8
    shown = lambda y: np.where((y <= 2.5) & (y >= -0.5), y, np.nan)

    # The cylinder lies on its side: its length is the volume, its height is 1.
    level = liquid * phases[1] / v if liquid else 0.0
    grid = np.random.default_rng(4).random((2, 700))
    density = (1 / phases[2] if 0 < liquid < 1 else 1 / v) if phases else 1 / v
    if liquid == 1:
        level, density = 1.0, 0.0
    gas = grid[:, :int(120 * density * v * (1 - level))]
    scene_lines = [Line(np.array([v, 0, 0, v]), np.array([1, 1, 0, 0]), WHITE, 3),
                   Line(np.array([v, v]), np.array([0, 1]), YELLOW, 7),
                   Line(np.array([v, v + 0.8]), np.array([0.5, 0.5]), YELLOW, 3)]
    clouds = [Cloud(gas[0] * v * 0.98 + 0.01 * v, level + (0.03 + 0.94 * gas[1]) * (1 - level), BLUE, 5)]
    if level:
        columns, rows = np.meshgrid(np.linspace(0.02, 0.98, max(8, int(28 * v))) * v,
                                    np.arange(0.025, level, 0.05))
        clouds.append(Cloud(columns.ravel(), rows.ravel(), "#2f6fc0", 6))
    if phases is None:
        state = "Выше критической температуры газ сжимается без разделения на фазы."
    elif liquid == 0:
        state = "В цилиндре только газ."
    elif liquid == 1:
        state = "В цилиндре только жидкость: давление резко растёт при сжатии."
    else:
        state = "Жидкость и насыщенный пар в равновесии: давление не зависит от объёма."
    return Run(
        STILL,
        {"T": t * critical_t, "p": pressure * critical_p, "ps": phases and phases[0] * critical_p,
         "liquid": liquid if liquid is None else 100 * liquid},
        lines=scene_lines, clouds=clouds,
        labels=[Label("поршень", v + 0.45, 0.65, YELLOW)],
        curves=[Curve("уравнение Ван-дер-Ваальса", shown(isotherm), GREY, x=volumes),
                Curve("равновесная изотерма, p/pₖ", shown(real), YELLOW, x=volumes),
                Curve("граница двух фаз", binodal_p[inside], GREEN, x=binodal_v[inside])],
        curve_axis="V/Vₖ", marker=v, note=state, view=((-0.2, 9), (-0.35, 1.35)),
    )


# --- Canonical ensemble ------------------------------------------------------

TWO_LEVELS, OSCILLATOR = 0, 1


def level_system(kind: int, gap: float, t):
    """Mean energy (units of the gap) and heat capacity (units of k) per particle."""
    x = gap / (K_MEV * np.asarray(t, float))
    decay = np.exp(-x)
    if kind == TWO_LEVELS:
        return decay / (1 + decay), x**2 * decay / (1 + decay) ** 2
    return decay / -np.expm1(-x), x**2 * decay / np.expm1(-x) ** 2


def canonical(p) -> Run:
    """Particles exchange energy with a thermostat and jump between levels."""
    kind, gap, t = int(p["kind"]), p["gap"], p["t"]
    x = gap / (K_MEV * t)
    ratio = math.exp(-x)
    count = 2 if kind == TWO_LEVELS else 13
    # Each particle is redrawn from the canonical distribution now and then.
    rng = np.random.default_rng(12)
    frames, particles = 150, 240
    chance = 1 - rng.random((frames, particles))
    # P(n ≥ k) = ratio^k for the oscillator, so its level is a rounded logarithm.
    drawn = (np.where(chance < ratio / (1 + ratio), 1, 0) if kind == TWO_LEVELS
             else np.floor(np.log(chance) / -x))
    jumps = rng.random((frames, particles)) < 0.06
    jumps[0] = True
    latest = np.maximum.accumulate(np.where(jumps, np.arange(frames)[:, None], 0), axis=0)
    levels = np.take_along_axis(drawn, latest, axis=0)
    column = np.linspace(0.03, 0.97, particles)
    wobble = 0.22 * rng.random(particles) + 0.05
    energy, capacity = level_system(kind, gap, t)
    temperatures = np.linspace(5, 600, 300)
    energies, capacities = level_system(kind, gap, temperatures)
    top = 1.6 if kind == TWO_LEVELS else count
    return Run(
        np.linspace(0, 10, frames),
        {"ratio": ratio, "u": float(energy) * gap, "c": float(capacity)},
        lines=[Line(np.array([0, 1]), np.full(2, n), GREY) for n in range(count)],
        clouds=[Cloud(np.broadcast_to(column, levels.shape), levels + wobble, YELLOW, 6)],
        curves=[Curve("энергия U/ε", energies, BLUE, x=temperatures),
                Curve("теплоёмкость C/k", capacities, YELLOW, x=temperatures)],
        curve_axis="T, К", marker=t,
        note=f"ε/k = {gap / K_MEV:.0f} К. Энергия отсчитана от нижнего уровня. " + (
            "Теплоёмкость имеет максимум, когда kT составляет около 0,42 ε." if kind == TWO_LEVELS
            else "При kT ≫ ε теплоёмкость стремится к k. Показаны нижние 13 уровней, частицы выше них не видны."),
        view=((-0.03, 1.03), (-0.15, top)), playback=10,
    )


# --- Quantum statistics ------------------------------------------------------

FERMI, BOSE, BOLTZMANN = 1, -1, 0


def occupation(energy, mu: float, t: float, kind: int):
    """Mean number of particles in a state: +1 Fermi, −1 Bose, 0 Boltzmann."""
    x = np.minimum((np.asarray(energy, float) - mu) / t, 600)
    if kind == BOSE:
        return 1 / np.expm1(x)
    if kind == BOLTZMANN:
        return np.exp(-x)
    return 1 / (np.exp(x) + 1)


def chemical_potential(energies: np.ndarray, number: float, t: float, kind: int) -> float:
    """Solve Σn = N by bisection; the sum grows with μ."""
    if kind == BOLTZMANN:
        return t * math.log(number / np.exp(-energies / t).sum())
    if kind == BOSE:  # −μ between T·ln(1 + 1/N) (all in the ground state) and a large value
        low, high = -t * 60 - 1, -t * math.log1p(1 / number)
    else:
        low, high = -t * 60 - 1, number + 60 * t
    for _ in range(70):
        middle = (low + high) / 2
        if occupation(energies, middle, t, kind).sum() < number:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def quantum_statistics(p) -> Run:
    """The same mean number of particles on equidistant levels, three statistics.

    Energies are in units of the level spacing, temperature in units of spacing/k.
    """
    number, t, level = p["n"], p["t"], p["level"]
    energies = np.arange(int(number + 45 * t) + 41, dtype=float)
    shown = energies[:41]
    results, curves, lines = {}, [], []
    for place, (key, name, kind, color) in enumerate((
            ("f", "Ферми — Дирак", FERMI, YELLOW), ("b", "Бозе — Эйнштейн", BOSE, GREEN),
            ("c", "Больцман", BOLTZMANN, BLUE))):
        mu = chemical_potential(energies, number, t, kind)
        filled = occupation(energies, mu, t, kind)
        results["mu_" + key] = mu
        results["n_" + key] = float(filled[int(level)])
        results["e_" + key] = float((filled * energies).sum())
        smooth = np.linspace(0, 40, 321)
        y = occupation(smooth, mu, t, kind)
        curves.append(Curve(name, np.where(y <= 3, y, np.nan), color, x=smooth))
        # Bars: one unit of occupation is as long as one bar of a full Fermi level.
        gap = np.full(len(shown), np.nan)
        x = np.column_stack([np.full(len(shown), 4.4 * place),
                             4.4 * place + np.minimum(filled[:41], 4), gap]).ravel()
        lines.append(Line(x, np.repeat(shown, 3), color, 5))
        lines.append(Line(np.full(2, 4.4 * place), np.array([-0.5, 40.5]), GREY))
        lines.append(Line(4.4 * place + np.array([0, 4]), np.full(2, level), WHITE, 1, dash=True))
    return Run(
        STILL, results, lines=lines,
        labels=[Label(name, 4.4 * i + 2, 43, color) for i, (name, color) in enumerate(
            (("Ферми — Дирак", YELLOW), ("Бозе — Эйнштейн", GREEN), ("Больцман", BLUE)))],
        curves=curves, curve_axis="энергия уровня, ħω", marker=level,
        note="Длина полоски — среднее число частиц на уровне (полоски длиннее 4 обрезаны). "
             "Белый пунктир — выбранный уровень.",
        view=((-0.3, 13.2), (-1.5, 45)),
    )


# --- Ising model -------------------------------------------------------------

CRITICAL = 2 / math.log(1 + math.sqrt(2))
ROWS, COLUMNS = 64, 96
SPINS = ROWS * COLUMNS


def onsager_magnetisation(t):
    """Spontaneous magnetisation of the infinite square lattice, J = k = 1."""
    t = np.asarray(t, float)
    inside = 1 - np.sinh(2 / np.minimum(t, CRITICAL)) ** -4.0
    return np.where(t < CRITICAL, np.maximum(inside, 0) ** 0.125, 0.0)


def ising_run(t: float, field: float, ordered: bool, sweeps: int = 1000, frames: int = 50):
    """Metropolis dynamics on a torus; the two sublattices are updated in turn.

    Neighbours of a black cell are all white, so a whole sublattice can be
    updated at once without breaking detailed balance.

    Returns:
        Snapshots ``(frames, ROWS, COLUMNS)`` and, for every fourth sweep, magnetisation
        and energy per spin. Snapshot k is taken after sweep k²·sweeps/(frames−1)².
    """
    rng = np.random.default_rng(2024)
    half = COLUMNS // 2
    black, white = (np.ones((2, ROWS, half), np.int8) if ordered
                    else (rng.integers(0, 2, (2, ROWS, half), np.int8) * 2 - 1))
    # chance[s·(sum of neighbours) + 4 + 9·(s > 0)] is the probability of a flip.
    products = np.arange(-4, 5)
    chance = np.concatenate([np.exp(np.minimum(-2 * (products + s * field) / t, 0)) for s in (-1, 1)])
    chance = chance.astype(np.float32)
    rows, columns = np.indices((ROWS, COLUMNS))
    is_black = (rows + columns) % 2 == 0
    even, odd = slice(0, None, 2), slice(1, None, 2)

    def neighbours(other, shifted, straight):
        """Sum of four neighbours; ``shifted`` rows have the fourth one at column + 1."""
        total = 2 * other
        total[1:] += other[:-1]
        total[0] += other[-1]
        total[:-1] += other[1:]
        total[-1] += other[0]
        side = np.empty_like(other)
        side[shifted, :-1] = other[shifted, 1:]
        side[shifted, -1] = other[shifted, 0]
        side[straight, 1:] = other[straight, :-1]
        side[straight, 0] = other[straight, -1]
        return total - other + side

    def picture():
        full = np.empty((ROWS, COLUMNS), np.int8)
        full[is_black], full[~is_black] = black.ravel(), white.ravel()
        return full

    wanted = np.round((np.arange(frames) / (frames - 1)) ** 2 * sweeps).astype(int)
    shots, m, e = [picture()], [], []
    for sweep in range(sweeps):
        dice = rng.random((2, ROWS, half), dtype=np.float32)
        # Even rows: black at columns 0, 2, …; the row's white cell k is to the right of black k.
        near = black * neighbours(white, odd, even) + 4 + 9 * (black > 0)
        black *= 1 - 2 * (dice[0] < chance.take(near))
        around = white * neighbours(black, even, odd)
        flip = 1 - 2 * (dice[1] < chance.take(around + 4 + 9 * (white > 0)))
        white *= flip
        if sweep % 4 == 3:
            # Every bond joins a black and a white cell, so the white sums hold all bonds.
            m.append((int(black.sum()) + int(white.sum())) / SPINS)
            e.append(-int((around * flip).sum()) / SPINS - field * m[-1])
        shots.extend(picture() for _ in range(np.count_nonzero(wanted == sweep + 1)))
    while len(shots) > frames:  # sweep 0 may be requested more than once
        shots.pop(0)
    return np.array(shots, dtype=float), np.array(m), np.array(e)


def ising(p) -> Run:
    """Square Ising lattice; temperature in units of J/k, field in units of J."""
    t, field = p["t"], p["h"]
    shots, m, e = ising_run(t, field, p["start"] > 0)
    settled = slice(len(m) // 2, None)
    magnetisation, energy = float(np.abs(m[settled].mean())), float(e[settled].mean())
    susceptibility = float(m[settled].var() * SPINS / t)
    temperatures = np.concatenate([np.linspace(1, 2.2, 60), np.linspace(2.2, CRITICAL, 60),
                                   np.linspace(CRITICAL, 5, 20)])
    return Run(
        np.linspace(0, 8, len(shots)),
        {"m": magnetisation, "e": energy, "chi": susceptibility},
        heatmaps=[Heatmap(shots, (0, COLUMNS), (0, ROWS), (-1, 1))],
        curves=[Curve("Онсагер, бесконечная решётка, h = 0", onsager_magnetisation(temperatures), BLUE,
                      x=temperatures),
                Curve("измеренная |m|", np.array([magnetisation]), YELLOW, x=np.array([t]), points=True)],
        curve_axis="T, J/k", marker=t,
        note="Показано 1000 проходов по решётке, средние взяты по второй половине. Если начать с хаоса "
             "ниже критической точки, среднее может не успеть установиться.",
        playback=8,
    )


# --- Fluctuations ------------------------------------------------------------

def brownian_trap(p) -> Run:
    """Overdamped Brownian particles, free or in a harmonic optical trap.

    Lengths are in micrometres. The step of the Ornstein–Uhlenbeck process is
    exact for any interval, so the time grid does not affect the statistics.
    """
    radius, t, eta, stiffness, span = (p[k] for k in ("a", "temp", "eta", "trap", "t"))
    friction = 6 * math.pi * eta * 1e-3 * radius * 1e-6  # N·s/m
    diffusion = K * t / friction * 1e12  # μm²/s
    rate = stiffness * 1e-9 / friction  # 1/s
    time = np.linspace(0, span, 301)
    step = time[1]
    keep = math.exp(-rate * step)
    spread = math.sqrt(2 * diffusion * step if not rate else diffusion / rate * -math.expm1(-2 * rate * step))
    rng = np.random.default_rng([round(1000 * v) for v in (radius, t, eta, stiffness, span)])
    kicks = rng.standard_normal((300, 2, 2000)) * spread
    path = np.zeros((301, 2, 2000))
    for i in range(300):
        path[i + 1] = keep * path[i] + kicks[i]
    measured = (path**2).sum(axis=1).mean(axis=1)
    theory = 4 * diffusion * time if not rate else 2 * diffusion / rate * -np.expm1(-2 * rate * time)
    edge = 3 * math.sqrt(theory[-1] / 2)
    angle = np.linspace(0, 2 * math.pi, 80)
    ring = math.sqrt(theory[-1])
    return Run(
        time, {"r2": float(measured[-1]), "D": diffusion,
               "tau": 1 / rate if rate else None},
        bodies=[Body(path[:, 0, 0], path[:, 1, 0], YELLOW, 14, trail=True)],
        clouds=[Cloud(path[:, 0, 1:400], path[:, 1, 1:400], BLUE, 4)],
        lines=[Line(ring * np.cos(angle), ring * np.sin(angle), GREEN, dash=True)],
        curves=[Curve("⟨r²⟩ 2000 частиц, мкм²", measured, YELLOW),
                Curve("теория", theory, GREEN)],
        note="Зелёная окружность — среднеквадратичное смещение к концу опыта. "
             + ("Ловушка удерживает частицы: разброс перестаёт расти." if rate else
                "Ловушка выключена: частицы свободно расходятся."),
        view=((-2 * edge, 2 * edge), (-edge, edge)), playback=8,
    )


EXPERIMENTS = (
    Experiment(
        "thermal.van-der-waals",
        "Сжать реальный газ до жидкости и найти зависимость давления насыщенного пара от температуры.",
        ("Оставьте углекислый газ и T/Tₖ = 0,85. Уменьшайте «Объём V/Vₖ» от 8 до 0,5. Заметьте, при каких "
         "объёмах появляется жидкость и исчезает пар.",
         "Установите V/Vₖ = 2 и запишите pₙ при T/Tₖ = 0,7; 0,75; 0,8; 0,85; 0,9; 0,95 и 0,98.",
         "Постройте график: по вертикали pₙ с преобразованием ln x, по горизонтали T (в кельвинах) с "
         "преобразованием 1/x. Найдите наклон.",
         "Установите T/Tₖ = 1,1 и снова уменьшайте объём от 8 до 0,5. Появилась ли граница фаз?",
         "Верните 0,85 и V/Vₖ = 2, смените вещество на воду. Изменился ли вид изотермы? А давление в "
         "мегапаскалях?"),
        (Quantity("t", "T/Tₖ"), Quantity("v", "V/Vₖ"), Quantity("T", "T", "К", 0.002),
         Quantity("p", "p", "МПа", 0.01), Quantity("ps", "pₙ", "МПа", 0.01),
         Quantity("liquid", "доля жидкости по массе", "%", 0.01)),
        "Почему давление не меняется, пока в цилиндре есть обе фазы? Какую оценку теплоты испарения даёт наклон?",
        (("T", "1/x"), ("ps", "ln x")),
        (Parameter("fluid", "Вещество", "", 0, 3, 0, 1,
                   tuple((name, i) for i, (name, _, _) in enumerate(FLUIDS))),
         Parameter("t", "Температура T/Tₖ", "", 0.7, 1.3, 0.85, 0.01),
         Parameter("v", "Объём V/Vₖ", "", 0.5, 8, 2, 0.1)),
        van_der_waals, equal_axes=False, axis_labels=("объём V/Vₖ", ""),
        scene="Вверху цилиндр с жёлтым поршнем: светлые голубые точки — газ, плотные синие ряды внизу — "
              "жидкость. Длина цилиндра — объём в долях критического. На нижнем графике жёлтая линия — настоящая "
              "изотерма, её горизонтальный участок — одновременное существование жидкости и пара; серая волна — "
              "уравнение Ван-дер-Ваальса; зелёная кривая — граница двухфазной области. Белая черта — выбранный "
              "объём.",
        idea="Ниже критической температуры сжатый газ начинает конденсироваться, и давление перестаёт расти: оно "
             "равно давлению насыщенного пара pₙ. Это давление быстро растёт с температурой. По уравнению "
             "Клапейрона — Клаузиуса, если пар считать идеальным, ln pₙ линейно зависит от 1/T, а наклон равен "
             "−L/R, где L — молярная теплота испарения.",
        explanation="При T = 0,85 Tₖ жидкость появляется при V около 3,1 Vₖ, а пар исчезает между 0,6 и 0,5 Vₖ. "
                    "Между ними давление 3,72 МПа: при сжатии лишь растёт доля жидкости, а плотности обеих фаз "
                    "прежние. При 0,5 Vₖ давление уже 11,8 МПа — жидкость сжимается трудно.\n\n"
                    "Для углекислого газа наклон около −1140 К, откуда L ≈ 1140·8,31 ≈ 9,5 кДж/моль. Это оценка: "
                    "вблизи Tₖ пар далёк от идеального. При 1,1 Tₖ границы фаз нет ни при каком объёме.\n\n"
                    "Модель качественная: для воды она даёт около 20 кДж/моль вместо настоящих 41 при 100 °C. В "
                    "долях критических величин изотермы всех веществ здесь одинаковы.",
    ),
    Experiment(
        "thermal.ensembles",
        "Проверить распределение Больцмана и найти расстояние между уровнями по температурной зависимости.",
        ("Оставьте «Два уровня» и ε = 20 мэВ, нажмите «Запустить». Запишите N₁/N₀ при температурах 60, 80, 100, "
         "150, 200, 300, 400 и 600 К.",
         "Постройте график: по вертикали N₁/N₀ с преобразованием ln x, по горизонтали T с преобразованием 1/x. "
         "Наклон равен −ε/k, где k = 0,0862 мэВ/К.",
         "Меняйте температуру от 60 до 150 К с шагом 10 К и найдите наибольшее C/k. Сравните kT при этой "
         "температуре с ε.",
         "Установите 600 К и переключите систему на гармонический осциллятор. Как и почему изменилась "
         "теплоёмкость?"),
        (Quantity("gap", "ε", "мэВ"), Quantity("t", "T", "К"), Quantity("ratio", "N₁/N₀", "", 0.01),
         Quantity("u", "U", "мэВ", 0.01), Quantity("c", "C/k", "", 0.01)),
        "Почему теплоёмкость обеих систем исчезает при низкой температуре, а при высокой ведёт себя по-разному?",
        (("t", "1/x"), ("ratio", "ln x")),
        (Parameter("kind", "Система", "", 0, 1, 0, 1,
                   (("Два уровня", TWO_LEVELS), ("Гармонический осциллятор", OSCILLATOR))),
         Parameter("gap", "Расстояние между уровнями ε", "мэВ", 2, 50, 20, 1),
         Parameter("t", "Температура", "К", 10, 600, 200, 10)),
        canonical, equal_axes=False, axis_labels=("", "энергия, ε"),
        scene="Серые горизонтальные линии — уровни энергии, жёлтые точки — 240 частиц, которые обмениваются "
              "энергией с термостатом и время от времени перескакивают между уровнями. Небольшой разброс точек "
              "над линией сделан только для наглядности. На нижнем графике по горизонтали температура: голубая "
              "кривая — средняя энергия в единицах ε, жёлтая — теплоёмкость в единицах k. Белая черта — "
              "выбранная температура.",
        idea="В тепловом равновесии вероятность занять уровень убывает с энергией как exp(−E/kT) — это "
             "распределение Больцмана. Для двух соседних уровней N₁/N₀ = exp(−ε/kT), а логарифм отношения "
             "линейно зависит от 1/T. Наклон графика равен −ε/k: так по населённостям, например по яркости "
             "спектральных линий, находят расстояние между уровнями или температуру.",
        explanation="При ε = 20 мэВ наклон около −232 К; умножив на k = 0,0862 мэВ/К, получаем 20 мэВ. При 200 К "
                    "отношение N₁/N₀ = 0,31: наверху втрое меньше частиц, чем внизу.\n\n"
                    "Теплоёмкость двух уровней максимальна (0,44 k) примерно при 100 К, где kT ≈ 0,43 ε. При "
                    "низкой температуре энергии kT не хватает для скачка, и обе теплоёмкости стремятся к нулю. "
                    "При 600 К у двух уровней она упала до 0,04 k: уровни заселены почти поровну, и принимать "
                    "энергию больше некуда. У осциллятора уровней бесконечно много, и его теплоёмкость 0,99 k "
                    "приближается к классическому k.\n\n"
                    "Точек мало, поэтому их доля наверху колеблется; в журнал попадают средние по ансамблю.",
    ),
    Experiment(
        "thermal.quantum-statistics",
        "Сравнить заполнение уровней фермионами, бозонами и классическими частицами.",
        ("Установите «Среднее число частиц» 25, «Температура kT/ħω» 0,5. Сравните три столбца: где частицы "
         "лежат по одной, а где собрались внизу?",
         "Запишите в журнал энергию фермионов при температуре 0,5; 1; 2; 3; 4 и 5.",
         "Постройте график: по вертикали «E Ферми», по горизонтали kT с преобразованием x². Сравните наклон с "
         "π²/6 ≈ 1,64 (формула верна, пока kT намного меньше Nħω).",
         "Установите N = 2, температуру 20 и уровень 10. Сравните три числа n: заметна ли разница?",
         "Верните N = 25 и сравните «μ Бозе» при температуре 4; 2 и 0,5."),
        (Quantity("n", "N"), Quantity("t", "kT", "ħω"), Quantity("level", "уровень", "ħω"),
         Quantity("n_f", "n Ферми"), Quantity("n_b", "n Бозе"), Quantity("n_c", "n Больцмана"),
         Quantity("mu_f", "μ Ферми", "ħω"), Quantity("mu_b", "μ Бозе", "ħω"),
         Quantity("e_f", "E Ферми", "ħω", 0.002)),
        "Почему энергия фермионов при охлаждении не стремится к нулю? При каком условии квантовые распределения неотличимы от классического?",
        (("t", "x²"), ("e_f", "x")),
        (Parameter("n", "Среднее число частиц", "", 2, 25, 10, 1),
         Parameter("t", "Температура kT/ħω", "", 0.5, 20, 2, 0.5),
         Parameter("level", "Уровень энергии", "ħω", 0, 40, 10, 1)),
        quantum_statistics, equal_axes=False, axis_labels=("", "энергия уровня, ħω"),
        scene="Три столбца — одни и те же уровни энергии с равным шагом ħω, заполненные по-разному: жёлтый — "
              "фермионы, зелёный — бозоны, голубой — классические частицы. Длина полоски — среднее число частиц "
              "на уровне, полоски длиннее 4 обрезаны. Белый пунктир — выбранный уровень. Нижний график — те же "
              "три распределения в зависимости от энергии, белая черта отмечает выбранный уровень.",
        idea="Фермионы не могут занимать одно состояние вдвоём, поэтому при охлаждении заполняют нижние уровни "
             "по одному; бозоны, наоборот, собираются внизу. При нагреве энергию получают только фермионы вблизи "
             "границы заполнения, число которых пропорционально T. Каждый получает около kT, и энергия растёт "
             "как T². Поэтому график E от T² — прямая, отсекающая энергию основного состояния.",
        explanation="При N = 25 сдвиг прямой близок к 300 ħω: это сумма энергий уровней от 0 до 24. Энергия не "
                    "исчезает при охлаждении, потому что принцип Паули не пускает всех вниз. Наклон около 1,61 — "
                    "близко к π²/6 ≈ 1,64.\n\n"
                    "При N = 2 и kT = 20 ħω на уровне 10 в среднем 0,059, 0,060 и 0,059 частицы: квантовые "
                    "распределения совпадают с классическим, когда на каждом уровне много меньше одной частицы.\n\n"
                    "Химический потенциал бозонов отрицателен и при охлаждении от kT = 4 до 0,5 меняется от "
                    "−0,22 до −0,02 ħω. Нуля он не достигает: на нижнем уровне число частиц стало бы "
                    "бесконечным.",
    ),
    Experiment(
        "thermal.ising",
        "Наблюдать фазовый переход и найти критическую температуру решётки спинов.",
        ("Выберите «Все спины вверх» и поле 0, установите температуру 1,5 и нажмите «Запустить». Запишите |m| в "
         "журнал.",
         "Продолжите при температурах 1,8; 2; 2,1; 2,2; 2,25; 2,3; 2,35; 2,4; 2,5; 3 и 3,5.",
         "Рассмотрите график: по вертикали |m|, по горизонтали T. Прямую в журнале не учитывайте. Найдите место "
         "самого крутого спада и сравните с 2,269.",
         "Выберите по вертикали χ и найдите температуру, при которой восприимчивость наибольшая.",
         "Установите температуру 1,5 и «Хаос», запустите опыт и проследите за ростом доменов. Повторите с "
         "внешним полем 0,1 и −0,1."),
        (Quantity("t", "T", "J/k"), Quantity("h", "h", "J"), Quantity("m", "|m|"),
         Quantity("e", "E/N", "J"), Quantity("chi", "χ", "1/J")),
        "Почему на конечной решётке намагниченность выше критической точки не равна нулю точно? Что происходит с размером доменов вблизи перехода?",
        (("t", "x"), ("m", "x")),
        (Parameter("t", "Температура", "J/k", 1, 5, 2.2, 0.05),
         Parameter("h", "Внешнее поле", "J", -0.5, 0.5, 0, 0.05),
         Parameter("start", "Начальное состояние", "", 0, 1, 1, 1,
                   (("Все спины вверх", 1), ("Хаос", 0)))),
        ising, axis_labels=("", ""),
        scene="Каждая клетка решётки 96 × 64 — спин: жёлтый направлен вверх, голубой вниз. Соседям выгодно "
              "смотреть в одну сторону, а тепловое движение их переворачивает. Анимация показывает историю "
              "решётки от выбранного начала. На нижнем графике голубая кривая — точное решение Онсагера для "
              "бесконечной решётки, жёлтая точка — намагниченность в вашем опыте, белая черта — выбранная "
              "температура.",
        idea="Намагниченность |m| показывает, насколько спины одного направления преобладают. При низкой "
             "температуре побеждает порядок, при высокой — беспорядок, а между ними есть критическая точка. "
             "Здесь закон не выпрямляют: нужен сам график |m| от T с резким спадом. Второй признак — пик "
             "восприимчивости χ, которая измеряет колебания намагниченности.",
        explanation="|m| медленно падает от 0,99 при T = 1,5 до 0,72 при 2,25, а затем обрывается: 0,47 при 2,3 "
                    "и 0,02 при 2,4. Самая большая χ, около 110, получается при T = 2,3. Обе оценки близки к "
                    "точному значению 2,269 J/k.\n\n"
                    "На конечной решётке остаются случайные островки, и их вклады не гасят друг друга полностью. "
                    "Вблизи перехода островки вырастают почти до размера решётки, поэтому переход размыт, а "
                    "средние устанавливаются медленно: отдельные числа здесь ненадёжны.\n\n"
                    "Из хаоса при T = 1,5 вырастают домены, и один побеждает. Поле 0,1 J заранее выбирает "
                    "победителя, поле −0,1 J даёт голубую решётку.",
    ),
    Experiment(
        "thermal.fluctuations",
        "Измерить постоянную Больцмана по броуновскому движению.",
        ("Оставьте радиус 0,5 мкм, 300 К, вязкость 1 мПа·с и жёсткость ловушки 0. Запишите ⟨r²⟩ при времени "
         "наблюдения 5, 10, 20, 30, 40, 50 и 60 с.",
         "Постройте график: по вертикали ⟨r²⟩, по горизонтали t. Наклон равен 4D.",
         "Найдите k = 6πηaD/T в единицах СИ: η = 0,001 Па·с, a = 0,5·10⁻⁶ м, а D в мкм²/с умножьте на 10⁻¹². "
         "Сравните с 1,38·10⁻²³ Дж/К.",
         "Установите время 60 с и жёсткость ловушки 10 фН/мкм. Запустите опыт и сравните ⟨r²⟩ с 2kT/κ, где κ = "
         "10⁻⁸ Н/м.",
         "Измените вязкость с 1 на 5 мПа·с. Изменились ли установившийся ⟨r²⟩ и время τ?"),
        (Quantity("a", "a", "мкм"), Quantity("temp", "T", "К"), Quantity("eta", "η", "мПа·с"),
         Quantity("trap", "κ", "фН/мкм"), Quantity("t", "t", "с"), Quantity("r2", "⟨r²⟩", "мкм²"),
         Quantity("tau", "τ", "с")),
        "Почему трение жидкости и случайные толчки нельзя задать независимо друг от друга? Зависит ли установившийся разброс в ловушке от вязкости?",
        (("t", "x"), ("r2", "x")),
        (Parameter("t", "Время наблюдения", "с", 5, 60, 20, 5),
         Parameter("a", "Радиус частицы", "мкм", 0.1, 2, 0.5, 0.1),
         Parameter("temp", "Температура", "К", 280, 360, 300, 10),
         Parameter("eta", "Вязкость", "мПа·с", 0.5, 10, 1, 0.5),
         Parameter("trap", "Жёсткость ловушки κ", "фН/мкм", 0, 20, 0, 1)),
        brownian_trap, axis_labels=("x, мкм", "y, мкм"),
        scene="Поле зрения микроскопа: голубые точки — частицы в жидкости, все стартуют из центра; одна выделена "
              "жёлтым и оставляет след. Зелёный пунктирный круг — ожидаемое среднеквадратичное смещение к концу "
              "опыта. На нижнем графике жёлтая кривая — средний квадрат смещения ⟨r²⟩ двух тысяч частиц, зелёная "
              "— теория. Белая черта — текущий момент. Ползунок κ включает оптическую ловушку, которая тянет "
              "частицы к центру.",
        idea="Толчки молекул раскачивают частицу, а вязкость её тормозит. Эйнштейн связал оба процесса: D = "
             "kT/(6πηa). Без ловушки ⟨r²⟩ = 4Dt, и наклон прямой ⟨r²⟩ от t равен 4D. Зная вязкость, радиус и "
             "температуру, находим постоянную Больцмана — так Перрен доказал реальность молекул. В ловушке рост "
             "прекращается, когда средняя энергия смещения становится равной kT.",
        explanation="При радиусе 0,5 мкм, 300 К и вязкости 1 мПа·с наклон около 1,75 мкм²/с, D ≈ 0,44 мкм²/с и k "
                    "≈ 1,37·10⁻²³ Дж/К — ошибка около процента, потому что частиц 2000, а не бесконечно много.\n\n"
                    "В ловушке 10 фН/мкм ⟨r²⟩ ≈ 0,84 мкм² при теоретических 2kT/κ = 0,83. При вязкости 5 мПа·с "
                    "получается почти то же (0,82): вязкость меняет только время установления τ, от 0,9 до 4,7 "
                    "с.\n\n"
                    "Трение и толчки создают одни и те же молекулы, поэтому их сила связана. Если задать трение "
                    "без толчков, частицы остановятся, и тепловое равновесие нарушится. Модель не учитывает "
                    "инерцию частицы.",
    ),
)

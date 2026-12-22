"""Solid state: diffraction, lattice waves, bands, superconductors, ferromagnets."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap,
    Label, Line, Parameter, Quantity, Run,
)

BOLTZMANN = 1.380649e-23  # J/K
BOLTZMANN_EV = 8.617333e-5  # eV/K
ELECTRON = 1.602177e-19  # C
ATOMIC_MASS = 1.660539e-27  # kg
BOHR_MAGNETON = 9.274010e-24  # J/T
MU0 = 4e-7 * math.pi
HBAR2_2M = 0.0380998  # ħ²/2m of an electron, eV·nm²


def comma(value: float, pattern: str) -> str:
    return format(value, pattern).replace(".", ",")


# --- Diffraction -----------------------------------------------------------------------------

LATTICES = (("Простая кубическая", 0), ("Объёмно-центрированная (ОЦК)", 1),
            ("Гранецентрированная (ГЦК)", 2), ("Типа алмаза", 3))
XRAYS = (("Cu Kα, 0,1542 нм", 0.1542), ("Mo Kα, 0,0711 нм", 0.0711), ("Cr Kα, 0,2291 нм", 0.2291))


def reflections(kind: int, largest: int = 90) -> list[tuple[int, float, tuple[int, int, int]]]:
    """Allowed ``(h²+k²+l², multiplicity × |F|² per cell squared, (h, k, l))`` in order of the sum."""
    found = {}
    top = math.isqrt(largest)
    for h in range(top + 1):
        for k in range(h + 1):
            for l in range(k + 1):
                total = h * h + k * k + l * l
                same_parity = h % 2 == k % 2 == l % 2
                if not 0 < total <= largest:
                    continue
                factor = {0: 1.0, 1: 4.0 * ((h + k + l) % 2 == 0), 2: 16.0 * same_parity}.get(kind)
                if factor is None:  # two shifted face-centred lattices
                    factor = 16.0 * same_parity * {0: 4, 2: 0}.get((h + k + l) % 4, 2)
                if not factor:
                    continue
                orders = {1: 1, 2: 3, 3: 6}[len({h, k, l})]
                count = orders * 2 ** sum(index > 0 for index in (h, k, l))
                old = found.get(total, (0, (h, k, l)))
                found[total] = (old[0] + count * factor, old[1])
    return [(total, *found[total]) for total in sorted(found)]


def bragg(p) -> Run:
    """Powder diffractometer: peak positions for a cubic crystal."""
    a, wave, number = p["a"], p["wave"], int(p["peak"])
    peaks = []
    for total, strength, hkl in reflections(int(p["kind"])):
        sine = wave * math.sqrt(total) / (2 * a)
        if sine < 0.999:
            theta = math.asin(sine)
            polarisation = (1 + math.cos(2 * theta) ** 2) / (sine**2 * math.cos(theta))
            peaks.append((total, theta, strength * polarisation, hkl))
    angles = np.linspace(5, 175, 3401)
    pattern = np.zeros_like(angles)
    for _, theta, strength, _ in peaks:
        pattern += strength * np.exp(-((angles - 2 * math.degrees(theta)) / 0.35) ** 2)
    if peaks:
        pattern *= 100 / pattern.max()
    arc = np.radians(np.linspace(0, 180, 181))
    lines = [Line(np.cos(arc), np.sin(arc), WHITE, 3), Line(np.array([-1.5, 0]), np.zeros(2), VIOLET, 3),
             Line(np.array([0, 1.0]), np.zeros(2), VIOLET, 1, True)]
    lines += [Line(np.array([0, math.cos(2 * t)]), np.array([0, math.sin(2 * t)]), GREY, 1)
              for _, t, _, _ in peaks]
    labels = [Label("порошок", 0, -0.16, WHITE), Label("пучок", -1.3, 0.14, VIOLET),
              Label("детектор", -0.85, 1.0, WHITE)]
    results = {"S": None, "angle": None, "sine": None, "d": None}
    note = "Пика с таким номером нет: длина волны слишком велика для этой решётки."
    if number <= len(peaks):
        total, theta, _, hkl = peaks[number - 1]
        spacing = a / math.sqrt(total)
        results = {"S": total, "angle": 2 * math.degrees(theta), "sine": math.sin(theta), "d": spacing}
        x, y = math.cos(2 * theta), math.sin(2 * theta)
        lines.append(Line(np.array([0, x]), np.array([0, y]), YELLOW, 3))
        # Reflecting planes: every spacing is scaled by the lattice constant.
        middle, scale = 2.75, 0.75
        step = scale / math.sqrt(total)
        for n in range(0, min(3, int(0.9 / step)) + 1):
            lines.append(Line(np.array([middle - 0.95, middle + 0.95]), np.full(2, 0.55 - n * step), WHITE, 1.5))
        length = min(0.9, 0.85 / max(0.2, math.sin(theta)))
        dx, dy = length * math.cos(theta), length * math.sin(theta)
        for level in (0.55, 0.55 - step):
            lines += [Line(np.array([middle - dx, middle]), np.array([level + dy, level]), VIOLET, 2),
                      Line(np.array([middle, middle + dx]), np.array([level, level + dy]), YELLOW, 2)]
        labels += [Label("плоскости (" + " ".join(map(str, hkl)) + ")", middle, -0.45, WHITE),
                   Label("2θ", 1.15 * x, 1.12 * y + 0.02, YELLOW)]
        note = (f"Выбран пик ({' '.join(map(str, hkl))}), всего на снимке их {len(peaks)}. "
                "Справа — отражающие плоскости и углы скольжения θ.")
    return Run(
        STILL, results, bodies=[Body(STILL, STILL, YELLOW, 12)], lines=lines, labels=labels,
        curves=[Curve("интенсивность, % от наибольшей", pattern, x=angles)], curve_axis="угол 2θ, °",
        marker=results["angle"], note=note, view=((-1.6, 3.8), (-0.6, 1.45)),
    )


# --- Lattice waves ---------------------------------------------------------------------------

CELL = 0.5e-9  # m, length of a cell with two atoms


def chain_frequencies(m1: float, m2: float, stiffness: float, q) -> tuple[np.ndarray, np.ndarray]:
    """Angular frequencies of the two branches; ``q`` is given in units of π/a."""
    total = stiffness * (1 / m1 + 1 / m2)
    sine = np.sin(np.pi * np.asarray(q, float) / 2)
    root = np.sqrt(np.maximum(0, total**2 - 4 * stiffness**2 * sine**2 / (m1 * m2)))
    high = total + root
    # The product of the squared roots is known, so the small one loses no digits.
    return np.sqrt(4 * stiffness**2 * sine**2 / (m1 * m2) / high), np.sqrt(high)


def lattice_wave(p) -> Run:
    """Normal mode of a chain with two atoms in a cell."""
    m1, m2, stiffness, q = p["m1"] * ATOMIC_MASS, p["m2"] * ATOMIC_MASS, p["K"], p["q"]
    branch = int(p["branch"])
    omega = float(chain_frequencies(m1, m2, stiffness, q)[branch])
    h = 1e-4
    left, right = (chain_frequencies(m1, m2, stiffness, x)[branch] for x in (q - h, min(1, q + h)))
    speed = float(right - left) / ((min(1, q + h) - q + h) * math.pi / CELL)
    if q == 1 and m1 != m2:
        speed = 0.0
    matrix = np.array([[2 * stiffness / m1, -2 * stiffness * math.cos(math.pi * q / 2) / math.sqrt(m1 * m2)],
                       [0, 2 * stiffness / m2]])
    vector = np.linalg.eigh(matrix, UPLO="U")[1][:, branch] / np.sqrt([m1, m2])
    vector /= vector[np.argmax(np.abs(vector))]
    period = 2 * math.pi / omega
    t = np.linspace(0, 3 * period, 240)
    cells = np.arange(16)
    lines, clouds = [], []
    grid = np.linspace(0, 16, 321)
    clouds_by_atom = []
    for amplitude, shift, colour, mass in ((vector[0], 0.25, YELLOW, p["m1"]), (vector[1], 0.75, BLUE, p["m2"])):
        rest = cells + shift
        wave = amplitude * np.cos(math.pi * q * rest - omega * t[:, None])
        clouds_by_atom.append(rest + 0.14 * wave)
        clouds.append(Cloud(rest + 0.14 * wave, np.full_like(wave, 2.2), colour, int(6 + 4 * mass ** (1 / 3) / 1.4)))
        clouds.append(Cloud(np.tile(rest, (len(t), 1)), wave, colour, 7))
        lines.append(Line(grid, amplitude * np.cos(math.pi * q * grid - omega * t[:, None]), colour, 1, True))
    chain = np.stack(clouds_by_atom, axis=2).reshape(len(t), -1)
    lines += [Line(chain, np.full_like(chain, 2.2), GREY, 2), Line(np.array([0, 16.0]), np.zeros(2), GREY, 1)]
    momenta = np.linspace(0, 1, 201)
    low, high = (branch / (2e12 * math.pi) for branch in chain_frequencies(m1, m2, stiffness, momenta))
    equal = m1 == m2
    return Run(
        t * 1e12, {"nu": omega / (2e12 * math.pi), "speed": speed, "gap": float(high[-1] - low[-1]),
                   "top": float(high[0])},
        lines=lines, clouds=clouds,
        labels=[Label("атомы цепочки", 2.0, 2.85, WHITE), Label("смещения атомов вдоль цепочки", 3.1, 1.4, WHITE)],
        curves=[Curve("акустическая ветвь, ТГц", low, YELLOW, momenta),
                Curve("оптическая ветвь, ТГц", high, BLUE, momenta)],
        curve_axis="волновое число q, π/a", marker=q, playback=9, view=((0, 16), (-1.5, 3.2)),
        note="Массы равны: щели нет, а «оптическая» ветвь — продолжение акустической, свёрнутое в зону."
        if equal else "Жёлтые атомы имеют массу m₁, синие — m₂. Ячейка a = 0,5 нм.",
    )


# --- Semiconductor ---------------------------------------------------------------------------

# gap, eV; N_c and N_v at 300 K, cm⁻³; mobilities at 300 K, cm²/(V·s); donor depth, eV
SEMICONDUCTORS = ((1.12, 2.86e19, 3.1e19, 1400, 450, 0.045), (0.66, 1.04e19, 6.0e18, 3900, 1900, 0.012),
                  (1.42, 4.7e17, 7.0e18, 8500, 400, 0.006))


def carriers(material: int, donors: float, temperature) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fermi level above the valence band, electrons and holes per cm³ from neutrality."""
    gap, conduction, valence, _, _, depth = SEMICONDUCTORS[material]
    t = np.asarray(temperature, float)
    kt = BOLTZMANN_EV * t
    nc, nv = conduction * (t / 300) ** 1.5, valence * (t / 300) ** 1.5
    if not donors:
        level = gap / 2 + kt / 2 * np.log(nv / nc)
    else:
        low, high = np.zeros_like(t), np.full_like(t, gap)
        for _ in range(60):
            level = (low + high) / 2
            ionised = donors / (1 + 2 * np.exp((level - gap + depth) / kt))
            excess = nc * np.exp((level - gap) / kt) - nv * np.exp(-level / kt) - ionised
            low, high = np.where(excess < 0, level, low), np.where(excess < 0, high, level)
    return level, nc * np.exp((level - gap) / kt), nv * np.exp(-level / kt)


def conductivity(material: int, donors: float, temperature) -> np.ndarray:
    """S/m, scattering by lattice vibrations only: mobility falls as T^(−3/2)."""
    _, electrons, holes = carriers(material, donors, temperature)
    _, _, _, mobile, slow, _ = SEMICONDUCTORS[material]
    factor = (np.asarray(temperature, float) / 300) ** -1.5
    return 100 * ELECTRON * factor * (electrons * mobile + holes * slow)


def semiconductor(p) -> Run:
    """Bands, Fermi level and conductivity of a semiconductor with donors."""
    material, donors, temperature = int(p["material"]), p["donors"], p["T"]
    gap, *_, depth = SEMICONDUCTORS[material]
    level, electrons, holes = (float(v) for v in carriers(material, donors, temperature))
    sigma = float(conductivity(material, donors, temperature))
    kt = BOLTZMANN_EV * temperature
    floor, roof = -0.7, gap + 0.7
    energies = np.linspace(floor, roof, 280)
    rows = (energies[:, None] < 0) * 0.55 + (energies[:, None] > gap) * 0.18
    fermi = 1 / (1 + np.exp(np.clip((energies - level) / kt, -700, 700)))
    rng = np.random.default_rng(3)
    clouds = []
    for density, sign, edge, colour in ((electrons, 1, gap, YELLOW), (holes, -1, 0, RED)):
        shown = int(np.clip(6 * (math.log10(max(density, 1e-300)) - 8), 0, 80))
        if shown:
            offset = np.minimum(0.62, 0.05 + 1.5 * kt * rng.exponential(1, shown))
            clouds.append(Cloud(rng.uniform(0.15, 5.85, shown), edge + sign * offset, colour, 7))
    lines = [Line(np.array([0, 6.0]), np.full(2, edge), WHITE, 2) for edge in (0.0, gap)]
    lines += [Line(np.array([0, 9.0]), np.full(2, level), GREEN, 2, True),
              Line(7 + 1.8 * fermi, energies, BLUE, 3),
              Line(np.array([7, 7.0]), np.array([floor, roof]), GREY, 1),
              Line(np.array([8.8, 8.8]), np.array([floor, roof]), GREY, 1, True)]
    if donors:
        lines.append(Line(np.array([0, 6.0]), np.full(2, gap - depth), VIOLET, 1, True))
    inverse = np.linspace(1000 / 800, 10, 300)
    return Run(
        STILL, {"n": electrons, "sigma": sigma, "EF": level},
        lines=lines, clouds=clouds, heatmaps=[Heatmap(np.repeat(rows, 2, axis=1), (0, 6), (floor, roof), (0, 1))],
        labels=[Label("зона проводимости", 3, gap + 0.6, WHITE), Label("валентная зона", 3, -0.6, WHITE),
                Label("E_F", 9.35, level, GREEN), Label("f = 0", 7, roof + 0.1, GREY),
                Label("f = 1", 8.8, roof + 0.1, GREY)],
        curves=[Curve("lg σ (σ в См/м)", np.log10(conductivity(material, donors, 1000 / inverse)), x=inverse)],
        curve_axis="1000/T, 1/К", marker=1000 / temperature, view=((-0.2, 9.8), (floor - 0.05, roof + 0.25)),
        note="Жёлтые точки — электроны, красные — дырки; их число растёт как логарифм концентрации. "
             "Справа — распределение Ферми — Дирака.",
    )


# --- Bloch electrons -------------------------------------------------------------------------

WAVES = np.arange(-16, 17)  # small matrices keep the slider smooth


def bloch_matrix(width: float, barrier: float, height: float, k) -> np.ndarray:
    """Hamiltonian in plane waves, eV; ``k`` in units of π/d. Barrier centred at x = 0."""
    d = width + barrier
    difference = WAVES[:, None] - WAVES[None, :]
    potential = height * barrier / d * np.sinc(difference * barrier / d)
    k = np.atleast_1d(np.asarray(k, float))
    kinetic = HBAR2_2M * (math.pi / d * (k[:, None] + 2 * WAVES)) ** 2
    return potential + kinetic[:, :, None] * np.eye(len(WAVES))


def bloch_states(width: float, barrier: float, height: float, k) -> tuple[np.ndarray, np.ndarray]:
    """Energies (eV) and plane-wave coefficients."""
    return np.linalg.eigh(bloch_matrix(width, barrier, height, k))


def bloch(p) -> Run:
    """Kronig–Penney model solved by an expansion in plane waves."""
    width, barrier, height, k, band = p["w"], p["b"], p["U"], p["k"], int(p["n"]) - 1
    d = width + barrier
    energies, states = bloch_states(width, barrier, height, k)
    levels, vectors = energies[0], states[0]
    energy = float(levels[band])
    # Sum rule of the k·p theory: m/m* = 1 + (2/m) Σ |p|²/(E − E′).
    factors = vectors.T @ (math.pi / d * (k + 2 * WAVES) * vectors[:, band])
    others = np.arange(len(levels)) != band
    distance = energy - levels[others]
    inverse = (1 + 4 * HBAR2_2M * float(np.sum(factors[others] ** 2 / distance))
               if np.abs(distance).min() > 1e-6 else 0.0)
    speed = 2 * HBAR2_2M * float(factors[band]) * ELECTRON / 1.0545718e-34 * 1e-9 / 1e3  # km/s
    half = np.linspace(0, 1, 41)
    bands = np.linalg.eigvalsh(bloch_matrix(width, barrier, height, half))[:, :6]
    momenta, bands = np.append(-half[:0:-1], half), np.vstack([bands[:0:-1], bands])  # E(−k) = E(k)
    bottoms, tops = bands.min(axis=0), bands.max(axis=0)
    roof = max(1.15 * height, 1.15 * float(tops[3]))
    floor = -0.06 * roof
    grid = np.linspace(floor, roof, 400)
    shade = 0.22 * ((grid[:, None] >= bottoms) & (grid[:, None] <= tops)).any(axis=1)
    cells = 4
    x = np.linspace(-0.5, cells - 0.5, 481) * d
    amplitude = np.exp(2j * math.pi / d * np.outer(x, WAVES)) @ vectors[:, band]
    density = np.abs(amplitude) ** 2
    barrier_x, barrier_y = [-0.5 * d], [0.0]
    for cell in range(cells):
        edge = cell * d
        barrier_x += [edge - barrier / 2] * 2 + [edge + barrier / 2] * 2
        barrier_y += [0, height, height, 0]
    barrier_x.append((cells - 0.5) * d)
    barrier_y.append(0)
    return Run(
        STILL, {"E": energy, "width": float(tops[band] - bottoms[band]),
                "gap": float(bottoms[band + 1] - tops[band]), "mass": 1 / inverse if abs(inverse) > 1e-3 else None,
                "v": speed},
        lines=[Line(np.array(barrier_x), np.array(barrier_y), WHITE, 3),
               Line(np.array([x[0], x[-1]]), np.full(2, energy), GREY, 1, True),
               Line(x, energy + 0.13 * roof * density / density.max(), YELLOW, 3)],
        heatmaps=[Heatmap(np.repeat(shade[:, None], 2, axis=1), (x[0], x[-1]), (floor, roof), (0, 1))],
        curves=[Curve(f"зона {n + 1}, эВ", bands[:, n], colour, momenta)
                for n, colour in enumerate((YELLOW, BLUE, GREEN, VIOLET))],
        curve_axis="квазиволновое число k, π/d", marker=k,
        note=f"Период d = {comma(d, '.2f')} нм. Белая линия — потенциал, жёлтая — плотность вероятности |ψ|² "
             "на высоте уровня E. Светлые полосы — разрешённые зоны.",
        view=((x[0], x[-1]), (floor, roof)),
    )


# --- Superconductor --------------------------------------------------------------------------

# T_c, K; B_c(0), mT; measured λ(0), nm
SUPERCONDUCTORS = (("Алюминий", 1.18, 10.5, 50), ("Олово", 3.72, 30.5, 51), ("Свинец", 7.19, 80.3, 39))


def bcs_gap(critical: float, temperature):
    """Interpolation of the BCS equation, meV; the error is below 2 % of Δ(0)."""
    t = np.asarray(temperature, float) / critical
    argument = np.sqrt(np.maximum(0, 1 / np.maximum(t, 1e-9) - 1))
    return 1.764 * BOLTZMANN_EV * 1000 * critical * np.tanh(1.74 * argument)


def meissner(p) -> Run:
    """Plate of a type-I superconductor in a parallel magnetic field."""
    _, critical, field_zero, depth_zero = SUPERCONDUCTORS[int(p["metal"])]
    temperature, field, thickness = p["T"], p["B"], p["d"]
    t = temperature / critical
    threshold = field_zero * (1 - t**2) if t < 1 else 0.0
    cold = t < 1 and field < threshold
    depth = depth_zero / math.sqrt(1 - t**4) if t < 1 else None
    half = thickness / 2
    x = np.linspace(-1000, 1000, 1601)
    if cold:
        inside = np.exp((np.abs(x) - half) / depth) * (1 + np.exp(-2 * np.abs(x) / depth)) / (
            1 + math.exp(-thickness / depth))
        profile = np.where(np.abs(x) < half, inside, 1.0)
        share = 2 * depth / thickness * math.tanh(half / depth)
    else:
        profile, share = np.ones_like(x), 1.0
    # Field lines: equal flux between neighbours.
    flux = np.concatenate([[0], np.cumsum((profile[1:] + profile[:-1]) / 2 * np.diff(x))])
    starts = np.interp(np.arange(1, 25) / 25 * flux[-1], flux, x)
    lines = [Line(np.full(2, s), np.array([-420, 420.0]), BLUE, 1.5) for s in starts] if field else []
    box = Line(half * np.array([-1, 1, 1, -1, -1]), 380 * np.array([-1, -1, 1, 1, -1]), WHITE, 3)
    lines += [box, Line(x, -420 + 300 * profile * (field > 0), YELLOW, 3)]
    temperatures = np.linspace(0, 8, 401)
    border = field_zero * np.maximum(0, 1 - (temperatures / critical) ** 2)
    if cold:
        note = f"Сверхпроводящее состояние. λ(T) = {comma(depth, '.0f')} нм, Δ(T) = " \
               f"{comma(float(bcs_gap(critical, temperature)), '.3g')} мэВ."
    elif t >= 1:
        note = "Температура выше критической: металл нормальный, поле проходит свободно."
    else:
        note = "Поле выше критического: сверхпроводимость разрушена, хотя T < T_c."
    return Run(
        STILL, {"Bc": threshold if t < 1 else None, "depth": depth, "share": 100 * share,
                "gap": float(bcs_gap(critical, temperature)) if t < 1 else None},
        lines=lines,
        labels=[Label("пластина", 0, 455, WHITE), Label("жёлтая линия — B(x)/B₀", -680, 455, YELLOW)],
        curves=[Curve("критическое поле, мТл", border, BLUE, temperatures),
                Curve("выбранные T и B", np.array([field]), YELLOW, np.array([temperature]), True)],
        curve_axis="температура, К", marker=temperature, note=note, view=((-1000, 1000), (-450, 500)),
    )


# --- Ferromagnet -----------------------------------------------------------------------------

# T_C, K; moment, μ_B; atoms, 10²⁸ m⁻³
FERROMAGNETS = (("Железо", 1043, 2.22, 8.49), ("Никель", 627, 0.606, 9.14), ("Гадолиний", 293, 7.6, 3.02))


def mean_field(tau, field):
    """Largest root of ``m = tanh((m + h)/τ)``; Newton descends to it from m = 1."""
    tau = np.asarray(tau, float)
    m = np.ones(np.broadcast(tau, field).shape)
    for _ in range(80):
        value = np.tanh((m + field) / tau)
        slope = (1 - value**2) / tau - 1
        m = m - np.where(np.abs(slope) > 1e-14, (value - m) / np.where(slope == 0, 1, slope), 0)
    return np.clip(m, 0, 1)


def ferromagnet(p) -> Run:
    """Mean-field magnetisation of a lattice of two-state moments."""
    name, critical, moment, atoms = FERROMAGNETS[int(p["metal"])]
    tau, field = p["tau"], p["B"]
    moment, atoms = moment * BOHR_MAGNETON, atoms * 1e28
    h = moment * field / (BOLTZMANN * critical)
    m = float(mean_field(tau, h))
    if h == 0 and tau >= 1:
        m = 0.0
    stiffness = tau - (1 - m * m)
    constant = MU0 * atoms * moment**2 / (BOLTZMANN * critical)
    chi = constant * (1 - m * m) / stiffness if stiffness > 1e-9 else None
    # Moments of the mean-field theory are independent; a few of them are redrawn every frame.
    rng = np.random.default_rng(5)
    frames, sites = 120, (14, 30)
    count = sites[0] * sites[1]
    ranks = rng.permutation((np.arange(count) + 0.5) / count)
    picture = np.empty((frames, count))
    for i in range(frames):
        picture[i] = np.where(ranks < (1 + m) / 2, 1.0, -1.0)
        chosen = rng.choice(count, 24, replace=False)
        ranks[chosen] = ranks[rng.permutation(chosen)]
    taus = np.linspace(0.02, 2, 397)
    free = np.where(taus < 1, mean_field(taus, 0.0), 0)
    curves = [Curve("m без поля", free, GREY if field else YELLOW, taus)]
    if field:
        curves.append(Curve("m в поле B", mean_field(taus, h), YELLOW, taus))
    return Run(
        np.linspace(0, 1, frames), {"T": tau * critical, "m": m, "M": atoms * moment * m / 1000, "chi": chi},
        heatmaps=[Heatmap(picture.reshape(frames, *sites), (0, 30), (0, 14), (-1.0, 1.0))],
        curves=curves, curve_axis="T/T_C", marker=tau, playback=8, view=((-0.5, 30.5), (-0.5, 14.5)),
        note=f"{name}, T_C = {critical} К. Жёлтые моменты направлены по полю (вверх), синие — против."
             + (" Выше T_C порядок без поля исчезает." if tau >= 1 else ""),
    )


EXPERIMENTS = (
    Experiment(
        "condensed.crystal-lattice",
        "Определить тип кубической решётки и её параметр по дифракции рентгеновских лучей.",
        ("Возьмите ГЦК-решётку и излучение меди.",
         "Запишите угол 2θ и sin θ для первых шести пиков.",
         "Постройте график sin²θ от S = h² + k² + l². Наклон равен λ²/(4a²).",
         "Найдите a из наклона и сравните с заданным.",
         "Смените тип решётки: какие суммы S пропали?"),
        (Quantity("a", "a", "нм"), Quantity("wave", "λ", "нм"), Quantity("peak", "№ пика"), Quantity("S", "S"),
         Quantity("angle", "2θ", "°", 0.002), Quantity("sine", "sin θ", "", 0.002)),
        "Чему равен параметр решётки? Как по одним лишь углам отличить ГЦК от ОЦК?",
        (("S", "x"), ("sine", "x²")),
        (Parameter("kind", "Решётка", "", 0, 3, 2, 1, LATTICES),
         Parameter("a", "Параметр решётки", "нм", 0.25, 0.65, 0.405, 0.005),
         Parameter("wave", "Излучение", "", 0, 1, 0.1542, 1, XRAYS),
         Parameter("peak", "Номер пика", "", 1, 8, 1, 1)),
        bragg, axis_labels=("", ""),
    ),
    Experiment(
        "condensed.phonons",
        "Построить закон дисперсии двухатомной цепочки и найти скорость звука и щель.",
        ("Выберите акустическую ветвь и запишите частоту для шести значений q.",
         "Постройте график ν от q. По начальному участку найдите скорость звука 2aΔν/Δq (q в долях π/a).",
         "Перейдите на оптическую ветвь и сравните движение соседних атомов при малом q.",
         "Дойдите до q = 1. Какие атомы стоят в каждой из ветвей?",
         "Сделайте массы равными. Что стало со щелью?"),
        (Quantity("m1", "m₁", "а. е. м."), Quantity("m2", "m₂", "а. е. м."), Quantity("K", "K", "Н/м"),
         Quantity("q", "q", "π/a"), Quantity("nu", "ν", "ТГц", 0.01), Quantity("speed", "v групп.", "м/с", 0.02),
         Quantity("gap", "щель", "ТГц", 0.01)),
        "Чему равна скорость звука? Почему групповая скорость на границе зоны обращается в нуль?",
        (("q", "x"), ("nu", "x")),
        (Parameter("branch", "Ветвь", "", 0, 1, 0, 1, (("Акустическая", 0), ("Оптическая", 1))),
         Parameter("q", "Волновое число", "π/a", 0.02, 1, 0.2, 0.02),
         Parameter("m1", "Масса m₁", "а. е. м.", 5, 100, 25, 5),
         Parameter("m2", "Масса m₂", "а. е. м.", 5, 100, 50, 5),
         Parameter("K", "Жёсткость связи", "Н/м", 5, 50, 20, 1)),
        lattice_wave, equal_axes=False, axis_labels=("номер ячейки", ""),
    ),
    Experiment(
        "condensed.band-theory",
        "Определить ширину запрещённой зоны по температурной зависимости проводимости.",
        ("Выберите чистый кремний и запишите σ для температур от 300 до 800 К.",
         "Постройте график ln σ от 1/T. Наклон равен −E_g/(2k).",
         "Вычислите E_g, взяв k = 8,62·10⁻⁵ эВ/К.",
         "Добавьте доноры и найдите участок, где проводимость почти не растёт или падает.",
         "Проследите, как уровень Ферми сдвигается к зоне проводимости."),
        (Quantity("donors", "N_d", "см⁻³"), Quantity("T", "T", "К"), Quantity("n", "n", "см⁻³", 0.02),
         Quantity("sigma", "σ", "См/м", 0.02), Quantity("EF", "E_F", "эВ", 0.005)),
        "Какая ширина зоны получилась? При какой температуре примесная проводимость сменяется собственной?",
        (("T", "1/x"), ("sigma", "ln x")),
        (Parameter("material", "Полупроводник", "", 0, 2, 0, 1,
                   (("Кремний", 0), ("Германий", 1), ("Арсенид галлия", 2))),
         Parameter("donors", "Концентрация доноров", "", 0, 1, 0, 1,
                   (("Без примесей", 0), ("10¹³ см⁻³", 1e13), ("10¹⁴ см⁻³", 1e14), ("10¹⁵ см⁻³", 1e15),
                    ("10¹⁶ см⁻³", 1e16))),
         Parameter("T", "Температура", "К", 100, 800, 300, 10)),
        semiconductor, equal_axes=False, axis_labels=("", "энергия, эВ"),
    ),
    Experiment(
        "condensed.bloch",
        "Проследить, как из периодического потенциала возникают зоны, щели и эффективная масса.",
        ("Возьмите первую зону и запишите E для k от 0 до 0,3.",
         "Постройте график E от k². По наклону A найдите m*/m = 0,0381·(π/d)²/A, где d — в нм, A — в эВ.",
         "Доведите k до 1 и сравните плотность вероятности в зонах 1 и 2: где она наибольшая?",
         "Увеличьте барьер. Как меняются ширина зоны и щель?"),
        (Quantity("w", "ширина ямы", "нм"), Quantity("b", "ширина барьера", "нм"), Quantity("U", "U₀", "эВ"),
         Quantity("n", "зона"), Quantity("k", "k", "π/d"), Quantity("E", "E", "эВ", 0.001),
         Quantity("width", "ширина зоны", "эВ", 0.005), Quantity("gap", "щель", "эВ", 0.005),
         Quantity("mass", "m*/m", "", 0.02)),
        "Почему у верхнего края зоны эффективная масса отрицательна? Что общего у узкой зоны и тяжёлого электрона?",
        (("k", "x²"), ("E", "x")),
        (Parameter("n", "Номер зоны", "", 1, 4, 1, 1),
         Parameter("k", "Квазиволновое число", "π/d", 0, 1, 0.2, 0.02),
         Parameter("U", "Высота барьера", "эВ", 1, 40, 10, 1),
         Parameter("w", "Ширина ямы", "нм", 0.2, 0.8, 0.4, 0.05),
         Parameter("b", "Ширина барьера", "нм", 0.05, 0.3, 0.1, 0.05)),
        bloch, equal_axes=False, axis_labels=("x, нм", "энергия, эВ"),
    ),
    Experiment(
        "condensed.superconductivity",
        "Построить фазовую диаграмму сверхпроводника и измерить глубину проникновения поля.",
        ("Возьмите свинец и слабое поле 10 мТл.",
         "Запишите критическое поле для шести температур ниже 7 К.",
         "Постройте график B_c от T². Пересечение с осью даёт B_c(0), а нуль — T_c.",
         "Увеличивайте поле выше критического: что стало с линиями поля?",
         "Приближайтесь к T_c в слабом поле и следите за глубиной проникновения λ."),
        (Quantity("T", "T", "К"), Quantity("B", "B", "мТл"), Quantity("d", "толщина", "нм"),
         Quantity("Bc", "B_c", "мТл", 0.01), Quantity("depth", "λ", "нм", 0.01),
         Quantity("share", "поток внутри", "%", 0.01), Quantity("gap", "Δ", "мэВ", 0.01)),
        "Чему равны B_c(0) и T_c? Почему магнитный поток внутри тонкой пластины не равен нулю?",
        (("T", "x²"), ("Bc", "x")),
        (Parameter("metal", "Металл", "", 0, 2, 2, 1,
                   tuple((f"{name}, T_c = {comma(t, '.2f')} К", i)
                         for i, (name, t, _, _) in enumerate(SUPERCONDUCTORS))),
         Parameter("T", "Температура", "К", 0.1, 8, 4.2, 0.1),
         Parameter("B", "Внешнее поле", "мТл", 0, 100, 10, 1),
         Parameter("d", "Толщина пластины", "нм", 400, 1600, 800, 50)),
        meissner, equal_axes=False, axis_labels=("x, нм", ""),
    ),
    Experiment(
        "condensed.magnetism-order",
        "Проверить закон Кюри — Вейсса и увидеть спонтанную намагниченность.",
        ("Уберите поле и запишите m для температур от 0,2 до 1,1 T_C.",
         "Установите T выше 1,05 T_C и запишите χ для шести температур.",
         "Постройте график 1/χ от T. Прямая пересекает ось температур в точке T_C.",
         "Включите поле 50 Тл. Обращается ли m в нуль при T > T_C?"),
        (Quantity("tau", "T/T_C"), Quantity("T", "T", "К"), Quantity("B", "B", "Тл"),
         Quantity("m", "m", "", 0.005), Quantity("M", "M", "кА/м", 0.005), Quantity("chi", "χ", "", 0.01)),
        "При какой температуре 1/χ обращается в нуль? Почему в поле нет резкого перехода?",
        (("T", "x"), ("chi", "1/x")),
        (Parameter("metal", "Металл", "", 0, 2, 1, 1, tuple((row[0], i) for i, row in enumerate(FERROMAGNETS))),
         Parameter("tau", "Температура T/T_C", "", 0.1, 2, 0.8, 0.01),
         Parameter("B", "Магнитное поле", "Тл", 0, 100, 0, 1)),
        ferromagnet, axis_labels=("", ""),
    ),
)

"""School experiments on heat and molecules: Brownian grains, heat transfer, gases."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment,
    Heatmap, Label, Line, Parameter, Quantity, Run,
)

BOLTZMANN = 1.380649e-23  # J/K
AVOGADRO = 6.02214076e23  # 1/mol
GAS = BOLTZMANN * AVOGADRO  # J/(mol·K)
ZERO_CELSIUS = 273.15


def comma(value: float, digits: int = 0) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def box(x0: float, x1: float, y0: float, y1: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed rectangular contour."""
    return np.array([x0, x1, x1, x0, x0]), np.array([y0, y0, y1, y1, y0])


# Brownian motion ---------------------------------------------------------------------------

GRAINS = 1500


def water_viscosity(celsius: float) -> float:
    """Empirical viscosity of water between 0 and 100 °C, Pa·s."""
    return 2.414e-5 * 10 ** (247.8 / (celsius + ZERO_CELSIUS - 140))


def brownian_diffusion(radius: float, celsius: float) -> float:
    """Einstein–Stokes coefficient, µm²/s, for a grain radius in µm."""
    drag = 6 * math.pi * water_viscosity(celsius) * radius * 1e-6
    return BOLTZMANN * (celsius + ZERO_CELSIUS) / drag * 1e12


def brownian(p) -> Run:
    """Independent grains in water; every half-second shift is a Gaussian random step."""
    step = 0.5
    t = np.arange(0, round(p["t"] / step) + 1) * step
    diffusion = brownian_diffusion(p["r"], p["T"])
    kicks = np.random.default_rng(int(p["seed"])).standard_normal((240, 2, GRAINS))[:len(t) - 1]
    paths = np.zeros((len(t), 2, GRAINS))
    paths[1:] = math.sqrt(2 * diffusion * step) * np.cumsum(kicks, axis=0)
    square = (paths**2).sum(axis=1).mean(axis=1)
    radius = np.sqrt(square)
    # The eyepiece: the smallest scale on which the swarm stays visible.
    half = next(size for size in (10, 20, 40, 80, 160) if size >= 1.6 * radius[-1] or size == 160)
    circle = np.linspace(0, 2 * math.pi, 80)
    return Run(
        t, {"r2": square[-1], "rms": radius[-1]},
        bodies=[Body(paths[:, 0, 0], paths[:, 1, 0], YELLOW, 13, trail=True)],
        clouds=[Cloud(paths[:, 0, 1:300], paths[:, 1, 1:300], BLUE, 4)],
        lines=[Line(radius[:, None] * np.cos(circle), radius[:, None] * np.sin(circle), GREEN, 2, dash=True)],
        curves=[Curve("средний квадрат смещения, мкм²", square, GREEN),
                Curve("прямая 4Dt, мкм²", 4 * diffusion * t, GREY)],
        view=((-1.7 * half, 1.7 * half), (-half, half)), playback=8,
        note="Все крупинки стартуют из центра. Жёлтая линия — след одной из них, пунктир — "
             f"среднеквадратичное смещение. Поле зрения по высоте: {2 * half} мкм.",
    )


# Conduction --------------------------------------------------------------------------------

METALS = (("Медь", 400.0), ("Алюминий", 235.0), ("Латунь", 110.0), ("Железо", 80.0), ("Свинец", 35.0))
HEAT_PER_VOLUME = {400.0: 3.42e6, 235.0: 2.48e6, 110.0: 3.23e6, 80.0: 3.59e6, 35.0: 1.47e6}  # J/(m³·K)


def rod_profile(share: np.ndarray, moments: np.ndarray) -> np.ndarray:
    """T/T_hot in a rod heated at one end and kept at zero at the other.

    ``share`` is x/L, ``moments`` is a·t/L². Fourier series, exact for a rod with insulated sides.
    """
    n = np.arange(1, 81)
    waves = 2 / (n * math.pi) * np.sin(math.pi * np.outer(share, n))
    return 1 - share - np.exp(-np.outer(moments, (n * math.pi) ** 2)) @ waves.T


def rod(p) -> Run:
    """Heating of a rod between a heater and melting ice."""
    conductivity, length, hot = p["k"], p["L"] / 100, p["T"]
    diffusivity = conductivity / HEAT_PER_VOLUME[conductivity]
    scale = length**2 / diffusivity
    moments = np.linspace(0, 0.6, 241)
    share = np.linspace(0, 1, 101)
    profile = hot * rod_profile(share, moments)
    profile[0] = 0
    profile[:, 0] = hot
    power = conductivity * p["S"] * 1e-4 * hot / length
    middle = profile[:, 50]
    ready = float(np.interp(0.9 * hot / 2, middle, moments)) * scale / 60
    x = p["L"] * share
    lines = [Line(x, profile, YELLOW, 3), Line(x, hot * (1 - share), GREY, dash=True),
             Line(*box(0, p["L"], -45, -15), WHITE, 2),
             Line(np.array([0, 0]), np.array([0, 110]), GREY), Line(x[[0, -1]], np.zeros(2), GREY)]
    return Run(
        moments * scale / 60, {"P": power, "tau": ready},
        heatmaps=[Heatmap(np.repeat(profile[:, None, :], 2, axis=1), (0, p["L"]), (-45, -15), (0, 100))],
        lines=lines,
        labels=[Label("нагреватель", -0.09 * p["L"], -30, YELLOW), Label("лёд 0 °C", 1.08 * p["L"], -30, BLUE)],
        curves=[Curve("температура на четверти длины, °C", profile[:, 25], YELLOW),
                Curve("в середине, °C", middle, GREEN),
                Curve("на трёх четвертях, °C", profile[:, 75], BLUE)],
        curve_axis="t, мин", playback=8, view=((-0.18 * p["L"], 1.18 * p["L"]), (-55, 110)),
        note="Над стержнем — график температуры вдоль него. Пунктир — установившееся распределение. "
             "Боковая поверхность теплоизолирована. Мощность P указана для установившегося режима.",
    )


# Calorimeter -------------------------------------------------------------------------------

WATER_HEAT = 4200.0  # J/(kg·K)
SAMPLES = (("Медь", 1), ("Алюминий", 2), ("Железо", 3), ("Свинец", 4))
SAMPLE_DATA = {1: (380.0, 8900.0), 2: (920.0, 2700.0), 3: (460.0, 7800.0), 4: (130.0, 11300.0)}


def calorimeter(p) -> Run:
    """Hot metal in cold water; the vessel itself takes no heat."""
    specific, density = SAMPLE_DATA[int(p["body"])]
    metal, water = specific * p["m1"] / 1000, WATER_HEAT * p["m2"] / 1000
    hot, cold = p["t1"], p["t2"]
    final = (metal * hot + water * cold) / (metal + water)
    rate = 8.0 * (1 / metal + 1 / water)  # contact transfers 8 W per kelvin
    t = np.linspace(0, 6 / rate, 240)
    decay = np.exp(-rate * t)
    decay[-1] = 0  # the last frame shows equilibrium
    body, bath = final + (hot - final) * decay, final + (cold - final) * decay
    side = (p["m1"] / density * 1000) ** (1 / 3)  # cm
    level = (p["m2"] + p["m1"] / density * 1000) / 50  # vessel with a 50 cm² base
    column = lambda values: np.column_stack([0 * values, values]) / 10
    ticks = [Line(np.array([6.7, 7.0]), np.full(2, mark / 10), GREY) for mark in range(0, 101, 20)]
    marks = [Label(f"{mark}", 6.2, mark / 10, GREY) for mark in range(0, 101, 20)]
    return Run(
        t, {"theta": final, "fall": hot - final, "Q": water * (final - cold)},
        heatmaps=[Heatmap(bath[:, None, None] * np.ones((1, 2, 2)), (-3.54, 3.54), (0, level), (0, 100)),
                  Heatmap(body[:, None, None] * np.ones((1, 2, 2)), (-side / 2, side / 2), (0.05, side + 0.05),
                          (0, 100))],
        lines=[Line(np.array([-3.54, -3.54, 3.54, 3.54]), np.array([11, 0, 0, 11]), WHITE, 4),
               Line(*box(-side / 2, side / 2, 0.05, side + 0.05), YELLOW, 2),
               Line(np.full(2, 7.3), column(bath), BLUE, 9), Line(np.full(2, 8.1), column(body), YELLOW, 9), *ticks],
        labels=[*marks, Label("°C", 6.2, 11, GREY), Label("вода", 7.0, -0.8, BLUE),
                Label("металл", 8.8, -0.8, YELLOW)],
        curves=[Curve("металл, °C", body, YELLOW), Curve("вода, °C", bath, BLUE)],
        view=((-7, 11), (-1.5, 11.7)), playback=6,
        note="Столбики справа — термометры в воде и в металле. Теплоёмкость сосуда и потери тепла не учтены.",
    )


# Heating curve -----------------------------------------------------------------------------

# name: start °C, melting °C, end °C, c solid, heat of fusion, c liquid; then boiling for water
SUBSTANCES = (("Лёд → вода → пар", 1), ("Олово", 2), ("Свинец", 3), ("Алюминий", 4))
SUBSTANCE_DATA = {
    1: ((-40.0, 0.0, 2100.0), 3.3e5, (0.0, 100.0, 4200.0), 2.3e6, (100.0, 140.0, 2000.0)),
    2: ((20.0, 232.0, 230.0), 5.9e4, (232.0, 350.0, 250.0)),
    3: ((20.0, 327.0, 130.0), 2.5e4, (327.0, 450.0, 140.0)),
    4: ((20.0, 660.0, 920.0), 3.9e5, (660.0, 850.0, 1180.0)),
}


def heating_nodes(substance: int) -> tuple[np.ndarray, np.ndarray]:
    """Heat per kilogram and temperature at the corners of the heating curve."""
    heat, temperature = [0.0], [SUBSTANCE_DATA[substance][0][0]]
    for stage in SUBSTANCE_DATA[substance]:
        if isinstance(stage, tuple):
            low, high, specific = stage
            heat.append(heat[-1] + specific * (high - low))
            temperature.append(high)
        else:
            heat.append(heat[-1] + stage)
            temperature.append(temperature[-1])
    return np.array(heat), np.array(temperature)


def heating_curve(p) -> Run:
    """Steady heating through melting and, for water, boiling."""
    substance, mass, power = int(p["kind"]), p["m"], p["P"]
    heat, temperature = heating_nodes(substance)
    minutes = heat * mass / power / 60
    t = np.linspace(0, minutes[-1], 400)
    now = np.interp(t, minutes, temperature)
    melted = np.clip((t - minutes[1]) / (minutes[2] - minutes[1]), 0, 1)
    boils = len(heat) > 4
    vapour = np.clip((t - minutes[3]) / (minutes[4] - minutes[3]), 0, 1) if boils else 0 * t

    # Molecules: a trembling lattice, then a disordered layer, then flight over the vessel.
    rows, columns = 7, 16
    count = rows * columns
    rng = np.random.default_rng(7)
    row, column = np.divmod(np.arange(count), columns)
    solid = np.array([0.5 + 0.55 * column + 0.27 * (row % 2), 0.3 + 0.48 * row])
    liquid = np.array([0.35 + 0.62 * column + 0.2 * (row % 2), 0.3 + 0.46 * row]) + rng.normal(0, 0.1, (2, count))
    phase, pace = rng.uniform(0, 2 * math.pi, (2, 2, count)), rng.uniform(14, 40, (2, 2, count))
    clock = np.linspace(0, 1, len(t))[:, None, None]
    noise = np.sin(2 * math.pi * pace[0] * clock + phase[0]) + np.sin(2 * math.pi * pace[1] * clock + phase[1])
    span = temperature[-1] - temperature[0]
    tremble = 0.03 + 0.05 * (now - temperature[0])[:, None, None] / span
    fused = np.clip(melted[:, None, None] * (count + 6) / 6 - (rng.permutation(count)[None, None] / 6), 0, 1)
    place = solid * (1 - fused) + liquid * fused + noise * (tremble + 0.09 * fused)
    order = count - 1 - np.arange(count)  # the upper layers leave first
    flown = np.clip(vapour[:, None, None] * (count + 6) / 6 - order / 6, 0, 1)
    size = np.array([[9.4], [7.4]])
    start, velocity = rng.uniform(0, 1, (2, count)), rng.uniform(4, 11, (2, count)) * rng.choice([-1, 1], (2, count))
    flight = 0.3 + size * (1 - np.abs((start + velocity * clock) % 2 - 1))
    place = place * (1 - flown) + flight * flown
    place = np.clip(place, 0.15, np.array([[9.85], [7.85]]))

    bulb = 8 * (now - temperature[0] + 0.02 * span) / (1.04 * span)
    mark = lambda value: 8 * (value - temperature[0] + 0.02 * span) / (1.04 * span)
    levels = sorted(set(temperature))
    return Run(
        t, {"tm": temperature[1], "tau": minutes[2] - minutes[1], "Q": (heat[2] - heat[1]) * mass / 1000,
            "tau2": minutes[4] - minutes[3] if boils else None},
        clouds=[Cloud(place[:, 0], place[:, 1], BLUE, 11)],
        lines=[Line(np.array([0, 0, 10, 10]), np.array([8, 0, 0, 8]), WHITE, 3),
               Line(np.linspace(1, 9, 33), -0.55 + 0.2 * np.sin(np.arange(33) * math.pi / 2), RED, 3),
               Line(np.full(2, 12.0), np.column_stack([0 * t, bulb]), YELLOW, 9),
               *(Line(np.array([12.25, 12.6]), np.full(2, mark(v)), GREY) for v in levels)],
        labels=[*(Label(f"{comma(v).replace('-', '−')} °C", 13.4, mark(v), GREY) for v in levels),
                Label(f"нагреватель {comma(power)} Вт", 5, -1.2, RED)],
        curves=[Curve("температура, °C", now, YELLOW)], curve_axis="t, мин",
        view=((-1, 15), (-1.7, 8.4)), playback=12,
        note="Рисунок молекул условный. На горизонтальных участках графика вся энергия идёт на перестройку "
             "вещества, и температура не растёт. Потери тепла не учтены.",
    )


# Pressure of a rarefied gas ----------------------------------------------------------------

GASES = (("Гелий", 4.0), ("Неон", 20.0), ("Азот", 28.0), ("Аргон", 40.0), ("Углекислый газ", 44.0))
SIDE = 20.0  # nm: shorter than the free path in air, so molecules fly from wall to wall


def wall_hits(position: np.ndarray, velocity: np.ndarray, t: np.ndarray, side: float) -> np.ndarray:
    """Number of reflections from both opposite walls by every moment, ``(len(t), N)``."""
    cells = np.floor((position + velocity * t[:, None]) / side)
    return np.abs(cells)


def fold(path: np.ndarray, side: float) -> np.ndarray:
    """Turn straight flight into flight between two mirror walls."""
    return side - np.abs(path % (2 * side) - side)


def impact_pressure(p) -> Run:
    """Molecules without mutual collisions in a cube; pressure is counted from impacts."""
    count, kelvin = int(p["N"]), p["T"]
    mass = p["M"] * 1e-3 / AVOGADRO
    rng = np.random.default_rng(3)
    velocity = rng.standard_normal((3, 400))[:, :count]
    position = rng.uniform(0, SIDE, (3, 400))[:, :count]
    velocity -= velocity.mean(axis=1, keepdims=True)
    # Exactly the mean energy 3kT/2; m/s are 1e-3 nm/ps.
    velocity *= math.sqrt(3 * BOLTZMANN * kelvin / mass / (velocity**2).sum(axis=0).mean())
    t = np.linspace(0, 400, 801)
    impulse = sum(2 * mass * (wall_hits(position[i], velocity[i] / 1000, t, SIDE) * np.abs(velocity[i])).sum(axis=1)
                  for i in range(3))
    area = 6 * (SIDE * 1e-9) ** 2
    pressure = np.zeros(len(t))
    pressure[1:] = impulse[1:] / (area * t[1:] * 1e-12) / 1000
    pressure[0] = pressure[1]
    exact = count * BOLTZMANN * kelvin / (SIDE * 1e-9) ** 3 / 1000
    x, y = (fold(position[i] + velocity[i] / 1000 * t[:, None], SIDE) for i in (0, 1))
    speed = math.sqrt((velocity**2).sum(axis=0).mean())
    return Run(
        t, {"p": pressure[-1], "v": speed, "E": mass * speed**2 / 2 * 1e21},
        bodies=[Body(x[:, 0], y[:, 0], YELLOW, 13, trail=True)],
        clouds=[Cloud(x[:, 1:], y[:, 1:], BLUE, 7)],
        lines=[Line(*box(0, SIDE, 0, SIDE), WHITE, 3)],
        curves=[Curve("давление по ударам, кПа", pressure, YELLOW),
                Curve("формула p = nkT, кПа", np.full(len(t), exact), GREY)],
        curve_axis="t, пс", view=((-12, 32), (-0.8, 20.8)), playback=12,
        note="Куб с ребром 20 нм, вид сбоку. Молекулы летят от стенки к стенке и почти не сталкиваются. "
             "Среднее давление на шесть граней устанавливается по мере накопления ударов.",
    )


# Processes ---------------------------------------------------------------------------------

PROCESSES = (("Изотермический (T постоянна)", 0), ("Изобарный (p постоянно)", 1), ("Изохорный (V постоянен)", 2))


def gas_process(p) -> Run:
    """Slow change of an ideal gas with one quantity fixed; litres, kilopascals, kelvins."""
    kind, amount, kelvin, volume, ratio = int(p["kind"]), p["nu"], p["T1"], p["V1"], p["k"]
    s = np.linspace(0, 1, 200)
    change = 1 + (ratio - 1) * s
    v = volume * (change if kind != 2 else np.ones_like(s))
    temperature = kelvin * (change if kind else np.ones_like(s))
    pressure = amount * GAS * temperature / v
    p_top, v_top = 1.2 * pressure.max(), 1.15 * max(v.max(), 1.4 * volume)
    grid = np.linspace(0.02 * v_top, v_top, 300)

    def isotherm(value: float) -> np.ndarray:
        curve = amount * GAS * value / grid
        return np.where(curve <= p_top, curve, np.nan)

    low, high = 1.1 * p_top, 1.3 * p_top
    rng = np.random.default_rng(5)
    spots = rng.uniform(0.03, 0.97, (2, 60))
    ends = sorted({kelvin, float(temperature[-1])})
    return Run(
        s, {"p2": pressure[-1], "V2": v[-1], "T2": temperature[-1]},
        bodies=[Body(v, pressure, YELLOW, 15, trail=True)],
        clouds=[Cloud(v[:, None] * spots[0], np.tile(low + (high - low) * spots[1], (len(s), 1)), BLUE, 5)],
        lines=[*(Line(grid, isotherm(value), VIOLET, 1.5, dash=True) for value in ends),
               Line(np.array([v_top, 0, 0, v_top]), np.array([low, low, high, high]), WHITE, 3),
               Line(np.column_stack([v, v]), np.array([low, high]), YELLOW, 7),
               Line(np.array([0, 0, v_top]), np.array([p_top, 0, 0]), GREY)],
        labels=[Label("1", v[0], pressure[0] + 0.07 * p_top, WHITE)],
        curves=[Curve("p/p₁", pressure / pressure[0], YELLOW), Curve("V/V₁", v / v[0], BLUE),
                Curve("T/T₁", temperature / temperature[0], RED)],
        curve_axis="доля пройденного процесса", view=((-0.03 * v_top, 1.02 * v_top), (-0.04 * p_top, 1.36 * p_top)),
        playback=5,
        note="Вверху — цилиндр: поршень стоит точно над объёмом газа на графике. " + (
            f"Штриховые линии — изотермы начального и конечного состояний: {comma(kelvin)} К "
            f"и {comma(temperature[-1])} К." if kind else f"Штриховая линия — изотерма {comma(kelvin)} К."),
    )


# Two-dimensional gas of discs --------------------------------------------------------------

DISC = 0.34  # nm
HEIGHT = 18.0  # nm


def disc_gas(width: float, mass: float, kelvin: float, count: int, steps: int = 800):
    """Elastic discs in a box. All start with equal speeds and exchange them in collisions.

    Returns time in ps, positions in nm ``(steps, 2, N)``, velocities in m/s and the total
    impulse given to the walls, kg·m/s.
    """
    rng = np.random.default_rng(11)
    speed = math.sqrt(2 * BOLTZMANN * kelvin / mass)
    columns = math.ceil(math.sqrt(count * width / HEIGHT))
    rows = math.ceil(count / columns)
    cell = np.array([width / columns, HEIGHT / rows])
    place = (np.array(np.divmod(rng.permutation(rows * columns)[:count], columns))[::-1] + 0.5) * cell[:, None]
    place += rng.uniform(-0.5, 0.5, (2, count)) * np.maximum(cell - DISC, 0)[:, None]
    angle = rng.uniform(0, 2 * math.pi, count)
    velocity = speed * np.array([np.cos(angle), np.sin(angle)])
    dt = 0.1 / (speed / 1000)  # ps: a typical molecule moves 0.1 nm per step
    size = np.array([[width], [HEIGHT]])
    first, second = np.triu_indices(count, 1)
    places, velocities = np.empty((steps, 2, count)), np.empty((steps, 2, count))
    impulse = 0.0
    for i in range(steps):
        places[i], velocities[i] = place, velocity
        if i == steps - 1:
            break
        place = place + velocity / 1000 * dt
        out = ((place < DISC / 2) & (velocity < 0)) | ((place > size - DISC / 2) & (velocity > 0))
        impulse += 2 * mass * np.abs(velocity[out]).sum()
        velocity = np.where(out, -velocity, velocity)
        place = np.where(out, np.where(place < size / 2, DISC, 2 * size - DISC) - place, place)
        dx = place[0][first] - place[0][second]
        near = np.flatnonzero(np.abs(dx) < DISC)
        dy = place[1][first[near]] - place[1][second[near]]
        for pair in near[dx[near] ** 2 + dy**2 < DISC**2]:
            a, b = first[pair], second[pair]
            line = place[:, a] - place[:, b]
            line = line / math.hypot(*line)
            closing = line @ (velocity[:, a] - velocity[:, b])
            if closing < 0:  # equal masses exchange velocities along the line of centres
                velocity[:, a] -= closing * line
                velocity[:, b] += closing * line
    return dt * np.arange(steps), places, velocities, impulse


def molecular_gas(p) -> Run:
    """Pressure and distribution of speeds in a flat gas."""
    count, mass = int(p["N"]), p["M"] * 1e-3 / AVOGADRO
    t, places, velocities, impulse = disc_gas(p["L"], mass, p["T"], count)
    speeds = np.hypot(velocities[:, 0], velocities[:, 1])
    root = math.sqrt((speeds[-1] ** 2).mean())
    perimeter = 2 * (p["L"] + HEIGHT - 2 * DISC) * 1e-9
    settled = speeds[len(t) // 2:]
    edges = np.linspace(0, 3 * root, 25)
    share = np.histogram(settled, edges)[0] / settled.size * 100
    grid = np.linspace(0, 3 * root, 200)
    bin_width = edges[1]
    maxwell = 100 * bin_width * 2 * grid / root**2 * np.exp(-(grid / root) ** 2)
    x, y = places[:, 0], places[:, 1]
    return Run(
        t, {"p": 1000 * impulse / (perimeter * t[-1] * 1e-12), "v": root, "mean": float(settled.mean())},
        bodies=[Body(x[:, 0], y[:, 0], YELLOW, 12, trail=True)],
        clouds=[Cloud(x[:, 1:], y[:, 1:], BLUE, 8)],
        lines=[Line(*box(0, p["L"], 0, HEIGHT), WHITE, 3)],
        curves=[Curve("доля молекул в интервале, %", share, YELLOW, (edges[1:] + edges[:-1]) / 2, points=True),
                Curve("распределение Максвелла для плоского газа", maxwell, BLUE, grid)],
        curve_axis="скорость, м/с", marker=root, playback=12,
        view=((min(0, (p["L"] - 34) / 2) - 0.5, max(p["L"], (p["L"] + 34) / 2) + 0.5), (-0.6, HEIGHT + 0.6)),
        note="В начале все скорости одинаковы. График построен по второй половине наблюдения, когда столкновения "
             f"их уже перемешали. Белая черта — vкв. Показано {comma(t[-1])} пс.",
    )


EXPERIMENTS = (
    Experiment(
        "thermal.brownian", "Проверить, как смещение броуновских крупинок растёт со временем.",
        ("Запустите опыт и проследите за следом одной крупинки. Есть ли у неё любимое направление?",
         "Запишите средний квадрат смещения для шести значений времени от 20 до 120 с.",
         "Постройте график ⟨r²⟩ от t. Лежат ли точки вблизи прямой, проходящей через начало координат?",
         "При t = 60 с измените радиус крупинки, затем температуру воды.",
         "Повторите опыт с другой серией: какие числа изменились, а какая закономерность осталась?"),
        (Quantity("r", "радиус", "мкм"), Quantity("T", "T воды", "°C"), Quantity("t", "t", "с"),
         Quantity("r2", "⟨r²⟩", "мкм²", 0.01), Quantity("rms", "rкв", "мкм", 0.005)),
        "Во сколько раз смещается крупинка дальше, если ждать в 4 раза дольше? Почему крупные частицы почти не дрожат?",
        (("t", "x"), ("r2", "x")),
        (Parameter("r", "Радиус крупинки", "мкм", 0.2, 2, 0.4, 0.1),
         Parameter("T", "Температура воды", "°C", 5, 90, 20, 5),
         Parameter("t", "Время наблюдения", "с", 10, 120, 60, 10),
         Parameter("seed", "Серия опыта", "", 1, 10, 1, 1)),
        brownian, axis_labels=("x, мкм", "y, мкм"),
    ),
    Experiment(
        "thermal.heat-transfer", "Выяснить, от чего зависит поток тепла через металлический стержень.",
        ("Запустите опыт и посмотрите, как прогревается стержень. Какая его часть нагревается первой?",
         "Запишите мощность P для пяти длин медного стержня.",
         "Постройте график P от 1/L. Наклон пропорционален теплопроводности λ.",
         "При одной длине измените температуру нагревателя и площадь сечения.",
         "Сравните медь, железо и свинец: мощность и время прогрева."),
        (Quantity("k", "λ", "Вт/(м·К)"), Quantity("L", "L", "см"), Quantity("S", "S", "см²"),
         Quantity("T", "T нагревателя", "°C"), Quantity("P", "P", "Вт", 0.01),
         Quantity("tau", "время прогрева середины", "мин", 0.01)),
        "Как изменится мощность, если стержень вдвое укоротить? Во сколько раз при этом изменится время прогрева?",
        (("L", "1/x"), ("P", "x")),
        (Parameter("k", "Металл", "", 0, 1, 400.0, 1, METALS),
         Parameter("L", "Длина стержня", "см", 10, 50, 20, 5),
         Parameter("S", "Площадь сечения", "см²", 1, 5, 2, 0.5),
         Parameter("T", "Температура нагревателя", "°C", 20, 100, 100, 10)),
        rod, equal_axes=False, axis_labels=("x, см", "температура, °C"),
    ),
    Experiment(
        "thermal.heat-capacity", "Измерить удельную теплоёмкость металла методом смешивания.",
        ("Выберите металл. Запустите опыт: до каких пор меняются обе температуры?",
         "Запишите результаты для шести начальных температур металла.",
         "Постройте график Q от Δt металла. Наклон равен c·m₁.",
         "Разделите наклон на массу металла в килограммах и сравните результат с таблицей в уроке.",
         "Повторите с другим металлом той же массы."),
        (Quantity("body", "образец", "№"), Quantity("m1", "m₁ металла", "г"), Quantity("t1", "t₁ металла", "°C"),
         Quantity("m2", "m₂ воды", "г"), Quantity("t2", "t₂ воды", "°C"), Quantity("theta", "θ общая", "°C", 0.002),
         Quantity("fall", "Δt металла", "°C", 0.005), Quantity("Q", "Q получила вода", "Дж", 0.01)),
        "Какая теплоёмкость получилась? Почему вода нагревается намного меньше, чем остывает металл?",
        (("fall", "x"), ("Q", "x")),
        (Parameter("body", "Металл", "", 0, 1, 1, 1, SAMPLES),
         Parameter("m1", "Масса металла", "г", 50, 500, 200, 10),
         Parameter("t1", "Температура металла", "°C", 40, 100, 100, 5),
         Parameter("m2", "Масса воды", "г", 100, 400, 200, 10),
         Parameter("t2", "Температура воды", "°C", 5, 30, 20, 1)),
        calorimeter, axis_labels=("", ""),
    ),
    Experiment(
        "thermal.phase-transitions", "Снять график нагревания и измерить удельную теплоту плавления.",
        ("Запустите опыт со льдом и найдите на графике участки, где температура не меняется.",
         "Запишите теплоту плавления Q для шести масс льда.",
         "Постройте график Q от m. Наклон равен удельной теплоте плавления в кДж/кг.",
         "Измените мощность нагревателя: меняются ли Q, время и температура плавления?",
         "Повторите измерения для олова или алюминия."),
        (Quantity("kind", "вещество", "№"), Quantity("m", "m", "кг"), Quantity("P", "P", "Вт"),
         Quantity("tm", "t плавления", "°C"), Quantity("tau", "время плавления", "мин", 0.01),
         Quantity("Q", "Q плавления", "кДж", 0.01), Quantity("tau2", "время кипения", "мин", 0.01)),
        "Чему равна удельная теплота плавления? Во сколько раз дольше вода выкипает, чем тает лёд той же массы?",
        (("m", "x"), ("Q", "x")),
        (Parameter("kind", "Вещество", "", 0, 1, 1, 1, SUBSTANCES),
         Parameter("m", "Масса", "кг", 0.1, 1, 0.5, 0.1),
         Parameter("P", "Мощность нагревателя", "Вт", 200, 2000, 500, 100)),
        heating_curve, axis_labels=("", ""),
    ),
    Experiment(
        "thermal.ideal-gas", "Получить давление газа, сосчитав удары молекул о стенки.",
        ("Запустите опыт и посмотрите, как устанавливается среднее давление.",
         "Запишите давление для шести температур при 200 молекулах.",
         "Постройте график p от T. Проходит ли прямая через начало координат?",
         "При 300 K измените число молекул: как связаны p и N?",
         "При неизменных N и T смените газ. Что изменилось, а что осталось прежним?"),
        (Quantity("M", "M", "г/моль"), Quantity("N", "N"), Quantity("T", "T", "К"), Quantity("p", "p", "кПа", 0.01),
         Quantity("v", "vкв", "м/с", 0.005), Quantity("E", "E средняя", "10⁻²¹ Дж", 0.005)),
        "Почему тяжёлые медленные молекулы аргона давят так же, как лёгкие быстрые молекулы гелия?",
        (("T", "x"), ("p", "x")),
        (Parameter("M", "Газ", "", 0, 1, 28.0, 1, GASES),
         Parameter("T", "Температура", "К", 100, 1000, 300, 50),
         Parameter("N", "Число молекул", "", 50, 400, 200, 10)),
        impact_pressure, axis_labels=("x, нм", "y, нм"),
    ),
    Experiment(
        "thermal.gas-laws", "Проверить законы Бойля — Мариотта, Гей-Люссака и Шарля.",
        ("Выберите изотермический процесс и запишите p₂ и V₂ для шести отношений k.",
         "Постройте график p₂ от 1/V₂. Наклон равен νRT, если V в литрах, а p в кПа.",
         "Найдите по наклону газовую постоянную R.",
         "Выберите изобарный процесс и постройте V₂ от T₂.",
         "Выберите изохорный процесс и постройте p₂ от T₂."),
        (Quantity("kind", "процесс", "№"), Quantity("nu", "ν", "моль"), Quantity("k", "k"),
         Quantity("V2", "V₂", "л", 0.005), Quantity("T2", "T₂", "К", 0.003), Quantity("p2", "p₂", "кПа", 0.005)),
        "Чему равна R? Пройдёт ли график V от температуры через нуль, если отмечать её в градусах Цельсия?",
        (("V2", "1/x"), ("p2", "x")),
        (Parameter("kind", "Процесс", "", 0, 1, 0, 1, PROCESSES),
         Parameter("k", "Отношение конечного значения к начальному, k", "", 0.4, 2.5, 2, 0.1),
         Parameter("nu", "Количество вещества", "моль", 0.5, 2, 1, 0.1),
         Parameter("T1", "Начальная температура", "К", 200, 500, 300, 10),
         Parameter("V1", "Начальный объём", "л", 10, 40, 20, 1)),
        gas_process, equal_axes=False, axis_labels=("V, л", "p, кПа"),
    ),
    Experiment(
        "thermal.molecular-model", "Увидеть, как столкновения создают распределение скоростей и давление.",
        ("Запустите опыт. В начале все скорости равны: сохранится ли это равенство?",
         "Сравните точки на графике с кривой Максвелла.",
         "Запишите давление для шести температур и постройте график p от T.",
         "При постоянной температуре измените число молекул, затем ширину сосуда.",
         "Смените газ и сравните скорости и давление."),
        (Quantity("M", "M", "г/моль"), Quantity("N", "N"), Quantity("L", "ширина", "нм"), Quantity("T", "T", "К"),
         Quantity("p", "p плоского газа", "мН/м", 0.01), Quantity("v", "vкв", "м/с", 0.005),
         Quantity("mean", "v средняя", "м/с", 0.005)),
        "Почему скорости не остаются одинаковыми? От чего давление зависит, а от чего нет?",
        (("T", "x"), ("p", "x")),
        (Parameter("M", "Газ", "", 0, 1, 40.0, 1, GASES),
         Parameter("T", "Температура", "К", 100, 1000, 300, 50),
         Parameter("N", "Число молекул", "", 40, 160, 120, 10),
         Parameter("L", "Ширина сосуда", "нм", 16, 34, 30, 1)),
        molecular_gas, axis_labels=("x, нм", "y, нм"),
    ),
)

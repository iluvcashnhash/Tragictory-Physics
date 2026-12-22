"""Experiments on exchange with a reservoir, relaxation, circuits, media and the structure of the field."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap, Label, Line,
    Parameter, Quantity, Run,
)

BOLTZMANN = 1.380649e-23
PLANCK = 6.62607015e-34
CHARGE = 1.602176634e-19
FARADAY = 96485.33212
DALTON = 1.66053906660e-27
C = 299792458.0
EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6
OUTSIDE = -1e4  # hidden points wait here, far from every ``view``


def arrows(x0, y0, x1, y1, head: float) -> tuple[np.ndarray, np.ndarray]:
    """One polyline with N arrows: ends of shape ``(N,)`` or ``(T, N)``, NaN between arrows."""
    x0, y0, x1, y1 = np.broadcast_arrays(*(np.asarray(v, float) for v in (x0, y0, x1, y1)))
    dx, dy = x1 - x0, y1 - y0
    length = np.maximum(np.hypot(dx, dy), 1e-12)
    size = np.minimum(head, 0.5 * length)
    ux, uy = size * dx / length, size * dy / length
    gap = np.full(x0.shape, np.nan)
    x = np.stack([x0, x1, x1 - ux - uy / 2, x1, x1 - ux + uy / 2, gap], -1)
    y = np.stack([y0, y1, y1 - uy + ux / 2, y1, y1 - uy - ux / 2, gap], -1)
    return x.reshape(*x0.shape[:-1], -1), y.reshape(*x0.shape[:-1], -1)


def along(corners, s) -> tuple[np.ndarray, np.ndarray]:
    """Points at the distance ``s`` (taken modulo the length) along a broken line."""
    corners = np.asarray(corners, float)
    path = np.append(0, np.cumsum(np.hypot(*np.diff(corners, axis=0).T)))
    s = np.mod(s, path[-1])
    return np.interp(s, path, corners[:, 0]), np.interp(s, path, corners[:, 1])


def box(x0, x1, y0, y1) -> tuple[np.ndarray, np.ndarray]:
    return np.array([x0, x1, x1, x0, x0], float), np.array([y0, y0, y1, y1, y0], float)


# --- thermal.grand-ensemble -------------------------------------------------------------------

ARGON = 39.948 * DALTON
ROWS, COLUMNS = 10, 20
SITES = ROWS * COLUMNS


def half_pressure(t, energy) -> float:
    """Pressure, Pa, at which half of the sites are occupied; ``energy`` in joules."""
    wave = PLANCK / np.sqrt(2 * math.pi * ARGON * BOLTZMANN * t)
    return BOLTZMANN * t / wave**3 * np.exp(-energy / (BOLTZMANN * t))


def adsorption(p) -> Run:
    """Independent sites exchanging atoms with a gas: a two-state grand canonical simulation."""
    t, energy, pressure = p["T"], p["eps"] * 1e-3 * CHARGE, p["p"] * 1e3
    kt = BOLTZMANN * t
    p0 = half_pressure(t, energy)
    # Occupancy probability of one site is e^{(μ+ε)/kT} / (1 + e^{(μ+ε)/kT}).
    activity = pressure / p0
    share = activity / (1 + activity)
    mu = kt * math.log(activity) - energy

    rng = np.random.default_rng(7)
    steps, shown, renewal = 3000, 160, 0.3
    # Every step 30 % of the sites forget their state and are filled anew with this probability.
    drawn = rng.random((steps, SITES), dtype=np.float32) < share
    renewed = rng.random((steps, SITES), dtype=np.float32) < renewal
    renewed[0] = True
    last = np.maximum.accumulate(np.where(renewed, np.arange(steps)[:, None], 0), axis=0)
    occupied = np.take_along_axis(drawn, last, 0)
    count = occupied.sum(1)

    x, y = (v.ravel() + 0.5 for v in np.meshgrid(np.arange(COLUMNS), np.arange(ROWS)))
    time = np.arange(shown, dtype=float)
    atoms = round(4 + 90 * p["p"] / 100 * 70 / t)
    left, right = COLUMNS + 1.5, COLUMNS + 9.5
    start, speed = rng.random((2, atoms)), rng.normal(0, 0.012, (2, atoms)) * math.sqrt(t / 80)
    fold = lambda s: 2 * np.abs(s / 2 - np.round(s / 2))  # reflection from the walls of a unit box
    gas_x = left + 0.3 + (right - left - 0.6) * fold(start[0] + time[:, None] * speed[0])
    gas_y = 0.3 + (ROWS - 0.6) * fold(start[1] + time[:, None] * speed[1])

    axis = np.linspace(0.5, 100, 200)
    isotherm = lambda value: axis * 1e3 / (axis * 1e3 + half_pressure(value, energy))
    return Run(
        time, {"theta": float(count.mean() / SITES), "mu": mu / CHARGE * 1e3, "var": float(count.var())},
        lines=[Line(*box(0, COLUMNS, 0, ROWS), GREY, 2), Line(*box(left, right, 0, ROWS), GREY, 2)],
        clouds=[Cloud(x, y, "#33466a", 7),
                Cloud(np.where(occupied[:shown], x, OUTSIDE), np.broadcast_to(y, (shown, SITES)), YELLOW, 13),
                Cloud(gas_x, gas_y, BLUE, 9)],
        labels=[Label("поверхность: 200 мест", COLUMNS / 2, ROWS + 0.8, YELLOW),
                Label("газ-резервуар", (left + right) / 2, ROWS + 0.8, BLUE)],
        curves=[Curve(f"θ(p) при T = {t:g} К", isotherm(t), YELLOW, axis),
                Curve(f"θ(p) при T = {t + 10:g} К", isotherm(t + 10), GREY, axis)],
        curve_axis="p, кПа", marker=p["p"], playback=10,
        view=((-0.6, right + 0.6), (-0.6, ROWS + 1.6)),
        note="Численный опыт с атомами массы аргона: места независимы, на каждом не больше одного атома. "
             "θ и разброс числа частиц — средние по 3000 шагам, время в условных единицах.",
    )


# --- thermal.kinetics -------------------------------------------------------------------------

# Molar mass and the hard-sphere diameter (nm) that reproduces the viscosity at 300 K.
GASES = (("Гелий", 4.0026, 0.2156), ("Аргон", 39.948, 0.3588), ("Ксенон", 131.29, 0.4778))
BEAM = 0.1  # temperature inside a beam in units of the final one
BEAM_SPEED = math.sqrt(3 * (1 - BEAM))  # keeps the energy equal to that of the final Maxwellian


def relaxation_time(gas: int, pressure: float, t: float) -> float:
    """τ = η/p with the Chapman–Enskog viscosity of hard spheres."""
    _, mass, diameter = GASES[gas]
    viscosity = 5 / 16 * math.sqrt(mass * DALTON * BOLTZMANN * t / math.pi) / (diameter * 1e-9)**2
    return viscosity / pressure


def beams(vx, across):
    """Initial distribution, normalised to one; speeds in units of √(kT/m)."""
    norm = (2 * math.pi * BEAM)**-1.5 / 2
    return norm * (np.exp(-((vx - BEAM_SPEED)**2 + across**2) / (2 * BEAM))
                   + np.exp(-((vx + BEAM_SPEED)**2 + across**2) / (2 * BEAM)))


def entropy_deficit(left) -> np.ndarray:
    """∫ f ln(f/f₀) d³v for f = f₀ + left·(f(0) − f₀): lack of entropy per molecule, in units of k."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    speed, weight = 3.5 * (nodes + 1), 3.5 * weights
    vx, across = speed[:, None], speed[None, :]
    f0 = (2 * math.pi)**-1.5 * np.exp(-(vx**2 + across**2) / 2)
    ratio = beams(vx, across) / f0
    f = 1 + np.asarray(left, float).reshape(-1, 1, 1) * (ratio - 1)
    density = f0 * f * np.log(np.maximum(f, 1e-300)) * 2 * math.pi * across
    return 2 * weight @ density @ weight


def velocity_relaxation(p) -> Run:
    """Two opposite beams turning into a Maxwellian gas in the relaxation-time approximation."""
    moment, t = p["t"], p["T"]
    tau = relaxation_time(int(p["gas"]), p["p"] * 1e3, t) * 1e9
    time = np.linspace(0, 1.2, 145)
    left = np.exp(-time / tau)
    hot = math.sqrt(t / 300)  # speeds on the scene are in units of √(k·300 К/m)

    count = 700
    rng = np.random.default_rng(3)
    before = rng.normal(0, math.sqrt(BEAM), (2, count))
    before[0] += np.where(np.arange(count) % 2, BEAM_SPEED, -BEAM_SPEED)
    after = rng.normal(0, 1, (2, count))
    hit = time[:, None] >= rng.exponential(tau, count)
    place = lambda shown, v: (np.where(shown, hot * v[0], OUTSIDE), np.broadcast_to(hot * v[1], hit.shape))

    v = np.linspace(-4, 4, 161)
    gauss = np.exp(-v**2 / 2) / math.sqrt(2 * math.pi)
    beam = (np.exp(-(v - BEAM_SPEED)**2 / (2 * BEAM)) + np.exp(-(v + BEAM_SPEED)**2 / (2 * BEAM))) \
        / math.sqrt(8 * math.pi * BEAM)
    height = lambda f: -4 + 11 * f / hot
    shift = 11
    panel = Line(np.array([shift - 5, shift + 5]), np.full(2, -4.0), GREY, 2)
    return Run(
        time, {"delta": math.exp(-moment / tau), "lack": float(entropy_deficit(math.exp(-moment / tau))[0])},
        clouds=[Cloud(*place(hit, after), YELLOW, 6), Cloud(*place(~hit, before), BLUE, 6)],
        lines=[Line(*box(-5, 5, -4.6, 4.6), GREY, 2), panel,
               Line(hot * v + shift, height(gauss), GREY, 2, dash=True),
               Line(hot * v + shift, height(gauss + left[:, None] * (beam - gauss)), GREEN, 3)],
        labels=[Label("плоскость скоростей", 0, 5.2), Label("f(vₓ) сейчас", shift, 5.2, GREEN),
                Label("vₓ = 0", shift, -4.6, GREY)],
        curves=[Curve("δ — доля исходной анизотропии", left, BLUE),
                Curve("(S₀ − S)/k на молекулу", entropy_deficit(left), YELLOW),
                Curve("момент измерения t", np.array([math.exp(-moment / tau)]), WHITE, np.array([moment]),
                      points=True)],
        curve_axis="t, нс", playback=7, view=((-5.6, 16.4), (-5.2, 5.8)),
        note="T — температура после релаксации. На экране 700 молекул, "
             "δ и энтропия вычислены по функции распределения.",
    )


# --- electro.kirchhoff ------------------------------------------------------------------------

SAMPLES = (("Образец А", 150), ("Образец Б", 120), ("Образец В", 180))
GALVANOMETER = 100.0


def bridge_currents(u: float, r1: float, r2, r3: float, r4: float) -> tuple:
    """Currents I₁…I₄ and I_G (from B to C) from two node equations."""
    # Potentials of B and C relative to D.
    bb, cc = 1 / r1 + 1 / r2 + 1 / GALVANOMETER, 1 / r3 + 1 / r4 + 1 / GALVANOMETER
    det = bb * cc - 1 / GALVANOMETER**2
    vb = u * (cc / r1 + 1 / GALVANOMETER / r3) / det
    vc = u * (bb / r3 + 1 / GALVANOMETER / r1) / det
    return (u - vb) / r1, vb / r2, (u - vc) / r3, vc / r4, (vb - vc) / GALVANOMETER


def bridge(p) -> Run:
    """Wheatstone bridge with an unknown fourth arm; charges move with the speed proportional to current."""
    u, r1, r2, r3, r4 = p["U"], p["R1"], p["R2"], p["R3"], SAMPLES[int(p["sample"])][1]
    i1, i2, i3, i4, ig = currents = [1e3 * float(i) for i in bridge_currents(u, r1, r2, r3, r4)]
    a, b, c, d = (-7, 0), (0, 3.4), (0, -3.4), (7, 0)
    supply = [d, (9, 0), (9, -5.4), (-9, -5.4), (-9, 0), a]
    branches = ([a, b], [b, d], [a, c], [c, d], [b, c], supply)
    time = np.linspace(0, 8, 240)
    lines = [Line(*np.array(way, float).T, GREY, 2) for way in branches]
    clouds = []
    for way, current in zip(branches, (*currents, i1 + i3)):
        length = float(np.hypot(*np.diff(np.array(way, float), axis=0).T).sum())
        start = np.arange(0, length, 0.85)
        # The charges are spaced uniformly, so wrapping round the branch is invisible.
        clouds.append(Cloud(*along(way, start + time[:, None] * current / 25), YELLOW, 6))
    colors = (GREY, BLUE, GREY, VIOLET)
    for way, color in zip(branches[:4], colors):
        ends = np.array(way, float)
        lines.append(Line(*(ends[0] + np.outer([0.36, 0.64], ends[1] - ends[0])).T, color, 13))
    turn = np.linspace(0, 2 * math.pi, 41)
    lines.append(Line(0.75 * np.cos(turn), 0.75 * np.sin(turn), GREEN, 3))
    lines += [Line(np.full(2, -0.2), np.array([-6.2, -4.6]), WHITE, 3),
              Line(np.full(2, 0.2), np.array([-5.8, -5.0]), WHITE, 6)]
    axis = np.linspace(10, 500, 300)
    balanced = abs(ig) < 1e-6 * i1
    text = ("Мост уравновешен: ток через гальванометр равен нулю." if balanced else
            f"Ток через гальванометр идёт {'от B к C' if ig > 0 else 'от C к B'}.")
    return Run(
        time, {"I1": i1, "I2": i2, "I3": i3, "I4": i4, "IG": 0.0 if balanced else ig},
        clouds=clouds, lines=lines,
        labels=[Label("A", -7.2, 0.7), Label("B", 0, 4), Label("C", 0, -4), Label("D", 7.2, 0.7),
                Label(f"R₁ = {r1:g} Ом", -5.2, 2.7), Label(f"R₂ = {r2:g} Ом", 5.2, 2.7, BLUE),
                Label(f"R₃ = {r3:g} Ом", -5.2, -2.7), Label("Rₓ = ?", 5, -2.7, VIOLET),
                Label("G", 1.3, 0, GREEN), Label(f"+   U = {u:g} В   −", 0, -6.8)],
        curves=[Curve("I_G, мА", 1e3 * bridge_currents(u, r1, axis, r3, r4)[4], GREEN, axis),
                Curve("нуль прибора", 0 * axis, GREY, axis)],
        curve_axis="R₂, Ом", marker=r2, playback=8, view=((-10.5, 10.5), (-7.5, 4.8)),
        note=text + " Токи I₁ и I₃ считаем от A, I₂ и I₄ — к D, ток I_G положителен от B к C. "
                    "Сопротивление гальванометра 100 Ом, источник идеальный.",
    )


# --- electro.media-current --------------------------------------------------------------------

METALS = (("Медь: M = 63,55 г/моль, z = 2", 63.546, 2), ("Серебро: M = 107,87 г/моль, z = 1", 107.868, 1),
          ("Никель: M = 58,69 г/моль, z = 2", 58.693, 2))


def plate(side: float, inner, bottom: float, top: float, rungs: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """A hatched plate between the fixed ``side`` and the moving face ``inner`` of shape ``(T,)``."""
    y = np.repeat(np.linspace(bottom, top, rungs), 2)
    outer = np.tile([True, False, False, True], rungs)[:2 * rungs]
    x = np.where(outer, side, inner[:, None])
    # Close the outline: down the moving face and back up the outer side.
    x = np.concatenate([x, inner[:, None], inner[:, None], np.full((len(inner), 2), side)], 1)
    y = np.concatenate([y, [top, bottom, bottom, top]])
    return x, np.broadcast_to(y, x.shape)


def electrolysis(p) -> Run:
    """Metal carried from a soluble anode to the cathode by a constant current."""
    _, molar, valence = METALS[int(p["metal"])]
    current, minutes = p["I"], p["t"]
    time = np.linspace(0, minutes, 180)
    mass = molar * current * 60 * time / (valence * FARADAY)
    bottom, top, level = 0.6, 6.2, 5.2
    layer = mass / 12  # drawn thickness, strongly enlarged
    anode_face, cathode_face = 3.2 - layer, 12.6 - layer
    rng = np.random.default_rng(5)
    count = 26
    phase = 0.02 * current * 180 / 3 * np.linspace(0, 1, len(time))[:, None] * 6
    ions = []
    for color, sign, size in ((YELLOW, 1, 11), (BLUE, -1, 14)):
        s = np.mod(rng.random(count) + sign * phase * 0.25, 1)
        y = bottom + 0.3 + (level - bottom - 0.6) * (np.arange(count) + 0.5) / count
        rng.shuffle(y)
        ions.append(Cloud(anode_face[:, None] + 0.3 + s * (cathode_face - anode_face - 0.6)[:, None],
                          y + 0.08 * np.sin(40 * s + np.arange(count)), color, size))
    wire = [(2.6, top), (2.6, 8.2), (12.8, 8.2), (12.8, top)]
    start = np.arange(0, 14.2, 0.6)
    return Run(
        time, {"q": current * 60 * minutes, "m": float(mass[-1])},
        clouds=[*ions, Cloud(*along(wire, start + phase * 3), GREEN, 6)],
        lines=[Line(np.array([0.8, 0.8, 14.6, 14.6]), np.array([6, 0, 0, 6]), GREY, 4),
               Line(np.array([0.8, 14.6]), np.full(2, level), BLUE, 1, dash=True),
               Line(*np.array(wire).T, GREY, 2),
               Line(*plate(2, anode_face, bottom, top), YELLOW, 2),
               Line(*plate(13, cathode_face, bottom, top), YELLOW, 2),
               Line(np.full(2, 7.5), np.array([7.5, 8.9]), WHITE, 3),
               Line(np.full(2, 7.9), np.array([7.8, 8.6]), WHITE, 6)],
        labels=[Label("анод +", 1.1, 6.8, WHITE), Label("катод −", 14.4, 6.8, WHITE),
                Label(f"I = {current:g} А".replace(".", ","), 9.6, 7.5, GREEN)],
        curves=[Curve("масса металла на катоде, г", mass, YELLOW)],
        curve_axis="t, мин", playback=6, view=((-2, 17.4), (-0.6, 9.3)),
        note="Анод из того же металла растворяется, раствор перемешивают, весь ток идёт на перенос металла. "
             "Толщина слоя и скорость ионов на рисунке сильно увеличены.",
    )


# --- electro.dielectrics ----------------------------------------------------------------------

# Name and depolarising factor N: inside the body E = E₀ − N·P/ε₀.
BODIES = (("Пластина поперёк поля", 1.0), ("Длинный цилиндр поперёк поля", 1 / 2), ("Шар", 1 / 3),
          ("Длинный стержень вдоль поля", 0.0))
SLAB, ROD = 0.6, 0.5  # half-thickness of the plate and of the rod


def polarised_field(shape: int, eps: float, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Field in units of E₀ in the central plane; the body radius is one, E₀ is along x."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    inner = 1 / (1 + BODIES[shape][1] * (eps - 1))
    zero = np.zeros(x.shape)
    if shape == 0:
        return np.where(np.abs(x) < SLAB, inner, 1.0), zero
    if shape == 3:
        return zero + 1, zero
    r2 = np.maximum(x**2 + y**2, 1e-9)
    inside = r2 < 1
    if shape == 1:
        k = (eps - 1) / (eps + 1)
        ex, ey = 1 + k * (x**2 - y**2) / r2**2, 2 * k * x * y / r2**2
    else:
        k = (eps - 1) / (eps + 2)
        ex, ey = 1 + k * (2 * x**2 - y**2) / r2**2.5, 3 * k * x * y / r2**2.5
    return np.where(inside, inner, ex), np.where(inside, 0.0, ey)


def field_lines(shape: int, eps: float, start: np.ndarray, x0=-4.0, step=0.02, count=430):
    """Lines of the field from the left edge, second-order steps of equal length."""
    x, y = np.full(start.shape, x0), start.astype(float)
    way = [(x, y)]
    direction = lambda ex, ey: (ex / np.hypot(ex, ey), ey / np.hypot(ex, ey))
    for _ in range(count):
        ux, uy = direction(*polarised_field(shape, eps, x, y))
        ux, uy = direction(*polarised_field(shape, eps, x + step / 2 * ux, y + step / 2 * uy))
        x, y = x + step * ux, y + step * uy
        way.append((x, y))
    return np.array(way).transpose(1, 2, 0)


def dielectric_body(p) -> Run:
    """A dielectric body in a uniform external field: polarisation, bound charges, bent lines."""
    shape, eps, field = int(p["shape"]), p["eps"], p["E0"] * 1e3
    name, factor = BODIES[shape]
    ratio = 1 + factor * (eps - 1)
    inside = field / ratio
    polarisation = EPS0 * (eps - 1) * inside
    window = ((-4, 4), (-1.7, 1.7))
    x, y = np.linspace(*window[0], 321), np.linspace(*window[1], 137)
    values = np.hypot(*polarised_field(shape, eps, x[None, :], y[:, None]))
    start = np.linspace(-1.65, 1.65, 12)
    if shape in (1, 2):  # crowd the lines near the axis, where the body gathers them
        start = np.linspace(-1.9, 1.9, 14)
    line_x, line_y = field_lines(shape, eps, start)
    lines = [Line(np.where((np.abs(b) < 1.7) & (np.abs(a) <= 4), a, np.nan), b, WHITE, 1.5) for a, b in zip(line_x, line_y)]
    turn = np.linspace(0, 2 * math.pi, 181)
    signs = round(5 * (eps - 1) / ratio) if factor else 0  # proportional to P
    spread = (np.arange(signs) + 0.5) / max(signs, 1) * 2 - 1
    if shape == 0:
        lines += [Line(np.full(2, s * SLAB), np.array(window[1]), GREEN, 3) for s in (-1, 1)]
        edge_x, edge_y = np.full(signs, SLAB), spread * 1.55
    elif shape == 3:
        lines += [Line(np.array(window[0]), np.full(2, s * ROD), GREEN, 3) for s in (-1, 1)]
        edge_x = edge_y = np.empty(0)
    else:
        lines.append(Line(np.cos(turn), np.sin(turn), GREEN, 3))
        # Equal steps in y put the signs with the density ∝ cos θ.
        edge_x, edge_y = np.sqrt(1 - spread**2), spread
    clouds = [Cloud(edge_x, edge_y, YELLOW, 11), Cloud(-edge_x, edge_y, BLUE, 11)] if signs else []
    axis = np.linspace(1, 20, 60)
    colors = (YELLOW, BLUE, GREEN, VIOLET)
    end = " Торцы стержня со связанными зарядами далеко за краем рисунка." if shape == 3 else ""
    return Run(
        np.zeros(1), {"E": inside / 1e3, "ratio": ratio, "P": polarisation * 1e9},
        lines=lines, clouds=clouds, heatmaps=[Heatmap(values, *window, limits=(0, 3))],
        labels=[Label("E₀ →", -3.4, 1.86), Label(f"ε = {eps:g}".replace(".", ","), 0, 1.86, GREEN)],
        curves=[Curve(short, 1 + n * (axis - 1), color, axis) for short, (_, n), color in
                zip(("пластина", "цилиндр", "шар", "стержень вдоль поля"), BODIES, colors)],
        curve_axis="ε", marker=eps, view=((-4, 4), (-1.72, 2.02)),
        note="Линии показывают направление поля E, а яркость фона — его силу. Диэлектрик линейный и однородный, внешнее поле создают "
             "далёкие заряды, поэтому тело на него не влияет." + end,
    )


# --- electro.maxwell-equations ----------------------------------------------------------------

GAP = 2.5  # drawn half-width of the gap, cm


def ring_field(r, a: float, current: float, gap) -> np.ndarray:
    """Magnetic field at the distance ``r``: total current inside the circle over its length."""
    enclosed = np.where(gap, np.minimum(np.asarray(r) / a, 1)**2, 1.0)
    return MU0 * current * enclosed / (2 * math.pi * np.asarray(r))


def displacement_current(p) -> Run:
    """Field around the wire and between the round plates of a capacitor fed by an alternating current."""
    gap, r, a = int(p["place"]), p["r"], p["a"]
    current, omega = p["I"] * 1e-3, 2 * math.pi * p["f"] * 1e6
    strength = current / (omega * EPS0 * math.pi * (a / 100)**2)
    value = float(ring_field(r / 100, a / 100, current, gap))
    turns = np.linspace(0, 2, 97)
    phase = 2 * math.pi * turns
    width, height = 23, 12
    x, y = np.linspace(-width, width, 127), np.linspace(-height, height, 76)
    shape = np.sign(y)[:, None] * ring_field(
        np.maximum(np.abs(y), 0.3)[:, None] / 100, a / 100, current, np.abs(x)[None, :] < GAP)
    top = float(ring_field(a / 100, a / 100, current, 0)) * 1.4
    frames = (np.cos(phase)[:, None, None] * shape).astype(np.float32)
    rows = np.linspace(-0.8, 0.8, 7) * a
    half = (GAP - 0.4) * np.sin(phase)[:, None] * np.ones(len(rows))
    centre = 0 if gap else -11
    turn = np.linspace(0, 2 * math.pi, 81)
    carriers = np.arange(GAP + 1.2, width + 1, 1.5)
    sway = 1.0 * np.sin(phase)[:, None]
    axis = np.linspace(0.5, 12, 200)
    tesla = 1e9
    return Run(
        turns, {"B": value * tesla, "E0": strength / 1e3},
        heatmaps=[Heatmap(frames, (-width, width), (-height, height), limits=(-top, top))],
        lines=[Line(np.array([-width, -GAP]), np.zeros(2), GREY, 5), Line(np.array([GAP, width]), np.zeros(2), GREY, 5),
               Line(np.full(2, -GAP), np.array([-a, a]), GREY, 7), Line(np.full(2, GAP), np.array([-a, a]), GREY, 7),
               Line(*arrows(-half, rows, half, rows, 0.8), WHITE, 2),
               Line(centre + 0.22 * r * np.cos(turn), r * np.sin(turn), GREEN, 3)],
        clouds=[Cloud(-carriers + sway, np.zeros((len(turns), len(carriers))), WHITE, 6),
                Cloud(carriers + sway, np.zeros((len(turns), len(carriers))), WHITE, 6)],
        labels=[Label("контур", centre, min(max(r, a if gap else 0) + 1, 11.6), GREEN), Label("провод", 14, 1.4),
                Label("обкладки", 6.6, a if a < 11 else 10.5)],
        curves=[Curve("вокруг провода: B, нТл", tesla * ring_field(axis / 100, a / 100, current, 0), YELLOW, axis),
                Curve("между обкладками: B, нТл", tesla * ring_field(axis / 100, a / 100, current, 1), GREEN, axis)],
        curve_axis="r, см", marker=r, playback=8, view=((-width, width), (-height, height)),
        note="B, I и E₀ — амплитуды. Показаны два периода, зазор увеличен по толщине. "
             "Рассеянное поле у края обкладок не учтено.",
    )


# --- electro.poynting -------------------------------------------------------------------------

def coaxial(p) -> Run:
    """Flow of energy in the gap of an ideal coaxial cable between a source and a load."""
    u, load, a, b, r = p["U"], p["R"], p["a"], p["b"], p["r"]
    sign = 1 if p["pole"] == 0 else -1
    current, log = u / load, math.log(b / a)
    in_gap = a <= r <= b
    e = sign * u / (r * 1e-3 * log) if in_gap else 0.0
    h = sign * current / (2 * math.pi * r * 1e-3) if in_gap else 0.0
    # Speed of the energy S/w; it equals c when the load matches the cable.
    share = load / (MU0 * C / (2 * math.pi) * log)
    speed = 2 / (share + 1 / share)

    length = 4.2 * b
    y = np.linspace(-1.12 * b, 1.12 * b, 225)
    radius = np.abs(y)
    flow = np.where((radius >= a) & (radius <= b), 1 / np.maximum(radius, a)**2, 0)
    heat = np.log10(1 + 30 * flow * a**2) / math.log10(31)
    time = np.linspace(0, 1, 160)
    rng = np.random.default_rng(2)
    count = 90
    # Density of the packets across the gap follows S ∝ 1/r².
    level = 1 / (1 / a - rng.random(count) * (1 / a - 1 / b))
    side = np.where(np.arange(count) % 2, 1, -1)
    packets = np.mod(rng.random(count) + 1.6 * speed * time[:, None], 1) * length
    posts = length * np.array([0.2, 0.5, 0.8])
    near, far = (a + 0.08 * (b - a), b - 0.06 * (b - a))
    begin, end = (near, far) if sign > 0 else (far, near)
    ups = arrows(np.tile(posts, 2), np.repeat([begin, -begin], 3), np.tile(posts, 2),
                 np.repeat([end, -end], 3), 0.12 * b)
    marks = ("⊙", "⊗") if sign > 0 else ("⊗", "⊙")
    middle = 0.55 * (a + b)
    axis = np.linspace(a, b, 200)
    density = lambda s: u * current / (2 * math.pi * s**2 * log)
    where = "" if in_gap else " Прибор стоит внутри металла: там поле E и поток равны нулю." if r < a else \
        " Прибор стоит снаружи кабеля: поля и потока там нет."
    return Run(
        time, {"I": current, "E": abs(e) / 1e3, "H": abs(h), "S": e * h * 1e-6, "speed": speed},
        heatmaps=[Heatmap(np.repeat(heat[:, None], 2, 1), (0, length), (-1.12 * b, 1.12 * b), limits=(0, 1.6))],
        lines=[*(Line(np.array([0, length]), np.full(2, s * a), GREY, 3) for s in (-1, 1)),
               *(Line(np.array([0, length]), np.full(2, s * b), GREY, 7) for s in (-1, 1)),
               Line(*box(-0.75 * b, -0.04 * b, -0.5 * b, 0.5 * b), WHITE, 2),
               Line(*box(length + 0.04 * b, length + 0.75 * b, -0.5 * b, 0.5 * b), WHITE, 2),
               Line(*ups, YELLOW, 2)],
        clouds=[Cloud(packets, np.broadcast_to(level * side, packets.shape), GREEN, 6)],
        bodies=[Body(np.full(len(time), 0.65 * length), np.full(len(time), r), WHITE, 13)],
        labels=[Label("источник", -0.4 * b, 0.68 * b), Label("нагрузка", length + 0.4 * b, 0.68 * b),
                *(Label(f"{mark} H", 0.35 * length, s * middle, BLUE) for mark, s in zip(marks, (1, -1))),
                Label("E", posts[0] - 0.12 * b, middle, YELLOW),
                Label("S →", length / 2, -1.28 * b, GREEN)],
        curves=[Curve("S(r), Вт/мм²", density(axis), GREEN, axis)],
        curve_axis="r, мм", marker=float(np.clip(r, a, b)), playback=6,
        view=((-0.95 * b, length + 0.95 * b), (-1.42 * b, 1.3 * b)),
        note="Проводники идеальные, между ними воздух. Скорость зелёных точек пропорциональна v/c." + where,
    )


# --- electro.gauge ----------------------------------------------------------------------------

FLUX_QUANTUM = PLANCK / CHARGE  # h/e: the flux that shifts the pattern by one fringe
ENDS, BEND = 10.0, 3.6  # drawing: positions of the source and the screen, height of the paths


def solenoid_potential(x, y, flux: float, radius: float, extra: float = 0.0):
    """Symmetric vector potential of a long solenoid plus the gradient of χ = extra·x."""
    r2 = np.asarray(x, float)**2 + np.asarray(y, float)**2
    scale = flux / (2 * math.pi * np.maximum(r2, radius**2))
    return -scale * y + extra, scale * x


def path_integral(side: int, flux: float, radius: float, extra: float, size: float) -> float:
    """∫A·dl from the source to the screen past the solenoid above (+1) or below (−1)."""
    total = 0.0
    corners = [(-ENDS, 0.0), (0.0, side * BEND), (ENDS, 0.0)]
    nodes, weights = np.polynomial.legendre.leggauss(60)
    for (x0, y0), (x1, y1) in zip(corners, corners[1:]):
        s = (nodes + 1) / 2
        ax, ay = solenoid_potential(size * (x0 + s * (x1 - x0)), size * (y0 + s * (y1 - y0)), flux, radius, extra)
        total += float((weights / 2 * (ax * (x1 - x0) + ay * (y1 - y0))).sum()) * size
    return total


def aharonov_bohm(p) -> Run:
    """Electron interference around a solenoid whose field never touches the electrons."""
    radius, field = p["R"] * 1e-6, p["B"] * 1e-3
    flux = field * math.pi * radius**2
    size = 1e-6 * 1.4  # one unit of the drawing
    extra = p["chi"] * FLUX_QUANTUM / (2 * ENDS * size)
    upper = path_integral(1, flux, radius, extra, size) / FLUX_QUANTUM
    lower = path_integral(-1, flux, radius, extra, size) / FLUX_QUANTUM
    shift = lower - upper  # the electron charge is negative

    time = np.linspace(0, 1, 121)
    ramp = np.minimum(time / 0.75, 1)
    screen = np.linspace(-8, 8, 321)
    envelope = np.exp(-(screen / 6)**2)
    pattern = lambda moved: envelope * (1 + np.cos(2 * math.pi * (screen - moved))) / 2
    frames = np.array([pattern(shift * s) for s in ramp])[:, :, None] * np.ones((1, 1, 2))
    scale = 0.7  # height of one fringe on the drawing
    turn = np.linspace(0, 2 * math.pi, 61)
    core = radius / size
    fly = np.arange(12) / 12
    way = [[(-ENDS, 0), (0, s * BEND), (ENDS, 0)] for s in (1, -1)]
    length = 2 * math.hypot(ENDS, BEND)
    grid_x, grid_y = (v.ravel() for v in np.meshgrid(np.linspace(-7.5, 7.5, 6), (-4.8, -1.7, 1.7, 4.8)))
    # Arrows are drawn in the final scale of the strongest possible potential outside the core.
    ax, ay = solenoid_potential(grid_x * size, grid_y * size, flux, radius)
    unit = FLUX_QUANTUM / size
    grow = ramp[:, None] * 22 / unit
    dx, dy = grow * ax + 22 * extra / unit, grow * ay
    stretch = 1 / np.maximum(np.hypot(dx, dy) / 2.3, 1)
    tips = arrows(grid_x - dx * stretch / 2, grid_y - dy * stretch / 2,
                  grid_x + dx * stretch / 2, grid_y + dy * stretch / 2, 0.45)
    strip = (ENDS, ENDS + 2.4)
    mark = scale * shift * ramp[:, None] * np.ones(2)
    return Run(
        time, {"flux": flux * 1e15, "up": upper, "down": lower, "N": shift},
        heatmaps=[Heatmap(frames, strip, (-8 * scale, 8 * scale), limits=(0, 1))],
        lines=[Line(*tips, VIOLET, 2), *(Line(*np.array(w, float).T, GREY, 1) for w in way),
               Line(core * np.cos(turn), core * np.sin(turn), YELLOW, 4),
               Line(np.array([strip[1], strip[1] + 0.9]), np.zeros(2), GREY, 2),
               Line(np.tile([strip[1], strip[1] + 0.9], (len(time), 1)), mark, GREEN, 4)],
        clouds=[Cloud(*along(w, (fly + 1.5 * time[:, None]) * length), BLUE, 7) for w in way],
        labels=[Label("B", 0, 0, YELLOW), Label("источник", -ENDS, 0.9, BLUE),
                Label("экран", ENDS + 1.2, 8 * scale + 0.6)],
        curves=[Curve("экран без поля", pattern(0), GREY, screen),
                Curve("экран при заданном B", pattern(shift), GREEN, screen)],
        curve_axis="место на экране, в ширинах полосы", marker=shift, playback=7,
        view=((-12, 14), (-6.4, 7)),
        note="В начале анимации поле плавно включают, поэтому сдвиг можно проследить дальше одной полосы. "
             "Поле B есть только внутри жёлтого круга. Длина стрелок A ограничена, рисунок не в масштабе.",
    )


# --- electro.covariant ------------------------------------------------------------------------

def boosted(ey, by, bz, beta) -> tuple:
    """Fields (E and cB in one unit) in the frame moving along x; E is along y. Returns Ey, Ez, By, Bz."""
    gamma = 1 / np.sqrt(1 - np.asarray(beta, float)**2)
    return gamma * (ey - beta * bz), gamma * beta * by, gamma * by, gamma * (bz - beta * ey)


def field_transform(p) -> Run:
    """Electric and magnetic vectors at one point in two inertial frames."""
    e, cb, beta = p["E"], p["cB"], p["beta"]
    angle = math.radians(p["angle"])
    by, bz = cb * math.cos(angle), cb * math.sin(angle)
    if p["angle"] == 90:
        by = 0.0
    ey1, ez1, by1, bz1 = (float(v) for v in boosted(e, by, bz, beta))
    electric, magnetic = math.hypot(ey1, ez1), math.hypot(by1, bz1)
    time = np.linspace(0, 1, 100)
    way = beta * np.minimum(time / 0.8, 1)
    eys, ezs, bys, bzs = (np.broadcast_to(v, time.shape) for v in boosted(e, by, bz, way))
    size = 1.12 * max(e, cb, np.hypot(eys, ezs).max(), np.hypot(bys, bzs).max())
    left, right = -1.35 * size, 1.35 * size
    head = 0.12 * size
    zero = np.zeros((len(time), 1))
    lines = [Line(*arrows([left], [0], [left], [e], head), YELLOW, 4),
             Line(*arrows([left], [0], [left + bz], [by], head), BLUE, 4),
             Line(*arrows(zero + right, zero, right + ezs[:, None], eys[:, None], head), YELLOW, 4),
             Line(*arrows(zero + right, zero, right + bzs[:, None], bys[:, None], head), BLUE, 4)]
    for centre in (left, right):
        lines += [Line(np.array([centre - 1.1 * size, centre + 1.1 * size]), np.zeros(2), GREY, 1, dash=True),
                  Line(np.full(2, centre), np.array([-size, size]), GREY, 1, dash=True)]
    axis = np.linspace(-0.9, 0.9, 181)
    eyc, ezc, byc, bzc = boosted(e, by, bz, axis)
    tiny = 1e-9 * size
    number = f"{beta:g}".replace(".", ",").replace("-", "−")
    return Run(
        time, {"E1": 0.0 if electric < tiny else electric, "cB1": 0.0 if magnetic < tiny else magnetic,
               "dot": e * by},
        lines=lines,
        bodies=[Body(right + ezs, eys, YELLOW, 7, trail=True), Body(right + bzs, bys, BLUE, 7, trail=True)],
        labels=[Label("лаборатория", left, 1.25 * size), Label(f"система K′: v = {number} c", right, 1.25 * size, GREEN),
                Label("y", left - 0.1 * size, 0.93 * size, GREY), Label("z", left + 1.02 * size, -0.12 * size, GREY),
                 *([Label("E", left - 0.13 * size, 0.6 * e, YELLOW)] if e > 0.3 * size else []),
                *([Label("cB", left + 0.6 * bz + 0.1 * size, 0.6 * by - 0.12 * size, BLUE)]
                  if cb > 0.3 * size else []),
               Label("y", right - 0.1 * size, 0.93 * size, GREY),
                Label("z", right + 1.02 * size, -0.12 * size, GREY)],
        curves=[Curve("E′, МВ/м", np.hypot(eyc, ezc), YELLOW, axis),
                Curve("cB′, МВ/м", np.hypot(byc, bzc), BLUE, axis)],
        curve_axis="v/c", marker=beta, playback=5,
        view=((-2.6 * size, 2.6 * size), (-1.12 * size, 1.42 * size)),
        note="Обе картинки в одном масштабе. Скорость v перпендикулярна плоскости рисунка. "
             "Поле B в лаборатории " + f"{cb * 1e9 / C:.2f} мТл.".replace(".", ",", 1),
    )


# --- electro.macroscopic-media ----------------------------------------------------------------

def permittivity(omega, resonance: float, plasma: float, loss: float):
    """Lorentz oscillator for the time factor exp(−iωt); all frequencies in one unit."""
    omega = np.asarray(omega, float)
    return 1 + plasma**2 / (resonance**2 - omega**2 - 1j * loss * omega)


def oscillator_medium(p) -> Run:
    """A light wave meets a medium of damped oscillators: refraction, absorption and reflection."""
    omega, resonance, plasma, loss = p["w"], p["w0"], p["wp"], p["g"]
    eps = complex(permittivity(omega, resonance, plasma, loss))
    index = complex(np.sqrt(eps))
    index = index if index.imag >= 0 else -index
    reflected, passed = (1 - index) / (1 + index), 2 / (1 + index)
    # Coordinate along the beam in vacuum wavelengths, time in periods.
    time = np.linspace(0, 4, 160)
    swing = np.exp(-2j * math.pi * time)[:, None]
    outside, inside = np.linspace(-2, 0, 160), np.linspace(0, 2.4, 260)
    k = 2j * math.pi
    left = np.exp(k * outside) + reflected * np.exp(-k * outside)
    right = passed * np.exp(k * index * inside)
    # Displacement of the electrons is opposite to P = ε₀(ε − 1)E; the scale is compressive.
    places = np.linspace(0.12, 2.28, 19)
    moving = -(eps - 1) * passed * np.exp(k * index * places)
    peak = np.abs(moving).max()
    moving = moving * 0.5 * peak**0.5 / (1 + peak**0.5) / peak
    base = -3.1
    wavelength = 1e9 * PLANCK * C / (omega * CHARGE)
    axis = np.linspace(0.5, 20, 500)
    curve = permittivity(axis, resonance, plasma, loss)
    reflection = abs(reflected)**2
    low, high = -6, 10
    first, second = np.clip(curve.real, low, high), np.clip(curve.imag, low, high)
    return Run(
        time, {"chi": eps.real - 1, "n": index.real, "kappa": index.imag, "refl": 100 * reflection,
               "depth": wavelength / (4 * math.pi * index.imag)},
        lines=[Line(np.zeros(2), np.array([-3.9, 2.4]), GREY, 3),
               Line(np.array([-2, 2.4]), np.zeros(2), GREY, 1),
               Line(outside, (swing * left).real, BLUE, 3), Line(inside, (swing * right).real, YELLOW, 3),
               *(Line(inside, s * np.abs(right), GREY, 1, dash=True) for s in (-1, 1)),
               *(Line(outside, s * np.abs(left), GREY, 1, dash=True) for s in (-1, 1)),
               Line(np.array([0.02, 2.4]), np.full(2, base), GREY, 1, dash=True)],
        clouds=[Cloud(places, np.full(len(places), base), VIOLET, 11),
                Cloud(np.broadcast_to(places, (len(time), len(places))), base + (swing * moving).real, GREEN, 7)],
        labels=[Label("вакуум", -1, 2.6, BLUE), Label("вещество", 1.2, 2.6, YELLOW),
                Label("электроны", -0.4, base, GREEN)],
        curves=[Curve("ε′", first, BLUE, axis), Curve("ε″", second, YELLOW, axis)],
        curve_axis="ħω, эВ", marker=omega, playback=8, view=((-2, 2.4), (-4, 3)),
        note="Амплитуда падающей волны равна единице, пунктир — огибающая. На графике значения вне "
             f"−6…10 срезаны. Длина волны в вакууме {wavelength:.0f} нм.",
    )


EXPERIMENTS = (
    Experiment(
        slug="thermal.grand-ensemble",
        goal="Снять изотерму адсорбции, найти давление половинного заполнения и увидеть, как химический "
             "потенциал управляет числом частиц.",
        scene="Слева поверхность сверху: 200 тёмных точек — места, жёлтые кружки — осевшие атомы. Справа газ, "
              "голубые точки — его атомы. Во время анимации атомы садятся на поверхность и покидают её. На нижнем "
              "графике доля занятых мест θ в зависимости от давления: жёлтая линия для вашей температуры, серая "
              "для температуры на 10 К выше. Белая вертикаль отмечает выбранное давление.",
        idea="Для независимых мест большой ансамбль даёт θ = p/(p + p₀). Отсюда 1/θ = 1 + p₀·(1/p). На осях 1/p и "
             "1/θ изотерма становится прямой: её наклон равен p₀, а отрезок равен единице. Если отрезок другой, "
             "места не независимы. Половина мест занята, когда μ = −ε, поэтому прибор показывает и μ.",
        steps=(
            "Поставьте «Температура T» 80 К, «Энергия связи ε» 100 мэВ, «Давление газа p» 5 кПа. Нажмите "
            "«Запустить» и посмотрите, как меняется набор занятых мест.",
            "Нажмите «Записать в журнал». Повторите запись при p = 8, 10, 15, 20, 30 и 50 кПа.",
            "Постройте 1/θ от 1/p. Наклон прямой равен p₀ в килопаскалях, отрезок должен быть близок к 1.",
            "Подберите давление, при котором θ ближе всего к 0,5. Сравните μ в этой точке с −ε, а разброс D с "
            "числом 200·θ·(1 − θ).",
            "Поставьте T = 90 К и в новой серии запишите θ при p = 20, 30, 50, 70 и 100 кПа. Во сколько раз выросло p₀?",
        ),
        columns=(
            Quantity("T", "T", "К"), Quantity("eps", "ε", "мэВ"), Quantity("p", "p", "кПа"),
            Quantity("theta", "θ"), Quantity("mu", "μ", "мэВ"), Quantity("var", "D = ⟨ΔN²⟩"),
        ),
        question="Почему нагревание освобождает поверхность, хотя давление газа прежнее? При каком заполнении число "
                 "занятых мест колеблется сильнее всего?",
        explanation="При 80 К и ε = 100 мэВ наклон равен примерно 18,9 кПа, отрезок 1,00; формула даёт p₀ = 18,8 кПа. "
                    "При 90 К p₀ ≈ 126 кПа, почти в 7 раз больше: атому легче набрать энергию отрыва, а у нагретого "
                    "газа при том же давлении μ ниже.\n\n"
                    "Около 19 кПа занята половина мест, и μ ≈ −100 мэВ = −ε. Там же разброс наибольший: "
                    "D ≈ 50, то есть 200·0,5·0,5. Почти пустая и почти полная поверхности колеблются слабо.\n\n"
                    "Типичная ошибка — считать, что θ всегда растёт пропорционально p. Так бывает только при p ≪ p₀. "
                    "Модель не учитывает притяжение соседних атомов и второй слой.",
        axes=(("p", "1/x"), ("theta", "1/x")),
        parameters=(
            Parameter("T", "Температура T", "К", 70, 110, 80, 5),
            Parameter("p", "Давление газа p", "кПа", 1, 100, 10, 1),
            Parameter("eps", "Энергия связи ε", "мэВ", 80, 120, 100, 5),
        ),
        model=adsorption,
        axis_labels=("место вдоль поверхности", "ряд"),
    ),
    Experiment(
        slug="thermal.kinetics",
        goal="Проследить, как два встречных пучка превращаются в максвелловский газ, измерить время релаксации и "
             "найти по нему вязкость.",
        scene="Слева каждая точка — скорость одной молекулы. Голубые ещё не сталкивались и летят двумя встречными "
              "пучками, жёлтые уже испытали удар. Справа зелёная линия — распределение по vₓ сейчас, серый пунктир — "
              "распределение Максвелла. Внизу голубая линия — отклонение δ, жёлтая — недостаток энтропии. Белая "
              "вертикаль идёт вместе с анимацией, белая точка отмечает выбранный момент t.",
        idea="Величина δ = (⟨vₓ²⟩ − ⟨v_y²⟩) / (то же при t = 0) показывает, какая часть отклонения от равновесия "
             "осталась. В приближении времени релаксации δ = exp(−t/τ), поэтому ln δ от t — прямая с наклоном −1/τ. "
             "Зная τ, находят вязкость η = pτ: свойство течения газа получается из затухания в пространстве скоростей.",
        steps=(
            "Выберите «Газ» Аргон, «Давление p» 100 кПа, «Температура T» 300 К, «Момент измерения t» 0,1 нс. Нажмите "
            "«Запустить» и следите за зелёной линией справа.",
            "Запишите δ при t = 0,1; 0,2; 0,3; 0,4; 0,5 и 0,6 нс, не меняя остального.",
            "Постройте ln δ от t. Время релаксации τ равно единице, делённой на модуль наклона.",
            "Начните новую серию при p = 50 кПа: пучки исчезают медленнее. Найдите τ снова. Сравните произведения p·τ: это вязкость η.",
            "Меняйте t и сравните, что исчезает быстрее: отклонение δ или недостаток энтропии.",
        ),
        columns=(
            Quantity("p", "p", "кПа"), Quantity("T", "T", "К"), Quantity("t", "t", "нс"),
            Quantity("delta", "δ", "", 0.02), Quantity("lack", "(S₀ − S)/k"),
        ),
        question="Почему вязкость газа почти не зависит от давления? Может ли жёлтая кривая на графике пойти вверх?",
        explanation="Для аргона при 300 К и 100 кПа наклон около −4,4 1/нс, то есть τ ≈ 0,23 нс. При 50 кПа наклон около "
                    "−2,2 1/нс и τ ≈ 0,45 нс. Произведение pτ в обоих случаях 22,7 мкПа·с, как в таблицах вязкости: молекул "
                    "вдвое меньше, но каждая летит до удара вдвое дольше.\n\n"
                    "Недостаток энтропии только убывает, это H-теорема. Сначала он 2,76 k на молекулу, вблизи равновесия "
                    "пропорционален δ² и исчезает быстрее самого отклонения.\n\n"
                    "Граница модели: одно τ для всех молекул. У настоящего газа импульс и энергия выравниваются с разной "
                    "скоростью, поэтому для теплопроводности та же τ даёт неверный множитель.",
        axes=(("t", "x"), ("delta", "ln x")),
        parameters=(
            Parameter("gas", "Газ", "", 0, 2, 1, 1, tuple((g[0], i) for i, g in enumerate(GASES))),
            Parameter("p", "Давление p", "кПа", 20, 200, 100, 10),
            Parameter("T", "Температура T", "К", 200, 450, 300, 50),
            Parameter("t", "Момент измерения t", "нс", 0, 1, 0.2, 0.05),
        ),
        model=velocity_relaxation,
        axis_labels=("vₓ, в √(k·300 К/m)", "v_y, в √(k·300 К/m)"),
    ),
    Experiment(
        slug="electro.kirchhoff",
        goal="Проверить правила Кирхгофа на мостовой схеме и измерить неизвестное сопротивление по нулевому току.",
        scene="Источник внизу питает мост между точками A и D. Цветные отрезки — резисторы: голубой R₂ вы меняете, "
              "фиолетовый Rₓ неизвестен. Зелёный круг G — гальванометр между B и C. Жёлтые точки изображают ток: чем "
              "он больше, тем быстрее они бегут. На графике внизу ток гальванометра в зависимости от R₂, белая "
              "вертикаль показывает выбранное R₂.",
        idea="Если через гальванометр ток не идёт, потенциалы B и C равны, и правила Кирхгофа дают R₁/R₂ = R₃/Rₓ. "
             "Значит, для уравновешенного моста R₂ = R₁·Rₓ·(1/R₃). График найденных R₂ от 1/R₃ — прямая через нуль, "
             "её наклон равен R₁·Rₓ. Напряжение источника в формулу не входит, поэтому на точность не влияет.",
        steps=(
            "Выберите «Неизвестный резистор» Образец А, «Напряжение U» 6 В, R₁ = 100 Ом, R₂ = 200 Ом, R₃ = 100 Ом. "
            "Запишите токи и проверьте узлы: I₁ = I₂ + I_G и I₃ + I_G = I₄.",
            "Проверьте контур A–B–C: I₁·R₁ + I_G·100 Ом должно равняться I₃·R₃.",
            "Удалите старые строки журнала. Двигайте «Сопротивление R₂», пока ток I_G не станет равен нулю, и запишите это положение.",
            "Уравновесьте мост при R₃ = 50, 60, 75, 150 и 200 Ом. Записывайте только положения с I_G = 0.",
            "Постройте R₂ от 1/R₃. Разделите наклон на R₁ = 100 Ом и получите Rₓ.",
            "Измените U до 12 В. Сдвинулось ли равновесие? Затем найдите сопротивление образцов Б и В.",
        ),
        columns=(
            Quantity("R1", "R₁", "Ом"), Quantity("R3", "R₃", "Ом"), Quantity("R2", "R₂", "Ом"),
            Quantity("I1", "I₁", "мА"), Quantity("I2", "I₂", "мА"), Quantity("I3", "I₃", "мА"),
            Quantity("I4", "I₄", "мА"), Quantity("IG", "I_G", "мА"),
        ),
        question="Почему равновесие моста не зависит от напряжения источника? Что означает минус у тока I_G?",
        explanation="Для образца А мост уравновешен при R₂ = 300, 250, 200, 150, 100 и 75 Ом, если R₃ = 50, 60, 75, 100, "
                    "150 и 200 Ом. Наклон 15 000 Ом², значит Rₓ = 150 Ом. У образца Б 120 Ом, у образца В 180 Ом.\n\n"
                    "При R₂ = 200 Ом токи равны I₁ = 21,18 мА, I₂ = 19,41 мА, I_G = 1,76 мА: сколько пришло в узел, "
                    "столько и ушло. С ростом U все токи растут в одно и то же число раз, и нуль остаётся нулём.\n\n"
                    "Минус у I_G значит, что ток идёт от C к B, навстречу выбранному направлению. Ошибкой было бы менять "
                    "направление посреди решения. Источник и провода здесь идеальные.",
        axes=(("R3", "1/x"), ("R2", "x")),
        parameters=(
            Parameter("sample", "Неизвестный резистор", "", 0, 2, 0, 1,
                      tuple((s[0], i) for i, s in enumerate(SAMPLES))),
            Parameter("U", "Напряжение U", "В", 2, 12, 6, 1),
            Parameter("R1", "Сопротивление R₁", "Ом", 50, 200, 100, 50),
            Parameter("R2", "Сопротивление R₂", "Ом", 10, 500, 200, 5),
            Parameter("R3", "Сопротивление R₃", "Ом", 50, 300, 100, 5),
        ),
        model=bridge,
        axis_labels=("схема", ""),
    ),
    Experiment(
        slug="electro.media-current",
        goal="Проверить закон электролиза Фарадея и найти постоянную Фарадея по массе осаждённого металла.",
        scene="Два жёлтых электрода стоят в растворе соли. Жёлтые точки — положительные ионы металла, они идут к катоду "
              "справа. Голубые — отрицательные ионы, они идут к аноду слева. Зелёные точки в проводах — электроны. Во "
              "время опыта анод тает, а катод становится толще. Внизу график массы металла, осевшей на катоде; белая "
              "вертикаль показывает текущее время.",
        idea="Каждый ион металла берёт на катоде z электронов, поэтому осаждённая масса пропорциональна прошедшему "
             "заряду: m = kq. На графике m от q получится прямая через нуль. Её наклон — электрохимический эквивалент "
             "k = M/(zF). Зная M и z металла, по наклону находят постоянную Фарадея F.",
        steps=(
            "Выберите «Металл» Медь, «Сила тока I» 1 А, «Время опыта t» 10 мин. Нажмите «Запустить» и найдите, какой "
            "электрод растёт.",
            "Запишите заряд и массу при t = 10, 20, 30, 40, 50 и 60 мин.",
            "Поставьте I = 2 А, t = 15 мин и сделайте запись. Сравните её с записью для 1 А и 30 мин.",
            "Постройте m от q. Наклон — это k в граммах на кулон. Вычислите F = M/(z·k).",
            "Начните новую серию с серебром и повторите измерения. Сравните полученные F.",
        ),
        columns=(
            Quantity("I", "I", "А"), Quantity("t", "t", "мин"), Quantity("q", "q", "Кл"),
            Quantity("m", "m", "г", 0.005),
        ),
        question="Почему при одинаковом заряде серебра выделяется больше, чем меди? Важно ли, большим или малым током "
                 "этот заряд пропустили?",
        explanation="Для меди наклон около 0,000329 г/Кл, для серебра 0,00112 г/Кл. В обоих случаях M/(z·k) ≈ 96 500 Кл/моль. "
                    "Через раствор при 1 А за 30 мин и при 2 А за 15 мин проходит 1800 Кл, и меди оседает одинаково, "
                    "0,593 г: важен только заряд.\n\n"
                    "Серебра за тот же заряд выходит 2,01 г. Его атом тяжелее, и на него нужен один электрон, а не два.\n\n"
                    "Типичная ошибка — забыть перевести минуты в секунды. В настоящей ванне часть тока может уходить на "
                    "выделение водорода, тогда металла получается меньше; здесь этого нет.",
        axes=(("q", "x"), ("m", "x")),
        parameters=(
            Parameter("metal", "Металл", "", 0, 2, 0, 1, tuple((m[0], i) for i, m in enumerate(METALS))),
            Parameter("I", "Сила тока I", "А", 0.2, 3, 1, 0.2),
            Parameter("t", "Время опыта t", "мин", 5, 60, 30, 5),
        ),
        model=electrolysis,
        axis_labels=("ванна, усл. ед.", ""),
    ),
    Experiment(
        slug="electro.dielectrics",
        goal="Выяснить, во сколько раз ослабевает поле внутри диэлектрика и как это зависит от формы тела.",
        scene="Белые линии — линии поля, вдали от тела оно равно E₀ и направлено вправо. Зелёный контур — граница "
              "диэлектрика. Чем светлее фон, тем сильнее поле. Жёлтые кружки на границе — положительные связанные "
              "заряды, голубые — отрицательные, их тем больше, чем сильнее поляризация. Внизу отношение E₀/E для четырёх "
              "форм; белая вертикаль стоит на выбранной ε.",
        idea="Связанные заряды создают внутри тела встречное поле N·P/ε₀, где число N определяется только формой. "
             "Отсюда E₀/E = 1 + N·(ε − 1). Поэтому график E₀/E от ε — прямая, и её наклон сразу даёт N. Формула «поле "
             "делится на ε» верна, только если N = 1.",
        steps=(
            "Выберите «Форма тела» Шар, «Внешнее поле E₀» 100 кВ/м, «Проницаемость ε» 1. Диэлектрика как будто нет, "
            "линии прямые.",
            "Увеличивайте ε и запишите E₀/E при ε = 1, 3, 5, 7, 10, 15 и 20.",
            "Постройте E₀/E от ε. Наклон прямой — число N для шара.",
            "Повторите в новых сериях для пластины, цилиндра и стержня. Расположите формы по убыванию N.",
            "Верните шар, ε = 7. Измените E₀ до 200 кВ/м. Что изменилось вдвое, а что осталось прежним?",
        ),
        columns=(
            Quantity("E0", "E₀", "кВ/м"), Quantity("eps", "ε"), Quantity("E", "E внутри", "кВ/м", 0.005),
            Quantity("ratio", "E₀/E", "", 0.005), Quantity("P", "P", "нКл/м²"),
        ),
        question="Почему стержень, вытянутый вдоль поля, почти не ослабляет его внутри себя? Каким станет поле в шаре, "
                 "если ε очень велико?",
        explanation="Наклоны: пластина 1, цилиндр 0,5, шар 0,333, стержень 0. При ε = 7 поле внутри пластины меньше "
                    "внешнего в 7 раз, внутри цилиндра в 4 раза, внутри шара в 3 раза, а внутри стержня не изменилось.\n\n"
                    "Связанные заряды стержня сидят на его далёких торцах и посередине почти ничего не создают. У пластины "
                    "они рядом и покрывают всю грань. При очень большой ε поле в шаре стремится к нулю, как в проводнике, а "
                    "снаружи у полюсов — к 3E₀. Если удвоить E₀, удвоятся E и P, но не их отношение.\n\n"
                    "Типичная ошибка — делить поле на ε для любого тела. Модель линейная: в сильном поле будет пробой.",
        axes=(("eps", "x"), ("ratio", "x")),
        parameters=(
            Parameter("shape", "Форма тела", "", 0, 3, 2, 1, tuple((b[0], i) for i, b in enumerate(BODIES))),
            Parameter("E0", "Внешнее поле E₀", "кВ/м", 10, 500, 100, 10),
            Parameter("eps", "Проницаемость ε", "", 1, 20, 5, 0.5),
        ),
        model=dielectric_body,
        axis_labels=("x, в радиусах тела", "y"),
    ),
    Experiment(
        slug="electro.maxwell-equations",
        goal="Измерить магнитное поле между обкладками конденсатора, где зарядов нет, и проверить, что ток смещения "
             "равен току в проводе.",
        scene="Провод подходит к двум круглым обкладкам, вид сбоку. Белые точки — заряды в проводе, белые стрелки — "
              "электрическое поле в зазоре. Цвет фона — магнитное поле: жёлтое направлено к вам, синее от вас. Зелёный "
              "овал — круговой контур радиуса r. Внизу амплитуда B на контуре: жёлтая линия для провода, зелёная для "
              "зазора. Белая вертикаль отмечает r.",
        idea="Циркуляция поля по кругу равна 2πrB. Если вихрь создаёт полный ток I, то B = μ₀I/(2πr): график B от 1/r — "
             "прямая, а её наклон пропорционален I. Сняв прямую у провода и в зазоре, вы сравните ток зарядов с током "
             "смещения ε₀·dE/dt, хотя через зазор не проходит ни один заряд.",
        steps=(
            "Поставьте «Место контура» Вокруг провода, «Радиус контура r» 6 см, «Радиус обкладок R» 5 см, «Ток I» 100 мА, "
            "«Частота f» 1 МГц. Запустите и сравните цвет фона у провода и в зазоре.",
            "Запишите B при r = 6, 7, 8, 9, 10 и 12 см и постройте B от 1/r.",
            "Выберите «Между обкладками» и повторите в новой серии. Сравните наклоны. Ток в мА равен наклону, "
            "делённому на 20 (это μ₀/2π в единицах нТл·см/мА).",
            "Оставьте контур в зазоре, запишите B при r = 1, 2, 3, 4 и 5 см. Для этой серии постройте B от r.",
            "Вычислите ток смещения 2πf·ε₀·E₀·πR² по показанию E₀ и сравните его с I.",
        ),
        columns=(
            Quantity("r", "r", "см"), Quantity("a", "R", "см"), Quantity("I", "I", "мА"), Quantity("f", "f", "МГц"),
            Quantity("B", "B", "нТл", 0.01), Quantity("E0", "E₀ в зазоре", "кВ/м"),
        ),
        question="Почему внутри зазора при r < R поле меньше, чем на том же расстоянии от провода? Что стало бы с полем "
                 "в зазоре, если бы конденсатор зарядили и оставили в покое?",
        explanation="При I = 100 мА оба наклона равны 2000 нТл·см, то есть 100 мА: снаружи провод и зазор неразличимы. "
                    "Например, на расстоянии 10 см в обоих случаях 200 нТл.\n\n"
                    "При r < 5 см контур охватывает лишь часть обкладки, и ток через него пропорционален r². Поэтому B "
                    "растёт прямо пропорционально r с наклоном 80 нТл/см. Измеренное E₀ ≈ 229 кВ/м даёт ток смещения те "
                    "же 100 мА.\n\n"
                    "У заряженного и отключённого конденсатора поле E есть, но не меняется, и B = 0. Важна скорость "
                    "изменения E, а не само поле. Модель не учитывает поле, выступающее за край обкладок.",
        axes=(("r", "1/x"), ("B", "x")),
        parameters=(
            Parameter("place", "Место контура", "", 0, 1, 0, 1, (("Вокруг провода", 0), ("Между обкладками", 1))),
            Parameter("r", "Радиус контура r", "см", 1, 12, 6, 0.5),
            Parameter("a", "Радиус обкладок R", "см", 4, 10, 5, 0.5),
            Parameter("I", "Ток I", "мА", 10, 200, 100, 10),
            Parameter("f", "Частота f", "МГц", 1, 10, 1, 1),
        ),
        model=displacement_current,
        axis_labels=("x, см (зазор увеличен)", "y, см"),
    ),
    Experiment(
        slug="electro.poynting",
        goal="Найти, где в кабеле течёт энергия, и проверить, что полный поток вектора Пойнтинга равен мощности UI.",
        scene="Кабель в разрезе вдоль оси: тонкие серые линии — поверхность жилы, толстые — оплётка. Чем светлее "
              "промежуток, тем больше поток энергии. Зелёные точки несут энергию от источника к нагрузке, жёлтые стрелки "
              "— поле E, знаки ⊙ и ⊗ показывают поле H (к вам и от вас). Белый кружок — прибор на расстоянии r от оси. "
              "Внизу график S(r) с отметкой прибора.",
        idea="Между проводниками E = U/(r·ln(b/a)) и H = I/(2πr), поэтому S = E·H убывает как 1/r². График S от 1/r² — "
             "прямая с наклоном UI/(2π·ln(b/a)). Умножив наклон на 2π·ln(b/a), вы сложите поток по всему кольцевому "
             "сечению и сможете сравнить его с мощностью нагрузки.",
        steps=(
            "Поставьте «Напряжение U» 100 В, «Нагрузка R» 50 Ом, «Радиус жилы a» 1 мм, «Радиус оплётки b» 10 мм, "
            "«Расстояние до прибора r» 2 мм. Запустите и проследите за зелёными точками.",
            "Запишите S при r = 2, 2,5, 3, 4, 6 и 9 мм.",
            "Постройте S от 1/r². Наклон получится в ваттах. Умножьте его на 2π·ln(b/a) = 14,47 и сравните с U·I.",
            "Поставьте r = 0,5 мм (внутри жилы), затем r = 12 мм (снаружи). Есть ли там поток?",
            "Переключите «Полярность» на обратную. Что стало с E, H и S?",
            "Меняйте R и посмотрите на v/c, скорость энергии в долях скорости света. При каком R энергия движется быстрее всего?",
        ),
        columns=(
            Quantity("U", "U", "В"), Quantity("I", "I", "А"), Quantity("r", "r", "мм"),
            Quantity("E", "E", "кВ/м"), Quantity("H", "H", "А/м"), Quantity("S", "S", "Вт/мм²", 0.01),
            Quantity("speed", "v/c"),
        ),
        question="Почему при смене полярности энергия не течёт обратно? Что несёт энергию: электроны в меди или поле "
                 "между проводниками?",
        explanation="При U = 100 В и R = 50 Ом ток 2 А. Наклон 13,8 Вт, умножаем на 14,47 и получаем 200 Вт = UI. Внутри "
                    "идеальной жилы E = 0, снаружи оплётки нет ни E, ни H, поэтому поток там нулевой: вся энергия идёт по "
                    "промежутку.\n\n"
                    "При смене полярности меняют знак сразу E и H, а их произведение нет. Скорость энергии наибольшая и "
                    "равна c, когда R близко к волновому сопротивлению кабеля, здесь 138 Ом. При R = 50 Ом она 0,64c.\n\n"
                    "Типичная ошибка — думать, что мощность приносят электроны: они дрейфуют на доли миллиметра в секунду. "
                    "У реальной жилы есть сопротивление, и малая часть потока сворачивает в неё и греет металл.",
        axes=(("r", "1/x²"), ("S", "x")),
        parameters=(
            Parameter("U", "Напряжение U", "В", 10, 500, 100, 10),
            Parameter("R", "Нагрузка R", "Ом", 10, 500, 50, 1),
            Parameter("pole", "Полярность", "", 0, 1, 0, 1, (("Прямая: плюс на жиле", 0), ("Обратная: минус на жиле", 1))),
            Parameter("a", "Радиус жилы a", "мм", 1, 3, 1, 0.5),
            Parameter("b", "Радиус оплётки b", "мм", 5, 14, 10, 1),
            Parameter("r", "Расстояние до прибора r", "мм", 0.5, 15, 4, 0.5),
        ),
        model=coaxial,
        axis_labels=("вдоль кабеля, мм", "y, мм"),
    ),
    Experiment(
        slug="electro.gauge",
        goal="Увидеть эффект Ааронова — Бома, найти по нему отношение h/e и проверить, что сдвиг полос не зависит от "
             "калибровки.",
        scene="Голубые точки — электроны: пучок обходит соленоид сверху и снизу и встречается на экране справа. Жёлтый круг "
              "— соленоид, поле B есть только в нём. Фиолетовые стрелки — векторный потенциал A. Светлые полосы на экране — "
              "места, куда попадает больше электронов, зелёная черта следит за одной полосой. Внизу картина на экране без "
              "поля (серая) и с полем (зелёная); белая вертикаль — новое место средней полосы.",
        idea="Разность фаз двух пучков равна (e/ħ)·Φ, где Φ = B·πR² — поток в соленоиде (1 фВб = 10⁻¹⁵ Вб). Полосы сдвигаются на "
             "N = eΦ/h ширин полосы, поэтому график N от B — прямая с наклоном πR²·e/h. Отсюда находят h/e. Добавка к "
             "потенциалу меняет интегралы вдоль обоих путей одинаково и из разности выпадает.",
        steps=(
            "Поставьте «Поле в соленоиде B» 1 мТл, «Радиус соленоида R» 2 мкм, «Калибровочная добавка» 0. Нажмите "
            "«Запустить» и проследите за зелёной чертой у экрана.",
            "Запишите сдвиг N при B = −1; −0,5; 0; 0,5 и 1 мТл.",
            "Постройте N от B. Вычислите h/e = πR²/наклон, не забыв перевести миллитеслы и микрометры.",
            "Верните B = 1 мТл и меняйте «Калибровочная добавка» от −3 до 3. Сравните интегралы по верхнему и нижнему пути "
            "и их разность N.",
            "При B = 1 мТл запишите N для R = 1; 1,5; 2; 2,5 и 3 мкм и постройте N от R².",
        ),
        columns=(
            Quantity("B", "B", "мТл"), Quantity("R", "R", "мкм"), Quantity("flux", "Φ", "фВб"),
            Quantity("up", "∫A·dl верх, h/e"), Quantity("down", "∫A·dl низ, h/e"),
            Quantity("N", "N, полос"),
        ),
        question="Электроны нигде не встречают магнитного поля. Что же сдвигает полосы и почему нельзя сказать, чему "
                 "«на самом деле» равен потенциал A в точке?",
        explanation="При R = 2 мкм наклон 3,04 полосы на миллитеслу. Отсюда h/e = π·(2·10⁻⁶)²/3040 ≈ 4,14·10⁻¹⁵ Вб: такой "
                    "поток сдвигает картину ровно на одну полосу. От радиуса сдвиг зависит как R², ведь важен поток.\n\n"
                    "С добавкой 1 оба интеграла вырастают на 1, а N остаётся 3,04. Измерить можно только разность, то есть "
                    "циркуляцию A по замкнутому контуру, и она равна Φ. Значение A в точке зависит от выбора калибровки.\n\n"
                    "Типичная ошибка — искать магнитную силу на пути электронов. Её нет: сдвиг полос чисто квантовый. Огибающая "
                    "картины остаётся на месте, как и должно быть без силы. Опыт вычислен по формулам, а не снят на приборе.",
        axes=(("B", "x"), ("N", "x")),
        parameters=(
            Parameter("B", "Поле в соленоиде B", "мТл", -1, 1, 0.5, 0.05),
            Parameter("R", "Радиус соленоида R", "мкм", 1, 3, 2, 0.5),
            Parameter("chi", "Калибровочная добавка", "h/e на путь", -3, 3, 0, 0.5),
        ),
        model=aharonov_bohm,
        axis_labels=("вдоль пучка, усл. ед.", "поперёк, усл. ед."),
    ),
    Experiment(
        slug="electro.covariant",
        goal="Проследить, как электрическое и магнитное поля превращаются друг в друга при смене системы отсчёта, и найти "
             "их инвариант.",
        scene="Две плоскости yz в одном масштабе: слева лаборатория, справа система K′, которая летит перпендикулярно "
              "рисунку. Жёлтая стрелка — электрическое поле E, голубая — магнитное, умноженное на c. Во время анимации "
              "скорость K′ растёт от нуля до заданной, и концы правых стрелок чертят след. Внизу длины обоих векторов в K′ "
              "при разных v/c, белая вертикаль отмечает выбранную скорость.",
        idea="По отдельности E и B зависят от системы отсчёта, но E² − (cB)² одинаково во всех. Значит, если "
             "откладывать (E′)² против (cB′)², точки для разных скоростей лягут на прямую с наклоном 1. Отрезок на "
             "вертикальной оси и есть инвариант: он отвечает на вопрос, какое из полей можно устранить.",
        steps=(
            "Поставьте «Поле E» 0,9 МВ/м, «Поле cB» 1,5 МВ/м, «Угол между E и B» 90°, «Скорость v/c» 0. Запишите значения: "
            "обе картинки совпадают.",
            "Запишите E′ и cB′ при v/c = −0,6; −0,3; 0,3; 0,6; 0,8 и 0,9. Каждый раз запускайте анимацию.",
            "Постройте (E′)² от (cB′)². Найдите наклон и отрезок. Сравните отрезок с 0,9² − 1,5².",
            "Найдите скорость, при которой E′ = 0. Сравните её с отношением E/(cB).",
            "Поставьте E = 1,5 и cB = 0,9 МВ/м. Какое поле исчезает теперь? Затем задайте угол 45° и попробуйте убрать "
            "хотя бы одно из полей.",
        ),
        columns=(
            Quantity("beta", "v/c"), Quantity("E", "E", "МВ/м"), Quantity("cB", "cB", "МВ/м"),
            Quantity("E1", "E′", "МВ/м", 0.002), Quantity("cB1", "cB′", "МВ/м", 0.002),
            Quantity("dot", "E′·cB′", "(МВ/м)²"),
        ),
        question="Можно ли найти систему, где исчезнет магнитное поле, если E < cB? Что будет с полями, если E = cB и угол "
                 "прямой?",
        explanation="Наклон равен 1, отрезок −1,44 (МВ/м)² = 0,81 − 2,25. При v = 0,6c поле E′ исчезает, а cB′ = 1,2 МВ/м: "
                    "это и есть корень из 1,44.\n\n"
                    "Отрицательный инвариант означает, что cB′ больше E′ в любой системе, поэтому магнитное поле убрать "
                    "нельзя. При E = 1,5 и cB = 0,9 всё наоборот: при 0,6c исчезает магнитное. При E = cB и угле 90° поля "
                    "равны во всех системах, как у световой волны: они лишь вместе слабеют или растут.\n\n"
                    "При угле 45° второй инвариант E·cB не равен нулю, и ни одно поле не исчезает. Ошибка — считать магнитное "
                    "поле кажущимся: устранить его удаётся не всегда.",
        axes=(("cB1", "x²"), ("E1", "x²")),
        parameters=(
            Parameter("E", "Поле E", "МВ/м", 0.3, 3, 0.9, 0.1),
            Parameter("cB", "Поле cB", "МВ/м", 0, 3, 1.5, 0.1),
            Parameter("angle", "Угол между E и B", "°", 0, 90, 90, 15),
            Parameter("beta", "Скорость v/c", "", -0.9, 0.9, 0.3, 0.05),
        ),
        model=field_transform,
        axis_labels=("z: E и cB, МВ/м", "y, МВ/м"),
    ),
    Experiment(
        slug="electro.macroscopic-media",
        goal="Измерить проницаемость вещества на разных частотах и найти по ней собственную и плазменную частоты "
             "электронов.",
        scene="Слева из вакуума идёт световая волна (голубая линия), справа она бежит в веществе (жёлтая). Пунктир — "
              "огибающая: слева её волны говорят об отражении, справа спад — о поглощении. Ниже зелёные электроны качаются "
              "около фиолетовых ионов, размах увеличен. Внизу график ε′ (голубой) и ε″ (жёлтый) от энергии кванта ħω, белая "
              "вертикаль отмечает вашу частоту.",
        idea="Для электронов на упругой связи вдали от резонанса 1/(ε′ − 1) = (ω₀² − ω²)/ω_p². На осях ω² и 1/(ε′ − 1) "
             "получится прямая. Модуль наклона равен 1/ω_p², а наклон и отрезок вместе дают ω₀. У металла ω₀ = 0, и "
             "прямая проходит через нуль: так одним графиком различают связанные и свободные электроны.",
        steps=(
            "Настройте стекло: «Собственная частота ħω₀» 12 эВ, «Плазменная частота ħω_p» 13 эВ, «Затухание ħΓ» 0,5 эВ, "
            "«Частота света ħω» 2 эВ. Запустите волну и сравните её длину слева и справа.",
            "Запишите ε′ − 1 при ħω = 2, 3, 4, 5, 6, 7 и 8 эВ.",
            "Постройте 1/(ε′ − 1) от (ħω)². Найдите ħω_p = 1/√|наклон| и ħω₀ = √(отрезок/|наклон|).",
            "Поставьте ħω = 12 эВ. Посмотрите, как быстро гаснет волна: качаются только электроны у самой границы.",
            "Настройте металл: ħω₀ = 0, ħω_p = 6 эВ, ħΓ = 0,1 эВ. Сравните отражение R при ħω = 3 и 8 эВ, затем "
            "повторите график.",
        ),
        columns=(
            Quantity("w", "ħω", "эВ"), Quantity("chi", "ε′ − 1", "", 0.003), Quantity("n", "n"),
            Quantity("kappa", "κ"), Quantity("refl", "R", "%"), Quantity("depth", "глубина поглощения", "нм"),
        ),
        question="Почему металл блестит в видимом свете, но пропускает ультрафиолет? Почему стекло прозрачно, хотя его "
                 "электроны колеблются в поле волны?",
        explanation="Для стекла наклон −0,0059 1/эВ², отрезок 0,852: отсюда ħω_p = 13,0 эВ и ħω₀ = 12,0 эВ. Показатель "
                    "преломления при 2 эВ равен 1,49 и растёт с частотой. На резонансе волна гаснет за несколько нанометров.\n\n"
                    "Для металла прямая идёт через нуль, наклон −0,0278, ħω_p = 6 эВ. При 3 эВ ε′ отрицательна и отражается "
                    "96 % энергии, при 8 эВ только 4 %: электроны уже не успевают за полем.\n\n"
                    "Вдали от резонанса электроны стекла качаются почти в фазе с силой и не забирают энергию. "
                    "Ошибка — брать точки у самого резонанса: там прямую искажает затухание. Один резонанс — упрощение.",
        axes=(("w", "x²"), ("chi", "1/x")),
        parameters=(
            Parameter("w", "Частота света ħω", "эВ", 1, 20, 2, 0.5),
            Parameter("w0", "Собственная частота ħω₀", "эВ", 0, 15, 12, 1),
            Parameter("wp", "Плазменная частота ħω_p", "эВ", 2, 20, 13, 1),
            Parameter("g", "Затухание ħΓ", "эВ", 0.1, 2, 0.5, 0.1),
        ),
        model=oscillator_medium,
        equal_axes=False,
        axis_labels=("x, в длинах волны в вакууме", "E волны / E падающей"),
    ),
)

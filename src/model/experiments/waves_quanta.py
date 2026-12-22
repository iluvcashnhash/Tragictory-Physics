"""Bench experiments for advanced optics, relativity, atoms and quantum liquids."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap,
    Label, Line, Parameter, Quantity, Run, integrate,
)

C = 299792458.0
H = 6.62607015e-34
HBAR = H / (2 * math.pi)
KB = 1.380649e-23
EPS0 = 8.8541878128e-12
GRAVITY = 6.6743e-11
GOLDEN = (math.sqrt(5) - 1) / 2


def ru(value: float, spec: str = ".2f") -> str:
    """A number with a decimal comma and a true minus sign."""
    return f"{value:{spec}}".replace(".", ",").replace("-", "−")


def segment(x0, y0, x1, y1, color=GREY, width=2, dash=False) -> Line:
    return Line(np.array([x0, x1], float), np.array([y0, y1], float), color, width, dash)


def box(x0, y0, x1, y1, color=GREY, width=2) -> Line:
    return Line(np.array([x0, x1, x1, x0, x0], float), np.array([y0, y0, y1, y1, y0], float), color, width)


def ring(x, y, radius, color=GREY, width=2, dash=False) -> Line:
    turn = np.linspace(0, 2 * math.pi, 73)
    return Line(x + radius * np.cos(turn), y + radius * np.sin(turn), color, width, dash)


# --- Ray matrices -----------------------------------------------------------

def lens(focus: float) -> np.ndarray:
    return np.array([[1, 0], [-1 / focus, 1]])


def gap(length: float) -> np.ndarray:
    return np.array([[1, length], [0, 1]])


def thin_lens(x: float, focus: float, half: float, color: str) -> Line:
    """A lens as an arrow: heads point outwards for a converging lens, inwards otherwise."""
    head = -0.3 if focus > 0 else 0.3
    wing = 1.0
    xs = [x - wing, x, x + wing, x, x, x - wing, x, x + wing]
    ys = [half + head, half, half + head, half, -half, -half - head, -half, -half - head]
    return Line(np.array(xs), np.array(ys), color, 3)


def two_lenses(p) -> Run:
    """A parallel beam in a system of two thin lenses. Lengths in centimetres."""
    f1, f2, distance, height = p["F1"], p["F2"], p["L"], p["y"]
    matrix = lens(f2) @ gap(distance) @ lens(f1)
    a, c = float(matrix[0, 0]), float(matrix[1, 0])
    focal = -1 / c if abs(c) > 1e-9 else None
    back = a * focal + 0.0 if focal else None  # no negative zero
    left, right = -30.0, 75.0
    lines = [segment(-200, 0, 300, 0, "#33496f", 1), thin_lens(0, f1, 3.4, BLUE),
             thin_lens(distance, f2, 3.4, VIOLET)]
    bodies, labels = [], [Label("F₁", -2.5 if distance < 4 else 0, 4.2, BLUE),
                          Label("F₂", distance + (2.5 if distance < 4 else 0), 4.2, VIOLET)]
    for y in (height, height / 2, -height / 2, -height):
        middle = (gap(distance) @ lens(f1) @ (y, 0))[0]
        out, angle = matrix @ (y, 0)
        lines.append(Line(np.array([-200, 0, distance, 300.0]),
                          np.array([y, y, middle, out + angle * (300 - distance)]), YELLOW, 2))
    if focal:
        principal, point = distance + back - focal, distance + back
        out = matrix @ (height, 0)
        # Continuations of the incoming and the outgoing ray meet in the principal plane.
        lines.append(segment(0, height, principal, height, GREY, 1.5, True))
        far = min(principal, point) if focal < 0 else principal
        lines.append(segment(distance, out[0], far, out[0] + out[1] * (far - distance), GREY, 1.5, True))
        lines.append(segment(principal, -3, principal, 3, GREEN, 2, True))
        bodies.append(Body(np.array([point]), np.zeros(1), RED, 11))
        if left < principal < right:
            labels.append(Label("H′", principal, -3.7, GREEN))
        if left < point < right:
            labels.append(Label("фокус", point, -0.8, RED))
    gaps = np.linspace(0, 25, 501)
    power = 1 / f1 + 1 / f2 - gaps / (f1 * f2)
    with np.errstate(divide="ignore"):
        focals = np.where(np.abs(power) > 1 / 120, 1 / power, np.nan)
    if focal is None:
        note = ("Система телескопическая: параллельный пучок остался параллельным, C = 0, "
                "фокусного расстояния нет.")
    else:
        note = (f"Матрица: A = {ru(a)}, C = {ru(c, '.4f')} 1/см. "
                + ("Выходящий пучок сходится." if focal > 0 and back > 0 else
                   "Фокус лежит до второй линзы: за ней пучок расходится."))
    return Run(
        STILL, {"theta": 1000 * c * height if focal else 0.0, "F": focal, "s": back},
        lines=lines, bodies=bodies, labels=labels,
        curves=[Curve("F системы, см", focals, GREEN, x=gaps),
                Curve("s′ от второй линзы, см", focals * (1 - gaps / f1), RED, x=gaps)],
        curve_axis="L, см", marker=distance,
        note=note + " Высоты на рисунке увеличены.", view=((left, right), (-4.6, 4.9)),
    )


# --- Laser ------------------------------------------------------------------

UPPER_LIFE = 230.0  # upper level of Nd:YAG, µs
ROUND_TRIP = 0.002  # resonator 30 cm, µs
PUMP_SCALE = 15.0  # threshold pump for unit round-trip loss, W
PUMP_SHARE = 0.5  # part of the pump that reaches the laser transition


def laser_spikes(ratio: float, photon_life: float, time: np.ndarray, substeps: int):
    """Inversion n and photon number s after the pump is switched on.

    Units: threshold inversion, saturating photon number. Each equation is solved
    exactly while the other variable is frozen, which keeps spikes stable.
    """
    h = (time[1] - time[0]) / substeps
    n, log_s = 0.0, math.log(1e-8)
    inversion, photons = np.zeros(len(time)), np.zeros(len(time))
    half = h / 2 / photon_life
    floor, exp = math.log(1e-8), math.exp
    for i in range(1, len(time)):
        light = 0.0
        for _ in range(substeps):
            log_s = max(floor, log_s + (n - 1) * half)
            s = exp(log_s)
            rest = ratio / (1 + s)
            n = rest + (n - rest) * exp(-(1 + s) * h / UPPER_LIFE)
            log_s = max(floor, log_s + (n - 1) * half)
            light += s
        inversion[i], photons[i] = n, light / substeps
    return inversion, photons


def laser(p) -> Run:
    """A four-level continuously pumped laser: threshold, slope and spikes."""
    pump, mirror, loss = p["P"], p["R"], p["loss"] / 100
    transmission = math.log(1 / mirror)
    total = loss + transmission
    threshold = PUMP_SCALE * total
    ratio = pump / threshold
    slope = PUMP_SHARE * transmission / total
    power = max(0.0, slope * (pump - threshold))
    t = np.linspace(0, 600, 601)
    inversion, photons = laser_spikes(ratio, ROUND_TRIP / total, t, 20)
    beam = slope * threshold * photons
    ceiling = 4 * power if power else 1.0
    level = np.clip(beam / (2.5 * PUMP_SHARE * 12), 0, 1) ** 0.5
    rank = np.arange(40)
    ride = (rank * GOLDEN + t[:, None] / 60) % 1  # position along the round trip
    inside_x = np.where(ride < 0.5, 12 + 116 * ride, 128 - 116 * ride)
    inside_y = np.linspace(-1, 1, 40) * 4 * np.where(rank % 2, 1, -1)
    shown = rank < 40 * level[:, None]
    away = (rank * GOLDEN + t[:, None] / 45) % 1
    atoms = np.arange(80)
    atom_x, atom_y = 26 + (atoms % 16) * 2, -5 + (atoms // 16) * 2.5
    order = np.argsort((atoms * GOLDEN) % 1)
    excited = np.empty((len(t), 80), bool)
    excited[:, order] = atoms < 40 * inversion[:, None]
    hidden = -100.0
    lines = [box(24, -7, 58, 7, BLUE, 2), segment(10, -8, 10, 8, WHITE, 6), segment(72, -8, 72, 8, GREY, 4)]
    for x in np.linspace(27, 55, max(0, round(pump))):
        lines.append(Line(np.array([x, x, x - 0.6, x, x + 0.6]), np.array([13, 8, 9.2, 8, 9.2]), BLUE, 1.5))
    return Run(
        t, {"out": power},
        lines=lines,
        clouds=[Cloud(atom_x, atom_y, "#33496f", 7),
                Cloud(np.broadcast_to(atom_x, excited.shape), np.where(excited, atom_y, hidden), YELLOW, 7),
                Cloud(inside_x, np.where(shown, inside_y, hidden), RED, 5),
                Cloud(73 + 37 * away, np.where(shown, inside_y, hidden), RED, 5)],
        labels=[Label("накачка", 41, 14.8, BLUE), Label("R = 1", 10, 10, WHITE),
                Label(f"R = {ru(mirror)}", 72, 10, GREY), Label("луч", 92, 7, RED),
                Label("стержень Nd:YAG", 41, -9.2, BLUE)],
        curves=[Curve("мощность луча, доля установившейся" if power else "мощность луча, Вт",
                      np.minimum(beam, ceiling) / (power or 1), RED),
                Curve("усиление / пороговое", inversion, YELLOW)],
        curve_axis="t после включения накачки, мкс",
        note=("Порог не достигнут: вынужденного излучения нет, атомы лишь слабо светятся во все стороны. "
              if not power else
              "Записывается установившаяся мощность, после затухания пичков. На графике пички выше 4 обрезаны. ")
             + "Зеркала и пятно накачки считаются идеально согласованными.",
        playback=10, view=((4, 112), (-14, 18)),
    )


# --- Second harmonic --------------------------------------------------------

PUMP_WAVE = 1.064e-6
CRYSTAL_D = 2.0e-12  # effective coefficient, m/V
CRYSTAL_N = 1.65


def shg_coupling(intensity: float) -> float:
    """κ of the lesson formula η₀ = κ²L² (1/m); intensity in W/m²."""
    omega = 2 * math.pi * C / PUMP_WAVE
    return omega * CRYSTAL_D * math.sqrt(2 * intensity / (EPS0 * C**3 * CRYSTAL_N**3))


def shg_amplitudes(coupling: float, mismatch: float, z: np.ndarray) -> np.ndarray:
    """Coupled amplitudes along the crystal; |a₁|² + |a₂|² = 1. RK4 with complex numbers."""
    def rate(a1, a2, turn):
        return 1j * coupling * a2 * a1.conjugate() * turn.conjugate(), 1j * coupling * a1 * a1 * turn

    h = float(z[1] - z[0])
    turns = np.exp(1j * mismatch * np.linspace(z[0], z[-1], 2 * len(z) - 1)).tolist()
    a1, a2 = 1 + 0j, 0j
    path = [(a1, a2)]
    for i in range(len(z) - 1):
        start, middle, end = turns[2 * i:2 * i + 3]
        k1, l1 = rate(a1, a2, start)
        k2, l2 = rate(a1 + h / 2 * k1, a2 + h / 2 * l1, middle)
        k3, l3 = rate(a1 + h / 2 * k2, a2 + h / 2 * l2, middle)
        k4, l4 = rate(a1 + h * k3, a2 + h * l3, end)
        a1 += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        a2 += h / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
        path.append((a1, a2))
    return np.array(path)


def second_harmonic(p) -> Run:
    """Infrared light turns into green light inside a crystal of given length."""
    length, mismatch, intensity = p["L"], p["dk"], p["I"]
    z = np.linspace(0, 20, 801)  # mm
    path = np.abs(shg_amplitudes(shg_coupling(intensity * 1e10) / 1000, mismatch, z))
    share = path[:, 1] ** 2
    x = np.linspace(-3, 23, 700)
    inside = np.clip(x, 0, length)
    pump, green = np.interp(inside, z, path[:, 0]), np.interp(inside, z, path[:, 1])
    gain = next((g for g in (1, 2, 5, 10, 20, 50) if green.max() * g > 0.45), 100)
    t = np.linspace(0, 6, 181)[:, None]
    return Run(
        t[:, 0], {"eta": 100 * float(np.interp(length, z, share)),
                  "Lc": math.pi / mismatch if mismatch else None},
        lines=[box(0, -2.4, length, 2.4, BLUE, 2),
               Line(x, 1.2 + pump * np.cos(math.pi * (x - 2 * t)), RED, 2),
               Line(x, -1.2 + gain * green * np.sin(2 * math.pi * (x - 2 * t)), GREEN, 2)],
        labels=[Label("1064 нм", -1.6, 2.7, RED), Label("532 нм", -1.6, -2.7, GREEN),
                Label("кристалл", max(length / 2, 2), 3.0, BLUE),
                Label(f"зелёная волна: размах ×{gain}", 12.5, -2.9, GREEN)],
        curves=[Curve("доля второй гармоники η, %", 100 * share, GREEN, x=z)],
        curve_axis="путь в кристалле z, мм", marker=length,
        note="Длина волн на рисунке условная: в действительности на миллиметре их больше тысячи. "
             + ("Полный синхронизм: вклады всех слоёв складываются в фазе." if not mismatch else
                "Есть расстройка: через каждую длину Lc рост второй гармоники сменяется спадом и наоборот."),
        view=((-3.4, 23), (-3.5, 3.6)),
    )


# --- Minkowski geometry -----------------------------------------------------

def trip(beta: float, duration: float, turning: float, t: np.ndarray) -> np.ndarray:
    """Place of the traveller in the home frame; ``turning`` is the share of time spent on the turn."""
    middle, soft = duration / 2, turning * duration / 2
    away = np.abs(t - middle)
    top = beta * (middle - soft / 2)
    if not soft:
        return beta * (middle - away)
    return np.where(away < soft, top - beta * away**2 / (2 * soft), beta * (middle - away))


def twins(p) -> Run:
    """World lines of twins drawn in an arbitrary inertial frame. Years and light years."""
    beta, frame, turning, duration = p["beta"], p["V"], p["turn"] / 100, 10.0
    g = 1 / math.sqrt(1 - frame**2)
    home_t = np.linspace(0, duration, 4001)
    home_x = trip(beta, duration, turning, home_t)
    x, t = g * (home_x - frame * home_t), g * (home_t - frame * home_x)
    # Proper time is summed in the frame that is drawn, not in the home frame.
    own = np.concatenate([[0], np.cumsum(np.sqrt(np.diff(t) ** 2 - np.diff(x) ** 2))])
    end_x, end_t = float(x[-1]), float(t[-1])
    clock = np.linspace(0, end_t, 301)
    tau = own[-1]
    ticks = np.interp(np.arange(1, math.ceil(tau - 1e-9)), own, home_t)
    tick_x = trip(beta, duration, turning, ticks)
    years = np.arange(1, 10)
    cone, bend = np.array([-20.0, 0, 20]), np.linspace(-17, 17, 201)
    lines = [Line(cone, np.abs(cone), YELLOW, 1.5, True),
             Line(bend, np.sqrt(duration**2 + bend**2), VIOLET, 2),
             segment(0, 0, end_x, end_t, BLUE, 3), Line(x[::20], t[::20], GREEN, 3)]
    clouds = [Cloud(-g * frame * years, g * years, BLUE, 7)]
    if len(ticks):
        clouds.append(Cloud(g * (tick_x - frame * ticks), g * (ticks - frame * tick_x), GREEN, 7))
    return Run(
        clock, {"xB": end_x, "tB": end_t, "tau0": math.sqrt(end_t**2 - end_x**2), "tau": float(tau)},
        lines=lines, clouds=clouds,
        bodies=[Body(end_x / end_t * clock, clock, BLUE, 15), Body(np.interp(clock, t, x), clock, GREEN, 15)],
        labels=[Label("A", 0, -0.9), Label("B", end_x, end_t + 1.2),
                Label("домосед", min(-3.6, end_x / 2 - 3.6) if frame >= 0 else end_x * 0.36 - 2.4, end_t * 0.36, BLUE),
                Label("путешественник", float(np.interp(end_t * .5, t, x)) + 5.2, end_t * 0.5, GREEN),
                Label("s = 10", -13.5 if frame <= 0 else 13.5, 15.2, VIOLET)],
        curves=[Curve("часы домоседа, лет", clock / g, BLUE),
                Curve("часы путешественника, лет", np.interp(clock, t, own), GREEN)],
        curve_axis="t′ в выбранной системе, годы",
        note="Точки на мировых линиях — отметки часов через каждый год. "
             + ("Поворот мгновенный: это предел, при котором ускорение бесконечно."
                if not turning else "Скорость на повороте меняется равномерно по времени домоседа."),
        playback=8, view=((-20, 20), (-1.6, 18.4)),
    )


# --- Equivalence principle --------------------------------------------------

def blend(start: str, end: str, share: float) -> str:
    pairs = zip(bytes.fromhex(start[1:]), bytes.fromhex(end[1:]))
    return "#" + "".join(f"{round(a + (b - a) * share):02x}" for a, b in pairs)


def light_in_cabin(p) -> Run:
    """Light climbs from the floor to the ceiling of a cabin: at rest, accelerated or falling."""
    mode, g, height = p["mode"], p["g"], p["h"]
    felt = 0.0 if mode == 2 else g
    shift = felt * height / C**2
    show = 0.55 * math.sqrt(felt * height / 2500)  # strongly exaggerated for the picture
    t = np.linspace(0, 6, 241)
    wave_t = t[:, None]
    lines = [box(1, 0, 13, 10, WHITE, 3)]
    # In a static field crests are not lost: only the local wavelength grows with height.
    grid = np.linspace(0.3, 9.7, 361)
    phase = 5.0 * (grid - show * grid**2 / 20)
    pieces = 12
    for k in range(pieces):
        part = slice(k * 30, k * 30 + 31)
        lines.append(Line(3.3 + 0.9 * np.sin(phase[part] - 5 * wave_t),
                          np.broadcast_to(grid[part], (len(t), 31)),
                          blend(BLUE, RED, min(1, 1.8 * show * k / (pieces - 1))), 3))
    for y, rate in ((1.6, 1 - show), (8.4, 1.0)):
        lines.append(ring(11, y, 1.1, WHITE, 2))
        angle = math.pi / 2 - 2 * rate * t
        lines.append(Line(np.stack([0 * t + 11, 11 + 0.9 * np.cos(angle)], 1),
                          np.stack([0 * t + y, y + 0.9 * np.sin(angle)], 1), GREEN, 3))
    flash = np.clip((t % 3) / 2.4, 0, 1)
    drop = 2.6 * felt / 25
    beam = np.linspace(0, 1, 40)
    lines.append(Line(1 + 12 * beam, 5.6 - drop * beam**2, YELLOW, 2))
    # The view from outside: a small cabin among the stars or above a planet.
    fall = g / 25 * t**2 / 36
    lines.append(box(18, 3.2, 22, 7.2, WHITE, 3))
    rank = np.arange(26)
    star_x, star_y = 15.4 + 9.2 * ((rank * GOLDEN) % 1), 10.4 * ((rank * 0.7549) % 1)
    drift = 14 * fall if mode == 1 else 0 * t
    if mode != 1:
        star_y = 3.8 + 0.6 * star_y  # above the planet
    stars_y = (star_y - drift[:, None]) % 10.4 - 0.2
    outside = (star_x < 17.7) | (star_x > 22.3)
    clouds = [Cloud(np.broadcast_to(star_x[outside], (len(t), outside.sum())), stars_y[:, outside], GREY, 4)]
    labels = [Label("в кабине", 7, 10.8), Label("снаружи", 20, 10.8), Label("часы", 8.7, 8.4, GREEN),
              Label("часы", 8.7, 1.6, GREEN)]
    if mode == 1:
        flame = 1.4 + 0.5 * np.sin(25 * t)
        lines.append(Line(np.broadcast_to([19.2, 20, 20.8], (len(t), 3)),
                          np.stack([0 * t + 3.1, 3.1 - flame * (0.5 + g / 25), 0 * t + 3.1], 1), YELLOW, 4))
        labels.append(Label("a", 23.2, 6.4, YELLOW))
        lines.append(Line(np.array([22.7, 22.7, 22.4, 22.7, 23.0]), np.array([4.4, 6.9, 6.3, 6.9, 6.3]), YELLOW, 2))
    else:
        level = 0 * t + 3.1 if mode == 0 else 0.3 + 2.4 * fall
        lines.append(Line(np.broadcast_to([15.2, 24.8], (len(t), 2)), np.stack([level, level], 1), GREEN, 5))
        labels.append(Label("планета", 20, 1.4, GREEN) if mode == 0 else Label("свободное падение", 20, 8.2, YELLOW))
    heights = np.linspace(0, 100, 101)
    return Run(
        t, {"shift": shift * 1e15, "v": shift * C * 1e6},
        lines=lines, clouds=clouds, labels=labels,
        bodies=[Body(1 + 12 * flash, 5.6 - drop * flash**2, YELLOW, 11)],
        curves=[Curve("красное смещение −Δν/ν, 10⁻¹⁵", felt * heights / C**2 * 1e15, RED, x=heights)],
        curve_axis="h, м", marker=height,
        note="Растяжение волн, ход часов и изгиб луча на рисунке усилены больше чем в 10¹³ раз. "
             + ("Кабина падает свободно: внутри нет ни тяжести, ни смещения частоты." if mode == 2 else
                "Внутренний вид одинаков для покоя в поле g и для разгона с ускорением a = g."),
        view=((0, 26), (-0.6, 11.6)),
    )


# --- Einstein equations -----------------------------------------------------

def ball_axes(density: float, pressure: float, tide: float, time: np.ndarray) -> np.ndarray:
    """Semi-axes (along, across, their rates) of a small ball of freely falling particles.

    Exact for the uniform medium; ``tide`` = GM/r³ of a distant mass is held constant.
    """
    pull = 4 * math.pi * GRAVITY / 3 * density * (1 + 3 * pressure)

    def rate(s):
        medium = pull * (s[0] * s[1] ** 2) ** -(1 + pressure)
        return np.array([s[2], s[3], (2 * tide - medium) * s[0], (-tide - medium) * s[1]])
    return integrate(rate, np.array([1.0, 1, 0, 0]), time)


def matter_ball(p) -> Run:
    """The geometric meaning of the Einstein equations: matter changes the volume of a ball."""
    density, pressure, tide, moment = p["rho"], p["w"], p["tide"], p["t"]
    t = np.linspace(0, moment, 121)
    along, across = ball_axes(density * 1e9, pressure, tide, t).T[:2]
    loss = 1 - along * across**2
    random = np.random.default_rng(5)
    points = random.normal(size=(320, 3))
    points *= (random.random(320) ** (1 / 3) / np.linalg.norm(points, axis=1))[:, None]
    lines = [ring(0, 0, 1, GREY, 1.5, True)]
    turn = np.linspace(0, 2 * math.pi, 73)
    lines.append(Line(across[:, None] * np.cos(turn), along[:, None] * np.sin(turn), YELLOW, 3))
    clouds = []
    if density and pressure >= 0:
        around = random.uniform(-1, 1, (round(500 * density), 2)) * (4.2, 2.4)
        around = around[np.hypot(*around.T) > 1.05]
        clouds.append(Cloud(across[:, None] * around[:, 0], along[:, None] * around[:, 1], "#4a6596", 4))
    clouds.append(Cloud(across[:, None] * points[:, 0], along[:, None] * points[:, 1], YELLOW, 5))
    labels = [Label("начальная граница", -1.75, 1.12, GREY)]
    if tide:
        labels.append(Label("к далёкой массе ↓", 1.9, -1.25, VIOLET))
    if not density:
        note = "Вещества внутри шара нет. " + ("Меняется форма, а объём — только в порядке t⁴."
                                               if tide else "Пространство-время плоское, ничего не происходит.")
    elif pressure < 0:
        note = "Вакуум с отрицательным давлением не состоит из частиц, поэтому вокруг шара он не нарисован."
    else:
        note = "Синие точки — та же среда вокруг шара, она движется вместе с ним."
    high = max(1.42, 1.08 * float(along.max()))
    return Run(
        t, {"loss": 100 * float(loss[-1]), "shape": float(along[-1] / across[-1])},
        lines=lines, clouds=clouds, labels=labels,
        curves=[Curve("убыль объёма 1 − V/V₀, %", 100 * loss, YELLOW),
                Curve("изменение длины вдоль оси, %", 100 * (along - 1), VIOLET)],
        note=note + " Опыт мысленный: такие плотности бывают в белых карликах.",
        playback=5, view=((-1.83 * high, 1.83 * high), (-high, high)),
    )


# --- Light pressure ---------------------------------------------------------

MIRROR_MASS, THREAD = 1e-5, 0.1  # kg, m


def light_pressure(p) -> Run:
    """A laser beam pushes a light plate that hangs on a thread in vacuum."""
    power, reflect, wave = p["P"], p["rho"], p["wave"]
    force = power * (1 + reflect) / C
    flow = power * wave * 1e-9 / (H * C)
    shift = force / (MIRROR_MASS * 9.81) * THREAD
    t = np.linspace(0, 6, 481)
    swing = 1 - np.exp(-0.9 * t) * np.cos(math.sqrt(9.81 / THREAD) * t)
    place = 1.6 * swing * force / (100 / C)  # drawn deflection, greatly enlarged
    count = max(1, round(flow / 2e18))
    rank = np.arange(count)
    path = (rank * GOLDEN + t[:, None] / 2.4) % 1 * 2
    incoming = path < 1
    span = 10 + place[:, None]
    x = np.where(incoming, -10 + path * span, place[:, None] - (path - 1) * span)
    returns = (rank * GOLDEN**2 + 0.5) % 1 < reflect
    lane = 0.62 * (2 * ((rank * 0.7549) % 1) - 1)
    color = {450: BLUE, 530: GREEN, 650: RED, 1064: VIOLET}[wave]
    plate = np.stack([place, place], 1)
    lines = [segment(-1.6, 3.4, 3, 3.4, GREY, 5), box(-11.6, -1, -10, 1, GREY, 3),
             segment(0, 3.4, 0, -1.6, GREY, 1, True),
             Line(np.stack([0 * t, place], 1), np.broadcast_to([3.4, 1], (len(t), 2)), GREY, 1.5),
             Line(plate, np.broadcast_to([-1.0, 1.0], (len(t), 2)),
                  WHITE if reflect >= 0.5 else "#8d6b4f", 7)]
    return Run(
        t, {"N": flow / 1e18, "F": force * 1e9, "x": shift * 1e6},
        lines=lines,
        clouds=[Cloud(np.where(incoming, x, -50.0), lane + 0 * x, color, 7),
                Cloud(np.where(~incoming & returns, x, -50.0), lane * 0.9 - 0.06 + 0 * x, WHITE, 4)],
        labels=[Label("лазер", -10.8, 1.5, color), Label("пластинка 10 мг", 1.2, -2.1),
                Label("падающие фотоны", -6.4, 1.5, color)]
        + ([Label("отражённые фотоны", -4.6, -1.5, WHITE)] if reflect else []),
        curves=[Curve("отклонение пластинки, мкм", shift * 1e6 * swing, YELLOW)],
        note="Одна точка на рисунке заменяет 2·10¹⁸ фотонов в секунду, отклонение нити сильно увеличено. "
             "Воздух откачан: иначе нагретый газ толкал бы пластинку сильнее света.",
        view=((-12, 3.2), (-2.9, 3.8)),
    )


# --- Moseley law ------------------------------------------------------------

# Measured X-ray energies, keV: name, Kα₁, Kβ₁, K absorption edge, electrons in shells.
ANODES = {
    13: ("Алюминий", 1.4867, 1.5574, 1.5596, (2, 8, 3)),
    20: ("Кальций", 3.6917, 4.0127, 4.0381, (2, 8, 8, 2)),
    24: ("Хром", 5.4147, 5.9467, 5.9892, (2, 8, 13, 1)),
    26: ("Железо", 6.4038, 7.0580, 7.1120, (2, 8, 14, 2)),
    27: ("Кобальт", 6.9303, 7.6494, 7.7089, (2, 8, 15, 2)),
    28: ("Никель", 7.4782, 8.2647, 8.3328, (2, 8, 16, 2)),
    29: ("Медь", 8.0478, 8.9053, 8.9789, (2, 8, 18, 1)),
    42: ("Молибден", 17.4793, 19.6083, 19.9995, (2, 8, 18, 13, 1)),
    47: ("Серебро", 22.1629, 24.9424, 25.5140, (2, 8, 18, 18, 1)),
}


def x_ray_tube(p) -> Run:
    """Characteristic lines of the anode over bremsstrahlung."""
    z, voltage = int(p["Z"]), p["U"]
    name, alpha, beta, edge, shells = ANODES[z]
    works = voltage > edge
    t = np.linspace(0, 6, 361)
    radii = (1.0, 1.9, 2.8, 3.5, 4.1)
    lines = [ring(0, 0, r, "#33496f", 1.5) for r in radii[:len(shells)]]
    clouds = []
    for number, (count, radius) in enumerate(zip(shells, radii)):
        first = {0: 1, 1: 1}.get(number, 0) if works else 0  # electrons drawn as separate bodies
        angle = 2 * math.pi * np.arange(first, count) / count + math.pi
        if number == 1:
            angle -= math.pi  # the falling electron starts on the right
        clouds.append(Cloud(radius * np.cos(angle), radius * np.sin(angle), BLUE, 8))
    hit, fall, emit = 2.0, 3.2, 3.8
    before = np.clip(t / hit, 0, 1)
    after = np.clip(t - hit, 0, None)
    if works:
        bodies = [Body(-9 + 8 * before + 2.6 * after, 0.3 * before + 2.4 * after, RED, 11, True),
                  Body(-1 + 2.2 * after, -2.6 * after, BLUE, 8)]
        slide = np.clip((t - fall) / (emit - fall), 0, 1)
        bodies.append(Body(1.9 - 2.9 * slide, 0 * t, YELLOW, 11))
        s = np.linspace(-1.5, 1.5, 121)
        centre = np.where(t > emit, 5.5 * (t - emit), -60)[:, None]
        ripple = 4 + 9 * math.sqrt(alpha / 22)
        lines.append(Line(centre + s, 0.55 * np.exp(-2 * s**2) * np.cos(ripple * s) + 0 * centre, YELLOW, 3))
    else:
        bodies = [Body(-9 + 8 * before - 1.5 * after, 1.15 * before + 2.6 * after, RED, 11, True)]
    energy = np.linspace(0.4, max(voltage, 2.2), 2500)
    tail = np.clip(voltage / energy - 1, 0, None) * np.exp(-(1.6 / energy) ** 3)
    spectrum = tail / max(tail.max(), 1e-9)
    if works:
        width = 0.004 * energy[-1]
        strength = 5 * (1 - math.exp(1 - voltage / edge)) + 0.5
        for line, share in ((alpha, 1), (beta, 0.17)):
            spectrum += strength * share * np.exp(-((energy - line) / width) ** 2 / 2)
    return Run(
        t, {"E": alpha if works else None, "Eb": beta if works else None,
            "wave": 1239.84198 / alpha if works else None},
        lines=lines, clouds=clouds,
        bodies=bodies + [Body(0 * t, 0 * t, YELLOW, 16)],
        labels=[Label(f"электрон {ru(voltage, '.0f')} кэВ", -7.4, -0.9, RED),
                Label(f"{name}, Z = {z}", -7.2, 3.6),
                Label("квант Kα" if works else "линий K нет", 7.4, 1.5, YELLOW)],
        curves=[Curve("интенсивность излучения, усл. ед.", spectrum, YELLOW, x=energy)],
        curve_axis="энергия кванта, кэВ",
        note=(f"Для выбивания 1s-электрона нужно {ru(edge)} кэВ. " if works else
              f"Напряжения мало: 1s-электрон связан с энергией {ru(edge)} кэВ, увеличьте U. ")
             + "Энергии линий — табличные данные измерений, форма спектра рассчитана приближённо, "
             "схема слоёв условная.",
        playback=7, view=((-9.6, 9.6), (-4.4, 4.6)),
    )


# --- Stern–Gerlach ----------------------------------------------------------

def spin_analysers(p) -> Run:
    """Spin-½ atoms in two or three successive Stern–Gerlach magnets."""
    angle, count, third = p["alpha"], int(p["N"]), bool(p["third"])
    up = math.cos(math.radians(angle) / 2) ** 2
    random = np.random.default_rng([int(angle), count, int(third)])
    passed = int(random.binomial(count, up))
    turned = int(random.binomial(passed, 1 - up)) if third and passed else 0
    shown = 150
    rank = np.arange(shown)
    luck = np.stack([(rank * q + 0.5) % 1 for q in (0.618034, 0.754878, 0.569840)])
    first, second, last = luck[0] < 0.5, luck[1] < up, luck[2] < up
    end = 33.0 if third else 24.0
    t = np.linspace(0, 6, 301)
    travel = 14 * t[:, None] - 1 - rank * (84 - end - 4) / shown
    x = np.clip(travel, 1, end)
    stop = np.where(first, end, 11.0)
    if third:
        stop = np.where(first & ~second, 22.0, stop)
    x = np.minimum(x, stop)

    def deflect(start, plus):
        return 1.6 * np.clip((x - start) / 6, 0, 1) ** 1.3 * np.where(plus, 1, -1)
    y = deflect(4, first) + np.where(first, deflect(14, second), 0)
    if third:
        y += np.where(first & second, deflect(24.5, last), 0)
    hidden = travel < 1
    y = np.where(hidden, -50.0, y + 0.18 * (2 * ((rank * 0.8191) % 1) - 1))
    lines, labels = [], [Label("печь", 1.4, -1.5, GREY)]
    lines.append(box(0, -0.8, 1.4, 0.8, GREY, 3))
    turn = math.radians(angle)
    magnets = [(4, 0, 0.0, "1: ось z"), (14, 1.6, turn, f"2: поворот {ru(angle, '.0f')}°")]
    if third:
        magnets.append((24.5, 3.2, 0.0, "3: ось z"))
    for start, level, tilt, text in magnets:
        lines += [box(start, level + 1.25, start + 4, level + 2.0, BLUE, 2),
                  box(start, level - 2.0, start + 4, level - 1.25, BLUE, 2)]
        cx, cy, dx, dy = start + 2, level + 4.0, math.sin(tilt), math.cos(tilt)
        tip = np.array([cx + dx, cy + dy])
        lines += [ring(cx, cy, 1.25, "#33496f", 1.5),
                  Line(np.array([cx - dx, tip[0], tip[0] - 0.5 * dx - 0.3 * dy, tip[0], tip[0] - 0.5 * dx + 0.3 * dy]),
                       np.array([cy - dy, tip[1], tip[1] - 0.5 * dy + 0.3 * dx, tip[1], tip[1] - 0.5 * dy - 0.3 * dx]),
                       GREEN, 3)]
        labels.append(Label(text, cx, level + 6.0, GREEN))
    lines.append(segment(11, -2.4, 11, -0.6, RED, 5))
    top = 3.2 if third else 1.6
    if third:
        lines.append(segment(22, -0.8, 22, 1.0, RED, 5))
    lines.append(segment(end + 0.3, top - 2.6, end + 0.3, top + 2.6, WHITE, 5))
    labels += [Label("«+»", end + 1.6, top + 1.6, YELLOW), Label("«−»", end + 1.6, top - 1.6, YELLOW),
               Label("заслонка", 11, -3.2, RED)]
    angles = np.linspace(0, 180, 181)
    return Run(
        t, {"beta": 90 - angle, "w": passed / count, "w3": turned / passed if third and passed else None},
        lines=lines, clouds=[Cloud(x, y, YELLOW, 5)], labels=labels,
        curves=[Curve("квантовая вероятность «+» на приборе 2", np.cos(np.radians(angles) / 2) ** 2, BLUE, x=angles),
                Curve("измеренная доля", np.array([passed / count]), YELLOW, x=np.array([float(angle)]), points=True)],
        curve_axis="угол α, °", marker=angle,
        note="Счёт атомов смоделирован случайными числами: доля колеблется примерно на 0,5/√N. "
             "Расщепление во всех приборах нарисовано в плоскости экрана, настоящие оси показаны стрелками."
             + (" До прибора 3 не дошёл ни один атом." if third and not passed else ""),
        playback=8, view=((-1, 36.5) if third else (-1, 27.5), (-4.2, 10.4)),
    )


# --- Bose condensate --------------------------------------------------------

RUBIDIUM = 1.44316e-25
ZETA3 = 1.2020569
CROSS_SECTION = 3 * 780.24e-9**2 / (2 * math.pi)  # resonant absorption, m²


def polylog(order: float, z, terms: int = 400):
    s = np.arange(1, terms + 1)
    return (np.asarray(z, float)[..., None] ** s / s**order).sum(-1)


def condensation_temperature(count: float, frequency: float) -> float:
    """T₀ of an ideal gas in a harmonic trap, K."""
    return HBAR * 2 * math.pi * frequency / KB * (count / ZETA3) ** (1 / 3)


def fugacity(ratio: float) -> float:
    """Solve g₃(z) = ζ(3)·(T₀/T)³ above the transition."""
    if ratio <= 1:
        return 1.0
    low, high, target = 0.0, 1.0, ZETA3 / ratio**3
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if polylog(3, middle, 80) < target else (low, middle)
    return (low + high) / 2


def condensate(p) -> Run:
    """Absorption pictures of a rubidium cloud released from a trap."""
    count, frequency, temperature = p["N"] * 1000, p["f"], p["T"] * 1e-9
    omega = 2 * math.pi * frequency
    ratio = temperature / condensation_temperature(count, frequency)
    share = max(0.0, 1 - ratio**3)
    z = fugacity(ratio)
    t = np.linspace(0, 0.02, 41)
    thermal = np.sqrt(KB * temperature / RUBIDIUM * (omega**-2 + t**2)) * 1e6  # µm
    ground = np.sqrt(HBAR / (2 * RUBIDIUM * omega) * (1 + (omega * t) ** 2)) * 1e6
    u = np.linspace(0, 6, 241)  # radius in thermal widths
    shape = polylog(2, z * np.exp(-(u**2) / 2), 150) / polylog(3, z)
    scale = CROSS_SECTION * 1e12 * count / (2 * math.pi)

    def depth(radius, i):
        warm = (1 - share) * scale / thermal[i] ** 2 * np.interp(radius / thermal[i], u, shape, right=0)
        return warm, share * scale / ground[i] ** 2 * np.exp(-(radius**2) / (2 * ground[i] ** 2))

    x, y = np.arange(-248.75, 250, 2.5), np.arange(-123.75, 125, 2.5)
    radius = np.hypot(x, y[:, None])
    frames = np.stack([1 - np.exp(-sum(depth(radius, i))) for i in range(len(t))])
    line = np.linspace(-250, 250, 1001)
    warm, cold = depth(np.abs(line), -1)
    return Run(
        t * 1000, {"share": share},
        heatmaps=[Heatmap(frames, (-250, 250), (-125, 125), (0, 1))],
        labels=[Label("тень облака в лазерном луче", 0, 112)],
        curves=[Curve("поглощённая доля света через 20 мс", 1 - np.exp(-warm - cold), YELLOW, x=line),
                Curve("вклад теплового облака", 1 - np.exp(-warm), RED, x=line)],
        curve_axis="x, мкм",
        note=("Конденсата нет: все атомы в тепловом облаке, увеличьте число атомов или охладите газ. "
              if not share else "Узкий пик в середине — конденсат, широкое облако — возбуждённые атомы. ")
             + "Модель идеального газа: отталкивание атомов в опыте расширяет пик и снижает T₀ на несколько процентов.",
        playback=5, view=((-250, 250), (-125, 125)),
    )


EXPERIMENTS = (
    Experiment(
        "optics.geometric-matrix",
        "Собрать телеобъектив из двух линз и проверить, как его фокусное расстояние зависит от промежутка L.",
        ("Установите F₁ = 20 см, F₂ = −8 см, «Расстояние между линзами» 15 см и «Высота луча» 2 см.",
         "Убедитесь, что F = −y/θ: разделите высоту 2 см на угол θ, переведённый в радианы. Сравните F и s′.",
         "Запишите в журнал результаты для расстояний 14, 15, 16, 18 и 20 см, не меняя линз.",
         "Постройте график 1/F от L. Сравните наклон с −1/(F₁F₂), а отрезок на вертикальной оси — с 1/F₁ + 1/F₂.",
         "Поставьте L = 12 см и посмотрите, что стало с выходящим пучком.",
         "Поставьте F₂ = +10 см и L = 5 см. Найдите на рисунке главную плоскость H′ и сравните её место с телеобъективом."),
        (Quantity("L", "L", "см"), Quantity("y", "y", "см"), Quantity("theta", "θ", "мрад", 0.003),
         Quantity("F", "F", "см", 0.003), Quantity("s", "s′", "см", 0.003)),
        "Почему при L = 12 см фокусного расстояния нет? Чему равно полное F, если от последней линзы до фокуса 13,3 см?",
        (("L", "x"), ("F", "1/x")),
        (Parameter("F1", "Первая линза F₁", "см", 10, 30, 20, 1),
         Parameter("F2", "Вторая линза F₂", "см", -12, 25, -8, 1, (
             ("Рассеивающая, −8 см", -8), ("Рассеивающая, −12 см", -12),
             ("Собирающая, +10 см", 10), ("Собирающая, +25 см", 25))),
         Parameter("L", "Расстояние между линзами", "см", 0, 20, 15, 1),
         Parameter("y", "Высота луча", "см", 0.5, 3, 2, 0.5)),
        two_lenses, equal_axes=False, axis_labels=("вдоль оси, см", "высота, см"),
        scene="Синяя линза F₁ и фиолетовая F₂ стоят на оптической оси. Стрелки наружу обозначают собирающую линзу, "
              "внутрь — рассеивающую. Жёлтые линии — параллельный пучок слева и его ход после линз. Красная точка — "
              "фокус. Серый пунктир продолжает входящий и выходящий лучи до встречи в главной плоскости H′ (зелёная). "
              "Внизу F системы и расстояние s′ в зависимости от L, белая черта отмечает выбранное L.",
        idea="Матрица системы — произведение трёх матриц: линзы, промежутка, линзы. Её элемент C даёт оптическую силу "
             "1/F = 1/F₁ + 1/F₂ − L/(F₁F₂). Поэтому 1/F зависит от L линейно, а само F — нет. Наклон прямой равен "
             "−1/(F₁F₂), отрезок при L = 0 — сила линз, прижатых друг к другу. Так по одной прямой проверяется всё "
             "матричное произведение.",
        explanation="Для F₁ = 20 см и F₂ = −8 см наклон равен 0,00625 1/см², отрезок −0,075 1/см. При L = 15 см "
                    "F = 53,3 см, хотя от последней линзы до фокуса только s′ = 13,3 см: поэтому телеобъектив короче "
                    "своего фокусного расстояния.\n\nПри L = 12 см = F₁ + F₂ фокусы линз совпадают, C = 0, и пучок "
                    "выходит параллельным: получилась зрительная труба Галилея, фокусного расстояния у неё нет. "
                    "Частая ошибка — отсчитывать F от последней линзы, а не от плоскости H′. Модель параксиальная: "
                    "аберраций и дифракции в ней нет.",
    ),
    Experiment(
        "optics.lasers",
        "Найти порог генерации лазера и долю накачки, которая сверх порога превращается в луч.",
        ("Установите «Отражение выходного зеркала R» 0,94, «Потери за обход» 4 % и «Мощность накачки» 1 Вт. "
         "Нажмите «Запустить»: луча нет.",
         "Поставьте накачку 6 Вт и запустите снова. Посмотрите на графике на задержку и пички, затем на ровный участок.",
         "Запишите мощность луча при накачке 3, 5, 7, 9 и 12 Вт.",
         "Постройте график мощности луча от накачки. Найдите наклон и точку пересечения с горизонтальной осью — порог.",
         "Поставьте R = 0,80 и повторите для накачки 5, 7, 9 и 12 Вт. Как изменились порог и наклон?",
         "При накачке 10 Вт переберите R от 0,80 до 0,98 и найдите зеркало, с которым луч мощнее всего."),
        (Quantity("P", "P накачки", "Вт"), Quantity("R", "R"), Quantity("loss", "потери", "%"),
         Quantity("out", "P луча", "Вт", 0.005)),
        "Почему слишком хорошее выходное зеркало снижает порог, но не даёт самой большой мощности луча?",
        (("P", "x"), ("out", "x")),
        (Parameter("P", "Мощность накачки", "Вт", 0, 12, 6, 0.5),
         Parameter("R", "Отражение выходного зеркала R", "", 0.8, 0.98, 0.94, 0.02),
         Parameter("loss", "Потери за обход", "%", 2, 10, 4, 1)),
        laser, equal_axes=False, axis_labels=("", ""),
        scene="Синий прямоугольник — стержень Nd:YAG. Тёмные точки — атомы в основном состоянии, жёлтые — "
              "возбуждённые накачкой (синие стрелки, одна на 1 Вт). Слева глухое зеркало, справа полупрозрачное. "
              "Красные точки — свет: между зеркалами и в выходящем луче. На графике красная кривая — мощность луча, "
              "жёлтая — усиление в долях порогового, белая черта — текущий момент.",
        idea="Генерация начинается, когда усиление за обход покрывает потери и утечку через зеркало. Выше порога "
             "усиление уже не растёт, и каждый лишний ватт накачки даёт вынужденное излучение. Поэтому мощность луча "
             "растёт по прямой, которая начинается не в нуле, а в точке порога. Наклон прямой показывает, какая доля "
             "добавленной накачки уходит в луч.",
        explanation="При R = 0,94 и потерях 4 % порог равен 1,53 Вт, наклон 0,304. При R = 0,80 порог 3,95 Вт, "
                    "наклон 0,424. Точки ниже порога в прямую не включайте: там мощность просто равна нулю.\n\n"
                    "Хорошее зеркало мало выпускает свет, и он теряется внутри. Плохое зеркало поднимает порог. "
                    "При 10 Вт лучшее R около 0,88: луч 2,85 Вт. Пички возникают потому, что инверсия успевает "
                    "превысить порог, прежде чем свет разрастётся. На установившемся участке жёлтая кривая равна 1. "
                    "Модель балансовая: фазу света и нагрев стержня она не описывает.",
    ),
    Experiment(
        "optics.nonlinear-optics",
        "Выяснить, как мощность второй гармоники зависит от длины кристалла и от фазового синхронизма.",
        ("Установите «Интенсивность накачки» 2 МВт/см², «Расстройка Δk» 0 и «Длина кристалла» 10 мм. Нажмите «Запустить».",
         "Запишите η для длины 2, 4, 6, 8 и 10 мм.",
         "Постройте график η от L². Найдите наклон прямой, проходящей через нуль.",
         "Поставьте Δk = 1 1/мм. Меняйте длину шагами по 0,5 мм и найдите наибольшую η и длину, при которой она снова падает почти до нуля.",
         "Сравните эти длины с Lc и 2Lc из показаний.",
         "Верните Δk = 0, L = 10 мм и увеличьте интенсивность до 10, 50, 200 МВт/см². Растёт ли η пропорционально ей?"),
        (Quantity("L", "L", "мм"), Quantity("dk", "Δk", "1/мм"), Quantity("I", "I", "МВт/см²"),
         Quantity("eta", "η", "%", 0.01), Quantity("Lc", "Lc", "мм")),
        "Почему без синхронизма удлинять кристалл бесполезно? Почему η не может превысить 100 %?",
        (("L", "x²"), ("eta", "x")),
        (Parameter("L", "Длина кристалла", "мм", 0.5, 20, 10, 0.5),
         Parameter("dk", "Расстройка Δk", "1/мм", 0, 3, 0, 0.1),
         Parameter("I", "Интенсивность накачки", "МВт/см²", 1, 200, 2, 1)),
        second_harmonic, equal_axes=False, axis_labels=("z, мм", ""),
        scene="В синий прямоугольник — кристалл — слева входит инфракрасная волна (красная линия вверху). Внизу зелёная "
              "линия — вторая гармоника, рождающаяся в кристалле. Её размах увеличен в указанное на рисунке число раз. "
              "На нижнем графике — доля энергии η, перешедшая в зелёный свет, вдоль пути z. Белая черта стоит на "
              "выходе из кристалла.",
        idea="Каждый слой кристалла излучает зелёный свет. При Δk = 0 амплитуды всех слоёв складываются в фазе, "
             "поэтому амплитуда растёт как L, а доля энергии η — как L². На графике η от L² получается прямая, её "
             "наклон пропорционален интенсивности и d². При Δk ≠ 0 вклады слоёв расходятся по фазе, и через Lc = π/Δk "
             "рост сменяется спадом.",
        explanation="При 2 МВт/см² наклон около 0,045 % на мм²; при 10 мм η = 4,5 %. Небольшое отставание от закона "
                    "L² — начало истощения накачки. При Δk = 1 1/мм наибольшая η всего 0,19 % достигается у "
                    "Lc = 3,1 мм, а у 2Lc = 6,3 мм она падает до нуля.\n\nДлинный кристалл без синхронизма "
                    "возвращает энергию накачке. При сильной накачке η = th²(√η₀), где η₀ — значение по закону L²: 20, 63 и 95 % для 10, 50 и "
                    "200 МВт/см². Больше 100 % быть не может, потому что зелёный свет берёт энергию у инфракрасного. "
                    "Частая ошибка — применять закон L² при заметном истощении. Поглощение и расходимость пучка не учтены.",
    ),
    Experiment(
        "relativity.minkowski",
        "Проверить, что интервал и собственное время вдоль мировой линии одинаковы во всех инерциальных системах.",
        ("Установите «Скорость путешественника» 0,6, «Скорость системы V/c» 0 и «Доля времени на поворот» 0 %. Нажмите «Запустить».",
         "Запишите x′, t′ события B и показания часов для V/c = −0,8; −0,6; −0,3; 0.",
         "Постройте график t′² от x′². Найдите наклон и отрезок на вертикальной оси.",
         "Сравните в журнале показания часов домоседа и путешественника для разных V/c.",
         "Верните V/c = 0 и запишите τ для скоростей путешественника 0,3; 0,6; 0,8. Сравните с 10·√(1 − β²).",
         "При скорости 0,8 сделайте поворот плавным: 50 и 100 %. Как изменилось τ?"),
        (Quantity("beta", "β"), Quantity("V", "V/c"), Quantity("xB", "x′", "св. лет", 0.003),
         Quantity("tB", "t′", "лет", 0.003), Quantity("tau0", "τ домоседа", "лет"),
         Quantity("tau", "τ путешественника", "лет")),
        "Почему ломаная мировая линия на рисунке длиннее прямой, а времени вдоль неё прошло меньше?",
        (("xB", "x²"), ("tB", "x²")),
        (Parameter("beta", "Скорость путешественника", "", 0.1, 0.9, 0.6, 0.1),
         Parameter("V", "Скорость системы V/c", "", -0.8, 0.8, -0.3, 0.1),
         Parameter("turn", "Доля времени на поворот", "%", 0, 100, 0, 10)),
        twins, axis_labels=("x′, св. лет", "t′, годы"),
        scene="Диаграмма пространства-времени: время идёт вверх. Синяя прямая — мировая линия домоседа, зелёная — "
              "путешественника, они расстаются в событии A и встречаются в B. Точки на линиях — отметки часов через "
              "год. Жёлтый пунктир — световой конус A. Фиолетовая гипербола — все события, до которых от A интервал "
              "равен 10 годам. На графике — показания обоих часов.",
        idea="Разные системы отсчёта дают событию B разные координаты, но интервал t′² − x′² один и тот же (c = 1). "
             "Значит, t′² = s² + x′²: на графике прямая с наклоном 1 и отрезком s² = 100. Собственное время — это "
             "длина мировой линии в геометрии Минковского. Сумма √(Δt′² − Δx′²) по кусочкам считается в нарисованной "
             "системе и всё равно не зависит от V.",
        explanation="Наклон равен 1, отрезок 100 лет², s = 10 лет. При V/c = −0,8 событие B имеет x′ = 13,3 и "
                    "t′ = 16,7: точка сдвинулась по гиперболе. Часы путешественника при β = 0,6 показывают 8 лет в любой "
                    "системе, при β = 0,8 — 6 лет.\n\nВ геометрии Минковского квадрат расстояния вычитается, поэтому "
                    "ломаная короче прямой, хотя на бумаге она длиннее. Плавный поворот на всём пути увеличивает 6 лет "
                    "до 8,8: средняя скорость меньше. Близнецы неравноправны, потому что поворачивал только один. "
                    "Тяготение не учитывается.",
    ),
    Experiment(
        "relativity.equivalence",
        "Измерить красное смещение света, поднявшегося на высоту h, и сравнить покой в поле тяжести с разгоном кабины.",
        ("Выберите кабину «Стоит на планете», установите g = 9,8 м/с² и высоту 22,5 м, как в опыте Паунда и Ребки. Нажмите «Запустить».",
         "Запишите смещение для высот 10; 22,5; 50; 75 и 100 м.",
         "Постройте график смещения от h. Умножьте наклон (не забыв множитель 10⁻¹⁵) на c² и найдите g.",
         "Выберите «Разгоняется в космосе» и повторите запись для 22,5 и 100 м. Отличается ли вид внутри кабины?",
         "Выберите «Свободно падает» и посмотрите на волны, часы и луч."),
        (Quantity("mode", "кабина", named=True), Quantity("g", "g", "м/с²"), Quantity("h", "h", "м"),
         Quantity("shift", "−Δν/ν", "10⁻¹⁵", 0.01), Quantity("v", "v приёмника", "мкм/с", 0.01)),
        "Можно ли по опытам внутри небольшой кабины узнать, стоит она на планете или разгоняется?",
        (("h", "x"), ("shift", "x")),
        (Parameter("mode", "Кабина", "", 0, 2, 0, 1, (
            ("Стоит на планете", 0), ("Разгоняется в космосе", 1), ("Свободно падает", 2))),
         Parameter("g", "Ускорение g", "м/с²", 1, 25, 9.8, 0.2),
         Parameter("h", "Высота кабины h", "м", 2.5, 100, 22.5, 2.5)),
        light_in_cabin, axis_labels=("", ""),
        scene="Слева кабина изнутри. Волна света поднимается от пола к потолку, её цвет и длина меняются от синего к "
              "красному. Жёлтый шарик — вспышка, летящая поперёк кабины. Зелёные стрелки — двое одинаковых часов, у "
              "пола и у потолка. Справа та же кабина снаружи: на планете, с двигателем среди звёзд или в падении. "
              "Внизу смещение в зависимости от высоты, белая черта отмечает h.",
        idea="Пока свет летит вверх время h/c, потолок разгоняющейся кабины набирает скорость gh/c и видит красное "
             "смещение Δν/ν = −gh/c². По принципу эквивалентности то же должно быть в поле тяжести. Смещение "
             "пропорционально h, поэтому точки ложатся на прямую через нуль, а наклон равен g/c². Столбец v — "
             "скорость, с которой надо двигать приёмник вниз, чтобы вернуть частоту.",
        explanation="Для g = 9,8 м/с² наклон 0,109·10⁻¹⁵ на метр. Умножив на c² = 8,99·10¹⁶ м²/с², получите 9,8 м/с². "
                    "На 22,5 м смещение 2,45·10⁻¹⁵, его гасит движение приёмника со скоростью 0,74 мкм/с. Паунд и Ребка "
                    "в 1960 году нашли такой сдвиг с точностью около 10 %, модель даёт разброс 1 %.\n\nРазгоняющаяся "
                    "кабина даёт те же числа, а в падающей смещения нет. Значит, изнутри малой кабины эти случаи не "
                    "различить. Гребни волн в пути не теряются, поэтому вывод один: часы внизу идут медленнее. Ошибка — "
                    "переносить опыт на большую область: там поле неоднородно и его выдают приливы.",
    ),
    Experiment(
        "relativity.einstein-equations",
        "Проверить геометрический смысл уравнений Эйнштейна: вещество и давление сжимают шар падающих частиц.",
        ("Установите среду «Пыль, p = 0», плотность 1·10⁹ кг/м³, «Приливное поле» 0 и время 0,3 с. Нажмите «Запустить».",
         "Запишите убыль объёма для времени 0,1; 0,15; 0,2; 0,25 и 0,3 с.",
         "Постройте график убыли объёма от t² и найдите наклон.",
         "Повторите для среды «Излучение, p = ε/3» и сравните наклоны при одной и той же плотности.",
         "Выберите «Вакуум, p = −ε». Что происходит с шаром?",
         "Поставьте плотность 0 и приливное поле 1 1/с². Сравните форму шара и его объём при t = 0,3 с."),
        (Quantity("rho", "ρ", "10⁹ кг/м³"), Quantity("w", "p/ε"), Quantity("tide", "GM/r³", "1/с²"),
         Quantity("t", "t", "с"), Quantity("loss", "1 − V/V₀", "%", 0.003),
         Quantity("shape", "длина/ширина", "", 0.002)),
        "Почему излучение сжимает шар вдвое сильнее пыли той же плотности? Почему приливы не меняют объём?",
        (("t", "x²"), ("loss", "x")),
        (Parameter("w", "Среда", "", -1, 1, 0, 0.1, (
            ("Пыль, p = 0", 0), ("Излучение, p = ε/3", 1 / 3), ("Вакуум, p = −ε", -1))),
         Parameter("rho", "Плотность ε/c²", "10⁹ кг/м³", 0, 2, 1, 0.1),
         Parameter("tide", "Приливное поле GM/r³", "1/с²", 0, 2, 0, 0.25),
         Parameter("t", "Время падения t", "с", 0.1, 0.6, 0.3, 0.05)),
        matter_ball, axis_labels=("x / R₀", "y / R₀"),
        scene="Жёлтые точки — маленький шар из пробных частиц, которые в начальный момент покоились и дальше свободно "
              "падают. Жёлтая линия — его граница, серый пунктир — граница в начале. Синие точки — окружающая среда. "
              "При включённом приливном поле далёкая масса находится внизу. На графике жёлтая кривая — убыль объёма, "
              "фиолетовая — изменение длины вдоль оси.",
        idea="Компонента 00 уравнений Эйнштейна на языке падающих частиц гласит: объём покоящегося шара начинает "
             "убывать с ускорением 4πG(ρ + 3p/c²)·V. Поэтому 1 − V/V₀ = 2πG(ρ + 3p/c²)·t² для малых t, и график от t² — "
             "прямая. Её наклон измеряет источник кривизны, в который входит не только плотность, но и давление.",
        explanation="Для плотности 10⁹ кг/м³ наклон для пыли около 41,5 % за с² (формула 2πGρ даёт 41,9), для излучения "
                    "около 83, для вакуума около −87. Отношение близко к 1 : 2 : −2, потому что множитель 1 + 3p/ε равен "
                    "1, 2 и −2. Отрицательное давление расталкивает: так действует космологическая постоянная.\n\nПри "
                    "ρ = 0 и t = 0,3 с отношение длины шара к ширине растёт на 14 %, а объём меняется лишь на 0,4 %: в пустоте R₀₀ = 0, но кривизна "
                    "остаётся. Ошибка — считать пустое пространство плоским. Закон t² верен для малых t; при больших "
                    "меняется сама плотность.",
    ),
    Experiment(
        "quantum.photons",
        "Измерить силу, с которой луч лазера толкает пластинку, и найти по ней скорость света.",
        ("Установите длину волны 530 нм, «Мощность луча» 20 Вт и «Отражение пластинки ρ» 1. Нажмите «Запустить».",
         "Запишите силу F для мощности 10, 20, 30, 40 и 50 Вт.",
         "Постройте график F от P. Наклон равен 2/c: найдите скорость света (сила дана в нН, 1 нН = 10⁻⁹ Н).",
         "Поставьте ρ = 0 (чёрная пластинка) и повторите измерения. Во сколько раз изменился наклон?",
         "При 20 Вт и ρ = 1 смените длину волны на 1064 нм. Изменилось ли число фотонов? А сила?"),
        (Quantity("wave", "λ", "нм"), Quantity("P", "P", "Вт"), Quantity("rho", "ρ"),
         Quantity("N", "N", "10¹⁸ 1/с"), Quantity("F", "F", "нН", 0.01), Quantity("x", "отклонение", "мкм", 0.01)),
        "Фотонов с λ = 1064 нм вдвое больше, чем с λ = 530 нм. Почему сила осталась прежней?",
        (("P", "x"), ("F", "x")),
        (Parameter("wave", "Длина волны", "нм", 450, 1064, 530, 1, (
            ("Синий, 450 нм", 450), ("Зелёный, 530 нм", 530), ("Красный, 650 нм", 650),
            ("Инфракрасный, 1064 нм", 1064))),
         Parameter("P", "Мощность луча", "Вт", 1, 50, 20, 1),
         Parameter("rho", "Отражение пластинки ρ", "", 0, 1, 1, 0.1)),
        light_pressure, axis_labels=("", ""),
        scene="Лазер слева посылает фотоны (цветные точки) на пластинку массой 10 мг, подвешенную на нити длиной 10 см в "
              "вакууме. Белые точки — отражённые фотоны. Белая пластинка — зеркало, коричневая — тёмная. Пунктир "
              "показывает отвесное положение нити. На графике — отклонение пластинки: после включения луча она "
              "качается и останавливается в новом положении.",
        idea="Каждый фотон несёт импульс h/λ. Поглощённый отдаёт его пластинке, отражённый — вдвое больше. Число "
             "фотонов в секунду равно P·λ/(hc), и длина волны сокращается: F = P(1 + ρ)/c. Поэтому график F от P — "
             "прямая через нуль, а её наклон (1 + ρ)/c позволяет найти скорость света с помощью весов и измерителя мощности.",
        explanation="Для зеркала наклон 6,67 нН/Вт, откуда c = 2/(6,67·10⁻⁹) = 3,0·10⁸ м/с. Для чёрной пластинки наклон "
                    "вдвое меньше, 3,34 нН/Вт. При 20 Вт зеркало чувствует 133 нН и отклоняется на 136 мкм.\n\n"
                    "У фотона с λ = 1064 нм импульс вдвое меньше, зато самих фотонов вдвое больше: 107 вместо "
                    "53·10¹⁸ в секунду. Сила зависит только от мощности. Ошибка — думать, что чёрная "
                    "поверхность получает больше, раз она «забирает» свет: зеркало должно ещё и отбросить фотон назад. "
                    "Нагрев пластинки в модели не учтён.",
    ),
    Experiment(
        "quantum.many-electron",
        "Проверить закон Мозли: найти связь энергии рентгеновской линии Kα с номером элемента.",
        ("Выберите анод «Медь» и «Напряжение трубки» 5 кВ. Нажмите «Запустить»: линий K нет.",
         "Увеличивайте напряжение, пока на спектре не появятся два пика. Запишите, при каком U это случилось.",
         "Установите 35 кВ и запишите энергию Kα для алюминия, кальция, железа, меди, молибдена и серебра.",
         "Постройте график √E от Z. Найдите наклон и точку, где прямая пересекает горизонтальную ось.",
         "Сравните кобальт (атомная масса 58,93) и никель (58,69). У кого больше энергия Kα?"),
        (Quantity("Z", "Z"), Quantity("U", "U", "кВ"), Quantity("E", "E(Kα)", "кэВ", 0.002),
         Quantity("Eb", "E(Kβ)", "кэВ", 0.002), Quantity("wave", "λ(Kα)", "пм", 0.002)),
        "Почему прямая пересекает ось не в нуле, а около Z = 1? Какой элемент должен стоять раньше: кобальт или никель?",
        (("Z", "x"), ("E", "√x")),
        (Parameter("Z", "Анод", "", 13, 47, 29, 1, tuple((f"{v[0]}, Z = {k}", k) for k, v in ANODES.items())),
         Parameter("U", "Напряжение трубки", "кВ", 2, 50, 35, 1)),
        x_ray_tube, axis_labels=("", ""),
        scene="В центре ядро атома анода, вокруг на условных окружностях — слои электронов (синие точки). Красный "
              "электрон, разогнанный напряжением трубки, летит слева. Если энергии хватает, он выбивает электрон "
              "первого слоя, на пустое место падает электрон второго (жёлтый), и вправо уходит квант Kα. Внизу — спектр "
              "трубки: плавный тормозной фон и узкие пики Kα (высокий) и Kβ.",
        idea="Внутренний электрон почти не чувствует внешних и движется в поле заряда около Z − 1. Поэтому "
             "E(Kα) ≈ 13,6 эВ·(Z − 1)²·3/4, и корень из энергии линейно зависит от Z. Наклон равен √(13,6 эВ·3/4) = "
             "0,101 √кэВ, а пересечение с осью Z показывает экранирование. Энергии линий здесь — табличные данные "
             "реальных измерений.",
        explanation="Наклон получается 0,103 √кэВ, прямая пересекает ось около Z = 1,3. Формула Мозли даёт 0,101 и 1; "
                    "небольшое расхождение вносят релятивистские поправки у тяжёлых атомов. На переходящий электрон "
                    "действует ядро, заслонённое вторым 1s-электроном, отсюда почти единица.\n\nУ меди линии появляются "
                    "при 9 кВ: надо вырвать электрон с энергией связи 8,98 кэВ, а не 8,05. У никеля Kα (7,48 кэВ) "
                    "больше, чем у кобальта (6,93), хотя он легче: порядок задаёт заряд ядра. Ошибка — "
                    "ждать у линий периодичности: она есть только у внешних слоёв.",
    ),
    Experiment(
        "quantum.angular-momentum-quantum",
        "Проверить, с какой вероятностью спин ½ даёт проекцию «+» на повёрнутую ось.",
        ("Установите «Поворот прибора 2» 60°, «Число атомов N» 9000 и «Прибор 3» — «Нет». Нажмите «Запустить».",
         "Запишите долю «+» для углов 0, 30, 60, 90, 120, 150 и 180°.",
         "Постройте график доли от sin β, где β = 90° − α. Найдите наклон и отрезок на вертикальной оси.",
         "Уменьшите N до 500 и повторите для 60 и 120°. Насколько точки отошли от кривой?",
         "Верните N = 9000, поставьте α = 90° и включите «Прибор 3: снова ось z». Какая доля атомов даёт «−»?"),
        (Quantity("alpha", "α", "°"), Quantity("beta", "β = 90° − α", "°"), Quantity("N", "N"),
         Quantity("w", "«+» на приборе 2"), Quantity("w3", "«−» на приборе 3")),
        "Прибор 1 пропустил только атомы с «+» по оси z. Откуда на приборе 3 взялись атомы с «−»?",
        (("beta", "sin x°"), ("w", "x")),
        (Parameter("alpha", "Поворот прибора 2", "°", 0, 180, 60, 15),
         Parameter("N", "Число атомов N", "", 500, 9000, 9000, 500),
         Parameter("third", "Прибор 3", "", 0, 1, 0, 1, (("Нет", 0), ("Снова ось z", 1)))),
        spin_analysers, axis_labels=("", ""),
        scene="Атомы (жёлтые точки) вылетают из печи и проходят магниты Штерна — Герлаха (пары синих брусков). Зелёная "
              "стрелка над магнитом — ось, на которую он измеряет проекцию спина. Каждый магнит делит пучок на два: вверх "
              "идёт «+», вниз «−». Красная заслонка убирает «−». Справа белый экран. На графике синяя линия — "
              "вероятность по квантовой механике, жёлтая точка — ваш счёт.",
        idea="Проекция спина ½ на любую ось равна только +ħ/2 или −ħ/2, поэтому пучков всегда два. Угол меняет лишь "
             "вероятность: cos²(α/2) = ½ + ½ cos α. Так как cos α = sin(90° − α), график доли от sin β — прямая с "
             "наклоном ½ и отрезком ½. Прибор 3 проверяет, сохраняется ли первая проекция после измерения второй.",
        explanation="Наклон и отрезок равны 0,50 в пределах 0,01. Доля «+» равна 0,93 при 30°, 0,75 при 60° и 0,50 при "
                    "90°. При N = 500 она колеблется примерно на 0,02: разброс равен √(w(1 − w)/N).\n\nПри α = 90° прибор 3 "
                    "даёт «−» в половине случаев. Эти атомы не прятались: измерение вдоль другой оси перевело спин в "
                    "новое состояние, и прежняя проекция потеряла определённость, ведь Jx и Jz не коммутируют. Ошибка — "
                    "представлять спин стрелкой: тогда на экране была бы сплошная полоса. Счёт здесь смоделирован, "
                    "а не взят из настоящего опыта.",
    ),
    Experiment(
        "condensed.superfluidity",
        "Охладить газ рубидия до конденсации Бозе — Эйнштейна и найти критическую температуру.",
        ("Установите «Число атомов» 100 тысяч, «Частота ловушки» 100 Гц и «Температура» 300 нК. Нажмите «Запустить».",
         "Понижайте температуру, пока на графике над широким облаком не появится узкий пик.",
         "Запишите долю конденсата для 60, 100, 140, 160, 180 и 200 нК.",
         "Постройте график доли от T³. Убедитесь, что при T = 0 прямая приходит к 1, и по наклону найдите T₀.",
         "Увеличьте число атомов до 800 тысяч и повторите для 200, 300 и 400 нК. Во сколько раз выросла T₀?"),
        (Quantity("N", "N", "тыс."), Quantity("f", "f", "Гц"), Quantity("T", "T", "нК"),
         Quantity("share", "N₀/N", "", 0.01)),
        "Атомы не притягиваются друг к другу. Что же заставляет их собираться в одном состоянии?",
        (("T", "x³"), ("share", "x")),
        (Parameter("N", "Число атомов", "тыс.", 10, 1000, 100, 10),
         Parameter("f", "Частота ловушки", "Гц", 20, 200, 100, 10),
         Parameter("T", "Температура", "нК", 20, 600, 140, 10)),
        condensate, axis_labels=("x, мкм", "y, мкм"),
        scene="Изображение — тень атомного облака в лазерном луче: чем светлее точка, тем больше света поглотили атомы. "
              "В начале ловушку выключают, и облако 20 мс свободно разлетается. Тепловые атомы расходятся широко, "
              "конденсат остаётся ярким пятном в центре. На графике — разрез конечного снимка: жёлтая линия — всё "
              "облако, красная — только тепловые атомы.",
        idea="На возбуждённых уровнях параболической ловушки помещается ограниченное число атомов, и оно "
             "пропорционально T³. Остальные вынуждены занять нижнее состояние. Поэтому N₀/N = 1 − (T/T₀)³: график от T³ — "
             "прямая с отрезком 1 и наклоном −1/T₀³. В однородном газе показатель был бы 3/2. Разлёт облака нужен, "
             "чтобы увидеть скорости: у конденсата они почти нулевые.",
        explanation="Для 100 тысяч атомов и 100 Гц наклон −1,09·10⁻⁷ нК⁻³, откуда T₀ = 209 нК. При 140 нК в конденсате "
                    "70 % атомов, при 200 нК — 13 %. Для 800 тысяч T₀ = 419 нК, ровно вдвое больше: T₀ растёт как "
                    "∛N.\n\nПритяжения не нужно, всё делает статистика бозонов: мест на возбуждённых уровнях "
                    "не хватает, и лишние атомы оказываются в нижнем состоянии. Точки выше T₀ в прямую не "
                    "включайте. Ошибка — отождествлять конденсат и сверхтекучесть: идеальный газ не сверхтекуч, для "
                    "этого нужно отталкивание атомов.",
    ),
)

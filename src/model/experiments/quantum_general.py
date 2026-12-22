"""Bench experiments for quantum physics: school course and general university course."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap,
    Label, Line, Parameter, Quantity, Run,
)

H = 6.62607015e-34
HBAR = H / (2 * math.pi)
E = 1.602176634e-19
C = 299792458.0
KB = 1.380649e-23
ME = 9.1093837e-31
U_MASS = 1.66053907e-27
REST_KEV = ME * C**2 / E / 1000  # 511 keV
COMPTON_PM = H / (ME * C) * 1e12  # 2.426 pm
HC_KEV_PM = H * C / E * 1e9  # 1239.84 keV·pm
RYDBERG = 10973731.568  # 1/m, infinitely heavy nucleus
RYDBERG_EV = 13.605693  # eV
# ħ²/2m for an electron in eV·nm².
KINETIC = HBAR**2 / (2 * ME) / E * 1e18


def ru(value: float, spec: str = ".2f") -> str:
    """A number with a decimal comma for captions."""
    return f"{value:{spec}}".replace(".", ",").replace("-", "−")


def wavelength_rgb(nm: np.ndarray) -> np.ndarray:
    """Approximate linear sRGB of monochromatic light, shape ``(..., 3)``.

    Uses the Gaussian fit of the CIE 1931 colour matching functions
    (Wyman, Sloan, Shirley, 2013).
    """
    def lobe(peak, left, right):
        width = np.where(nm < peak, left, right)
        return np.exp(-0.5 * ((nm - peak) * width) ** 2)

    x = (1.056 * lobe(599.8, 0.0264, 0.0323) + 0.362 * lobe(442.0, 0.0624, 0.0374)
         - 0.065 * lobe(501.1, 0.0490, 0.0382))
    y = 0.821 * lobe(568.8, 0.0213, 0.0247) + 0.286 * lobe(530.9, 0.0613, 0.0322)
    z = 1.217 * lobe(437.0, 0.0845, 0.0278) + 0.681 * lobe(459.0, 0.0385, 0.0725)
    to_rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415],
                       [0.0557, -0.2040, 1.0570]])
    return np.stack([x, y, z], axis=-1) @ to_rgb.T


def hex_colour(rgb: np.ndarray) -> str:
    """Brightest displayable colour with the given chromaticity."""
    rgb = np.clip(rgb, 0, None)
    rgb = (rgb / rgb.max()) ** (1 / 2.2)
    return "#" + "".join(f"{round(255 * v):02x}" for v in rgb)


def light_colour(nm: float) -> str:
    """Colour of visible light; violet stands for ultraviolet, red for infrared."""
    if nm < 400:
        return VIOLET
    return RED if nm > 700 else hex_colour(wavelength_rgb(np.array(nm)))


# --- Photoelectric effect ---------------------------------------------------

METALS = (("Цезий, 2,1 эВ", 2.1), ("Калий, 2,3 эВ", 2.3), ("Литий, 2,9 эВ", 2.9),
          ("Алюминий, 4,1 эВ", 4.1), ("Вольфрам, 4,5 эВ", 4.5), ("Платина, 5,6 эВ", 5.6))
YIELD = 0.01


def photoeffect(p) -> Run:
    """Plane vacuum photocell.

    The normal energies of the electrons are distributed as Kmax − K (the
    Fowler–DuBridge distribution at zero temperature), hence the current in a
    retarding field is proportional to (1 − |U|/Us)².
    """
    work, frequency, power, voltage = p["metal"], p["nu"], p["power"], p["U"]
    photon = H * frequency * 1e14 / E
    stopping = photon - work if photon > work else None
    saturation = YIELD * power / photon * 1000 if stopping else 0.0  # μA for mW

    def current(u):
        if not stopping:
            return np.zeros_like(u)
        return saturation * np.clip(1 + np.minimum(u, 0) / stopping, 0, None) ** 2

    gap, half = 5.0, 2.0  # cm
    t = np.linspace(0, 300, 600)  # ns
    clouds = []
    if stopping:
        rng = np.random.default_rng(7)
        count = max(4, round(12 * power))
        # Inverse of the cumulative distribution 1 − (1 − K/Kmax)².
        # Stratified values keep the shares true even for a dozen of electrons.
        shares = (rng.permutation(count) + 0.5) / count
        energy = stopping * (1 - np.sqrt(1 - shares))
        speed = np.sqrt(2 * energy * E / ME) * 1e-7  # cm/ns
        push = voltage * E / (ME * gap * 1e-2) * 1e-16  # cm/ns²
        phase = rng.uniform(0, 1, count) * 300
        tau = (t[:, None] + phase) % 300
        x = speed * tau + push * tau**2 / 2
        # Reflected electrons are absorbed by the cathode and wait there.
        x = np.clip(x, 0, gap)
        y = np.tile(rng.uniform(-0.85, 0.85, count) * half, (len(t), 1))
        clouds.append(Cloud(x, y, BLUE, 8))
    colour = light_colour(C / (frequency * 1e14) * 1e9)
    rays = []
    for y in np.linspace(-1.5, 1.5, 4):
        s = np.linspace(0, 1, 120)
        wave = 0.09 * np.sin(2 * math.pi * s * 1.2 * frequency)
        rays.append(Line(0.08 + 3.4 * s - 0.35 * wave, y + 1.6 * s + 0.9 * wave, colour, 1.5))
    u = np.linspace(-6, 6, 601)
    if stopping:
        note = (f"Энергия фотона {ru(photon)} эВ. Плоские электроды, контактная разность "
                "потенциалов исключена, квантовый выход принят равным 1 %.")
    else:
        note = (f"Энергия фотона {ru(photon)} эВ меньше работы выхода {ru(work, '.1f')} эВ: "
                "электронов нет при любой мощности света.")
    return Run(
        t, {"Us": stopping, "I": float(current(np.array(voltage))), "photon": photon},
        lines=[*rays, Line(np.zeros(2), np.array([-half, half]), YELLOW, 8),
               Line(np.full(2, gap), np.array([-half, half]), GREY, 8)],
        clouds=clouds,
        labels=[Label("катод", 0, -2.45, YELLOW), Label("анод", gap, -2.45, GREY),
                Label(f"U = {ru(voltage, '+.2f')} В", gap / 2, -2.45)],
        curves=[Curve("ток, мкА", current(u), YELLOW, x=u)],
        curve_axis="напряжение U, В", marker=voltage, note=note, playback=12,
        view=((-1.2, 6.2), (-2.9, 3.4)),
    )


# --- Bohr atom ----------------------------------------------------------------

NUCLEI = {1: 1.007276, 2: 4.001506, 3: 7.014357}  # nuclear masses, u
VISIBLE = (380, 760)


def ion_rydberg(z: int) -> float:
    """Rydberg constant with the reduced mass of electron and nucleus."""
    return RYDBERG / (1 + ME / (NUCLEI[z] * U_MASS))


def bohr(p) -> Run:
    """Transition n → m of a hydrogen-like ion: orbits, ladder and series."""
    z, low, high = round(p["Z"]), round(p["m"]), round(p["n"])
    constant = ion_rydberg(z) * z**2
    to_ev = H * C / E
    emitted = high > low
    result = dict.fromkeys(("wave", "photon", "nu"))
    if emitted:
        term = constant * (1 / low**2 - 1 / high**2)
        result = {"wave": 1e9 / term, "photon": to_ev * term, "nu": C * term / 1e14}
    top = max(high, low)
    t = np.linspace(0, 1, 361)
    circle = np.linspace(0, 2 * math.pi, 90)
    radius = lambda n: n**2 / top**2
    lines = [Line(radius(n) * np.cos(circle), radius(n) * np.sin(circle),
                  YELLOW if n in (low, high) else GREY, 1.5) for n in range(1, top + 1)]
    # The ladder: the lowest level at −1, ionisation at +1.
    ladder = lambda n: 1 - 2 / n**2
    left, right = 1.65, 2.75
    for n in range(1, 9):
        chosen = n in (low, high)
        lines.append(Line(np.array([left, right]), np.full(2, ladder(n)),
                          YELLOW if chosen else GREY, 3 if chosen else 1.5))
    lines.append(Line(np.array([left, right]), np.ones(2), GREY, 1.5, dash=True))
    labels = [Label(f"n = {n}", right + 0.22, ladder(n), YELLOW) for n in {low, high}
              if n < 4 or n == high]
    labels += [Label(f"{ru(-to_ev * constant / n**2)} эВ", left - 0.3, ladder(n), YELLOW)
               for n in {low, high} if n < 4 or n == high]
    jump = 0.45
    where = np.where((t < jump) | (not emitted), high, low)
    # Kepler's third law of the model: period ~ n³.  Speeds are only illustrative.
    turn = 2 * math.pi * np.where(t < jump, 1.5 * t, 1.5 * jump + (t - jump) * (4 if emitted else 1.5))
    bodies = [Body(0 * t, 0 * t, RED, 16),
              Body(radius(where) * np.cos(turn), radius(where) * np.sin(turn), BLUE, 13)]
    curves = [Curve("серия", np.zeros(2), GREY, x=np.array([0.0, 100.0]))]
    note = "Выберите верхний уровень n больше нижнего m."
    marker = None
    if emitted:
        arrow_x = (left + right) / 2
        y0, y1 = ladder(high), ladder(low)
        tip = min(0.12, 0.45 * (y0 - y1))
        colour = light_colour(result["wave"])
        lines += [Line(np.full(2, arrow_x), np.array([y0, y1]), colour, 3),
                  Line(np.array([arrow_x - 0.05, arrow_x, arrow_x + 0.05]),
                       np.array([y1 + tip, y1, y1 + tip]), colour, 3)]
        angle = 2 * math.pi * 1.5 * jump
        flight = np.maximum(t - jump, 0)
        s = np.linspace(0, 1, 90)
        # The packet leaves along the ray at −45°, away from the ladder.
        packet = 0.45 * s + (radius(high) + 1.3 * flight)[:, None]
        wave = 0.06 * np.sin(12 * math.pi * s) * np.sin(math.pi * s) * (flight > 0)[:, None]
        packet = np.where((flight > 0)[:, None], packet, np.nan)
        ray = 1.25 * math.pi
        lines.append(Line(packet * math.cos(ray) - wave * math.sin(ray),
                          packet * math.sin(ray) + wave * math.cos(ray), colour, 2.5))
        series = np.arange(low + 1, low + 13)
        waves = 1e9 / (constant * (1 / low**2 - 1 / series**2))
        # An empty point on the left keeps the crowded limit of the series clear of the legend.
        free = waves[-1] - 0.35 * (waves[0] - waves[-1])
        x = np.append(np.repeat(waves, 3), free)
        y = np.append(np.tile([0, 1, np.nan], len(series)), np.nan)
        curves = [Curve(f"линии серии m = {low}", y, WHITE, x=x)]
        inside = (waves > VISIBLE[0]) & (waves < VISIBLE[1])
        for wave_nm in waves[inside][:4]:
            curves.append(Curve(f"{ru(wave_nm, '.0f')} нм", np.array([0, 1.0]),
                                light_colour(wave_nm), x=np.full(2, wave_nm)))
        marker = result["wave"]
        kind = ("видимый свет" if VISIBLE[0] < marker < VISIBLE[1] else
                "ультрафиолет" if 10 < marker <= VISIBLE[0] else
                "мягкий рентген" if marker <= 10 else "инфракрасное излучение")
        note = (f"Линия {ru(marker, '.1f')} нм — {kind}. Орбиты показывают модель Бора, "
                "движение электрона замедлено и условно. Длины волн — для вакуума.")
    return Run(t, result, bodies=bodies, lines=lines, labels=labels, curves=curves,
               curve_axis="длина волны, нм", marker=marker, note=note, playback=6,
               view=((-1.75, 3.25), (-1.25, 1.25)))


# --- Matter waves -------------------------------------------------------------

SLIT, SCREEN = 60e-9, 0.25  # slit width and distance to the detector, m


def electron_wavelength(volts: float) -> float:
    """De Broglie wavelength in metres after acceleration through a voltage."""
    energy = E * volts
    return H / math.sqrt(2 * ME * energy * (1 + energy / (2 * ME * C**2)))


def electron_slits(p) -> Run:
    """Electrons hit the detector one by one behind two slits (seed is fixed)."""
    wave, distance = electron_wavelength(p["U"] * 1000), p["d"] * 1e-9
    count, watched = round(p["N"]), p["watch"] > 0.5
    half = 200.0  # μm
    x = np.linspace(-half, half, 4001)
    sine = np.sin(np.arctan(x * 1e-6 / SCREEN))
    density = np.sinc(SLIT * sine / wave) ** 2
    if not watched:
        density = density * np.cos(math.pi * distance * sine / wave) ** 2
    total = np.concatenate([[0], np.cumsum((density[1:] + density[:-1]) / 2)])
    rng = np.random.default_rng(1927)
    hits = np.interp(rng.random(count), total / total[-1], x)
    height = rng.uniform(-60, 60, count)
    frames = min(240, count)
    t = np.linspace(1, count, frames) if count > 1 else np.array([0.0, 1.0])
    arrived = np.arange(count) < np.round(t)[:, None]
    # Electrons still on their way hide behind the first hit.
    clouds = [Cloud(np.where(arrived, hits, hits[0]), np.where(arrived, height, height[0]), WHITE, 3)]
    edges = np.linspace(-half, half, 101)
    bins = np.histogram(hits, edges)[0].astype(float)
    step = 1e6 * wave * SCREEN / distance
    norm = count * (edges[1] - edges[0]) / (total[-1] * (x[1] - x[0]))
    frame = np.array([-half, half, half, -half, -half]), np.array([-62, -62, 62, 62, -62])
    strip = Heatmap(np.tile(density, (2, 1)), (-half, half), (-100, -76), (0, 1))
    return Run(
        t, {"wave": wave * 1e12, "dx": None if watched else step},
        clouds=clouds, lines=[Line(*frame, GREY)], heatmaps=[strip],
        labels=[Label("экран, на который падают электроны", 0, 74),
                Label("вероятность попадания по расчёту", 0, -112)],
        curves=[Curve("электронов на 4 мкм", np.repeat(bins, 2), BLUE, x=np.repeat(edges, 2)[1:-1]),
                Curve("расчёт", norm * density, YELLOW, x=x)],
        curve_axis="x, мкм", playback=10, view=((-215, 215), (-122, 86)),
        note=("Прибор сообщает, через какую щель прошёл электрон: полосы исчезли." if watched else
              "Электроны летят по одному. Место каждого удара случайно, распределение — нет. ")
        + f" Ширина щелей 60 нм, расстояние до экрана 25 см, показано ударов: {count}.",
    )


# --- Thermal radiation --------------------------------------------------------

def planck(wave: np.ndarray, temperature: float) -> np.ndarray:
    """Exitance of a black body per unit wavelength, W/m³, for ``wave`` in metres."""
    x = H * C / (wave * KB * temperature)
    return 2 * math.pi * H * C**2 / wave**5 / np.expm1(np.minimum(x, 700))


def black_body(p) -> Run:
    """Planck spectrum of a grey body with its peak, total and visible exitance."""
    temperature, emissivity = p["T"], p["eps"]
    peak = 2.897771955e-3 / temperature
    x = np.linspace(0.02, 8, 1200) * peak
    y = emissivity * planck(x, temperature)
    # Total exitance: the substitution u = ln λ makes the integrand smooth.
    u = np.linspace(math.log(peak / 20), math.log(peak * 400), 4000)
    total = emissivity * np.trapezoid(planck(np.exp(u), temperature) * np.exp(u), u)
    band = np.linspace(380e-9, 760e-9, 381)
    visible = emissivity * np.trapezoid(planck(band, temperature), band)
    unit = 1e-12  # W/m³ → kW/(m²·nm)
    lines, height = [], float(y.max()) * unit
    end = x[-1] * 1e6
    for nm in range(385, 756, 6):
        if nm / 1000 < end:
            value = emissivity * float(planck(np.array(nm * 1e-9), temperature)) * unit
            lines.append(Line(np.full(2, nm / 1000), np.array([0, value]), light_colour(nm), 3))
    for share in (0.9, 0.8):
        lines.append(Line(x * 1e6, emissivity * planck(x, share * temperature) * unit, GREY, 1.5))
    tops = np.linspace(0.62, 1, 60) * temperature
    lines += [Line(2.897771955e3 / tops, height * (tops / temperature) ** 5, GREEN, dash=True),
              Line(x * 1e6, y * unit, YELLOW, 3)]
    nm = np.linspace(380, 780, 201)
    glow = hex_colour((wavelength_rgb(nm) * planck(nm * 1e-9, temperature)[:, None]).sum(axis=0))
    body = Body(np.array([0.86 * end]), np.array([0.75 * height]), glow, 70)
    classic = 2 * math.pi * C * KB * temperature / x**4 * emissivity
    wien = emissivity * 2 * math.pi * H * C**2 / x**5 * np.exp(-H * C / (x * KB * temperature))
    classic = np.where(classic < 1.15 * y.max(), classic, np.nan)
    return Run(
        STILL, {"lmax": peak * 1e9, "R": total / 1e3, "vis": 100 * visible / total},
        bodies=[body], lines=lines,
        labels=[Label(f"T = {temperature:.0f} К", 0.86 * end, 0.99 * height),
                Label("цвет каления", 0.86 * end, 0.52 * height)],
        curves=[Curve("Планк", y * unit, YELLOW, x=x * 1e6),
                Curve("Рэлей — Джинс", classic * unit, RED, x=x * 1e6),
                Curve("Вин", wien * unit, BLUE, x=x * 1e6)],
        curve_axis="λ, мкм", marker=peak * 1e6,
        note="Масштаб осей подстраивается под температуру: следите за числами. "
             "Цвет каления показан без учёта яркости.",
    )


# --- Compton scattering -------------------------------------------------------

def compton(p) -> Run:
    """Photon scattered by a free electron at rest; spectrum for carbon K electrons."""
    wave, theta = p["wave"], math.radians(p["theta"])
    factor = 1 - math.cos(theta)
    shift = COMPTON_PM * factor
    after = wave + shift
    k0, k1 = HC_KEV_PM / wave, HC_KEV_PM / after
    kinetic = k0 - k1
    # Momentum balance: electron momentum in keV/c.
    px, py = k0 - k1 * math.cos(theta), -k1 * math.sin(theta)
    recoil = math.degrees(math.atan2(max(-py, 0), px)) if kinetic > 1e-9 else None
    if p["theta"] == 180:
        recoil = 0.0  # without the rounding error of sin π
    speed = math.hypot(px, py) / (REST_KEV + kinetic)
    t = np.linspace(-1, 1, 301)
    s = np.linspace(-0.4, 0, 160)
    centre = np.where(t < 0, t, 0)
    before = (t < 0.4)[:, None]
    # The wave has the same phase before and after, drawn to scale of λ'/λ.
    shape = lambda s, scale: 0.05 * np.sin(2 * math.pi * s / (0.08 * scale)) * np.sin(math.pi * s / 0.4) ** 2
    x_in = t[:, None] + s
    incoming = np.where(before & (x_in < 0), x_in, np.nan)
    ahead = t[:, None] + s
    scattered = np.where(ahead > 0, ahead, np.nan)
    ripple_out = shape(s, after / wave)
    line_in = Line(incoming, np.tile(-shape(s, 1), (len(t), 1)), VIOLET, 2.5)
    line_out = Line(scattered * math.cos(theta) - ripple_out * math.sin(theta),
                    scattered * math.sin(theta) + ripple_out * math.cos(theta), GREEN, 2.5)
    fly = np.maximum(t, 0) * max(speed, 0)
    momentum = math.hypot(px, py) or 1
    electron = Body(fly * px / momentum, fly * py / momentum, YELLOW, 16, trail=True)
    arc = np.linspace(0, theta, 40)
    # Elastic share for a hydrogen-like K electron of carbon (effective charge 5.7).
    q = 4 * math.pi * math.sin(theta / 2) / wave  # 1/pm
    form = (1 + (q * 52.9177 / 5.7 / 2) ** 2) ** -2
    grid = np.linspace(max(0, wave - 3), wave + 8, 1200)
    peak = lambda centre: np.exp(-((grid - centre) / 0.35) ** 2 / 2)
    spectrum = form**2 * peak(wave) + (1 - form**2) * peak(after)
    labels = [Label(f"θ = {p['theta']:.0f}°", 0.42 * math.cos(theta / 2), 0.42 * math.sin(theta / 2))]
    return Run(
        t, {"c": factor, "dl": shift, "after": after, "K": kinetic, "phi": recoil},
        bodies=[electron],
        lines=[Line(np.array([-1.0, 1.4]), np.zeros(2), dash=True),
               Line(np.array([0, 1.05 * math.cos(theta)]), np.array([0, 1.05 * math.sin(theta)]), dash=True),
               Line(np.array([0, 0.7 * px / momentum]), np.array([0, 0.7 * py / momentum]), YELLOW, 1, dash=True),
               Line(0.28 * np.cos(arc), 0.28 * np.sin(arc), WHITE, 1.5), line_in, line_out],
        labels=labels,
        curves=[Curve("рассеянное излучение, усл. ед.", spectrum, GREEN, x=grid)],
        curve_axis="длина волны, пм", marker=after, playback=5,
        view=((-1.5, 1.5), (-0.75, 1.1)),
        note=f"Скорость электрона отдачи {ru(speed, '.3f')} c, на схеме она показана в одном масштабе со скоростью фотона. "
             "Соотношение линий рассчитано для K-электронов углерода, их ширина задана прибором.",
    )


# --- Potential well -----------------------------------------------------------

def well_levels(width: float, depth: float) -> np.ndarray:
    """Bound states (eV) of an electron in a finite well, from the bottom (nm, eV)."""
    strength = width / 2 * math.sqrt(depth / KINETIC)
    count = math.ceil(strength / (math.pi / 2))
    number = np.arange(count)
    low = number * math.pi / 2
    high = np.minimum((number + 1) * math.pi / 2, strength)
    # z = nπ/2 + arccos-type equation: z + arcsin(z/z₀) = (n + 1)·π/2 grows monotonically.
    for _ in range(60):
        middle = (low + high) / 2
        above = middle + np.arcsin(np.minimum(middle / strength, 1)) > (number + 1) * math.pi / 2
        low, high = np.where(above, low, middle), np.where(above, middle, high)
    return KINETIC * ((low + high) / width) ** 2


def well_state(x: np.ndarray, n: int, width: float, depth: float | None, energy: float) -> np.ndarray:
    """Normalised wave function number n = 1, 2, … centred at x = 0."""
    k = math.sqrt(energy / KINETIC)
    wave = np.cos(k * x) if n % 2 else np.sin(k * x)
    if depth is None:
        return math.sqrt(2 / width) * np.where(np.abs(x) <= width / 2, wave, 0)
    kappa = math.sqrt(max(depth - energy, 1e-12) / KINETIC)
    edge = math.cos(k * width / 2) if n % 2 else math.sin(k * width / 2)
    tail = edge * np.exp(-kappa * np.maximum(np.abs(x) - width / 2, 0))
    if n % 2 == 0:
        tail = tail * np.sign(x)
    return np.where(np.abs(x) <= width / 2, wave, tail) / math.sqrt(width / 2 + 1 / kappa)


def potential_well(p) -> Run:
    """Levels and probability density of an electron in a rectangular well."""
    width, n, mixed = p["L"], round(p["n"]), p["mix"] > 0.5
    depth = p["U0"] if p["U0"] > 0 else None
    box = KINETIC * (math.pi / width) ** 2 * np.arange(1, 9) ** 2
    levels = box if depth is None else well_levels(width, depth)
    exists = n <= len(levels)
    count = None if depth is None else len(levels)
    ceiling = 1.25 * depth if depth else 1.3 * float(box[max(n, 3) - 1])
    side = width / 2 + max(0.25 * width, 0.15)
    x = np.linspace(-side, side, 801)
    wall = np.array([-side, -width / 2, -width / 2, width / 2, width / 2, side])
    rim = depth if depth else ceiling
    lines = [Line(wall, np.array([rim, rim, 0, 0, rim, rim]), WHITE, 3)]
    for i, value in enumerate(levels, 1):
        if value < ceiling:
            chosen = exists and i == n
            lines.append(Line(np.array([-side, side]) if depth else np.array([-width, width]) / 2,
                              np.full(2, value), YELLOW if chosen else GREY, 2, dash=not chosen))
    result = {"E": None, "count": count, "out": None}
    t = STILL
    if exists:
        energy = float(levels[n - 1])
        psi = well_state(x, n, width, depth, energy)
        outside = 0.0
        if depth:
            # The tails exp(−2κx) give the exact share outside the walls.
            kappa = math.sqrt(max(depth - energy, 1e-12) / KINETIC)
            k = math.sqrt(energy / KINETIC)
            edge = math.cos(k * width / 2) if n % 2 else math.sin(k * width / 2)
            outside = edge**2 / kappa / (width / 2 + 1 / kappa)
        result.update(E=energy, out=100 * outside)
        scale = 0.16 * ceiling * width / 2
        if mixed and n > 1:
            ground = well_state(x, 1, width, depth, float(levels[0]))
            beat = (energy - levels[0]) * E / HBAR  # rad/s
            t = np.linspace(0, 6 * math.pi / beat * 1e15, 240)  # fs, three beats
            density = (ground**2 + psi**2) / 2 + np.cos(beat * t[:, None] * 1e-15) * ground * psi
            base = (energy + levels[0]) / 2
            lines.append(Line(x, base + scale * density, GREEN, 3))
            note = (f"Равная смесь состояний 1 и {n}: плотность вероятности колеблется с периодом "
                    f"{ru(2 * math.pi / beat * 1e15, '.3g')} фс. Кривая построена у среднего значения энергии.")
        else:
            lines += [Line(x, energy + scale * psi**2, GREEN, 3),
                      Line(x, energy + scale * math.sqrt(2 / width) * psi, BLUE, 2)]
            note = "ψ и |ψ|² отложены от уровня энергии и имеют разные масштабы."
    else:
        note = f"В этой яме только {len(levels)} уровн. Углубите или расширьте её."\
            .replace("1 уровн.", "1 уровень.").replace(" уровн.", " уровня." if len(levels) < 5 else " уровней.")
    numbers = np.arange(1, len(levels) + 1.0)
    curves = [Curve("бесконечная яма", box[:max(len(levels), 3)], GREY,
                    x=np.arange(1.0, len(box[:max(len(levels), 3)]) + 1), points=True)]
    if depth:
        curves.append(Curve("эта яма", levels, YELLOW, x=numbers, points=True))
    return Run(t, result, lines=lines, curves=curves, curve_axis="номер уровня n", marker=float(n),
               note=note, playback=9 if len(t) > 1 else None,
               view=((-side, side), (-0.06 * ceiling, ceiling)))


# --- Tunnelling ---------------------------------------------------------------

def transmission(energy, height: float, width: float, mass: float):
    """Exact transmission of a rectangular barrier (eV, nm, electron masses)."""
    unit = KINETIC / mass
    phase = np.sqrt((np.asarray(energy, float) - height + 0j) / unit) * width
    # sin(z)/z stays finite at E = U₀ and turns into sinh below the barrier.
    small = np.abs(phase) < 1e-6
    safe = np.where(small, 1, phase)
    ratio = np.where(small, 1, np.sin(safe) / safe)
    term = height**2 * width**2 / (4 * energy * unit) * np.abs(ratio) ** 2
    return 1 / (1 + term)


def tunnelling(p) -> Run:
    """Stationary scattering of a particle by a rectangular barrier."""
    energy, height, width, mass = p["E"], p["U0"], p["a"], p["mass"]
    unit = KINETIC / mass
    if abs(energy - height) < 1e-9:
        energy_in = energy * (1 + 1e-9)
    else:
        energy_in = energy
    k = math.sqrt(energy_in / unit)
    inner = np.sqrt((energy_in - height + 0j) / unit)
    share = float(transmission(energy, height, width, mass))
    # Match from the right, where only the outgoing wave t·exp(ikx) exists.
    grow = np.exp(1j * inner * width)
    b_plus = (1 + k / inner) / 2 / grow
    b_minus = (1 - k / inner) / 2 * grow
    a_plus = ((1 + inner / k) * b_plus + (1 - inner / k) * b_minus) / 2
    a_minus = ((1 - inner / k) * b_plus + (1 + inner / k) * b_minus) / 2
    reach = max(3 * width, min(1.5, 2.5 * math.pi / k * 2))
    x = np.linspace(-reach, width + reach, 1500)
    psi = np.where(x < 0, np.exp(1j * k * x) + a_minus / a_plus * np.exp(-1j * k * x),
                   np.where(x > width, np.exp(1j * k * (x - width)) / a_plus,
                            (b_plus * np.exp(1j * inner * np.clip(x, 0, width))
                             + b_minus * np.exp(-1j * inner * np.clip(x, 0, width))) / a_plus))
    period = H / (energy * E) * 1e15  # fs
    t = np.linspace(0, 3 * period, 181)
    moving = (psi * np.exp(-2j * math.pi * t[:, None] / period)).real
    ceiling = 1.45 * max(height, energy)
    scale = 0.13 * ceiling
    axis = np.linspace(0.02 * height, max(2.5 * height, 1.1 * energy), 800)
    kappa = math.sqrt((height - energy) / unit) if energy < height else None
    if kappa:
        note = f"Под барьером волна затухает: κ = {ru(kappa)} 1/нм, κa = {ru(kappa * width)}."
    else:
        note = "Энергия не ниже вершины барьера, но часть волны всё равно отражается."
    return Run(
        t, {"D": share, "R": 1 - share, "kappa": kappa},
        lines=[Line(np.array([-reach, 0, 0, width, width, width + reach]),
                    np.array([0, 0, height, height, 0, 0]), WHITE, 3),
               Line(np.array([-reach, width + reach]), np.full(2, energy), GREY, dash=True),
               Line(x, energy + scale * np.abs(psi) ** 2 / 2, GREEN, 2),
               Line(x, energy + scale * moving, BLUE, 2)],
        curves=[Curve("доля прошедших D", transmission(axis, height, width, mass), YELLOW, x=axis)],
        curve_axis="энергия E, эВ", marker=energy, playback=8,
        note=note + " Кривые отложены от уровня энергии, движение замедлено.",
    )


# --- Hydrogen atom ------------------------------------------------------------

ORBITALS = tuple((f"{n}{'spdf'[l]}, m = {m}" if l else f"{n}s", 100 * n + 10 * l + m)
                 for n in range(1, 5) for l in range(n) for m in range(l + 1))


def radial(n: int, l: int, z: float, r: np.ndarray) -> np.ndarray:
    """Normalised radial function of a hydrogen-like ion, ``r`` in Bohr radii."""
    x, degree, alpha = 2 * z * r / n, n - l - 1, 2 * l + 1
    before, laguerre = np.zeros_like(x), np.ones_like(x)
    for i in range(degree):
        before, laguerre = laguerre, ((2 * i + 1 + alpha - x) * laguerre - (i + alpha) * before) / (i + 1)
    norm = (2 * z / n) ** 3 * math.factorial(degree) / (2 * n * math.factorial(n + l))
    return math.sqrt(norm) * np.exp(-x / 2) * x**l * laguerre


def angular_density(l: int, m: int, cos: np.ndarray) -> np.ndarray:
    """|Y_lm|², which does not depend on the azimuth."""
    value = math.prod(range(1, 2 * m, 2)) * (1 - cos**2) ** (m / 2) + 0 * cos
    before = np.zeros_like(value)
    for i in range(m, l):
        before, value = value, ((2 * i + 1) * cos * value - (i + m) * before) / (i + 1 - m)
    return (2 * l + 1) / (4 * math.pi) * math.factorial(l - m) / math.factorial(l + m) * value**2


def hydrogen(p) -> Run:
    """Section of the electron density by a plane that contains the z axis."""
    code, z, sphere = round(p["orbital"]), round(p["Z"]), p["r0"]
    n, l, m = code // 100, code // 10 % 10, code % 10
    r = np.linspace(0, (2.6 * n**2 + 8 * n) / z, 4000)
    p_r = (r * radial(n, l, z, r)) ** 2
    inside = np.concatenate([[0], np.cumsum((p_r[1:] + p_r[:-1]) / 2)]) * r[1]
    top = int(np.argmax(p_r))
    # Vertex of the parabola through three points: finer than the grid.
    left, middle, right = p_r[top - 1:top + 2]
    probable = r[top] + r[1] * (left - right) / (2 * (left - 2 * middle + right))
    extent = float(np.interp(0.99, inside, r)) * 1.05
    rows, columns = 220, 374
    x = np.linspace(-1.7, 1.7, columns) * extent
    y = np.linspace(-1, 1, rows) * extent
    xx, yy = np.meshgrid(x, y)
    distance = np.maximum(np.hypot(xx, yy), 1e-9)
    density = radial(n, l, z, distance) ** 2 * angular_density(l, m, yy / distance)
    # The square root reveals weak outer lobes beside a bright nucleus.
    shown = np.sqrt(density / density.max())
    angle = np.linspace(0, 2 * math.pi, 120)
    shown_r = r <= 1.25 * extent
    return Run(
        STILL, {"n": n, "l": l, "E": -RYDBERG_EV * z**2 / n**2, "rmax": float(probable),
                "mean": (3 * n**2 - l * (l + 1)) / (2 * z), "w": 100 * float(np.interp(sphere, r, inside))},
        heatmaps=[Heatmap(shown, (x[0], x[-1]), (y[0], y[-1]), (0, 1))],
        lines=[Line(sphere * np.cos(angle), sphere * np.sin(angle), GREEN, 1.5, dash=True)],
        curves=[Curve("плотность вероятности по радиусу, 1/a₀", p_r[shown_r], YELLOW, x=r[shown_r]),
                Curve("вероятность внутри сферы радиуса r", inside[shown_r], GREEN, x=r[shown_r])],
        curve_axis="r, в радиусах Бора a₀", marker=min(sphere, 1.25 * extent),
        view=((x[0], x[-1]), (y[0], y[-1])),
        note=f"Ось z вертикальна. Узловых сфер {n - l - 1}, "
             f"угловых узловых поверхностей {l - m}" + (", на самой оси плотность равна нулю" if m else "")
             + ". Яркость пропорциональна корню из плотности: слабые области видны лучше, чем на самом деле.",
    )


EXPERIMENTS = (
    Experiment(
        "quantum.photoeffect",
        "Определить постоянную Планка по задерживающему напряжению фотоэлемента",
        ("Выберите «Катод»: цезий, «Частота света» 8·10¹⁴ Гц, «Мощность света» 2 мВт. Нажмите "
         "«Запустить» и посмотрите, все ли электроны долетают до анода.",
         "Уменьшайте «Напряжение на аноде» от −0,5 В шагами, пока ток I под графиком не станет равен нулю."
         " Сравните это напряжение с Uз.",
         "Увеличьте мощность до 4 мВт и сравните I и Uз с прежними. Затем верните 2 мВт.",
         "Запишите в журнал пять измерений при частотах 6, 8, 10, 12 и 14 (в единицах 10¹⁴ Гц). Напряжение"
         " можно не менять.",
         "В журнале постройте Uз от ν. Умножьте наклон на 1,6·10⁻¹⁹ Кл и разделите на 10¹⁴ Гц — получится "
         "постоянная Планка.",
         "Удалите записи, выберите алюминий и повторите измерения при частотах 11, 12, 14, 16 и 18. "
         "Сравните наклоны."),
        (Quantity("metal", "Aвых", "эВ"), Quantity("nu", "ν", "10¹⁴ Гц"), Quantity("power", "P", "мВт"),
         Quantity("U", "U", "В"), Quantity("Us", "Uз", "В", 0.02), Quantity("I", "I", "мкА", 0.02)),
        "Чему равна постоянная Планка по вашим данным? От чего зависит наклон прямой, а от чего — её сдвиг?",
        (("nu", "x"), ("Us", "x")),
        (Parameter("metal", "Катод", "", 0, 0, 2.1, 1, METALS),
         Parameter("nu", "Частота света", "10¹⁴ Гц", 4, 20, 8, 0.1),
         Parameter("power", "Мощность света", "мВт", 0.5, 5, 2, 0.5),
         Parameter("U", "Напряжение на аноде", "В", -6, 6, -0.5, 0.05)),
        photoeffect, axis_labels=("x, см", "y, см"),
        scene=(
            "Слева жёлтая пластина — катод, справа серая — анод. На катод падают волнистые лучи света; их "
            "цвет соответствует частоте, а невидимый ультрафиолет показан фиолетовым. Голубые точки — "
            "выбитые электроны: часть долетает до анода, часть поворачивает назад.\n\nНижний график "
            "показывает, как ток зависит от напряжения. Белая вертикальная линия отмечает выбранное "
            "напряжение."
        ),
        idea=(
            "Фотон отдаёт электрону энергию hν. Часть её, работа выхода A, уходит на вылет из металла, "
            "остальное — кинетическая энергия. Отрицательный анод тормозит электроны. При напряжении Uз "
            "останавливаются даже самые быстрые, поэтому eUз = hν − A.\n\nЗначит, график Uз от частоты — "
            "прямая. Её наклон h/e одинаков для всех металлов, а сдвиг задаёт работа выхода."
        ),
        explanation=(
            "Для цезия при ν = 8·10¹⁴ Гц ток исчезает около −1,21 В. Удвоение мощности удваивает ток (6,0 "
            "→ 12,1 мкА при U = 0), но Uз не меняет: фотонов больше, а энергия каждого прежняя.\n\nНаклон Uз "
            "от ν равен 0,414 В на 10¹⁴ Гц, отсюда h = 6,6·10⁻³⁴ Дж·с. У алюминия наклон тот же, но прямая"
            " ниже: сдвиг равен −4,1 В вместо −2,1 В. Наклон зависит только от h и e, сдвиг — от "
            "металла.\n\nЧастая ошибка — думать, что яркий свет ускоряет электроны. Ниже 5,1·10¹⁴ Гц цезий не"
            " даёт тока при любой мощности."
        ),
    ),
    Experiment(
        "quantum.bohr",
        "Проверить формулу спектральных серий и найти постоянную Ридберга",
        ("Выберите водород, «Нижний уровень m» 2, «Верхний уровень n» 3. Нажмите «Запустить» и проследите "
         "за электроном, волной и стрелкой на лестнице уровней.",
         "Не меняя m = 2, запишите в журнал шесть измерений: n = 3, 4, 5, 6, 7, 8.",
         "В журнале постройте 1/λ от 1/n². Наклон прямой равен −R для водорода; 0,01 1/нм — это 10⁷ 1/м.",
         "Поставьте m = 1 и меняйте n от 2 до 8. Сравните длины волн с видимым светом: 380–760 нм.",
         "Выберите гелий He⁺, m = 4, и посмотрите линии при n = 6 и n = 8. Найдите похожие среди линий "
         "водорода."),
        (Quantity("Z", "Z"), Quantity("m", "m"), Quantity("n", "n"),
         Quantity("wave", "λ", "нм", 0.0005), Quantity("photon", "hν", "эВ", 0.001),
         Quantity("nu", "ν", "10¹⁴ Гц", 0.001)),
        "Чему равна постоянная Ридберга? Как связаны линии He⁺ и водорода?",
        (("n", "1/x²"), ("wave", "1/x")),
        (Parameter("Z", "Атом или ион", "", 0, 0, 1, 1, (("Водород H", 1), ("Гелий He⁺", 2), ("Литий Li²⁺", 3))),
         Parameter("m", "Нижний уровень m", "", 1, 5, 2, 1),
         Parameter("n", "Верхний уровень n", "", 2, 8, 3, 1)),
        bohr, axis_labels=("", ""),
        scene=(
            "Слева красное ядро, вокруг него — допустимые орбиты, по ним движется голубой электрон. Две "
            "жёлтые орбиты участвуют в переходе. При скачке улетает волна света.\n\nСправа лестница уровней "
            "энергии: жёлтые черты — выбранные уровни, стрелка — переход. На нижнем графике спектр: каждая"
            " вертикальная черта — линия серии, цветом выделены видимые линии. Белая черта во всю высоту "
            "отмечает ваш переход."
        ),
        idea=(
            "Электрон в атоме имеет только определённые энергии: Eₙ = −13,6·Z²/n² эВ. При переходе с "
            "уровня n на уровень m излучается фотон с энергией, равной разности уровней. Поэтому 1/λ = "
            "RZ²(1/m² − 1/n²).\n\nПри постоянном m график 1/λ от 1/n² — прямая. Её наклон равен −RZ², а сдвиг"
            " равен RZ²/m². Так по спектру находят постоянную Ридберга R."
        ),
        explanation=(
            "Для m = 2 получаются линии 656, 486, 434, 410, 397 и 389 нм. Наклон 1/λ от 1/n² равен "
            "−0,01097 1/нм, то есть R = 1,097·10⁷ 1/м; сдвиг 0,00274 1/нм равен R/4.\n\nСерия m = 1 лежит "
            "между 122 и 92 нм. Это ультрафиолет, глаз его не видит.\n\nУ He⁺ заряд ядра вдвое больше, "
            "энергии вчетверо больше. Поэтому переход 6 → 4 даёт 656,2 нм — почти как 3 → 2 в водороде, а "
            "8 → 4 даёт 486,1 нм. Небольшая разница возникает из-за массы ядра.\n\nНе принимайте орбиты за "
            "настоящие пути: электрон в атоме не движется по окружности, но уровни энергии модель Бора "
            "даёт верно."
        ),
    ),
    Experiment(
        "quantum.de-broglie",
        "Увидеть, как из отдельных ударов электронов складывается интерференционная картина",
        ("Поставьте «Ускоряющее напряжение» 0,6 кВ, «Расстояние между щелями» 270 нм, «Число электронов» "
         "10. Нажмите «Запустить» и поищите порядок в точках.",
         "Повторите опыт с 200 и с 5000 электронов. Когда становятся видны полосы?",
         "При 5000 электронов измерьте по нижнему графику расстояние между соседними максимумами. Сравните"
         " с Δx под графиком.",
         "Запишите Δx при напряжениях 0,3; 0,4; 0,6; 1; 1,5 и 3 кВ. В журнале постройте Δx² от 1/U.",
         "Верните 0,6 кВ. В списке «Какая щель?» выберите «прибор у щелей включён», запустите опыт и "
         "опишите, что стало с полосами."),
        (Quantity("U", "U", "кВ"), Quantity("d", "d", "нм"), Quantity("N", "N"),
         Quantity("wave", "λ", "пм"), Quantity("dx", "Δx", "мкм", 0.02)),
        "Как длина волны электрона зависит от ускоряющего напряжения? Что случайно, а что закономерно в этом опыте?",
        (("U", "1/x"), ("dx", "x²")),
        (Parameter("U", "Ускоряющее напряжение", "кВ", 0.3, 3, 0.6, 0.1),
         Parameter("d", "Расстояние между щелями", "нм", 200, 400, 270, 10),
         Parameter("N", "Число электронов", "", 0, 0, 1000, 1,
                   (("10", 10), ("50", 50), ("200", 200), ("1000", 1000), ("5000", 5000))),
         Parameter("watch", "Какая щель?", "", 0, 0, 0, 1,
                   (("не наблюдаем", 0), ("прибор у щелей включён", 1)))),
        electron_slits, equal_axes=False, axis_labels=("x, мкм", "y, мкм"),
        scene=(
            "Вы видите экран в серой рамке. Электроны проходят через две узкие щели (они не показаны) и по"
            " одному ударяют в экран; каждая белая точка — один удар. Под экраном цветная полоса: светлые "
            "места — там, где попадания вероятнее, тёмные — где их почти нет.\n\nНа нижнем графике голубая "
            "ступенчатая линия показывает, сколько электронов попало в каждый участок, жёлтая — расчёт по "
            "волновой теории."
        ),
        idea=(
            "У электрона есть длина волны λ = h/p. Волны от двух щелей складываются и дают полосы с шагом "
            "Δx = λL/d, где L — расстояние до экрана, d — между щелями.\n\nЧем больше напряжение, тем больше "
            "импульс p и короче волна: λ² обратно пропорциональна U. Поэтому график Δx² от 1/U — прямая, "
            "идущая через нуль. Она подтверждает формулу де Бройля."
        ),
        explanation=(
            "При 0,6 кВ длина волны 50 пм, а шаг полос 46 мкм. При 0,3 кВ шаг 65,6 мкм, при 3 кВ — 20,7 "
            "мкм. Наклон Δx² от 1/U равен примерно 1290 мкм²·кВ, прямая проходит почти через нуль. Если "
            "напряжение вырастает в 4 раза, волна становится вдвое короче.\n\nМесто каждого удара случайно: "
            "по 10 точкам порядка не видно. Закономерна вероятность, поэтому 5000 точек складываются в "
            "полосы.\n\nЕсли прибор узнаёт щель, полосы исчезают и остаётся один широкий максимум. Частая "
            "ошибка — считать, что электроны мешают друг другу. Они летят по одному: интерферирует волна "
            "каждого электрона."
        ),
    ),
    Experiment(
        "quantum.black-body",
        "Исследовать спектр теплового излучения и проверить законы Вина и Стефана — Больцмана",
        ("Поставьте «Коэффициент черноты ε» 1 и «Температура» 1000 К. Медленно увеличивайте температуру до"
         " 6500 К и следите за кружком и максимумом спектра.",
         "Запишите в журнал шесть измерений: 1000, 2000, 3000, 4000, 5000 и 6500 К при ε = 1.",
         "В журнале постройте ln R от ln T. Округлите наклон до целого — это показатель степени.",
         "По тем же записям постройте λm от 1/T: вертикально λm и «x», горизонтально T и «1/x». Наклон, "
         "делённый на 10⁶, — постоянная Вина в мм·К.",
         "Поставьте 3000 К, запомните R и λm и уменьшите ε до 0,5. Что изменилось, а что нет?"),
        (Quantity("T", "T", "К"), Quantity("eps", "ε"), Quantity("lmax", "λm", "нм", 0.01),
         Quantity("R", "R", "кВт/м²", 0.02), Quantity("vis", "видимый свет", "%", 0.02)),
        "Какой показатель степени получился? Почему лампа накаливания — плохой источник света?",
        (("T", "ln x"), ("R", "ln x")),
        (Parameter("T", "Температура", "К", 800, 10000, 3000, 100),
         Parameter("eps", "Коэффициент черноты ε", "", 0.1, 1, 1, 0.05)),
        black_body, equal_axes=False, axis_labels=("λ, мкм", "излучательная способность, кВт/(м²·нм)"),
        scene=(
            "Жёлтая кривая — спектр раскалённого тела: сколько энергии приходится на каждую длину волны. "
            "Цветная заливка — видимый свет. Две серые кривые относятся к температурам 0,9T и 0,8T, "
            "зелёный пунктир — путь максимума. Кружок справа окрашен в цвет каления.\n\nНа нижнем графике "
            "спектр по Планку сравнивается с двумя старыми формулами. Белая вертикальная линия отмечает "
            "максимум."
        ),
        idea=(
            "Нагретое тело излучает волны разной длины. С ростом температуры излучение быстро усиливается,"
            " а максимум сдвигается к коротким волнам.\n\nЗакон Стефана — Больцмана R = εσT⁴ в логарифмах "
            "даёт прямую с наклоном 4: наклон равен показателю степени. Закон Вина λm = b/T даёт прямую на"
            " графике λm от 1/T, её наклон равен b."
        ),
        explanation=(
            "Наклон ln R от ln T равен 4: при нагреве вдвое, с 1000 до 2000 К, светимость растёт в 16 раз "
            "— с 56,7 до 907 кВт/м². Наклон λm от 1/T равен 2,9·10⁶ нм·К, то есть b = 2,9 мм·К. При 3000 К"
            " максимум приходится на 966 нм — это инфракрасные лучи.\n\nПоэтому лампа накаливания неэкономна:"
            " при 3000 К лишь 11 % энергии приходится на видимый свет, остальное почти всё — тепло. "
            "Уменьшение ε вдвое уменьшает R вдвое, но максимум не сдвигает.\n\nНе судите о мощности по высоте"
            " кривой на экране: масштаб осей меняется вместе с температурой. Смотрите на числа."
        ),
    ),
    Experiment(
        "quantum.compton",
        "Измерить сдвиг длины волны при рассеянии фотонов на электронах и найти комптоновскую длину",
        ("Выберите «Источник»: Mo Kα, «Угол рассеяния» 90°. Нажмите «Запустить» и рассмотрите фотон до и "
         "после удара.",
         "Найдите на нижнем графике две линии и измерьте расстояние между ними. Сравните с Δλ.",
         "Запишите в журнал шесть измерений при углах 45, 60, 90, 120, 150 и 180°.",
         "В журнале постройте Δλ от 1 − cos θ. Наклон прямой — комптоновская длина волны в пикометрах.",
         "Верните угол 90° и переберите все четыре источника. Сравните Δλ и энергию электрона K.",
         "Снова выберите Mo Kα и сравните высоту двух линий при 60 и 150°."),
        (Quantity("wave", "λ₀", "пм"), Quantity("theta", "θ", "°"), Quantity("c", "1 − cos θ"),
         Quantity("dl", "Δλ", "пм", 0.02), Quantity("K", "K", "кэВ", 0.02), Quantity("phi", "φ", "°", 0.02)),
        "Чему равна комптоновская длина волны? Почему сдвиг незаметен для видимого света?",
        (("c", "x"), ("dl", "x")),
        (Parameter("wave", "Источник", "", 0, 0, 71.07, 1,
                   (("Mo Kα, 71,07 пм", 71.07), ("Cu Kα, 154,2 пм", 154.2),
                    ("Am-241, 59,5 кэВ", 20.83), ("Cs-137, 662 кэВ", 1.874))),
         Parameter("theta", "Угол рассеяния", "°", 0, 180, 90, 5)),
        compton, axis_labels=("", ""),
        scene=(
            "Фиолетовая волна — фотон, летящий слева. В центре покоится жёлтый электрон. После "
            "столкновения зелёная волна (рассеянный фотон) уходит под углом θ, а электрон отлетает вдоль "
            "тонкого жёлтого пунктира и оставляет след.\n\nНижний график — спектр рассеянного излучения. "
            "Левая линия имеет прежнюю длину волны, правая сдвинута. Белая вертикальная линия отмечает "
            "сдвинутую длину волны."
        ),
        idea=(
            "Фотон ведёт себя как частица с импульсом h/λ. При ударе он отдаёт электрону часть энергии и "
            "импульса, и его волна становится длиннее. Из законов сохранения следует Δλ = (h/mc)(1 − cos "
            "θ).\n\nПоэтому график Δλ от 1 − cos θ — прямая через нуль. Наклон равен h/mc и не зависит от "
            "источника: в него входят только масса электрона, постоянная Планка и скорость света."
        ),
        explanation=(
            "При 90° сдвиг равен 2,43 пм, при 180° — 4,85 пм. Наклон 2,426 пм — комптоновская длина волны "
            "электрона.\n\nСдвиг одинаков для всех источников, а энергия электрона различна: при 90° это 0,58"
            " кэВ для молибдена и 373 кэВ для Cs-137.\n\nДля видимого света (500 нм) сдвиг в 2,4 пм "
            "составляет меньше тысячной доли процента, поэтому он незаметен.\n\nЛевая линия возникает, когда "
            "фотон рассеивает атом целиком: атом тяжёлый и почти не забирает энергию. При 60° она чуть "
            "выше правой, при 150° намного ниже. Частая ошибка — откладывать по оси сам угол θ, а не 1 − "
            "cos θ: тогда прямой не будет."
        ),
    ),
    Experiment(
        "quantum.schrodinger-1d",
        "Найти уровни энергии электрона в бесконечной и конечной прямоугольных ямах",
        ("Поставьте «Ширина ямы» 1 нм, «Глубина ямы» — бесконечная, «Состояние» — стационарное n. Меняйте "
         "«Номер уровня n» и считайте горбы зелёной кривой.",
         "Запишите в журнал шесть измерений: n от 1 до 6. Постройте E от n².",
         "Верните n = 1 и увеличьте ширину ямы с 1 до 2 нм. Во сколько раз уменьшилась энергия?",
         "Верните ширину 1 нм, выберите глубину 5 эВ. Для n = 1, 2, 3, 4 сравните на нижнем графике жёлтые"
         " точки с серыми и посмотрите на величину «вне ямы».",
         "Уменьшите ширину до 0,5 нм. Сколько уровней осталось?",
         "Поставьте 1 нм, бесконечную яму, n = 2 и «смесь n и основного». Нажмите «Запустить» и найдите, "
         "что движется."),
        (Quantity("L", "L", "нм"), Quantity("U0", "U₀", "эВ"), Quantity("n", "n"), Quantity("count", "уровней"),
         Quantity("E", "Eₙ", "эВ", 0.01), Quantity("out", "вне ямы", "%", 0.02)),
        "Почему уровни конечной ямы лежат ниже? Сколько уровней исчезает, если яму сузить?",
        (("n", "x²"), ("E", "x")),
        (Parameter("L", "Ширина ямы", "нм", 0.3, 2, 1, 0.05),
         Parameter("U0", "Глубина ямы", "", 0, 0, 0, 1,
                   (("бесконечная", 0), ("1 эВ", 1), ("2 эВ", 2), ("5 эВ", 5), ("10 эВ", 10), ("20 эВ", 20))),
         Parameter("n", "Номер уровня n", "", 1, 6, 1, 1),
         Parameter("mix", "Состояние", "", 0, 0, 0, 1,
                   (("стационарное n", 0), ("смесь n и основного", 1)))),
        potential_well, equal_axes=False, axis_labels=("x, нм", "E, эВ"),
        scene=(
            "Белая линия — стенки и дно ямы, в которой заперт электрон. По вертикали отложена энергия. "
            "Серые пунктиры — возможные уровни, жёлтая линия — выбранный. На его высоте нарисованы голубая"
            " волновая функция ψ и зелёная вероятность |ψ|²: где зелёная кривая выше, там электрон находят"
            " чаще.\n\nНа нижнем графике точки — энергии уровней: серые для бесконечной ямы, жёлтые для "
            "вашей. Белая вертикальная линия отмечает номер n."
        ),
        idea=(
            "Электрон в яме подобен струне: на ширине ямы укладывается целое число полуволн. Поэтому "
            "разрешены только волны λ = 2L/n, а энергия равна Eₙ = h²n²/(8mL²).\n\nГрафик E от n² — прямая "
            "через нуль, её наклон равен энергии первого уровня. По ней видно, что энергия квантуется и "
            "что узкая яма поднимает уровни."
        ),
        explanation=(
            "Для ямы 1 нм наклон E от n² равен 0,376 эВ; шестой уровень лежит на 13,5 эВ. В яме 2 нм E₁ = "
            "0,094 эВ — в 4 раза меньше.\n\nВ яме глубиной 5 эВ всего 4 уровня: 0,27; 1,08; 2,38 и 4,06 эВ. "
            "Они ниже, потому что волна заходит в стенки: вне ямы электрон находят в 0,8 % случаев при n ="
            " 1 и в 23 % при n = 4. Волна как бы получает больше места. При сужении до 0,5 нм исчезают два"
            " уровня из четырёх.\n\nВ стационарном состоянии вероятность не меняется. В смеси состояний 1 и 2"
            " она качается от стенки к стенке с периодом 3,7 фс. Не путайте зелёную кривую с траекторией: "
            "это вероятность."
        ),
    ),
    Experiment(
        "quantum.tunnelling",
        "Измерить, как вероятность туннелирования зависит от ширины барьера и энергии",
        ("Поставьте «Высота барьера U₀» 5 эВ, «Ширина барьера a» 0,3 нм, «Энергия частицы E» 1 эВ, "
         "«Частица» — электрон в вакууме. Нажмите «Запустить» и сравните волну слева и справа от барьера.",
         "Запишите D при ширине 0,2; 0,3; 0,4; 0,5; 0,6; 0,7 и 0,8 нм. Постройте ln D от a и сравните "
         "наклон с −2κ.",
         "Удалите записи, поставьте E = 4 эВ и повторите семь измерений.",
         "Поставьте a = 0,3 нм и увеличивайте E выше 5 эВ. Найдите энергию, при которой D = 1.",
         "Верните E = 1 эВ и смените частицу на электрон в GaAs. Во сколько раз выросла D?"),
        (Quantity("mass", "m/mₑ"), Quantity("U0", "U₀", "эВ"), Quantity("E", "E", "эВ"), Quantity("a", "a", "нм"),
         Quantity("D", "D", "", 0.02), Quantity("kappa", "κ", "1/нм")),
        "Во сколько раз падает вероятность, если барьер расширить на 0,1 нм? Почему точки при малых a отходят от прямой?",
        (("a", "x"), ("D", "ln x")),
        (Parameter("U0", "Высота барьера U₀", "эВ", 1, 10, 5, 0.1),
         Parameter("a", "Ширина барьера a", "нм", 0.1, 1, 0.3, 0.05),
         Parameter("E", "Энергия частицы E", "эВ", 0.1, 15, 1, 0.1),
         Parameter("mass", "Частица", "", 0, 0, 1, 1,
                   (("электрон в вакууме", 1), ("электрон в GaAs, m = 0,067mₑ", 0.067)))),
        tunnelling, equal_axes=False, axis_labels=("x, нм", "E, эВ"),
        scene=(
            "Белая ступенька — барьер, энергетическая «стена». Серый пунктир — энергия частицы: если он "
            "ниже вершины, обычный шарик стену не преодолел бы. Голубая волна приходит слева, за барьером "
            "видна её прошедшая часть. Зелёная линия — вероятность найти частицу.\n\nНижний график показывает"
            " долю прошедших D при разных энергиях. Белая вертикальная линия отмечает выбранную энергию."
        ),
        idea=(
            "Квантовая частица — волна. Внутри барьера волна не обрывается, а быстро затухает, поэтому "
            "малая её часть выходит с другой стороны. Это туннельный эффект.\n\nПри достаточно широком "
            "барьере D убывает как exp(−2κa). Значит, график ln D от a — прямая с наклоном −2κ. Чем больше"
            " не хватает энергии до вершины и чем тяжелее частица, тем больше κ."
        ),
        explanation=(
            "При E = 1 эВ κ = 10,25 1/нм, наклон равен −20,5 1/нм. Каждые лишние 0,1 нм уменьшают D "
            "примерно в 7,8 раза: при 0,3 нм проходит 0,55 % частиц, при 0,4 нм — 0,07 %. При E = 4 эВ "
            "наклон вдвое меньше, около −10,1.\n\nПри малых a точки отходят от прямой: волна отражается от "
            "обеих стенок, и простая экспонента неточна.\n\nПри a = 0,3 нм и E = 9,2 эВ D = 1: отражённые "
            "волны гасят друг друга. Для GaAs D = 0,45 вместо 0,0055, потому что эффективная масса "
            "мала.\n\nЧастая ошибка — думать, что частица теряет в барьере энергию. Энергия прежняя, "
            "уменьшается вероятность пройти."
        ),
    ),
    Experiment(
        "quantum.hydrogen",
        "Изучить плотность вероятности электрона в водородоподобном атоме",
        ("Поставьте «Заряд ядра Z» 1 и выберите по очереди состояния 1s, 2s, 3s. Сосчитайте тёмные кольца "
         "между светлыми областями.",
         "Для 1s меняйте «Радиус сферы r₀» от 1 до 3 a₀. Найдите радиусы, при которых «внутри r₀» равно "
         "примерно 50 и 90 %.",
         "Сравните состояния 2p, m = 0 и 2p, m = 1: форму облака и энергию E.",
         "Запишите в журнал 1s; 2p, m = 0; 3d, m = 0; 4f, m = 0. Постройте E от 1/n² и сравните r наиб. "
         "вер. с n².",
         "Вернитесь к 1s и поставьте Z = 2, затем 3. Как меняются размер и энергия?"),
        (Quantity("Z", "Z"), Quantity("n", "n"), Quantity("l", "l"), Quantity("E", "E", "эВ", 0.002),
         Quantity("rmax", "r наиб. вер.", "a₀"), Quantity("mean", "⟨r⟩", "a₀"),
         Quantity("r0", "r₀", "a₀"), Quantity("w", "внутри r₀", "%", 0.01)),
        "При каких l наиболее вероятный радиус совпадает с радиусом боровской орбиты n²a₀/Z?",
        (("n", "1/x²"), ("E", "x")),
        (Parameter("orbital", "Состояние", "", 0, 0, 100, 1, ORBITALS),
         Parameter("Z", "Заряд ядра Z", "", 1, 3, 1, 1),
         Parameter("r0", "Радиус сферы r₀", "a₀", 0.1, 40, 2.7, 0.1)),
        hydrogen, axis_labels=("x, a₀", "z, a₀"),
        scene=(
            "Перед вами разрез электронного облака атома, ядро в центре. Чем светлее место, тем чаще там "
            "находят электрон; в тёмных местах его почти не бывает. Зелёный пунктирный круг — сфера "
            "радиуса r₀.\n\nНа нижнем графике жёлтая кривая показывает, на каком расстоянии от ядра электрон "
            "бывает чаще, зелёная — вероятность найти его внутри сферы. Белая вертикальная линия стоит на "
            "r₀."
        ),
        idea=(
            "Электрон в атоме не имеет орбиты. Квантовая теория даёт вероятность найти его в каждой точке."
            " Форму облака задают числа n, l и m, а энергия зависит только от n и заряда ядра: E = "
            "−13,6·Z²/n² эВ.\n\nПоэтому график E от 1/n² — прямая через нуль с наклоном −13,6 эВ при Z = 1. "
            "Он показывает, что сложные картины подчиняются простой лестнице энергий."
        ),
        explanation=(
            "Наклон E от 1/n² равен −13,6 эВ. У 1s, 2s и 3s соответственно 0, 1 и 2 узловые сферы — тёмные"
            " кольца. Для 1s внутри 1,3–1,4 a₀ электрон бывает в половине измерений, внутри 2,7 a₀ — в 90 "
            "%.\n\nНаиболее вероятный радиус равен n²a₀/Z, когда l наибольшее, l = n − 1: для 1s, 2p, 3d, 4f "
            "это 1, 4, 9 и 16 a₀. У 2s он другой, 5,2 a₀.\n\nОриентация облака (m) энергию не меняет: у обоих"
            " 2p она −3,4 эВ. При Z = 2 облако вдвое меньше, а энергия вчетверо ниже, −54,4 эВ.\n\nНе "
            "сравнивайте размеры на глаз: масштаб картины меняется, смотрите на числа осей."
        ),
    ),
)

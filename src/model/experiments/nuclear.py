"""Nuclear physics: scattering, binding energy, a reactor, decays, a tracking detector."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Heatmap,
    Label, Line, Parameter, Quantity, Run,
)

COULOMB = 1.43996  # e²/(4πε₀), MeV·fm
ALPHA_MASS = 3727.4  # MeV
LIGHT = 299.792  # fm per 10⁻²¹ s, mm per ns


def comma(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


TARGETS = (("Алюминий, Z = 13", 13), ("Медь, Z = 29", 29), ("Серебро, Z = 47", 47), ("Золото, Z = 79", 79))
TARGET_MASS = {13: 27, 29: 64, 47: 108, 79: 197}


def hyperbola(half: float, b: float, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orbit in a repulsive 1/r field; the particle comes from the left at the height ``b``.

    ``half`` is half of the head-on closest approach; ``f`` is the hyperbolic anomaly:
    r = half·(e·cosh f + 1), time = half/v·(e·sinh f + f).
    """
    e, side = math.hypot(1, b / half), b / half
    along, across = half * (e + np.cosh(f)), -half * side * np.sinh(f)
    # The incoming asymptote has the direction (−1, −side)/e in the axes of the hyperbola.
    return (-along - side * across) / e, (side * along - across) / e


def rutherford(p) -> Run:
    """Alpha particle in the Coulomb field of a fixed point nucleus."""
    z, energy, b = int(p["Z"]), p["E"], p["b"]
    half = z * COULOMB / energy
    speed = LIGHT * math.sqrt(2 * energy / ALPHA_MASS)
    reach = 260.0

    def anomaly_limit(height):
        return math.acosh(max(1.0, (reach / half - 1) / math.hypot(1, height / half)) + 1e-9)

    e = math.hypot(1, b / half)
    f = np.linspace(-1, 1, 4001) * anomaly_limit(b)
    moments = half / speed * (e * np.sinh(f) + f)
    t = np.linspace(moments[0], moments[-1], 501)
    x, y = hyperbola(half, b, np.interp(t, moments, f))
    beam = []
    for height in (-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90):
        # Points equally spaced in sinh f are dense enough far away as well.
        s = np.linspace(-1, 1, 201) * math.asinh(math.sinh(anomaly_limit(abs(height))))
        px, py = hyperbola(half, abs(height), s)
        beam.append(Line(px, math.copysign(1, height) * py, GREY, 1))
    circle = np.linspace(0, 2 * math.pi, 60)
    radius = 1.2 * TARGET_MASS[z] ** (1 / 3)
    closest = half * (e + 1)
    touch = radius + 1.2 * 4 ** (1 / 3)
    bs = np.linspace(0, 100, 201)
    angles = np.degrees(2 * np.arctan2(half, bs))
    return Run(
        t - t[0], {"theta": math.degrees(2 * math.atan2(half, b)), "tan": half / b if b else None,
                   "rmin": closest},
        bodies=[Body(x, y, YELLOW, 12, trail=True)],
        lines=[*beam, Line(radius * np.cos(circle), radius * np.sin(circle), RED, 4),
               Line(np.array([-200.0, 0]), np.array([b, b]), BLUE, 1, dash=True),
               Line(np.array([-200.0, 200]), np.zeros(2), BLUE, 1, dash=True)],
        curves=[Curve("угол рассеяния, °", angles, x=bs)], curve_axis="прицельный параметр b, фм", marker=b,
        note="Частица подошла вплотную к ядру: здесь уже действуют ядерные силы, и чисто кулоновский расчёт неточен."
        if closest < touch else "Красный кружок — ядро в масштабе. Серые линии — частицы той же энергии с другими b.",
        view=((-200, 200), (-110, 110)), playback=5,
    )


VOLUME, SURFACE, CHARGE, SYMMETRY, PAIRING = 15.75, 17.8, 0.711, 23.7, 11.18  # MeV


def weizsacker(a, z):
    """Binding energy in MeV by the semi-empirical formula; works with arrays."""
    a, z = np.asarray(a, float), np.asarray(z, float)
    odd_z, odd_n = np.mod(z, 2) == 1, np.mod(a - z, 2) == 1
    pair = np.where(odd_z & odd_n, -1, np.where(odd_z | odd_n, 0, 1))
    return (VOLUME * a - SURFACE * a ** (2 / 3) - CHARGE * z * (z - 1) / a ** (1 / 3)
            - SYMMETRY * (a - 2 * z) ** 2 / a + PAIRING * pair / np.sqrt(a))


def stable_charge(a):
    """Charge of the isobar with the largest binding energy, pairing aside."""
    a = np.asarray(a, float)
    return (4 * SYMMETRY + CHARGE / a ** (1 / 3)) / (8 * SYMMETRY / a + 2 * CHARGE / a ** (1 / 3))


# Measured binding energy per nucleon, MeV: ⁴He, ⁹Be, ¹²C, ¹⁶O, ²⁷Al, ⁴⁰Ca, ⁵⁶Fe, ⁸⁴Kr, ¹²⁰Sn, ²⁰⁸Pb, ²³⁸U.
MEASURED = np.array([[4, 7.07], [9, 6.46], [12, 7.68], [16, 7.98], [27, 8.33], [40, 8.55], [56, 8.79],
                     [84, 8.72], [120, 8.50], [208, 7.87], [238, 7.57]])
ISOTOPE_N, ISOTOPE_Z = np.meshgrid(np.arange(0, 171), np.arange(1, 116))
with np.errstate(invalid="ignore"):
    ISOTOPE_MAP = np.clip(weizsacker(ISOTOPE_N + ISOTOPE_Z, ISOTOPE_Z) / (ISOTOPE_N + ISOTOPE_Z), 5, 9)


def binding_energy(p) -> Run:
    """Chart of nuclides painted by the binding energy per nucleon."""
    a, z = int(p["A"]), int(p["Z"])
    best = float(stable_charge(a))
    total = float(weizsacker(a, z)) if z <= a else -1.0
    exists = total > 0
    masses = np.arange(4, 261)
    line = np.array([1.0, 280.0])
    zs = np.clip(a - np.array([0.0, 170.0]), 0, 116)
    path = stable_charge(masses)
    note = (f"Для A = {a} формула даёт наибольшую энергию связи около Z₀ = {comma(best, 1)}. "
            "Голубая линия — ядра с этим же A, зелёная — дно долины стабильности.")
    if z > a:
        note = "Протонов не может быть больше, чем нуклонов. Уменьшите Z."
    elif not exists:
        note = "Энергия связи отрицательна: такое ядро не может существовать."
    return Run(
        STILL, {"B": total if exists else None, "eps": total / a if exists else None,
                "dZ": z - best if z <= a else None},
        bodies=[Body(STILL + max(a - z, 0), STILL + z, YELLOW, 14)],
        lines=[Line(masses - path, path, GREEN, 3), Line(a - zs, zs, BLUE, 1),
               Line(line, line, WHITE, 1, dash=True)],
        heatmaps=[Heatmap(ISOTOPE_MAP, (-0.5, 170.5), (0.5, 115.5), (5, 9))],
        labels=[Label("N = Z", 100, 109, WHITE)],
        curves=[Curve("удельная энергия по формуле, МэВ", weizsacker(masses, path) / masses
                      - PAIRING * pair_of(masses, path) / masses**1.5, x=masses.astype(float)),
                Curve("измеренные значения", MEASURED[:, 1], YELLOW, MEASURED[:, 0], points=True)],
        curve_axis="массовое число A", marker=a, note=note, view=((-0.5, 170.5), (0, 116)),
    )


def pair_of(a, z):
    """Pairing sign used by ``weizsacker``: subtracting it leaves a smooth curve."""
    odd_z, odd_n = np.mod(z, 2) == 1, np.mod(a - z, 2) == 1
    return np.where(odd_z & odd_n, -1, np.where(odd_z | odd_n, 0, 1))


BETA, DECAY = 0.0065, 0.08  # share of delayed neutrons of ²³⁵U; one averaged group, 1/s


def kinetics(rho: float, life: float, beta: float) -> tuple[float, float, float]:
    """Roots of the point-reactor equations and the weight of the slow one.

    dn/dt = (ρ − β)/Λ·n + λC, dC/dt = β/Λ·n − λC, start from the steady state.
    Returns ``(slow, fast, share)`` with n = share·exp(slow·t) + (1 − share)·exp(fast·t).
    """
    if beta == 0:
        return rho / life, -1.0, 1.0
    trace = (rho - beta) / life - DECAY
    root = math.sqrt(trace**2 + 4 * rho * DECAY / life)
    # The product of the roots is −ρλ/Λ; dividing keeps the small root accurate.
    fast = (trace - root) / 2
    slow = -rho * DECAY / life / fast
    return slow, fast, (rho / life - fast) / (slow - fast)


def reactor(p) -> Run:
    """Power of a reactor after a small step of the multiplication factor."""
    k, life = p["k"], p["life"] / 1000
    beta = BETA if p["delayed"] else 0.0
    rho = 0.0 if abs(k - 1) < 1e-9 else (k - 1) / k
    slow, fast, share = kinetics(rho, life, beta)
    limit = 60.0
    if slow > 0:
        limit = min(limit, math.log(10 / min(share, 5)) / slow)
    elif slow < 0:
        limit = min(limit, math.log(50) / -slow)
    t = np.linspace(0, limit, 500)
    power = share * np.exp(slow * t) + (1 - share) * np.exp(np.maximum(fast * t, -700))
    prompt = np.exp(np.clip(rho / life * t, -50, 50))
    curves = [Curve("мощность P/P₀", power, YELLOW)]
    if beta:
        curves.append(Curve("если бы все нейтроны были мгновенными", np.where(prompt <= 10, prompt, np.nan), RED))
    random = np.random.default_rng(4)
    count = 500
    phase, start = random.uniform(0, 2 * np.pi, (2, count)), random.uniform(0.04, 0.96, (2, count))
    turns = random.uniform(4, 12, (2, count))
    s = np.linspace(0, 1, len(t))[:, None]
    shown = np.arange(count) < 45 * power[:, None]
    x = np.where(shown, 4 * start[0] + 0.12 * np.sin(2 * np.pi * turns[0] * s + phase[0]), -50)
    y = np.where(shown, 2 * start[1] + 0.07 * np.sin(2 * np.pi * turns[1] * s + phase[1]), -50)
    # Deeper rods mean a smaller multiplication factor; the scale is illustrative.
    depth = 1.0 - 160 * (k - 1)
    rods = [Line(np.full(2, c), np.array([2.7, 2 - depth]), VIOLET, 6) for c in (0.8, 1.6, 2.4, 3.2)]
    fuel = [Line(np.full(2, c), np.array([0.05, 1.95]), "#33547f", 5) for c in np.arange(0.4, 3.8, 0.4)
            if min(abs(c - q) for q in (0.8, 1.6, 2.4, 3.2)) > 0.1]
    state = ("Подкритический реактор: цепная реакция затухает." if rho < 0 else
             "Надкритический реактор: мощность растёт." if rho > 0 else
             "Критический реактор: мощность постоянна.")
    return Run(
        t, {"rho": 1000 * rho, "T": 1 / slow if rho else None, "P": power[-1]},
        lines=[*fuel, *rods, Line(np.array([0.0, 0, 4, 4]), np.array([2.0, 0, 0, 2]), WHITE, 3)],
        clouds=[Cloud(x, y, YELLOW, 5)],
        labels=[Label("регулирующие стержни", 2, 2.85, VIOLET)],
        curves=curves,
        note=state + " Число точек пропорционально мощности, глубина стержней показана условно.",
        view=((-0.6, 4.6), (-0.15, 3)), playback=7,
    )


SAMPLES = (("Серебро-110", 24.6), ("Радон-220", 55.6), ("Барий-137m", 153.0))


def decay(p) -> Run:
    """Independent random decays; the same number of the run repeats the same history."""
    half_life, count, end = p["T"], int(p["N0"]), p["t"]
    lifetimes = np.random.default_rng(1000 + int(p["seed"])).exponential(half_life / math.log(2), count)
    t = np.linspace(0, end, 300)
    left = count - np.searchsorted(np.sort(lifetimes), t, side="right")
    columns = math.ceil(math.sqrt(2.2 * count))
    i = np.arange(count)
    x, y = (i % columns + 0.5) / columns * 2.2, (i // columns + 0.5) / columns * 2.2
    alive = lifetimes > t[:, None]
    fit = count * np.exp(-math.log(2) * t / half_life)
    size = 5 if count > 1000 else 8 if count > 300 else 12
    return Run(
        t, {"N": float(left[-1]), "D": float(count - left[-1])},
        clouds=[Cloud(x, y, "#33425c", size), Cloud(np.where(alive, x, -50), np.where(alive, y, -50), YELLOW, size)],
        curves=[Curve("осталось ядер", left.astype(float), YELLOW),
                Curve("среднее по многим опытам", fit, BLUE)],
        note="Жёлтые ядра ещё целы, серые распались. Какое ядро распадётся следующим, предсказать нельзя.",
        view=((-0.05, 2.25), (-0.05, 1.1)), playback=5,
    )


# Momentum in GeV/c, charge, mass in GeV/c².
TRACKS = ((0.5, 1, 0.1396), (0.6, 1, 0.4937), (1.0, 1, 0.9383), (1.4, -1, 0.4937), (3.0, -1, 0.1057))
EVENTS = tuple((f"Событие {i}", i) for i in range(1, len(TRACKS) + 1))
OUTER = 1.0  # radius of the detector, m


def tracker(p) -> Run:
    """Charged particle in the uniform field of a cylindrical detector."""
    momentum, charge, mass = TRACKS[int(p["event"]) - 1]
    field = p["B"]
    radius = momentum / (0.299792458 * field)
    beta = momentum / math.hypot(momentum, mass)
    leaves = 2 * radius > OUTER
    length = 2 * radius * math.asin(OUTER / (2 * radius)) if leaves else 2 * math.pi * radius
    path = np.linspace(0, length * (1.25 if leaves else 1), 400)

    def position(s):
        return radius * np.sin(s / radius), -charge * radius * (1 - np.cos(s / radius))

    x, y = position(path)
    circle = np.linspace(0, 2 * math.pi, 121)
    layers = np.arange(0.2, 1.01, 0.2)
    crossed = layers[layers < 2 * radius]
    hits = 2 * radius * np.arcsin(crossed / (2 * radius))
    hx, hy = position(hits)
    if not leaves:
        hx, hy = np.concatenate([hx, position(length - hits)[0]]), np.concatenate([hy, position(length - hits)[1]])
    fields = np.linspace(0.2, 4, 200)
    radii = momentum / (0.299792458 * fields)
    with np.errstate(invalid="ignore"):
        bend = 1000 * (radii - np.sqrt(radii**2 - OUTER**2 / 4))
    end = position(length)
    chord = [Line(np.array([0, end[0]]), np.array([0, end[1]]), VIOLET, 1, dash=True)] if leaves else []
    return Run(
        path / (beta * LIGHT / 1000),
        {"R": radius, "s": 1000 * (radius - math.sqrt(radius**2 - OUTER**2 / 4)) if leaves else None,
         "l": length if leaves else None, "t": length / (beta * LIGHT / 1000) if leaves else None},
        bodies=[Body(x, y, YELLOW, 12, trail=True)],
        lines=[*(Line(r * np.cos(circle), r * np.sin(circle), BLUE if r > 0.99 else GREY, 3 if r > 0.99 else 1)
                 for r in layers), *chord],
        clouds=[Cloud(hx, hy, GREEN, 9)],
        labels=[Label("B — на нас", -1.35, 0.95, BLUE)],
        curves=[Curve("прогиб трека, мм", bend, x=fields)], curve_axis="индукция B, Тл", marker=field,
        note="Зелёные точки — сигналы слоёв детектора. Фиолетовая хорда соединяет концы дуги, от неё измеряют прогиб."
        if leaves else "Поле свернуло траекторию в кольцо: частица не дошла до внешнего слоя. Уменьшите индукцию.",
        view=((-1.75, 1.75), (-1.1, 1.1)), playback=4,
    )


EXPERIMENTS = (
    Experiment(
        "nuclear.atom",
        "Проследить, как альфа-частица отклоняется вблизи ядра, и по отклонениям найти заряд ядра.",
        ("Выберите «Мишень»: золото, «Энергия частицы» 5 МэВ, «Прицельный параметр» 20 фм. Нажмите "
         "«Запустить» и сравните след частицы с пунктиром.",
         "Запишите в журнал шесть измерений: прицельный параметр 5, 10, 20, 30, 50 и 80 фм при энергии 5 "
         "МэВ.",
         "В журнале постройте tg(θ/2) от 1/b. Умножьте наклон на энергию 5 и разделите на 1,44 — получится"
         " заряд ядра Z.",
         "Поставьте b = 0 и посмотрите r мин при энергии 3, 5 и 8 МэВ.",
         "Верните b = 20 фм, 5 МэВ и замените золото алюминием. Сравните угол θ."),
        (Quantity("b", "b", "фм"), Quantity("E", "E", "МэВ"), Quantity("theta", "θ", "°", 0.01),
         Quantity("tan", "tg(θ/2)", "", 0.01), Quantity("rmin", "r мин", "фм", 0.01)),
        "Почему большинство частиц пролетает почти прямо, а некоторые отскакивают назад? Что это говорит о размерах ядра?",
        (("b", "1/x"), ("tan", "x")),
        (Parameter("Z", "Мишень", "", 0, 1, 79, 1, TARGETS),
         Parameter("E", "Энергия частицы", "МэВ", 3, 8, 5, 0.5),
         Parameter("b", "Прицельный параметр", "фм", 0, 100, 20, 1)),
        rutherford, axis_labels=("x, фм", "y, фм"),
        scene=(
            "Красное кольцо в центре — ядро в правильном масштабе. Жёлтая точка — альфа-частица, за ней "
            "остаётся след. Верхний голубой пунктир показывает, куда она летела бы без ядра, нижний "
            "проходит через центр ядра. Серые линии — пути других таких же частиц.\n\nНа нижнем графике — "
            "угол отклонения при разных прицельных параметрах. Белая вертикальная линия отмечает ваш."
        ),
        idea=(
            "Альфа-частица и ядро заряжены положительно и отталкиваются. Прицельный параметр b — на каком "
            "расстоянии от центра прошла бы частица, если бы летела прямо. Чем меньше b, тем сильнее "
            "поворот.\n\nИз закона Кулона следует tg(θ/2) = 1,44·Z/(E·b), если b в фм, E в МэВ. Поэтому "
            "график tg(θ/2) от 1/b — прямая через нуль, а по наклону находят заряд ядра Z."
        ),
        explanation=(
            "Для золота при 5 МэВ наклон равен 22,75 фм, отсюда Z = 22,75·5/1,44 = 79. При b = 5 фм "
            "частица поворачивает на 155°, при 80 фм — только на 32°. Алюминий с Z = 13 при b = 20 фм "
            "отклоняет её на 21° вместо 97°.\n\nПри лобовом ударе частица останавливается в 45,5 фм от центра"
            " золота, а при 8 МэВ — в 28 фм. Радиус ядра около 7 фм, атом же больше в десятки тысяч раз. "
            "Поэтому большинство частиц проходит далеко от ядер и летит почти прямо, а назад отскакивают "
            "редкие, попавшие почти точно в ядро.\n\nНе думайте, что частица отскочила от поверхности: её "
            "развернуло электрическое поле."
        ),
    ),
    Experiment(
        "nuclear.binding-energy",
        "Исследовать карту атомных ядер: какие ядра связаны прочнее всего и почему.",
        ("Поставьте «Массовое число A» 56 и «Число протонов Z» 26 — это железо. Прочтите E св и E св/A.",
         "Поставьте A = 125 и запишите в журнал восемь измерений: Z = 44, 46, 48, 50, 52, 54, 56, 58.",
         "В журнале постройте E св от (Z − Z₀)²: оси «x²» и «x» уже выбраны. Прямая должна идти вниз.",
         "Сравните E св/A для пар A и Z: 20 и 10, 56 и 26, 120 и 50, 238 и 92.",
         "Поставьте A = 4, Z = 2 (гелий). Сравните E св/A с измеренным значением 7,07 МэВ — это первая "
         "жёлтая точка на нижнем графике."),
        (Quantity("A", "A"), Quantity("Z", "Z"), Quantity("dZ", "Z − Z₀"),
         Quantity("B", "E св", "МэВ", 0.0005), Quantity("eps", "E св/A", "МэВ", 0.0005)),
        "При каких A удельная энергия связи наибольшая? Почему энергия выделяется и при делении тяжёлых ядер, и при слиянии лёгких?",
        (("dZ", "x²"), ("B", "x")),
        (Parameter("A", "Массовое число A", "", 4, 260, 56, 1),
         Parameter("Z", "Число протонов Z", "", 1, 115, 26, 1)),
        binding_energy, axis_labels=("число нейтронов N", "число протонов Z"),
        scene=(
            "Это карта ядер: по горизонтали число нейтронов N, по вертикали число протонов Z. Чем светлее "
            "место, тем прочнее ядро. Жёлтая точка — выбранное ядро. Зелёная линия идёт по самым прочным "
            "ядрам, тонкая голубая соединяет ядра с тем же A, белый пунктир — N = Z.\n\nНа нижнем графике "
            "энергия связи на один нуклон: голубая линия — формула, жёлтые точки — измерения, белая "
            "вертикальная линия — ваше A."
        ),
        idea=(
            "Энергия связи — это энергия, нужная, чтобы разобрать ядро на протоны и нейтроны. Чем больше "
            "её приходится на один нуклон, тем прочнее ядро.\n\nПри одном и том же A прочнее всего ядро с "
            "некоторым Z₀. Лишние протоны или лишние нейтроны уменьшают энергию связи пропорционально (Z −"
            " Z₀)². Поэтому её график от (Z − Z₀)² — прямая с отрицательным наклоном."
        ),
        explanation=(
            "Для A = 125 наклон равен −0,90 МэВ, а сдвиг — 1063 МэВ: это наибольшая энергия связи. Уход на"
            " 5 протонов от Z₀ = 52,7 стоит около 22 МэВ.\n\nНа один нуклон приходится 8,14 МэВ при A = 20, "
            "8,85 при A = 56, 8,55 при A = 120 и 7,62 при A = 238. Наибольшие значения — у ядер с A около "
            "56–62. Поэтому энергию даёт и слияние лёгких ядер, и деление тяжёлых: в обоих случаях нуклоны"
            " оказываются связаны прочнее.\n\nДля гелия-4 формула даёт 5,71 МэВ вместо 7,07: она описывает "
            "ядро как каплю и не годится для самых лёгких ядер. Не путайте полную энергию связи с "
            "удельной."
        ),
    ),
    Experiment(
        "nuclear.fission-fusion",
        "Выяснить, как мощность реактора зависит от коэффициента размножения и зачем нужны запаздывающие нейтроны.",
        ("Поставьте «Коэффициент размножения k» 1, «Время жизни мгновенного нейтрона» 0,1 мс, "
         "«Запаздывающие нейтроны» — учтены. Нажмите «Запустить»: мощность не меняется.",
         "Запишите в журнал пять измерений: k = 1,0005; 1,001; 1,0015; 1,002 и 1,003.",
         "В журнале постройте T от 1/ρ: оси уже выбраны. Наклон равен 1000·β/λ, сдвиг равен −1/λ. Найдите "
         "λ и β.",
         "Поставьте k = 0,997. Найдите на графике быстрый скачок вниз и медленный спад.",
         "Поставьте k = 1,001 и отключите запаздывающие нейтроны. Сравните период T с прежним."),
        (Quantity("k", "k"), Quantity("rho", "ρ", "10⁻³"), Quantity("T", "T", "с", 0.01),
         Quantity("P", "P/P₀ в конце", "", 0.01)),
        "Во сколько раз запаздывающие нейтроны увеличивают период при k = 1,001? Почему без них управлять реактором было бы нельзя?",
        (("rho", "1/x"), ("T", "x")),
        (Parameter("k", "Коэффициент размножения k", "", 0.995, 1.005, 1.001, 0.0005),
         Parameter("life", "Время жизни мгновенного нейтрона", "мс", 0.1, 1, 0.1, 0.1),
         Parameter("delayed", "Запаздывающие нейтроны", "", 0, 1, 1, 1,
                   (("Учтены, β = 0,0065", 1), ("Отключены", 0)))),
        reactor, equal_axes=False, axis_labels=("ширина активной зоны, м", "высота, м"),
        scene=(
            "Белый контур — активная зона реактора, тёмно-синие полосы — топливо, фиолетовые сверху — "
            "регулирующие стержни. Чем больше k, тем выше они подняты. Жёлтые точки — нейтроны: чем больше"
            " мощность, тем их больше.\n\nНа нижнем графике жёлтая линия — мощность относительно начальной, "
            "красная — какой она была бы без запаздывающих нейтронов. Белая вертикальная линия показывает "
            "текущее время."
        ),
        idea=(
            "Если каждое деление вызывает в среднем ровно одно новое, k = 1 и мощность постоянна. "
            "Реактивность ρ = (k − 1)/k показывает отличие от этого режима, период T — за какое время "
            "мощность меняется в e ≈ 2,7 раза.\n\nБольшинство нейтронов вылетает сразу, но доля β = 0,0065 "
            "запаздывает на секунды. При малых ρ период почти точно равен T = β/(ρλ) − 1/λ: график T от "
            "1/ρ — прямая."
        ),
        explanation=(
            "Наклон равен 81,3 с (ρ в тысячных), сдвиг −12,5 с. Отсюда λ = 0,08 1/с и β = 0,0065. При k = "
            "1,0005 период 150 с, при 1,001 — 69 с, при 1,003 — 15 с.\n\nБез запаздывающих нейтронов при k = "
            "1,001 период всего 0,1 с, почти в 700 раз меньше. За секунду мощность выросла бы в 20 тысяч "
            "раз: стержни не успели бы сработать.\n\nПри k = 0,997 мощность сразу падает до 0,68, потому что "
            "мгновенных нейтронов становится меньше, а затем спадает с периодом 40 с: ещё вылетают "
            "запаздывающие. Минус у T означает спад.\n\nМодель не учитывает нагрев топлива, который в "
            "настоящем реакторе тоже меняет k."
        ),
    ),
    Experiment(
        "nuclear.decays",
        "Измерить период полураспада по числу уцелевших ядер и увидеть случайность распада.",
        ("Выберите «Образец»: радон-220, «Ядер в начале» 1000, «Время наблюдения» 60 с, «Номер опыта» 1. "
         "Нажмите «Запустить» и следите, в каком порядке гаснут точки.",
         "Запишите N для времени наблюдения 20, 40, 60, 80, 100 и 120 с.",
         "В журнале постройте ln N от t. Разделите 0,693 на величину наклона без знака — это период "
         "полураспада.",
         "Верните 60 с и посмотрите N для номеров опыта от 1 до 6. Сравните разброс с √N.",
         "Удалите записи, поставьте 100 ядер, номер опыта 1 и повторите шесть измерений. Сравните период с"
         " прежним."),
        (Quantity("t", "t", "с"), Quantity("N0", "N₀"), Quantity("N", "N"), Quantity("D", "распалось")),
        "Чему равен период полураспада образца и как точность зависит от числа ядер?",
        (("t", "x"), ("N", "ln x")),
        (Parameter("T", "Образец", "", 0, 1, 55.6, 1, SAMPLES),
         Parameter("N0", "Ядер в начале", "", 100, 2000, 1000, 100),
         Parameter("t", "Время наблюдения", "с", 5, 300, 60, 5),
         Parameter("seed", "Номер опыта", "", 1, 30, 1, 1)),
        decay, axis_labels=("", ""),
        scene=(
            "Каждая точка — одно ядро. Жёлтые ядра ещё целы, тёмно-серые уже распались. Место точки на "
            "экране ничего не значит: ядра просто расставлены рядами.\n\nНа нижнем графике жёлтая ступенчатая"
            " линия — сколько ядер осталось в этом опыте, голубая — среднее по очень многим опытам. Белая "
            "вертикальная линия движется вместе со временем."
        ),
        idea=(
            "Нельзя предсказать, когда распадётся отдельное ядро, но для каждого вероятность распада за "
            "секунду одинакова. Поэтому за период полураспада T распадается в среднем половина оставшихся "
            "ядер.\n\nЧисло ядер убывает по закону N = N₀·exp(−λt). Логарифм превращает эту кривую в прямую: "
            "наклон ln N от t равен −λ, а T = 0,693/λ."
        ),
        explanation=(
            "В опыте № 1 с 1000 ядер радона наклон равен −0,0118 1/с, отсюда T = 58,5 с. Табличное "
            "значение 55,6 с; расхождение 5 % объясняется случайностью. Со 100 ядрами тот же расчёт даёт "
            "49 с — ошибка уже 12 %.\n\nПри 60 с в шести опытах остаётся от 457 до 488 ядер, а в среднем "
            "должно быть 473. Разброс обычно не больше √N ≈ 22. Относительная погрешность примерно 1/√N, "
            "поэтому чем больше ядер, тем точнее ответ: в 100 раз больше ядер — в 10 раз точнее.\n\nЧастая "
            "ошибка — ждать, что за два периода распадутся все ядра. Останется четверть: ядра не стареют. "
            "Для серебра T = 24,6 с, для бария 153 с."
        ),
    ),
    Experiment(
        "nuclear.detectors",
        "По кривизне трека в магнитном поле найти импульс частицы, а по времени пролёта — её массу.",
        ("Выберите «Запись детектора»: событие 1, «Индукция поля» 1 Тл. Нажмите «Запустить». Поле B "
         "направлено на вас: положительная частица отклоняется вниз, отрицательная вверх.",
         "Запишите в журнал пять измерений: B = 0,6; 0,8; 1; 1,5 и 2 Тл.",
         "В журнале постройте 1/R от B. Импульс p = 0,3/наклон, в ГэВ/c.",
         "По l и t из строки с B = 1 Тл найдите β = l/(0,2998·t), затем массу m = p·√(1/β² − 1).",
         "Сравните с таблицей масс: мюон 0,106, пион 0,140, каон 0,494, протон 0,938 ГэВ/c². Повторите для"
         " событий 2–5, удаляя старые записи."),
        (Quantity("event", "событие", named=True), Quantity("B", "B", "Тл"), Quantity("R", "R", "м", 0.005),
         Quantity("s", "прогиб", "мм", 0.005), Quantity("l", "l", "м", 0.001), Quantity("t", "t", "нс", 0.002)),
        "Какая частица пролетела? Почему импульс быстрых частиц измеряется хуже и почему для них трудно определить массу?",
        (("B", "x"), ("R", "1/x")),
        (Parameter("event", "Запись детектора", "", 0, 1, 1, 1, EVENTS),
         Parameter("B", "Индукция поля", "Тл", 0.4, 4, 1, 0.1)),
        tracker,
        scene=(
            "Вы смотрите на детектор с торца. Серые окружности — его слои, голубая — внешний слой. Частица"
            " вылетает из центра, жёлтая линия — её след. Зелёные точки — места, где слои её заметили. "
            "Фиолетовый пунктир — прямая от центра до выхода; от неё отсчитывают прогиб следа.\n\nНижний "
            "график показывает, как прогиб зависит от поля. Белая вертикальная линия отмечает выбранную "
            "индукцию."
        ),
        idea=(
            "Магнитное поле заворачивает заряженную частицу по окружности. Радиус R = p/(0,3·B), если p в "
            "ГэВ/c, B в Тл, R в метрах: чем больше импульс, тем прямее след.\n\nПоэтому график 1/R от B — "
            "прямая через нуль с наклоном 0,3/p. Импульс один ещё не говорит, какая это частица. Но если "
            "измерить и скорость, можно найти массу, а по ней узнать частицу."
        ),
        explanation=(
            "В событии 1 наклон 0,60, поэтому p = 0,5 ГэВ/c. За 3,517 нс пройдено 1,016 м, β = 0,963, "
            "масса 0,14 ГэВ/c²: это положительный пион. Событие 2 — каон K⁺ (p = 0,6), 3 — протон (p = 1),"
            " 4 — K⁻ (p = 1,4), 5 — отрицательный мюон (p = 3).\n\nСлед быстрой частицы почти прямой: в "
            "событии 5 прогиб при 1 Тл всего 12,5 мм против 77 мм в событии 1, и та же ошибка в "
            "миллиметрах важнее.\n\nУ мюона β = 0,9994. Погрешность времени 0,2 % больше отличия β от 1, "
            "поэтому масса определяется плохо, а под корнем может получиться отрицательное число. Это не "
            "ваша ошибка, а предел метода: повторите измерение и усредните время."
        ),
    ),
)

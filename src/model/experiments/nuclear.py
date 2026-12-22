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
        ("Запустите частицу с b = 20 фм и рассмотрите траекторию. Пунктир показывает, куда она летела бы без ядра.",
         "Запишите угол рассеяния для 5–6 значений b от 5 до 80 фм при одной энергии.",
         "Постройте график tg(θ/2) от 1/b. Наклон равен 1,44·Z/E, если b в фм, а E в МэВ. Найдите Z.",
         "Направьте частицу точно в центр (b = 0) и запишите наименьшее расстояние при разных энергиях.",
         "Замените золото алюминием и сравните отклонения."),
        (Quantity("b", "b", "фм"), Quantity("E", "E", "МэВ"), Quantity("theta", "θ", "°", 0.01),
         Quantity("tan", "tg(θ/2)", "", 0.01), Quantity("rmin", "r мин", "фм", 0.01)),
        "Почему большинство частиц пролетает почти прямо, а некоторые отскакивают назад? Что это говорит о размерах ядра?",
        (("b", "1/x"), ("tan", "x")),
        (Parameter("Z", "Мишень", "", 0, 1, 79, 1, TARGETS),
         Parameter("E", "Энергия частицы", "МэВ", 3, 8, 5, 0.5),
         Parameter("b", "Прицельный параметр", "фм", 0, 100, 20, 1)),
        rutherford, axis_labels=("x, фм", "y, фм"),
    ),
    Experiment(
        "nuclear.binding-energy",
        "Исследовать карту атомных ядер: какие ядра связаны прочнее всего и почему.",
        ("Выберите железо: A = 56, Z = 26. Запишите полную и удельную энергию связи.",
         "Установите A = 125 и меняйте Z от 44 до 60. Запишите энергию связи для 6–8 ядер.",
         "Постройте график E св от (Z − Z₀)²: для нечётного A получится прямая. Найдите её наклон.",
         "Двигайтесь вдоль зелёной долины стабильности: сравните A = 20, 60, 120 и 238.",
         "Сравните A = 4, Z = 2 с измеренной точкой на графике. Насколько ошибается формула?"),
        (Quantity("A", "A"), Quantity("Z", "Z"), Quantity("dZ", "Z − Z₀"),
         Quantity("B", "E св", "МэВ", 0.0005), Quantity("eps", "E св/A", "МэВ", 0.0005)),
        "При каких A удельная энергия связи наибольшая? Почему энергия выделяется и при делении тяжёлых ядер, и при слиянии лёгких?",
        (("dZ", "x²"), ("B", "x")),
        (Parameter("A", "Массовое число A", "", 4, 260, 56, 1),
         Parameter("Z", "Число протонов Z", "", 1, 115, 26, 1)),
        binding_energy, axis_labels=("число нейтронов N", "число протонов Z"),
    ),
    Experiment(
        "nuclear.fission-fusion",
        "Выяснить, как мощность реактора зависит от коэффициента размножения и зачем нужны запаздывающие нейтроны.",
        ("Установите k = 1,000 и убедитесь, что мощность постоянна.",
         "Запишите период T (время изменения мощности в e раз) для 5–6 значений k больше 1.",
         "Постройте график T от 1/ρ, где ρ = (k − 1)/k — реактивность. При ρ в единицах 10⁻³ наклон прямой равен 1000·β/λ, а отрезок на вертикальной оси равен −1/λ.",
         "Уменьшите k до 0,997. Почему мощность сначала падает скачком, а затем медленно?",
         "Отключите запаздывающие нейтроны при k = 1,001 и сравните период."),
        (Quantity("k", "k"), Quantity("rho", "ρ", "10⁻³"), Quantity("T", "T", "с", 0.01),
         Quantity("P", "P/P₀ в конце", "", 0.01)),
        "Во сколько раз запаздывающие нейтроны увеличивают период при k = 1,001? Почему без них управлять реактором было бы нельзя?",
        (("rho", "1/x"), ("T", "x")),
        (Parameter("k", "Коэффициент размножения k", "", 0.995, 1.005, 1.001, 0.0005),
         Parameter("life", "Время жизни мгновенного нейтрона", "мс", 0.1, 1, 0.1, 0.1),
         Parameter("delayed", "Запаздывающие нейтроны", "", 0, 1, 1, 1,
                   (("Учтены, β = 0,0065", 1), ("Отключены", 0)))),
        reactor, equal_axes=False, axis_labels=("ширина активной зоны, м", "высота, м"),
    ),
    Experiment(
        "nuclear.decays",
        "Измерить период полураспада по числу уцелевших ядер и увидеть случайность распада.",
        ("Выберите образец и запишите число уцелевших ядер N для 6–8 значений времени наблюдения t.",
         "Постройте график ln N от t. Проведите прямую: её наклон равен −λ.",
         "Вычислите период полураспада T = 0,693/λ и сравните с табличным: 24,6 с, 55,6 с или 153 с.",
         "При одних и тех же условиях смените номер опыта 5–6 раз. Насколько различаются N? Сравните разброс с √N.",
         "Повторите измерение с 100 ядрами. Как изменилась погрешность?"),
        (Quantity("t", "t", "с"), Quantity("N0", "N₀"), Quantity("N", "N"), Quantity("D", "распалось")),
        "Чему равен период полураспада образца и как точность зависит от числа ядер?",
        (("t", "x"), ("N", "ln x")),
        (Parameter("T", "Образец", "", 0, 1, 55.6, 1, SAMPLES),
         Parameter("N0", "Ядер в начале", "", 100, 2000, 1000, 100),
         Parameter("t", "Время наблюдения", "с", 5, 300, 60, 5),
         Parameter("seed", "Номер опыта", "", 1, 30, 1, 1)),
        decay, axis_labels=("", ""),
    ),
    Experiment(
        "nuclear.detectors",
        "По кривизне трека в магнитном поле найти импульс частицы, а по времени пролёта — её массу.",
        ("Выберите событие и определите знак заряда: поле направлено на вас.",
         "Меняйте индукцию от 0,6 до 2 Тл и запишите радиус трека R.",
         "Постройте график 1/R от B. Наклон равен 0,3/p, если p в ГэВ/c, B в Тл, R в метрах. Найдите импульс.",
         "По длине дуги l и времени пролёта t найдите скорость β = l/(ct), c = 0,2998 м/нс, затем массу m = p·√(1/β² − 1).",
         "Сравните массу с таблицей: μ — 0,106, π — 0,140, K — 0,494, p — 0,938 ГэВ/c²."),
        (Quantity("event", "событие"), Quantity("B", "B", "Тл"), Quantity("R", "R", "м", 0.005),
         Quantity("s", "прогиб", "мм", 0.005), Quantity("l", "l", "м", 0.001), Quantity("t", "t", "нс", 0.002)),
        "Какая частица пролетела? Почему импульс быстрых частиц измеряется хуже и почему для них трудно определить массу?",
        (("B", "x"), ("R", "1/x")),
        (Parameter("event", "Запись детектора", "", 0, 1, 1, 1, EVENTS),
         Parameter("B", "Индукция поля", "Тл", 0.4, 4, 1, 0.1)),
        tracker,
    ),
)

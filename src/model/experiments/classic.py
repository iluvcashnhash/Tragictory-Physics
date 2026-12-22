"""First experiments of the course: forces, liquids, throws, orbits, oscillations."""
import math

import numpy as np

from .core import (
    BLUE, G, GREY, STILL, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Label, Line,
    Parameter, Quantity, Run, integrate,
)
from .university import elliptic_k


def spring_shape(top: float, bottom: float, x: float = 0.0, width: float = 0.05,
                 turns: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Zigzag between two heights with straight ends."""
    y = np.linspace(top, bottom, 2 * turns + 4)
    zigzag = np.where(np.arange(len(y)) % 2, width, -width)
    zigzag[[0, 1, -2, -1]] = 0
    return x + zigzag, y


def hooke(p) -> Run:
    """Spring that stretches elastically up to a limit and yields beyond it."""
    k, force, limit = p["k"], p["F"], 0.2
    yield_force = k * limit

    def stretch(f):
        return np.where(f <= yield_force, f / k, limit + (f - yield_force) / (0.2 * k))

    x = float(stretch(force))
    forces = np.linspace(0, 40, 200)
    rest = -0.3
    return Run(
        STILL, {"x": x},
        bodies=[Body(STILL, STILL + rest - x, YELLOW, 24)],
        lines=[Line(np.array([-0.3, 0.3]), np.zeros(2), WHITE, 3), Line(*spring_shape(0, rest - x), BLUE),
               Line(np.array([-0.3, 0.3]), np.full(2, rest), dash=True)],
        curves=[Curve("сила F, Н", forces, x=stretch(forces))], curve_axis="удлинение x, м", marker=x,
        note="Пружина растянута сверх предела упругости и уже не вернётся к прежней длине."
        if force > yield_force else "Пунктир — конец нерастянутой пружины.",
        view=((-0.6, 0.6), (min(-0.9, rest - x - 0.1), 0.08)),
    )


SURFACES = (("Дерево по дереву", 0.4), ("Резина по асфальту", 0.8), ("Сталь по стали", 0.2),
            ("Сталь по льду", 0.03))


def friction(p) -> Run:
    """Block pulled by a constant force; resting friction may be a quarter larger."""
    mu, m, pull = p["mu"], p["m"], p["F"]
    normal = m * G
    moves = pull > 1.25 * mu * normal
    force = mu * normal if moves else pull
    a = (pull - force) / m
    t = np.linspace(0, 2, 200)
    x = a * t**2 / 2
    pulls = np.linspace(0, 400, 401)
    grip = np.where(pulls > 1.25 * mu * normal, mu * normal, pulls)
    span = max(2.0, 1.2 * x[-1])
    return Run(
        t, {"f": force, "a": a},
        bodies=[Body(x, 0 * t + 0.06 * span, YELLOW, 30)],
        lines=[Line(np.array([-0.1 * span, span]), np.zeros(2), WHITE)],
        curves=[Curve("сила трения, Н", grip, x=pulls)], curve_axis="сила тяги, Н", marker=pull,
        note="Тело скользит." if moves else "Тело покоится: трение покоя равно силе тяги.",
        view=((-0.1 * span, span), (-0.1 * span, 0.4 * span)), playback=2,
    )


LIQUIDS = (("Вода", 1000.0), ("Керосин", 800.0), ("Глицерин", 1260.0), ("Ртуть", 13600.0))


def vessel(level: float = 0.0, depth: float = 10.0) -> list[Line]:
    return [Line(np.array([-5, -5, 5, 5]), np.array([1, -depth, -depth, 1]), WHITE),
            Line(np.array([-5, 5]), np.full(2, level), BLUE)]


def liquid_pressure(p) -> Run:
    """Pressure of a resting liquid at the depth of a probe."""
    rho, h = p["rho"], p["h"]
    depths = np.linspace(0, 10, 50)
    pressure = rho * G * h / 1000
    rows = np.repeat(np.arange(0.5, 10), 12)
    return Run(
        STILL, {"p": pressure, "full": pressure + 101.325},
        bodies=[Body(STILL, STILL - h, YELLOW, 16)],
        lines=[*vessel(), Line(np.array([3.5, 3.5]), np.array([0, -h]), YELLOW, dash=True)],
        clouds=[Cloud(np.tile(np.linspace(-4.6, 4.6, 12), 10), -rows, "#2f5f9c", 4)],
        labels=[Label("h", 4.1, -h / 2, YELLOW)],
        curves=[Curve("давление жидкости, кПа", rho * G * depths / 1000, x=depths)],
        curve_axis="глубина, м", marker=h,
        note="Полное давление больше на атмосферное: 101,3 кПа.",
    )


def buoyancy(p) -> Run:
    """Weight in air, buoyant force and the immersed share of a cube."""
    rho, liquid, volume = p["body"], p["rho"], p["V"] / 1000
    weight = rho * volume * G
    share = min(1.0, rho / liquid)
    force = share * liquid * volume * G
    side = 10 * volume ** (1 / 3)
    floats = rho < liquid
    bottom = -share * side if floats else -8.0
    box_x = side * np.array([-0.5, 0.5, 0.5, -0.5, -0.5])
    box_y = bottom + side * np.array([0, 0, 1, 1, 0])
    volumes = np.linspace(0.5, 20, 50)
    return Run(
        STILL, {"P": weight, "F": force, "share": 100 * share},
        lines=[*vessel(), Line(box_x, box_y, YELLOW, 3)],
        labels=[Label("тело", 0, bottom + side / 2, YELLOW)],
        curves=[Curve("сила Архимеда, Н", share * liquid * G * volumes / 1000, x=volumes),
                Curve("сила тяжести, Н", rho * G * volumes / 1000, YELLOW, volumes)],
        curve_axis="объём тела, дм³", marker=p["V"],
        note="Тело плавает: вытесняет жидкость, вес которой равен его весу." if floats else
        "Тело не плотнее жидкости и остаётся на любой глубине." if rho == liquid else
        "Тело тонет: сила Архимеда меньше силы тяжести.",
        view=((-6, 6), (-10.5, 4)),
    )


PLANETS = (("Земля", 9.81), ("Луна", 1.62), ("Марс", 3.71), ("Венера", 8.87), ("Титан", 1.35))


def throw(p) -> Run:
    """Projectile without air resistance."""
    angle, v, g = math.radians(p["angle"]), p["v0"], p["g"]
    vx, vy = v * math.cos(angle), v * math.sin(angle)
    flight = 2 * vy / g
    t = np.linspace(0, flight, 300)
    x, y = vx * t, vy * t - g * t**2 / 2
    reach = v**2 * math.sin(2 * angle) / g
    angles = np.linspace(0, 90, 91)
    return Run(
        t, {"L": reach, "H": vy**2 / (2 * g), "t": flight},
        bodies=[Body(x, y, trail=True)],
        lines=[Line(np.array([0, v**2 / g]), np.zeros(2), WHITE), Line(x, y, BLUE, dash=True)],
        curves=[Curve("дальность, м", v**2 * np.sin(2 * np.radians(angles)) / g, x=angles)],
        curve_axis="угол броска, °", marker=p["angle"],
        note="Трагедия по вертикали: всё, что бросили вверх, вернулось туда же." if p["angle"] == 90 else "",
    )


def incline(p) -> Run:
    """Block on an inclined plane with dry friction."""
    angle, m, mu = math.radians(p["angle"]), p["m"], p["mu"]
    pull, normal = m * G * math.sin(angle), m * G * math.cos(angle)
    slides = pull > mu * normal
    force = mu * normal if slides else pull
    a = (pull - force) / m
    length = 2.0
    end = math.sqrt(2 * length / a) if a > 1e-9 else 2.0
    t = np.linspace(0, end, 200)
    s = a * t**2 / 2
    angles = np.linspace(0, 80, 161)
    slope = np.radians(angles)
    top = length * math.sin(angle)
    return Run(
        t, {"a": a, "N": normal, "f": force},
        bodies=[Body(s * math.cos(angle), top - s * math.sin(angle) + 0.07, YELLOW, 26)],
        lines=[Line(np.array([0, length * math.cos(angle), 0, 0]), np.array([top, 0, 0, top]), WHITE)],
        curves=[Curve("ускорение, м/с²", G * np.maximum(0, np.sin(slope) - mu * np.cos(slope)), x=angles)],
        curve_axis="угол наклона, °", marker=p["angle"],
        note="Тело скользит." if slides else "Трение удерживает тело на месте.",
        view=((-0.3, 2.3), (-0.2, 2.2)),
    )


EARTH_GM, EARTH_RADIUS = 398600.4, 6371.0  # km³/s², km


def satellite(p) -> Run:
    """Horizontal launch above the airless Earth: ellipse, circle, escape or fall."""
    r0, v = EARTH_RADIUS + p["h"], p["v"]
    circular = math.sqrt(EARTH_GM / r0)
    momentum = r0 * v
    parameter = momentum**2 / EARTH_GM
    shape = parameter / r0 - 1  # the launch point is an apsis; negative when it is the farthest
    far = 8 * r0
    theta = np.linspace(0, 2 * math.pi, 20001)
    denominator = 1 + shape * np.cos(theta)
    with np.errstate(divide="ignore"):
        r = np.where(denominator > 1e-9, parameter / np.maximum(denominator, 1e-9), np.inf)
    ends = np.nonzero((r < EARTH_RADIUS) | ((r > far) if shape >= 1 else False))[0]
    last = ends[0] if len(ends) else len(theta) - 1
    theta, r = theta[:last + 1], r[:last + 1]
    moments = np.concatenate([[0], np.cumsum((r[1:]**2 + r[:-1]**2) / 2 * np.diff(theta))]) / momentum
    t = np.linspace(0, moments[-1], 600)
    angle, radius = np.interp(t, moments, theta), np.interp(t, moments, r)
    circle = np.linspace(0, 2 * math.pi, 100)
    falls = bool(len(ends)) and shape < 1
    closed = shape < 1 and not falls
    kind = ("Спутник упал на Землю." if falls else "Скорость не меньше второй космической: тело не вернётся."
            if shape >= 1 else "Орбита замкнута.")
    return Run(
        t / 60, {"ratio": v / circular, "T": moments[-1] / 60 if closed else None,
                 "far": r.max() - EARTH_RADIUS if closed else None},
        bodies=[Body(radius * np.sin(angle) / 1000, radius * np.cos(angle) / 1000, YELLOW, 12, trail=True)],
        lines=[Line(EARTH_RADIUS / 1000 * np.cos(circle), EARTH_RADIUS / 1000 * np.sin(circle), BLUE, 3)],
        labels=[Label("Земля", 0, 0, BLUE)],
        curves=[Curve("высота, тыс. км", (radius - EARTH_RADIUS) / 1000)], curve_axis="t, мин",
        note=f"{kind} Круговая скорость на этой высоте {circular:.2f} км/с. Атмосфера не учтена.".replace(
            f"{circular:.2f}", f"{circular:.2f}".replace(".", ",")),
        playback=8,
    )


def spring_pendulum(p) -> Run:
    """Free oscillations with weak viscous friction."""
    m, k, beta, a = p["m"], p["k"], p["beta"], p["A"] / 100
    natural = math.sqrt(k / m)
    omega = math.sqrt(natural**2 - beta**2)
    t = np.linspace(0, 10, 1500)
    x = a * np.exp(-beta * t) * (np.cos(omega * t) + beta / omega * np.sin(omega * t))
    envelope = a * natural / omega * np.exp(-beta * t)
    shapes = np.array([spring_shape(0.6, y + 0.02, width=0.03)[1] for y in x])
    return Run(
        t, {"T": 2 * math.pi / omega, "w": omega},
        bodies=[Body(0 * t, x, YELLOW, 26)],
        lines=[Line(np.array([-0.2, 0.2]), np.full(2, 0.6), WHITE, 3),
               Line(np.tile(spring_shape(0.6, 0, width=0.03)[0], (len(t), 1)), shapes, BLUE),
               Line(np.array([-0.2, 0.2]), np.zeros(2), dash=True)],
        curves=[Curve("смещение, см", 100 * x, YELLOW), Curve("огибающая, см", 100 * envelope, GREY)],
        view=((-0.6, 0.6), (-0.25, 0.65)), playback=10,
        note="Пунктир — положение равновесия.",
    )


def thread_pendulum(p) -> Run:
    """Exact motion of a pendulum with any amplitude."""
    length, start = p["L"], math.radians(p["angle"])
    w0 = math.sqrt(G / length)
    period = 4 * elliptic_k(math.sin(start / 2)) / w0
    t = np.linspace(0, 3 * period, 1500)
    states = integrate(lambda s: np.array([s[1], -w0**2 * math.sin(s[0])]), np.array([start, 0.0]), t)
    x, y = length * np.sin(states[:, 0]), -length * np.cos(states[:, 0])
    amplitudes = np.linspace(1, 170, 100)
    periods = [4 * elliptic_k(math.sin(math.radians(a) / 2)) / w0 for a in amplitudes]
    return Run(
        t, {"T": period, "small": 2 * math.pi / w0},
        bodies=[Body(x, y, YELLOW, 22, trail=True)],
        lines=[Line(np.column_stack([0 * t, x]), np.column_stack([0 * t, y]), WHITE)],
        curves=[Curve("период, с", np.array(periods), x=amplitudes),
                Curve("формула малых углов, с", np.full(100, 2 * math.pi / w0), GREY, x=amplitudes)],
        curve_axis="угол отклонения, °", marker=p["angle"],
        note="Нить заменена лёгким стержнем, поэтому угол может быть больше 90°.",
        view=((-1.15 * length, 1.15 * length), (-1.15 * length, 1.15 * length)),
    )


def travelling_wave(p) -> Run:
    """Particles of a medium in a transverse or longitudinal wave."""
    speed, frequency, across = p["v"], p["nu"], p["kind"] == 0
    wave = speed / frequency
    t = np.linspace(0, 4 / frequency, 240)
    rest = np.linspace(0, 10, 81)
    shift = 0.35 * min(1, wave / 4) * np.sin(2 * math.pi * (frequency * t[:, None] - rest / wave))
    along = rest + (0 if across else 1) * shift
    x = np.tile(rest, (len(t), 1)) if across else along
    clouds = [Cloud(x, shift if across else np.full_like(shift, row), BLUE, 7)
              for row in ((0,) if across else (-0.4, 0, 0.4))]
    return Run(
        t, {"wave": wave},
        bodies=[Body(x[:, 40], shift[:, 40] if across else 0 * t, YELLOW, 14)], clouds=clouds,
        curves=[Curve("смещение жёлтой частицы, м", shift[:, 40], YELLOW)],
        view=((0, 10), (-1.5, 1.5)), playback=8,
        note="Жёлтая частица колеблется около своего места и не уходит вместе с волной.",
    )


EXPERIMENTS = (
    Experiment(
        "mechanics.hooke", "Определить жёсткость пружины и границу применимости закона Гука.",
        ("Выберите жёсткость и запишите удлинение для шести значений силы.",
         "Постройте график F от x. Наклон прямой равен жёсткости.",
         "Увеличивайте силу, пока точки не уйдут с прямой: это предел упругости.",
         "Повторите для другой пружины и сравните наклоны."),
        (Quantity("k", "k", "Н/м"), Quantity("F", "F", "Н"), Quantity("x", "x", "м", 0.01)),
        "Чему равна жёсткость? При каком удлинении закон Гука перестал выполняться?",
        (("x", "x"), ("F", "x")),
        (Parameter("k", "Жёсткость пружины", "Н/м", 40, 200, 100, 10),
         Parameter("F", "Растягивающая сила", "Н", 0, 40, 5, 1)),
        hooke, equal_axes=False, axis_labels=("", "м"),
    ),
    Experiment(
        "mechanics.friction", "Измерить коэффициент трения и отличить трение покоя от трения скольжения.",
        ("Выберите поверхности и массу 10 кг.",
         "Увеличивайте силу тяги, пока тело не сдвинется. Запишите силу трения до и после этого.",
         "Измерьте трение скольжения для пяти масс.",
         "Постройте график силы трения от массы. Наклон равен μg."),
        (Quantity("m", "m", "кг"), Quantity("F", "F тяги", "Н"), Quantity("f", "f трения", "Н", 0.02),
         Quantity("a", "a", "м/с²", 0.02)),
        "Чему равен коэффициент трения? Чему равна сила трения, пока тело неподвижно?",
        (("m", "x"), ("f", "x")),
        (Parameter("mu", "Поверхности", "", 0, 1, 0.4, 0.1, SURFACES),
         Parameter("m", "Масса тела", "кг", 1, 40, 10, 1),
         Parameter("F", "Сила тяги", "Н", 0, 400, 60, 5)),
        friction, equal_axes=False, axis_labels=("x, м", ""),
    ),
    Experiment(
        "mechanics.pascal", "Проверить, что давление жидкости растёт пропорционально глубине.",
        ("Выберите воду и запишите давление на шести глубинах.",
         "Постройте график p от h. Наклон равен ρg в кПа/м.",
         "Найдите по наклону плотность и сравните с табличной.",
         "Повторите для другой жидкости."),
        (Quantity("rho", "ρ", "кг/м³"), Quantity("h", "h", "м"), Quantity("p", "p жидкости", "кПа", 0.01),
         Quantity("full", "p полное", "кПа", 0.01)),
        "Какая плотность получилась? Почему полное давление на поверхности не равно нулю?",
        (("h", "x"), ("p", "x")),
        (Parameter("rho", "Жидкость", "", 0, 1, 1000.0, 1, LIQUIDS),
         Parameter("h", "Глубина", "м", 0, 10, 4, 0.5)),
        liquid_pressure, axis_labels=("", "м"),
    ),
    Experiment(
        "mechanics.archimedes", "Выяснить, от чего зависит выталкивающая сила.",
        ("Возьмите тело плотнее воды и запишите силу Архимеда для пяти объёмов.",
         "Постройте график силы от объёма. Наклон равен ρg, где ρ — плотность жидкости в кг/дм³.",
         "Измените плотность тела, оставив его тонущим. Изменилась ли сила?",
         "Найдите плотность, при которой тело всплывает, и измерьте погружённую часть."),
        (Quantity("body", "ρ тела", "кг/м³"), Quantity("rho", "ρ жидкости", "кг/м³"),
         Quantity("V", "V", "дм³"), Quantity("P", "P", "Н", 0.01), Quantity("F", "F Архимеда", "Н", 0.01),
         Quantity("share", "погружено", "%", 0.01)),
        "От каких величин зависит сила Архимеда, а от каких нет? Какая часть айсберга находится под водой?",
        (("V", "x"), ("F", "x")),
        (Parameter("body", "Плотность тела", "кг/м³", 100, 8000, 2700, 100),
         Parameter("V", "Объём тела", "дм³", 1, 20, 8, 1),
         Parameter("rho", "Жидкость", "", 0, 1, 1000.0, 1, LIQUIDS)),
        buoyancy, axis_labels=("", "дм"),
    ),
    Experiment(
        "mechanics.newton", "Проверить второй закон Ньютона для тела на наклонной плоскости.",
        ("Уберите трение и запишите ускорение для шести углов.",
         "Постройте график a от sin α. Наклон равен g.",
         "Измените массу: влияет ли она на ускорение?",
         "Включите трение и найдите угол, при котором тело начинает скользить."),
        (Quantity("angle", "α", "°"), Quantity("m", "m", "кг"), Quantity("mu", "μ"),
         Quantity("a", "a", "м/с²", 0.01), Quantity("N", "N", "Н", 0.01), Quantity("f", "f трения", "Н", 0.01)),
        "Чему равен наклон? Как связан угол начала скольжения с коэффициентом трения?",
        (("angle", "sin x°"), ("a", "x")),
        (Parameter("angle", "Угол наклона", "°", 0, 80, 20, 1), Parameter("m", "Масса", "кг", 0.5, 10, 2, 0.5),
         Parameter("mu", "Коэффициент трения", "", 0, 1, 0, 0.05)),
        incline,
    ),
    Experiment(
        "mechanics.gravitation", "Выяснить, как орбита зависит от скорости запуска.",
        ("Установите высоту 400 км и найдите скорость, при которой высота полёта не меняется.",
         "Увеличивайте скорость и записывайте период и наибольшую высоту.",
         "Найдите скорость, при которой тело уже не возвращается. Во сколько раз она больше круговой?",
         "Повторите для высоты 35 800 км. Чему равен период круговой орбиты?"),
        (Quantity("h", "h", "км"), Quantity("v", "v", "км/с"), Quantity("ratio", "v/v₁"),
         Quantity("T", "T", "мин", 0.005), Quantity("far", "h другой стороны", "км", 0.005)),
        "Чему равно отношение второй космической скорости к первой? Почему спутник на высоте 35 800 км висит над одной точкой экватора?",
        (("v", "x"), ("T", "x")),
        (Parameter("h", "Высота запуска", "км", 200, 40000, 400, 100),
         Parameter("v", "Скорость запуска", "км/с", 1, 12, 7.8, 0.05)),
        satellite, axis_labels=("тыс. км", "тыс. км"),
    ),
    Experiment(
        "mechanics.oscillations", "Проверить, как частота пружинного маятника зависит от массы и жёсткости.",
        ("Уберите затухание.", "Запишите период для шести масс.",
         "Постройте график T² от m. Наклон равен 4π²/k.",
         "Измените амплитуду: меняется ли период?",
         "Включите затухание и проследите за огибающей."),
        (Quantity("m", "m", "кг"), Quantity("k", "k", "Н/м"), Quantity("beta", "β", "1/с"),
         Quantity("A", "A", "см"), Quantity("T", "T", "с", 0.01), Quantity("w", "ω", "рад/с", 0.01)),
        "Какая жёсткость получилась из графика? Зависит ли период от амплитуды?",
        (("m", "x"), ("T", "x²")),
        (Parameter("m", "Масса груза", "кг", 0.1, 2, 0.5, 0.1),
         Parameter("k", "Жёсткость пружины", "Н/м", 10, 100, 40, 5),
         Parameter("beta", "Затухание β", "1/с", 0, 1.5, 0, 0.1),
         Parameter("A", "Начальное отклонение", "см", 2, 20, 10, 1)),
        spring_pendulum, equal_axes=False, axis_labels=("", "смещение, м"),
    ),
    Experiment(
        "mechanics.pendulums", "Определить ускорение свободного падения с помощью нитяного маятника.",
        ("Установите угол 5° и запишите период для шести длин.",
         "Постройте график T² от L. Наклон равен 4π²/g.",
         "Верните длину 1 м и увеличивайте угол до 90°.",
         "Сравните период с формулой малых углов."),
        (Quantity("L", "L", "м"), Quantity("angle", "θ₀", "°"), Quantity("T", "T", "с", 0.005),
         Quantity("small", "T малых углов", "с")),
        "Чему равно g? При каком угле ошибка формулы малых углов превышает 1 %?",
        (("L", "x"), ("T", "x²")),
        (Parameter("L", "Длина", "м", 0.2, 2, 1, 0.1),
         Parameter("angle", "Начальный угол", "°", 5, 170, 5, 5)),
        thread_pendulum,
    ),
    Experiment(
        "mechanics.wave-propagation", "Проверить связь скорости, частоты и длины волны.",
        ("Выберите поперечную волну и скорость 4 м/с.",
         "Запишите длину волны для шести частот.",
         "Постройте график λ от 1/ν. Наклон равен скорости волны.",
         "Переключите волну на продольную и найдите сгущения и разрежения."),
        (Quantity("v", "v", "м/с"), Quantity("nu", "ν", "Гц"), Quantity("wave", "λ", "м", 0.02)),
        "Что переносит волна, если частицы среды остаются на месте?",
        (("nu", "1/x"), ("wave", "x")),
        (Parameter("kind", "Вид волны", "", 0, 1, 0, 1, (("Поперечная", 0), ("Продольная", 1))),
         Parameter("v", "Скорость волны", "м/с", 1, 10, 4, 0.5),
         Parameter("nu", "Частота", "Гц", 0.5, 5, 1, 0.1)),
        travelling_wave, equal_axes=False, axis_labels=("x, м", ""),
    ),
    Experiment(
        "mechanics.ballistics", "Проверить зависимость дальности от угла и начальной скорости.",
        ("Установите скорость 25 м/с и запишите дальность для углов от 15° до 75°.",
         "Найдите пары углов с одинаковой дальностью.",
         "Установите 45° и измерьте дальность для пяти скоростей.",
         "Постройте график L от v₀². Наклон при 45° равен 1/g.",
         "Повторите бросок на Луне."),
        (Quantity("v0", "v₀", "м/с"), Quantity("angle", "α", "°"), Quantity("g", "g", "м/с²"),
         Quantity("L", "L", "м", 0.01), Quantity("H", "H", "м", 0.01), Quantity("t", "t", "с", 0.01)),
        "Чему равно g? Какие углы дают одинаковую дальность и почему?",
        (("v0", "x²"), ("L", "x")),
        (Parameter("angle", "Угол броска", "°", 5, 90, 45, 1),
         Parameter("v0", "Начальная скорость", "м/с", 5, 100, 25, 1),
         Parameter("g", "Планета", "", 0, 1, 9.81, 1, PLANETS)),
        throw,
    ),
)

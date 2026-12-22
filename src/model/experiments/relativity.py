"""Bench experiments for special and general relativity."""
import math

import numpy as np

from .core import (
    BLUE, GREEN, GREY, RED, STILL, VIOLET, WHITE, YELLOW, Body, Curve, Experiment, Label, Line,
    Parameter, Quantity, Run,
)

LIGHT = 0.299792458  # speed of light, m/ns
ELECTRON = 0.51099895  # rest energy, MeV
SUN_LENGTH = 1.476625  # GM/c² of the Sun, km
SUN_TIME = 4.925491e-6  # GM/c³ of the Sun, s
LIGHT_KM = 299792.458  # speed of light, km/s
MEGAPARSEC = 3.0856776e19  # km


def gamma(beta: float) -> float:
    return 1 / math.sqrt(1 - beta**2)


def light_clock(p) -> Run:
    """A light clock at rest beside an identical one that moves along its mirrors."""
    beta, arm = p["beta"], p["arm"]
    proper = 2 * arm / LIGHT
    tick = gamma(beta) * proper
    t = np.linspace(0, tick, 600)

    def height(period):
        phase = (t / period) % 1
        return arm * (1 - np.abs(1 - 2 * phase))

    shift = beta * LIGHT * t
    ride = beta * LIGHT * tick
    mirror = np.array([-0.35, 0.35]) * arm
    rest = -1.3 * arm
    flat = np.zeros((len(t), 2))
    lines = [Line(rest + mirror, np.full(2, level), GREY, 4) for level in (0, arm)]
    lines += [Line(shift[:, None] + mirror, flat + level, WHITE, 4) for level in (0, arm)]
    lines.append(Line(np.array([0, ride / 2, ride]), np.array([0, arm, 0]), GREY, 1, dash=True))
    return Run(
        t, {"T0": proper, "T": tick, "path": LIGHT * tick},
        bodies=[Body(np.full_like(t, rest), height(proper), BLUE, 14),
                Body(shift, height(tick), YELLOW, 14, trail=True)],
        lines=lines,
        curves=[Curve("покоящиеся часы: высота импульса, м", height(proper), BLUE),
                Curve("движущиеся часы: высота импульса, м", height(tick), YELLOW)],
        curve_axis="t, нс",
        note="Слева часы покоятся, справа такие же часы движутся. Показан один такт движущихся часов "
             "по времени лаборатории. Оба импульса летят с одной и той же скоростью c.",
        playback=8,
        view=((-1.9 * arm, max(3.2 * arm, ride + 0.6 * arm)), (-0.35 * arm, 1.35 * arm)),
    )


def boost(beta: float, x, t):
    """Coordinates (x′, t′) of an event in a frame moving along x; c = 1."""
    g = gamma(beta)
    return g * (x - beta * t), g * (t - beta * x)


def spacetime_diagram(p) -> Run:
    """An event seen from two inertial frames. Distances in light seconds, c = 1."""
    beta, x, t = p["beta"], p["x"], p["t"]
    g = gamma(beta)
    x1, t1 = boost(beta, x, t)
    interval = t**2 - x**2
    far = np.array([-40.0, 40.0])
    lines = [Line(far, 0 * far, GREY, 2), Line(0 * far, far, GREY, 2),
             Line(far, far, YELLOW, 1.5, dash=True), Line(far, -far, YELLOW, 1.5, dash=True)]
    for k in range(-6, 7):  # the grid of K′ in steps of two units
        if k:
            lines.append(Line(2 * k * g + beta * far, 2 * k * g * beta + far, "#33496f", 1))
            lines.append(Line(2 * k * g * beta + far, 2 * k * g + beta * far, "#33496f", 1))
    lines += [Line(far, beta * far, BLUE, 3), Line(beta * far, far, BLUE, 3)]
    if abs(interval) > 1e-9:
        s, turn = math.sqrt(abs(interval)), np.linspace(-4, 4, 201)
        for sign in (1, -1):
            wide, tall = s * np.sinh(turn), sign * s * np.cosh(turn)
            lines.append(Line(wide, tall, VIOLET, 1.5) if interval > 0 else Line(tall, wide, VIOLET, 1.5))
    on_x, on_t = (g * x1, g * beta * x1), (g * beta * t1, g * t1)
    lines.append(Line(np.array([on_x[0], x, on_t[0]]), np.array([on_x[1], t, on_t[1]]), GREEN, 2, dash=True))
    speeds = np.linspace(-0.8, 0.8, 161)
    seen_x, seen_t = np.transpose([boost(b, x, t) for b in speeds])
    kind = ("Интервал времениподобный: порядок событий O и A одинаков во всех системах."
            if interval > 1e-9 else
            "Интервал пространственноподобный: знак t′ зависит от скорости системы."
            if interval < -1e-9 else "Интервал светоподобный: событие A лежит на световом конусе.")
    return Run(
        STILL, {"x1": x1, "t1": t1, "s2": interval},
        bodies=[Body(np.array([x]), np.array([t]), YELLOW, 14),
                Body(np.array([on_x[0]]), np.array([on_x[1]]), GREEN, 9),
                Body(np.array([on_t[0]]), np.array([on_t[1]]), GREEN, 9)],
        lines=lines,
        labels=[Label("x′", 8.2, 8.2 * beta + (0.6 if beta >= 0 else -0.6), BLUE),
                Label("t′", 4.6 * beta + (0.6 if beta >= 0 else -0.6), 4.6, BLUE),
                Label("x", 8.2, -0.5 if beta >= 0 else 0.5, GREY),
                Label("t", -0.5 if beta >= 0 else 0.5, 4.6, GREY)],
        curves=[Curve("t′ события A, с", seen_t, BLUE, x=speeds),
                Curve("x′ события A, св. с", seen_x, GREEN, x=speeds)],
        curve_axis="V/c системы K′", marker=beta,
        note="Шаг сетки движущейся системы — 2 единицы. " + kind,
        view=((-9, 9), (-5.2, 5.2)),
    )


def energy_triangle(p) -> Run:
    """Energy, momentum and mass as sides of a right triangle."""
    beta, mass = p["beta"], p["particle"]
    g = gamma(beta)
    momentum, kinetic, classical = g * beta, g - 1, beta**2 / 2
    arc = np.linspace(0, math.pi / 2, 60)
    tilt = math.atan2(1, momentum)  # the hypotenuse leaves the lower right corner
    cut = momentum - math.cos(tilt), math.sin(tilt)
    speeds = np.linspace(0, 0.99, 300)
    exact = 1 / np.sqrt(1 - speeds**2)
    shown = speeds <= max(0.9, beta)
    high = max(1.6, momentum / 2.2)
    return Run(
        STILL,
        {"E": g * mass, "p": momentum * mass, "K": kinetic * mass, "K0": classical * mass},
        lines=[Line(np.array([0.0, 0]), np.array([0.0, 1]), GREEN, 4),
               Line(np.array([0, momentum]), np.array([0.0, 0]), BLUE, 4),
               Line(np.array([momentum, cut[0]]), np.array([0, cut[1]]), GREEN, 4),
               Line(np.array([cut[0], 0]), np.array([cut[1], 1]), YELLOW, 4),
               Line(momentum - np.cos(arc), np.sin(arc), GREY, 1.5, dash=True)],
        curves=[Curve("Eк, МэВ", (exact[shown] - 1) * mass, YELLOW, x=speeds[shown]),
                Curve("mv²/2, МэВ", speeds[shown] ** 2 / 2 * mass, RED, x=speeds[shown]),
                Curve("pc, МэВ", (exact * speeds)[shown] * mass, BLUE, x=speeds[shown])],
        curve_axis="v/c", marker=beta,
        labels=[Label("mc²", -0.16 * high, 0.5, GREEN), Label("pc", momentum / 2, -0.14 * high, BLUE)],
        note="Гипотенуза — полная энергия E. Её зелёная часть равна mc², жёлтая — кинетической энергии. "
             "Стороны даны в единицах mc².",
        view=((-0.4 * high, max(2.2 * high, momentum + 0.3 * high)), (-0.35 * high, high)),
    )


def constant_force(p) -> Run:
    """An electron accelerated from rest by a uniform electric field."""
    field, duration = p["field"], p["t"]
    rate = field * LIGHT / ELECTRON  # eE/(mc), 1/ns
    t = np.linspace(0, duration, 600)
    push = rate * t
    g = np.sqrt(1 + push**2)
    beta = push / g
    unit = LIGHT / rate
    # (γ − 1) = push²/(γ + 1) keeps accuracy at small speeds.
    x = unit * push**2 / (g + 1)
    newton, light = unit * push**2 / 2, LIGHT * t
    end = light[-1]
    naive = np.where(push <= 1.6, push, np.nan)
    tracks = [Line(np.array([0, end]), np.array([level, level]), "#33496f", 1) for level in (2, 1, 0)]
    return Run(
        t, {"beta": beta[-1], "x": x[-1], "K": field * x[-1], "tau": math.asinh(push[-1]) / rate},
        bodies=[Body(light, 0 * t + 2, WHITE, 12, trail=True),
                Body(x, 0 * t + 1, YELLOW, 18, trail=True),
                Body(newton, 0 * t, RED, 18, trail=True)],
        lines=tracks,
        labels=[Label("свет", 0.08 * end, 2.35), Label("электрон", 0.08 * end, 1.35, YELLOW),
                Label("по формуле a = F/m", 0.12 * end, 0.35, RED)],
        curves=[Curve("v/c электрона", beta, YELLOW), Curve("v/c по Ньютону", naive, RED),
                Curve("предел v = c", np.ones_like(t), GREY)],
        curve_axis="t, нс",
        note="Красная точка движется по классическому закону и может уйти за край установки, "
             "обогнав свет. Настоящий электрон света не обгоняет.",
        playback=8,
        view=((-0.03 * end, 1.05 * end), (-0.5, 2.8)),
    )


def schwarzschild_path(p_value: float, e: float, turns: float, points: int):
    """Bound geodesic r = p/(1 + e·cos χ) in units of the gravitational radius.

    Returns χ, the azimuth and the coordinate time. The equations are exact; see
    the energy equation (dr/dτ)² = ε² − (1 − 1/r)(1 + ℓ²/r²) with ε, ℓ expressed
    through the turning points.
    """
    chi = np.linspace(0, 2 * math.pi * turns, points)
    cos = np.cos(chi)
    root = np.sqrt(1 - (3 + e * cos) / p_value)
    azimuth_rate = 1 / root
    time_rate = (p_value**1.5 * math.sqrt(2 * ((1 - 1 / p_value) ** 2 - (e / p_value) ** 2))
                 / ((1 - (1 + e * cos) / p_value) * (1 + e * cos) ** 2 * root))
    step = chi[1] - chi[0]

    def primitive(rate):
        return np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2)]) * step
    return chi, primitive(azimuth_rate), primitive(time_rate)


def relativistic_orbit(p) -> Run:
    """Exact orbit in the Schwarzschild field with its turning periapsis."""
    latus, e, turns = p["p"], p["e"], 4
    chi, azimuth, clock = schwarzschild_path(latus, e, turns, 8001)
    turn = azimuth[-1] / turns - 2 * math.pi
    t = np.linspace(0, clock[-1], 2400)
    angle = np.interp(t, clock, azimuth)
    phase = np.interp(t, clock, chi)
    r = latus / (1 + e * np.cos(phase))
    circle = np.linspace(0, 2 * math.pi, 200)
    ellipse = latus / (1 + e * np.cos(circle))
    lines = [Line(ellipse * np.cos(circle), ellipse * np.sin(circle), GREY, 1.5, dash=True),
             Line(3 * np.cos(circle), 3 * np.sin(circle), RED, 1.5, dash=True),
             Line(np.cos(circle), np.sin(circle), VIOLET, 3)]
    nearest = latus / (1 + e)
    if e:
        ends = 2 * math.pi * np.arange(turns + 1) + turn * np.arange(turns + 1)
        lines += [Line(np.array([0, nearest * math.cos(a)]), np.array([0, nearest * math.sin(a)]), GREEN, 2)
                  for a in ends]
    return Run(
        t, {"dphi": math.degrees(turn) if e else None, "rmin": nearest, "rmax": latus / (1 - e)},
        bodies=[Body(r * np.cos(angle), r * np.sin(angle), YELLOW, 13, trail=True)],
        lines=lines,
        curves=[Curve("r / rg", r, YELLOW)],
        curve_axis="t далёких часов, единицы rg/c",
        note="Фиолетовая окружность — горизонт, красный пунктир — радиус 3rg, серый — эллипс Кеплера. "
             + ("Зелёные отрезки показывают последовательные перицентры." if e else
                "У круговой орбиты перицентра нет, поэтому измерять поворот нечем."),
        playback=16,
    )


def chirp_frequency(mass_time: float, tau):
    """Frequency of the wave (Hz) at time τ (s) before the merger."""
    return (5 / (256 * tau)) ** 0.375 * mass_time**-0.625 / math.pi


def inspiral(p) -> Run:
    """Two black holes spiral together; leading quadrupole approximation."""
    m1, m2, moment = p["m1"], p["m2"], p["tau"] / 1000
    total = (m1 + m2) * SUN_TIME
    chirp = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 * SUN_TIME
    distance = p["D"] * MEGAPARSEC / LIGHT_KM  # light seconds

    def separation(tau):
        return (256 / 5 * m1 * m2 * (m1 + m2) * SUN_TIME**3 * tau) ** 0.25

    def strain(tau):
        return 4 / distance * chirp ** (5 / 3) * (math.pi * chirp_frequency(chirp, tau)) ** (2 / 3)

    # The approximation is stopped at the separation 6GM/c².
    last = 5 * (6 * total) ** 4 / (256 * m1 * m2 * (m1 + m2) * SUN_TIME**3)
    tau = np.linspace(max(0.6, last + 0.2), last, 6000)
    phase = -2 * (tau / (5 * chirp)) ** 0.625  # GW phase; the orbit turns by half of it
    size = separation(tau) * LIGHT_KM / 100  # hundreds of kilometres
    lines, bodies = [], []
    circle = np.linspace(0, 2 * math.pi, 30)
    for own, other, side, color in ((m1, m2, 1, YELLOW), (m2, m1, -1, BLUE)):
        x = side * size * other / (m1 + m2) * np.cos(phase / 2)
        y = side * size * other / (m1 + m2) * np.sin(phase / 2)
        radius = 2 * own * SUN_LENGTH / 100
        lines.append(Line(x[::2, None] + radius * np.cos(circle), y[::2, None] + radius * np.sin(circle),
                          color, 3))
        bodies.append(Body(x[::2], y[::2], color, 6))
    known = moment >= last
    wave = strain(tau) * np.cos(phase) * 1e21
    limit = chirp_frequency(chirp, last)
    return Run(
        -tau[::2],
        {"f": chirp_frequency(chirp, moment) if known else None,
         "h": strain(moment) * 1e21 if known else None,
         "a": separation(moment) * LIGHT_KM if known else None},
        bodies=bodies, lines=lines,
        curves=[Curve("h·10²¹", wave[::2], GREEN)],
        curve_axis="время до слияния, с",
        note=("" if known else "В этот момент дыры уже ближе 6GM/c², и формула неприменима: увеличьте время. ")
             + f"Расчёт остановлен на частоте {limit:.0f} Гц. Массы даны для системы детектора.",
        playback=15,
    )


EXPERIMENTS = (
    Experiment(
        "relativity.postulates",
        "Проверить, как длительность такта движущихся часов зависит от их скорости.",
        ("Установите «Расстояние между зеркалами» 1,5 м и «Скорость часов v/c» 0. Нажмите «Запустить»: "
         "оба импульса идут в ногу. Запишите измерение.",
         "Ставьте скорость 0,2; 0,4; 0,6; 0,8 и 0,9 и записывайте такт T движущихся часов.",
         "Постройте график: по горизонтали v/c с преобразованием x², по вертикали T с преобразованием "
         "1/x².",
         "Разделите свободный член на модуль наклона: получится (v/c)², при котором 1/T² обращается в "
         "нуль.",
         "Для каждой строки разделите путь импульса на T. Одинаковые ли получились скорости?",
         "При скорости 0,6 поставьте расстояние между зеркалами 3 м и сравните отношение T/T₀ с прежним."),
        (Quantity("beta", "v/c"), Quantity("arm", "L", "м"), Quantity("T0", "T₀", "нс", 0.003),
         Quantity("T", "T", "нс", 0.003), Quantity("path", "путь импульса", "м", 0.003)),
        "При какой скорости прямая достигает нуля и что это значит? Зависит ли отношение T/T₀ от длины плеча?",
        (("beta", "x²"), ("T", "1/x²")),
        (Parameter("beta", "Скорость часов v/c", "", 0, 0.95, 0.6, 0.05),
         Parameter("arm", "Расстояние между зеркалами", "м", 0.3, 3, 1.5, 0.1)),
        light_clock,
        scene=("Двое одинаковых световых часов: в каждых импульс света бегает между двумя зеркалами. Слева "
               "часы покоятся, их зеркала серые, импульс голубой. Справа часы едут вправо, зеркала белые, "
               "импульс жёлтый и оставляет след; серый пунктир — его путь за один такт. Нижний график — высота "
               "обоих импульсов, белая черта — текущий момент."),
        idea=("Скорость света c одинакова для всех — это второй постулат. В движущихся часах импульс летит "
              "наискось, его путь длиннее, а скорость та же, поэтому такт дольше. По теореме Пифагора 1/T² = "
              "(1/T₀²)·(1 − v²/c²). График 1/T² от (v/c)² — прямая. Она начинается с 1/T₀² и доходит до нуля "
              "при v = c."),
        explanation=("Покоящиеся часы тикают за 10,0 нс. При v = 0,6c такт 12,5 нс, при 0,8c — 16,7 нс, при 0,9c — "
                     "23,0 нс. Свободный член и модуль наклона одинаковы, 0,00999 на нс², поэтому прямая доходит до "
                     "нуля при v/c = 1: часы, летящие со скоростью света, не сделали бы ни одного такта. Для тел с "
                     "массой это недостижимый предел.\n\n"
                     "Путь, делённый на T, всегда 0,300 м/нс — скорость света. Отношение T/T₀ при 0,6c равно 1,25 и "
                     "для плеча 1,5 м, и для 3 м: замедляется само время, а не устройство часов. Частая ошибка — "
                     "складывать скорость часов со скоростью света. Для наблюдателя, который едет с часами, такт "
                     "остаётся 10,0 нс."),
    ),
    Experiment(
        "relativity.lorentz",
        "Найти закон, по которому время события в движущейся системе зависит от его места.",
        ("Установите «Скорость системы V/c» 0,6 и «Время события A» 2 с.",
         "Ставьте «Координата события A» −4, −2, 0, 2 и 4 св. с и записывайте время t′. В исходной "
         "системе все эти события одновременны.",
         "Постройте график: по горизонтали x, по вертикали t′. Сравните наклон с −γV/c = −1,25 · 0,6.",
         "Поставьте x = 4 св. с и t = 2 с. Меняйте V/c от −0,6 до 0,6 и для трёх строк вычислите t′² − "
         "x′².",
         "Подберите V/c так, чтобы t′ стало равно нулю: в этой системе события O и A одновременны.",
         "Поставьте x = 2 св. с и t = 4 с. Можно ли теперь сделать t′ нулём?"),
        (Quantity("beta", "V/c"), Quantity("x", "x", "св. с"), Quantity("t", "t", "с"),
         Quantity("x1", "x′", "св. с", 0.003), Quantity("t1", "t′", "с", 0.003),
         Quantity("s2", "s²", "св. с²")),
        "Для каких событий A можно подобрать систему, где A происходит одновременно с O, а для каких нельзя?",
        (("x", "x"), ("t1", "x")),
        (Parameter("beta", "Скорость системы V/c", "", -0.8, 0.8, 0.4, 0.05),
         Parameter("x", "Координата события A", "св. с", -6, 6, 4, 0.5),
         Parameter("t", "Время события A", "с", -4, 4, 2, 0.5)),
        spacetime_diagram, axis_labels=("x, св. с", "t, с"),
        scene=("Карта событий: по горизонтали место, по вертикали время. Серые оси — наша система, голубые оси "
               "и бледная сетка — система K′, которая движется со скоростью V. Событие O в начале координат, "
               "событие A — жёлтая точка. Зелёный пунктир и зелёные точки показывают её координаты x′ и t′. "
               "Жёлтый пунктир — путь света, фиолетовая кривая — события с тем же интервалом от O. На нижнем "
               "графике — t′ и x′ при разных скоростях, белая черта — ваша."),
        idea=("Преобразования Лоренца говорят, что время события в другой системе зависит от его места: t′ = "
              "γ(t − Vx/c²). При одном и том же t получаем прямую t′ от x с наклоном −γV/c, если x измерять в "
              "световых секундах. Ненулевой наклон означает: одновременные в одной системе события не "
              "одновременны в другой. А комбинация t² − x² не меняется — это интервал s²."),
        explanation=("При V = 0,6c время t′ падает от 5,5 с (x = −4) до −0,5 с (x = 4): наклон −0,75, свободный член "
                     "2,5. Отрицательное t′ значит, что в системе K′ событие A произошло раньше O. Для x = 4, t = 2 "
                     "интервал t′² − x′² = −12 при любой скорости.\n\n"
                     "События O и A одновременны при V/c = t/x = 0,5. Так можно сделать, только если x больше t, то "
                     "есть свет не успевает пройти от O до A. При x = 2, t = 4 понадобилась бы скорость 2c, и "
                     "порядок событий у всех одинаков. Поэтому причина никогда не меняется местами со следствием. "
                     "Частая ошибка — читать x′ и t′ по перпендикулярам: их проводят параллельно голубым осям."),
    ),
    Experiment(
        "relativity.relativistic-energy",
        "Определить энергию покоя частицы по зависимости энергии от импульса.",
        ("Выберите частицу «Электрон». Ставьте «Скорость v/c» 0,3; 0,5; 0,7; 0,85 и 0,95 и записывайте "
         "измерения.",
         "Постройте график: по горизонтали pc, по вертикали E, для обеих осей выберите преобразование "
         "x².",
         "Запишите наклон. Извлеките корень из свободного члена — это энергия покоя mc² в МэВ.",
         "Двигайте скорость от 0,1 вверх по 0,01 и сравнивайте Eк с mv²/2. При какой скорости "
         "классическая формула ошибается на 10 %?",
         "Удалите старые строки журнала, выберите протон и повторите измерения."),
        (Quantity("particle", "mc²", "МэВ"), Quantity("beta", "v/c"), Quantity("p", "pc", "МэВ", 0.005),
         Quantity("E", "E", "МэВ", 0.005), Quantity("K", "Eк", "МэВ", 0.005),
         Quantity("K0", "mv²/2", "МэВ", 0.005)),
        "Почему наклон прямой одинаков для всех частиц? Как прошла бы прямая для частицы без массы?",
        (("p", "x²"), ("E", "x²")),
        (Parameter("particle", "Частица", "", 0, 1000, ELECTRON, 1, (
            ("Электрон, 0,511 МэВ", ELECTRON), ("Мюон, 105,66 МэВ", 105.658), ("Протон, 938,27 МэВ", 938.272))),
         Parameter("beta", "Скорость v/c", "", 0.01, 0.99, 0.8, 0.01)),
        energy_triangle, axis_labels=("pc / mc²", ""),
        scene=("Прямоугольный треугольник энергий. Зелёный вертикальный катет — энергия покоя mc², голубой "
               "горизонтальный — импульс pc, наклонная сторона — полная энергия E. Серая дуга отделяет на ней "
               "зелёную часть, равную mc²; оставшаяся жёлтая часть — кинетическая энергия. На нижнем графике — "
               "Eк (жёлтая), классическая mv²/2 (красная) и pc (голубая) при разных скоростях; белая черта — "
               "ваша скорость."),
        idea=("Энергия, импульс и масса связаны теоремой Пифагора: E² = (pc)² + (mc²)². Если отложить E² от "
              "(pc)², получится прямая. Наклон 1 одинаков для всех частиц, а отрезок на вертикальной оси "
              "равен (mc²)². Так по энергии и импульсу определяют массу частиц, которые нельзя положить на "
              "весы."),
        explanation=("Для электрона наклон 1, свободный член 0,261 МэВ², корень из него 0,511 МэВ. Для протона "
                     "наклон тоже 1, а энергия покоя 938 МэВ. Наклон одинаков потому, что связь E и p задана "
                     "свойствами пространства и времени; от частицы зависит только отрезок. У частицы без массы, "
                     "например фотона, прямая прошла бы через начало координат: E = pc.\n\n"
                     "Классическая формула занижает энергию на 10 % уже при v = 0,36–0,37c, а при 0,8c даёт 0,164 "
                     "вместо 0,341 МэВ, вдвое меньше. Частая ошибка — подставлять в E² = (pc)² + (mc²)² кинетическую "
                     "энергию вместо полной."),
    ),
    Experiment(
        "relativity.relativistic-dynamics",
        "Изучить разгон электрона постоянной силой и найти предел его скорости.",
        ("Установите «Напряжённость поля» 1 МВ/м и «Время разгона» 5 нс. Нажмите «Запустить» и сравните "
         "три точки.",
         "Ставьте время разгона 1, 2, 3, 5 и 10 нс и записывайте v/c электрона.",
         "Постройте график: по горизонтали t с преобразованием 1/x², по вертикали v/c с преобразованием "
         "1/x².",
         "Свободный член — это 1/β² при бесконечно долгом разгоне. Извлеките из него корень и найдите "
         "предельную скорость.",
         "Сравните в журнале собственное время электрона τ с t, а энергию Eк — с пройденным путём."),
        (Quantity("field", "E", "МВ/м"), Quantity("t", "t", "нс"), Quantity("beta", "v/c", "", 0.002),
         Quantity("x", "путь", "м", 0.003), Quantity("K", "Eк", "МэВ", 0.005), Quantity("tau", "τ", "нс", 0.003)),
        "Куда идёт работа поля, когда скорость уже почти не растёт?",
        (("t", "1/x²"), ("beta", "1/x²")),
        (Parameter("field", "Напряжённость поля", "МВ/м", 0.2, 10, 1, 0.2),
         Parameter("t", "Время разгона", "нс", 0.5, 20, 5, 0.5)),
        constant_force, equal_axes=False, axis_labels=("x, м", ""),
        scene=("Три дорожки. Белая точка — свет, жёлтая — настоящий электрон, который разгоняет электрическое "
               "поле, красная — воображаемый электрон, движущийся по школьной формуле с постоянным ускорением "
               "a = F/m. Красная точка может обогнать свет и уйти за край рисунка. На нижнем графике — "
               "скорости в долях c: жёлтая для электрона, красная по Ньютону, серая — предел; белая черта — "
               "текущий момент."),
        idea=("Сила постоянна, поэтому импульс растёт равномерно: p = eEt. Но импульс равен γmv, а не mv, и "
              "скорость не может расти без конца. Из этих формул 1/β² = 1 + (mc/eE)²/t², где β = v/c. График "
              "1/β² от 1/t² — прямая. Свободный член показывает предел скорости при очень большом t, а наклон "
              "— отношение массы электрона к заряду."),
        explanation=("Скорость растёт так: 0,506c за 1 нс, 0,761c за 2 нс, 0,947c за 5 нс, 0,986c за 10 нс. Прямая "
                     "имеет свободный член 1, значит, предел β = 1. Наклон 2,9 нс²; корень из него, 1,70 нс, равен "
                     "mc/(eE), откуда m/e = 5,7·10⁻¹² кг/Кл.\n\n"
                     "Работа поля идёт в энергию: за 10 нс путь 2,53 м и Eк = 2,53 МэВ, хотя скорость уже почти не "
                     "меняется. Растут энергия и импульс, а не скорость. Собственное время отстаёт: τ = 3,06 нс при "
                     "t = 5 нс и 4,21 нс при t = 10 нс. Частая ошибка — думать, что сила «перестаёт действовать» у "
                     "предела. Потери на излучение не учтены."),
    ),
    Experiment(
        "relativity.schwarzschild",
        "Измерить поворот перицентра и сравнить его с формулой слабого поля.",
        ("Установите «Эксцентриситет» 0,5 и «Параметр орбиты» 60 rg. Запишите поворот перицентра за один "
         "оборот.",
         "Уменьшайте параметр: 40, 30, 20 и 15 rg. Записывайте поворот. При 15 rg нажмите «Запустить» и "
         "посмотрите на розетку.",
         "Постройте график: по горизонтали p с преобразованием 1/x, по вертикали поворот. Сравните "
         "наклон с 540° — наклоном, который даёт формула слабого поля 3π·rg/p.",
         "Для каждой строки умножьте поворот на p. К какому числу стремится произведение на далёких "
         "орбитах?",
         "Поставьте параметр 5 rg и сравните поворот с предсказанием 540°/5 = 108°.",
         "Верните 60 rg и поставьте эксцентриситет 0,1, затем 0,8. Заметно ли меняется поворот?"),
        (Quantity("p", "p", "rg"), Quantity("e", "e"), Quantity("dphi", "поворот", "°", 0.005),
         Quantity("rmin", "r мин", "rg", 0.002), Quantity("rmax", "r макс", "rg", 0.002)),
        "Почему вблизи чёрной дыры поворот больше, чем предсказывает формула слабого поля?",
        (("p", "1/x"), ("dphi", "x")),
        (Parameter("p", "Параметр орбиты p = a(1 − e²)", "rg", 4, 60, 15, 1),
         Parameter("e", "Эксцентриситет", "", 0, 0.8, 0.5, 0.05)),
        relativistic_orbit, axis_labels=("x / rg", "y / rg"),
        scene=("Тело (жёлтая точка со следом) обращается вокруг чёрной дыры. Фиолетовая окружность — горизонт, "
               "радиус которого rg, красный пунктир — радиус 3rg, ближе которого устойчивых круговых орбит "
               "нет. Серый пунктир — неподвижный эллипс, какой получился бы по Ньютону. Зелёные отрезки ведут "
               "к перицентрам, ближайшим к дыре точкам каждого витка. На нижнем графике — расстояние до "
               "центра, белая черта — текущий момент."),
        idea=("По Ньютону орбита — замкнутый эллипс, и перицентр стоит на месте. В теории Эйнштейна он "
              "поворачивается за каждый оборот. Вдали от массы угол равен 3π·rg/p в радианах, то есть 540° · "
              "rg/p: на графике от 1/p это прямая из начала координат. Модель считает точную орбиту, поэтому "
              "отклонение от прямой показывает, где слабого поля уже недостаточно."),
        explanation=("Поворот растёт с 9,36° при p = 60 rg до 42,6° при 15 rg. Прямая по всем точкам круче "
                     "предсказанной: наклон около 670°, а не 540°. Произведение поворота на p равно 639° при 15 rg, "
                     "585° при 30 rg, 561° при 60 rg и стремится к 540° лишь очень далеко от дыры. При p = 5 rg "
                     "поворот 216° вместо 108°.\n\n"
                     "Формула слабого поля — только первый член разложения по rg/p. Вблизи дыры важны следующие: "
                     "тело дольше кружит у перицентра, где притяжение сильнее ньютоновского. Эксцентриситет при 60 "
                     "rg меняет поворот лишь на 0,01°. Для Меркурия p больше rg почти в 19 миллионов раз, и формула "
                     "слабого поля точна. Частая ошибка — применять её рядом с горизонтом."),
    ),
    Experiment(
        "relativity.gravitational-waves",
        "По росту частоты сигнала определить чирп-массу двойной чёрной дыры.",
        ("Установите массы дыр 36 и 29 M☉, «Расстояние до источника» 400 Мпк. Нажмите «Запустить» и "
         "посмотрите, как меняется волна.",
         "Ставьте «Момент измерения: до слияния» 500, 300, 200, 100 и 50 мс и записывайте частоту f.",
         "Постройте график: по горизонтали τ, по вертикали f, для обеих осей выберите ln x. Сравните "
         "наклон с −3/8 = −0,375.",
         "Возьмите строку с τ = 0,2 с и вычислите чирп-массу: GM/c³ = (5/(256τ))^(3/5) · (πf)^(−8/5). "
         "Разделите результат на 4,93 мкс — получится ответ в массах Солнца.",
         "При τ = 200 мс поставьте массы 49 и 22 M☉ и сравните частоту с прежней.",
         "Верните 36 и 29 M☉, увеличьте расстояние до 800 Мпк и сравните f и h."),
        (Quantity("m1", "m₁", "M☉"), Quantity("m2", "m₂", "M☉"), Quantity("D", "D", "Мпк"),
         Quantity("tau", "τ", "мс"), Quantity("f", "f", "Гц", 0.005), Quantity("h", "h·10²¹", "", 0.02),
         Quantity("a", "расстояние между дырами", "км")),
        "Какие свойства источника можно узнать по частоте, а какие — только по амплитуде?",
        (("tau", "ln x"), ("f", "ln x")),
        (Parameter("m1", "Масса первой дыры", "M☉", 5, 50, 36, 1),
         Parameter("m2", "Масса второй дыры", "M☉", 5, 50, 29, 1),
         Parameter("D", "Расстояние до источника", "Мпк", 50, 1000, 400, 50),
         Parameter("tau", "Момент измерения: до слияния", "мс", 10, 600, 200, 10)),
        inspiral, axis_labels=("x, 100 км", "y, 100 км"),
        scene=("Две чёрные дыры сближаются по спирали, движение сильно замедлено. Жёлтая и голубая окружности "
               "— их горизонты, точки — центры; одно деление шкалы 1 соответствует 100 км. Зелёная кривая "
               "внизу — гравитационная волна h, которую поймал бы детектор на оси орбиты: она становится чаще "
               "и сильнее. Белая черта — текущий момент, справа от неё — то, что будет дальше."),
        idea=("Пара уносит энергию волнами, сближается и обращается всё быстрее. Частота волны вдвое больше "
              "частоты обращения и растёт как f ~ τ^(−3/8), где τ — время до слияния. В осях ln f и ln τ это "
              "прямая с наклоном −3/8. Её высота зависит только от одной комбинации масс — чирп-массы. "
              "Поэтому по одному «щебету» волны можно взвесить дыры."),
        explanation=("Частота растёт с 24,4 Гц за 500 мс до 57,8 Гц за 50 мс, наклон −0,375. При τ = 0,2 с и f = "
                     "34,3 Гц получается чирп-масса 28,1 M☉. Пара 49 и 22 M☉ имеет почти ту же чирп-массу и ту же "
                     "частоту 34,3 Гц: по росту частоты этих пар не различить.\n\n"
                     "При удвоении расстояния f не меняется, а h·10²¹ падает с 0,82 до 0,41. Значит, частота говорит "
                     "о массах, а амплитуда вместе с чирп-массой — о расстоянии. Частая ошибка — ждать, что далёкий "
                     "источник «звучит» ниже: здесь массы уже даны с учётом красного смещения. Формула верна, пока "
                     "дыры дальше 6GM/c² друг от друга, поэтому само слияние не показано."),
    ),
)

"""School mechanics: barometer, lever, free fall on planets, motion in a circle."""
import math

import numpy as np

from .classic import PLANETS, spring_shape
from .core import (
    BLUE, G, GREY, STILL, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Label, Line,
    Parameter, Quantity, Run,
)


def arrow(x0, y0, dx, dy, head: float) -> tuple[np.ndarray, np.ndarray]:
    """Polyline of an arrow; arrays of moments give a moving one."""
    x0, y0, dx, dy = np.broadcast_arrays(*(np.asarray(v, float) for v in (x0, y0, dx, dy)))
    length = np.maximum(np.hypot(dx, dy), 1e-12)
    ux, uy = head * dx / length, head * dy / length
    tip_x, tip_y = x0 + dx, y0 + dy
    x = [x0, tip_x, tip_x - ux - uy / 2, tip_x, tip_x - ux + uy / 2]
    y = [y0, tip_y, tip_y - uy + ux / 2, tip_y, tip_y - uy - ux / 2]
    return np.stack(x, axis=-1), np.stack(y, axis=-1)


SEA_LEVEL = 101.325  # kPa
BAROMETER_LIQUIDS = (("Ртуть", 13600.0), ("Глицерин", 1260.0), ("Вода", 1000.0))


def air_pressure(height):
    """Standard atmosphere below 11 km: 15 °C at sea level, 6.5 °C colder every kilometre."""
    return SEA_LEVEL * (1 - 6.5 * height / 288.15) ** (0.0289644 * 9.80665 / (8.31446 * 0.0065))


def barometer(p) -> Run:
    """Torricelli tube lifted above the sea level."""
    rho, height = p["rho"], p["h"]
    pressure = float(air_pressure(height))
    column = 1000 * pressure / (rho * G)
    full = 1000 * SEA_LEVEL / (rho * G)
    top, cup = 1.25 * full, 0.16 * full
    push = 0.4 * full * pressure / SEA_LEVEL
    heights = np.linspace(0, 10, 101)
    drops_x, drops_y = np.meshgrid(np.linspace(-3.3, 3.3, 23), -cup * np.array([0.15, 0.4, 0.65, 0.9]))
    # The axes have different scales, so the heads of the arrows are given by hand.
    pushes = [Line(x + np.array([0, 0, -0.13, 0, 0.13]),
                   full * np.array([0.03, 0.03, 0.09, 0.03, 0.09]) + np.array([push, 0, 0, 0, 0]), YELLOW, 3)
              for x in (-2.4, -1.4, 1.4, 2.4)]
    strips = np.linspace(-0.15, 0.15, 12)  # thin strips fill the tube exactly up to the level
    fill_x = np.stack([strips, strips, strips * np.nan], 1).ravel()
    fill_y = np.tile([-0.5 * cup, column, np.nan], 12)
    return Run(
        STILL, {"p": pressure, "H": column},
        lines=[Line(np.array([-3.5, -3.5, 3.5, 3.5]), np.array([0.6, -1.1, -1.1, 0.6]) * cup, WHITE, 3),
               Line(np.array([-3.5, 3.5]), np.zeros(2), BLUE),
               Line(fill_x, fill_y, BLUE, 3),
               Line(np.array([-0.2, -0.2, 0.2, 0.2]), np.array([-0.5 * cup, top, top, -0.5 * cup]), WHITE),
               Line(np.array([0.3, 3.9]), np.full(2, full), dash=True),
               Line(np.array([0.3, 3.3]), np.full(2, column), BLUE, dash=True),
               Line(np.array([3.0, 3.0]), np.array([0, column]), BLUE), *pushes],
        clouds=[Cloud(drops_x.ravel(), drops_y.ravel(), "#2f5f9c", 5)],
        labels=[Label("на уровне моря", 5.4, full), Label("H", 3.4, column / 2, BLUE),
                Label("пустота", -1.1, (top + column) / 2, GREY),
                Label("давление воздуха", -5.1, push / 2 + 0.03 * full, YELLOW)],
        curves=[Curve("давление воздуха, кПа", air_pressure(heights), x=heights)],
        curve_axis="высота над уровнем моря, км", marker=height,
        note="Стрелки показывают давление воздуха на жидкость в чашке. Пар жидкости над столбом не учтён.",
        view=((-7, 7), (-1.3 * cup, 1.32 * full)),
    )


LIFT = 0.05  # m, how far the load rises


def lever(p) -> Run:
    """Slow lifting of a load by a lever; the reader's hand pulls a dynamometer down."""
    weight, near, far, friction = p["m"] * G, p["l1"], p["l2"], p["Mf"]
    force = (weight * near + friction) / far
    swing = math.asin(LIFT / 2 / near)
    t = np.linspace(0, 4, 200)
    angle = -swing * np.cos(np.pi * t / 4)
    useful = weight * LIFT
    spent = useful + 2 * swing * friction
    left_x, left_y = -near * np.cos(angle), near * np.sin(angle)
    right_x, right_y = far * np.cos(angle), -far * np.sin(angle)
    ends = np.array([-0.6, 1.1])
    drop = 0.22
    shift, coil = spring_shape(0, -drop, width=0.02, turns=6)
    arms = np.linspace(0.1, 1, 100)
    pull_x, pull_y = arrow(right_x, right_y - drop, 0 * t, 0 * t - 0.16, 0.05)
    return Run(
        t, {"F": force, "s2": 100 * LIFT * far / near, "Au": useful, "As": spent, "eta": 100 * useful / spent},
        bodies=[Body(left_x, left_y - drop, YELLOW, 30), Body(left_x, left_y, WHITE, 8),
                Body(right_x, right_y, WHITE, 8)],
        lines=[Line(np.outer(np.cos(angle), ends), -np.outer(np.sin(angle), ends), WHITE, 5),
               Line(np.array([0, 0.08, -0.08, 0]), np.array([-0.01, -0.5, -0.5, -0.01]), WHITE),
               Line(np.array([-0.7, 1.2]), np.full(2, -0.5)),
               Line(np.stack([left_x, left_x], 1), np.stack([left_y, left_y - drop], 1), GREY),
               Line(right_x[:, None] + shift, right_y[:, None] + coil, BLUE),
               Line(pull_x, pull_y, YELLOW, 3),
               Line(np.array([-near, -near, 0, 0]), np.array([0.37, 0.4, 0.4, 0.37])),
               Line(np.array([0.01, 0.01, far, far]), np.array([0.37, 0.4, 0.4, 0.37]))],
        labels=[Label("l₁", -near / 2, 0.46), Label("l₂", far / 2, 0.46), Label("O", 0.14, -0.43)],
        curves=[Curve("сила F, Н", (weight * near + friction) / arms, x=arms),
                Curve("вес груза, Н", np.full(100, weight), GREY, arms)],
        curve_axis="плечо l₂, м", marker=far,
        note="Рычаг даёт выигрыш в силе." if force < weight * (1 - 1e-9) else
        "Сила не меньше веса груза: выигрыша в силе нет.",
        view=((-0.75, 1.25), (-0.72, 0.55)), playback=4,
    )


def planet_fall(p) -> Run:
    """Fall from rest without air, beside the same fall on the Earth."""
    h, g = p["h"], p["g"]
    end, terrestrial = math.sqrt(2 * h / g), math.sqrt(2 * h / G)
    elsewhere = abs(g - G) > 1e-9
    t = np.linspace(0, max(end, terrestrial) if elsewhere else end, 400)

    def height(gravity):
        return np.maximum(0, h - gravity * t**2 / 2)

    marks = np.arange(6) / 6
    bodies = [Body(0 * t - 1, height(g), YELLOW, 20)]
    clouds = [Cloud(np.full(6, -1.0), h * (1 - marks**2), "#8a7040", 8)]
    curves = [Curve("скорость, м/с", np.where(t <= end * (1 + 1e-9), g * t, np.nan), YELLOW)]
    labels = [Label("выбранная планета" if elsewhere else "Земля", -1, 1.12 * h, YELLOW)]
    if elsewhere:
        bodies.append(Body(0 * t + 1, height(G), BLUE, 20))
        curves.append(Curve("на Земле, м/с", np.where(t <= terrestrial, G * t, np.nan), BLUE))
        labels.append(Label("Земля", 1, 1.12 * h, BLUE))
    return Run(
        t, {"t": end, "v": g * end},
        bodies=bodies, clouds=clouds, labels=labels, curves=curves,
        lines=[Line(np.array([-3, 3]), np.zeros(2), WHITE, 3), Line(np.array([-1.6, 1.6]), np.full(2, h), dash=True)],
        view=((-3, 3), (-0.08 * h, 1.22 * h)),
        note="Тусклые точки — положения тела через равные промежутки времени. Атмосферы нет."
        + (" Показ замедлен." if t[-1] < 2 else ""),
    )


def circle_motion(p) -> Run:
    """Uniform motion in a circle with directions of velocity and acceleration."""
    radius, period = p["R"], p["T"]
    omega = 2 * math.pi / period
    a = omega**2 * radius
    t = np.linspace(0, 10, 2001)
    cos, sin = np.cos(omega * t), np.sin(omega * t)
    x, y = radius * cos, radius * sin
    rim = np.linspace(0, 2 * math.pi, 100)
    size = 0.55 * radius
    head = 0.12 * radius
    return Run(
        t, {"v": omega * radius, "a": a},
        bodies=[Body(x, y, WHITE, 18), Body(0 * t, 0 * t, GREY, 8)],
        lines=[Line(radius * np.cos(rim), radius * np.sin(rim)),
               Line(*arrow(x, y, -size * sin, size * cos, head), BLUE, 3),
               Line(*arrow(x, y, -size * cos, -size * sin, head), YELLOW, 3)],
        labels=[Label("скорость v", 2 * radius, 0.3 * radius, BLUE),
                Label("ускорение a", 2 * radius, -0.3 * radius, YELLOW)],
        curves=[Curve("проекция aₓ, м/с²", -a * cos, YELLOW), Curve("проекция a_y, м/с²", -a * sin, GREY)],
        note="Стрелки показывают только направления. Движение идёт в реальном времени.",
        view=((-2.6 * radius, 2.6 * radius), (-1.35 * radius, 1.35 * radius)), playback=10,
    )


EXPERIMENTS = (
    Experiment(
        "mechanics.atmosphere", "Проследить, как атмосферное давление меняется с высотой, и проверить формулу барометра.",
        ("Выберите ртуть и запишите давление и высоту столба на уровне моря.",
         "Поднимайте барометр до 10 км и сделайте не меньше шести записей.",
         "Сравните, на сколько упало давление за первый километр и за последний.",
         "Постройте график p от H. Наклон равен ρg в кПа/м. Найдите по нему плотность ртути.",
         "Вернитесь на уровень моря и замените ртуть водой. Какой высоты понадобится трубка?"),
        (Quantity("h", "высота", "км"), Quantity("rho", "ρ", "кг/м³"),
         Quantity("p", "p", "кПа", 0.003), Quantity("H", "H столба", "м", 0.003)),
        "Почему за каждый следующий километр давление падает всё меньше? Какая плотность ртути получилась из графика?",
        (("H", "x"), ("p", "x")),
        (Parameter("h", "Высота над уровнем моря", "км", 0, 10, 0, 0.5),
         Parameter("rho", "Жидкость в трубке", "", 0, 1, 13600.0, 1, BAROMETER_LIQUIDS)),
        barometer, equal_axes=False, axis_labels=("", "м"),
    ),
    Experiment(
        "mechanics.simple-machines", "Проверить правило рычага и золотое правило механики, найти КПД.",
        ("Уберите трение. Не меняя груз и плечо l₁, запишите силу F для шести значений плеча l₂.",
         "Постройте график F от 1/l₂. Наклон равен моменту веса груза.",
         "Найдите положение, при котором сила равна весу груза.",
         "Груз каждый раз поднимается на 5 см. Сравните полезную и затраченную работу.",
         "Включите трение в оси и выясните, как КПД зависит от массы груза."),
        (Quantity("m", "m", "кг"), Quantity("l1", "l₁", "м"), Quantity("l2", "l₂", "м"),
         Quantity("F", "F", "Н", 0.01), Quantity("s2", "ход руки", "см", 0.01),
         Quantity("Au", "A полезная", "Дж"), Quantity("As", "A затраченная", "Дж", 0.01),
         Quantity("eta", "КПД", "%", 0.01)),
        "Даёт ли рычаг выигрыш в работе? Почему при трении КПД выше у тяжёлого груза?",
        (("l2", "1/x"), ("F", "x")),
        (Parameter("m", "Масса груза", "кг", 1, 20, 5, 1),
         Parameter("l1", "Плечо груза l₁", "м", 0.1, 0.5, 0.2, 0.05),
         Parameter("l2", "Плечо силы l₂", "м", 0.1, 1, 0.6, 0.05),
         Parameter("Mf", "Момент трения в оси", "Н·м", 0, 2, 0, 0.1)),
        lever,
    ),
    Experiment(
        "mechanics.free-fall", "Определить ускорение свободного падения на разных планетах.",
        ("Выберите планету и запишите время падения с шести высот.",
         "Постройте график h от t². Наклон равен g/2.",
         "Увеличьте высоту в 4 раза. Во сколько раз выросли время и скорость у поверхности?",
         "Повторите измерения на другой планете и сравните значения g."),
        (Quantity("h", "h", "м"), Quantity("t", "t", "с", 0.01), Quantity("v", "v", "м/с", 0.01)),
        "Чему равно g на выбранной планете? Почему масса тела в этом опыте не понадобилась?",
        (("t", "x²"), ("h", "x")),
        (Parameter("g", "Планета", "", 0, 1, 1.62, 1, PLANETS),
         Parameter("h", "Высота", "м", 1, 100, 20, 1)),
        planet_fall, equal_axes=False, axis_labels=("", "высота, м"),
    ),
    Experiment(
        "mechanics.circular-motion", "Выяснить, как центростремительное ускорение зависит от радиуса и периода.",
        ("Установите радиус 1 м и запишите ускорение для шести периодов.",
         "Постройте график a от 1/T². Наклон равен 4π²R.",
         "При постоянном периоде измените радиус в 2 раза. Как изменилось ускорение?",
         "Увеличьте в 2 раза и радиус, и период: скорость останется прежней. Как изменилось ускорение теперь?"),
        (Quantity("R", "R", "м"), Quantity("T", "T", "с"), Quantity("v", "v", "м/с", 0.01),
         Quantity("a", "a", "м/с²", 0.01)),
        "Когда ускорение растёт с радиусом, а когда убывает? Куда оно направлено и почему не меняет модуль скорости?",
        (("T", "1/x²"), ("a", "x")),
        (Parameter("R", "Радиус", "м", 0.2, 3, 1, 0.1), Parameter("T", "Период", "с", 0.5, 10, 4, 0.5)),
        circle_motion,
    ),
)

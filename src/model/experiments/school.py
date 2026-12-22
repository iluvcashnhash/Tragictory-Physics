"""Bench experiments for school mechanics."""
import math

import numpy as np

from .core import (
    BLUE, G, GREEN, GREY, YELLOW, Body, Curve, Experiment, Line, Parameter, Quantity, Run,
)


def inclined_cart(p) -> Run:
    """Cart on a frictionless track; its acceleration is g·sin α."""
    angle, t_end = math.radians(p["angle"]), p["t"]
    a = G * math.sin(angle)
    t = np.linspace(0, t_end, 300)
    s, v = p["v0"] * t + a * t**2 / 2, p["v0"] + a * t
    length = max(1.0, s[-1]) * 1.1
    top = length * math.sin(angle)
    return Run(
        t, {"s": s[-1], "v": v[-1]},
        bodies=[Body(s * math.cos(angle), top - s * math.sin(angle))],
        lines=[Line(np.array([0, length * math.cos(angle)]), np.array([top, 0]))],
        curves=[Curve("путь s, м", s), Curve("скорость v, м/с", v, GREEN)],
    )


def atwood(p) -> Run:
    """Two weights on an ideal pulley, released from rest."""
    m1, m2, h = p["m1"], p["m2"], p["h"]
    a = (m1 - m2) * G / (m1 + m2)
    fall = math.sqrt(2 * h / abs(a)) if m1 != m2 else None
    t = np.linspace(0, fall or 2, 300)
    shift = a * t**2 / 2
    y1, y2 = -h - 0.3 - shift, -h - 0.3 + shift
    one = np.ones_like(t)
    return Run(
        t, {"t": fall, "v": abs(a) * fall if fall else None},
        bodies=[Body(-0.3 * one, y1, YELLOW, round(14 + 8 * m1)),
                Body(0.3 * one, y2, BLUE, round(14 + 8 * m2))],
        lines=[Line(np.column_stack([-0.3 * one, -0.3 * one, 0.3 * one, 0.3 * one]),
                    np.column_stack([y1, 0 * one, 0 * one, y2]))],
        curves=[Curve("путь груза, м", abs(shift)), Curve("скорость, м/с", abs(a) * t, GREEN)],
        note="" if fall else "Массы равны: система в равновесии и сама не начнёт двигаться.",
    )


def collision(p) -> Run:
    """One-dimensional collision with a coefficient of restitution."""
    m1, m2, v1, v2, e = (p[k] for k in ("m1", "m2", "v1", "v2", "e"))
    gap, approach = 3.0, v1 - v2
    if approach <= 0:
        t = np.linspace(0, 3, 300)
        return Run(t, dict.fromkeys(("u1", "u2", "loss")),
                   bodies=[Body(-gap + v1 * t, 0 * t), Body(v2 * t, 0 * t, BLUE)],
                   curves=[Curve("v₁, м/с", 0 * t + v1, YELLOW), Curve("v₂, м/с", 0 * t + v2)],
                   note="Первое тело не догоняет второе: столкновения не будет.")
    centre = (m1 * v1 + m2 * v2) / (m1 + m2)
    u1 = centre - m2 * e * approach / (m1 + m2)
    u2 = centre + m1 * e * approach / (m1 + m2)
    hit = gap / approach
    t = np.linspace(0, 2 * hit, 401)
    before, late = t < hit, np.maximum(t - hit, 0)
    x1 = -gap + v1 * np.minimum(t, hit) + u1 * late
    x2 = v2 * np.minimum(t, hit) + u2 * late
    lost = m1 * m2 * (1 - e**2) * approach**2 / (2 * (m1 + m2))
    return Run(
        t, {"u1": u1, "u2": u2, "loss": lost},
        bodies=[Body(x1, 0 * t, YELLOW, round(14 + 5 * m1)), Body(x2, 0 * t, BLUE, round(14 + 5 * m2))],
        curves=[Curve("v₁, м/с", np.where(before, v1, u1), YELLOW),
                Curve("v₂, м/с", np.where(before, v2, u2))],
        playback=5,
    )


def venturi(p) -> Run:
    """Ideal incompressible water flowing through a smooth constriction."""
    wide, flow = p["d"] / 100, p["q"] / 1000
    narrow = wide * p["ratio"]
    v1, v2 = (4 * flow / (math.pi * d**2) for d in (wide, narrow))
    drop = 500 * (v2**2 - v1**2)
    x = np.linspace(-1, 1, 1201)
    diameter = wide - (wide - narrow) * np.exp(-(x / 0.3) ** 2)
    speed = 4 * flow / (math.pi * diameter**2)
    arrival = np.concatenate([[0], np.cumsum(np.diff(x) * (1 / speed[1:] + 1 / speed[:-1]) / 2)])
    t = np.linspace(0, arrival[-1], 400)
    bodies = []
    for lane in (-0.25, 0, 0.25):
        for start in np.arange(6) / 6:
            position = np.interp((t + start * t[-1]) % t[-1], arrival, x)
            bodies.append(Body(position, 6 * lane * np.interp(position, x, diameter), BLUE, 7))
    probe = np.interp(t, arrival, x)
    v = np.interp(probe, x, speed)
    return Run(
        t, {"v1": v1, "v2": v2, "dp": drop / 1000},
        bodies=bodies, lines=[Line(x, 3 * diameter), Line(x, -3 * diameter)],
        curves=[Curve("скорость частицы, м/с", v, GREEN),
                Curve("давление p − p₁, кПа", 0.5 * (v1**2 - v**2), YELLOW)],
        playback=8,
        note=("Перепад больше атмосферного давления. В реальной трубе вода в сужении может вскипеть (кавитация)."
              if drop > 101325 else "Поперечный размер трубы на рисунке увеличен."),
    )


def driven_oscillator(p) -> Run:
    """Exact solution of a damped driven oscillator that starts at rest."""
    m, beta, w = p["m"], p["beta"], p["w"]
    w0 = math.sqrt(p["k"] / m)
    force = p["f"] / m
    amplitude = force / math.hypot(w0**2 - w**2, 2 * beta * w)
    phase = math.atan2(2 * beta * w, w0**2 - w**2)
    w1 = math.sqrt(w0**2 - beta**2)
    c = -amplitude * math.cos(phase)
    d = (beta * c - amplitude * w * math.sin(phase)) / w1
    t = np.linspace(0, min(60, max(8 / beta, 10)), 6000)
    x = amplitude * np.cos(w * t - phase) + np.exp(-beta * t) * (
        c * np.cos(w1 * t) + d * np.sin(w1 * t))
    base = -(5 * np.abs(x).max() + 0.01)
    coils = np.linspace(0, 1, 60)
    zigzag = np.zeros(60)
    zigzag[4:-4] = np.where(np.arange(52) % 2, 1, -1) * abs(base) * 0.06
    pick = slice(None, None, 2)
    return Run(
        t[pick], {"a": 100 * amplitude, "phase": math.degrees(phase)},
        bodies=[Body(0 * t[pick], x[pick], YELLOW, 26)],
        lines=[Line(np.tile(zigzag, (3000, 1)), x[pick, None] + (abs(base) * coils)),
               Line(np.array([-0.4, 0.4]) * abs(base), np.array([1, 1]) * abs(base))],
        curves=[Curve("смещение x, м", x[pick], YELLOW)],
        note=f"Собственная частота ω₀ = {w0:.2f} рад/с. Амплитуду измеряют после установления колебаний."
             .replace(".", ",", 1),
        playback=12,
    )


MASS_1 = Quantity("m1", "m₁", "кг")
MASS_2 = Quantity("m2", "m₂", "кг")

EXPERIMENTS = (
    Experiment(
        "Равноускоренное движение",
        "Измерить ускорение тележки на наклонной дорожке и проверить, что путь из состояния покоя пропорционален квадрату времени.",
        ("Установите угол 5° и начальную скорость 0.",
         "Меняйте время движения от 0,5 до 3 с и записывайте путь. Сделайте не меньше шести измерений.",
         "Постройте график s от t². По наклону прямой найдите ускорение: a = 2 · наклон.",
         "Повторите для другого угла и сравните отношение ускорений с отношением синусов углов."),
        (Quantity("angle", "α", "°"), Quantity("v0", "v₀", "м/с"), Quantity("t", "t", "с"),
         Quantity("s", "s", "м", 0.01), Quantity("v", "v", "м/с", 0.02)),
        "Чему равно ускорение с учётом погрешности? Согласуется ли оно с g·sin α?",
        (("t", "x²"), ("s", "x")),
        (Parameter("angle", "Наклон дорожки", "°", 1, 20, 5, 1),
         Parameter("v0", "Начальная скорость", "м/с", 0, 3, 0, 0.1),
         Parameter("t", "Время движения", "с", 0.5, 3, 1.5, 0.1)),
        inclined_cart,
    ),
    Experiment(
        "Движение связанных тел",
        "Определить ускорение свободного падения на машине Атвуда.",
        ("Возьмите массы 1,1 и 1,0 кг.",
         "Меняйте высоту от 0,5 до 2 м и записывайте время движения.",
         "Постройте график h от t²: наклон равен a/2.",
         "Вычислите g = a (m₁ + m₂) / |m₁ − m₂|. Проверьте другую пару масс."),
        (MASS_1, MASS_2, Quantity("h", "h", "м"), Quantity("t", "t", "с", 0.01),
         Quantity("v", "v", "м/с", 0.02)),
        "Какое значение g получилось? Что в настоящей машине Атвуда сделало бы ускорение меньше?",
        (("t", "x²"), ("h", "x")),
        (Parameter("m1", "Масса левого груза", "кг", 0.1, 2, 1.1, 0.1),
         Parameter("m2", "Масса правого груза", "кг", 0.1, 2, 1, 0.1),
         Parameter("h", "Высота", "м", 0.5, 2, 1, 0.1)),
        atwood,
    ),
    Experiment(
        "Упругие и неупругие столкновения",
        "Проверить закон сохранения импульса и выяснить, как потеря механической энергии зависит от упругости удара.",
        ("Задайте разные массы и скорости тел. Коэффициент восстановления e = 1 означает упругий удар, e = 0 — полное слипание.",
         "Запишите скорости после удара для пяти значений e.",
         "Сравните m₁v₁ + m₂v₂ и m₁u₁ + m₂u₂ в каждой строке.",
         "Постройте график потери энергии от e²."),
        (MASS_1, MASS_2, Quantity("v1", "v₁", "м/с"), Quantity("v2", "v₂", "м/с"), Quantity("e", "e"),
         Quantity("u1", "u₁", "м/с", 0.01), Quantity("u2", "u₂", "м/с", 0.01),
         Quantity("loss", "ΔE", "Дж", 0.02)),
        "Сохраняется ли импульс при всех e? При каком ударе теряется больше всего энергии и куда она уходит?",
        (("e", "x²"), ("loss", "x")),
        (Parameter("m1", "Масса первого тела", "кг", 0.5, 5, 2, 0.1),
         Parameter("m2", "Масса второго тела", "кг", 0.5, 5, 1, 0.1),
         Parameter("v1", "Скорость первого", "м/с", -5, 5, 3, 0.1),
         Parameter("v2", "Скорость второго", "м/с", -5, 5, -1, 0.1),
         Parameter("e", "Коэффициент восстановления", "", 0, 1, 1, 0.05)),
        collision,
    ),
    Experiment(
        "Течение жидкости и уравнение Бернулли",
        "Проверить уравнение неразрывности и связь перепада давления с расходом в трубе Вентури.",
        ("Установите диаметр 5 см и сужение 0,5.",
         "Меняйте расход и записывайте скорости и перепад давления.",
         "Проверьте, что v₂/v₁ = (d₁/d₂)².",
         "Постройте график Δp от Q². Прямая через начало координат подтверждает уравнение Бернулли."),
        (Quantity("d", "d₁", "см"), Quantity("ratio", "d₂/d₁"), Quantity("q", "Q", "л/с"),
         Quantity("v1", "v₁", "м/с", 0.01), Quantity("v2", "v₂", "м/с", 0.01),
         Quantity("dp", "Δp", "кПа", 0.02)),
        "Где давление меньше: в широкой или узкой части? Как по Δp найти расход?",
        (("q", "x²"), ("dp", "x")),
        (Parameter("d", "Диаметр трубы", "см", 2, 10, 5, 0.5),
         Parameter("ratio", "Сужение d₂/d₁", "", 0.3, 0.9, 0.5, 0.05),
         Parameter("q", "Расход воды", "л/с", 0.1, 5, 1, 0.1)),
        venturi, equal_axes=False, axis_labels=("x, м", ""),
    ),
    Experiment(
        "Вынужденные колебания и резонанс",
        "Снять резонансную кривую и выяснить, как на неё влияет затухание.",
        ("Прочитайте собственную частоту ω₀ под графиком.",
         "При малом затухании записывайте установившуюся амплитуду для частот от 0,5ω₀ до 1,5ω₀. Возле резонанса сделайте шаг меньше.",
         "Постройте график A от ω и найдите максимум.",
         "Увеличьте β и повторите измерения."),
        (Quantity("m", "m", "кг"), Quantity("k", "k", "Н/м"), Quantity("beta", "β", "1/с"),
         Quantity("w", "ω", "рад/с"), Quantity("a", "A", "см", 0.01),
         Quantity("phase", "отставание φ", "°", 0.01)),
        "На какой частоте амплитуда максимальна? Как изменились высота и ширина пика с ростом затухания?",
        (("w", "x"), ("a", "x")),
        (Parameter("m", "Масса груза", "кг", 0.1, 1, 0.5, 0.1),
         Parameter("k", "Жёсткость пружины", "Н/м", 10, 100, 50, 1),
         Parameter("beta", "Затухание β", "1/с", 0.1, 2, 0.3, 0.1),
         Parameter("w", "Частота силы ω", "рад/с", 0.5, 32, 8, 0.1),
         Parameter("f", "Амплитуда силы", "Н", 0.1, 2, 1, 0.1)),
        driven_oscillator, equal_axes=False, axis_labels=("", "смещение, м"),
    ),
)

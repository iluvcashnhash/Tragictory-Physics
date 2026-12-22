"""Bench experiments for general and theoretical mechanics."""
import math

import numpy as np

from .core import (
    BLUE, G, GREEN, GREY, VIOLET, YELLOW, Body, Curve, Experiment, Line, Parameter, Quantity, Run,
    integrate,
)


def projectile_with_drag(p) -> Run:
    """Throw with the drag force −b·v − c·|v|·v, compared with a vacuum flight."""
    m, b, c = p["m"], p["b"], p["c"]
    angle = math.radians(p["angle"])
    start = np.array([0, 0, p["v0"] * math.cos(angle), p["v0"] * math.sin(angle)])
    ideal = 2 * start[3] / G

    def derivative(state):
        vx, vy = state[2], state[3]
        k = (b + c * math.hypot(vx, vy)) / m
        return np.array([vx, vy, -k * vx, -G - k * vy])

    # Drag only shortens the flight, so the vacuum time bounds the grid.
    t = np.linspace(0, ideal * 1.0001, 2500)
    path = integrate(derivative, start, t)
    last = int(np.argmax(path[1:, 1] < 0)) + 1
    share = path[last - 1, 1] / (path[last - 1, 1] - path[last, 1])
    landing = path[last - 1] + share * (path[last] - path[last - 1])
    flight = t[last - 1] + share * (t[last] - t[last - 1])
    path, t = np.vstack([path[:last], landing]), np.append(t[:last], flight)
    s = np.linspace(0, ideal, 100)
    speed = np.hypot(path[:, 2], path[:, 3])
    return Run(
        t, {"range": landing[0], "height": path[:, 1].max(), "t": flight, "vf": speed[-1]},
        bodies=[Body(path[:, 0], path[:, 1], trail=True)],
        lines=[Line(start[2] * s, start[3] * s - G * s**2 / 2, BLUE, dash=True)],
        curves=[Curve("скорость, м/с", speed, GREEN)],
        note="Пунктир — полёт в пустоте.",
    )


def rocket(p) -> Run:
    """Vertical rocket with constant fuel consumption in a uniform field."""
    dry, fuel, u, rate, g = (p[k] for k in ("dry", "fuel", "u", "rate", "g"))
    full = dry + fuel
    burnout = fuel / rate
    # The rocket stays on the pad until the thrust exceeds its weight.
    lift_off = max(0.0, (full - u * rate / g) / rate) if g else 0.0
    t = np.linspace(0, burnout, 500)
    if lift_off >= burnout:
        return Run(t, dict.fromkeys(("v", "y", "ratio")), bodies=[Body(0 * t, 0 * t)],
                   curves=[Curve("скорость, м/с", 0 * t)],
                   note="Тяга меньше веса даже пустой ракеты: она не взлетит. Увеличьте расход или скорость газов.")
    m0 = full - rate * lift_off
    tau = np.maximum(t - lift_off, 0)
    burnt = rate * tau / m0
    v = -u * np.log1p(-burnt) - g * tau
    y = u * m0 / rate * ((1 - burnt) * np.log1p(-burnt) + burnt) - g * tau**2 / 2
    return Run(
        t, {"v": v[-1], "y": y[-1] / 1000, "ratio": full / dry},
        bodies=[Body(0 * t, y / 1000, trail=True)],
        lines=[Line(np.array([-1, 1]), np.array([0, 0]))],
        curves=[Curve("скорость, м/с", v, YELLOW)],
        note=f"Ракета стояла на старте {lift_off:.1f} с: тяга была меньше веса.".replace(".", ",", 1)
        if lift_off else "",
    )


def solve_kepler(mean_anomaly: np.ndarray, e: float) -> np.ndarray:
    """Solve E − e·sin E = M by Newton's method, for 0 ≤ e < 1."""
    anomaly = mean_anomaly + e * np.sin(mean_anomaly) if e < 0.8 else np.full_like(mean_anomaly, math.pi)
    for _ in range(60):
        step = (anomaly - e * np.sin(anomaly) - mean_anomaly) / (1 - e * np.cos(anomaly))
        anomaly = anomaly - step
        if np.abs(step).max() < 1e-13:
            break
    return anomaly


def kepler_orbit(p) -> Run:
    """Elliptic orbit in astronomical units, years and solar masses."""
    a, e, mass = p["a"], p["e"], p["mass"]
    period = math.sqrt(a**3 / mass)
    t = np.linspace(0, period, 721)
    anomaly = solve_kepler(2 * math.pi * t / period, e)
    minor = a * math.sqrt(1 - e**2)
    x, y = a * (np.cos(anomaly) - e), minor * np.sin(anomaly)
    r = a * (1 - e * np.cos(anomaly))
    speed = 2 * math.pi * np.sqrt(mass * (2 / r - 1 / a)) * 4.74047  # AU/yr → km/s
    sectors = []
    for first in (0, 300):
        part = slice(first, first + 61)
        sectors.append(Line(np.concatenate([[0], x[part], [0]]), np.concatenate([[0], y[part], [0]]),
                            VIOLET))
    return Run(
        t, {"T": period, "rmin": r.min(), "rmax": r.max(), "vmax": speed.max(), "vmin": speed.min()},
        bodies=[Body(0 * t, 0 * t, YELLOW, 26), Body(x, y, BLUE, 14, trail=True)],
        lines=[Line(x, y, GREY, dash=True), *sectors],
        curves=[Curve("расстояние, а. е.", r), Curve("скорость, 10 км/с", speed / 10, GREEN)],
        note="Фиолетовые секторы пройдены за одинаковое время, их площади равны.",
        playback=10,
    )


def rolling(p) -> Run:
    """A round body rolls without slipping; a frictionless block slides beside it."""
    angle, length, k = math.radians(p["angle"]), p["length"], p["shape"]
    a = G * math.sin(angle) / (1 + k)
    t_end = math.sqrt(2 * length / a)
    t = np.linspace(0, t_end, 300)
    s = a * t**2 / 2
    block = np.minimum(G * math.sin(angle) * t**2 / 2, length)
    radius, cos, sin = 0.06 * length, math.cos(angle), math.sin(angle)
    x, y = s * cos + radius * sin, (length - s) * sin + radius * cos
    turn = -s[:, None] / radius
    circle = np.linspace(0, 2 * math.pi, 40)
    grip = math.tan(angle) * k / (1 + k)
    return Run(
        t, {"t": t_end, "v": a * t_end},
        bodies=[Body(block * cos, (length - block) * sin, GREY, 12)],
        lines=[Line(np.array([0, length * cos]), np.array([length * sin, 0])),
               Line(x[:, None] + radius * np.cos(circle), y[:, None] + radius * np.sin(circle), YELLOW),
               Line(x[:, None] + radius * np.cos(turn + [0, math.pi]),
                    y[:, None] + radius * np.sin(turn + [0, math.pi]), YELLOW)],
        curves=[Curve("путь, м", s), Curve("скорость, м/с", a * t, GREEN)],
        note="Чтобы тело не проскальзывало, нужен коэффициент трения не меньше "
             + f"{grip:.2f}. ".replace(".", ",", 1) +
             "Серый брусок скользит без трения." if k else
             "Без вращения тело движется как скользящий брусок.",
    )


def foucault(p) -> Run:
    """Small oscillations on a slowly rotating platform, seen from the platform."""
    omega0 = math.sqrt(G / p["l"])
    spin = 2 * math.pi / p["period"] * math.sin(math.radians(p["latitude"]))
    t = np.linspace(0, p["t"], 4000)
    omega1 = math.hypot(omega0, spin)
    a = 1.0
    # z = x + iy obeys z'' + 2i·spin·z' + ω₀²z = 0; released from rest.
    z = a * np.exp(-1j * spin * t) * (np.cos(omega1 * t) + 1j * spin / omega1 * np.sin(omega1 * t))
    turned = spin * p["t"]
    ends = np.array([-1, 1]) * a
    return Run(
        t, {"turn": math.degrees(turned)},
        bodies=[Body(z.real, z.imag, trail=True)],
        lines=[Line(ends, 0 * ends, dash=True),
               Line(ends * math.cos(turned), -ends * math.sin(turned), GREEN, dash=True)],
        curves=[Curve("поворот плоскости, °", np.degrees(spin * t), GREEN)],
        note="Вид сверху. Серый пунктир — начальная плоскость, зелёный — плоскость в конце опыта. "
             "Платформа вращается гораздо быстрее Земли, чтобы поворот был заметен.",
    )


def coupled_oscillators(p) -> Run:
    """Two equal masses between walls joined by a weaker spring."""
    m, k, link = p["m"], p["k"], p["link"]
    slow, fast = math.sqrt(k / m), math.sqrt((k + 2 * link) / m)
    t = np.linspace(0, min(60, max(10, 4 * math.pi / (fast - slow))), 4000)
    even, odd = (p["x1"] + p["x2"]) / 2, (p["x1"] - p["x2"]) / 2
    x1 = even * np.cos(slow * t) + odd * np.cos(fast * t)
    x2 = even * np.cos(slow * t) - odd * np.cos(fast * t)
    left, right = -15 + x1, 15 + x2
    wall = np.full_like(t, 45)
    return Run(
        t, {"T1": 2 * math.pi / slow, "T2": 2 * math.pi / fast, "beat": 2 * math.pi / (fast - slow)},
        bodies=[Body(left, 0 * t, YELLOW, 26), Body(right, 0 * t, BLUE, 26)],
        lines=[Line(np.column_stack([-wall, left]), np.zeros((len(t), 2))),
               Line(np.column_stack([left, right]), np.zeros((len(t), 2)), VIOLET),
               Line(np.column_stack([right, wall]), np.zeros((len(t), 2)))],
        curves=[Curve("x₁, см", x1, YELLOW), Curve("x₂, см", x2)],
        note="Одинаковые отклонения возбуждают медленную моду, противоположные — быструю, "
             "отклонение одного груза — биения.",
    )


def standing_wave(p) -> Run:
    """Normal mode number n of a string fixed at both ends."""
    n, length = round(p["n"]), p["length"]
    speed = math.sqrt(p["force"] / (p["mu"] / 1000))
    frequency = n * speed / (2 * length)
    t = np.linspace(0, 3 / frequency, 240)
    x = np.linspace(0, length, 200)
    shape = np.sin(n * math.pi * x / length)
    phase = np.cos(2 * math.pi * frequency * t)
    nodes = np.arange(n + 1) * length / n
    middle = length / (2 * n)
    return Run(
        t, {"f": frequency, "wave": 2 * length / n},
        bodies=[Body(0 * t + node, 0 * t, BLUE, 9) for node in nodes]
        + [Body(0 * t + middle, phase, YELLOW, 12)],
        lines=[Line(x, shape, dash=True), Line(x, -shape, dash=True),
               Line(np.tile(x, (len(t), 1)), phase[:, None] * shape, YELLOW, 3)],
        curves=[Curve("смещение в пучности, усл. ед.", phase, YELLOW)],
        note=f"Движение замедлено в {6 * frequency / 3:.0f} раз. Синие точки — узлы.",
        playback=6,
    )


def double_pendulum_derivative(m1, m2, l1, l2):
    """Right-hand side for (θ₁, θ₂, ω₁, ω₂), in plain floats for speed."""
    sin, cos, total = math.sin, math.cos, m1 + m2

    def derivative(a1, a2, w1, w2):
        s, c = sin(a1 - a2), cos(a1 - a2)
        base = 2 * (m1 + m2 * s * s)
        e1 = (-G * (total + m1) * sin(a1) - m2 * G * sin(a1 - 2 * a2)
              - 2 * s * m2 * (w2 * w2 * l2 + w1 * w1 * l1 * c)) / (l1 * base)
        e2 = 2 * s * (w1 * w1 * l1 * total + G * total * cos(a1) + w2 * w2 * l2 * m2 * c) / (l2 * base)
        return w1, w2, e1, e2
    return derivative


def double_pendulum_path(system, state, h: float, steps: int) -> np.ndarray:
    """Runge–Kutta path of shape ``(steps + 1, 4)``."""
    derivative = double_pendulum_derivative(*system)
    path = [tuple(state)]
    for _ in range(steps):
        a, b, c, d = path[-1]
        k1 = derivative(a, b, c, d)
        k2 = derivative(*(x + h / 2 * k for x, k in zip(path[-1], k1)))
        k3 = derivative(*(x + h / 2 * k for x, k in zip(path[-1], k2)))
        k4 = derivative(*(x + h * k for x, k in zip(path[-1], k3)))
        path.append(tuple(x + h / 6 * (p + 2 * q + 2 * r + s)
                          for x, p, q, r, s in zip(path[-1], k1, k2, k3, k4)))
    return np.array(path)


def double_pendulum_energy(s, m1, m2, l1, l2):
    a1, a2, w1, w2 = s
    kinetic = ((m1 + m2) * (l1 * w1) ** 2 / 2 + m2 * (l2 * w2) ** 2 / 2
               + m2 * l1 * l2 * w1 * w2 * np.cos(a1 - a2))
    return kinetic - (m1 + m2) * G * l1 * np.cos(a1) - m2 * G * l2 * np.cos(a2)


def double_pendulum(p) -> Run:
    """A double pendulum and its twin started 0.001 rad apart."""
    m1, m2, l1, l2 = system = p["m1"], p["m2"], p["l1"], p["l2"]
    a1, a2 = math.radians(p["a1"]), math.radians(p["a2"])
    t = np.linspace(0, 20, 5001)
    states = np.stack([double_pendulum_path(system, (a1 + shift, a2, 0.0, 0.0), 0.004, 5000)
                       for shift in (0, 0.001)], axis=2)
    pick = slice(None, None, 5)
    apart = np.abs(states[:, 1, 0] - states[:, 1, 1])
    diverged = np.nonzero(apart > 1)[0]
    x1, y1 = l1 * np.sin(states[pick, 0]), -l1 * np.cos(states[pick, 0])
    x2, y2 = x1 + l2 * np.sin(states[pick, 1]), y1 - l2 * np.cos(states[pick, 1])
    zero = np.zeros(len(x1))
    return Run(
        t[pick], {"split": t[diverged[0]] if len(diverged) else None},
        bodies=[Body(x2[:, 1], y2[:, 1], BLUE, 12), Body(x1[:, 0], y1[:, 0], GREY, round(12 + 5 * m1)),
                Body(x2[:, 0], y2[:, 0], YELLOW, round(12 + 5 * m2), trail=True)],
        lines=[Line(np.column_stack([zero, x1[:, j], x2[:, j]]), np.column_stack([zero, y1[:, j], y2[:, j]]),
                    color, 2) for j, color in ((1, BLUE), (0, YELLOW))],
        curves=[Curve("θ₂, рад", states[pick, 1, 0], YELLOW),
                Curve("θ₂ двойника, рад", states[pick, 1, 1], BLUE)],
        note="Начальный угол θ₁ синего двойника отличается на 0,001 рад."
             + ("" if len(diverged) else " За 20 с маятники не разошлись."),
        playback=20,
    )


def elliptic_k(k: float) -> float:
    """Complete elliptic integral of the first kind K(k) via the AGM."""
    a, b = 1.0, math.sqrt(1 - k * k)
    while abs(a - b) > 1e-15 * a:
        a, b = (a + b) / 2, math.sqrt(a * b)
    return math.pi / (2 * a)


def phase_portrait(p) -> Run:
    """Pendulum in the plane (θ, θ'/ω₀) with lines of constant energy."""
    w0 = math.sqrt(G / p["l"])
    angle, rate = math.radians(p["angle"]), p["rate"]
    energy = rate**2 / 2 + 1 - math.cos(angle)  # in units of m·g·l
    if abs(energy - 2) < 1e-9 or energy < 1e-12:
        period = None
    elif energy < 2:
        period = 4 * elliptic_k(math.sqrt(energy / 2)) / w0
    else:
        k = math.sqrt(2 / energy)
        period = 2 * k * elliptic_k(k) / w0
    t = np.linspace(0, min(30, 3 * period) if period else 10, 3000)
    states = integrate(lambda s: np.array([w0 * s[1], -w0 * math.sin(s[0])]), np.array([angle, rate]), t)
    wrapped = (states[:, 0] + math.pi) % (2 * math.pi) - math.pi
    lines = []
    for level in (0.25, 0.75, 1.4, 2, 2.8, 3.8):
        # Nodes gather at the turning points, where the curve is vertical.
        limit = math.acos(max(-1, 1 - level))
        theta = limit * np.sin(np.linspace(-math.pi / 2, math.pi / 2, 200))
        height = np.sqrt(np.maximum(2 * (level - 1 + np.cos(theta)), 0))
        color, width = (VIOLET, 3) if level == 2 else (GREY, 1)
        lines += [Line(theta, height, color, width), Line(theta, -height, color, width)]
    kind = ("Точка равновесия или движение по сепаратрисе: период не определён." if period is None else
            "Колебания: фазовая траектория замкнута." if energy < 2 else
            "Вращение: энергии хватает, чтобы пройти верхнюю точку.")
    return Run(
        t, {"energy": energy, "period": period},
        bodies=[Body(wrapped, states[:, 1])], lines=lines,
        curves=[Curve("θ, рад", states[:, 0], YELLOW), Curve("θ'/ω₀", states[:, 1], GREEN)],
        note=kind + " Фиолетовая линия — сепаратриса H = 2mgl.",
    )


MASS_1 = Parameter("m1", "Масса m₁", "кг", 0.5, 3, 1, 0.1)
MASS_2 = Parameter("m2", "Масса m₂", "кг", 0.5, 3, 1, 0.1)

EXPERIMENTS = (
    Experiment(
        "Дифференциальные уравнения движения и сопротивление среды",
        "Выяснить, как сопротивление среды меняет дальность и оптимальный угол броска.",
        ("Обнулите оба коэффициента и убедитесь, что траектория совпала с пунктиром.",
         "Включите квадратичное сопротивление c = 0,005 кг/м.",
         "Меняйте угол от 20° до 60° и записывайте дальность.",
         "Найдите угол наибольшей дальности. Повторите для линейного сопротивления."),
        (Quantity("m", "m", "кг"), Quantity("b", "b", "кг/с"), Quantity("c", "c", "кг/м"),
         Quantity("v0", "v₀", "м/с"), Quantity("angle", "α", "°"),
         Quantity("range", "L", "м", 0.01), Quantity("height", "H", "м", 0.01),
         Quantity("t", "t", "с", 0.01), Quantity("vf", "v", "м/с", 0.02)),
        "Больше или меньше 45° оптимальный угол? Симметрична ли траектория?",
        (("angle", "x"), ("range", "x")),
        (Parameter("m", "Масса", "кг", 0.05, 2, 0.4, 0.05),
         Parameter("v0", "Начальная скорость", "м/с", 5, 60, 30, 1),
         Parameter("angle", "Угол броска", "°", 5, 85, 45, 1),
         Parameter("b", "Линейное сопротивление b", "кг/с", 0, 0.5, 0, 0.01),
         Parameter("c", "Квадратичное сопротивление c", "кг/м", 0, 0.05, 0.005, 0.001)),
        projectile_with_drag,
    ),
    Experiment(
        "Центр масс и движение тел переменной массы",
        "Проверить формулу Циолковского и оценить гравитационные потери.",
        ("Установите g = 0 и запишите конечную скорость для пяти значений массы топлива.",
         "Проверьте, что v = u ln(m₀/m).",
         "Включите g = 9,8 м/с² и сравните скорость при разном расходе топлива.",
         "Объясните, почему быстрый расход уменьшает потери."),
        (Quantity("dry", "m сухая", "т"), Quantity("fuel", "m топлива", "т"), Quantity("u", "u", "м/с"),
         Quantity("rate", "расход", "т/с"), Quantity("g", "g", "м/с²"), Quantity("ratio", "m₀/m"),
         Quantity("v", "v", "м/с", 0.01), Quantity("y", "высота", "км", 0.01)),
        "Во сколько раз нужно увеличить начальную массу, чтобы удвоить скорость при g = 0?",
        (("ratio", "ln x"), ("v", "x")),
        (Parameter("dry", "Сухая масса", "т", 1, 50, 10, 1),
         Parameter("fuel", "Масса топлива", "т", 1, 400, 90, 1),
         Parameter("u", "Скорость истечения", "м/с", 1000, 4500, 3000, 100),
         Parameter("rate", "Расход топлива", "т/с", 0.1, 5, 0.6, 0.1),
         Parameter("g", "Ускорение свободного падения", "м/с²", 0, 9.8, 0, 0.1)),
        rocket, equal_axes=False, axis_labels=("", "высота, км"),
    ),
    Experiment(
        "Задача Кеплера",
        "Проверить третий закон Кеплера и увидеть закон площадей.",
        ("Возьмите массу звезды, равную солнечной.",
         "Меняйте большую полуось от 0,4 до 5 а. е. и записывайте период.",
         "Постройте график T² от a³ и найдите наклон.",
         "Измените эксцентриситет и массу звезды. Что влияет на период, а что нет?"),
        (Quantity("a", "a", "а. е."), Quantity("e", "e"), Quantity("mass", "M", "M☉"),
         Quantity("T", "T", "год", 0.01), Quantity("rmin", "r мин", "а. е.", 0.01),
         Quantity("rmax", "r макс", "а. е.", 0.01), Quantity("vmax", "v макс", "км/с", 0.01),
         Quantity("vmin", "v мин", "км/с", 0.01)),
        "Чему равен наклон для массы Солнца? Как по нему найти массу звезды?",
        (("a", "x³"), ("T", "x²")),
        (Parameter("a", "Большая полуось", "а. е.", 0.3, 5, 1, 0.1),
         Parameter("e", "Эксцентриситет", "", 0, 0.9, 0.5, 0.01),
         Parameter("mass", "Масса звезды", "M☉", 0.2, 3, 1, 0.1)),
        kepler_orbit, axis_labels=("x, а. е.", "y, а. е."),
    ),
    Experiment(
        "Динамика вращения и качение",
        "Выяснить, как форма тела влияет на время скатывания.",
        ("Установите угол 10° и длину 2 м.",
         "Запишите время для каждой формы.",
         "Постройте график t² от k = I/(mR²).",
         "По графику определите g: t² = 2L(1 + k)/(g sin α)."),
        (Quantity("shape", "k"), Quantity("angle", "α", "°"), Quantity("length", "L", "м"),
         Quantity("t", "t", "с", 0.01), Quantity("v", "v", "м/с", 0.01)),
        "Какое тело скатилось первым? Зависит ли результат от массы и радиуса?",
        (("shape", "x"), ("t", "x²")),
        (Parameter("shape", "Форма тела", "", 0, 1, 0.5, 0.1, (
            ("Сплошной цилиндр, k = 1/2", 0.5), ("Сплошной шар, k = 2/5", 0.4),
            ("Тонкая сфера, k = 2/3", 2 / 3), ("Обруч, k = 1", 1.0), ("Скольжение без трения, k = 0", 0.0))),
         Parameter("angle", "Угол наклона", "°", 2, 30, 10, 1),
         Parameter("length", "Длина склона", "м", 0.5, 5, 2, 0.1)),
        rolling,
    ),
    Experiment(
        "Силы инерции во вращающейся системе",
        "Установить, как поворот плоскости качаний маятника Фуко зависит от широты.",
        ("Установите период платформы 120 с и время 30 с.",
         "Меняйте широту от 0 до 90° и записывайте угол поворота.",
         "Постройте график угла от sin φ.",
         "Пересчитайте результат для Земли: замените период на 86164 с (звёздные сутки)."),
        (Quantity("latitude", "φ", "°"), Quantity("period", "T платформы", "с"), Quantity("l", "L", "м"),
         Quantity("t", "t", "с"), Quantity("turn", "поворот", "°", 0.01)),
        "Что происходит на экваторе? За сколько часов плоскость качаний сделает оборот на широте Москвы (55,8°)?",
        (("latitude", "sin x°"), ("turn", "x")),
        (Parameter("latitude", "Широта (северная)", "°", 0, 90, 56, 1),
         Parameter("period", "Период вращения платформы", "с", 60, 600, 120, 10),
         Parameter("l", "Длина маятника", "м", 0.5, 20, 5, 0.5),
         Parameter("t", "Время наблюдения", "с", 5, 60, 30, 5)),
        foucault, axis_labels=("восток, усл. ед.", "север, усл. ед."),
    ),
    Experiment(
        "Связанные осцилляторы и нормальные моды",
        "Найти нормальные моды и связать период биений с их частотами.",
        ("Задайте x₁ = x₂ и наблюдайте синфазную моду.",
         "Задайте x₁ = −x₂ и наблюдайте противофазную моду.",
         "Отклоните только один груз и запишите период биений для пяти значений жёсткости связи.",
         "Сравните с T₁T₂/(T₁ − T₂)."),
        (Quantity("m", "m", "кг"), Quantity("k", "k", "Н/м"), Quantity("link", "k связи", "Н/м"),
         Quantity("T1", "T₁", "с", 0.01), Quantity("T2", "T₂", "с", 0.01),
         Quantity("beat", "T биений", "с", 0.01)),
        "Какая мода не зависит от связующей пружины и почему?",
        (("link", "x"), ("T2", "1/x²")),
        (Parameter("m", "Масса каждого груза", "кг", 0.2, 2, 1, 0.1),
         Parameter("k", "Жёсткость крайних пружин", "Н/м", 5, 50, 20, 1),
         Parameter("link", "Жёсткость связи", "Н/м", 0.5, 20, 2, 0.5),
         Parameter("x1", "Отклонение x₁", "см", -8, 8, 6, 1),
         Parameter("x2", "Отклонение x₂", "см", -8, 8, 0, 1)),
        coupled_oscillators, equal_axes=False, axis_labels=("x, см", ""),
    ),
    Experiment(
        "Волновое уравнение и колебания струны",
        "Проверить формулу частот струны и найти скорость волны.",
        ("Не меняя струну, запишите частоты для мод n = 1…8.",
         "Постройте график f от n. Наклон равен v/(2L).",
         "Увеличьте натяжение в 4 раза и найдите новую скорость.",
         "Проверьте зависимость скорости от √F."),
        (Quantity("n", "n"), Quantity("length", "L", "м"), Quantity("force", "F", "Н"),
         Quantity("mu", "μ", "г/м"), Quantity("f", "f", "Гц", 0.005), Quantity("wave", "λ", "м", 0.005)),
        "Чему равна скорость волны? Как настроить струну на октаву выше?",
        (("n", "x"), ("f", "x")),
        (Parameter("n", "Номер моды", "", 1, 8, 2, 1),
         Parameter("length", "Длина струны", "м", 0.3, 2, 0.65, 0.05),
         Parameter("force", "Натяжение", "Н", 10, 200, 70, 5),
         Parameter("mu", "Линейная плотность", "г/м", 0.5, 10, 1, 0.5)),
        standing_wave, equal_axes=False, axis_labels=("x, м", ""),
    ),
    Experiment(
        "Уравнения Лагранжа",
        "Исследовать чувствительность двойного маятника к начальным условиям.",
        ("Задайте углы 10° и сравните движение маятника и его двойника.",
         "Увеличивайте углы и записывайте время, за которое двойники расходятся на 1 рад.",
         "Найдите углы, при которых движение перестаёт быть предсказуемым за 20 с.",
         "Повторите опыт с другим отношением масс."),
        (Quantity("m1", "m₁", "кг"), Quantity("m2", "m₂", "кг"), Quantity("l1", "l₁", "м"),
         Quantity("l2", "l₂", "м"), Quantity("a1", "θ₁", "°"), Quantity("a2", "θ₂", "°"),
         Quantity("split", "время расхождения", "с")),
        "Уравнения движения точны и не содержат случайности. Почему же дальнее предсказание невозможно?",
        (("a1", "x"), ("split", "x")),
        (Parameter("a1", "Угол θ₁", "°", 0, 170, 120, 5), Parameter("a2", "Угол θ₂", "°", 0, 170, 120, 5),
         MASS_1, MASS_2,
         Parameter("l1", "Длина l₁", "м", 0.5, 2, 1, 0.1), Parameter("l2", "Длина l₂", "м", 0.5, 2, 1, 0.1)),
        double_pendulum,
    ),
    Experiment(
        "Уравнения Гамильтона",
        "Построить фазовый портрет маятника и проследить рост периода у сепаратрисы.",
        ("Установите нулевую скорость и меняйте начальный угол от 10° до 175°.",
         "Записывайте энергию и период.",
         "Сравните период при малых углах с 2π√(l/g).",
         "Задайте скорость больше 2 при угле 0° и найдите вращательное движение."),
        (Quantity("l", "l", "м"), Quantity("angle", "θ₀", "°"), Quantity("rate", "θ'₀/ω₀"),
         Quantity("energy", "H/(mgl)"), Quantity("period", "T", "с", 0.005)),
        "Почему период растёт у сепаратрисы? Могут ли фазовые траектории пересекаться?",
        (("angle", "x"), ("period", "x")),
        (Parameter("angle", "Начальный угол", "°", 0, 179, 60, 1),
         Parameter("rate", "Начальная скорость θ'/ω₀", "", -3, 3, 0, 0.1),
         Parameter("l", "Длина маятника", "м", 0.2, 3, 1, 0.1)),
        phase_portrait, equal_axes=False, axis_labels=("θ, рад", "θ'/ω₀"),
    ),
)

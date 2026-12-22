"""Experiments of the introduction: instruments, derivative, statistics, Fourier series."""
import math

import numpy as np

from .core import (
    BLUE, G, GREY, STILL, VIOLET, WHITE, YELLOW, Body, Cloud, Curve, Experiment, Label, Line,
    Parameter, Quantity, Run,
)

REACTION = 0.2  # s, the largest error of a person who starts and stops the watch
MOST_SWINGS = 30
DIVISIONS = (("1 с", 1.0), ("0,5 с", 0.5), ("0,2 с", 0.2), ("0,1 с", 0.1))


def stopwatch_readings(period: float, division: float, attempt: int) -> np.ndarray:
    """Readings for 1…30 swings: reaction shifts the time, the dial rounds it."""
    reaction = np.random.default_rng(100 + attempt).uniform(-REACTION, REACTION, MOST_SWINGS)
    exact = period * np.arange(1, MOST_SWINGS + 1)
    return division * np.round((exact + reaction) / division)


def swings(p) -> Run:
    """Period of a pendulum from the time of many swings."""
    length, count, division = p["L"], int(round(p["n"])), p["c"]
    period = 2 * math.pi * math.sqrt(length / G)
    numbers = np.arange(1, MOST_SWINGS + 1)
    readings = stopwatch_readings(period, division, int(round(p["attempt"])))
    limits = (division / 2 + REACTION) / numbers
    periods = readings / numbers
    reading = float(readings[count - 1])

    t = np.linspace(0, count * period, 40 * count + 1)
    angle = math.radians(8) * np.cos(2 * math.pi * t / period)
    x, y = length * np.sin(angle), -length * np.cos(angle)
    # The hand makes a turn in 10 s, jumps by whole divisions and ends on the reading.
    shown = division * np.floor(t * reading / t[-1] / division + 1e-6)
    turn = 2 * math.pi * shown / 10
    cx, cy, radius = 1.0, -0.5, 0.42
    circle = np.linspace(0, 2 * math.pi, 121)
    ticks = 2 * math.pi * np.arange(round(10 / division)) * division / 10
    whole = 2 * math.pi * np.arange(10) / 10

    def marks(angles, inner):
        gap = np.full_like(angles, np.nan)
        return Line(
            cx + radius * np.column_stack([inner * np.sin(angles), np.sin(angles), gap]).ravel(),
            cy + radius * np.column_stack([inner * np.cos(angles), np.cos(angles), gap]).ravel(), WHITE, 1.5)

    return Run(
        t, {"t": reading, "dt": division / 2 + REACTION, "T": reading / count, "dT": float(limits[count - 1])},
        bodies=[Body(x, y, YELLOW, 24)],
        lines=[Line(np.array([-0.25, 0.25]), np.zeros(2), WHITE, 3),
               Line(np.zeros(2), np.array([0, -1.1 * length]), dash=True),
               Line(np.column_stack([0 * t, x]), np.column_stack([0 * t, y]), BLUE),
               Line(cx + radius * np.sin(circle), cy + radius * np.cos(circle), WHITE),
               marks(ticks, 0.93), marks(whole, 0.86),
               Line(cx + 0.85 * radius * np.column_stack([0 * t, np.sin(turn)]),
                    cy + 0.85 * radius * np.column_stack([0 * t, np.cos(turn)]), YELLOW, 3)],
        labels=[Label(str(i), cx + 0.7 * radius * math.sin(whole[i]), cy + 0.7 * radius * math.cos(whole[i]))
                for i in range(0, 10, 2)],
        curves=[Curve("T = t/n, с", periods, YELLOW, numbers, points=True),
                Curve("T + ΔT, с", periods + limits, GREY, numbers),
                Curve("T − ΔT, с", periods - limits, GREY, numbers)],
        curve_axis="число колебаний n", marker=count,
        view=((-0.45, 1.5), (-1.12, 0.06)), playback=float(np.clip(t[-1], 2, 12)),
        note="Оборот стрелки — 10 с. Длинные серии показаны ускоренно.",
    )


MOTIONS = (("Разгон x = t²", 0), ("Торможение x = 8t − t²", 1), ("Колебания x = 8 sin(πt/2)", 2))


def position(kind: int, t):
    if kind == 0:
        return t**2
    return 8 * t - t**2 if kind == 1 else 8 * np.sin(np.pi * t / 2)


def velocity(kind: int, t):
    if kind == 0:
        return 2 * t
    return 8 - 2 * t if kind == 1 else 4 * np.pi * np.cos(np.pi * t / 2)


def secant(p) -> Run:
    """Average velocity as the slope of a secant that turns into a tangent."""
    kind, start = int(p["kind"]), p["t0"]
    step = round(p["dt"], 6)
    x0, x1 = float(position(kind, start)), float(position(kind, start + step))
    slope = float(velocity(kind, start))
    average = (x1 - x0) / step if step else None
    t = np.linspace(0, 4, 400)
    x = position(kind, t)
    steps = np.concatenate([np.linspace(-1, -0.01, 100), [0], np.linspace(0.01, 1, 100)])
    averages = np.full_like(steps, np.nan)
    away = steps != 0
    averages[away] = (position(kind, start + steps[away]) - x0) / steps[away]
    ends = np.array([-0.5, 4.5])
    low, high = float(x.min()), float(x.max())
    margin = 0.15 * (high - low)
    lines = [Line(np.array([-0.2, 4.4]), np.zeros(2), WHITE, 1.5),
             Line(np.zeros(2), np.array([low - margin, high + margin]), WHITE, 1.5),
             Line(t, x, BLUE, 3), Line(ends, x0 + slope * (ends - start), GREY, 2, True)]
    labels = [Label("A", start - 0.12, x0 + 0.5 * margin)]
    if step:
        lines += [Line(ends, x0 + average * (ends - start), YELLOW, 2),
                  Line(np.array([start, start + step, start + step]), np.array([x0, x0, x1]), VIOLET, 2)]
        if abs(step) >= 0.3:
            labels.append(Label("B", start + step + 0.12, x1 - 0.5 * margin))
    return Run(
        STILL, {"x0": x0, "x1": x1, "dx": x1 - x0, "v": average},
        bodies=[Body(STILL + start, STILL + x0, WHITE, 12), Body(STILL + start + step, STILL + x1, YELLOW, 12)],
        lines=lines, labels=labels,
        curves=[Curve("Δx/Δt, м/с", averages, YELLOW, steps),
                Curve("скорость в точке A, м/с", np.full(2, slope), GREY, np.array([-1.0, 1.0]))],
        curve_axis="Δt, с", marker=step,
        note="Жёлтая прямая — секущая AB, пунктир — касательная в точке A." if step else
        "Точки слились: 0/0 не имеет значения. Скорость находят как предел при Δt → 0.",
        view=((-0.2, 4.4), (low - margin, high + margin)),
    )


TRUE_TIME = 2.0  # s
MOST_READINGS = 1000


def readings_series(seed: int, sigma: float, shift: float) -> np.ndarray:
    """One fixed series; a smaller number of measurements is its beginning."""
    return TRUE_TIME + shift + sigma * np.random.default_rng(seed).standard_normal(MOST_READINGS)


def histogram(p) -> Run:
    """Readings fall into the bins of a histogram that approaches a Gaussian."""
    count, sigma, shift = int(round(p["N"])), p["sigma"], p["shift"]
    values = readings_series(int(round(p["seed"])), sigma, shift)[:count]
    centre, width, bins = TRUE_TIME + shift, 0.5 * sigma, 18
    edges = centre + width * (np.arange(bins + 1) - bins / 2)
    index = np.clip(np.floor((values - edges[0]) / width).astype(int), 0, bins - 1)
    landed = index[:, None] == np.arange(bins)
    slot = np.cumsum(landed, axis=0)[np.arange(count), index] - 0.5  # place in the stack
    peak = count * width / (sigma * math.sqrt(2 * math.pi))
    top = 1.25 * max(peak, landed.sum(axis=0).max())

    frames, fall = 140, 0.08
    t = np.linspace(0, 1, frames)
    release = np.linspace(0, 1 - fall, count)
    left = 1 - np.clip((t[:, None] - release) / fall, 0, 1) ** 2
    y = slot + (1.6 * top - slot) * left
    done = (t[:, None] >= release + fall - 1e-9).astype(int)
    heights = np.stack([np.bincount(index, row, bins) for row in done])
    outline_x = np.repeat(edges, 2)
    outline_y = np.zeros((frames, 2 * bins + 2))
    outline_y[:, 1:-1] = np.repeat(heights, 2, axis=1)
    grid = np.linspace(edges[0], edges[-1], 200)
    gauss = peak * np.exp(-((grid - centre) / sigma) ** 2 / 2)

    numbers = np.arange(1, count + 1)
    means = np.cumsum(values) / numbers
    squares = np.cumsum((values - values[0]) ** 2) - numbers * (means - values[0]) ** 2
    spread = np.sqrt(np.maximum(squares[1:], 0) / numbers[:-1])
    error = spread / np.sqrt(numbers[1:])
    mean, s = float(values.mean()), float(values.std(ddof=1))
    left_x, right_x = min(edges[0], TRUE_TIME - sigma), max(edges[-1], TRUE_TIME + sigma)
    return Run(
        t * count, {"mean": mean, "s": s, "sm": s / math.sqrt(count),
                    "inside": 100 * float(np.mean(np.abs(values - mean) <= s))},
        clouds=[Cloud(np.tile(values, (frames, 1)), y, BLUE, 5)],
        lines=[Line(np.array([left_x, right_x]), np.zeros(2), WHITE),
               Line(outline_x, outline_y, BLUE, 2), Line(grid, gauss, YELLOW, 3),
               Line(np.full(2, TRUE_TIME), np.array([0, 1.03 * top]), WHITE, 2, True)],
        labels=[Label("истинное значение", TRUE_TIME, 1.09 * top)],
        curves=[Curve("среднее, с", means[1:], YELLOW, numbers[1:]),
                Curve("среднее + ошибка среднего", means[1:] + error, GREY, numbers[1:]),
                Curve("среднее − ошибка среднего", means[1:] - error, GREY, numbers[1:])],
        curve_axis="число измерений N", marker=count,
        view=((left_x, right_x), (-0.04 * top, 1.18 * top)), playback=6,
        note="Жёлтая кривая — распределение Гаусса для бесконечного числа измерений.",
    )


SIGNALS = (("Прямоугольный", 0), ("Пилообразный", 1), ("Треугольный", 2))


def signal(kind: int, phase):
    """Odd signals of unit amplitude and period 2π."""
    turn = np.asarray(phase, float) / (2 * np.pi)
    if kind == 0:
        return np.sign(np.round(np.sin(phase), 12))
    if kind == 1:
        return 2 * (turn - np.round(turn))
    return 2 / np.pi * np.arcsin(np.clip(np.sin(phase), -1, 1))


def coefficients(kind: int, count: int) -> np.ndarray:
    """Amplitudes of sin(nφ) for n = 1…count."""
    n = np.arange(1, count + 1)
    odd = n % 2
    if kind == 0:
        return 4 / (np.pi * n) * odd
    if kind == 1:
        return -2 / (np.pi * n) * (-1.0) ** n
    return 8 / (np.pi * n) ** 2 * odd * (-1.0) ** ((n - 1) // 2)


MOST_HARMONICS = 40
MEAN_SQUARES = (1.0, 1 / 3, 1 / 3)


def fourier(p) -> Run:
    """Harmonics are added one after another; the rest follows from Parseval."""
    kind, count = int(p["kind"]), int(round(p["N"]))
    numbers, spectrum = np.arange(1, MOST_HARMONICS + 1), coefficients(kind, MOST_HARMONICS)
    n, amplitudes = numbers[:count], spectrum[:count]
    x = np.linspace(-1, 1, 1201)  # t/T
    harmonics = amplitudes[:, None] * np.sin(2 * np.pi * n[:, None] * x)
    sums = np.vstack([np.zeros_like(x), np.cumsum(harmonics, axis=0)])
    smooth = 5
    t = np.linspace(0, count, smooth * count + 1)
    done = np.minimum(t.astype(int), count - 1)
    share = (t - done)[:, None]
    now = harmonics[done]
    # A narrow neighbourhood of the first maximum is resolved separately.
    fine = np.linspace(0, 0.5, 40 * count + 1)
    top = float((amplitudes @ np.sin(2 * np.pi * n[:, None] * fine)).max())
    remainder = MEAN_SQUARES[kind] - np.cumsum(spectrum**2) / 2
    rms = np.sqrt(np.maximum(remainder, 0))
    shape = signal(kind, 2 * np.pi * x)
    return Run(
        t, {"b": float(amplitudes[-1]), "top": top, "rms": float(rms[count - 1])},
        lines=[Line(np.array([-1, 1]), np.zeros(2), WHITE, 1), Line(np.array([-1, 1]), np.full(2, -2.0), WHITE, 1),
               Line(x, shape, GREY, 2, True), Line(x, now - 2.0, YELLOW, 2),
               Line(x, sums[done] + share * now, BLUE, 3)],
        labels=[Label("сумма гармоник", -0.75, 1.55, BLUE), Label("добавляемая гармоника", -0.7, -3.45, YELLOW)],
        curves=[Curve("отклонение от сигнала", rms, BLUE, numbers, points=True),
                Curve("амплитуда |bₙ|", np.abs(spectrum), YELLOW, numbers, points=True)],
        curve_axis="номер гармоники n", marker=count,
        view=((-1, 1), (-3.7, 1.8)), playback=float(np.clip(0.5 * count, 2, 10)),
        note="Пунктир — исходный сигнал. " + (
            "Скачков нет, и сумма сходится быстро." if kind == 2 else
            "Возле скачка сумма даёт выброс, который не исчезает с ростом N."),
    )


EXPERIMENTS = (
    Experiment(
        "intro.quantities", "Измерить период качаний и выяснить, как уменьшить погрешность.",
        ("Выберите цену деления 1 с и измерьте время одного колебания. Меняйте номер попытки: сколько разных значений получилось?",
         "Увеличивайте число колебаний до 30 и записывайте время t и погрешность периода ΔT.",
         "Постройте график t от n. Наклон прямой равен периоду.",
         "Возьмите секундомер с ценой деления 0,1 с и повторите опыт.",
         "При 30 колебаниях сравните результаты пяти попыток."),
        (Quantity("c", "цена деления", "с"), Quantity("attempt", "попытка"), Quantity("n", "n"),
         Quantity("t", "t", "с"), Quantity("dt", "Δt", "с"), Quantity("T", "T = t/n", "с"),
         Quantity("dT", "ΔT", "с")),
        "Чему равен период? Что уменьшает погрешность сильнее: точный секундомер или большое число колебаний?",
        (("n", "x"), ("t", "x")),
        (Parameter("c", "Цена деления секундомера", "", 0, 1, 1.0, 1, DIVISIONS),
         Parameter("n", "Число колебаний", "", 1, MOST_SWINGS, 10, 1),
         Parameter("attempt", "Номер попытки", "", 1, 10, 1, 1),
         Parameter("L", "Длина маятника", "м", 0.2, 1, 0.5, 0.05)),
        swings, axis_labels=("", "м"),
    ),
    Experiment(
        "intro.vectors-calculus", "Найти мгновенную скорость как предел средней скорости.",
        ("Выберите разгон, момент t₀ = 2 с и промежуток Δt = 1 с. Запишите среднюю скорость.",
         "Уменьшайте Δt до 0,05 с и записывайте скорость. Затем возьмите отрицательные Δt.",
         "Постройте график средней скорости от Δt. Прямая пересекает вертикальную ось в точке, равной мгновенной скорости.",
         "Измените t₀ и сравните мгновенную скорость с формулой 2t₀.",
         "Повторите для торможения и колебаний. Для колебаний берите только малые Δt."),
        (Quantity("kind", "движение"), Quantity("t0", "t₀", "с"), Quantity("dt", "Δt", "с"),
         Quantity("dx", "Δx", "м"), Quantity("v", "Δx/Δt", "м/с")),
        "К какому числу стремится средняя скорость? Почему нельзя просто подставить Δt = 0?",
        (("dt", "x"), ("v", "x")),
        (Parameter("kind", "Движение", "", 0, 2, 0, 1, MOTIONS),
         Parameter("t0", "Момент t₀", "с", 1, 3, 2, 0.1),
         Parameter("dt", "Промежуток Δt", "с", -1, 1, 1, 0.05)),
        secant, equal_axes=False, axis_labels=("t, с", "x, м"),
    ),
    Experiment(
        "intro.data-analysis", "Выяснить, как разброс и ошибка среднего зависят от числа измерений.",
        ("Установите σ = 0,1 с, сдвиг 0 и запишите s и ошибку среднего для N от 10 до 1000.",
         "Постройте график квадрата ошибки среднего от 1/N. Наклон равен σ².",
         "Сравните форму гистограммы при 30 и 1000 измерениях. Какая доля попала в интервал ±s?",
         "При N = 50 меняйте номер серии: как часто истинное значение 2,00 с лежит в пределах ошибки среднего?",
         "Добавьте сдвиг прибора 0,1 с. Помогают ли теперь повторные измерения?"),
        (Quantity("N", "N"), Quantity("seed", "серия"), Quantity("shift", "сдвиг", "с"),
         Quantity("mean", "среднее", "с"), Quantity("s", "s", "с"), Quantity("sm", "ошибка среднего", "с"),
         Quantity("inside", "в пределах ±s", "%")),
        "Что происходит с s и с ошибкой среднего при росте N? Какую ошибку нельзя устранить усреднением?",
        (("N", "1/x"), ("sm", "x²")),
        (Parameter("N", "Число измерений", "", 10, MOST_READINGS, 100, 10),
         Parameter("sigma", "Случайный разброс σ", "с", 0.02, 0.2, 0.1, 0.02),
         Parameter("shift", "Сдвиг прибора", "с", 0, 0.1, 0, 0.02),
         Parameter("seed", "Номер серии", "", 1, 30, 1, 1)),
        histogram, equal_axes=False, axis_labels=("показание, с", "число измерений"),
    ),
    Experiment(
        "intro.math-methods", "Проследить, как сумма гармоник приближается к сигналу.",
        ("Выберите прямоугольный сигнал и запишите отклонение для N = 1, 5, 9, 15, 25, 39.",
         "Постройте график квадрата отклонения от 1/N и проверьте, что при больших N точки ложатся на прямую.",
         "Следите за наибольшим значением суммы: стремится ли оно к 1?",
         "Повторите для пилообразного и треугольного сигналов.",
         "Сравните, как убывают амплитуды гармоник у сигнала со скачком и без скачка."),
        (Quantity("kind", "сигнал"), Quantity("N", "N"), Quantity("b", "b последней гармоники"),
         Quantity("top", "максимум суммы"), Quantity("rms", "отклонение")),
        "Почему среднее отклонение стремится к нулю, а выброс у скачка остаётся? У какого сигнала ряд сходится быстрее?",
        (("N", "1/x"), ("rms", "x²")),
        (Parameter("kind", "Сигнал", "", 0, 2, 0, 1, SIGNALS),
         Parameter("N", "Число гармоник N", "", 1, MOST_HARMONICS, 5, 1)),
        fourier, equal_axes=False, axis_labels=("t/T", "в долях амплитуды"),
    ),
)

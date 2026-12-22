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
        ("Поставьте «Цена деления секундомера» 1 с, «Число колебаний» 1, длину 0,5 м. Меняйте «Номер попытки» от 1 "
         "до 5 и сравнивайте показания t.",
         "Верните попытку 1. Запишите t и ΔT для 1, 5, 10, 15, 20, 25 и 30 колебаний.",
         "Постройте график: t по вертикали, n по горизонтали. Наклон прямой равен периоду.",
         "Удалите строки, выберите цену деления 0,1 с и повторите. Сравните ΔT для одного и тридцати колебаний.",
         "При 30 колебаниях запишите попытки от 1 до 5. Насколько отличаются периоды?"),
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
        scene="Слева жёлтый груз качается на голубой нити, пунктир — его положение покоя. Справа секундомер: белые "
              "штрихи — деления, жёлтая стрелка прыгает по ним, полный оборот — 10 с.\n\n"
              "На нижнем графике жёлтые точки — период, найденный по разному числу колебаний. Между серыми линиями лежит "
              "область погрешности. Вертикальная белая линия отмечает ваше число колебаний.",
        idea="Человек включает и выключает секундомер с ошибкой до 0,2 с, а стрелка показывает только целые деления. "
             "Эта погрешность Δt одна на всю серию, долгую или короткую. Если измерить время n колебаний и разделить на "
             "n, погрешность тоже разделится на n. График t от n — прямая, её наклон равен периоду.",
        explanation="Настоящий период 1,42 с. Секундомер с делением 1 с для одного колебания показывает то 1, то 2 с. По 30 "
                    "колебаниям получается 43 : 30 = 1,43 с с погрешностью 0,02 с, наклон прямой 1,42 с.\n\n"
                    "Секундомер с делением 0,1 с на одном колебании даёт погрешность 0,25 с, а на тридцати — 0,008 с. Точный "
                    "прибор уменьшил её примерно в 3 раза, а 30 колебаний — в 30 раз. Число колебаний важнее: быструю реакцию "
                    "купить нельзя. Пять попыток по 30 колебаний дают от 1,413 до 1,423 с.\n\n"
                    "Типичная ошибка — считать колебанием движение в одну сторону. Полное колебание — туда и обратно.",
    ),
    Experiment(
        "intro.vectors-calculus", "Найти мгновенную скорость как предел средней скорости.",
        ("Выберите «Разгон x = t²», «Момент t₀» 2 с и «Промежуток Δt» 1 с. Запишите среднюю скорость Δx/Δt.",
         "Повторите для Δt = 0,5; 0,2; 0,05 с и для −0,05; −0,2; −0,5; −1 с. Следите, как жёлтая прямая "
         "приближается к пунктиру.",
         "Постройте график: Δx/Δt по вертикали, Δt по горизонтали. Сдвиг прямой — это скорость в момент t₀.",
         "Поставьте Δt = 0,05 с и сравните скорость при t₀ = 1, 2 и 3 с с формулой v = 2t₀.",
         "Выберите колебания, t₀ = 2 с и Δt = 0,2; 0,1; 0,05 с. К какому числу стремится скорость?"),
        (Quantity("kind", "движение", named=True), Quantity("t0", "t₀", "с"), Quantity("dt", "Δt", "с"),
         Quantity("dx", "Δx", "м"), Quantity("v", "Δx/Δt", "м/с")),
        "К какому числу стремится средняя скорость? Почему нельзя просто подставить Δt = 0?",
        (("dt", "x"), ("v", "x")),
        (Parameter("kind", "Движение", "", 0, 2, 0, 1, MOTIONS),
         Parameter("t0", "Момент t₀", "с", 1, 3, 2, 0.1),
         Parameter("dt", "Промежуток Δt", "с", -1, 1, 1, 0.05)),
        secant, equal_axes=False, axis_labels=("t, с", "x, м"),
        scene="Голубая кривая показывает, где тело находится в каждый момент. Белая точка A — момент t₀, жёлтая B — "
              "момент t₀ + Δt. Жёлтая прямая проходит через A и B, серый пунктир — касательная в точке A. Фиолетовый "
              "уголок — отрезки Δt и Δx.\n\n"
              "На нижнем графике жёлтая линия — средняя скорость при разных Δt, серая — мгновенная. Белая вертикаль "
              "отмечает ваш Δt.",
        idea="Средняя скорость — это Δx/Δt, наклон прямой AB. Когда B приближается к A, прямая превращается в "
             "касательную, а средняя скорость — в мгновенную скорость в точке A. Это число называют производной. Для x "
             "= t² средняя скорость равна 2t₀ + Δt, поэтому точки графика лежат на прямой, а её сдвиг равен 2t₀.",
        explanation="При Δt = 1 с получается 5 м/с, при 0,5 — 4,5, при 0,05 — 4,05 м/с. С другой стороны: 3; 3,5; 3,95 м/с. "
                    "Оба ряда сходятся к 4 м/с, это и есть сдвиг прямой. Для t₀ = 1 и 3 с скорости стремятся к 2 и 6 м/с. Для "
                    "колебаний при t₀ = 2 с получается −12,36; −12,52; −12,55, предел −4π ≈ −12,57 м/с. Минус означает "
                    "движение назад.\n\n"
                    "При Δt = 0 обе точки совпадают, и выходит 0 : 0. Такое деление ничего не означает, поэтому берут всё "
                    "меньшие Δt и смотрят, к чему стремится ответ.\n\n"
                    "Типичная ошибка — вычислять мгновенную скорость как x : t. Для t₀ = 2 с это 2 м/с, а верно 4 м/с.",
    ),
    Experiment(
        "intro.data-analysis", "Выяснить, как разброс и ошибка среднего зависят от числа измерений.",
        ("Поставьте «Случайный разброс σ» 0,1 с, «Сдвиг прибора» 0, «Номер серии» 4. Запишите s и ошибку среднего "
         "для «Число измерений» 10, 20, 50, 100, 200, 500 и 1000.",
         "Постройте график: квадрат ошибки среднего по вертикали, 1/N по горизонтали. Сравните наклон с σ² = 0,01 "
         "с².",
         "Нажмите «Запустить» при N = 30 и N = 1000. Какая гистограмма ближе к жёлтой кривой? Какая доля попала в "
         "пределы ±s?",
         "Поставьте N = 50 и переберите серии от 1 до 10. Сколько раз среднее отличается от 2 с не больше чем на "
         "ошибку среднего?",
         "Поставьте серию 4 и сдвиг прибора 0,1 с. Сравните среднее при N = 50 и N = 1000."),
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
        scene="Голубые точки — отдельные показания прибора. Они падают в столбики, голубой контур — гистограмма. Жёлтая "
              "кривая — распределение Гаусса, белый пунктир — истинное значение 2 с.\n\n"
              "На нижнем графике жёлтая кривая — среднее по первым N измерениям, серые линии — границы ошибки среднего. "
              "Белая вертикаль отмечает выбранное число N.",
        idea="Случайные ошибки бывают в обе стороны и при усреднении частично гасят друг друга. Разброс отдельных "
             "показаний s при этом не уменьшается, а ошибка среднего равна s/√N. Её квадрат равен s²/N, поэтому график "
             "от 1/N близок к прямой с наклоном σ². Сдвиг прибора всегда в одну сторону, и усреднение его не убирает.",
        explanation="В серии 4 разброс s всегда около 0,1 с. Ошибка среднего падает с 0,032 с при N = 10 до 0,0032 с при N = "
                    "1000: измерений в 100 раз больше, точность в 10 раз выше. Наклон 0,0105 с², близко к σ². В пределы ±s при "
                    "N = 1000 попало 69 %, теория даёт 68 %. В других сериях наклон заметно гуляет: при N = 10 разброс оценён "
                    "грубо.\n\n"
                    "При N = 50 среднее укладывается в свою ошибку в 5 сериях из 10. Обычно таких около двух третей, промах — "
                    "не поломка.\n\n"
                    "Со сдвигом 0,1 с среднее останется около 2,1 с при любом N. Эту ошибку устраняет только проверка прибора. "
                    "Типичная ошибка — считать, что много измерений исправят плохой прибор.",
    ),
    Experiment(
        "intro.math-methods", "Проследить, как сумма гармоник приближается к сигналу.",
        ("Выберите сигнал «Прямоугольный». Нажмите «Запустить» при N = 5 и посмотрите, как гармоники складываются.",
         "Запишите отклонение и максимум суммы для «Число гармоник N» 9, 15, 25 и 39.",
         "Постройте график: квадрат отклонения по вертикали, 1/N по горизонтали. Прямая почти через ноль означает, "
         "что при бесконечном N отклонение исчезнет.",
         "Проверьте максимум суммы: стремится ли он к 1, к высоте самого сигнала?",
         "Удалите строки и повторите для треугольного сигнала. Сравните отклонение и амплитуду последней гармоники "
         "при N = 39."),
        (Quantity("kind", "сигнал", named=True), Quantity("N", "N"), Quantity("b", "b последней гармоники"),
         Quantity("top", "максимум суммы"), Quantity("rms", "отклонение")),
        "Почему среднее отклонение стремится к нулю, а выброс у скачка остаётся? У какого сигнала ряд сходится быстрее?",
        (("N", "1/x"), ("rms", "x²")),
        (Parameter("kind", "Сигнал", "", 0, 2, 0, 1, SIGNALS),
         Parameter("N", "Число гармоник N", "", 1, MOST_HARMONICS, 5, 1)),
        fourier, equal_axes=False, axis_labels=("t/T", "в долях амплитуды"),
        scene="Серый пунктир вверху — сигнал, который нужно собрать, голубая кривая — сумма уже сложенных гармоник. "
              "Жёлтая волна внизу — гармоника, которую добавляют сейчас.\n\n"
              "На нижнем графике голубые точки — среднее отклонение суммы от сигнала, жёлтые — амплитуды гармоник. Белая "
              "вертикаль отмечает выбранное N.",
        idea="Ряд Фурье собирает любой повторяющийся сигнал из синусоид с частотами 1, 2, 3… Чем больше слагаемых, тем "
             "точнее сумма. У сигнала со скачком амплитуды убывают медленно, как 1/n, и квадрат отклонения убывает как "
             "1/N. Поэтому выбраны оси, на которых получается почти прямая.",
        explanation="У прямоугольного сигнала отклонение падает с 0,201 при N = 9 до 0,101 при N = 39, наклон графика около "
                    "0,35. Максимум суммы не стремится к 1: он останавливается у 1,179. Выброс не исчезает, а становится уже и "
                    "прижимается к скачку. Узкий выброс почти не влияет на среднее, поэтому среднее отклонение всё равно идёт "
                    "к нулю.\n\n"
                    "У треугольного сигнала скачка нет. При N = 39 отклонение всего 0,0009, а последняя гармоника 0,0005 "
                    "против 0,033 у прямоугольного: её амплитуда убывает как 1/n². Этот ряд сходится гораздо быстрее.\n\n"
                    "Типичная ошибка — ждать, что чётное N улучшит сумму. У этих двух сигналов чётные гармоники равны нулю.",
    ),
)

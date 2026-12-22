"""Checks shared by the test suite and the authors of experiments.

    python -m src.model.experiment_check                  # every experiment
    python -m src.model.experiment_check mechanics.hooke  # selected slugs
"""
import itertools
import math
import random
import sys
import time

import numpy as np

from .content_check import markup_issues
from .curriculum import BY_SLUG
from .experiments import EXPERIMENTS, Experiment
from .lab_analysis import TRANSFORMS, transform

# The bench recalculates while the slider moves.
SECONDS = 0.4
CORNERS = 12
# Shortest texts that can still explain a work to a newcomer.
EXPLANATIONS = {"scene": 120, "idea": 120, "explanation": 200}


def run_issues(run) -> list[str]:
    """Shapes and values of one run."""
    issues, count = [], len(run.time)
    if count > 1 and not (np.diff(run.time) > 0).all():
        issues.append("время не возрастает")
    if not (run.bodies or run.lines or run.clouds or run.heatmaps):
        issues.append("на установке ничего нет")
    if not run.curves:
        issues.append("нет графика")
    parts = [(f"тело {i}", (b.x, b.y), {(count,)}) for i, b in enumerate(run.bodies)]
    parts += [(f"облако {i}", (c.x, c.y), {(count, c.x.shape[-1]), (c.x.shape[-1],)})
              for i, c in enumerate(run.clouds)]
    parts += [(f"линия {i}", (np.nan_to_num(s.x), np.nan_to_num(s.y)),
               {(count, s.x.shape[-1]), (s.x.shape[-1],)}) for i, s in enumerate(run.lines)]
    parts += [(f"карта {i}", (h.values,), {h.values.shape[-2:], (count, *h.values.shape[-2:])})
              for i, h in enumerate(run.heatmaps)]
    parts += [(f"график {c.label}", (np.nan_to_num(c.y), run.time if c.x is None else c.x),
               {(count,)} if c.x is None else {c.x.shape}) for c in run.curves]
    for name, arrays, shapes in parts:
        for array in arrays:
            if array.shape not in shapes:
                issues.append(f"{name}: форма {array.shape}, ожидалась одна из {sorted(shapes)}")
            elif not np.isfinite(array).all():
                issues.append(f"{name}: NaN или бесконечность")
    for curve in run.curves:
        if curve.x is None and count == 1:
            issues.append(f"график {curve.label}: в неподвижном опыте укажите x")
        if not np.isfinite(curve.y).any():
            issues.append(f"график {curve.label}: нет точек")
    for key, value in run.results.items():
        if value is not None and not math.isfinite(value):
            issues.append(f"результат {key}: {value}")
    return issues


def _changes_scene(item: Experiment, parameter) -> bool:
    """Whether the ends of a slider (or two choices) draw different pictures."""
    ends = [value for _, value in parameter.choices] or [parameter.minimum, parameter.maximum]
    pictures = []
    for value in (ends[0], ends[-1]):
        run = item.run(**{parameter.key: value})
        parts = [(part.x, part.y) for part in (*run.bodies, *run.lines, *run.clouds)]
        parts += [(heat.values,) for heat in run.heatmaps]
        pictures.append([array for part in parts for array in part])
    first, second = pictures
    return len(first) != len(second) or any(
        a.shape != b.shape or not np.allclose(a, b, rtol=1e-3, equal_nan=True)
        for a, b in zip(first, second))


def experiment_issues(item: Experiment, limit: float = SECONDS) -> list[str]:
    """Return human-readable problems; an empty list means the work is ready."""
    issues = [] if item.slug in BY_SLUG else [f"темы {item.slug} нет в программе"]
    for name, least in EXPLANATIONS.items():
        if len(getattr(item, name)) < least:
            issues.append(f"{name}: пояснение короче {least} знаков")
    if not any(_changes_scene(item, p) for p in item.parameters):
        issues.append("ни один параметр не меняет установку: опыт не интерактивен")
    for text in (item.goal, item.question, *item.steps, item.scene, item.idea, item.explanation):
        issues += [f"«{text[:30]}…»: {x}" for x in markup_issues(text)]
        if "\\(" in text:
            issues.append(f"«{text[:30]}…»: в задании нельзя использовать LaTeX")
    if not 3 <= len(item.steps) <= 6:
        issues.append(f"шагов {len(item.steps)}, нужно 3–6")
    for p in item.parameters:
        allowed = [value for _, value in p.choices]
        if not (p.default in allowed if p.choices else p.minimum <= p.default <= p.maximum):
            issues.append(f"параметр {p.key}: недопустимое значение по умолчанию")
        for value in () if p.choices else (p.maximum, p.default):
            steps = (value - p.minimum) / p.step
            if abs(steps - round(steps)) > 1e-6:
                issues.append(f"параметр {p.key}: до {value} не укладывается целое число шагов")
    ranges = [[v for _, v in p.choices] or [p.minimum, p.maximum] for p in item.parameters]
    corners = list(itertools.product(*ranges))
    corners = random.Random(1).sample(corners, min(CORNERS, len(corners)))
    keys = [p.key for p in item.parameters]
    for values in ({}, *(dict(zip(keys, corner)) for corner in corners)):
        started = time.perf_counter()
        try:
            run = item.run(**values)
        except Exception as error:  # report any failure of the model with its input
            issues.append(f"{values}: {type(error).__name__}: {error}")
            continue
        seconds = time.perf_counter() - started
        if seconds > limit:
            issues.append(f"{values}: расчёт {seconds:.2f} с, нужно до {limit}")
        issues += [f"{values}: {x}" for x in run_issues(run)]
        if not values:
            known = set(item.defaults()) | set(run.results)
            columns = {column.key for column in item.columns}
            issues += [f"столбец {key}: нет такого значения" for key in sorted(columns - known)]
            named = {column.key for column in item.columns if column.named}
            listed = {p.key for p in item.parameters if p.choices}
            issues += [f"столбец {key}: named только для параметра со списком" for key in named - listed]
            for key, name in item.axes:
                if key in named:
                    issues.append(f"ось {key}: названия нельзя отложить на графике")
                if key not in columns or name not in TRANSFORMS:
                    issues.append(f"ось ({key}, {name}) не найдена")
            for key, name in item.axes:
                value = (item.defaults() | run.results).get(key)
                if value is not None and name in TRANSFORMS and transform(name, value) is None:
                    issues.append(f"ось ({key}, {name}) не определена при значениях по умолчанию")
    return issues


def main(slugs: list[str]) -> int:
    sys.stdout.reconfigure(errors="replace")
    failed = False
    for slug in slugs or EXPERIMENTS:
        issues = (experiment_issues(EXPERIMENTS[slug]) if slug in EXPERIMENTS
                  else ["опыт не найден"])
        failed |= bool(issues)
        print(f"{'✗' if issues else '✓'} {slug}")
        for issue in issues:
            print("   ", issue)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

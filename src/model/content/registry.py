"""Registration and discovery of lessons.

A lesson module calls :func:`register_lesson` once when it is imported. Title and
level come from the programme map, so a lesson cannot disagree with it.
"""
from importlib import import_module
from pkgutil import walk_packages

from ..curriculum import BY_SLUG

CONTENT_REGISTRY: list[dict] = []


def register_lesson(slug: str, theory: str, formulas: list[dict], questions: list[dict],
                    prerequisites: list[str] = (), outcomes: list[str] = (),
                    examples: list[dict] = (), problems: list[dict] = ()) -> None:
    """Add one lesson to the course. ``docs/authoring.md`` describes every part.

    Raises:
        ValueError: when the slug is not in the programme or is already taken.
    """
    entry = BY_SLUG.get(slug)
    if entry is None:
        raise ValueError(f"Темы {slug} нет в src/model/curriculum.py")
    if any(lesson["slug"] == slug for lesson in CONTENT_REGISTRY):
        raise ValueError(f"Урок {slug} зарегистрирован дважды")
    CONTENT_REGISTRY.append({
        "slug": slug, "title": entry.title, "grade": entry.grade, "section": entry.section,
        "theory": theory, "formulas": list(formulas), "questions": list(questions),
        "prerequisites": list(prerequisites), "outcomes": list(outcomes),
        "examples": list(examples), "problems": list(problems),
    })


def load_lessons() -> None:
    """Import every lesson module of the package; works in frozen builds too."""
    package = import_module(__package__)
    for module in walk_packages(package.__path__, package.__name__ + ".", onerror=_reraise):
        if module.name != __name__:
            import_module(module.name)


def _reraise(name: str) -> None:
    raise ImportError(f"Не удалось загрузить {name}")

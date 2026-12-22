"""
Content registry for Tragictory Physics database seeding.

This module provides a registry system for managing educational content
that will be loaded into the database during the seeding process.

Content modules are discovered automatically via load_all_content().
Each content module at any depth under src/model/content/ that does not
start with '__' or equal 'registry' is imported, which triggers their
register_content() call and populates CONTENT_REGISTRY.
"""

import importlib
import pkgutil
import sys
from pathlib import Path

CONTENT_REGISTRY = []

def register_content(grade: int, title: str, has_simulation: bool, theory_html: str,
                     formulas: list, questions: list | None = None, grade_desc: str = "",
                     prerequisites: list | None = None, outcomes: list | None = None,
                     examples: list | None = None, problems: list | None = None) -> None:
    """Register one lesson. ``docs/authoring.md`` describes the format in full.

    Args:
        grade: 7-11 for school, 12 for general physics, 13 for theoretical physics.
        title: Lesson title, exactly as listed in ``src/model/curriculum.py``.
        has_simulation: Whether an experiment is registered under the same title.
        theory_html: Lesson text; formulas are written inline as ``\\( … \\)``.
        formulas: Summary cards with ``formula_latex`` and ``description``.
        questions: ``text``, ``options``, ``correct_index`` and ``explanation``.
        grade_desc: Kept for older lesson modules; the curriculum describes levels.
        prerequisites: Slugs of lessons worth reading first.
        outcomes: What the reader will be able to do.
        examples: Worked examples with ``title``, ``task`` and ``solution``.
        problems: Numeric problems with ``id``, ``text``, ``answer``, ``unit``,
            ``hints``, ``solution`` and optional ``tolerance``, ``difficulty``.
    """
    CONTENT_REGISTRY.append({
        "grade": grade,
        "grade_desc": grade_desc,
        "title": title,
        "has_simulation": has_simulation,
        "theory": theory_html,
        "formulas": formulas,
        "questions": questions or [],
        "prerequisites": prerequisites or [],
        "outcomes": outcomes or [],
        "examples": examples or [],
        "problems": problems or [],
    })


def load_all_content() -> None:
    """Dynamically import all content modules to populate CONTENT_REGISTRY.

    Walks every Python module found recursively inside the
    ``src.model.content`` package, skipping:
    - Files/packages whose name starts with ``__`` (e.g. ``__init__``).
    - The ``registry`` module itself.

    Importing each module executes its top-level ``register_content()``
    call, which appends an entry to CONTENT_REGISTRY.
    """
    package_name = __name__.rsplit('.', 1)[0]  # 'src.model.content'
    package_path = str(Path(__file__).parent)

    for finder, module_name, is_pkg in pkgutil.walk_packages(
        path=[package_path],
        prefix=package_name + '.',
        onerror=lambda name: None,
    ):
        # Extract the leaf name (after the last dot)
        leaf = module_name.rsplit('.', 1)[-1]

        if leaf.startswith('__') or leaf == 'registry':
            continue

        if module_name not in sys.modules:
            importlib.import_module(module_name)

"""Create a stub for one planned lesson; an existing file is never overwritten.

    python scripts/generate_curriculum.py mechanics.sound
    python scripts/generate_curriculum.py --planned      # list what is missing
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model.content import CONTENT_REGISTRY  # noqa: E402
from src.model.curriculum import BY_SLUG, ENTRIES, GENERAL, THEORY, Entry, grade_label  # noqa: E402

TEMPLATE = '''from ..registry import register_content

THEORY = r"""
<h2>{title}</h2>
"""

register_content(
    grade={grade},
    title="{title}",
    has_simulation=False,
    theory_html=THEORY,
    prerequisites=[],
    outcomes=[],
    formulas=[],
    examples=[],
    questions=[],
    problems=[],
)
'''


def lesson_path(entry: Entry, content: Path) -> Path:
    """Where the module of a lesson lives inside ``src/model/content``."""
    folder = {GENERAL: "general", THEORY: "theory"}.get(entry.grade, f"grade_{entry.grade}")
    return content / folder / f"topic_{entry.slug.split('.')[1].replace('-', '_')}.py"


def create(entry: Entry, content: Path) -> Path:
    """Write the stub and return its path. Raises FileExistsError."""
    path = lesson_path(entry, content)
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "__init__.py").touch()
    with path.open("x", encoding="utf-8") as file:
        file.write(TEMPLATE.format(title=entry.title, grade=entry.grade))
    return path


def main(arguments: list[str]) -> int:
    ready = {lesson["title"] for lesson in CONTENT_REGISTRY}
    if arguments == ["--planned"]:
        for entry in ENTRIES:
            if entry.title not in ready:
                print(f"{entry.slug:35} {grade_label(entry.grade):22} {entry.title}")
        return 0
    if len(arguments) != 1 or arguments[0] not in BY_SLUG:
        print(__doc__, file=sys.stderr)
        return 2
    entry = BY_SLUG[arguments[0]]
    if entry.title in ready:
        print(f"Урок «{entry.title}» уже есть", file=sys.stderr)
        return 1
    print(create(entry, ROOT / "src/model/content"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

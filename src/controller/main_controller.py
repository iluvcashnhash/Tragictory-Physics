"""Bridge between the local pages and the course database.

``course()`` hands over one snapshot; the remaining slots record what the reader
does. Numeric answers never leave Python: the page only learns whether the value
is right.
"""
import hashlib
import json
import logging
import sqlite3

from PyQt6.QtCore import QObject, pyqtSlot

from ..model.answers import is_correct, parse_number
from ..model.curriculum import BY_SLUG, LEVELS, POSITION, SECTIONS, grade_label
from ..model.experiments import EXPERIMENTS
from ..model.repository import CourseRepository
from ..view.bench import ExperimentBench
from ..view.journal import Journal
from ..view.main_window import MainWindow

DEFAULT_TOLERANCE = 0.03
log = logging.getLogger(__name__)


def question_key(text: str) -> str:
    """Progress key that survives reordering of questions."""
    return "q:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _items(details: dict, name: str, kind: type) -> list:
    """List from a stored lesson without elements of an unexpected type."""
    value = details.get(name)
    return [item for item in value if isinstance(item, kind)] if isinstance(value, list) else []


class MainController(QObject):
    def __init__(self):
        super().__init__()
        self.repository = CourseRepository()
        self.answers: dict[tuple[int, str], tuple[float, float]] = {}
        self.lessons = {row["id"]: self._lesson(row) for row in self.repository.lessons()}
        self.main_window = MainWindow(self)

    def _lesson(self, row: dict) -> dict:
        """Prepare a stored lesson for the page and put its answers aside."""
        details = row.pop("details")
        entry = BY_SLUG.get(row["slug"])
        experiment = EXPERIMENTS.get(row["slug"])
        return row | {
            "level": grade_label(row["grade"]),
            "section": entry.section if entry else None,
            "experiment": experiment is not None,
            "goal": experiment.goal if experiment else "",
            "questions": [q | {"key": question_key(q["text"])} for q in row["questions"]],
            "problems": self._problems(row["id"], details),
            "prerequisites": _items(details, "prerequisites", str),
            "outcomes": _items(details, "outcomes", str),
            "examples": _items(details, "examples", dict),
        }

    def _problems(self, topic: int, details: dict) -> list[dict]:
        problems = []
        for problem in _items(details, "problems", dict):
            try:
                expected = float(problem["answer"]), float(problem.get("tolerance", DEFAULT_TOLERANCE))
                item = {"key": f"p:{problem['id']}", "text": str(problem["text"]),
                        "unit": str(problem.get("unit", "")), "solution": str(problem["solution"]),
                        "difficulty": int(problem.get("difficulty", 1)),
                        "hints": [str(hint) for hint in problem.get("hints", [])]}
            except (KeyError, TypeError, ValueError):
                log.warning("Пропущена повреждённая задача в теме %s", topic)
                continue
            self.answers[topic, item["key"]] = expected
            problems.append(item)
        return problems

    def snapshot(self) -> dict:
        """Lessons in programme order, the whole map and the reader's progress."""
        last = len(POSITION)
        lessons = sorted(self.lessons.values(),
                         key=lambda x: (x["grade"], POSITION.get(x["slug"], last), x["id"]))
        ready = {x["slug"]: x["id"] for x in lessons if x["slug"]}
        group = {grade: key for key, _, grades in LEVELS for grade in grades}
        return {
            "topics": lessons,
            "levels": [{"id": key, "title": title} for key, title, _ in LEVELS],
            "program": [{"id": section.id, "title": section.title, "lessons": [
                {"slug": e.slug, "title": e.title, "level": group[e.grade],
                 "label": grade_label(e.grade), "topic": ready.get(e.slug)}
                for e in section.entries]} for section in SECTIONS],
            "progress": self.repository.progress(),
            "resume": self.repository.last_opened(),
        }

    @pyqtSlot(result=str)
    def course(self) -> str:
        return json.dumps(self.snapshot(), ensure_ascii=False)

    def _save(self, action, *arguments) -> bool:
        """A full or read-only disk must not interrupt the lesson."""
        try:
            action(*arguments)
            return True
        except sqlite3.Error:
            log.exception("Не удалось сохранить прогресс")
            return False

    @pyqtSlot(int)
    def opened(self, topic: int) -> None:
        if topic in self.lessons:
            self._save(self.repository.mark_opened, topic)

    @pyqtSlot(int, str, bool, result=bool)
    def answered(self, topic: int, item: str, correct: bool) -> bool:
        """Record a quiz answer. Returns whether it was saved."""
        lesson = self.lessons.get(topic)
        if not lesson or item not in {q["key"] for q in lesson["questions"]}:
            return False
        return self._save(self.repository.record_attempt, topic, item, correct)

    @pyqtSlot(int, str, str, result=str)
    def solve(self, topic: int, item: str, text: str) -> str:
        """Check a typed number: ``right``, ``wrong`` or ``invalid``.

        ``-unsaved`` is appended when the attempt could not be stored.
        """
        value = parse_number(text)
        if value is None or (topic, item) not in self.answers:
            return "invalid"
        expected, tolerance = self.answers[topic, item]
        correct = is_correct(expected, value, tolerance)
        stored = self._save(self.repository.record_attempt, topic, item, correct)
        return ("right" if correct else "wrong") + ("" if stored else "-unsaved")

    @pyqtSlot(int)
    def experiment(self, topic: int) -> None:
        """Open the laboratory work of a lesson unless one is already open."""
        lesson = self.lessons.get(topic)
        if not lesson or not lesson["experiment"] or self.main_window.bench is not None:
            return
        item = EXPERIMENTS[lesson["slug"]]
        journal = Journal(item, self.repository.load_report(topic))
        journal.changed.connect(lambda report: journal.show_saved(
            self._save(self.repository.save_report, topic, report)))
        self.main_window.open_experiment(lesson, ExperimentBench(item), journal)

    def show(self) -> None:
        self.main_window.show()

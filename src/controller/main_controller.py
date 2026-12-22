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
from ..model.db_manager import DatabaseManager
from ..model.experiments import GUIDES
from ..view.journal import Journal
from ..view.main_window import MainWindow
from ..view.simulations.registry import get_simulation_widget, has_simulation

DEFAULT_TOLERANCE = 0.03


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
        self.db_manager = DatabaseManager()
        self.lessons = {}
        self.answers = {}
        slugs = self.db_manager.get_slugs()
        for grade in self.db_manager.get_grades():
            for topic in self.db_manager.get_topics_by_grade(grade["id"]):
                self._add_lesson(grade["number"], topic, slugs.get(topic["id"]))
        self.main_window = MainWindow(self)

    def _add_lesson(self, grade: int, topic: dict, slug: str | None) -> None:
        key = topic["id"]
        details = self.db_manager.get_details_for_topic(key)
        questions = self.db_manager.get_questions_for_topic(key)
        for question in questions:
            question["key"] = question_key(question["question_text"])
        problems = []
        for problem in _items(details, "problems", dict):
            try:
                item = {**problem, "key": f"p:{problem['id']}", "text": str(problem["text"]),
                        "solution": str(problem["solution"]),
                        "hints": [str(hint) for hint in problem.get("hints", [])]}
                expected = float(item.pop("answer")), float(item.pop("tolerance", DEFAULT_TOLERANCE))
            except (KeyError, TypeError, ValueError):
                logging.getLogger(__name__).warning("Пропущена повреждённая задача в теме %s", key)
                continue
            self.answers[key, item["key"]] = expected
            problems.append(item)
        guide = GUIDES.get(topic["title"])
        entry = BY_SLUG.get(slug)
        self.lessons[key] = {
            "id": key, "slug": slug, "grade": grade, "level": grade_label(grade),
            "section": entry.section if entry else None,
            "title": topic["title"],
            "experiment": bool(topic["is_simulation_available"] and has_simulation(topic["title"])),
            "goal": guide.goal if guide else "",
            "theory": self.db_manager.get_theory_for_topic(key).get("content_html") or "",
            "formulas": self.db_manager.get_formulas_for_topic(key),
            "questions": questions, "problems": problems,
            "prerequisites": _items(details, "prerequisites", str),
            "outcomes": _items(details, "outcomes", str),
            "examples": _items(details, "examples", dict),
        }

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
            "progress": self.db_manager.get_progress(),
            "resume": self.db_manager.get_last_opened(),
        }

    @pyqtSlot(result=str)
    def course(self):
        return json.dumps(self.snapshot(), ensure_ascii=False)

    def _save(self, action, *arguments) -> bool:
        """A full or read-only disk must not interrupt the lesson."""
        try:
            action(*arguments)
            return True
        except sqlite3.Error:
            logging.getLogger(__name__).exception("Не удалось сохранить прогресс")
            return False

    @pyqtSlot(int)
    def opened(self, key):
        if key in self.lessons:
            self._save(self.db_manager.mark_opened, key)

    @pyqtSlot(int, str, bool, result=bool)
    def answered(self, key, item, correct):
        """Record a quiz answer. Returns whether it was saved."""
        lesson = self.lessons.get(key)
        if not lesson or item not in {q["key"] for q in lesson["questions"]}:
            return False
        return self._save(self.db_manager.record_attempt, key, item, correct)

    @pyqtSlot(int, str, str, result=str)
    def solve(self, key, item, text):
        """Check a typed number: ``right``, ``wrong`` or ``invalid``.

        ``-unsaved`` is appended when the attempt could not be stored.
        """
        if (key, item) not in self.answers:
            return "invalid"
        value = parse_number(text)
        if value is None:
            return "invalid"
        correct = is_correct(self.answers[key, item][0], value, self.answers[key, item][1])
        stored = self._save(self.db_manager.record_attempt, key, item, correct)
        return ("right" if correct else "wrong") + ("" if stored else "-unsaved")

    @pyqtSlot(int)
    def experiment(self, key):
        lesson = self.lessons.get(key)
        if not lesson or not lesson["experiment"] or self.main_window.simulation is not None:
            return
        journal = None
        if lesson["title"] in GUIDES:
            journal = Journal(GUIDES[lesson["title"]], self.db_manager.load_report(key))
            journal.changed.connect(lambda report: journal.show_saved(
                self._save(self.db_manager.save_report, key, report)))
        self.main_window.open_experiment(lesson, get_simulation_widget(lesson["title"]), journal)

    def show(self):
        self.main_window.show()

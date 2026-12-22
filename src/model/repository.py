"""Everything the application reads from and writes to the course database."""
from collections import defaultdict
import json
import logging
import sqlite3

from .database import connect

log = logging.getLogger(__name__)


class CourseRepository:
    """Owns one connection. Damaged records are logged and skipped, never fatal."""

    def __init__(self) -> None:
        self._db = connect()

    def close(self) -> None:
        self._db.close()

    # Lessons --------------------------------------------------------------
    def lessons(self) -> list[dict]:
        """All lessons with their content, in the order they were added."""
        slugs = dict(self._db.execute("SELECT topic_id, slug FROM course_items"))
        theory, formulas, questions = defaultdict(list), defaultdict(list), defaultdict(list)
        for topic, html in self._db.execute(
                "SELECT topic_id, content_html FROM theory_blocks ORDER BY id"):
            theory[topic].append(html or "")
        for topic, latex, description in self._db.execute(
                "SELECT topic_id, formula_latex, description FROM formulas ORDER BY id"):
            formulas[topic].append({"formula_latex": latex, "description": description or ""})
        for topic, *row in self._db.execute(
                "SELECT topic_id, id, question_text, options_json, correct_index, explanation "
                "FROM questions ORDER BY id"):
            if question := self._question(topic, *row):
                questions[topic].append(question)
        return [{
            "id": topic, "slug": slugs.get(topic), "grade": grade, "title": title,
            "theory": "\n".join(theory[topic]), "formulas": formulas[topic],
            "questions": questions[topic], "details": self._object(details, f"урок {topic}"),
        } for topic, grade, title, details in self._db.execute(
            "SELECT topics.id, number, title, details_json FROM topics "
            "JOIN grades ON grades.id = grade_id ORDER BY number, topics.id")]

    @staticmethod
    def _question(topic: int, key: int, text: str, options_json: str, index: int,
                  explanation: str) -> dict | None:
        try:
            options = json.loads(options_json)
        except (TypeError, ValueError):
            options = None
        if (not isinstance(options, list) or not all(isinstance(x, str) for x in options)
                or not isinstance(index, int) or not 0 <= index < len(options)):
            log.warning("Пропущен повреждённый вопрос %s в теме %s", key, topic)
            return None
        return {"text": text, "options": options, "correct_index": index,
                "explanation": explanation}

    @staticmethod
    def _object(text: str | None, what: str) -> dict:
        try:
            value = json.loads(text) if text else {}
        except (TypeError, ValueError):
            value = None
        if not isinstance(value, dict):
            log.warning("Повреждены данные: %s", what)
            return {}
        return value

    # Progress -------------------------------------------------------------
    def record_attempt(self, topic: int, item: str, correct: bool) -> None:
        """Store one answer to a question (``q:…``) or a problem (``p:…``)."""
        with self._db:
            self._db.execute("INSERT INTO attempts (topic_id, item_key, correct) VALUES (?, ?, ?)",
                             (topic, item, bool(correct)))

    def progress(self) -> dict[int, dict[str, dict[str, bool]]]:
        """Return ``{topic: {item: {"solved": ever, "last": latest result}}}``."""
        result = defaultdict(dict)
        for topic, item, correct in self._db.execute(
                "SELECT topic_id, item_key, correct FROM attempts ORDER BY id"):
            solved = result[topic].get(item, {}).get("solved", False)
            result[topic][item] = {"solved": solved or bool(correct), "last": bool(correct)}
        return dict(result)

    def mark_opened(self, topic: int) -> None:
        """Remember the lesson for «Продолжить»."""
        with self._db:
            self._db.execute(
                "INSERT INTO visits (topic_id, sequence) "
                "VALUES (?, (SELECT COALESCE(MAX(sequence), 0) + 1 FROM visits)) "
                "ON CONFLICT (topic_id) DO UPDATE SET sequence = excluded.sequence", (topic,))

    def last_opened(self) -> int | None:
        row = self._db.execute(
            "SELECT topic_id FROM visits ORDER BY sequence DESC LIMIT 1").fetchone()
        return row[0] if row else None

    # Laboratory -----------------------------------------------------------
    def save_report(self, topic: int, report: dict) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO lab_reports (topic_id, report_json) VALUES (?, ?) "
                "ON CONFLICT (topic_id) DO UPDATE SET report_json = excluded.report_json",
                (topic, json.dumps(report, ensure_ascii=False)))

    def load_report(self, topic: int) -> dict:
        row = self._db.execute("SELECT report_json FROM lab_reports WHERE topic_id = ?",
                               (topic,)).fetchone()
        return self._object(row[0], f"журнал {topic}") if row else {}

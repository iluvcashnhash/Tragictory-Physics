"""Deliver the shipped course into the reader's database.

``course_items`` remembers the fingerprint of every delivered lesson. While the
stored lesson still matches it, a newer release may replace the lesson in place,
keeping its id and therefore progress and lab reports. A mismatch means that the
reader edited the lesson, and a missing topic means it was deleted: both choices
are respected.
"""
import json
import sqlite3

from .content import CONTENT_REGISTRY
from .curriculum import BY_TITLE, GRADE_DESCRIPTIONS, POSITION
from .db_setup import get_connection
from .fingerprint import lesson_fingerprint
from .legacy_course import LEGACY_FINGERPRINTS

DETAIL_KEYS = ("prerequisites", "outcomes", "examples", "problems")


def _rows(lesson: dict) -> tuple:
    """Convert a registered lesson to the exact values stored in the database."""
    formulas = [(f.get("formula_latex", ""), f.get("description", "")) for f in lesson["formulas"]]
    questions = [(q.get("text", ""), json.dumps(q.get("options", []), ensure_ascii=False),
                  q.get("correct_index", 0), q.get("explanation", ""))
                 for q in lesson["questions"]]
    details = {key: lesson[key] for key in DETAIL_KEYS if lesson.get(key)}
    return (lesson["title"], bool(lesson["has_simulation"]), lesson["theory"], formulas, questions,
            json.dumps(details, ensure_ascii=False, sort_keys=True) if details else "")


def _stored_fingerprint(conn: sqlite3.Connection, topic_id: int) -> str:
    title, simulation, details = conn.execute(
        "SELECT title, is_simulation_available, details_json FROM topics WHERE id = ?",
        (topic_id,)).fetchone()
    theory = conn.execute("SELECT content_html FROM theory_blocks WHERE topic_id = ? ORDER BY id",
                          (topic_id,)).fetchone()
    return lesson_fingerprint(
        title, simulation, theory[0] if theory else "",
        conn.execute("SELECT formula_latex, description FROM formulas "
                     "WHERE topic_id = ? ORDER BY id", (topic_id,)),
        conn.execute("SELECT question_text, options_json, correct_index, explanation "
                     "FROM questions WHERE topic_id = ? ORDER BY id", (topic_id,)),
        details)


def _write(conn: sqlite3.Connection, topic_id: int | None, grade_id: int, rows: tuple) -> int:
    """Insert a lesson, or replace the content of an existing topic."""
    title, simulation, theory, formulas, questions, details = rows
    values = (grade_id, title, simulation, details)
    if topic_id is None:
        topic_id = conn.execute(
            "INSERT INTO topics (grade_id, title, is_simulation_available, details_json) "
            "VALUES (?, ?, ?, ?)", values).lastrowid
    else:
        conn.execute("UPDATE topics SET grade_id = ?, title = ?, is_simulation_available = ?, "
                     "details_json = ? WHERE id = ?", (*values, topic_id))
        for table in ("theory_blocks", "formulas", "questions"):
            conn.execute(f"DELETE FROM {table} WHERE topic_id = ?", (topic_id,))
    conn.execute("INSERT INTO theory_blocks (topic_id, content_html) VALUES (?, ?)",
                 (topic_id, theory))
    conn.executemany("INSERT INTO formulas (topic_id, formula_latex, description) VALUES (?, ?, ?)",
                     [(topic_id, *row) for row in formulas])
    conn.executemany("INSERT INTO questions (topic_id, question_text, options_json, correct_index, "
                     "explanation) VALUES (?, ?, ?, ?, ?)", [(topic_id, *row) for row in questions])
    return topic_id


def _find_legacy(conn: sqlite3.Connection, slug: str, lesson: dict) -> tuple[int, str] | None:
    """Find a lesson delivered by 0.1, which kept no record of deliveries.

    An untouched lesson is recognised by its fingerprint, an edited one by its
    title, and a renamed one by the rest of its content.
    """
    if slug not in LEGACY_FINGERPRINTS:
        return None
    expected = LEGACY_FINGERPRINTS[slug]
    taken = {row[0] for row in conn.execute("SELECT topic_id FROM course_items")}
    for topic_id, title in conn.execute(
            "SELECT topics.id, title FROM topics JOIN grades ON grades.id = grade_id "
            "WHERE number = ? ORDER BY topics.id", (lesson["grade"],)).fetchall():
        if topic_id in taken:
            continue
        if title == lesson["title"] or _with_title(conn, topic_id, lesson["title"]) == expected:
            return topic_id, expected
    return None


def _with_title(conn: sqlite3.Connection, topic_id: int, title: str) -> str:
    """Fingerprint of a stored topic as if it had never been renamed."""
    conn.execute("SAVEPOINT rename")
    try:
        conn.execute("UPDATE topics SET title = ? WHERE id = ?", (title, topic_id))
        return _stored_fingerprint(conn, topic_id)
    finally:
        conn.execute("ROLLBACK TO rename")
        conn.execute("RELEASE rename")


def ensure_course() -> None:
    """Bring the database up to date with the shipped lessons, atomically."""
    if not CONTENT_REGISTRY:
        raise RuntimeError("В сборке отсутствует учебная программа")
    conn = get_connection()
    try:
        conn.execute("BEGIN IMMEDIATE")
        grades = dict(conn.execute("SELECT number, id FROM grades"))
        delivered = {slug: (topic, mark) for slug, topic, mark in
                     conn.execute("SELECT slug, topic_id, fingerprint FROM course_items")}
        existing = {row[0] for row in conn.execute("SELECT id FROM topics")}
        lessons = sorted(CONTENT_REGISTRY, key=lambda x: POSITION[BY_TITLE[x["title"]].slug])
        for lesson in lessons:
            slug = BY_TITLE[lesson["title"]].slug
            rows = _rows(lesson)
            shipped = lesson_fingerprint(*rows)
            known = delivered.get(slug)
            if known is None and existing:
                known = _find_legacy(conn, slug, lesson)
            topic_id = None
            if known:
                topic_id, mark = known
                if topic_id not in existing:
                    continue
                if mark == shipped or _stored_fingerprint(conn, topic_id) != mark:
                    # Up to date, or edited: an edited lesson never matches its old mark.
                    conn.execute("INSERT OR IGNORE INTO course_items VALUES (?, ?, ?)",
                                 (slug, topic_id, mark))
                    continue
            if lesson["grade"] not in grades:
                grades[lesson["grade"]] = conn.execute(
                    "INSERT INTO grades (number, description) VALUES (?, ?)",
                    (lesson["grade"], GRADE_DESCRIPTIONS[lesson["grade"]])).lastrowid
            topic_id = _write(conn, topic_id, grades[lesson["grade"]], rows)
            conn.execute("INSERT OR REPLACE INTO course_items VALUES (?, ?, ?)",
                         (slug, topic_id, shipped))
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    ensure_course()

"""
Database seeding module for Tragictory Physics.

This module populates the database with initial educational content
using the CONTENT_REGISTRY system for scalable content management.
"""

import json
from .db_setup import get_connection


def ensure_course() -> None:
    """Seed an empty database atomically, including concurrent first starts."""
    from .content import CONTENT_REGISTRY

    if not CONTENT_REGISTRY:
        raise RuntimeError("В сборке отсутствует учебная программа")
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("BEGIN IMMEDIATE")
        if cursor.execute("SELECT 1 FROM topics LIMIT 1").fetchone():
            return
        grade_ids = dict(cursor.execute("SELECT number, id FROM grades"))
        # Process all registered content
        for content in CONTENT_REGISTRY:
            grade = content["grade"]
            grade_desc = content["grade_desc"]
            title = content["title"]
            has_simulation = content["has_simulation"]
            theory_html = content["theory"]
            formulas = content["formulas"]
            questions = content.get("questions", [])

            # Create or get grade
            if grade not in grade_ids:
                cursor.execute(
                    "INSERT INTO grades (number, description) VALUES (?, ?)",
                    (grade, grade_desc)
                )
                grade_ids[grade] = cursor.lastrowid

            grade_id = grade_ids[grade]

            # Create topic
            cursor.execute(
                """INSERT INTO topics (grade_id, title, is_simulation_available)
                   VALUES (?, ?, ?)""",
                (grade_id, title, has_simulation)
            )
            topic_id = cursor.lastrowid

            # Create theory block
            cursor.execute(
                """INSERT INTO theory_blocks (topic_id, content_html)
                   VALUES (?, ?)""",
                (topic_id, theory_html)
            )

            # Create formulas
            for formula in formulas:
                formula_latex = formula.get("formula_latex", "")
                description = formula.get("description", "")

                cursor.execute(
                    """INSERT INTO formulas (topic_id, formula_latex, description)
                       VALUES (?, ?, ?)""",
                    (topic_id, formula_latex, description)
                )


            # Create questions
            for question in questions:
                cursor.execute(
                    """INSERT INTO questions (topic_id, question_text, options_json, correct_index)
                       VALUES (?, ?, ?, ?)""",
                    (
                        topic_id,
                        question.get("text", ""),
                        json.dumps(question.get("options", []), ensure_ascii=False),
                        question.get("correct_index", 0)
                    )
                )

        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    ensure_course()

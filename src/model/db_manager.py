"""
Database manager module for Tragictory Physics.

This module provides a singleton DatabaseManager class for handling all database
operations with proper connection management and data access methods.
"""

import json
import logging
import sqlite3
from typing import List, Dict, Optional
from .db_setup import get_connection


class DatabaseManager:
    """Singleton database manager for physics education application.
    
    Provides centralized access to database operations with connection pooling
    and data retrieval methods returning dictionaries with column names as keys.
    """
    
    _instance: Optional['DatabaseManager'] = None
    _connection: Optional[sqlite3.Connection] = None
    
    def __new__(cls) -> 'DatabaseManager':
        """Create or return the singleton instance.
        
        Returns:
            DatabaseManager: The singleton instance of DatabaseManager.
        """
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self) -> None:
        """Initialize the database manager with connection."""
        if self._connection is None:
            self._connection = get_connection()
            self._connection.row_factory = sqlite3.Row
    
    def _row_to_dict(self, row: sqlite3.Row) -> Dict:
        """Convert sqlite3.Row to dictionary.
        
        Args:
            row: SQLite row object.
            
        Returns:
            Dict: Dictionary with column names as keys.
        """
        return dict(row)
    
    def get_grades(self) -> List[Dict]:
        """Get all grades from the database.
        
        Returns:
            List[Dict]: List of grade dictionaries with keys: id, number, description.
        """
        cursor = self._connection.cursor()
        cursor.execute("SELECT id, number, description FROM grades ORDER BY number")
        rows = cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]
    
    def get_topics_by_grade(self, grade_id: int) -> List[Dict]:
        """Get topics for a specific grade.
        
        Args:
            grade_id: The ID of the grade.
            
        Returns:
            List[Dict]: List of topic dictionaries with keys: id, grade_id, title, 
                       is_simulation_available.
        """
        cursor = self._connection.cursor()
        cursor.execute(
            "SELECT id, grade_id, title, is_simulation_available FROM topics "
            "WHERE grade_id = ? ORDER BY id",
            (grade_id,)
        )
        rows = cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]
    
    def get_theory_for_topic(self, topic_id: int) -> Dict:
        """Get theory content for a specific topic.
        
        Args:
            topic_id: The ID of the topic.
            
        Returns:
            Dict: Theory block dictionary with keys: id, topic_id, content_html.
                  Returns empty dict if no theory found.
        """
        cursor = self._connection.cursor()
        cursor.execute(
            "SELECT id, topic_id, content_html FROM theory_blocks "
            "WHERE topic_id = ? LIMIT 1",
            (topic_id,)
        )
        row = cursor.fetchone()
        return self._row_to_dict(row) if row else {}
    
    def get_formulas_for_topic(self, topic_id: int) -> List[Dict]:
        """Get formulas for a specific topic.
        
        Args:
            topic_id: The ID of the topic.
            
        Returns:
            List[Dict]: List of formula dictionaries with keys: id, topic_id, 
                       formula_latex, description.
        """
        cursor = self._connection.cursor()
        cursor.execute(
            "SELECT id, topic_id, formula_latex, description FROM formulas "
            "WHERE topic_id = ? ORDER BY id",
            (topic_id,)
        )
        rows = cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]
    
    def get_questions_for_topic(self, topic_id: int) -> List[Dict]:
        """Get quiz questions for a specific topic.

        Args:
            topic_id: The ID of the topic.

        Returns:
            List[Dict]: List of question dictionaries with keys: id, topic_id,
                question_text, options (list), correct_index, explanation.
        """
        cursor = self._connection.cursor()
        cursor.execute(
            "SELECT id, topic_id, question_text, options_json, correct_index, explanation "
            "FROM questions WHERE topic_id = ? ORDER BY id",
            (topic_id,)
        )
        rows = cursor.fetchall()
        result: List[Dict] = []
        for row in rows:
            entry = self._row_to_dict(row)
            try:
                options = json.loads(entry.pop("options_json"))
                index = entry["correct_index"]
                if (not isinstance(options, list) or not isinstance(index, int)
                        or not 0 <= index < len(options)
                        or not all(isinstance(item, str) for item in options)):
                    raise ValueError("Invalid answer list")
            except (TypeError, ValueError):
                logging.getLogger(__name__).warning(
                    "Пропущен повреждённый вопрос %s в теме %s", entry["id"], topic_id
                )
                continue
            entry["options"] = options
            result.append(entry)
        return result

    def _load_object(self, text: Optional[str], what: str) -> Dict:
        """Decode a stored JSON object; damage is logged and treated as absence."""
        try:
            value = json.loads(text) if text else {}
            if not isinstance(value, dict):
                raise ValueError("Expected an object")
            return value
        except (TypeError, ValueError):
            logging.getLogger(__name__).warning("Повреждены данные: %s", what)
            return {}

    def get_details_for_topic(self, topic_id: int) -> Dict:
        """Return prerequisites, outcomes, examples and problems of a lesson."""
        row = self._connection.execute(
            "SELECT details_json FROM topics WHERE id = ?", (topic_id,)).fetchone()
        return self._load_object(row and row[0], f"урок {topic_id}")

    def get_slugs(self) -> Dict[int, str]:
        """Map topic ids to permanent slugs; the reader's own topics have none."""
        return dict(self._connection.execute("SELECT topic_id, slug FROM course_items").fetchall())

    def record_attempt(self, topic_id: int, item_key: str, correct: bool) -> None:
        """Store one answer to a question (``q:…``) or a problem (``p:…``)."""
        with self._connection:
            self._connection.execute(
                "INSERT INTO attempts (topic_id, item_key, correct) VALUES (?, ?, ?)",
                (topic_id, item_key, bool(correct)))

    def get_progress(self) -> Dict[int, Dict[str, Dict[str, bool]]]:
        """Return ``{topic: {item: {"solved": ever, "last": latest result}}}``."""
        result: Dict[int, Dict[str, Dict[str, bool]]] = {}
        for topic, key, correct in self._connection.execute(
                "SELECT topic_id, item_key, correct FROM attempts ORDER BY id"):
            state = result.setdefault(topic, {}).setdefault(key, {"solved": False, "last": False})
            state["last"] = bool(correct)
            state["solved"] |= bool(correct)
        return result

    def mark_opened(self, topic_id: int) -> None:
        """Remember the lesson for «Продолжить»."""
        with self._connection:
            self._connection.execute(
                "INSERT INTO visits (topic_id, sequence) "
                "VALUES (?, (SELECT COALESCE(MAX(sequence), 0) + 1 FROM visits)) "
                "ON CONFLICT (topic_id) DO UPDATE SET sequence = excluded.sequence", (topic_id,))

    def get_last_opened(self) -> Optional[int]:
        """Return the id of the lesson opened last."""
        row = self._connection.execute(
            "SELECT topic_id FROM visits ORDER BY sequence DESC LIMIT 1").fetchone()
        return row[0] if row else None

    def save_report(self, topic_id: int, report: Dict) -> None:
        """Store the laboratory journal of an experiment."""
        with self._connection:
            self._connection.execute(
                "INSERT INTO lab_reports (topic_id, report_json) VALUES (?, ?) "
                "ON CONFLICT (topic_id) DO UPDATE SET report_json = excluded.report_json",
                (topic_id, json.dumps(report, ensure_ascii=False)))

    def load_report(self, topic_id: int) -> Dict:
        """Return the stored journal or an empty dictionary."""
        row = self._connection.execute(
            "SELECT report_json FROM lab_reports WHERE topic_id = ?", (topic_id,)).fetchone()
        return self._load_object(row and row[0], f"журнал {topic_id}")

    def close(self) -> None:
        """Close the database connection."""
        if self._connection:
            self._connection.close()
            self._connection = None
    
    def __del__(self) -> None:
        """Cleanup when object is destroyed."""
        self.close()

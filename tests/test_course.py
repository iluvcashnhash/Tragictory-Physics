import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.model import db_setup, seed_data


class CourseTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / 'course.sqlite'
        self.enterContext(patch.object(db_setup, 'get_db_path', return_value=self.path))
        db_setup.initialize_db()
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)

    def test_first_launch(self):
        seed_data.ensure_course()
        self.assertEqual(self.db.execute(
            'SELECT COUNT(*), SUM(is_simulation_available) FROM topics'
        ).fetchone(), (42, 19))
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM questions').fetchone()[0], 42)

    def test_no_reset(self):
        seed_data.ensure_course()
        with self.db:
            self.db.execute("UPDATE topics SET title='Мой урок' WHERE id=1")
        seed_data.ensure_course()
        self.assertEqual(self.db.execute('SELECT title FROM topics WHERE id=1').fetchone()[0], 'Мой урок')

    def test_damaged_question_does_not_block_course(self):
        from src.model.db_manager import DatabaseManager
        seed_data.ensure_course()
        with self.db:
            self.db.execute("UPDATE questions SET options_json='broken' WHERE id=1")
            self.db.execute("UPDATE questions SET options_json='{}' WHERE id=2")
        manager = DatabaseManager()
        self.addCleanup(manager.close)
        with self.assertLogs("src.model.db_manager", level="WARNING"):
            for topic in (1, 2):
                self.assertEqual(manager.get_questions_for_topic(topic), [])
        self.assertTrue(manager.get_questions_for_topic(3))

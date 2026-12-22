"""Databases are created, migrated and updated without losing the reader's work."""
import copy
import gzip
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.model import database, seed_data
from src.model.content import CONTENT_REGISTRY
from src.model.experiments import EXPERIMENTS
from src.model.repository import CourseRepository

FIXTURE = Path(__file__).parent / "fixtures/course_0_1.sql.gz"
SHIPPED = len(CONTENT_REGISTRY)


class CourseCase(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "physics_data.sqlite"
        self.enterContext(patch.object(database, "get_db_path", return_value=self.path))
        self.prepare()
        database.initialize_db()
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)

    def prepare(self):
        """Hook for tests that start from an existing file."""

    def one(self, sql, *args):
        return self.db.execute(sql, args).fetchone()

    def edit(self, sql, *args):
        with self.db:
            self.db.execute(sql, args)

    def topic(self, title):
        return self.one("SELECT id FROM topics WHERE title=?", title)[0]


class NewCourseTest(CourseCase):
    def test_first_launch(self):
        seed_data.ensure_course()
        experiments = sum(x["slug"] in EXPERIMENTS for x in CONTENT_REGISTRY)
        self.assertEqual(self.one("SELECT COUNT(*), SUM(is_simulation_available) FROM topics"),
                         (SHIPPED, experiments))
        self.assertEqual(self.one("SELECT COUNT(*) FROM questions")[0],
                         sum(len(x["questions"]) for x in CONTENT_REGISTRY))
        self.assertFalse(self.path.with_name("physics_data.v1.sqlite").exists())

    def test_second_launch_changes_nothing(self):
        seed_data.ensure_course()
        before = list(self.db.iterdump())
        database.initialize_db()
        seed_data.ensure_course()
        self.assertEqual(before, list(self.db.iterdump()))

    def test_edits_and_deletions_survive(self):
        seed_data.ensure_course()
        gone = self.topic("Сила трения")
        self.edit("UPDATE topics SET title='Мой урок' WHERE title='Законы Ньютона'")
        self.edit("PRAGMA foreign_keys=ON")
        self.edit("DELETE FROM topics WHERE id=?", gone)
        seed_data.ensure_course()
        self.assertEqual(self.one("SELECT COUNT(*) FROM topics")[0], SHIPPED - 1)
        self.assertTrue(self.topic("Мой урок"))
        self.assertIsNone(self.one("SELECT 1 FROM topics WHERE title='Законы Ньютона'"))

    def test_new_release_updates_untouched_lessons_and_keeps_progress(self):
        seed_data.ensure_course()
        topic = self.topic("Законы Ньютона")
        self.edit("INSERT INTO attempts (topic_id, item_key, correct) VALUES (?, 'p:x', 1)", topic)
        self.edit("UPDATE theory_blocks SET content_html='моё' WHERE topic_id=?",
                  self.topic("Сила трения"))
        release = copy.deepcopy(CONTENT_REGISTRY)
        for lesson in release:
            lesson["theory"] += "<p>Новое</p>"
        with patch.object(seed_data, "CONTENT_REGISTRY", release):
            seed_data.ensure_course()
        theory = "SELECT content_html FROM theory_blocks WHERE topic_id=?"
        self.assertTrue(self.one(theory, topic)[0].endswith("<p>Новое</p>"))
        self.assertEqual(self.one(theory, self.topic("Сила трения"))[0], "моё")
        self.assertEqual(self.one("SELECT topic_id, item_key FROM attempts"), (topic, "p:x"))

    def test_reader_additions_block_the_update(self):
        seed_data.ensure_course()
        topic = self.topic("Законы Ньютона")
        self.edit("INSERT INTO theory_blocks (topic_id, content_html) VALUES (?, 'заметка')", topic)
        moved = self.topic("Сила трения")
        self.edit("UPDATE topics SET grade_id=(SELECT id FROM grades WHERE number=8) WHERE id=?", moved)
        release = copy.deepcopy(CONTENT_REGISTRY)
        for lesson in release:
            lesson["theory"] += "<p>Новое</p>"
        with patch.object(seed_data, "CONTENT_REGISTRY", release):
            seed_data.ensure_course()
        self.assertEqual(self.one("SELECT COUNT(*) FROM theory_blocks WHERE topic_id=?", topic)[0], 2)
        self.assertEqual(self.one("SELECT number FROM topics JOIN grades ON grades.id=grade_id "
                                  "WHERE topics.id=?", moved)[0], 8)

    def test_damaged_question_does_not_block_course(self):
        seed_data.ensure_course()
        self.edit("UPDATE questions SET options_json='broken' WHERE topic_id=1")
        self.edit("UPDATE questions SET options_json='{}' WHERE topic_id=2")
        self.edit("UPDATE topics SET details_json='[broken' WHERE id=1")
        repository = CourseRepository()
        self.addCleanup(repository.close)
        with self.assertLogs("src.model.repository", level="WARNING"):
            lessons = {lesson["id"]: lesson for lesson in repository.lessons()}
        self.assertEqual(lessons[1]["questions"] + lessons[2]["questions"], [])
        self.assertEqual(lessons[1]["details"], {})
        self.assertTrue(lessons[3]["questions"])


class UpgradeTest(CourseCase):
    """Start from a database written by the real 0.1 code."""

    def prepare(self):
        db = sqlite3.connect(self.path)
        db.executescript(gzip.decompress(FIXTURE.read_bytes()).decode("utf-8"))
        db.execute("UPDATE theory_blocks SET content_html='мои заметки' WHERE topic_id="
                   "(SELECT id FROM topics WHERE title='Сила трения')")
        db.execute("UPDATE topics SET title='Ньютон по-моему' WHERE title='Законы Ньютона'")
        grade = db.execute("SELECT id FROM grades WHERE number=7").fetchone()[0]
        db.execute("INSERT INTO topics (grade_id, title) VALUES (?, 'Собственная тема')", (grade,))
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("DELETE FROM topics WHERE title='Атмосферное давление'")
        db.execute("UPDATE topics SET grade_id=(SELECT id FROM grades WHERE number=8) "
                   "WHERE title='Фотоэффект и уравнение Эйнштейна'")
        db.execute("UPDATE topics SET title='Моя статика' WHERE title='Статика и условия равновесия'")
        db.execute("UPDATE theory_blocks SET content_html='своё' WHERE topic_id="
                   "(SELECT id FROM topics WHERE title='Моя статика')")
        self.change(db)
        db.commit()
        db.close()

    def change(self, db):
        """Hook for a different history of the same database."""

    def test_upgrade(self):
        untouched = self.topic("Баллистическое движение")
        seed_data.ensure_course()
        # One lesson of the reader's own, one deleted by the reader.
        self.assertEqual(self.one("SELECT COUNT(*) FROM topics")[0], SHIPPED)
        self.assertIsNone(self.one("SELECT 1 FROM topics WHERE title='Атмосферное давление'"))
        self.assertIsNone(self.one("SELECT 1 FROM topics WHERE title='Статика и условия равновесия'"))
        self.assertEqual(self.one("SELECT COUNT(*), MAX(number) FROM topics JOIN grades "
                                  "ON grades.id=grade_id WHERE title LIKE 'Фотоэффект%'"), (1, 8))
        self.assertEqual(self.topic("Баллистическое движение"), untouched)
        self.assertNotEqual(self.one("SELECT details_json FROM topics WHERE id=?", untouched)[0], "")
        self.assertEqual(self.one("SELECT content_html FROM theory_blocks WHERE topic_id=?",
                                  self.topic("Сила трения"))[0], "мои заметки")
        self.assertTrue(self.topic("Ньютон по-моему"))
        self.assertIsNone(self.one("SELECT 1 FROM topics WHERE title='Законы Ньютона'"))
        self.assertTrue(self.topic("Собственная тема"))

    def test_backup_holds_the_original(self):
        backup = sqlite3.connect(self.path.with_name("physics_data.v1.sqlite"))
        self.addCleanup(backup.close)
        self.assertEqual(backup.execute("SELECT COUNT(*) FROM topics").fetchone()[0], 42)
        self.assertEqual(backup.execute("PRAGMA user_version").fetchone()[0], 0)


class PartialUpgradeTest(UpgradeTest):
    """A development database seeded before all 42 lessons were written."""

    def prepare(self):
        db = sqlite3.connect(self.path)
        db.executescript(gzip.decompress(FIXTURE.read_bytes()).decode("utf-8"))
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("DELETE FROM topics WHERE id > 10")
        db.execute("UPDATE sqlite_sequence SET seq=10 WHERE name='topics'")
        db.commit()
        db.close()

    def test_upgrade(self):
        seed_data.ensure_course()
        self.assertEqual(self.one("SELECT COUNT(*), COUNT(DISTINCT title) FROM topics"),
                         (SHIPPED, SHIPPED))

    def test_backup_holds_the_original(self):
        self.assertTrue(self.path.with_name("physics_data.v1.sqlite").exists())

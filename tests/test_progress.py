import math
import sqlite3
import unittest

from src.model import seed_data
from src.model.answers import is_correct, parse_number
from src.model.repository import CourseRepository
from tests.test_course import CourseCase


class AnswerTest(unittest.TestCase):
    def test_accepted_formats(self):
        for text, value in {
            "1,5": 1.5, " 1.5 ": 1.5, "−2": -2, "–2": -2, "+3": 3, "1 200": 1200, "1\u00a0200,5": 1200.5,
            "1,5·10^3": 1500, "1.5e3": 1500, "1,5E-3": .0015, "1,5*10^-3": .0015, "1,5x10^(-3)": .0015,
            "2·10⁵": 2e5, "3×10⁻⁸": 3e-8, "10^3": 1000, "-10^2": -100, ",5": .5, "3/4": .75, "1 / 8": .125,
        }.items():
            with self.subTest(text=text):
                self.assertTrue(math.isclose(parse_number(text), value))

    def test_rejected(self):
        for text in ("", "  ", "nan", "inf", "abc", "1,2,3", "5 м", "1e999", "1/0", "10^999999999", "2**3", None):
            with self.subTest(text=text):
                self.assertIsNone(parse_number(text))

    def test_tolerance(self):
        self.assertTrue(is_correct(100, 102, .03))
        self.assertFalse(is_correct(100, 104, .03))
        self.assertTrue(is_correct(0, 0, .03))
        self.assertFalse(is_correct(0, .1, .03))
        self.assertFalse(is_correct(5, -5, .03))


class ProgressTest(CourseCase):
    def setUp(self):
        super().setUp()
        seed_data.ensure_course()
        self.repository = CourseRepository()
        self.addCleanup(self.repository.close)

    def test_mistake_leaves_review_after_correct_answer(self):
        self.repository.record_attempt(1, "q:a", False)
        self.assertEqual(self.repository.progress(), {1: {"q:a": {"solved": False, "last": False}}})
        self.repository.record_attempt(1, "q:a", True)
        self.assertEqual(self.repository.progress()[1]["q:a"], {"solved": True, "last": True})
        self.repository.record_attempt(1, "q:a", False)
        self.assertEqual(self.repository.progress()[1]["q:a"], {"solved": True, "last": False})

    def test_resume_and_report(self):
        self.assertIsNone(self.repository.last_opened())
        self.repository.mark_opened(1)
        self.repository.mark_opened(2)
        self.assertEqual(self.repository.last_opened(), 2)
        self.assertEqual(self.repository.load_report(1), {})
        self.repository.save_report(1, {"rows": [["1", "2"]], "conclusion": "ок"})
        self.assertEqual(self.repository.load_report(1)["conclusion"], "ок")

    def test_unknown_topic(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.repository.record_attempt(99999, "q:a", True)

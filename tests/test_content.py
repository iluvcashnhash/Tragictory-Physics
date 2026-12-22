"""The programme map and the lessons agree, and written lessons are complete."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.model.content import CONTENT_REGISTRY
from src.model.content_check import (
    formulas_of, latex_issues, lesson_issues, markup_issues, numbers_in,
)
from src.model.curriculum import BY_SLUG, BY_TITLE, ENTRIES
from src.model.legacy_course import LEGACY_FINGERPRINTS

UNWRITTEN_MECHANICS = {
    "mechanics.canonical", "mechanics.hamilton-jacobi", "mechanics.chaos", "mechanics.continuum",
}


class ContentTest(unittest.TestCase):
    def test_map_is_consistent(self):
        self.assertEqual(len(BY_SLUG), len(ENTRIES))
        self.assertEqual(len(BY_TITLE), len(ENTRIES))
        self.assertLessEqual(set(LEGACY_FINGERPRINTS), set(BY_SLUG))
        titles = [lesson["title"] for lesson in CONTENT_REGISTRY]
        self.assertEqual(len(titles), len(set(titles)))

    def test_mechanics_is_written(self):
        ready = {lesson["title"] for lesson in CONTENT_REGISTRY}
        missing = {e.slug for e in ENTRIES if e.section == "mechanics" and e.title not in ready}
        self.assertEqual(missing, UNWRITTEN_MECHANICS)

    def test_lessons(self):
        for lesson in CONTENT_REGISTRY:
            with self.subTest(title=lesson["title"]):
                complete = BY_TITLE[lesson["title"]].section == "mechanics"
                self.assertEqual(lesson_issues(lesson, complete), [])

    def test_formulas_render(self):
        formulas = [f for lesson in CONTENT_REGISTRY for f in formulas_of(lesson)]
        self.assertEqual(latex_issues(formulas), [])

    def test_checker_notices_mistakes(self):
        self.assertEqual(numbers_in(r"\(1\,200\) и 0,5 и \(3{,}2\cdot10^{-3}\) и −4"),
                         [1200, .5, .0032, -4])
        self.assertTrue(markup_issues("<script>1</script>"))
        self.assertTrue(markup_issues("<p>\\(x</p>"))
        self.assertTrue(markup_issues("<p><b>x</p></b>"))
        self.assertFalse(markup_issues('<p class="note">\\(x\\)<br>y</p>'))

    def test_stub_never_overwrites(self):
        path = Path(__file__).parents[1] / "scripts/generate_curriculum.py"
        spec = importlib.util.spec_from_file_location("generate_curriculum", path)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        with tempfile.TemporaryDirectory() as folder:
            created = script.create(BY_SLUG["mechanics.chaos"], Path(folder))
            self.assertEqual(created.name, "topic_chaos.py")
            compile(created.read_text(encoding="utf-8"), str(created), "exec")
            with self.assertRaises(FileExistsError):
                script.create(BY_SLUG["mechanics.chaos"], Path(folder))

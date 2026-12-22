import os
import tempfile
import unittest
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from src.controller.main_controller import MainController
from src.model import db_setup, seed_data
from src.model.content import CONTENT_REGISTRY
from src.view.simulations.registry import get_simulation_widget


class LabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["lab-test"])

    def test_experiments(self):
        for topic in CONTENT_REGISTRY:
            if topic['has_simulation']:
                with self.subTest(topic=topic['title']):
                    widget = get_simulation_widget(topic['title'])
                    self.assertIsNotNone(widget)
                    widget.get_back_button()
                    widget.close()
                    widget.deleteLater()

    def js(self, expression):
        result = []
        self.controller.main_window.web.page().runJavaScript(expression, result.append)
        for _ in range(1000):
            if result:
                return result[0]
            QTest.qWait(10)
        self.fail(expression)

    def test_navigation(self):
        path = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, TRAGICTORY_DATA_DIR=path))
        db_setup.initialize_db()
        seed_data.ensure_course()
        self.controller = MainController()
        window = self.controller.main_window
        self.addCleanup(self.controller.db_manager.close)
        self.addCleanup(window.close)
        self.controller.show()
        for _ in range(1000):
            if self.js("!!document.querySelector('.card')"):
                break
            QTest.qWait(25)
        self.assertEqual(self.js("document.querySelectorAll('.card').length"), 6)
        self.assertIn("Максвелла", self.js("query.value='максвелла';list();results.innerText"))
        self.js("query.value='баллист';list();results.firstElementChild.click()")
        self.assertTrue(self.js("!!document.querySelector('.katex')"))
        self.js("go(2)")
        QTest.qWait(250)
        sim = window.simulation
        self.assertAlmostEqual(sim.distance, 63.71, places=1)
        sim.angle_slider.setValue(30)
        self.assertLess(sim.distance, 60)
        sim.get_back_button().click()
        self.js("go(3);document.querySelectorAll('.answer')[0].click()")
        self.assertIn("Небольшая", self.js("feedback.innerText"))
        self.assertIn("избежать", self.js("document.querySelectorAll('.answer')[1].click();feedback.innerText"))
        self.js("go(0);query.value='статика и условия';list();results.firstElementChild.click();go(2)")
        QTest.qWait(100)
        self.assertIsNone(window.simulation)
        self.assertTrue(self.js("go(0);current===featured"))
        self.assertEqual(self.js("""
            topics.filter(t=>{
                openLesson(t,1);
                return document.querySelector('.katex-error') ||
                    document.querySelectorAll('.eq .katex').length!==t.formulas.length
            }).map(t=>t.title)
        """), [])
        self.assertEqual(self.js("""
            topics.filter(t=>{
                openLesson(t,3);
                const index=t.questions[0].correct_index;
                document.querySelectorAll('.answer')[index].click();
                return !document.querySelector('.answer.correct')
            }).map(t=>t.title)
        """), [])
        for lesson in self.controller.lessons.values():
            if lesson['experiment']:
                with self.subTest(name=lesson['title']):
                    self.controller.experiment(lesson['id'])
                    QTest.qWait(65)
                    self.assertIsNotNone(window.simulation)
                    window.leave_experiment()
                    QTest.qWait(25)
                    self.assertEqual(window.stack.count(), 1)

"""Drive the real window: pages, answers, experiments and the journal."""
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLineEdit, QTableWidgetSelectionRange

from src.controller.main_controller import MainController
from src.model import database, seed_data
from src.model.content import CONTENT_REGISTRY
from src.model.database import connect
from src.model.experiments import EXPERIMENTS
from src.view.bench import ExperimentBench
from src.view.guide import Explanation, StepGuide
from src.view.journal import Journal


class WidgetCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["lab-test"])

    def until(self, condition, what):
        """Wait for an event itself: a fixed pause is too short on a busy machine."""
        for _ in range(1000):
            if condition():
                return
            QTest.qWait(10)
        self.fail(f"не дождались: {what}")


class ExperimentTest(WidgetCase):
    def test_bench_records_measurements(self):
        bench = ExperimentBench(EXPERIMENTS["mechanics.collisions"])
        rows = []
        bench.measured.connect(rows.append)
        bench.controls["e"].set_value(0)
        bench.record.click()
        self.assertEqual(rows[0]["e"], 0)
        self.assertNotEqual(rows[0]["u1"], bench.run.results["u1"])
        self.assertAlmostEqual(rows[0]["u1"], bench.run.results["u1"], delta=.1)
        bench.controls["v1"].set_value(-3)
        bench.refresh()
        self.assertFalse(bench.record.isEnabled())
        bench.reset()
        self.assertTrue(bench.record.isEnabled())
        bench.start()
        QTest.qWait(60)
        self.assertTrue(bench.timer.isActive())
        bench.close()
        self.assertFalse(bench.timer.isActive())


class GuideTest(WidgetCase):
    experiment = EXPERIMENTS["mechanics.ballistics"]

    def test_steps(self):
        guide = StepGuide(self.experiment)
        self.addCleanup(guide.deleteLater)
        self.assertIn(self.experiment.steps[0], guide.step.text())
        self.assertFalse(guide.previous.isEnabled())
        for _ in self.experiment.steps:
            guide.next.click()
        self.assertIn(self.experiment.steps[-1], guide.step.text())
        self.assertFalse(guide.next.isEnabled())

    def test_result_waits_for_the_reader(self):
        page = Explanation(self.experiment)
        self.addCleanup(page.deleteLater)
        self.assertTrue(page.result.isHidden())
        page.reveal.click()
        self.assertFalse(page.result.isHidden())
        self.assertTrue(page.reveal.isHidden())


class JournalTest(WidgetCase):
    guide = EXPERIMENTS["mechanics.hooke"]

    def journal(self, report):
        journal = Journal(self.guide, report)
        self.addCleanup(journal.deleteLater)
        return journal

    def test_fit_and_save(self):
        journal = self.journal({})
        saved = []
        journal.changed.connect(saved.append)
        self.assertIn("Запишите", journal.summary.text())
        journal.add_row(["", "5", "0,1"])
        self.assertIn("две точки", journal.summary.text())
        journal.add_row(["", "6", "0,1"])
        self.assertIn("одинаковы", journal.summary.text())
        journal.table.item(1, 2).setText("0,2")
        journal.table.item(1, 1).setText("10")
        journal.add_row(["", "7", "ошибка"])
        self.assertIn("Наклон = 50", journal.summary.text())
        self.assertIn("2 из 3", journal.summary.text())
        journal.conclusion.setPlainText("k = 50 Н/м")
        journal.close()
        self.assertEqual(saved[-1]["conclusion"], "k = 50 Н/м")
        again = self.journal(json.loads(json.dumps(saved[-1])))
        self.assertEqual(again.report(), saved[-1])
        again.table.selectRow(0)
        again.remove_rows()
        self.assertEqual(again.table.rowCount(), 2)

    def test_line_through_selected_rows(self):
        journal = self.journal({})
        for x, force in (("1", "2"), ("2", "4"), ("1", "5"), ("2", "10")):
            journal.add_row(["", force, x])
        self.assertIn("Точек: 4 из 4", journal.summary.text())
        journal.table.setRangeSelected(QTableWidgetSelectionRange(2, 0, 3, 2), True)
        self.assertIn("Выделено точек: 2", journal.summary.text())
        self.assertIn("Наклон = 5", journal.summary.text())

    def test_list_entries_are_recorded_by_name(self):
        journal = Journal(EXPERIMENTS["thermal.phase-equilibrium"], {})
        self.addCleanup(journal.deleteLater)
        bench = ExperimentBench(EXPERIMENTS["thermal.phase-equilibrium"])
        bench.measured.connect(journal.add_measurement)
        bench.record.click()
        self.assertIn("Вода", journal.report()["rows"][0].values())
        bench.close()

    def test_extreme_numbers_do_not_stop_saving(self):
        journal = self.journal({})
        saved = []
        journal.changed.connect(saved.append)
        for x in ("1", "2", "3"):
            journal.add_row(["", "1·10^200", x])
        journal.table.item(1, 1).setText("-3·10^300")
        journal.conclusion.setPlainText("вывод")
        self.until(lambda: saved and saved[-1]["conclusion"], "сохранение журнала")
        self.assertEqual(saved[-1]["conclusion"], "вывод")

    def test_open_editor_is_committed(self):
        journal = self.journal({"rows": [{"x": "1", "F": "2"}]})
        saved = []
        journal.changed.connect(saved.append)
        journal.show()
        journal.table.editItem(journal.table.item(0, 1))
        QTest.keyClicks(journal.table.viewport().findChild(QLineEdit), "7,5")
        journal.close()
        self.assertEqual(saved[-1]["rows"][0]["F"], "7,5")

    def test_untouched_journal_is_not_saved(self):
        journal = self.journal({})
        saved = []
        journal.changed.connect(saved.append)
        journal.close()
        self.assertEqual(saved, [])

    def test_malformed_report_opens_empty(self):
        for report in ({"rows": 5}, {"rows": ["x"], "axes": 3}, {"axes": [["?", "?"], [1, 2]]}):
            with self.subTest(report=report):
                self.assertEqual(self.journal(report).table.rowCount(), 0)


class LabTest(WidgetCase):
    def setUp(self):
        path = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, TRAGICTORY_DATA_DIR=path))
        database.initialize_db()
        seed_data.ensure_course()
        self.prepare()
        self.open()
        self.addCleanup(lambda: self.close())

    def prepare(self):
        """Hook for tests that change the database first."""

    def open(self):
        self.controller = MainController()
        self.window = self.controller.main_window
        self.controller.show()
        self.wait("!!document.querySelector('.card')")

    def close(self):
        self.window.close()
        self.controller.repository.close()

    def js(self, expression):
        result = []
        self.window.web.page().runJavaScript(expression, result.append)
        for _ in range(1000):
            if result:
                return result[0]
            QTest.qWait(10)
        self.fail(expression)

    def wait(self, expression):
        for _ in range(400):
            if self.js(expression):
                return
            QTest.qWait(25)
        self.fail(f"не дождались: {expression}")

    def lesson(self, title, page="theory"):
        self.js(f"openLesson(topics.find(t=>t.title==={json.dumps(title)}), '{page}')")


class NavigationTest(LabTest):
    def prepare(self):
        """A topic of the reader's own is the only one without an experiment."""
        conn = connect()
        with conn:
            conn.execute("INSERT INTO topics (grade_id, title) "
                         "SELECT id, 'Моя заметка' FROM grades WHERE number = 13")
        conn.close()

    def test_pages_and_search(self):
        self.assertEqual(self.js("document.querySelectorAll('.card').length"),
                         sum(x["grade"] == 10 for x in CONTENT_REGISTRY))
        self.assertIn("Максвелла", self.js("query.value='максвелла';list();results.innerText"))
        self.js("query.value='баллист';list();results.firstElementChild.click()")
        self.assertTrue(self.js("!!document.querySelector('.katex')"))
        self.js("go('program')")
        self.assertEqual(self.js("document.querySelectorAll('.map button').length"), len(CONTENT_REGISTRY))
        self.assertEqual(self.js("document.querySelectorAll('.map .planned').length"), 0)
        self.js("document.querySelectorAll('.filter button')[4].click()")
        self.assertIn("Уравнения Гамильтона", self.js("main.innerText"))
        self.assertNotIn("Сила трения", self.js("main.innerText"))
        self.js("go('labs')")  # the level chosen above stays selected
        self.assertEqual(self.js("document.querySelectorAll('.card').length"),
                         sum(x["slug"] in EXPERIMENTS and x["grade"] == 13 for x in CONTENT_REGISTRY))
        self.js("document.querySelector('.filter button').click()")
        self.assertEqual(self.js("document.querySelectorAll('.card').length"),
                         sum(x["slug"] in EXPERIMENTS for x in CONTENT_REGISTRY))

    def test_every_lesson_renders(self):
        for index in range(self.js("topics.length")):
            self.assertEqual(self.js(f"""
                (t => ['theory','examples','quiz','problems'].filter(p => {{
                    openLesson(t, 'theory');
                    if (!available(p)) return false;
                    go(p);
                    return document.querySelector('.katex-error')
                        || /\\\\[()\\[\\]]/.test(main.innerText);
                }}).map(p => t.title + ': ' + p))(topics[{index}])
            """), [])

    def test_experiments(self):
        self.lesson("Баллистическое движение")
        self.js("go('experiment')")
        self.until(lambda: self.window.bench, "открытие опыта")
        bench = self.window.bench
        self.assertAlmostEqual(bench.run.results["L"], 63.71, places=1)
        bench.controls["angle"].set_value(30)
        self.until(lambda: not bench.debounce.isActive(), "пересчёт модели")
        self.assertLess(bench.run.results["L"], 60)
        bench.start()
        QTest.qWait(50)
        bench.back.click()
        self.js("current=topics.find(t=>!t.slug);go('experiment')")
        QTest.qWait(100)
        self.assertIsNone(self.window.bench)
        for lesson in self.controller.lessons.values():
            if lesson["experiment"]:
                with self.subTest(name=lesson["title"]):
                    self.controller.experiment(lesson["id"])
                    QTest.qWait(30)
                    self.assertIsNotNone(self.window.bench)
                    QTest.keyClick(self.window, Qt.Key.Key_Escape)
                    self.window.leave_experiment()
                    QTest.qWait(10)
                    self.assertEqual(self.window.stack.count(), 1)

    def test_journal_survives_leaving(self):
        key = next(k for k, x in self.controller.lessons.items() if x["title"] == "Задача Кеплера")
        self.controller.experiment(key)
        self.window.bench.record.click()
        self.assertEqual(self.window.journal.table.rowCount(), 1)
        self.window.leave_experiment()
        self.controller.experiment(key)
        self.assertEqual(self.window.journal.table.rowCount(), 1)
        self.window.journal.conclusion.setPlainText("T² = a³")
        self.close()
        self.open()
        self.controller.experiment(key)
        self.assertEqual(self.window.journal.conclusion.toPlainText(), "T² = a³")


class PracticeTest(LabTest):
    title = "Равноускоренное движение"

    def test_answers_progress_and_review(self):
        self.lesson(self.title, "quiz")
        self.js("document.querySelectorAll('.answer')[0].click()")
        self.assertIn("Небольшая", self.js("document.querySelector('.feedback').innerText"))
        self.js("go('review')")
        self.assertEqual(self.js("document.querySelectorAll('main .task').length"), 1)
        self.js("document.querySelectorAll('.answer')[1].click()")
        self.assertIn("избежать", self.js("document.querySelector('.feedback').innerText"))
        self.assertEqual(self.js("mistakes().length"), 0)

        self.lesson(self.title, "problems")
        answer = """(value => { const f = document.querySelector('.task form');
            f.querySelector('input').value = value; f.requestSubmit(); })"""
        for value, status in (("много", "invalid"), ("5", "wrong"), ("1,125·10^3", "right")):
            self.js(f"{answer}('{value}')")
            self.wait(f"document.querySelector('.feedback').classList.contains('{status}')")
        self.js("document.querySelector('.hint').click();document.querySelector('.solution').click()")
        self.assertTrue(self.js("!!document.querySelector('.help .katex')"))
        self.until(lambda: sum(x["solved"] for items in self.controller.repository.progress().values()
                               for x in items.values()) == 2, "сохранение ответов")
        self.close()
        self.open()
        self.assertEqual(self.js("resume.title"), self.title)
        self.assertEqual(self.js("solvedCount(resume)"), 2)
        self.assertEqual(self.js("go('home');document.querySelectorAll('.meter').length"), 1)

    def test_page_never_receives_answers(self):
        self.assertFalse(self.js("topics.some(t => t.problems.some(p => 'answer' in p))"))


    def test_failed_save_is_reported(self):
        self.lesson(self.title, "problems")
        with patch.object(self.controller.repository, "record_attempt",
                          side_effect=sqlite3.OperationalError("disk full")), \
                self.assertLogs("src.controller.main_controller", "ERROR"):
            self.js("""(f => { f.querySelector('input').value = '1125'; f.requestSubmit(); })(
                document.querySelector('.task form'))""")
            self.wait("!!document.querySelector('.unsaved')")
        self.assertEqual(self.js("solvedCount(current)"), 0)


class DamagedDetailsTest(LabTest):
    def prepare(self):
        conn = connect()
        with conn:
            conn.execute("UPDATE topics SET details_json = ? WHERE title = 'Законы Ньютона'", (json.dumps(
                {"problems": [{"text": "без id"}, 5, {"id": "ok", "text": "т", "answer": 1, "solution": ""}],
                 "examples": "x", "outcomes": [1]}),))
        conn.close()

    def test_only_damaged_problems_are_dropped(self):
        self.lesson("Законы Ньютона", "problems")
        self.assertEqual(self.js("document.querySelectorAll('.task').length"), 1)


class HostileContentTest(LabTest):
    def prepare(self):
        conn = connect()
        with conn:
            conn.execute("""UPDATE theory_blocks SET content_html =
                '<p onclick="hacked=1" style="color:red" class="key evil">ок</p>
                 <img src=x onerror="hacked=1"><svg onload="hacked=1"><script>hacked=1</script>
                 <a href="javascript:hacked=1"><text x="1">т</text></a></svg><iframe></iframe>'
                WHERE topic_id = 1""")
        conn.close()

    def test_markup_is_neutralised(self):
        self.js("openLesson(byId(1))")
        QTest.qWait(100)
        self.assertEqual(self.js("typeof hacked"), "undefined")
        self.assertEqual(self.js(
            "document.querySelectorAll('article :is(img,script,iframe,a,[onclick],[onload],[style*=red])').length"), 0)
        self.assertEqual(self.js("document.querySelector('article .key').className"), "key")

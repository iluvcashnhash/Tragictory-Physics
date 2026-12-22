"""Expose a read-only lesson snapshot and one native action to the local UI."""
import json

from PyQt6.QtCore import QObject, pyqtSlot

from ..model.db_manager import DatabaseManager
from ..view.main_window import MainWindow
from ..view.simulations.registry import SIMULATION_REGISTRY, get_simulation_widget


class MainController(QObject):
    def __init__(self):
        super().__init__()
        self.db_manager = DatabaseManager()
        self.lessons = {}
        for grade in self.db_manager.get_grades():
            for topic in self.db_manager.get_topics_by_grade(grade["id"]):
                key = topic["id"]
                self.lessons[key] = {
                    "id": key, "grade": grade["number"], "title": topic["title"],
                    "experiment": bool(topic["is_simulation_available"]
                                       and topic["title"] in SIMULATION_REGISTRY),
                    "theory": self.db_manager.get_theory_for_topic(key).get("content_html") or "",
                    "formulas": self.db_manager.get_formulas_for_topic(key),
                    "questions": self.db_manager.get_questions_for_topic(key),
                }
        self.main_window = MainWindow(self)

    @pyqtSlot(result=str)
    def course(self):
        return json.dumps(list(self.lessons.values()), ensure_ascii=False)

    @pyqtSlot(int)
    def experiment(self, key):
        lesson = self.lessons.get(key)
        if lesson and lesson["experiment"] and self.main_window.simulation is None:
            widget = get_simulation_widget(lesson["title"])
            self.main_window.open_experiment(lesson, widget)

    def show(self):
        self.main_window.show()

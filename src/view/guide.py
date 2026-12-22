"""What to do and what is shown: the step strip and the explanation page."""
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from ..model.experiments import Experiment


def _text(text: str, name: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setObjectName(name)
    return label


class StepGuide(QWidget):
    """One step of the assignment at a time, right above the running experiment."""
    explain = pyqtSignal()

    def __init__(self, experiment: Experiment):
        super().__init__()
        self.steps = experiment.steps
        self.index = 0
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 8)
        layout.setSpacing(10)
        texts = QVBoxLayout()
        texts.setSpacing(3)
        texts.addWidget(_text(experiment.goal, "goal"))
        self.step = _text("")
        texts.addWidget(self.step)
        layout.addLayout(texts, 1)
        self.previous = QPushButton("← Назад")
        self.next = QPushButton("Дальше →")
        help_button = QPushButton("Что на экране?")
        self.previous.clicked.connect(lambda: self.show_step(self.index - 1))
        self.next.clicked.connect(lambda: self.show_step(self.index + 1))
        help_button.clicked.connect(self.explain)
        for button in (self.previous, self.next, help_button):
            layout.addWidget(button, 0, Qt.AlignmentFlag.AlignTop)
        self.show_step(0)

    def show_step(self, index: int) -> None:
        self.index = min(max(index, 0), len(self.steps) - 1)
        self.step.setText(f"Шаг {self.index + 1} из {len(self.steps)}. {self.steps[self.index]}")
        self.previous.setEnabled(self.index > 0)
        self.next.setEnabled(self.index + 1 < len(self.steps))


class Explanation(QScrollArea):
    """Scene and idea at once; the result only when the reader asks for it."""

    def __init__(self, experiment: Experiment):
        super().__init__()
        self.setWidgetResizable(True)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 18, 24, 18)
        layout.setSpacing(10)
        for heading, text in (("Что на экране", experiment.scene), ("Идея опыта", experiment.idea)):
            layout.addWidget(_text(heading, "heading"))
            layout.addWidget(_text(text, "reading"))
            layout.addSpacing(12)
        layout.addWidget(_text("Разбор результата", "heading"))
        self.reveal = QPushButton("Показать разбор")
        self.hint = _text("Сначала проведите опыт и запишите свой вывод, затем сравните его с разбором.")
        self.result = _text(experiment.explanation, "reading")
        self.result.hide()
        self.reveal.clicked.connect(self._show_result)
        layout.addWidget(self.hint)
        layout.addWidget(self.reveal, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.result)
        layout.addStretch()
        for label in page.findChildren(QLabel):
            label.setMaximumWidth(860)
        self.setWidget(page)

    def _show_result(self) -> None:
        self.hint.hide()
        self.reveal.hide()
        self.result.show()

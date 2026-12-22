"""Keep the lesson page alive while a native experiment is in the foreground."""
from pathlib import Path

from PyQt6.QtCore import QUrl, Qt
from PyQt6.QtGui import QColor, QIcon, QKeySequence, QShortcut
from PyQt6.QtWebChannel import QWebChannel
from PyQt6.QtWebEngineCore import QWebEngineSettings
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QMainWindow, QPushButton, QStackedWidget, QTabWidget, QVBoxLayout,
    QWidget,
)

from .bench import ExperimentBench
from .guide import Explanation, StepGuide
from .journal import MAX_ROWS, Journal

ASSETS = Path(__file__).resolve().parents[2] / "assets"


class MainWindow(QMainWindow):
    bench: ExperimentBench | None = None
    journal: Journal | None = None

    def __init__(self, controller):
        super().__init__()
        self.setWindowTitle("Tragictory Physics")
        self.setWindowIcon(QIcon(str(ASSETS / "mark.svg")))
        self.setStyleSheet((ASSETS / "style.qss").read_text(encoding="utf-8"))
        self.resize(1280, 840)
        self.setMinimumSize(960, 700)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.web = QWebEngineView()
        self.stack.addWidget(self.web)
        self.web.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.web.page().setBackgroundColor(QColor("#080f20"))
        self.web.settings().setAttribute(
            QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False
        )
        self.channel = QWebChannel(self.web)
        self.channel.registerObject("lab", controller)
        self.web.page().setWebChannel(self.channel)
        self.web.load(QUrl.fromLocalFile(str(ASSETS / "lab/index.html")))
        QShortcut(QKeySequence("Escape"), self, activated=self.leave_experiment)

    def open_experiment(self, lesson: dict, bench: ExperimentBench, journal: Journal) -> None:
        """Show the bench with its steps, the explanations and the journal."""
        self.bench, self.journal = bench, journal
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(28, 22, 28, 22)
        header = QHBoxLayout()
        title = QLabel(f"{lesson['level']}   /   {lesson['title']}")
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        title.setObjectName("title")
        header.addWidget(title, 1)
        for label, page in (("Лаборатория", "labs"), ("Теория", "theory"), ("Тест", "quiz")):
            if page == "quiz" and not lesson["questions"]:
                continue
            button = QPushButton(label)
            button.clicked.connect(lambda _, name=page: self.leave_experiment(name))
            header.addWidget(button)
        layout.addLayout(header)
        layout.addSpacing(14)
        tabs = QTabWidget()
        stand = QWidget()
        stand_layout = QVBoxLayout(stand)
        stand_layout.setContentsMargins(0, 0, 0, 0)
        steps = StepGuide(bench.experiment)
        steps.explain.connect(lambda: tabs.setCurrentIndex(1))
        stand_layout.addWidget(steps)
        stand_layout.addWidget(bench, 1)
        tabs.addTab(stand, "Установка")
        tabs.addTab(Explanation(bench.experiment), "Пояснения")
        tabs.addTab(journal, "Задание и журнал")
        layout.addWidget(tabs, 1)

        def recorded(values: dict) -> None:
            journal.add_measurement(values)
            rows = journal.table.rowCount()
            tabs.setTabText(2, f"Задание и журнал · {'нет места' if rows >= MAX_ROWS else rows}")

        bench.measured.connect(recorded)
        bench.back.clicked.connect(lambda: self.leave_experiment())
        self.stack.addWidget(panel)
        self.stack.setCurrentWidget(panel)

    def leave_experiment(self, page: str = "theory") -> None:
        """Save the journal and return to the lesson pages."""
        if self.bench is None:
            return
        panel = self.stack.currentWidget()
        self.journal.close()
        self.bench.close()
        self.bench = self.journal = None
        self.stack.setCurrentWidget(self.web)
        self.stack.removeWidget(panel)
        panel.deleteLater()
        self.web.page().runJavaScript(f"go({page!r})")
        self.web.setFocus()

    def closeEvent(self, event) -> None:
        """Closing the application must not lose the last seconds of the journal."""
        if self.journal is not None:
            self.journal.close()
        super().closeEvent(event)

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

from .journal import MAX_ROWS, Journal

ASSETS = Path(__file__).resolve().parents[2] / "assets"


class MainWindow(QMainWindow):
    simulation = None
    journal = None

    def __init__(self, controller):
        super().__init__()
        self.setWindowTitle("Tragictory Physics")
        self.setWindowIcon(QIcon(str(ASSETS / "mark.svg")))
        self.setStyleSheet((ASSETS / "style.qss").read_text(encoding="utf-8"))
        self.resize(1280, 840)
        self.setMinimumSize(920, 640)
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

    def open_experiment(self, lesson, widget, journal: Journal | None = None):
        """Show an experiment, with its journal in the second tab when there is one."""
        self.simulation, self.journal = widget, journal
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(28, 22, 28, 22)
        header = QHBoxLayout()
        title = QLabel(f"{lesson['level']}   /   {lesson['title']}")
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        title.setObjectName("title")
        header.addWidget(title, 1)
        for label, page in [("Лаборатория", "labs"), ("Теория", "theory"), ("Тест", "quiz")]:
            if page == "quiz" and not lesson["questions"]:
                continue
            button = QPushButton(label)
            button.clicked.connect(lambda _, name=page: self.leave_experiment(name))
            header.addWidget(button)
        layout.addLayout(header)
        layout.addSpacing(14)
        if journal is None:
            layout.addWidget(widget, 1)
        else:
            tabs = QTabWidget()
            tabs.addTab(widget, "Установка")
            tabs.addTab(journal, "Задание и журнал")
            if hasattr(widget, "measured"):
                widget.measured.connect(journal.add_measurement)
                widget.measured.connect(lambda _: tabs.setTabText(1, "Задание и журнал · " + (
                    "нет места" if journal.table.rowCount() >= MAX_ROWS else str(journal.table.rowCount()))))
            layout.addWidget(tabs, 1)
        widget.get_back_button().clicked.connect(lambda: self.leave_experiment())
        self.stack.addWidget(panel)
        self.stack.setCurrentWidget(panel)

    def leave_experiment(self, page="theory"):
        if self.simulation is None:
            return
        panel = self.stack.currentWidget()
        if self.journal is not None:
            self.journal.close()
            self.journal = None
        self.simulation.close()
        self.simulation = None
        self.stack.setCurrentWidget(self.web)
        self.stack.removeWidget(panel)
        panel.deleteLater()
        self.web.page().runJavaScript(f"go({page!r})")
        self.web.setFocus()

    def closeEvent(self, event):
        """Closing the application must not lose the last seconds of the journal."""
        if self.journal is not None:
            self.journal.close()
        super().closeEvent(event)

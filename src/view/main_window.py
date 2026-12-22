"""Keep the lesson page alive while a native experiment is in the foreground."""
from pathlib import Path

from PyQt6.QtCore import QUrl, Qt
from PyQt6.QtGui import QColor, QIcon, QKeySequence, QShortcut
from PyQt6.QtWebChannel import QWebChannel
from PyQt6.QtWebEngineCore import QWebEngineSettings
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QMainWindow, QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

ASSETS = Path(__file__).resolve().parents[2] / "assets"


class MainWindow(QMainWindow):
    simulation = None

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

    def open_experiment(self, lesson, widget):
        self.simulation = widget
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(28, 22, 28, 22)
        header = QHBoxLayout()
        title = QLabel(f"{lesson['grade']} класс   /   {lesson['title']}")
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        title.setObjectName("title")
        header.addWidget(title, 1)
        for label, page in [("Главная", 0), ("Теория", 1), ("Тест", 3)]:
            if page == 3 and not lesson["questions"]:
                continue
            button = QPushButton(label)
            button.clicked.connect(lambda _, n=page: self.leave_experiment(n))
            header.addWidget(button)
        layout.addLayout(header)
        layout.addSpacing(14)
        layout.addWidget(widget, 1)
        widget.get_back_button().clicked.connect(lambda: self.leave_experiment())
        self.stack.addWidget(panel)
        self.stack.setCurrentWidget(panel)

    def leave_experiment(self, page=1):
        if self.simulation is None:
            return
        panel = self.stack.currentWidget()
        self.simulation.close()
        self.simulation = None
        self.stack.setCurrentWidget(self.web)
        self.stack.removeWidget(panel)
        panel.deleteLater()
        self.web.page().runJavaScript(f"go({page})")
        self.web.setFocus()

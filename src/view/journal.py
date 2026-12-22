"""Laboratory journal: assignment, table, straightened graph and conclusion."""
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPlainTextEdit,
    QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
import pyqtgraph as pg

from ..model.answers import parse_number
from ..model.experiments import Experiment
from ..model.lab_analysis import (
    TRANSFORMS, fit_line, format_measured, format_number, mean_and_error, transform,
)
from .bench import BACKGROUND

MAX_ROWS = 200


class Journal(QWidget):
    """Editable report of one experiment. ``changed`` carries it for saving."""
    changed = pyqtSignal(dict)

    def __init__(self, guide: Experiment, report: dict):
        super().__init__()
        self.guide = guide
        self._loading = True
        self._build()
        self._load(report)
        self._loading = False
        self._saved = self.report()
        self.saver = QTimer(self)
        self.saver.setSingleShot(True)
        self.saver.setInterval(400)
        self.saver.timeout.connect(self.save)
        self.analyse()

    def _build(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(20)
        left, right = QVBoxLayout(), QVBoxLayout()
        layout.addLayout(left, 1)
        layout.addLayout(right, 1)

        steps = "\n".join(f"{i}. {text}" for i, text in enumerate(self.guide.steps, 1))
        goal = QLabel(f"Цель: {self.guide.goal}\n\n{steps}")
        goal.setWordWrap(True)
        goal.setTextFormat(Qt.TextFormat.PlainText)
        left.addWidget(goal)
        self.table = QTableWidget(0, len(self.guide.columns))
        self.table.setHorizontalHeaderLabels([c.heading for c in self.guide.columns])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAccessibleName("Таблица измерений")
        self.table.itemChanged.connect(self._edited)
        self.table.itemSelectionChanged.connect(self.analyse)
        left.addWidget(self.table, 1)
        errors = [f"{c.label} — {format_number(100 * c.error)} %" for c in self.guide.columns if c.error]
        hint = QLabel("Погрешность приборов (стандартное отклонение): " + "; ".join(errors) if errors
                      else "Значения в таблице точные. Их можно исправлять.")
        hint.setObjectName("note")
        hint.setWordWrap(True)
        left.addWidget(hint)
        series = QLabel("Прямая проходит через все строки. Чтобы обработать одну серию, выделите её строки "
                        "мышью с клавишей Shift или Ctrl (на Mac — Cmd).")
        series.setWordWrap(True)
        left.addWidget(series)
        row = QHBoxLayout()
        for text, action in (("Добавить строку", lambda: self.add_row([])),
                             ("Удалить выделенные", self.remove_rows)):
            button = QPushButton(text)
            button.clicked.connect(action)
            row.addWidget(button)
        left.addLayout(row)

        self.warning = QLabel("Не удалось сохранить журнал. Проверьте место на диске и доступ к папке программы.")
        self.warning.setObjectName("note")
        self.warning.setWordWrap(True)
        self.warning.hide()
        right.addWidget(self.warning)
        axes = QHBoxLayout()
        self.axes = []
        for name in ("Вертикально", "Горизонтально"):
            axes.addWidget(QLabel(name))
            column, function = QComboBox(), QComboBox()
            for item in self.guide.columns:
                column.addItem(item.label, item.key)
            function.addItems(TRANSFORMS)
            column.setAccessibleName(name)
            function.setAccessibleName(f"{name}: преобразование")
            for box in (column, function):
                box.currentIndexChanged.connect(self._edited)
                axes.addWidget(box, 1)
            self.axes.append((column, function))
        right.addLayout(axes)
        self.plot = pg.PlotWidget(background=BACKGROUND)
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setMouseEnabled(False, False)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        for side in ("bottom", "left"):
            self.plot.getAxis(side).enableAutoSIPrefix(False)
        self.line = self.plot.plot(pen=pg.mkPen("#7bb9ff", width=2))
        self.points = self.plot.plot(pen=None, symbol="o", symbolBrush="#ffcb71", symbolPen=None,
                                     symbolSize=9)
        right.addWidget(self.plot, 1)
        self.summary = QLabel()
        self.summary.setObjectName("metrics")
        self.summary.setWordWrap(True)
        right.addWidget(self.summary)
        question = QLabel(f"Вывод. {self.guide.question}")
        question.setWordWrap(True)
        right.addWidget(question)
        self.conclusion = QPlainTextEdit()
        self.conclusion.setMaximumHeight(110)
        self.conclusion.setTabChangesFocus(True)
        self.conclusion.setAccessibleName("Вывод")
        self.conclusion.textChanged.connect(self._edited)
        right.addWidget(self.conclusion)

    def _load(self, report: dict) -> None:
        """Restore a saved report, ignoring anything malformed."""
        rows = report.get("rows")
        for row in rows[:MAX_ROWS] if isinstance(rows, list) else []:
            if isinstance(row, dict):
                self.add_row([str(row.get(c.key, "")) for c in self.guide.columns])
        self.conclusion.setPlainText(str(report.get("conclusion", "")))
        horizontal, vertical = self.guide.axes
        saved = report.get("axes")
        if isinstance(saved, list) and len(saved) == 2 and all(
                isinstance(axis, list) and len(axis) == 2 for axis in saved):
            vertical, horizontal = saved
        for (column, function), (key, name) in zip(self.axes, (vertical, horizontal)):
            column.setCurrentIndex(max(0, column.findData(key)))
            function.setCurrentIndex(max(0, function.findText(str(name))))

    def report(self) -> dict:
        """Rows keyed by column, so that new columns do not shift old reports."""
        rows = [{c.key: self._text(row, i) for i, c in enumerate(self.guide.columns)}
                for row in range(self.table.rowCount())]
        return {"rows": rows, "conclusion": self.conclusion.toPlainText(),
                "axes": [[column.currentData(), function.currentText()]
                         for column, function in self.axes]}

    def _text(self, row: int, column: int) -> str:
        item = self.table.item(row, column)
        return item.text() if item else ""

    def add_row(self, texts: list[str]) -> None:
        row = self.table.rowCount()
        if row >= MAX_ROWS:
            self.summary.setText(f"В журнале уже {MAX_ROWS} строк. Удалите лишние.")
            return
        self.table.blockSignals(True)
        self.table.insertRow(row)
        for column, text in enumerate(texts):
            self.table.setItem(row, column, QTableWidgetItem(text))
        self.table.blockSignals(False)
        self.table.scrollToBottom()
        self._edited()

    def add_measurement(self, values: dict) -> None:
        self.add_row([self._cell(c, values.get(c.key)) for c in self.guide.columns])

    def _cell(self, column, value) -> str:
        """Text of a recorded value: the name of a list entry or a number."""
        if column.named:
            for parameter in self.guide.parameters:
                if parameter.key == column.key:
                    return next(name for name, code in parameter.choices if code == value)
        return format_number(value)

    def remove_rows(self) -> None:
        for row in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(row)
        self._edited()

    def _edited(self, *_) -> None:
        if not self._loading:
            self.saver.start()
            self.analyse()

    def save(self) -> None:
        """Commit the cell being edited and hand the report over if it changed."""
        for editor in self.table.viewport().findChildren(QLineEdit):
            self.table.commitData(editor)
        self.saver.stop()
        report = self.report()
        if report != self._saved:
            self._saved = report
            self.changed.emit(report)

    def show_saved(self, ok: bool) -> None:
        """Tell the reader when the report could not be written."""
        self.warning.setVisible(not ok)
        if not ok:
            self._saved = None

    def _axis_values(self, axis) -> list[float | None]:
        column, function = axis
        result = []
        for row in range(self.table.rowCount()):
            value = parse_number(self._text(row, column.currentIndex()))
            result.append(None if value is None else transform(function.currentText(), value))
        return result

    def analyse(self) -> None:
        """Redraw the graph and describe the straight line or the mean.

        With two or more rows selected the line is drawn through them alone, so
        that several series can stay in one journal.
        """
        names = [function.currentText().replace("x", column.currentText())
                 for column, function in self.axes]
        self.plot.setLabel("left", names[0])
        self.plot.setLabel("bottom", names[1])
        selected = {index.row() for index in self.table.selectedIndexes()}
        rows = [(x, y, row) for row, (y, x) in enumerate(zip(*map(self._axis_values, self.axes)))
                if x is not None and y is not None]
        used = [(x, y) for x, y, row in rows if row in selected] if len(selected) > 1 else []
        pairs = used or [(x, y) for x, y, _ in rows]
        self.line.setData([], [])
        if not pairs:
            self.points.setData([], [])
            self.summary.setText("Запишите измерения, и здесь появится график.")
            return
        x, y = zip(*pairs)
        self.points.setData([row[0] for row in rows], [row[1] for row in rows])
        text = [f"Выделено точек: {len(pairs)}" if used else
                f"Точек: {len(pairs)} из {self.table.rowCount()}"]
        try:
            fit = fit_line(x, y)
        except ValueError as reason:
            # Repeated measurements at one point: the mean is what matters.
            mean, error = mean_and_error(y)
            text += [f"Среднее {names[0]} = {format_measured(mean, error)}", str(reason)]
        else:
            ends = [min(x), max(x)]
            self.line.setData(ends, [fit.slope * value + fit.intercept for value in ends])
            text += [f"Наклон = {format_measured(fit.slope, fit.slope_error)}",
                     f"Сдвиг = {format_measured(fit.intercept, fit.intercept_error)}"]
        self.summary.setText("     ".join(text))

    def closeEvent(self, event) -> None:
        self.save()
        super().closeEvent(event)

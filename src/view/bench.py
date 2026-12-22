"""One bench for every ``Experiment``: controls, animation, graphs, read-outs."""
import random

import numpy as np
from PyQt6.QtCore import QElapsedTimer, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSlider,
    QVBoxLayout, QWidget,
)
import pyqtgraph as pg

from ..model.experiments import Experiment
from ..model.experiments.core import Heatmap
from ..model.lab_analysis import format_number

BACKGROUND = "#101d35"
SEQUENTIAL = pg.ColorMap([0, 0.5, 1], ["#101d35", "#3f7fd0", "#ffe6b0"])
DIVERGING = pg.ColorMap([0, 0.5, 1], ["#58a6ff", "#101d35", "#ffcb71"])


class ParameterControl(QWidget):
    """A labelled slider, or a list for a parameter with named choices."""
    changed = pyqtSignal()

    def __init__(self, parameter):
        super().__init__()
        self.parameter = parameter
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.label = QLabel()
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        if parameter.choices:
            self.input = QComboBox()
            for name, value in parameter.choices:
                self.input.addItem(name, value)
            self.input.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.input.setMinimumContentsLength(16)
            self.input.currentIndexChanged.connect(self._update)
        else:
            self.input = QSlider(Qt.Orientation.Horizontal)
            self.input.setRange(0, round((parameter.maximum - parameter.minimum) / parameter.step))
            self.input.valueChanged.connect(self._update)
        self.input.setAccessibleName(parameter.label)
        layout.addWidget(self.input)
        self.reset()

    def value(self) -> float:
        if self.parameter.choices:
            return self.input.currentData()
        return round(self.parameter.minimum + self.input.value() * self.parameter.step, 9)

    def set_value(self, value: float) -> None:
        if self.parameter.choices:
            self.input.setCurrentIndex([v for _, v in self.parameter.choices].index(value))
        else:
            self.input.setValue(round((value - self.parameter.minimum) / self.parameter.step))
        self._update()

    def reset(self) -> None:
        self.set_value(self.parameter.default)

    def _update(self) -> None:
        text = self.parameter.label
        if not self.parameter.choices:
            text += f":  {format_number(self.value())} {self.parameter.unit}"
        self.label.setText(text)
        self.changed.emit()


class ExperimentBench(QWidget):
    """Runs a model and emits ``measured`` with the values an instrument would show."""
    measured = pyqtSignal(dict)

    def __init__(self, experiment: Experiment):
        super().__init__()
        self.experiment = experiment
        self.random = random.Random()
        self.moving = []
        self._build()
        # Heavy models are recalculated once the slider pauses, not on every pixel.
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(40)
        self.debounce.timeout.connect(self.refresh)
        for control in self.controls.values():
            control.changed.connect(self.debounce.start)
        self.clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._advance)
        self.refresh()

    def _plot(self, bottom: str, left: str) -> pg.PlotWidget:
        plot = pg.PlotWidget(background=BACKGROUND)
        plot.setLabel("bottom", bottom)
        plot.setLabel("left", left)
        # Units are written in the labels; an automatic «×0,001» would contradict them.
        for side in ("bottom", "left"):
            plot.getAxis(side).enableAutoSIPrefix(False)
        plot.showGrid(x=True, y=True, alpha=0.2)
        plot.setMouseEnabled(False, False)
        plot.setMenuEnabled(False)
        plot.hideButtons()
        return plot

    def _build(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(20)
        left = QVBoxLayout()
        layout.addLayout(left, 1)
        self.scene = self._plot(*self.experiment.axis_labels)
        self.scene.setAspectLocked(self.experiment.equal_axes)
        self.graph = self._plot("", "")
        self.graph.addLegend(offset=(8, 4), brush=BACKGROUND + "c0", labelTextColor="#ebf3ff")
        left.addWidget(self.scene, 3)
        left.addWidget(self.graph, 2)
        self.metrics = QLabel()
        self.metrics.setObjectName("metrics")
        self.metrics.setWordWrap(True)
        self.metrics.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(self.metrics)

        side = QVBoxLayout()
        layout.addLayout(side)
        group = QGroupBox("Параметры")
        controls = QVBoxLayout(group)
        controls.setSpacing(12)
        self.controls = {}
        for parameter in self.experiment.parameters:
            control = ParameterControl(parameter)
            self.controls[parameter.key] = control
            controls.addWidget(control)
        self.note = QLabel()
        self.note.setObjectName("note")
        self.note.setWordWrap(True)
        controls.addWidget(self.note)
        controls.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(320)
        scroll.setWidget(group)
        side.addWidget(scroll, 1)
        self.play = QPushButton("▶   Запустить")
        self.play.setObjectName("primary")
        self.play.clicked.connect(self.start)
        self.record = QPushButton("Записать в журнал")
        self.record.clicked.connect(self._record)
        reset = QPushButton("Сбросить")
        reset.clicked.connect(self.reset)
        self.back = QPushButton("←  К теории")
        side.addWidget(self.play)
        side.addWidget(self.record)
        row = QHBoxLayout()
        row.addWidget(reset)
        row.addWidget(self.back)
        side.addLayout(row)

    def values(self) -> dict[str, float]:
        return {key: control.value() for key, control in self.controls.items()}

    def reset(self) -> None:
        for control in self.controls.values():
            control.reset()
        self.refresh()

    def refresh(self) -> None:
        """Recalculate the model and show its first frame."""
        self.debounce.stop()
        self.timer.stop()
        self.play.setText("▶   Запустить")
        self.run = run = self.experiment.run(**self.values())
        names = {c.key: c for c in self.experiment.columns}
        shown = [f"{names[k].label} = {format_number(v)} {names[k].unit if v is not None else ''}".strip()
                 for k, v in run.results.items() if k in names]
        self.metrics.setText("      ".join(shown))
        self.note.setText(run.note)
        self.record.setEnabled(any(value is not None for value in run.results.values()))
        self.play.setVisible(not run.still)
        self._draw(run)
        self._frame(0)

    def _draw(self, run) -> None:
        self.scene.clear()
        self.graph.clear()
        self.moving = []
        for heat in run.heatmaps:
            self._add_heatmap(heat)
        for line in run.lines:
            pen = pg.mkPen(line.color, width=line.width,
                           style=Qt.PenStyle.DashLine if line.dash else Qt.PenStyle.SolidLine)
            item = self.scene.plot(pen=pen, connect="finite")
            if line.x.ndim == 1 and line.y.ndim == 1:
                item.setData(line.x, line.y)
            else:
                self.moving.append((item, line))
        for cloud in run.clouds:
            item = self.scene.plot(pen=None, symbol="o", symbolBrush=cloud.color, symbolPen=None,
                                   symbolSize=cloud.size)
            if cloud.x.ndim == 1 and cloud.y.ndim == 1:
                item.setData(cloud.x, cloud.y)
            else:
                self.moving.append((item, cloud))
        for label in run.labels:
            text = pg.TextItem(label.text, color=label.color, anchor=(0.5, 0.5))
            text.setPos(label.x, label.y)
            self.scene.addItem(text)
        self.bodies = []
        for body in run.bodies:
            trail = self.scene.plot(pen=pg.mkPen(body.color, width=2)) if body.trail else None
            item = self.scene.plot(pen=None, symbol="o", symbolBrush=body.color, symbolPen=None,
                                   symbolSize=body.size)
            self.bodies.append((body, item, trail))
        for curve in run.curves:
            style = ({"pen": None, "symbol": "o", "symbolBrush": curve.color, "symbolPen": None,
                      "symbolSize": 7} if curve.points else {"pen": pg.mkPen(curve.color, width=2)})
            self.graph.plot(run.time if curve.x is None else curve.x, curve.y, name=curve.label,
                            connect="finite", **style)
        self.graph.setLabel("bottom", run.curve_axis)
        self.marker = pg.InfiniteLine(pen=pg.mkPen("#ebf3ff", width=1))
        self.marker_follows_time = any(curve.x is None for curve in run.curves)
        if self.marker_follows_time or run.marker is not None:
            self.graph.addItem(self.marker)
            self.marker.setValue(run.time[0] if run.marker is None else run.marker)
        self._fit_view(run)

    def _add_heatmap(self, heat) -> None:
        low, high = heat.limits or (float(heat.values.min()), float(heat.values.max()))
        if high <= low:
            high = low + 1
        item = pg.ImageItem(axisOrder="row-major")
        item.setColorMap(DIVERGING if low == -high else SEQUENTIAL)
        frame = heat.values[0] if heat.values.ndim == 3 else heat.values
        item.setImage(frame, levels=(low, high))
        item.setRect(QRectF(heat.x[0], heat.y[0], heat.x[1] - heat.x[0], heat.y[1] - heat.y[0]))
        self.scene.addItem(item)
        if heat.values.ndim == 3:
            self.moving.append((item, heat))

    def _fit_view(self, run) -> None:
        """Fix the view to the whole motion so that axes do not jump."""
        parts = [*run.bodies, *run.lines, *run.clouds]
        limits = list(run.view or ())
        for name in () if run.view else ("x", "y"):
            low = min([float(np.nanmin(getattr(part, name))) for part in parts]
                      + [getattr(heat, name)[0] for heat in run.heatmaps])
            high = max([float(np.nanmax(getattr(part, name))) for part in parts]
                       + [getattr(heat, name)[1] for heat in run.heatmaps])
            if high - low < 1e-9:
                low, high = low - 1, high + 1
            limits.append((low, high))
        self.scene.setRange(xRange=limits[0], yRange=limits[1], padding=0 if run.view else 0.08)
        abscissas = [run.time if c.x is None else c.x for c in run.curves]
        self.graph.setXRange(min(float(x.min()) for x in abscissas),
                             max(float(x.max()) for x in abscissas), padding=0.02)
        low = min(float(np.nanmin(c.y)) for c in run.curves)
        high = max(float(np.nanmax(c.y)) for c in run.curves)
        if high - low < 1e-9 * max(1, abs(high)):
            low, high = low - 1, high + 1
        # Head-room for the legend.
        self.graph.setYRange(low, high + 0.35 * (high - low), padding=0.05)

    def _frame(self, index: int) -> None:
        for item, part in self.moving:
            if isinstance(part, Heatmap):
                item.setImage(part.values[index], autoLevels=False)
                continue
            item.setData(part.x[index] if part.x.ndim == 2 else part.x,
                         part.y[index] if part.y.ndim == 2 else part.y)
        for body, item, trail in self.bodies:
            item.setData([body.x[index]], [body.y[index]])
            if trail is not None:
                trail.setData(body.x[:index + 1], body.y[:index + 1])
        if self.marker_follows_time:
            self.marker.setValue(self.run.time[index])

    def start(self) -> None:
        self.refresh()
        if self.run.still:
            return
        self.clock.start()
        self.timer.start()
        self.play.setText("Начать заново")

    def _advance(self) -> None:
        time = self.run.time
        share = min(1.0, self.clock.elapsed() / (1000 * self.run.animation_seconds))
        moment = time[0] + share * (time[-1] - time[0])
        self._frame(min(int(np.searchsorted(time, moment)), len(time) - 1))
        if share >= 1:
            self.timer.stop()
            self.play.setText("Повторить")

    def _record(self) -> None:
        """Emit parameters exactly and results with the scatter of the instrument."""
        if self.debounce.isActive():
            self.refresh()
        available = self.values() | self.run.results
        row = {}
        for column in self.experiment.columns:
            value = available[column.key]
            if value is not None and column.error:
                value = self.random.gauss(value, abs(value) * column.error)
            row[column.key] = value
        self.measured.emit(row)

    def hideEvent(self, event) -> None:
        self.timer.stop()
        self.play.setText("▶   Запустить")
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.debounce.stop()
        super().closeEvent(event)

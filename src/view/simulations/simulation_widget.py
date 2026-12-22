"""Projectile preview and timed playback share the same sampled trajectory."""
from PyQt6.QtCore import QElapsedTimer, Qt, QTimer
from PyQt6.QtWidgets import (
    QComboBox, QGroupBox, QHBoxLayout, QLabel, QPushButton, QSlider,
    QSpinBox, QVBoxLayout, QWidget,
)
import pyqtgraph as pg

from ...model.kinematics import ProjectileModel
from .registry import register_simulation


class SimulationWidget(QWidget):
    PLANET_GRAVITY = {
        "Земля": 9.81, "Луна": 1.62, "Марс": 3.72, "Юпитер": 24.79, "Венера": 8.87
    }

    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setSpacing(28)
        left = QVBoxLayout()
        layout.addLayout(left, 3)
        self.plot = pg.PlotWidget(background="#101d35")
        self.plot.setLabel("bottom", "Расстояние", units="м")
        self.plot.setLabel("left", "Высота", units="м")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setAspectLocked(True)
        self.plot.setMouseEnabled(False, False)
        self.plot.hideButtons()
        self.preview = self.plot.plot(pen=pg.mkPen("#7bb9ff", width=2))
        self.trail = self.plot.plot(pen=pg.mkPen("#ffcb71", width=3))
        self.ball = self.plot.plot(symbol="o", symbolBrush="#ffcb71", symbolSize=16)
        left.addWidget(self.plot, 1)
        self.metrics = QLabel()
        self.metrics.setObjectName("metrics")
        self.metrics.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(self.metrics)

        group = QGroupBox("Параметры")
        group.setMinimumWidth(248)
        layout.addWidget(group, 1)
        controls = QVBoxLayout(group)
        controls.setSpacing(12)
        self.angle_label = QLabel()
        self.angle_slider = QSlider(Qt.Orientation.Horizontal)
        self.angle_slider.setRange(0, 90)
        self.angle_slider.setAccessibleName("Угол броска")
        self.velocity_spinbox = QSpinBox()
        self.velocity_spinbox.setRange(1, 100)
        self.velocity_spinbox.setSuffix(" м/с")
        self.velocity_slider = QSlider(Qt.Orientation.Horizontal)
        self.velocity_slider.setRange(1, 100)
        self.velocity_slider.setAccessibleName("Начальная скорость")
        self.velocity_spinbox.valueChanged.connect(self.velocity_slider.setValue)
        self.velocity_slider.valueChanged.connect(self.velocity_spinbox.setValue)
        self.planet_combo = QComboBox()
        self.planet_combo.addItems(self.PLANET_GRAVITY)
        self.gravity = QLabel()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setObjectName("note")
        for item in (self.angle_label, self.angle_slider, QLabel("Начальная скорость"),
                     self.velocity_spinbox, self.velocity_slider, QLabel("Планета"),
                     self.planet_combo, self.gravity, self.note):
            controls.addWidget(item)
        controls.addStretch()
        self.launch = QPushButton("▶   Бросить")
        self.launch.setObjectName("primary")
        self.launch.clicked.connect(self.start)
        reset = QPushButton("Сбросить")
        reset.clicked.connect(self.reset)
        self.back = QPushButton("←  К теории")
        for button in (self.launch, reset, self.back):
            controls.addWidget(button)
        self.clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.advance)
        self.reset()
        self.velocity_slider.valueChanged.connect(self.refresh)
        self.angle_slider.valueChanged.connect(self.refresh)
        self.planet_combo.currentTextChanged.connect(self.refresh)

    def reset(self):
        self.angle_slider.setValue(45)
        self.velocity_slider.setValue(25)
        self.planet_combo.setCurrentIndex(0)
        self.refresh()

    def refresh(self):
        self.timer.stop()
        self.launch.setText("▶   Бросить")
        speed = self.velocity_slider.value()
        angle = self.angle_slider.value()
        g = self.PLANET_GRAVITY[self.planet_combo.currentText()]
        self.angle_label.setText(f"Угол броска     {angle}°")
        self.gravity.setText(f"g = {g:.2f} м/с²\nБез сопротивления воздуха".replace(".", ","))
        args = speed, angle, g
        self.x, self.y = ProjectileModel.calculate_trajectory(*args)
        self.distance = ProjectileModel.calculate_range(*args)
        self.duration = ProjectileModel.calculate_time_of_flight(*args)
        height = ProjectileModel.calculate_max_height(*args)
        self.metrics.setText((
            f"Дальность  {self.distance:.1f} м     Высота  {height:.1f} м     "
            f"Время  {self.duration:.1f} с"
        ).replace(".", ","))
        self.metrics.setWordWrap(True)
        self.note.setText("Физика сработала. План — нет.\nДальность равна нулю."
                          if angle in (0, 90) else "")
        self.preview.setData(self.x, self.y)
        self.trail.clear()
        self.ball.setData([0], [0])
        self.plot.setRange(xRange=(0, max(1, self.distance)), yRange=(0, max(1, height)),
                           padding=0.08)

    def start(self):
        self.refresh()
        if self.duration:
            self.clock.start()
            self.timer.start()
            self.launch.setText("Начать заново")

    def advance(self):
        fraction = min(1, self.clock.elapsed() / (1000 * self.duration))
        i = round(fraction * (len(self.x) - 1))
        self.trail.setData(self.x[:i + 1], self.y[:i + 1])
        self.ball.setData([self.x[i]], [self.y[i]])
        if fraction >= 1:
            self.timer.stop()
            self.launch.setText("Повторить")

    def get_back_button(self):
        return self.back


register_simulation("Баллистическое движение", SimulationWidget)

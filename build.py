"""Build the desktop app without including any user's SQLite database."""
import os
from pathlib import Path
import subprocess
import sys

import PyInstaller.__main__


def mac_icon():
    from PyQt6.QtCore import QRectF, Qt
    from PyQt6.QtGui import QColor, QImage, QPainter
    from PyQt6.QtSvg import QSvgRenderer

    folder = Path("build/lab.iconset")
    folder.mkdir(parents=True, exist_ok=True)
    logo = QSvgRenderer("assets/mark.svg")
    for size in (16, 32, 128, 256, 512):
        for factor in (1, 2):
            side = size * factor
            image = QImage(side, side, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.scale(side / 100, side / 100)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#0b1932"))
            painter.drawRoundedRect(QRectF(6, 6, 88, 88), 20, 20)
            logo.render(painter, QRectF(16, 16, 68, 68))
            painter.end()
            suffix = "@2x" if factor == 2 else ""
            image.save(str(folder / f"icon_{size}x{size}{suffix}.png"))
    subprocess.run(["iconutil", "-c", "icns", str(folder)], check=True)
    return "build/lab.icns"


def check_destination(root):
    """PyInstaller replaces these folders wholesale, including old bundled profiles."""
    for name in ("TragictoryPhysics", "TragictoryPhysics.app"):
        for db in (root / name).rglob("physics_data.sqlite"):
            raise RuntimeError(
                f"Обнаружена база {db}. Перенесите старую сборку за пределы dist "
                "и сохраните копию профиля перед обновлением (см. README)."
            )


def build():
    os.chdir(Path(__file__).resolve().parent)
    check_destination(Path("dist"))
    args = [
        "main.py", "--name=TragictoryPhysics", "--windowed", "--onedir", "--noconfirm",
        "--add-data=assets:assets", "--collect-submodules=src.model.content",
        "--collect-submodules=src.model.experiments",
        "--collect-data=pyqtgraph",
    ]
    if sys.platform == "darwin":
        args.extend(["--icon=" + mac_icon(), "--osx-bundle-identifier=org.tragictory.physics"])
    PyInstaller.__main__.run(args)


if __name__ == "__main__":
    build()

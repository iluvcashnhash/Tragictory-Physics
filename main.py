"""Desktop entry point. Resources are relative to the bundle, never the shell."""
import sys

from PyQt6.QtWidgets import QApplication

from src.controller.main_controller import MainController
from src.model import db_setup, seed_data


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Tragictory Physics")
    db_setup.initialize_db()
    seed_data.ensure_course()
    controller = MainController()
    controller.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

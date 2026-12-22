"""Desktop entry point. Resources are relative to the bundle, never the shell."""
import os
import sys
import tempfile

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
    if "--smoke-test" in sys.argv:
        from src.smoke import check_package
        check_package(app, controller)
    result = app.exec()
    controller.db_manager.close()
    return result


if __name__ == "__main__":
    if "--smoke-test" in sys.argv:
        with tempfile.TemporaryDirectory() as folder:
            os.environ["TRAGICTORY_DATA_DIR"] = folder
            sys.exit(main())
    sys.exit(main())

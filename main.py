"""Desktop entry point. Resources are relative to the bundle, never the shell."""
import os
import sqlite3
import sys
import tempfile

from PyQt6.QtWidgets import QApplication, QMessageBox

from src.controller.main_controller import MainController
from src.model import database, seed_data
from src.version import __version__


def keep_offline():
    """Lessons are local; stop Chromium's own background update requests."""
    name = "QTWEBENGINE_CHROMIUM_FLAGS"
    flags = "--disable-background-networking --disable-component-update"
    os.environ[name] = f"{os.environ.get(name, '')} {flags}".strip()


def main():
    keep_offline()
    app = QApplication(sys.argv)
    app.setApplicationName("Tragictory Physics")
    app.setApplicationVersion(__version__)
    try:
        database.initialize_db()
        seed_data.ensure_course()
        controller = MainController()
    except (OSError, sqlite3.Error) as error:
        if "--smoke-test" in sys.argv:
            raise
        QMessageBox.critical(None, "Tragictory Physics", (
            f"Не удалось открыть базу курса:\n{database.get_db_path()}\n\n{error}\n\n"
            "Проверьте место на диске и доступ к папке. Ваши записи не изменены."))
        return 1
    controller.show()
    if "--smoke-test" in sys.argv:
        from src.smoke import check_package
        check_package(app, controller)
    result = app.exec()
    controller.repository.close()
    return result


if __name__ == "__main__":
    if "--smoke-test" in sys.argv:
        with tempfile.TemporaryDirectory() as folder:
            os.environ["TRAGICTORY_DATA_DIR"] = folder
            sys.exit(main())
    sys.exit(main())

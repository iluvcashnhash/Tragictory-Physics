"""Validate a frozen build: imports, resources, models and the local bridge.

Every experiment window is opened from source by ``tests/test_ui.py``. Here the
question is whether the package is complete, so every model is calculated, while
the window opens one experiment per section. Work is split between timer events:
the application stays alive and can report its own timeout.
"""
import logging

from PyQt6.QtCore import QTimer

from .model.content import CONTENT_REGISTRY
from .model.experiments import EXPERIMENTS

# A frozen build that lost lesson modules would otherwise agree with itself.
MINIMUM_LESSONS = 197
MINIMUM_EXPERIMENTS = 197
TIMEOUT_MS = 80_000

COMPLETE, INCOMPLETE, TIMED_OUT, NO_EXPERIMENT = 0, 2, 3, 4
log = logging.getLogger(__name__)


def _steps(controller):
    """Yield between small pieces of work; return the exit code."""
    lessons = list(controller.lessons.values())
    if (len(lessons) != len(CONTENT_REGISTRY) or len(lessons) < MINIMUM_LESSONS
            or len(EXPERIMENTS) < MINIMUM_EXPERIMENTS):
        return INCOMPLETE
    for item in EXPERIMENTS.values():
        item.run()
        yield
    window = controller.main_window
    for lesson in {lesson["section"]: lesson for lesson in lessons}.values():
        controller.experiment(lesson["id"])
        if window.bench is None:
            log.error("Не открылся опыт %s", lesson["slug"])
            return NO_EXPERIMENT
        yield
        window.leave_experiment()
        yield
    return COMPLETE


def check_package(app, controller):
    """Run the checks once the page is ready and exit with their code."""
    window = controller.main_window
    work = _steps(controller)
    waiting = QTimer(window)
    working = QTimer(window)

    def advance():
        try:
            next(work)
        except StopIteration as end:
            working.stop()
            app.exit(end.value)
        except Exception:
            # An exception inside a Qt slot would otherwise leave the process running.
            log.exception("Проверка сборки прервана")
            working.stop()
            app.exit(NO_EXPERIMENT)

    def page_checked(ready):
        if ready and not working.isActive() and waiting.isActive():
            waiting.stop()
            working.start(0)

    working.timeout.connect(advance)
    waiting.timeout.connect(lambda: window.web.page().runJavaScript(
        "typeof katex !== 'undefined' && !!document.querySelector('.card')", page_checked))
    waiting.start(250)
    QTimer.singleShot(TIMEOUT_MS, lambda: app.exit(TIMED_OUT))

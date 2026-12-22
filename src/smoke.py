"""Validate frozen imports, resources and the local bridge from a clean profile."""
from PyQt6.QtCore import QTimer

from .model.content import CONTENT_REGISTRY

# A frozen build that lost lesson modules would otherwise agree with itself.
MINIMUM_LESSONS = 79
MINIMUM_EXPERIMENTS = 35


def check_package(app, controller):
    window = controller.main_window

    def verify(ready):
        if not ready:
            return
        experiments = [x for x in controller.lessons.values() if x["experiment"]]
        if (len(controller.lessons) != len(CONTENT_REGISTRY)
                or len(controller.lessons) < MINIMUM_LESSONS
                or len(experiments) < MINIMUM_EXPERIMENTS):
            app.exit(2)
            return
        for item in experiments:
            controller.experiment(item["id"])
            if window.simulation is None:
                app.exit(4)
                return
            window.leave_experiment()
        app.exit(0)

    timer = QTimer(window)
    timer.timeout.connect(lambda: window.web.page().runJavaScript(
        "typeof katex !== 'undefined' && !!document.querySelector('.card')", verify
    ))
    timer.start(250)
    QTimer.singleShot(60000, lambda: app.exit(3))

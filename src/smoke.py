"""Validate frozen imports, resources and the local bridge from a clean profile."""
from PyQt6.QtCore import QTimer


def check_package(app, controller):
    window = controller.main_window

    def verify(ready):
        if not ready:
            return
        experiments = [x for x in controller.lessons.values() if x["experiment"]]
        if len(controller.lessons) != 42 or len(experiments) != 19:
            app.exit(2)
            return
        for item in experiments:
            controller.experiment(item["id"])
            window.leave_experiment()
        app.exit(0)

    timer = QTimer(window)
    timer.timeout.connect(lambda: window.web.page().runJavaScript(
        "typeof katex !== 'undefined' && !!document.querySelector('.card')", verify
    ))
    timer.start(250)
    QTimer.singleShot(30000, lambda: app.exit(3))

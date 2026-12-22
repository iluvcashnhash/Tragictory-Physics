"""The package check reports success and every kind of failure by its exit code."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src import smoke
from src.model.content import CONTENT_REGISTRY


def finish(work):
    """Exhaust the generator and return its exit code."""
    while True:
        try:
            next(work)
        except StopIteration as end:
            return end.value


class SmokeTest(unittest.TestCase):
    def setUp(self):
        window = SimpleNamespace(bench=None)
        window.leave_experiment = lambda: setattr(window, "bench", None)
        self.opened = []
        self.controller = SimpleNamespace(
            lessons=dict(enumerate({"id": i, "slug": x["slug"], "section": x["section"]}
                                   for i, x in enumerate(CONTENT_REGISTRY))),
            main_window=window)

        def experiment(key):
            self.opened.append(key)
            window.bench = object()
        self.controller.experiment = experiment

    def test_complete_package(self):
        models = {slug: MagicMock() for slug in smoke.EXPERIMENTS}
        with patch.object(smoke, "EXPERIMENTS", models):
            self.assertEqual(finish(smoke._steps(self.controller)), smoke.COMPLETE)
        for model in models.values():
            model.run.assert_called_once()
        self.assertEqual(len(self.opened), len({x["section"] for x in CONTENT_REGISTRY}))

    def test_missing_lesson_or_experiment(self):
        with patch.object(smoke, "EXPERIMENTS", {}):
            self.assertEqual(finish(smoke._steps(self.controller)), smoke.INCOMPLETE)
        self.controller.lessons.popitem()
        self.assertEqual(finish(smoke._steps(self.controller)), smoke.INCOMPLETE)

    def test_experiment_that_does_not_open(self):
        self.controller.experiment = lambda key: None
        with patch.object(smoke, "EXPERIMENTS", {str(i): MagicMock() for i in range(197)}), \
                self.assertLogs(smoke.log, "ERROR"):
            self.assertEqual(finish(smoke._steps(self.controller)), smoke.NO_EXPERIMENT)

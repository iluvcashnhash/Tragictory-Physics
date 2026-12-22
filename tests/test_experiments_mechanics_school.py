"""School mechanics experiments against independent calculations."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments.core import G
from src.model.experiments.mechanics_school import EXPERIMENTS

BY_SLUG = {item.slug.split(".")[1]: item for item in EXPERIMENTS}


class MechanicsSchoolTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_descriptions_and_corners(self):
        for item in EXPERIMENTS:
            self.assertEqual(experiment_issues(item), [], item.slug)

    def test_barometer(self):
        item = BY_SLUG["atmosphere"]
        # Hydrostatics dp/dz = −ρg of an ideal gas that cools by 6.5 K per kilometre.
        z = np.linspace(0, 8000, 20001)
        slope = 0.0289644 * 9.80665 / (8.31446 * (288.15 - 0.0065 * z))
        expected = 101.325 * math.exp(-np.trapezoid(slope, z))
        self.close(item.run(h=8).results["p"], expected, 1e-6)
        self.close(item.run(h=5).results["p"], 54.02, 1e-3)  # standard atmosphere table
        for rho, column in ((13600.0, .76), (1000.0, 10.33)):
            r = item.run(h=0, rho=rho).results
            self.close(r["H"], column, 1e-3)
            self.close(rho * G * r["H"], 101325)

    def test_lever(self):
        item = BY_SLUG["simple-machines"]
        r = item.run(m=6, l1=.2, l2=.6, Mf=0).results
        self.close(r["F"], 2 * G)
        self.close(r["eta"], 100)
        self.close(r["F"] * r["s2"] / 100, r["As"])
        run = item.run(m=5, l1=.1, l2=.5, Mf=1.5)
        load, hook = run.bodies[0], run.bodies[2]
        self.close(np.ptp(load.y), .05)
        self.close(100 * np.ptp(hook.y), run.results["s2"])
        # Balance of moments at every angle, then the work of the hand along its path.
        force = (5 * G * -load.x + 1.5) / hook.x
        middle = (force[1:] + force[:-1]) / 2
        self.close(-np.sum(middle * np.diff(hook.y)), run.results["As"], 1e-4)
        self.close(force.min(), run.results["F"], 1e-3)
        lengths = np.hypot(hook.x, hook.y)
        self.close(lengths.min(), lengths.max())
        self.assertLess(run.results["eta"], item.run(m=20, l1=.1, l2=.5, Mf=1.5).results["eta"])

    def test_free_fall(self):
        item = BY_SLUG["free-fall"]
        for g in (9.81, 1.62, 3.71):
            run = item.run(h=40, g=g)
            r = run.results
            self.close(r["v"] ** 2 / 2, g * 40)
            self.close(40 / r["t"], r["v"] / 2)
            y = run.bodies[0].y[run.time < .9 * r["t"]]
            self.close(np.diff(y, 2).mean() / run.time[1] ** 2, -g, 1e-4)
            self.close(run.bodies[0].y[-1], 0)
        self.assertEqual(len(item.run(g=9.81).bodies), 1)

    def test_circle(self):
        item = BY_SLUG["circular-motion"]
        run = item.run(R=2, T=4)
        body, h = run.bodies[0], run.time[1]
        speed = np.hypot(np.gradient(body.x, h), np.gradient(body.y, h))[5:-5]
        self.close(speed.mean(), run.results["v"], 1e-4)
        ax, ay = np.diff(body.x, 2) / h**2, np.diff(body.y, 2) / h**2
        self.close(np.hypot(ax, ay).mean(), run.results["a"], 1e-4)
        # The acceleration points to the centre and the drawn projections agree with it.
        self.assertLess(np.abs(ax * body.y[1:-1] - ay * body.x[1:-1]).max(), 1e-6)
        self.assertLess((ax * body.x[1:-1] + ay * body.y[1:-1]).max(), 0)
        self.assertLess(np.abs(ax - run.curves[0].y[1:-1]).max(), 1e-3)
        self.close(item.run(R=2, T=2).results["a"], 2 * item.run(R=1, T=2).results["a"])


if __name__ == "__main__":
    unittest.main()

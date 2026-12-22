"""Introductory experiments: independent physics and every number promised to the reader."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments.basics import EXPERIMENTS, SIZES, vapour_pressure
from src.model.experiments.core import G
from src.model.lab_analysis import fit_line, transform

BY_SLUG = {item.slug.split(".")[1]: item for item in EXPERIMENTS}


def fit(name, key, values, **fixed):
    """Line of the suggested graph after the reader has recorded these settings."""
    item = BY_SLUG[name]
    rows = [item.defaults() | fixed | {key: v} | item.run(**fixed, **{key: v}).results for v in values]
    (x, fx), (y, fy) = item.axes
    line = fit_line([transform(fx, row[x]) for row in rows], [transform(fy, row[y]) for row in rows])
    return line.slope, line.intercept


class BasicsTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6, zero=1e-9):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=zero), f"{value} != {expected}")

    def test_descriptions_and_corners(self):
        self.assertEqual(len(EXPERIMENTS), 10)
        for item in EXPERIMENTS:
            self.assertEqual(experiment_issues(item), [], item.slug)
            for text, low, high in ((item.scene, 150, 450), (item.idea, 150, 450), (item.explanation, 250, 700)):
                self.assertTrue(low <= len(text) <= high, (item.slug, len(text)))
                self.assertNotIn("\\", text)

    def test_pendulum(self):
        item = BY_SLUG["science"]
        slope, _ = fit("science", "L", (25, 50, 75, 100, 150))
        self.close(slope, 2 * math.pi / math.sqrt(100 * G), .003)
        self.close(slope, .20, .005)
        self.close(item.run(L=200).results["T"], 2.84, .003)
        self.assertEqual(item.run(m=50).results, item.run(m=500).results)
        self.close(item.run(angle=45).results["T"], 2.09, .003)
        # The drawn motion repeats after the stated period and keeps its energy.
        run = item.run(angle=45, L=75)
        ball, rate = run.bodies[1], run.time[1]
        x = ball.x - .45
        crossings = [run.time[i] + rate * x[i] / (x[i] - x[i + 1]) for i in range(len(x) - 1) if x[i] > 0 >= x[i + 1]]
        self.close(np.diff(crossings).mean(), run.results["T"], 1e-3)
        speed = np.hypot(np.gradient(ball.x, rate), np.gradient(ball.y, rate))[2:-2]
        energy = speed**2 / 2 + G * ball.y[2:-2]
        self.assertLess(np.ptp(energy), .01 * G * .75)

    def test_average_speed(self):
        item = BY_SLUG["uniform-motion"]
        ways = (40, 80, 120, 160, 200, 240)
        for mode, expected in ((0, 48), (1, 50)):
            slope, intercept = fit("uniform-motion", "s", ways, mode=mode)
            self.close(slope, expected)
            self.close(intercept, 0, zero=1e-6)
        self.close(120 / item.run(stop=30).results["t"], 40)
        for mode in (0, 1):
            run = item.run(v1=90, v2=30, stop=20, mode=mode)
            car, even = run.bodies[0].x, run.bodies[1].x
            self.close(np.interp(run.results["t"], run.time, car), 120, 1e-6)
            self.close(np.interp(run.results["t"], run.time, even), 120, 1e-6)
            speeds = set(np.round(np.diff(car) / np.diff(run.time), 3))
            self.assertTrue({90, 30, 0} <= speeds)
        run = item.run()
        self.assertGreater(run.bodies[2].x[300], run.bodies[1].x[300])

    def test_carts(self):
        item = BY_SLUG["inertia"]
        slope, intercept = fit("inertia", "load", (0, .5, 1, 1.5, 2, 2.5, 3))
        self.close(slope, 1)
        self.close(intercept, 1.2)
        self.close(fit("inertia", "load", (0, 1, 3), m1=2)[0], .5)
        r = item.run().results
        self.close(r["v1"], .52, .01)
        self.close(r["v2"], .44, .015)
        self.close(item.run(d=10).results["v1"], 2 * r["v1"])
        run = item.run(m1=1.5, load=1, d=8)
        r = run.results
        self.close(1.5 * r["v1"], 2.2 * r["v2"])  # momentum
        self.close(1.5 * r["v1"]**2 / 2 + 2.2 * r["v2"]**2 / 2, 200 * .08**2 / 2)  # energy of the spring
        left, right = run.lines[4].x[:, 1], run.lines[5].x[:, 0]
        self.close((left[-1] - left[-50]) / (run.time[-1] - run.time[-50]), -r["v1"], 1e-6)
        centre = 1.5 * left + 2.2 * right
        self.assertLess(np.ptp(centre), 1e-9)
        shown = np.gradient(right, run.time)
        self.assertLess(np.abs(shown - run.curves[1].y)[2:-2].max(), .02 * r["v2"])

    def test_density(self):
        item = BY_SLUG["density"]
        for body, expected, cavity in ((1, 2.7, 0), (2, 7.8, 0), (3, 11.3, 0), (4, 8.9, 10)):
            slope, intercept = fit("density", "size", range(1, 9), body=body)
            self.close(slope, expected)
            self.close(-intercept / slope, cavity, zero=1e-6)
        r = item.run(body=4).results
        self.close(r["m"] / r["V"], 5.8, .01)
        for body in range(1, 6):
            for size in (1, 8):
                for water in (80, 180):
                    run = item.run(body=body, size=size, V0=water)
                    level = run.curves[0].y
                    self.close(level[0], water)
                    self.close(level[-1], run.results["V1"], 1e-4)
                    self.assertTrue((np.diff(level) > -1e-9).all())
                    if body < 5:  # the stone is covered with water
                        self.assertGreater(level[-1] / 20, .1 + (6 * SIZES[size - 1] / math.pi) ** (1 / 3))
        r = item.run(body=5).results
        self.assertIsNone(r["V"])
        self.close(r["V1"] - 120, 17.4)  # Archimedes: the displaced water weighs as much as the body
        self.close(r["m"], 17.4)

    def test_gravity(self):
        masses = (.2, .5, 1, 1.5, 2)
        for g in (9.81, 6.0, 1.62):
            slope, intercept = fit("gravity-force", "m", masses, g=g)
            self.close(slope, g)
            self.close(intercept, 0)
        slope, intercept = fit("gravity-force", "m", masses[1:], N=2)
        self.close(slope, 9.81)
        self.close(intercept, -2)
        item = BY_SLUG["gravity-force"]
        self.assertEqual(item.run(m=.1, N=5).results["F"], 0)

    def test_pressure(self):
        item = BY_SLUG["pressure-solids"]
        slope, intercept = fit("pressure-solids", "S", (50, 100, 150, 200, 300, 500))
        self.close(slope, 98.1)
        self.close(intercept, 0, zero=1e-6)
        for area, pressure, depth in ((100, 9810, 20), (200, 4905, 10), (500, 1962, 4)):
            r = item.run(S=area).results
            self.close(r["p"], pressure)
            self.close(r["d"], depth, .03)
            self.close(r["p"] * r["S2"], 98.1)
        self.close(item.run(m=5).results["d"], item.run(m=10, S=200).results["d"])
        run = item.run(S=50, m=12)  # the drawn surface goes down as far as the result says
        self.close(-10 * run.lines[0].y[-1].min(), run.results["d"], 1e-3)
        self.assertLess(run.results["d"], 50)

    def test_motor(self):
        item = BY_SLUG["work-power"]
        for motor, power in ((1, 60), (2, 150), (3, 300)):
            slope, intercept = fit("work-power", "h", (2, 4, 6, 8, 10), motor=motor)
            self.close(slope, power)
            self.close(intercept, 0, zero=1e-6)
            for mass in (10, 40):
                r = item.run(motor=motor, m=mass).results
                self.close(r["A"], power * r["t"])
                self.close(r["F"] * r["v"], power)
                self.close(r["A"], mass * G * 5)
        run = item.run()
        self.close(run.results["t"], 6.5, .01)
        self.close(run.time[-1], 9.8, .01)

    def test_shot(self):
        item = BY_SLUG["thermal-motion"]
        rows = [item.run(n=n).results for n in (20, 40, 60, 80, 100)]
        rows += [item.run(n=0, Q=q).results for q in (100, 200, 300, 400, 500)]
        line = fit_line([r["dt"] for r in rows], [r["E"] for r in rows])
        self.close(line.slope, 65)
        self.close(line.intercept, 0, zero=1e-6)
        self.close(item.run().results["dt"], 50 * G * 1 / 130)  # n·g·h/c without the mass
        self.close(item.run(n=0, Q=250).results["dt"], 3.8, .02)
        self.close(item.run(Q=250).results["dt"], 7.6, .01)
        self.close(item.run(m=1).results["dt"], item.run().results["dt"])
        self.assertEqual(item.run(n=0, Q=0).results["dt"], 0)
        run = item.run(n=30, Q=100)
        self.close(run.curves[0].y[-1], run.results["dt"])
        reach = np.hypot(run.clouds[0].x, run.clouds[0].y)
        self.assertLess(reach.max(), 5)  # the grains stay in the tube

    def test_combustion(self):
        item = BY_SLUG["combustion"]
        for kind, expected in ((1, 27), (2, 13.5), (3, 8.1)):
            slope, intercept = fit("combustion", "m", (4, 8, 12, 16, 20), burner=kind)
            self.close(slope, expected)
            self.close(intercept, 0, zero=1e-6)
        r = item.run().results
        self.close(r["rise"], 21.4, .003)
        self.close(4.2 * 3 * r["rise"], r["Q"])
        hot = item.run(q=46, m=20, M=2)
        self.assertIsNone(hot.results["Q"])
        self.assertEqual(hot.results["rise"], 80)
        self.assertIsNotNone(item.run(q=46, m=20, M=3).results["Q"])

    def test_boiling(self):
        item = BY_SLUG["boiling"]
        slope, intercept = fit("boiling", "tau", (2, 4, 6, 8, 10))
        self.close(slope, 2.26, .003)
        self.close(intercept, 0, zero=1e-6)
        for pressure, point in ((30, 69.10), (50, 81.32), (100, 99.61), (150, 111.35), (200, 120.21)):  # steam tables
            self.close(item.run(p=pressure).results["tb"], point, 3e-4)
        self.close(float(vapour_pressure(20)), 2.339, 1e-3)
        self.assertEqual(item.run(N=200).results["tb"], item.run(N=1000).results["tb"])
        self.close(item.run().results["m"], 66, .01)
        for pressure in (30, 100, 200):  # Clausius–Clapeyron; the vapour is nearly an ideal gas
            r = item.run(p=pressure).results
            t = r["tb"]
            growth = float(vapour_pressure(t + .1) - vapour_pressure(t - .1)) / .2 / pressure
            ideal = 8.314 / 18.015 * (t + 273.15) ** 2 * growth
            self.close(1000 * r["Q"] / r["m"], ideal, .035)  # J/g


if __name__ == "__main__":
    unittest.main()

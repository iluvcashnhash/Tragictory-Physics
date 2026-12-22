"""School experiments on motion, sound, engines, crystals and current."""
import math
import re
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments.core import G
from src.model.experiments.school_more import EXPERIMENTS
from src.model.lab_analysis import fit_line, transform

BY_SLUG = {item.slug.split(".")[1]: item for item in EXPERIMENTS}


def journal(item, key, values, **fixed):
    """Follow the steps: vary one slider, then fit a line on the suggested axes."""
    points = []
    for value in values:
        settings = item.defaults() | fixed | {key: value}
        row = settings | item.run(**settings).results
        points.append([transform(name, row[column]) for column, name in item.axes])
    x, y = np.array(points).T
    fit = fit_line(x, y)
    return fit, np.abs(y - fit.slope * x - fit.intercept).max() / np.abs(y).max()


class SchoolMoreTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-8),
                        f"{value} != {expected}")

    def line(self, name, key, values, slope, intercept=0.0, tolerance=1e-6, **fixed):
        fit, residual = journal(BY_SLUG[name], key, values, **fixed)
        self.close(fit.slope, slope, tolerance)
        self.assertLess(abs(fit.intercept - intercept), tolerance * max(1, abs(slope), abs(intercept)) * 10)
        self.assertLess(residual, max(tolerance, 1e-9))

    def test_descriptions_and_corners(self):
        for item in EXPERIMENTS:
            self.assertEqual(experiment_issues(item), [], item.slug)
            for text, low, high in ((item.scene, 150, 450), (item.idea, 150, 450), (item.explanation, 250, 700)):
                self.assertTrue(low <= len(text) <= high, f"{item.slug}: {len(text)}")
            names = {p.label for p in item.parameters} | {"Запустить"}
            for step in item.steps:
                self.assertLessEqual(set(re.findall("«(.+?)»", step)), names, item.slug)

    def test_route(self):
        item = BY_SLUG["kinematics"]
        self.line("kinematics", "b", (1, 2, 4, 6, 8, 10), 1, 16)
        for turn in range(0, 181, 15):
            run = item.run(a=6, b=5, turn=turn, v1=20, v2=10)
            r, body = run.results, run.bodies[0]
            self.close(r["s"] ** 2, 36 + 25 + 60 * math.cos(math.radians(turn)))
            self.assertLessEqual(r["s"], r["l"] + 1e-9)
            measured = np.hypot(np.diff(body.x), np.diff(body.y)).sum()
            self.assertLess(abs(measured - 11), 0.05)  # one step of the grid cuts the corner
            self.close(run.time[-1], 60 * (6 / 20 + 5 / 10))
        self.close(item.run(a=4, b=4, v1=30, v2=15).results["vp"], 20)
        self.close(item.run(turn=180).results["s"], 1)

    def test_crossing(self):
        item = BY_SLUG["relative-motion"]
        self.line("relative-motion", "u", (0, .5, 1, 1.5, 2, 2.5, 3), 60)
        r = item.run(beta=30).results
        self.close(r["drift"], 0)
        self.close(r["t"], 69.28, 1e-3)
        r = item.run(v=4).results
        self.close(r["t"], 30)
        self.close(r["drift"], 30)
        run = item.run(v=3, u=2, d=100, beta=40)
        raft, boat, h = run.bodies[0], run.bodies[1], run.time[1]
        # Relative to the water the speed of the boat is v′; relative to the bank it is the result.
        self.close(np.hypot(np.diff(boat.x - raft.x), np.diff(boat.y)).mean() / h, 3)
        self.close(np.hypot(np.diff(boat.x), np.diff(boat.y)).mean() / h, run.results["vb"])
        self.close(boat.y[-1], 100)

    def test_impact(self):
        item = BY_SLUG["momentum"]
        self.line("momentum", "dt", (10, 20, 30, 50, 100, 150), 700)
        for values in ({}, {"e": .5}, {"m": 40, "v": 3, "dt": 30, "e": .3}):
            run = item.run(**values)
            settings, r = item.defaults() | values, run.results
            force = run.curves[0].y
            # Area under the force is the change of momentum; Newton's law gives the drawn motion.
            self.close(np.trapezoid(force, run.time), r["dp"], 2e-3)
            nose = run.bodies[0].x + 0.55
            h = (run.time[1] - run.time[0]) / 1000
            speed = np.diff(nose) / h
            self.close(speed[0], settings["v"], 1e-6)
            self.assertLess(abs(speed[-1] + settings["e"] * settings["v"]), 1e-6)
            self.assertLess(np.abs(np.diff(nose, 2) / h**2 * settings["m"] + 1000 * force[1:-1]).max(),
                            0.05 * 1000 * force.max())
            self.close(100 * nose.max(), r["depth"], 1e-3)
        self.close(item.run(e=.5).results["dp"], 1050)
        self.close(item.run(dt=10).results["depth"], 5)

    def test_echo(self):
        item = BY_SLUG["sound"]
        # Laplace: v² = γRT/M of dry air.
        for celsius in (-40, 0, 20, 40):
            speed = math.sqrt(1.4 * 8.31446 * (celsius + 273.15) / 0.028965)
            self.line("sound", "s", (20, 50, 80, 120, 160, 200), speed / 2, tolerance=1e-3, T=celsius)
        self.assertLess(item.run(s=17).results["t"], 0.1)
        self.assertGreater(item.run(s=18).results["t"], 0.1)
        near, far = (item.run(s=s).results["I"] for s in (50, 100))
        self.close(near, 4 * far)
        self.close(near, 7.958, 1e-3)

    def test_bend(self):
        item = BY_SLUG["circular-dynamics"]
        radii = (20, 50, 80, 120, 160, 200)
        for mu in (.6, .3, .1):
            self.line("circular-dynamics", "R", radii, mu * G, mu=mu)
        self.assertEqual(item.run(m=1).results["vmax"], item.run(m=20).results["vmax"])
        self.close(item.run(m=20).results["F"], 117.72)
        for angle, mu in ((10, .6), (10, .1), (15, .3), (15, .1)):
            r = item.run(angle=angle, mu=mu).results
            tilt = math.radians(angle)
            # Forces per unit mass at the limit: solve N and friction ±μN from both projections.
            for speed, sign in ((r["vmax"], 1), (r["vmin"], -1)):
                if not speed:
                    self.assertGreaterEqual(mu, math.tan(tilt))
                    continue
                reaction = G / (math.cos(tilt) - sign * mu * math.sin(tilt))
                inward = reaction * (math.sin(tilt) + sign * mu * math.cos(tilt))
                self.close(speed**2 / 50, inward)
        self.close(item.run(angle=10).results["vmax"], 20.64, 1e-3)
        ice = item.run(angle=10, mu=.1).results
        self.close(ice["vmin"], 6.07, 1e-3)
        self.close(ice["vmax"], 11.75, 1e-3)
        run = item.run()
        car, h = run.bodies[0], run.time[1]
        speed = np.hypot(np.diff(car.x), np.diff(car.y)) / h
        self.close(speed.max(), run.results["vmax"], 5e-3)
        self.assertLess(speed[-1], 0.05 * speed.max())  # locked wheels stop it on the flat ground

    def test_engine(self):
        item = BY_SLUG["heat-engines"]
        loads = (0, 2, 5, 10, 15, 20)
        self.line("heat-engines", "P", loads, 2.5, 54)
        self.line("heat-engines", "P", loads, 1 / .46, 36, type=2.0)
        previous = -1
        for load in loads:
            r = item.run(P=load).results
            self.close(r["Q1"], r["A"] + r["Q2"])
            self.close(r["Q1"], 46 * r["m"])
            self.assertGreater(r["eta"], previous)
            previous = r["eta"]
        self.close(item.run(P=2).results["eta"], 10)
        self.close(previous, 30.77, 1e-3)
        self.close(item.run().results["m"], 3.13, 1e-3)
        self.close(item.run(type=2.0).results["m"], 2.656, 1e-3)

    def test_unit_cell(self):
        item = BY_SLUG["solids"]
        for metals, atoms in (((26.98, 63.55, 107.87, 196.97, 207.2), 4), ((22.99, 55.85, 183.84), 2)):
            fit, residual = journal(item, "M", metals)
            self.close(0.602 * fit.slope, atoms, 0.01)
            self.assertLess(residual, 0.01)
            for metal in metals:
                self.close(0.602214 * item.run(M=metal).results["mc"] / metal, atoms, 0.01)
        self.close(0.602214 * item.run(M=209.0).results["mc"] / 209, 1, 0.01)
        cold, warm = (item.run(T=T).results for T in (-100, 80))
        self.close(cold["mc"], warm["mc"])
        self.assertGreater(cold["rho"], warm["rho"])
        self.close(warm["a"] / cold["a"] - 1, 180 * 23.1e-6, 0.01)

    def test_current(self):
        item = BY_SLUG["current"]
        self.line("current", "t", (20, 60, 100, 160, 200, 300), 1)
        r = item.run().results
        self.close(r["N"] * 1e18 * 1.602e-19, 60, 1e-3)
        self.close(r["A"], 360)
        self.close(r["v"], 0.0734, 1e-3)
        # Dots that cross the section in the picture are proportional to the charge, not to the wire.
        passed = []
        for current, area in ((1, 1), (1, 4), (3, 4)):
            dots = item.run(I=current, S=area).clouds[0]
            left = dots.x < 1e-9
            crossed = left[1:] & left[:-1] & (dots.y[:-1] >= 2) & (dots.y[1:] < 2)
            passed.append(crossed.sum())
        self.assertLessEqual(abs(int(passed[0]) - int(passed[1])), 2)
        self.assertLessEqual(abs(int(passed[2]) - 3 * int(passed[1])), 4)

    def test_heaters(self):
        item = BY_SLUG["joule"]
        for mode in (1.0, 2.0):
            self.line("joule", "U", (3, 6, 9, 12), 1.2, mode=mode)
            run = item.run(mode=mode)
            r = run.results
            total = 1 / (1 / 4 + 1 / 8) if mode == 2 else 12
            self.close(r["Q1"] + r["Q2"], 12**2 / total * 300 / 1000)  # work of the source
            for key, curve in zip(("Q1", "Q2"), run.curves):
                self.close(np.ptp(curve.y) * 4.2 * .3, r[key])
        series, parallel = (item.run(mode=mode).results for mode in (1.0, 2.0))
        self.close(series["Q2"], 2.4)
        self.close(parallel["Q1"], 10.8)
        self.close(parallel["Q2"], 5.4)

    def test_balance(self):
        item = BY_SLUG["ampere-lorentz"]
        for magnet, field in ((1.0, .15), (2.0, .3), (3.0, .45)):
            self.line("ampere-lorentz", "I", (0, 1, 2, 3, 4, 5), 100 * field, magnet=magnet)
        for angle, expected in ((90, 120), (30, 60), (0, 0)):
            self.close(item.run(I=4, angle=angle).results["F"], expected)
        self.assertLess(item.run(I=-3).results["F"], 0)
        self.close(392.4 / 30, 13.08)
        run = item.run(I=5, magnet=3.0)
        self.close(run.curves[0].y[-1], run.results["P"], 0.01)
        # Newton's law for the frame: m·y″ = F − k·y − 2βm·y′.
        y = (run.curves[1].y - run.curves[0].y) / 1000 / 10
        h = run.time[1]
        balance = (.04 * np.diff(y, 2) / h**2 + 10 * y[1:-1] + .2 * (y[2:] - y[:-2]) / (2 * h))
        self.assertLess(np.abs(balance - run.results["F"] / 1000).max(), 1e-3)


if __name__ == "__main__":
    unittest.main()

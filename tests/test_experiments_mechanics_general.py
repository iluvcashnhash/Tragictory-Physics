"""Models of ``mechanics_general`` agree with independent solutions."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import mechanics_general as general
from src.model.experiments.core import G, integrate
from src.model.lab_analysis import fit_line, transform

BY_FUNCTION = {item.model.__name__: item for item in general.EXPERIMENTS}


def run(name, **values):
    return BY_FUNCTION[name].run(**values)


def journal_fit(name, key, values, **fixed):
    """Follow the steps: vary one slider and fit the suggested axes."""
    item, rows = BY_FUNCTION[name], []
    for value in values:
        settings = item.defaults() | fixed | {key: value}
        rows.append(settings | item.model(settings).results)
    (x, fx), (y, fy) = item.axes
    return fit_line([transform(fx, row[x]) for row in rows], [transform(fy, row[y]) for row in rows])


class MechanicsGeneralTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9), f"{value} != {expected}")

    def test_bench_and_texts(self):
        for item in general.EXPERIMENTS:
            with self.subTest(item.slug):
                self.assertEqual(experiment_issues(item), [])
                self.assertTrue(150 <= len(item.scene) <= 450)
                self.assertTrue(150 <= len(item.idea) <= 450)
                self.assertTrue(250 <= len(item.explanation) <= 700)

    def test_similarity(self):
        # Stokes' law is the limit of the empirical curve.
        slow = run("similarity", fluid=2, d=2, v=.01)
        self.close(slow.results["F"], 1000 * 3 * math.pi * 1.4 * .01 * .002, .02)
        fit = journal_fit("similarity", "v", (.01, .02, .04, .07, .11), fluid=2, d=10)
        self.close(fit.slope, -.955, .002)
        air, water = run("similarity", fluid=0, d=100, v=3).results, run("similarity", fluid=1, d=20, v=1).results
        self.close(air["Re"], water["Re"])
        self.close(air["F"] / water["F"], (1.8e-5**2 / 1.2) / (1e-3**2 / 1000))
        self.assertTrue(.4 < water["C"] < .5)

    def test_flow_does_not_enter_the_sphere(self):
        for v in (.01, .5, 3):
            r = run("similarity", fluid=1, d=100, v=v)
            self.assertGreater(min(float(np.hypot(line.x, line.y).min()) for line in r.lines[:14]), .97)

    def test_curved_track(self):
        self.close(1 / journal_fit("curved_track", "v", (5, 8, 11, 14, 17), a=50, b=30, place=0, at=0).slope, 18)
        self.close(1 / journal_fit("curved_track", "v", (5, 8, 11, 14, 17), a=50, b=30, place=90, at=0).slope, 2500 / 30)
        # Second derivatives of the drawn motion give the same accelerations.
        r = run("curved_track", a=50, b=30, place=30, at=1.5, v=8)
        t, body = r.time, r.bodies[0]
        vx, vy = np.gradient(body.x, t), np.gradient(body.y, t)
        ax, ay = np.gradient(vx, t), np.gradient(vy, t)
        speed = np.hypot(vx, vy)
        self.assertLess(np.abs((ax * vx + ay * vy) / speed - 1.5)[3:-3].max(), .03)
        self.assertLess(np.abs((vx * ay - vy * ax) / speed - r.curves[0].y)[3:-3].max(), .03)

    def test_potential_slopes(self):
        for kind, slope in ((4, -.25), (2, 0), (1, .5)):
            fit = journal_fit("potential_well", "E", (.2, .5, 1, 2, 3), kind=kind, k=1, m=.5)
            self.assertAlmostEqual(fit.slope, slope, 9)

    def test_potential_motion(self):
        """The period and the energy of the integrated motion agree with the exact ones."""
        for kind, energy in ((1, 1), (2, 1), (4, 1), (0, .5), (0, .9), (0, 1.1), (0, 3)):
            with self.subTest(kind=kind, energy=energy):
                r = run("potential_well", kind=kind, k=1, m=.2, E=energy)
                x, v = r.curves[0].y, r.curves[1].y
                total = .1 * v**2 + general.well(kind, 1, x)
                self.assertLess(np.abs(total - energy).max(), .003)
                i = np.nonzero((v[1:-1] > 0) & (v[2:] <= 0))[0] + 1
                maxima = r.time[i] + (r.time[1] - r.time[0]) * v[i] / (v[i] - v[i + 1])
                self.close((maxima[-1] - maxima[0]) / (len(maxima) - 1), r.results["T"], .002)
        self.assertIsNone(run("potential_well", kind=0, k=1, E=1).results["T"])
        # Small oscillations near the minimum: U'' = 8k.
        self.close(general.well_period(0, 1, .5, 1e-6), 2 * math.pi * math.sqrt(.5 / 8), 1e-5)

    def test_string_ball(self):
        fit = journal_fit("string_ball", "r2", (.8, .7, .6, .5, .4, .3), r1=.8, w1=2, M=0)
        self.close(fit.slope, 1.28)
        r = run("string_ball", r1=.8, r2=.4, w1=2, m=100, M=0)
        self.close(r.results["K2"], 4 * r.results["K1"])
        # The work of the string −∫F dr equals the growth of the kinetic energy.
        radius, w = np.hypot(r.bodies[0].x, r.bodies[0].y), r.curves[0].y
        force = .1 * (radius * w**2 - np.gradient(np.gradient(radius, r.time), r.time))
        work = -((force[1:] + force[:-1]) / 2 * np.diff(radius)).sum()
        self.close(1000 * work, r.results["K2"] - r.results["K1"], .002)
        self.close(run("string_ball", r1=.8, r2=.4, w1=2, m=100, M=5).results["L2"], 93)
        self.assertIsNone(run("string_ball", r1=.3, r2=.3, w1=1, m=50, M=10).results["w2"])

    def test_torsion_pendulum(self):
        fit = journal_fit("torsion_pendulum", "d", (8, 12, 16, 20, 25), m=200, R=4, kappa=50)
        self.close(fit.slope, .04)
        self.close(fit.intercept, 3.92)
        self.close(journal_fit("torsion_pendulum", "d", (8, 12, 25), m=200, R=8, kappa=50).intercept, 4.88)
        # Direct summation over the material of the discs and the rod.
        n = (np.arange(400) + .5) / 200 - 1
        x, y = np.meshgrid(n, n)
        inside = x**2 + y**2 < 1
        disc = (((.16 + .05 * x) ** 2 + (.05 * y) ** 2) * inside).sum() / inside.sum() * .3
        rod = .12 * ((.3 * n) ** 2).mean()
        self.close(general.torsion_inertia(.3, .16, .05), 2 * disc + rod, 1e-3)

    def test_gyroscope(self):
        fit = journal_fit("gyroscope", "w", (60, 80, 100, 140, 200), l=10, tilt=90, start=0)
        self.close(fit.slope, 2 * G * .1 / .01)
        # The regular precession satisfies the exact quadratic equation.
        for tilt in (60, 120):
            rate = run("gyroscope", w=60, l=15, tilt=tilt, start=0).results["Omega"]
            cross = .5 * .1**2 / 4 + .5 * .15**2
            self.close(cross * math.cos(math.radians(tilt)) * rate**2 + .5 * G * .15, .0025 * 60 * rate)
        # Released top: energy and the vertical angular momentum are conserved.
        for spin, tilt in ((60, 60), (60, 90), (200, 120)):
            for arm in (.05, .15):
                theta, rate, phi = general.released_top(spin, arm, math.radians(tilt), np.linspace(0, 6, 3001)).T
                cross, momentum = .00125 + .5 * arm**2, .0025 * spin
                turn = momentum * (np.cos(theta[0]) - np.cos(theta)) / (cross * np.sin(theta) ** 2)
                energy = cross / 2 * (rate**2 + (turn * np.sin(theta)) ** 2) + .5 * G * arm * np.cos(theta)
                self.assertLess(np.ptp(energy), 2e-4)
                self.assertLess(np.abs(np.gradient(phi, .002) - turn)[2:-2].max(), .05)
        fast = {start: run("gyroscope", w=200, l=10, tilt=90, start=start).results["Omega"] for start in (0, 1)}
        self.close(fast[0], fast[1], .01)

    def test_decay(self):
        self.close(-math.pi / journal_fit("decay", "N", (0, 4, 8, 12, 16, 20), m=250, k=100, r=.1).slope, 50, 1e-4)
        self.close(run("decay", m=250, k=100, r=.1).results["width"], .4, 1e-3)
        for r, m, k in ((.5, 250, 100), (1, 100, 10), (.05, 1000, 10)):
            item = run("decay", r=r, m=m, k=k, N=2)
            self.close(item.results["width"], r / (m / 1000), 2e-3)
            path = integrate(lambda s: np.array([s[1], -(k * s[0] + r * s[1]) / (m / 1000)]),
                             np.array([10.0, 0]), item.time)
            self.assertLess(np.abs(path[:, 0] - item.bodies[0].y).max(), 2e-3)
            if item.results["A"]:
                self.close(np.interp(2 * item.results["T"], item.time, path[:, 0]), item.results["A"], 1e-3)
        self.assertIsNone(run("decay", r=1, m=100, k=10, N=20).results["A"])

    def test_cantilever(self):
        fit = journal_fit("cantilever", "l", (30, 50, 70, 85, 100), material=0, F=5, b=20, h=5)
        second = .02 * .005**3 / 12
        self.close(5 / (3 * second * fit.slope * 1e-3 * 1e6), 200e9, 1e-9)
        # Integrate the bending equation y'' = F(l − x)/(EJ).
        x = np.linspace(0, .7, 7001)
        bend = 5 * (.7 - x) / (200e9 * second)
        slope = np.concatenate([[0], np.cumsum((bend[1:] + bend[:-1]) / 2 * np.diff(x))])
        sag = ((slope[1:] + slope[:-1]) / 2 * np.diff(x)).sum()
        r = run("cantilever", material=0, l=70, F=5, b=20, h=5)
        self.close(r.results["y"], 1000 * sag, 1e-6)
        self.close(-r.lines[5].y[-1, -1], r.results["y"])
        flat, edge = (run("cantilever", material=0, l=100, F=20, b=b, h=h).results["y"] for b, h in ((20, 10), (10, 20)))
        self.close(flat, 20)
        self.close(edge, 5)
        self.assertIsNone(run("cantilever", material=3, l=100, F=50, h=3).results["y"])

    def test_pipe(self):
        fit = journal_fit("pipe_flow", "R", (.5, 1, 1.5, 2, 2.5, 2.8), liquid=0, dp=200, L=.5)
        self.close(fit.slope, 4)
        r = run("pipe_flow", liquid=0, R=2, dp=200, L=.5)
        # Flow rate is the integral of the drawn profile over the cross-section.
        profile = r.curves[0]
        half = profile.x >= 0
        radius, v = profile.x[half] / 10, profile.y[half]
        rings = 2 * math.pi * radius * v
        self.close(((rings[1:] + rings[:-1]) / 2 * np.diff(radius)).sum(), r.results["Q"], 1e-3)
        self.close(r.results["Q"], 1000 * 1000 * math.pi * .002**4 * 200 / (8 * .001 * .5))
        # Turbulent flow satisfies the Darcy–Weisbach equation with Blasius' friction.
        speed, regime = general.pipe_speed(1000, .001, .003, 2000, .5)
        self.assertEqual(regime, 2)
        re = speed * .006 / 1e-6
        self.close(.3164 / re**.25 * .5 / .006 * 500 * speed**2, 2000)
        r = np.linspace(0, 1, 200001)
        self.close((2 * r * 60 / 49 * (1 - r) ** (1 / 7)).mean(), 1, 1e-3)
        self.assertIsNone(run("pipe_flow", liquid=0, R=3, dp=300, L=.5).results["Q"])

    def test_hoop(self):
        fit = journal_fit("hoop_bead", "w", (7.5, 8, 9, 10, 12, 16), R=20)
        self.close(fit.slope, G / .2)
        for w, start in ((5, 20), (9, 20), (16, 150)):
            r = run("hoop_bead", w=w, R=20, start=start)
            angle = math.degrees(math.atan2(abs(r.bodies[0].x[-1]), -r.bodies[0].y[-1]))
            self.assertLess(abs(angle - r.results["theta"]), .1)
        self.assertEqual(run("hoop_bead", w=5, R=20).results["theta"], 0)
        # At the marked angle the two moments are equal.
        r = run("hoop_bead", w=10, R=20)
        gravity, inertia = (np.interp(r.marker, c.x, c.y) for c in r.curves)
        self.close(gravity, inertia, 1e-3)


if __name__ == "__main__":
    unittest.main()

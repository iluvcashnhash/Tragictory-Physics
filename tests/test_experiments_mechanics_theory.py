"""Models of ``mechanics_theory`` agree with exact results, and the journals give the stated slopes."""
import math
import unittest

import numpy as np

from src.model.experiments import mechanics_theory as theory
from src.model.experiments.core import G, integrate
from src.model.lab_analysis import fit_line, transform

BY_SLUG = {item.slug: item for item in theory.EXPERIMENTS}


def run(slug, **values):
    return BY_SLUG[slug].run(**values)


def journal(slug, key, values, axes=None, **fixed):
    """Line through exact values recorded for several positions of one slider."""
    item = BY_SLUG[slug]
    (x, fx), (y, fy) = axes or item.axes
    rows = [item.defaults() | fixed | {key: v} | item.run(**fixed, **{key: v}).results for v in values]
    return fit_line([transform(fx, row[x]) for row in rows], [transform(fy, row[y]) for row in rows])


class MechanicsTheoryTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_least_action(self):
        places = (0, .5, 1, 1.5, 2)
        for n in (1, 2):
            line = journal("mechanics.least-action", "a", places, n=n)
            self.close(line.slope, math.pi**2 * n * n * .5 / 8)
            self.close(line.intercept, -.5 * G**2 * 8 / 24)
        w = 2 * math.pi / theory.SPRING_PERIOD
        for tau in (1, 1.5, 2):
            line = journal("mechanics.least-action", "a", places, system=1, tau=tau)
            self.assertAlmostEqual(line.slope, .5 / 4 * (math.pi**2 / tau - w * w * tau), places=9)

    def test_noether(self):
        path = "mechanics.noether"
        for b in (.5, 1):
            self.close(journal(path, "t", range(1, 9), b=b).slope, -b / (2 * math.pi), 1e-4)
        # Conserved quantities of each channel: energy, momentum, angular momentum.
        for field, kept in enumerate(("EPM", "EP", "EM", "E")):
            results = run(path, field=field).results
            for name, key in zip("EPM", ("dE", "dP", "dM")):
                (self.assertLess if name in kept else self.assertGreater)(abs(results[key]), 1e-3 if name in kept else .5)
        pumped = run(path, pump=.3).results
        self.assertGreater(abs(pumped["dE"]), 5)
        self.assertLess(abs(pumped["dI"]), 1e-3)

    def test_noether_force_is_the_gradient(self):
        """The accelerations of the path follow from the potential that enters the energy."""
        for field in range(4):
            t = np.linspace(0, 1, 2001)
            s = theory.tube_path(field, .5, 0, t, .3)
            r = s[1000, :3]
            for i in range(3):
                step = np.eye(3)[i] * 1e-5
                force = -(theory.tube_energy(field, .5, *(r + step))
                          - theory.tube_energy(field, .5, *(r - step))) / 2e-5
                a = (s[1001, 3 + i] - s[999, 3 + i]) / (t[1001] - t[999])
                self.assertAlmostEqual(a * theory.TUBE_MASS, force, places=4)

    def test_central_field(self):
        line = journal("mechanics.central-field", "n", (-1, 0, 1, 2, 3, 4), v=1.05)
        self.close(line.slope, 1, 2e-3)
        self.close(line.intercept, 2, 2e-3)
        for v in (.5, .8, 1.3):  # Bertrand's theorem
            self.close(theory.apsidal_angle(-1, v), 1)
            self.close(theory.apsidal_angle(2, v), .5)
        self.assertIsNone(run("mechanics.central-field", v=1).results["turn"])

    def test_central_orbit(self):
        """The drawn orbit keeps the ring and turns by the angle of the quadrature."""
        for n, v in ((1, 1.3), (4, .5), (0, .5), (-1, .5)):
            r = run("mechanics.central-field", n=n, v=v, t=20)
            x, y = r.bodies[1].x, r.bodies[1].y
            radius = np.hypot(x, y)
            self.close(radius.min(), r.results["rmin"], 2e-3)
            self.close(radius.max(), r.results["rmax"], 2e-3)
            angle = np.unwrap(np.arctan2(y, x)) / (2 * math.pi)
            # The next return to the starting distance.
            sign = 1 if v < 1 else -1
            back = next(i for i in range(5, len(x) - 1)
                        if sign * radius[i] >= sign * radius[i - 1] and sign * radius[i] >= sign * radius[i + 1])
            self.assertAlmostEqual(angle[back], r.results["turn"], delta=.02)

    def test_triatomic(self):
        line = journal("mechanics.small-oscillations", "M", (4, 6, 8, 12, 20, 40))
        self.close(.0328 * line.slope, 1600, 2e-3)
        base = run("mechanics.small-oscillations", M=12, m=16, k=1600)
        self.close(line.intercept, base.results["nu1"] ** 2)
        mass = np.array([16., 12, 16]) * theory.DALTON
        stiff = 1600 * np.array([[1., -1, 0], [-1, 2, -1], [0, -1, 1]])
        values = np.linalg.eigvalsh(stiff / np.sqrt(np.outer(mass, mass)))
        nu = np.sqrt(np.maximum(values, 0)) / (2 * math.pi) / 1e12
        self.assertLess(nu[0], 1e-3)
        self.close(nu[1], base.results["nu1"])
        self.close(nu[2], base.results["nu2"])
        x = np.array([c.y for c in base.curves])
        self.assertLess(np.ptp(mass @ x) / mass.sum(), 1e-9)
        t = base.time * 1e-15
        i = 400
        acceleration = (x[:, i + 1] - 2 * x[:, i] + x[:, i - 1]) / (t[1] - t[0]) ** 2
        self.assertTrue(np.allclose(acceleration * mass, -stiff @ x[:, i], rtol=1e-2, atol=50))

    def test_phase_drop(self):
        self.close(run("mechanics.poisson").results["G0"], math.pi * .4**2 * math.sqrt(G), 1e-4)
        for system in (0, 1):
            for gamma in (0, .2, .5):
                line = journal("mechanics.poisson", "t", (2, 4, 6, 8, 10), system=system, gamma=gamma)
                self.assertAlmostEqual(line.slope, -gamma, places=4)
        worst = run("mechanics.poisson", gamma=0, angle=110, r=.5, t=12).curves[0].y
        self.assertLess(np.ptp(worst) / worst[0], 1e-3)

    def test_canonical(self):
        for kind, slope, tolerance in ((1, 1, 1e-6), (2, 1, 1e-6), (3, .5, .02), (4, 2, 1e-6), (5, 1, 1e-6)):
            line = journal("mechanics.canonical", "s", (.2, .3, .4, .5, .6), map=kind, A=2)
            self.close(line.slope, slope, tolerance)
        self.close(run("mechanics.canonical", s=.5).results["old"], math.pi * .25, 1e-3)
        # Every frame shows the right image of the drop.
        r = run("mechanics.canonical", map=2)
        areas = [theory.polygon_area(line.x[:, :-1], line.y[:, :-1]) for line in r.lines if line.x.ndim == 2]
        self.assertEqual(len(areas), 2)
        for area in areas:
            self.assertLess(np.ptp(area), 1e-6)

    def test_adiabatic_invariant(self):
        line = journal("mechanics.hamilton-jacobi", "L1", (.25, .4, .6, 1, 1.5, 2))
        self.close(line.slope, 7.6, .02)
        self.assertLess(abs(line.intercept), .5)
        power = journal("mechanics.hamilton-jacobi", "L1", (.25, .4, .6, 1, 1.5, 2), (("L1", "ln x"), ("A1", "ln x")))
        self.close(power.slope, -.75, .01)
        self.close(run("mechanics.hamilton-jacobi", L1=1).results["dI"] + 1, 1, 1e-3)
        # An almost instant pull at the lowest point keeps p = m·l²·θ', so E/ω grows as l^(-3/2).
        fast = theory.slow_pendulum({"L0": 1, "L1": .25, "tau": .002, "a0": 4, "phase": 90})
        self.close(fast.results["dI"], 700, .02)
        quick = {q: run("mechanics.hamilton-jacobi", L1=.25, tau=1, phase=q).results["dI"] for q in (0, 90)}
        self.close(quick[90], 44, .02)
        self.close(quick[0], -23, .03)

    def test_seismic_waves(self):
        for medium, slope in ((0, .1268), (1, .0955), (2, .2636)):
            line = journal("mechanics.continuum", "x", (20, 60, 100, 150, 200), medium=medium)
            self.close(line.slope, slope, 1e-3)
            self.assertLess(abs(line.intercept), 1e-9)
        r = run("mechanics.continuum", x=100)
        self.close(100 / r.results["tp"], math.sqrt(90e9 / 2700) / 1000)
        for curve, key in zip(r.curves, ("tp", "ts")):
            self.assertAlmostEqual(r.time[curve.y.argmax()], r.results[key], delta=.3)
        water = run("mechanics.continuum", medium=3)
        self.assertIsNone(water.results["ts"])
        self.assertEqual(np.abs(water.curves[1].y).max(), 0)

    def test_piston(self):
        for t in (300, 450):
            line = journal("thermal.potentials", "V", (5, 10, 20, 30, 40, 50), T=t)
            self.close(line.slope, -8.314 * t / 1000)
        for t, p, v in ((300, 100, 10), (450, 70, 4), (250, 250, 60)):
            r = run("thermal.potentials", T=t, p0=p, V=v)
            best = 8.314 * t / p
            self.close(r.bodies[0].x[-1], best, 5e-3)
            green = r.curves[1]
            self.assertAlmostEqual(green.x[green.y.argmin()], best, delta=.3)
            grid = np.interp(r.bodies[0].x, green.x, green.y)
            self.assertLess(np.diff(grid).max(), 1e-4)  # the potential never grows
        # The change of F is minus the work of the gas.
        v = np.linspace(10, 30, 20001)
        work = ((8.314 * 300 / v)[1:] + (8.314 * 300 / v)[:-1]).sum() / 2 * (v[1] - v[0]) / 1000
        self.close(run("thermal.potentials", V=30).results["dF"], -work)

    def test_vapour(self):
        water = journal("thermal.phase-equilibrium", "t", (10, 25, 40, 55, 70, 85, 100))
        self.assertAlmostEqual(-water.slope * theory.R / 1000, 43.1, delta=.2)
        acetone = journal("thermal.phase-equilibrium", "t", (10, 25, 40, 55, 70, 85, 100), liquid=3, V=1)
        self.assertAlmostEqual(-acetone.slope * theory.R / 1000, 31, delta=.2)
        # The table of the lesson, kPa.
        for t, p in ((20, 2.34), (50, 12.4), (80, 47.4), (100, 101.3)):
            self.close(run("thermal.phase-equilibrium", t=t).results["p"], p, .01)
        pressures = {round(run("thermal.phase-equilibrium", V=v).results["p"], 9) for v in (1, 5, 10)}
        self.assertEqual(len(pressures), 1)
        dry = run("thermal.phase-equilibrium", t=100, V=20).results
        self.assertEqual(dry["left"], 0)
        self.close(dry["p"] * 20, 10 / 18.02 * 8.314 * 373.15)

    def test_pendulum_period_grows(self):
        """Outer points of the drop lag behind, inner ones run ahead."""
        path = integrate(lambda s: np.array([s[1], -G * np.sin(s[0])]), np.array([[.3, 1.5], [0, 0]]),
                         np.linspace(0, 2.0, 400))
        self.assertGreater(path[-1, 0, 0] / .3, path[-1, 0, 1] / 1.5)


if __name__ == "__main__":
    unittest.main()

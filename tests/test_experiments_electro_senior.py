"""Senior electromagnetism models agree with circuit equations, exact solutions and energy balance."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import electro_senior as es
from src.model.experiments.core import integrate

BY_SLUG = {item.slug: item for item in es.EXPERIMENTS}


def run(name, **values):
    return BY_SLUG[f"electro.{name}"].run(**values)


class ElectroSeniorTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-12),
                        f"{value} != {expected}")

    def test_every_corner(self):
        for item in es.EXPERIMENTS:
            self.assertEqual(experiment_issues(item, 5), [], item.slug)

    def test_capacitor(self):
        r = run("capacitors", S=200, d=2, eps=1, U0=100, linked=1).results
        self.close(r["C"], 8.8541878128 * 0.02 / 0.002)
        for linked in (0, 1):
            a = run("capacitors", d=2, linked=linked).results
            b = run("capacitors", d=6, linked=linked).results
            # Work of the constant force between the plates and of the source changes the energy.
            constant = "U" if linked else "q"
            self.close(a[constant], b[constant])
            self.close(b["W"] / a["W"], 1 / 3 if linked else 3)
            self.close(b["W"], b["q"] * b["U"] / 2)
            volume = 0.02 * 0.006
            self.close(b["W"] * 1e-9, es.EPSILON_0 * (b["E"] * 1e3) ** 2 / 2 * volume)
        self.close(run("capacitors", linked=0, eps=7).results["U"], 100 / 7)

    def test_source(self):
        a, b = (run("emf", emf=9, r=1.5, R=x).results for x in (2, 7))
        self.close((a["U"] - b["U"]) / (b["I"] - a["I"]), 1.5)
        self.close(a["U"] + 1.5 * a["I"], 9)
        best = max(np.arange(0, 20.5, .5), key=lambda x: run("emf", emf=9, r=1.5, R=x).results["P"])
        self.close(best, 1.5)
        self.close(run("emf", emf=9, r=1.5, R=1.5).results["P"], 81 / 6)
        self.close(run("emf", emf=9, r=1.5, R=0).results["I"], 6)

    def test_diode(self):
        for source in (-5, -.3, 0, .4, 5):
            for kind in (0, 1):
                r = run("semiconductors", source=source, R=700, kind=kind).results
                self.assertLess(abs(r["U"] + .7 * r["I"] - source), 1e-6)
        a, b = (run("semiconductors", source=x, R=1000, temp=20).results for x in (1, 5))
        slope = (math.log(b["I"]) - math.log(a["I"])) / (b["U"] - a["U"])
        self.close(slope, 11604.518 / 293.15, 1e-4)
        self.assertLess(run("semiconductors", temp=60).results["U"], run("semiconductors").results["U"])
        self.assertLess(run("semiconductors", temp=60, source=-3).results["I"],
                        run("semiconductors", source=-3).results["I"])

    def test_charge_against_numerical_motion(self):
        for values in (dict(v=20, B=.4, angle=50, E=300), dict(v=10, B=.5, angle=90, E=0, kind=2)):
            full = BY_SLUG["electro.charged-motion"].defaults() | values
            top, side = run("charged-motion", **full, ), run("charged-motion", **full | {"side": 1})
            mass, number = es.NUCLEI[int(full["kind"])]
            k = number * es.CHARGE / (mass * es.DALTON)
            e, b, angle = full["E"] * 1e3, full["B"], math.radians(full["angle"])
            start = np.array([0, 0, 0, full["v"] * 1e5 * math.sin(angle), 0, full["v"] * 1e5 * math.cos(angle)])
            path = 100 * integrate(lambda s: np.array([s[3], s[4], s[5], k * s[4] * b, k * (e - s[3] * b), 0]),
                                   start, top.time * 1e-9)
            size = np.abs(path[:, :3]).max()
            for column, found in ((0, top.bodies[0].x), (1, top.bodies[0].y), (2, side.bodies[0].x)):
                self.assertLess(np.abs(path[:, column] - found).max(), 1e-5 * size)
        # Velocity selector: v = E/B passes straight.
        self.close(run("charged-motion", v=10, B=.5, E=500).results["R"], 0)
        self.close(run("charged-motion", v=10).results["T"], run("charged-motion", v=40).results["T"])
        self.close(run("charged-motion", v=10, B=.5).results["R"], 2.0879, 1e-3)

    def test_coil(self):
        item = run("self-induction", emf=12, R=10, L=2, R2=90)
        t, i = item.time / 1000, item.curves[0].y / 100 * 1.2
        opening = int(np.argmax(i))
        self.close(t[opening], 1)
        on, off = slice(0, opening + 1), slice(opening, None)
        rate = np.gradient(i[on], t[on])
        self.assertLess(np.abs(2 * rate + 10 * i[on] - 12)[2:-2].max(), .01)
        # All the field energy turns into heat in R and R2.
        heat = np.trapezoid(100 * i[off] ** 2, t[off])
        self.close(heat, item.results["W"], 2e-3)
        self.close(np.interp(.2, t[on], i[on]), 1.2 * (1 - math.exp(-1)), 1e-4)
        self.close(item.results["Umax"], 90 * i[opening])

    def test_oscillating_circuit(self):
        for r in (0, 20, 200, 390):  # 200 Ω is the critical resistance for 10 mH and 1 μF
            item = run("lc-circuit", L=10, C=1, R=r, U0=20)
            t = item.time / 1000
            path = integrate(lambda s: np.array([s[1], -1e8 * s[0] - r / .01 * s[1]]), np.array([1., 0]), t)
            self.assertLess(np.abs(path[:, 0] - item.curves[0].y / 100).max(), 2e-4)
            self.assertLess(np.abs(path[:, 1] / 1e4 - item.curves[1].y / 100).max(), 2e-4)
            self.assertEqual(item.results["T"] is None, r >= 200)
        self.close(run("lc-circuit", L=10, C=1, R=0).results["T"], 2 * math.pi * 1e-1)
        self.close(run("lc-circuit", L=10, C=1, R=0, U0=20).results["Im"], 200, 1e-4)
        q, _ = es.discharge(100., 1e4, np.linspace(0, 1e-2, 5))
        near, _ = es.discharge(1e4 * (1 + 1e-7), 1e4, np.linspace(0, 1e-3, 50))
        exact, _ = es.discharge(1e4 * (1 + 1e-4), 1e4, np.linspace(0, 1e-3, 50))
        self.assertLess(np.abs(near - exact).max(), 1e-3)
        self.assertTrue(np.isfinite(q).all())

    def test_alternating_current(self):
        r = run("ac", f=120, R=30, L=200, C=20, U=25).results
        w = 2 * math.pi * 120
        z = 30 + 1j * w * .2 + 1 / (1j * w * 20e-6)
        self.close(r["I"], 25 / abs(z))
        self.close(r["phi"], math.degrees(np.angle(z)))
        self.close(r["UR"] ** 2 + (r["UL"] - r["UC"]) ** 2, 625)
        self.close(r["P"], 25 * r["I"] * math.cos(math.radians(r["phi"])))
        item = run("ac", f=120, R=30, L=200, C=20, U=25)
        t, i = item.time / 1000, r["I"] * math.sqrt(2) * np.sin(w * item.time / 1000)
        u = item.bodies[0].y
        self.close(np.trapezoid(u * i, t) / t[-1], r["P"], 1e-4)

    def test_wave(self):
        r = run("maxwell", f=300, eps=4, E0=30).results
        self.close(r["wave"], es.LIGHT / 2 / 3e8)
        self.close(r["B0"] * 1e-9 * es.LIGHT / 2, 30)
        vacuum = run("maxwell", f=300, eps=1, E0=30).results
        self.close(vacuum["S"] / 1000, 30**2 / 2 / 376.730, 1e-5)
        self.close(r["S"] / vacuum["S"], 2)


if __name__ == "__main__":
    unittest.main()

"""Models agree with analytical results and survive every corner of the controls."""
import math
import unittest

import numpy as np

from src.model.answers import parse_number
from src.model.content import CONTENT_REGISTRY
from src.model.experiment_check import experiment_issues
from src.model.experiments import EXPERIMENTS
from src.model.experiments import university as uni
from src.model.experiments.core import G, integrate
from src.model.lab_analysis import (
    fit_line, format_measured, format_number, mean_and_error, transform, with_unit,
)

BY_FUNCTION = {item.model.__name__: item for item in EXPERIMENTS.values()}


def results(name, **values):
    return BY_FUNCTION[name].run(**values).results


class ModelTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_cart_and_atwood(self):
        r = results("inclined_cart", angle=20, v0=1, t=2)
        a = G * math.sin(math.radians(20))
        self.close(r["v"] ** 2 - 1, 2 * a * r["s"])
        r = results("atwood", m1=2, m2=1, h=1.5)
        self.close(2 * 1.5 / r["t"] ** 2, G / 3)
        self.assertIsNone(results("atwood", m1=1, m2=1)["t"])

    def test_collision_conserves_momentum_and_accounts_for_energy(self):
        for e in (0, .3, 1):
            r = results("collision", m1=2, m2=3, v1=4, v2=-1, e=e)
            self.close(2 * r["u1"] + 3 * r["u2"], 5)
            self.close(r["u2"] - r["u1"], 5 * e)
            before, after = 17.5, r["u1"] ** 2 + 1.5 * r["u2"] ** 2
            self.close(before - after, r["loss"])
        self.assertIsNone(results("collision", v1=1, v2=1)["u1"])

    def test_venturi(self):
        r = results("venturi", d=5, ratio=.5, q=1)
        self.close(r["v2"] / r["v1"], 4)
        self.close(r["dp"], .5 * (r["v2"] ** 2 - r["v1"] ** 2))

    def test_driven_oscillator_satisfies_equation(self):
        run = BY_FUNCTION["driven_oscillator"].run(m=.5, k=50, beta=.3, w=8, f=1)
        x, t = run.curves[0].y, run.time
        h = t[1] - t[0]
        left = np.gradient(np.gradient(x, h), h) + .6 * np.gradient(x, h) + 100 * x
        self.assertLess(np.abs(left - 2 * np.cos(8 * t))[5:-5].max(), .02)
        self.close(run.results["a"] / 100, x[-600:].max(), .02)
        self.assertLess(abs(x[0]), 1e-12)

    def test_drag(self):
        ideal = results("projectile_with_drag", b=0, c=0, v0=30, angle=45)
        self.close(ideal["range"], 900 / G, 1e-5)
        self.close(ideal["vf"], 30, 1e-5)
        # Linear drag has the exact solution x = (m·vx/b)(1 − exp(−b·t/m)).
        r = results("projectile_with_drag", m=.4, b=.2, c=0, v0=30, angle=45)
        k, v = .5, 30 / math.sqrt(2)
        self.close(r["range"], v / k * (1 - math.exp(-k * r["t"])), 1e-4)
        self.close((v + G / k) / k * (1 - math.exp(-k * r["t"])), G * r["t"] / k, 1e-4)
        self.assertLess(results("projectile_with_drag", c=.05)["range"], ideal["range"])

    def test_rocket(self):
        r = results("rocket", dry=10, fuel=90, u=3000, rate=.6, g=0)
        self.close(r["v"], 3000 * math.log(10))
        run = BY_FUNCTION["rocket"].run(dry=10, fuel=90, u=3000, rate=.6, g=9.8)
        self.close(run.bodies[0].y[-1] * 1000, np.trapezoid(run.curves[0].y, run.time), 1e-3)
        self.assertIsNone(results("rocket", dry=50, rate=.1, u=1000, g=9.8)["v"])

    def test_kepler(self):
        for e in (0, .5, .9):
            run = BY_FUNCTION["kepler_orbit"].run(a=2, e=e, mass=1)
            r = run.results
            self.close(r["T"] ** 2, 8)
            self.close(r["rmin"], 2 * (1 - e), 1e-9)
            self.close(r["vmax"] * r["rmin"], r["vmin"] * r["rmax"], 1e-4)
            x, y = run.bodies[1].x, run.bodies[1].y
            areas = x[:-1] * y[1:] - x[1:] * y[:-1]
            self.assertLess(np.ptp(areas) / areas.mean(), .02)
        self.close(results("kepler_orbit", a=1, e=0, mass=1)["vmax"], 29.785, 1e-3)

    def test_rolling(self):
        r = results("rolling", shape=.4, angle=30, length=2)
        self.close((1 + .4) * r["v"] ** 2 / 2, G * 2 * .5)

    def test_foucault(self):
        run = BY_FUNCTION["foucault"].run(latitude=30, period=120, t=60, l=5)
        self.close(run.results["turn"], 90)
        self.close(results("foucault", latitude=0)["turn"], 0)
        spin, w2 = math.pi / 120, G / 5
        derivative = lambda s: np.array([s[2], s[3], -w2 * s[0] + 2 * spin * s[3],
                                         -w2 * s[1] - 2 * spin * s[2]])
        path = integrate(derivative, np.array([1., 0, 0, 0]), run.time)
        self.assertLess(np.abs(path[:, 0] - run.bodies[0].x).max(), 1e-5)
        self.assertLess(np.abs(path[:, 1] - run.bodies[0].y).max(), 1e-5)

    def test_modes(self):
        r = results("coupled_oscillators", m=1, k=20, link=2)
        self.close(r["beat"], r["T1"] * r["T2"] / (r["T1"] - r["T2"]))
        run = BY_FUNCTION["coupled_oscillators"].run(m=1, k=20, link=2, x1=6, x2=0)
        path = integrate(lambda s: np.array([s[2], s[3], -22 * s[0] + 2 * s[1], -22 * s[1] + 2 * s[0]]),
                         np.array([6., 0, 0, 0]), run.time)
        self.assertLess(np.abs(path[:, 0] - run.curves[0].y).max(), 1e-3)

    def test_string(self):
        r = results("standing_wave", n=3, length=.5, force=100, mu=1)
        self.close(r["f"] * r["wave"], math.sqrt(100 / .001))

    def test_double_pendulum(self):
        system = (1.3, .7, 1, .8)
        s = uni.double_pendulum_path(system, (2., 1.5, 0, 0), .004, 5000)
        energy = uni.double_pendulum_energy(s.T, *system)
        self.assertLess(np.ptp(energy), 1e-3 * abs(energy).max())
        # The equations follow from the Lagrangian: compare with a numerical derivative of it.
        def lagrangian(q):
            a1, a2, w1, w2 = q
            m1, m2, l1, l2 = system
            kinetic = ((m1 + m2) * (l1 * w1)**2 / 2 + m2 * (l2 * w2)**2 / 2
                       + m2 * l1 * l2 * w1 * w2 * math.cos(a1 - a2))
            return kinetic + (m1 + m2) * G * l1 * math.cos(a1) + m2 * G * l2 * math.cos(a2)
        def gradient(q, i, h=1e-4):
            step = np.eye(4)[i] * h
            return (lagrangian(q + step) - lagrangian(q - step)) / (2 * h)
        q = np.array([1.1, .4, .9, -1.2])
        rate, h = np.array(uni.double_pendulum_derivative(*system)(*q)), 1e-4
        for i in (0, 1):
            momentum_rate = (gradient(q + h * rate, i + 2) - gradient(q - h * rate, i + 2)) / (2 * h)
            self.assertAlmostEqual(momentum_rate, gradient(q, i), places=4)

    def test_phase_portrait(self):
        small = results("phase_portrait", angle=1, rate=0, l=1)
        self.close(small["period"], 2 * math.pi / math.sqrt(G), 1e-4)
        self.close(uni.elliptic_k(math.sin(math.pi / 4)), 1.8540746773013719, 1e-12)
        self.assertIsNone(results("phase_portrait", angle=0, rate=2)["period"])
        self.assertIsNone(results("phase_portrait", angle=0, rate=0)["period"])
        for rate, turns in ((0, 0), (2.5, 2 * math.pi)):
            run = BY_FUNCTION["phase_portrait"].run(angle=60, rate=rate, l=1)
            theta = np.interp(run.results["period"], run.time, run.curves[0].y)
            self.assertAlmostEqual(theta, math.radians(60) + turns, places=4)


class ClassicTest(unittest.TestCase):
    """Experiments of the first lessons."""
    close = ModelTest.close

    def test_forces(self):
        self.close(results("hooke", k=100, F=5)["x"], .05)
        self.assertGreater(results("hooke", k=100, F=30)["x"], .3)
        self.close(results("friction", mu=.4, m=10, F=45)["f"], 45)
        self.close(results("friction", mu=.4, m=10, F=100)["a"], 10 - .4 * G)
        self.close(results("incline", angle=30, m=2, mu=0)["a"], G / 2)
        self.close(results("incline", angle=10, m=2, mu=.5)["a"], 0)

    def test_liquids(self):
        self.close(results("liquid_pressure", rho=1000., h=10)["p"], 98.1)
        floating = results("buoyancy", body=900, V=10, rho=1000.)
        self.close(floating["F"], floating["P"])
        self.close(floating["share"], 90)
        self.close(results("buoyancy", body=2700, V=10, rho=1000.)["F"], 98.1)

    def test_throw(self):
        self.close(results("throw", v0=25, angle=45)["L"], 625 / G)
        self.close(results("throw", angle=30)["L"], results("throw", angle=60)["L"])

    def test_satellite(self):
        r = uni.math.sqrt(398600.4 / 6771)
        run = BY_FUNCTION["satellite"].run(h=400, v=r)
        self.close(run.results["T"], 2 * math.pi * 6771 / r / 60, 1e-4)
        self.close(run.results["far"], 400, 1e-3)
        ellipse = results("satellite", h=400, v=9)
        a = 1 / (2 / 6771 - 81 / 398600.4)
        self.close(ellipse["T"], 2 * math.pi * math.sqrt(a**3 / 398600.4) / 60, 1e-3)
        self.close(ellipse["far"], 2 * a - 6771 - 6371, 1e-3)
        self.assertIsNone(results("satellite", h=400, v=11)["T"])
        self.assertIsNone(results("satellite", h=400, v=5)["T"])

    def test_oscillations_and_waves(self):
        self.close(results("spring_pendulum", m=.4, k=40, beta=0)["w"], 10)
        self.close(results("thread_pendulum", L=1, angle=90)["T"], 2 * math.pi / math.sqrt(G) * 1.18034, 1e-4)
        self.close(results("travelling_wave", v=4, nu=2)["wave"], 2)


class CatalogueTest(unittest.TestCase):
    def test_every_experiment_is_sound(self):
        lessons = {lesson["slug"] for lesson in CONTENT_REGISTRY}
        for slug, item in EXPERIMENTS.items():
            with self.subTest(slug=slug):
                self.assertIn(slug, lessons)
                # Shared CI runners are slower than a reader's computer.
                self.assertEqual(experiment_issues(item, limit=5), [])


class AnalysisTest(unittest.TestCase):
    def test_fit(self):
        fit = fit_line([1, 2, 3], [3, 5, 7])
        self.assertAlmostEqual(fit.slope, 2)
        self.assertAlmostEqual(fit.intercept, 1)
        self.assertAlmostEqual(fit.slope_error, 0)
        noisy = fit_line([0, 1, 2, 3], [0, 1, 1, 3])
        self.assertAlmostEqual(noisy.slope_error, math.sqrt(.7 / 10 * 1), places=6)
        self.assertIsNone(fit_line([1, 2], [1, 2]).slope_error)

    def test_impossible_fits_explain_themselves(self):
        for x, message in (([], "две точки"), ([1], "две точки"), ([.1, .1, .1], "одинаковы")):
            with self.assertRaisesRegex(ValueError, message):
                fit_line(x, x)

    def test_transform_outside_domain(self):
        self.assertIsNone(transform("ln x", 0))
        self.assertIsNone(transform("1/x", 0))
        self.assertIsNone(transform("√x", -1))
        self.assertAlmostEqual(transform("sin x°", 30), .5)

    def test_formatting_round_trip(self):
        self.assertEqual(format_number(12344), "12\u00a0340")
        for value in (0, 1.5, -.00012345, 9999.9, -12344, 123456789, 6.67e-11):
            self.assertTrue(math.isclose(parse_number(format_number(value)), value, rel_tol=1e-3))
        self.assertEqual(with_unit(5, "м"), "5 м")
        self.assertEqual(with_unit(5, "10⁶ м/с"), "5·10⁶ м/с")
        self.assertEqual(with_unit(5, "1/с"), "5 с⁻¹")
        self.assertEqual(with_unit(5, "1/с²"), "5 с⁻²")
        self.assertEqual(with_unit(None, "м"), "—")
        self.assertEqual(format_measured(9.8123, .0312), "9,812 ± 0,031")
        self.assertEqual(mean_and_error([2]), (2, None))
        self.assertAlmostEqual(mean_and_error([1, 3])[1], 1)

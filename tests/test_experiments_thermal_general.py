"""Thermodynamic models agree with conservation laws, statistics and analytic limits."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import thermal_general as thermal

BY_SLUG = {item.slug.split(".")[1]: item for item in thermal.EXPERIMENTS}
R = 8.314


def loop_area(x, y):
    """Area inside a clockwise closed curve."""
    return -float(np.sum((np.roll(x, -1) + x) * (np.roll(y, -1) - y)) / 2)


class ThermalGeneralTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9), f"{value} != {expected}")

    def test_every_experiment_is_ready(self):
        for item in thermal.EXPERIMENTS:
            self.assertEqual(experiment_issues(item, limit=2), [], item.slug)

    def test_gas_processes(self):
        for kind in range(4):
            for i in (3, 5):
                for ratio in (.5, 1, 3):
                    run = BY_SLUG["first-law"].run(kind=kind, i=i, T=300, ratio=ratio)
                    r, body = run.results, run.bodies[0]
                    self.close(r["Q"], r["dU"] + r["A"])
                    self.close(r["dU"], i / 2 * R * r["dT"])
                    # Work is the area under the drawn graph: kPa · l = J.
                    self.close(np.trapezoid(body.y, body.x), r["A"], 1e-3)
                    self.close(body.x[-1] * body.y[-1], R * r["T2"])
        r = BY_SLUG["first-law"].run(kind=0, i=3, ratio=2).results
        self.close(r["Q"] / r["dT"], 2.5 * R)
        r = BY_SLUG["first-law"].run(kind=3, i=5, ratio=3).results
        self.close(r["T2"], 300 * 3**-.4)
        self.close(r["Q"], 0)

    def test_expansion_statistics(self):
        product = []
        for trial in range(1, 7):
            for n in (50, 400):
                run = BY_SLUG["second-law"].run(N=n, trial=trial)
                product.append(run.results["delta"] / 100 * 2 * math.sqrt(n))
                self.assertLess(abs(run.results["share"] - 50), 3)
                x = run.clouds[0].x
                self.assertTrue((x[run.time < 0] <= 10).all() and x.min() >= 0 and x.max() <= 20)
                self.assertEqual(run.curves[1].y[0], 0)
                self.assertLess(run.curves[1].y.max(), math.log(2))
        # Binomial fluctuations: δ = 1/(2√N).
        self.close(np.mean(product), 1, .05)
        first, again = (BY_SLUG["second-law"].run(N=30).clouds[0].x for _ in range(2))
        self.assertTrue((first == again).all())

    def test_capillary_balances_weight(self):
        for index, (tension, density, angle) in enumerate(thermal.CAPILLARY_LIQUIDS):
            h = BY_SLUG["surface-tension"].run(liquid=index, d=.4, g=9.81).results["h"] / 1000
            weight = density * 9.81 * math.pi * .0002**2 * h
            self.close(weight, 2 * math.pi * .0002 * tension * math.cos(math.radians(angle)))
        self.close(BY_SLUG["surface-tension"].run(liquid=0, d=1, g=9.81).results["h"], 29.7, .01)

    def test_maxwell(self):
        run = BY_SLUG["maxwell-distribution"].run(M=28.01, T=300, v=600)
        r, curve = run.results, run.curves[0]
        self.close(r["rms"] ** 2, 3 * R * 300 / .02801)
        v, f = curve.x, curve.y / 1000
        self.close(np.trapezoid(f, v), 1, 1e-3)
        self.close(np.trapezoid(f * v, v), r["mean"], 2e-3)
        fast = v >= 600
        self.close(100 * np.trapezoid(f[fast], v[fast]), r["share"], .02)
        self.close(np.trapezoid(run.curves[1].y, run.curves[1].x), 1000, .02)
        self.close(BY_SLUG["maxwell-distribution"].run(v=0).results["share"], 100)

    def test_cycles(self):
        carnot = BY_SLUG["carnot"].run(kind=0, T1=800, T2=300, r=3)
        self.close(carnot.results["eta"], 62.5)
        self.close(carnot.results["A"], R * 500 * math.log(3))
        otto = BY_SLUG["carnot"].run(kind=1, T1=1500, T2=300, r=8)
        self.close(otto.results["eta"], 100 * (1 - 8**-.4))
        self.assertLess(otto.results["eta"], otto.results["limit"])
        for run in (carnot, otto):
            point, graph = run.bodies[0], run.curves[0]
            # The same work is enclosed on the T–S and on the p–V diagrams.
            self.close(loop_area(point.x, point.y), run.results["A"], 2e-3)
            self.close(loop_area(graph.x, graph.y), run.results["A"], 5e-3)
        self.assertIsNone(BY_SLUG["carnot"].run(kind=1, T1=500, T2=400, r=8).results["eta"])

    def test_diffusion(self):
        def width(**values):
            return BY_SLUG["transport"].run(**values).results["sigma"]
        base = dict(gas=.22, T=293, p=100)
        slope = (width(t=200, **base) ** 2 - width(t=100, **base) ** 2) / 200
        self.close(slope, .22 * (293 / 273.15) ** 1.75)
        run = BY_SLUG["transport"].run(t=100, **base)
        self.close(run.clouds[0].x[-1].std(), run.results["sigma"], .06)
        areas = [np.trapezoid(curve.y, curve.x) for curve in run.curves]
        self.close(areas[0], areas[2], 1e-4)
        self.close(np.trapezoid(run.curves[2].y * run.curves[2].x**2, run.curves[2].x) / areas[2],
                   run.results["sigma"] ** 2, 1e-3)


if __name__ == "__main__":
    unittest.main()

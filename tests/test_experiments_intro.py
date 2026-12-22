"""Introductory experiments agree with exact limits, sums and statistics."""
import math
import unittest

import numpy as np

from src.model.experiments import intro
from src.model.experiments.core import G
from src.model.lab_analysis import fit_line

WORKS = {item.slug: item for item in intro.EXPERIMENTS}


def results(slug, **values):
    return WORKS[slug].run(**values).results


class IntroExperimentsTest(unittest.TestCase):
    def test_reading_is_whole_divisions_and_error_bound_holds(self):
        exact = 2 * math.pi * math.sqrt(0.7 / G)
        for division in (1, 0.5, 0.2, 0.1):
            for count in (1, 7, 30):
                for attempt in range(1, 11):
                    r = results("intro.quantities", L=0.7, c=division, n=count, attempt=attempt)
                    self.assertAlmostEqual(r["t"] / division, round(r["t"] / division), 9)
                    self.assertLessEqual(abs(r["T"] - exact), r["dT"] + 1e-12)
                    self.assertAlmostEqual(r["dT"] * count, division / 2 + 0.2, 12)

    def test_slope_of_time_against_number_is_the_period(self):
        counts = np.arange(1, 31)
        times = [results("intro.quantities", n=n, c=0.1)["t"] for n in counts]
        self.assertAlmostEqual(fit_line(counts, times).slope, 2 * math.pi * math.sqrt(0.5 / G), 2)

    def test_hand_stops_on_the_reading(self):
        for n in (1, 13, 30):
            run = WORKS["intro.quantities"].run(n=n, c=0.1)
            hand = run.lines[-1]
            angle = math.atan2(hand.x[-1, 1] - hand.x[-1, 0], hand.y[-1, 1] - hand.y[-1, 0])
            self.assertAlmostEqual(math.cos(angle), math.cos(2 * math.pi * run.results["t"] / 10), 9)

    def test_secant_of_parabola_is_linear_in_the_step(self):
        for t0 in (1, 2.3, 3):
            for step in (-1, -0.05, 0.05, 1):
                self.assertAlmostEqual(results("intro.vectors-calculus", kind=0, t0=t0, dt=step)["v"],
                                       2 * t0 + step, 9)
                self.assertAlmostEqual(results("intro.vectors-calculus", kind=1, t0=t0, dt=step)["v"],
                                       8 - 2 * t0 - step, 9)
        self.assertIsNone(results("intro.vectors-calculus", dt=0)["v"])

    def test_symmetric_secants_approach_the_drawn_tangent(self):
        for t0 in (1, 1.7, 3):
            run = WORKS["intro.vectors-calculus"].run(kind=2, t0=t0)
            ahead = results("intro.vectors-calculus", kind=2, t0=t0, dt=0.05)["v"]
            behind = results("intro.vectors-calculus", kind=2, t0=t0, dt=-0.05)["v"]
            self.assertAlmostEqual((ahead + behind) / 2, run.curves[1].y[0], 1)

    def test_histogram_statistics(self):
        run = WORKS["intro.data-analysis"].run(N=400, sigma=0.1, seed=3)
        values = run.clouds[0].x[0]
        mean = math.fsum(values) / 400
        s = math.sqrt(math.fsum((values - mean) ** 2) / 399)
        self.assertAlmostEqual(run.results["mean"], mean, 12)
        self.assertAlmostEqual(run.results["s"], s, 12)
        self.assertAlmostEqual(run.results["sm"], s / 20, 12)
        self.assertAlmostEqual(run.curves[1].y[-1], mean + s / 20, 9)
        self.assertEqual(run.lines[1].y[-1, 1:-1:2].sum(), 400)
        # The Gaussian encloses the same area as the finished histogram.
        gauss = run.lines[2]
        self.assertAlmostEqual(np.trapezoid(gauss.y, gauss.x) / (400 * 0.05), 1, 4)
        # Every dot rests inside its column.
        self.assertLessEqual(run.clouds[0].y[-1].max(), run.lines[1].y[-1].max())

    def test_error_of_mean_describes_scatter_of_series(self):
        series = [results("intro.data-analysis", N=100, sigma=0.1, seed=k) for k in range(1, 31)]
        self.assertAlmostEqual(np.std([r["mean"] for r in series]) / 0.01, 1, delta=0.35)
        self.assertAlmostEqual(np.mean([r["inside"] for r in series]), 68.3, delta=1.5)
        shifted = results("intro.data-analysis", N=1000, shift=0.1)
        self.assertAlmostEqual(shifted["mean"], 2.1, 1)
        self.assertGreater(shifted["mean"] - 2, 10 * shifted["sm"])

    def test_fourier_coefficients_match_projection(self):
        phase = (np.arange(200000) + 0.5) * 2 * np.pi / 200000
        for kind in (0, 1, 2):
            values = intro.signal(kind, phase)
            self.assertAlmostEqual(np.mean(values**2), intro.MEAN_SQUARES[kind], 6)
            for n, b in enumerate(intro.coefficients(kind, 6), 1):
                self.assertAlmostEqual(2 * np.mean(values * np.sin(n * phase)), b, 5)

    def test_fourier_deviation_and_gibbs(self):
        phase = (np.arange(100000) + 0.5) * 2 * np.pi / 100000
        for kind in (0, 1, 2):
            b = intro.coefficients(kind, 9)
            partial = sum(c * np.sin(n * phase) for n, c in enumerate(b, 1))
            direct = math.sqrt(np.mean((partial - intro.signal(kind, phase)) ** 2))
            self.assertAlmostEqual(results("intro.math-methods", kind=kind, N=9)["rms"], direct, 4)
        # Gibbs: (2/π)·Si(π) = 1.17898 for a jump from −1 to 1.
        self.assertAlmostEqual(results("intro.math-methods", kind=0, N=39)["top"], 1.17898, 2)
        self.assertLess(results("intro.math-methods", kind=2, N=39)["top"], 1)


if __name__ == "__main__":
    unittest.main()

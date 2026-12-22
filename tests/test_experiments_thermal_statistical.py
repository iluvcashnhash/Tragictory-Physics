"""Real gases and statistical models agree with independent exact results."""
import math
import unittest

import numpy as np

from src.model.experiments import EXPERIMENTS
from src.model.experiments import thermal_statistical as stat


def run(name, **values):
    return EXPERIMENTS["thermal." + name].run(**values)


def simpson(y, x):
    h = x[1] - x[0]
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


class VanDerWaalsTest(unittest.TestCase):
    def test_maxwell_construction_has_equal_areas(self):
        for t in (0.7, 0.85, 0.95, 0.99):
            p, liquid, gas = stat.vdw_saturation(t)
            self.assertAlmostEqual(stat.vdw_pressure(t, liquid), p, 9)
            self.assertAlmostEqual(stat.vdw_pressure(t, gas), p, 9)
            v = np.linspace(liquid, gas, 20001)
            self.assertAlmostEqual(simpson(stat.vdw_pressure(t, v), v), p * (gas - liquid), 6)

    def test_critical_point(self):
        self.assertIsNone(stat.vdw_saturation(1.0))
        np.testing.assert_allclose(stat.vdw_coexistence(1e-4), (1, 1, 1, 1), atol=2e-4)
        r = run("van-der-waals", t=1.0, v=1.0).results
        self.assertAlmostEqual(r["p"], 7.38, 9)
        self.assertIsNone(r["ps"])

    def test_phases_follow_the_lever_rule(self):
        _, liquid, gas = stat.vdw_saturation(0.85)
        share = run("van-der-waals", t=0.85, v=2.0).results["liquid"] / 100
        self.assertAlmostEqual(share * liquid + (1 - share) * gas, 2.0, 9)
        self.assertEqual(run("van-der-waals", t=0.85, v=8).results["liquid"], 0)
        self.assertEqual(run("van-der-waals", t=0.85, v=0.5).results["liquid"], 100)

    def test_clapeyron_equation(self):
        # dp/dT = Δs/Δv; the entropy of the van der Waals gas is ln(v − 1/3) + f(T).
        # In reduced units R = 8/3 because p·v at the ideal limit equals 8t/3.
        t, h = 0.85, 1e-4
        slope = (stat.vdw_saturation(t + h)[0] - stat.vdw_saturation(t - h)[0]) / (2 * h)
        _, liquid, gas = stat.vdw_saturation(t)
        jump = 8 / 3 * math.log((gas - 1 / 3) / (liquid - 1 / 3))
        self.assertAlmostEqual(slope, jump / (gas - liquid), 5)


class EnsembleTest(unittest.TestCase):
    def test_energy_and_heat_capacity_from_direct_sums(self):
        for kind, levels in ((stat.TWO_LEVELS, 2), (stat.OSCILLATOR, 4000)):
            n = np.arange(levels)
            for gap, t in ((20, 200), (2, 600), (50, 60)):
                weights = np.exp(-n * gap / (0.08617333 * t))
                weights /= weights.sum()
                mean, square = (weights * n).sum(), (weights * n**2).sum()
                r = run("ensembles", kind=kind, gap=gap, t=t).results
                self.assertAlmostEqual(r["u"] / gap, mean, 8)
                self.assertAlmostEqual(r["c"], (gap / (0.08617333 * t)) ** 2 * (square - mean**2), 7)

    def test_particles_follow_the_distribution(self):
        for kind in (0, 1):
            model = run("ensembles", kind=kind, gap=10, t=200)
            mean = np.floor(model.clouds[0].y).mean()
            self.assertAlmostEqual(mean, model.results["u"] / 10, delta=0.12 * mean)


class QuantumStatisticsTest(unittest.TestCase):
    def test_number_of_particles(self):
        for kind in (stat.FERMI, stat.BOSE, stat.BOLTZMANN):
            for n, t in ((2, 20), (25, 0.5), (10, 3)):
                levels = np.arange(2000.0)
                mu = stat.chemical_potential(levels, n, t, kind)
                self.assertAlmostEqual(stat.occupation(levels, mu, t, kind).sum(), n, 6)

    def test_fermi_energy_follows_sommerfeld(self):
        # Equidistant levels: the ground energy is N(N−1)/2 and the rest is π²T²/6.
        for t in (0.5, 1, 2):
            energy = run("quantum-statistics", n=20, t=t).results["e_f"]
            self.assertAlmostEqual(energy - 190 - math.pi**2 * t**2 / 6, 0,
                                   delta=0.12)

    def test_limits(self):
        r = run("quantum-statistics", n=2, t=20, level=0).results
        self.assertLess(r["n_f"], r["n_c"])
        self.assertLess(r["n_c"], r["n_b"])
        self.assertAlmostEqual(r["n_f"], r["n_b"], delta=0.02)
        cold = run("quantum-statistics", n=10, t=0.5, level=0).results
        self.assertAlmostEqual(cold["n_f"], 1, 6)
        self.assertGreater(cold["n_b"], 9)


class IsingTest(unittest.TestCase):
    @staticmethod
    def onsager_energy(t):
        """Exact energy per spin; the elliptic integral comes from the AGM."""
        beta = 1 / t
        k = 2 * math.sinh(2 * beta) / math.cosh(2 * beta) ** 2
        a, b = 1.0, math.sqrt(1 - k * k)
        for _ in range(30):
            a, b = (a + b) / 2, math.sqrt(a * b)
        elliptic = math.pi / (2 * a)
        return -(1 + 2 / math.pi * (2 * math.tanh(2 * beta) ** 2 - 1) * elliptic) / math.tanh(2 * beta)

    def test_energy_and_magnetisation(self):
        for t in (1.5, 2.0, 3.0, 5.0):
            r = run("ising", t=t).results
            self.assertAlmostEqual(r["e"], self.onsager_energy(t), delta=0.012)
            if t < 2.1:
                self.assertAlmostEqual(r["m"], float(stat.onsager_magnetisation(t)), delta=0.01)
        self.assertEqual(stat.onsager_magnetisation(2.5), 0)

    def test_energy_counts_every_bond(self):
        shots, m, e = stat.ising_run(2.5, 0.3, False, sweeps=8, frames=2)
        last = shots[-1]
        bonds = (last * np.roll(last, 1, 0)).sum() + (last * np.roll(last, 1, 1)).sum()
        self.assertAlmostEqual(m[-1], last.mean(), 12)
        self.assertAlmostEqual(e[-1], -bonds / stat.SPINS - 0.3 * last.mean(), 12)

    def test_repeatable(self):
        self.assertEqual(run("ising").results, run("ising").results)


class FluctuationTest(unittest.TestCase):
    def test_free_diffusion(self):
        r = run("fluctuations", a=0.5, temp=300, eta=1, trap=0, t=20).results
        diffusion = 1.380649e-23 * 300 / (6 * math.pi * 1e-3 * 0.5e-6) * 1e12
        self.assertAlmostEqual(r["D"], diffusion, 9)
        self.assertAlmostEqual(r["r2"] / (4 * diffusion * 20), 1, delta=0.09)

    def test_trap_obeys_equipartition(self):
        for eta in (0.5, 2):
            r = run("fluctuations", trap=10, eta=eta, t=60, temp=300).results
            expected = 2 * 1.380649e-23 * 300 / 10e-9 * 1e12
            self.assertAlmostEqual(r["r2"] / expected, 1, delta=0.09)


if __name__ == "__main__":
    unittest.main()

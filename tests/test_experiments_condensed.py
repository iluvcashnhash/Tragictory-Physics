"""Solid-state models against analytic results and independent calculations."""
import math
import unittest

import numpy as np

from src.model.experiments import EXPERIMENTS, condensed as solid


def run(name, **values):
    return EXPERIMENTS["condensed." + name].run(**values)


def results(name, **values):
    return run(name, **values).results


class CondensedTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_allowed_reflections(self):
        sums = [[s for s, _, _ in solid.reflections(kind)][:7] for kind in range(4)]
        self.assertEqual(sums, [[1, 2, 3, 4, 5, 6, 8], [2, 4, 6, 8, 10, 12, 14],
                                [3, 4, 8, 11, 12, 16, 19], [3, 8, 11, 16, 19, 24, 27]])
        # Structure factor times multiplicity by direct summation over the cell.
        face = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
        bases = (face[:1], np.array([[0, 0, 0], [.5, .5, .5]]), face, np.vstack([face, face + .25]))
        axis = np.arange(-4, 5)
        hkl = np.stack(np.meshgrid(axis, axis, axis), -1).reshape(-1, 3)
        for kind, basis in enumerate(bases):
            power = np.abs(np.exp(2j * np.pi * hkl @ basis.T).sum(1)) ** 2
            for total, strength, _ in solid.reflections(kind, 16):
                self.close(strength, power[(hkl**2).sum(1) == total].sum(), 1e-9)

    def test_bragg_angle(self):
        r = results("crystal-lattice", kind=2, a=.405, wave=.1542, peak=2)
        self.close(2 * r["d"] * math.sin(math.radians(r["angle"] / 2)), .1542)
        self.close(r["d"], .2025)
        self.assertIsNone(results("crystal-lattice", kind=3, a=.25, wave=.2291, peak=8)["angle"])

    def test_chain_modes_satisfy_newton(self):
        for branch in (0, 1):
            work = run("phonons", m1=25, m2=60, K=20, q=.4, branch=branch)
            t = work.time * 1e-12
            first, second = work.clouds[1].y, work.clouds[3].y
            force = 20 * (second[:, 4] + second[:, 5] - 2 * first[:, 5])
            omega = 2e12 * math.pi * work.results["nu"]
            np.testing.assert_allclose(-25 * solid.ATOMIC_MASS * omega**2 * first[:, 5], force, atol=1e-9 * 40)
            self.close(omega * (t[-1] - t[0]), 6 * math.pi)

    def test_chain_limits(self):
        m1, m2 = 25 * solid.ATOMIC_MASS, 50 * solid.ATOMIC_MASS
        sound = solid.CELL * math.sqrt(20 / (2 * (m1 + m2)))
        r = results("phonons", m1=25, m2=50, K=20, q=.02)
        self.close(r["speed"], sound, 1e-3)
        self.close(r["gap"] * 2e12 * math.pi, math.sqrt(40 / m1) - math.sqrt(40 / m2))
        self.assertLess(abs(results("phonons", m1=25, m2=50, q=1)["speed"]), 1e-6)
        # Equal masses: ω = 2√(K/m)·sin(qa/4) without a gap.
        r = results("phonons", m1=50, m2=50, K=20, q=.6)
        self.close(r["nu"] * 2e12 * math.pi, 2 * math.sqrt(20 / m2) * math.sin(.15 * math.pi))
        self.assertLess(r["gap"], 1e-6)

    def test_semiconductor(self):
        slope = np.diff(np.log([results("band-theory", T=t)["sigma"] for t in (400, 800)]))[0]
        self.close(-slope / (1 / 800 - 1 / 400) * 2 * solid.BOLTZMANN_EV, 1.12)
        for material, order in ((0, 1.2e10), (1, 2.3e13), (2, 2.1e6)):
            self.close(results("band-theory", material=material, T=300)["n"], order, .05)
        for t in (100, 300, 700):
            level, n, p = solid.carriers(0, 1e15, t)
            _, pure, _ = solid.carriers(0, 0, t)
            self.close(float(n * p), float(pure) ** 2, 1e-6)
            filled = 1 / (1 + .5 * math.exp((1.12 - .045 - level) / (solid.BOLTZMANN_EV * t)))
            self.close(float(n), float(p) + 1e15 * (1 - filled), 1e-6)

    def test_bloch_against_kronig_penney(self):
        w, b, u = .4, .1, 10
        for k in (0, .3, .74, 1):
            for energy in solid.bloch_states(w, b, u, k)[0][0][:4]:
                inside = math.sqrt(energy / solid.HBAR2_2M)
                outside = np.sqrt(complex(u - energy) / solid.HBAR2_2M)
                right = (math.cos(inside * w) * np.cosh(outside * b) + (outside**2 - inside**2)
                         / (2 * inside * outside) * np.sinh(outside * b) * math.sin(inside * w))
                self.assertAlmostEqual(right.real, math.cos(math.pi * k), delta=3e-3)

    def test_bloch_mass_and_velocity(self):
        d, h = .5, 1e-3
        for n, k in ((1, 0), (1, .4), (2, .7), (3, 1)):
            r = results("bloch", n=n, k=k)
            below, here, above = (solid.bloch_states(.4, .1, 10, x)[0][0][n - 1] for x in (k - h, k, k + h))
            step = h * math.pi / d
            self.close(1 / r["mass"], (above + below - 2 * here) / step**2 / (2 * solid.HBAR2_2M), 1e-3)
            speed = (above - below) / (2 * step) * 1.602177e-19 * 1e-9 / 1.0545718e-34 / 1e3
            self.assertAlmostEqual(r["v"], speed, delta=.01 + 1e-3 * abs(speed))

    def test_gap_against_bcs_equation(self):
        # ln(Δ₀/Δ) = 2∫ f(E)/E dξ, everything in units of Δ₀ and k·T_c = Δ₀/1.7639.
        x = np.linspace(0, 40, 200001)
        for t in (.2, .5, .8, .95):
            kt = t / 1.76388
            low, high = 1e-6, 1.0
            for _ in range(50):
                gap = (low + high) / 2
                energy = np.sqrt(x**2 + gap**2)
                value = math.log(1 / gap) - 2 * np.trapezoid(1 / (energy * (np.exp(np.minimum(energy / kt, 700)) + 1)), x)
                low, high = (gap, high) if value > 0 else (low, gap)
            scale = 1.764 * solid.BOLTZMANN_EV * 1000
            self.assertAlmostEqual(float(solid.bcs_gap(1, t)) / scale, gap, delta=.02)

    def test_meissner(self):
        r = results("superconductivity", metal=2, T=4.2, B=10, d=800)
        self.close(r["Bc"], 80.3 * (1 - (4.2 / 7.19) ** 2))
        # The profile solves λ²B″ = B: compare the flux with a direct integral.
        x = np.linspace(-400, 400, 100001)
        field = np.cosh(x / r["depth"]) / math.cosh(400 / r["depth"])
        self.close(r["share"], 100 * np.trapezoid(field, x) / 800, 1e-6)
        profile = run("superconductivity", metal=2, T=4.2, B=10, d=800).lines[-1]
        drawn = (profile.y + 420) / 300
        inside = np.abs(profile.x) < 400
        np.testing.assert_allclose(drawn[inside], np.cosh(profile.x[inside] / r["depth"])
                                   / math.cosh(400 / r["depth"]), atol=1e-9)
        self.assertEqual(results("superconductivity", metal=2, T=4.2, B=60)["share"], 100)
        self.assertIsNone(results("superconductivity", metal=2, T=8)["Bc"])

    def test_mean_field(self):
        for tau in (.3, .8, .99):
            m = results("magnetism-order", tau=tau, B=0)["m"]
            self.close(math.atanh(m) * tau, m, 1e-6)
        self.close(results("magnetism-order", tau=.99, B=0)["m"], math.sqrt(3 * .01), .02)
        self.assertEqual(results("magnetism-order", tau=1.2, B=0)["m"], 0)
        self.assertIsNone(results("magnetism-order", tau=1, B=0)["chi"])

    def test_curie_weiss_and_susceptibility(self):
        one, two = (results("magnetism-order", tau=t, B=0) for t in (1.2, 1.6))
        self.close(one["chi"] * (one["T"] - 627), two["chi"] * (two["T"] - 627))
        low, high = (results("magnetism-order", tau=.7, B=b)["M"] for b in (0, 1))
        chi = results("magnetism-order", tau=.7, B=0)["chi"]
        self.close(solid.MU0 * (high - low) * 1000, chi, .01)
        # The drawn lattice has the calculated mean moment.
        work = run("magnetism-order", tau=.8)
        self.assertLess(abs(work.heatmaps[0].values.mean() - work.results["m"]), .005)


if __name__ == "__main__":
    unittest.main()

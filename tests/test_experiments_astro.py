"""Astrophysical models against exact solutions and conservation laws."""
import math
import unittest

import numpy as np

from src.model.experiments import EXPERIMENTS
from src.model.experiments import astro


def run(name, **values):
    return EXPERIMENTS[f"astro.{name}"].run(**values)


class AstroTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_planets_obey_kepler_laws(self):
        for index, item in enumerate(astro.SOLAR_BODIES):
            r = run("solar-system", body=float(index), mass=1.5).results
            self.close(r["T"] ** 2 * 1.5, r["a"] ** 3)
            self.close(r["rmin"] + r["rmax"], 2 * r["a"], 1e-4)
        # Second law and direction for the comet, whose orbit is the most elongated.
        comet = run("solar-system", body=10.0)
        body = next(b for b in comet.bodies if b.color == astro.YELLOW)
        areas = body.x[:-1] * body.y[1:] - body.x[1:] * body.y[:-1]
        self.assertTrue((areas < 0).all())
        middle = areas[200:1000]
        self.assertLess(np.ptp(middle) / abs(middle.mean()), 1e-3)
        speed = np.hypot(np.gradient(body.x, comet.time), np.gradient(body.y, comet.time)) * astro.AU_PER_YEAR
        self.assertLess(np.abs(speed / comet.curves[0].y - 1)[100:1100].max(), 2e-3)
        self.assertAlmostEqual(run("solar-system", body=8.0).results["T"], 165, delta=1)

    def test_star_radiates_like_black_body(self):
        sun = run("stars", T=5772, lgR=0)
        self.close(sun.results["L"], 1)
        r = run("stars", T=11544, lgR=1).results
        self.close(r["L"], 1600)
        self.close(r["wave"], 251.02, 1e-3)
        # Stefan–Boltzmann: the integral of the unnormalised spectrum grows as T⁴.
        waves = np.linspace(20, 60000, 400000)
        total = [np.trapezoid(astro.black_body(waves, t), waves) * t**5 for t in (4000, 8000)]
        self.close(total[1] / total[0], 16, 1e-3)
        peak = waves[np.argmax(astro.black_body(waves, 6000))]
        self.close(peak, 2.897772e6 / 6000, 1e-3)
        self.close(astro.black_body(np.array([2.897772e6 / 6000]), 6000)[0], 1, 1e-5)

    def test_hubble_law(self):
        r = run("galaxies", d=200, own=300).results
        self.close(r["v"], 70 * 200 + 300)
        self.close((r["wave"] / astro.H_ALPHA - 1) * astro.LIGHT, r["v"], 1e-9)
        spectrum = run("galaxies", d=200).curves[0]
        self.assertAlmostEqual(spectrum.x[np.argmax(spectrum.y)],
                               astro.H_ALPHA * (1 + 14000 / astro.LIGHT), delta=0.3)
        ahead = np.array([-1e-4, 0, 1e-4])
        rate = np.gradient(astro.flat_scale(ahead), ahead)[1]
        self.close(rate, 70 / astro.HUBBLE_TIME, 1e-6)

    def test_lane_emden_exact_solutions(self):
        exact = {0.0: (math.sqrt(6), lambda x: 1 - x**2 / 6),
                 1.0: (math.pi, lambda x: np.sinc(x / math.pi))}
        for n, (surface, theta) in exact.items():
            xi, found, _ = astro.lane_emden(n)
            self.close(xi[-1], surface, 1e-6)
            self.assertLess(np.abs(found - theta(xi)).max(), 1e-6)
        xi, _, slope = astro.lane_emden(3.0)
        self.close(xi[-1], 6.89685, 1e-5)
        self.close(xi[-1] ** 2 * slope[-1], 2.01824, 1e-5)

    def test_star_is_in_equilibrium(self):
        # Uniform sphere: P = 3GM²/(8πR⁴).
        r = run("stellar-structure", n=0, M=2, R=3).results
        m, radius = 2 * astro.SUN_MASS, 3 * astro.SUN_RADIUS
        self.close(r["pc"] * 1e15, 3 * astro.NEWTON * m**2 / (8 * math.pi * radius**4), 1e-5)
        self.close(r["half"], 0.5 ** (1 / 3), 1e-3)
        # n = 1: ρc/ρ̄ = π²/3, Pc = πGM²/(8R⁴).
        r = run("stellar-structure", n=1, M=1, R=1).results
        self.close(r["ratio"], math.pi**2 / 3, 1e-5)
        self.close(r["pc"] * 1e15, math.pi * astro.NEWTON * astro.SUN_MASS**2 / (8 * astro.SUN_RADIUS**4), 1e-5)

    def test_white_dwarf_limits(self):
        x0, masses, radii = astro.dwarf_table()
        # Heavy end: polytrope n = 3; Chandrasekhar mass from fundamental constants.
        planck = math.sqrt(astro.PLANCK * astro.LIGHT_SI / astro.NEWTON)
        limit = math.sqrt(3 * math.pi) / 2 * 2.01824 * planck**3 / astro.NUCLEON**2
        self.close(masses[-1], limit, 2e-3)
        # Light end: polytrope n = 1.5, M·R³ = const with K = ħ²(3π²)^(2/3)/(5mₑ·m_u^(5/3)).
        k = astro.PLANCK**2 * (3 * math.pi**2) ** (2 / 3) / (5 * astro.ELECTRON_MASS * astro.NUCLEON ** (5 / 3))
        scale = 2.5 * k / (4 * math.pi * astro.NEWTON)
        central = astro.DENSITY * x0[0] ** 3
        self.close(radii[0], math.sqrt(scale) * central ** (-1 / 6) * 3.65375, 5e-3)
        self.close(masses[0], 4 * math.pi * scale**1.5 * central**0.5 * 2.71406, 1e-2)
        self.assertTrue((np.diff(masses) > 0).all() and (np.diff(radii) < 0).all())
        self.assertIsNone(run("compact-objects", M=1.5).results["R"])
        self.assertIsNotNone(run("compact-objects", M=1.4).results["R"])
        self.assertIsNone(run("compact-objects", M=1.3, mu=56 / 26).results["R"])

    def test_friedmann_exact_solutions(self):
        unit = astro.HUBBLE_TIME / 70
        flat = run("cosmology", om=1, ol=0, h=70)
        self.close(flat.results["age"], 2 / 3 * unit)
        self.assertLess(np.abs(flat.curves[0].y - (1.5 * flat.time / unit) ** (2 / 3)).max(), 2e-3)
        real = run("cosmology", om=0.3, ol=0.7, h=70)
        self.close(real.results["age"], 2 / (3 * math.sqrt(0.7)) * math.asinh(math.sqrt(7 / 3)) * unit)
        self.assertLess(np.abs(real.curves[0].y[5:] / astro.flat_scale(real.time[5:] - real.results["age"])
                               - 1).max(), 2e-3)
        self.close(real.results["q"], -0.55)

    def test_closed_universe_collapses(self):
        unit = astro.HUBBLE_TIME / 70
        for matter in (1.5, 2, 3):
            r = run("cosmology", om=matter, ol=0, h=70)
            self.close(r.results["life"], math.pi * matter / (matter - 1) ** 1.5 * unit, 1e-4)
            self.close(r.curves[0].y.max(), matter / (matter - 1), 1e-3)
        self.assertIsNone(run("cosmology", om=0.3, ol=0.7).results["life"])


if __name__ == "__main__":
    unittest.main()

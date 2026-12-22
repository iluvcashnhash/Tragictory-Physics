"""Theoretical electrodynamics models against independent results."""
import math
import unittest

import numpy as np

from src.model.experiments import electro_theory as et

BY_SLUG = {item.slug: item for item in et.EXPERIMENTS}


def results(name, **values):
    return BY_SLUG["electro." + name].run(**values).results


class ElectroTheoryTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_multipole_axis_values(self):
        k, q, d, r = 8.9875517873681764e9, 5e-9, .1, .5
        self.close(results("multipoles", order=0, r=r)["phi"], k * q / r)
        self.close(results("multipoles", order=1, r=r)["phi"], k * q * d / (r**2 - d**2 / 4))
        self.close(results("multipoles", order=2, r=r)["phi"], 2 * k * q * d**2 / (r * (r**2 - d**2)))

    def test_multipole_decay(self):
        for order in (0, 1, 2):
            near, far = (results("multipoles", order=order, d=2, r=r, angle=25)["phi"] for r in (.5, 1))
            self.close(math.log2(near / far), order + 1, 2e-3)

    def test_series_satisfies_laplace_and_the_walls(self):
        h = 1e-3
        for profile in (0, 1):
            f = lambda x, y: float(et.channel_series(1.4, 3, x, y, profile))
            laplacian = (f(.5 + h, .3) + f(.5 - h, .3) + f(.5, .3 + h) + f(.5, .3 - h) - 4 * f(.5, .3)) / h**2
            self.assertLess(abs(laplacian), 1e-3)
            self.assertAlmostEqual(f(3, .6), 0)
            self.assertAlmostEqual(f(1, 1.4), 0)
        # By symmetry the centre of a square has a quarter of the wall potential.
        self.close(float(et.channel_series(1, 1, .5, .5, 0)), .25)

    def test_relaxation(self):
        square = et.relax_channel(40, 40, np.ones(41))[-1]
        self.close(square[20, 20], .25, 1e-5)
        for values in ({}, {"a": 8, "x": 1}, {"a": 20, "L": 20, "x": 15}, {"a": 8, "x": 15, "profile": 1}):
            r = results("boundary-problems", **values)
            self.close(r["phi"], r["exact"], .025)
        # Exact solution of the difference equations for a sine: cosh κh = 2 − cos(πh/a).
        r = results("boundary-problems", profile=1, a=10, L=40, x=5, V0=100)
        k = math.acosh(2 - math.cos(math.pi / 20))
        self.close(r["phi"], 100 * math.sinh(70 * k) / math.sinh(80 * k), 1e-4)

    def test_dipole_flux_through_a_sphere(self):
        # Independent route: field amplitudes of the complete dipole field.
        omega, p0 = 2 * math.pi * 1e8, 1e-9
        mu0 = 1.25663706212e-6
        theta = np.linspace(0, math.pi, 2001)
        for r in (.3, 6):
            k = omega / et.C
            wave = np.exp(1j * k * r)
            h = -et.C * k**2 * p0 / (4 * math.pi) * np.sin(theta) * wave / r * (1 - 1 / (1j * k * r))
            e = -p0 / (4 * math.pi * et.EPS0) * np.sin(theta) * wave * (k**2 / r - 1 / r**3 + 1j * k / r**2)
            flux = .5 * np.real(e * np.conj(h))
            power = np.trapezoid(flux * 2 * math.pi * r**2 * np.sin(theta), theta)
            self.close(power, et.dipole_power(p0, omega), 1e-5)
        self.close(power, mu0 * p0**2 * omega**4 / (12 * math.pi * et.C), 1e-5)
        r = results("radiation", f=100, p0=1, r=6, angle=30)
        self.close(r["I"], 1000 * float(np.interp(math.pi / 6, theta, flux)), 1e-4)

    def test_dipole_scaling(self):
        base = results("radiation", f=100)
        self.close(results("radiation", f=200)["P"], 16 * base["P"])
        self.close(results("radiation", f=200)["I"], 16 * base["I"])
        self.close(results("radiation", angle=0)["I"], 0)

    def test_waveguide_dispersion(self):
        r = results("waveguides", a=23, f=10)
        self.close(r["fc"], 299.792458 / 46)
        self.close(1 / r["wave"]**2, (10 / 299.792458)**2 - 1 / 46**2)
        self.assertIsNone(results("waveguides", a=23, f=6)["wave"])
        self.assertIsNone(r["depth"])
        # The group velocity is a numerical derivative dω/dk.
        k = [2 * math.pi / results("waveguides", mode=4, a=40, b=20, f=f)["wave"] for f in (11.999, 12.001)]
        vg = 2 * math.pi * .002e9 / ((k[1] - k[0]) * 1000) / et.C
        self.close(results("waveguides", mode=4, a=40, b=20, f=12)["vg"], vg, 1e-5)

    def test_waveguide_field_satisfies_wave_equation(self):
        for f in (10, 4):
            run = BY_SLUG["electro.waveguides"].run(a=23, f=f)
            side = run.heatmaps[1].values[7].astype(float)
            dx, dz = .023 / 40, .15 / 300
            second = ((side[2:, 1:-1] + side[:-2, 1:-1] - 2 * side[1:-1, 1:-1]) / dx**2
                      + (side[1:-1, 2:] + side[1:-1, :-2] - 2 * side[1:-1, 1:-1]) / dz**2)
            k2 = (2 * math.pi * f * 1e9 / et.C)**2
            self.assertLess(np.abs(second + k2 * side[1:-1, 1:-1]).max(), .02 * k2)
            self.assertLess(np.abs(side[[0, -1]]).max(), 1e-6)


if __name__ == "__main__":
    unittest.main()

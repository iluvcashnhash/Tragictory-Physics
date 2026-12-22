"""Quantum theory models against exact solutions, conservation laws and direct integration."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import quantum_theory as qt

WORKS = {item.slug.split(".")[1]: item for item in qt.EXPERIMENTS}


class QuantumTheoryTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_every_corner(self):
        for item in qt.EXPERIMENTS:
            self.assertEqual(experiment_issues(item, 1.0), [], item.slug)

    def test_packet_equals_fourier_propagation(self):
        sigma, k, d, t = 0.5, 3.0, qt.DIFFUSION, 6.0
        x = np.linspace(-60, 60, 8192, endpoint=False)
        wave = 2 * math.pi * np.fft.fftfreq(len(x), x[1] - x[0])
        start = qt.packet(x, 0.0, sigma, k, d)
        moved = np.fft.ifft(np.fft.fft(start) * np.exp(-0.5j * d * wave**2 * t))
        self.assertLess(np.abs(moved - qt.packet(x, t, sigma, k, d)).max(), 1e-9)
        r = WORKS["operators"].run(sigma=sigma, k=k, t=t, m=1).results
        weight = np.abs(moved) ** 2 * (x[1] - x[0])
        mean = (x * weight).sum()
        self.close(r["x"], mean, 1e-9)
        self.close(r["dx"], math.sqrt(((x - mean) ** 2 * weight).sum()), 1e-9)
        self.close(qt.DIFFUSION, 0.115768, 1e-5)
        self.assertGreaterEqual(r["product"], 0.5)

    def test_displaced_state_solves_schrodinger(self):
        u = np.linspace(-14, 14, 2801)
        h, dt = u[1] - u[0], 1e-4
        for n, shift in ((0, 2.0), (3, 1.5)):
            before, now, after = qt.displaced_state(n, shift, u, np.array([0.7 - dt, 0.7, 0.7 + dt]))
            self.close((np.abs(now) ** 2).sum() * h, 1)
            second = (now[2:] - 2 * now[1:-1] + now[:-2]) / h**2
            energy = -second / 2 + (u**2 / 2 * now)[1:-1]
            rate = 1j * (after - before)[1:-1] / (2 * dt)
            self.assertLess(np.abs(energy - rate).max(), 2e-3)
            self.close((now[1:-1].conj() * energy).real.sum() * h, n + 0.5 + shift**2 / 2, 1e-3)

    def test_oscillator_units(self):
        run = WORKS["harmonic-oscillator"].run(n=2, d=0, quantum=10)
        self.close(run.results["E"], 25)
        self.close(run.results["period"], 0.4135667, 1e-5)  # h / 10 meV
        # Potential energy in state n is half of the total one.
        stiffness = 10**2 * 0.067 / qt.STIFFNESS
        self.close(stiffness * run.results["dx"] ** 2 / 2, 12.5)

    def test_anharmonic_levels(self):
        # Reference values of the ground state known from the literature.
        for strength, expected in ((0.1, 0.559146), (0.2, 0.602405), (0.3, 0.637992)):
            self.close(WORKS["perturbation"].run(n=0, lam=strength).results["E"], expected, 2e-6)
        # Finite differences on a grid as an independent method.
        x = np.linspace(-7, 7, 701)
        h = x[1] - x[0]
        matrix = (np.diag(1 / h**2 + x**2 / 2 + 0.3 * x**4)
                  - np.diag(np.full(len(x) - 1, 0.5 / h**2), 1) - np.diag(np.full(len(x) - 1, 0.5 / h**2), -1))
        levels = np.linalg.eigvalsh(matrix)
        for n in range(6):
            self.close(WORKS["perturbation"].run(n=n, lam=0.3).results["E"], levels[n], 2e-3)

    def test_perturbation_series_from_sums(self):
        for n in range(6):
            others = [k for k in range(qt.BASIS) if k != n]
            second = sum(qt.QUARTIC[k, n] ** 2 / (n - k) for k in others)
            self.close(qt.quartic_orders(n)[0], qt.QUARTIC[n, n])
            self.close(qt.quartic_orders(n)[1], second)
        r = WORKS["perturbation"].run(n=0, lam=0.002).results
        self.close(r["err"] / 0.002**2, 21 / 8, 0.02)

    def test_spherical_functions(self):
        for z in (0.05, 1.0, 3.1416, 7.7, 15.0):
            j, y = qt.spherical_bessel(12, z), qt.spherical_neumann(12, z)
            self.close(j[0], math.sin(z) / z, 1e-7)
            self.close(j[2], (3 / z**3 - 1 / z) * math.sin(z) - 3 * math.cos(z) / z**2,
                       1e-7 if z >= 1 else 1e-3)
            # Wronskian j_{l}·y_{l−1} − j_{l−1}·y_{l} = 1/z².
            np.testing.assert_allclose((j[1:] * y[:-1] - j[:-1] * y[1:]) * z**2, 1, rtol=1e-9)

    def test_hard_sphere(self):
        k1 = 0.2196869  # neutron of 1 MeV, 1/fm
        slow = WORKS["scattering"].run(a=1, E=0.1).results
        self.close(slow["ka"], k1 * math.sqrt(0.1), 1e-4)
        self.close(slow["ratio"], 4, 0.01)
        fast = WORKS["scattering"].run(a=10, E=20).results
        self.assertTrue(2 < fast["ratio"] < 2.5)
        # ka = 1: explicit phases of the lesson.
        count, c = qt.hard_sphere_waves(1.0)
        l = np.arange(count)
        self.close(4 * ((2 * l + 1) * np.abs(c) ** 2).sum(), 3.38243, 1e-5)
        for energy in (0.3, 5, 20):
            r = WORKS["scattering"].run(a=6, E=energy).results
            count, c = qt.hard_sphere_waves(r["ka"])
            weight, k = 2 * np.arange(count) + 1, r["ka"] / 6
            # Optical theorem and the integral of the differential cross-section.
            self.close(4 * math.pi / k**2 * (weight * (1j * c)).imag.sum(), r["sigma"], 1e-9)
            nodes, share = np.polynomial.legendre.leggauss(60)
            f = np.tensordot(weight * 1j * c, qt.legendre(count, nodes), 1) / k
            self.close(2 * math.pi * (share * np.abs(f) ** 2).sum(), r["sigma"], 1e-9)

    def test_wave_vanishes_on_sphere(self):
        """The plane wave and the partial waves cancel at r = a."""
        for ka in (0.3, 3.0, 9.0):
            count, c = qt.hard_sphere_waves(ka)
            cosine = np.linspace(-1, 1, 41)
            l = np.arange(count)
            h = qt.spherical_bessel(count, ka) + 1j * qt.spherical_neumann(count, ka)
            scattered = (1j**l * (2 * l + 1) * c * h) @ qt.legendre(count, cosine)
            self.assertLess(np.abs(np.exp(1j * ka * cosine) - scattered).max(), 1e-3)

    def test_bell(self):
        # Density matrix and projectors written out explicitly.
        share, theta = 0.8, math.radians(20)
        phi = np.array([1, 0, 0, 1]) / math.sqrt(2)
        rho = share * np.outer(phi, phi) + (1 - share) * np.eye(4) / 4
        def analyser(a):
            return np.array([[math.cos(2 * a), math.sin(2 * a)], [math.sin(2 * a), -math.cos(2 * a)]])
        def correlation(a, b):
            return np.trace(rho @ np.kron(analyser(a), analyser(b)))
        a, b, a2, b2 = (theta * i for i in range(4))
        r = WORKS["density-matrix"].run(p=share, theta=20).results
        self.close(r["E"], correlation(a, b))
        self.close(r["S"], correlation(a, b) - correlation(a, b2) + correlation(a2, b) + correlation(a2, b2))
        self.close(r["purity"], np.trace(rho @ rho))
        # Negative eigenvalue of the partial transpose measures entanglement of this state.
        transposed = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
        self.close(r["tangle"], -2 * np.linalg.eigvalsh(transposed)[0])
        self.close(WORKS["density-matrix"].run().results["S"], 2 * math.sqrt(2))


if __name__ == "__main__":
    unittest.main()

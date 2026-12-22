"""Quantum models agree with analytical results and conservation laws."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import quantum_general as q

BY_FUNCTION = {item.model.__name__: item for item in q.EXPERIMENTS}


def results(name, **values):
    return BY_FUNCTION[name].run(**values).results


class QuantumGeneralTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_every_corner(self):
        for item in q.EXPERIMENTS:
            self.assertEqual(experiment_issues(item), [], item.slug)

    def test_photoeffect(self):
        frequencies = np.array([6, 8, 10, 14, 20])
        slopes = []
        for metal in (2.1, 2.3):
            stops = [results("photoeffect", metal=metal, nu=nu)["Us"] for nu in frequencies]
            slope, shift = np.polyfit(frequencies * 1e14, stops, 1)
            slopes.append(slope)
            self.close(slope * 1.602176634e-19, 6.62607015e-34, 1e-9)
            self.close(shift, -metal, 1e-9)
        self.assertIsNone(results("photoeffect", metal=5.6, nu=8)["Us"])
        self.assertEqual(results("photoeffect", metal=5.6, nu=8, power=5)["I"], 0)
        # Stopping voltage does not depend on power, the saturation current is proportional to it.
        weak, strong = (results("photoeffect", power=w, U=3) for w in (1, 4))
        self.assertEqual(weak["Us"], strong["Us"])
        self.close(strong["I"], 4 * weak["I"])
        photons = 1e-3 / (6.62607015e-34 * 8e14)
        self.close(weak["I"], photons * 0.01 * 1.602176634e-19 * 1e6, 1e-9)

    def test_no_electron_reaches_the_anode_behind_the_stopping_voltage(self):
        stop = results("photoeffect", nu=10)["Us"]
        blocked = BY_FUNCTION["photoeffect"].run(nu=10, U=-math.ceil(stop * 20) / 20)
        self.assertLess(blocked.clouds[0].x.max(), 5)
        self.close(blocked.results["I"], 0)
        passed = BY_FUNCTION["photoeffect"].run(nu=10, U=-0.5 * stop, power=5)
        share = (passed.clouds[0].x.max(axis=0) >= 5).mean()
        self.assertLess(abs(share - 0.25), 0.05)

    def test_bohr(self):
        # Reference vacuum wavelengths of H-alpha, Lyman-alpha and He II 4686.
        self.close(results("bohr", Z=1, m=2, n=3)["wave"], 656.47, 2e-5)
        self.close(results("bohr", Z=1, m=1, n=2)["wave"], 121.57, 5e-5)
        self.close(results("bohr", Z=2, m=3, n=4)["wave"], 468.7, 1e-4)
        self.close(results("bohr", Z=1, m=1, n=2)["photon"] + results("bohr", Z=1, m=2, n=5)["photon"],
                   results("bohr", Z=1, m=1, n=5)["photon"])
        r = results("bohr", Z=3, m=1, n=4)
        self.close(r["wave"] * 1e-9 * r["nu"] * 1e14, 299792458)
        self.assertIsNone(results("bohr", m=3, n=3)["wave"])

    def test_electron_diffraction(self):
        self.close(q.electron_wavelength(100), 122.6e-12, 1e-3)
        self.close(q.electron_wavelength(100e3), 3.701e-12, 1e-3)
        run = BY_FUNCTION["electron_slits"].run(N=5000, U=0.6, d=270)
        hits = run.clouds[0].x[-1]
        self.assertEqual(len(hits), 5000)
        # The first Fourier harmonic of the hits measures the visibility of the fringes.
        contrast = lambda x: abs(np.exp(2j * math.pi * x / run.results["dx"]).mean())
        self.assertGreater(contrast(hits), 0.4)
        watched = BY_FUNCTION["electron_slits"].run(N=5000, U=0.6, d=270, watch=1)
        self.assertLess(contrast(watched.clouds[0].x[-1]), 0.05)
        again = BY_FUNCTION["electron_slits"].run(N=5000, U=0.6, d=270).clouds[0].x[-1]
        self.assertTrue((again == hits).all())
        self.close(run.curves[0].y.sum() / 2, 5000)
        self.close(np.trapezoid(run.curves[1].y, run.curves[1].x) / 4, 5000, 1e-3)

    def test_black_body(self):
        sigma = 5.670374419e-8
        for temperature in (800, 3000, 10000):
            run = BY_FUNCTION["black_body"].run(T=temperature, eps=0.4)
            self.close(run.results["R"] * 1e3, 0.4 * sigma * temperature**4, 1e-5)
            curve = run.curves[0]
            self.close(curve.x[curve.y.argmax()] * 1000, run.results["lmax"], 0.005)
        # Limits: Wien at short waves, Rayleigh–Jeans at long ones.
        x = np.array([1e-7])
        exact = 2 * math.pi * q.H * q.C**2 / x**5 * np.exp(-q.H * q.C / (x * q.KB * 3000))
        self.close(q.planck(x, 3000)[0], exact[0], 1e-9)
        x = np.array([1e-1])
        self.close(q.planck(x, 3000)[0], (2 * math.pi * q.C * q.KB * 3000 / x**4)[0], 1e-4)

    def test_compton_conserves_energy_and_momentum(self):
        for wave in (71.07, 1.874):
            for theta in (5, 60, 90, 135):
                r = results("compton", wave=wave, theta=theta)
                before, after = 1239.84198 / wave, 1239.84198 / r["after"]
                self.close(before - after, r["K"], 1e-5)
                momentum = math.sqrt(r["K"] ** 2 + 2 * r["K"] * 510.99895)
                phi, angle = math.radians(r["phi"]), math.radians(theta)
                self.close(after * math.cos(angle) + momentum * math.cos(phi), before, 1e-5)
                self.close(after * math.sin(angle), momentum * math.sin(phi), 1e-5)
        self.close(results("compton", theta=90)["dl"], 2.42631, 1e-5)
        self.assertIsNone(results("compton", theta=0)["phi"])

    def test_wells(self):
        self.close(results("potential_well", L=1, n=1)["E"], 0.376030, 1e-5)
        self.close(results("potential_well", L=1, n=3)["E"], 9 * 0.376030, 1e-5)
        # A finite well against direct diagonalisation of the Hamiltonian.
        width, depth = 1.0, 5.0
        x, h = np.linspace(-1.5, 1.5, 1201, retstep=True)
        inside = np.abs(x) < width / 2 - h / 4
        edge = np.isclose(np.abs(x), width / 2)
        potential = np.where(inside, 0, np.where(edge, depth / 2, depth))
        off = np.full(len(x) - 1, -q.KINETIC / h**2)
        matrix = np.diag(potential + 2 * q.KINETIC / h**2) + np.diag(off, 1) + np.diag(off, -1)
        values, vectors = np.linalg.eigh(matrix)
        levels = q.well_levels(width, depth)
        self.assertEqual(len(levels), 4)
        for n in (1, 2, 3, 4):
            self.close(levels[n - 1], values[n - 1], 2e-3)
            r = results("potential_well", L=width, U0=depth, n=n)
            outside = (vectors[:, n - 1] ** 2 * np.where(inside, 0, np.where(edge, 0.5, 1))).sum()
            self.close(r["out"] / 100, outside, 0.02)
        x = np.linspace(-6, 6, 40001)
        states = [q.well_state(x, n, width, depth, levels[n - 1]) for n in (1, 2, 3)]
        for i, a in enumerate(states):
            for j, b in enumerate(states):
                self.assertLess(abs(np.trapezoid(a * b, x) - (i == j)), 1e-5)
        self.assertIsNone(results("potential_well", U0=1, L=0.3, n=2)["E"])

    def test_tunnelling(self):
        # The textbook formula with sinh, written independently.
        kappa = math.sqrt(2 * 9.1093837e-31 * 4 * 1.602176634e-19) / 1.054571817e-34
        exact = 1 / (1 + 25 * math.sinh(kappa * 0.3e-9) ** 2 / (4 * 1 * 4))
        r = results("tunnelling", U0=5, E=1, a=0.3)
        self.close(r["D"], exact, 1e-6)
        self.close(r["kappa"] * 1e9, kappa, 1e-6)
        thick = [results("tunnelling", U0=5, E=1, a=a)["D"] for a in (0.7, 0.8)]
        self.close(math.log(thick[0] / thick[1]), 0.2 * r["kappa"], 1e-5)
        # E = U₀ has the limit 1/(1 + k²a²/4); over the barrier D = 1 at qa = π.
        k2 = 5 / q.KINETIC
        self.close(results("tunnelling", U0=5, E=5, a=0.3)["D"], 1 / (1 + k2 * 0.09 / 4), 1e-6)
        resonance = 5 + q.KINETIC * (math.pi / 0.6) ** 2
        self.close(float(q.transmission(resonance, 5, 0.6, 1)), 1, 1e-9)

    def test_drawn_wave_has_the_same_transmission_and_is_continuous(self):
        for energy in (1, 5, 8):
            run = BY_FUNCTION["tunnelling"].run(U0=5, E=energy, a=0.3)
            line = run.lines[2]
            density = (line.y - energy) * 2 / (0.13 * 1.45 * max(5, energy))
            self.close(density[-1], run.results["D"], 1e-6)
            self.assertLess(np.abs(np.diff(density)).max(), 0.1)
            left = density[line.x < 0]
            reflected = ((math.sqrt(left.max()) - math.sqrt(max(left.min(), 0))) / 2) ** 2
            self.close(reflected, run.results["R"], 0.02)

    def test_hydrogen(self):
        for z in (1, 3):
            for _, code in q.ORBITALS:
                n, l = code // 100, code // 10 % 10
                r = np.linspace(0, 140 / z, 60001)
                p_r = (r * q.radial(n, l, z, r)) ** 2
                self.close(np.trapezoid(p_r, r), 1, 1e-6)
                found = results("hydrogen", orbital=code, Z=z)
                self.close(np.trapezoid(p_r * r, r), found["mean"], 1e-5)
                # ⟨1/r⟩ = Z/n² is the virial theorem.
                self.close(np.trapezoid(p_r[1:] / r[1:], r[1:]), z / n**2, 1e-4)
                if l == n - 1:
                    self.close(found["rmax"], n**2 / z, 1e-4)
        inside = results("hydrogen", orbital=100, r0=2)["w"] / 100
        self.close(inside, 1 - math.exp(-4) * (1 + 4 + 8), 1e-4)
        self.close(results("hydrogen", orbital=200)["E"], -13.6057 / 4, 1e-5)

    def test_angular_functions(self):
        cos = np.linspace(-1, 1, 20001)
        for l in range(4):
            values = [q.angular_density(l, m, cos) for m in range(l + 1)]
            for value in values:
                self.close(2 * math.pi * np.trapezoid(value, cos), 1, 1e-6)
            # Unsöld's theorem: a filled subshell is spherical.
            total = values[0] + 2 * sum(values[1:], 0 * cos)
            self.assertLess(np.abs(total - (2 * l + 1) / (4 * math.pi)).max(), 1e-12)


if __name__ == "__main__":
    unittest.main()

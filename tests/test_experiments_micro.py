"""Quantum, nuclear and particle works agree with independent calculations."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import micro
from src.model.lab_analysis import fit_line, transform

WORKS = {item.slug.split(".")[1]: item for item in micro.EXPERIMENTS}


def results(name, **values):
    return WORKS[name].run(**values).results


def journal_fit(name, settings):
    """Follow the steps: measure for every setting and draw the suggested graph."""
    item = WORKS[name]
    rows = [item.defaults() | s | item.run(**s).results for s in settings]
    (x, tx), (y, ty) = item.axes
    fit = fit_line([transform(tx, row[x]) for row in rows], [transform(ty, row[y]) for row in rows])
    return fit.slope, fit.intercept


class MicroTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6, absolute=1e-9):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=absolute),
                        f"{value} != {expected}")

    def test_formal_requirements(self):
        self.assertEqual(len(WORKS), 9)
        for item in micro.EXPERIMENTS:
            with self.subTest(item.slug):
                self.assertEqual(experiment_issues(item), [])
                for text, low, high in ((item.scene, 150, 450), (item.idea, 150, 450),
                                        (item.explanation, 250, 700)):
                    self.assertTrue(low <= len(text) <= high, len(text))

    def test_variational_energy(self):
        # The three averages by direct integration of the 1s density in the field of the nucleus.
        zeta, z = 1.4, 3
        r = np.linspace(1e-6, 30, 300001)
        u = 2 * zeta**1.5 * r * np.exp(-zeta * r)
        kinetic = 2 * np.trapezoid(np.gradient(u, r) ** 2, r) * micro.RYDBERG
        nuclear = -4 * z * np.trapezoid(u**2 / r, r) * micro.RYDBERG
        inside = np.concatenate([[0], np.cumsum((u[1:] ** 2 + u[:-1] ** 2) / 2 * np.diff(r))])
        mutual = 4 * np.trapezoid(inside * u**2 / r, r) * micro.RYDBERG
        for value, expected in zip(micro.trial_energy(z, zeta), (kinetic, nuclear, mutual)):
            self.close(value, expected, 1e-4)
        best = []
        for z in range(2, 9):
            grid = np.round(np.arange(0.5, 8.51, 0.05), 2)
            runs = {x: results("variational", Z=z, zeta=x) for x in grid}
            self.assertTrue(all(row["excess"] > 0 for row in runs.values()))
            best.append({"Z": z, "zeta": max(grid, key=lambda x: runs[x]["W"] or -1)})
        slope, intercept = journal_fit("variational", best)
        self.close(-intercept / slope, 5 / 16, 0.01)

    def test_identical_particles(self):
        n = 1200
        x = (np.arange(n) + 0.5) / n
        gx, gy = np.meshgrid(x, x)
        for states, a, b in ((12, 1, 2), (13, 1, 3), (23, 2, 3)):
            overlap = 2 * np.mean(np.sin(a * np.pi * x) * x * np.sin(b * np.pi * x))
            row = {k: results("identical-particles", states=states, kind=k, w=0.1) for k in (-1, 0, 1)}
            self.close((row[-1]["d2"] - row[1]["d2"]) / 4, overlap**2, 1e-3, 1e-6)
            self.close(row[-1]["d2"] + row[1]["d2"], 2 * row[0]["d2"], 1e-6)
            density = micro.pair_density(a, b, -1, gx, gy)
            self.close(density.mean(), 1, 1e-6)
            self.close(density[np.abs(gx - gy) < 0.1].sum() / n**2 * 100, row[-1]["P"], 0.03)
        slope, intercept = journal_fit("identical-particles", [{"w": w} for w in (.04, .06, .08, .1, .12, .14)])
        self.close(slope, 1520, 0.01)
        self.assertLess(abs(intercept), 0.05)
        self.assertIsNone(results("identical-particles", states=11, kind=-1)["P"])

    def test_dirac_packet(self):
        for p0, sigma in ((0, 2), (0.6, 1), (1.5, 0.5)):
            (whole, up, down), mean, velocity, _, share = micro.dirac_packet(p0, sigma)
            step = micro.TREMBLE_L / micro.TREMBLE_N
            total = whole.sum(axis=1) * step
            self.assertLess(np.abs(total - 1).max(), 1e-9)
            # The mean coordinate from the density itself; branches are orthogonal.
            self.assertLess(np.abs((whole * micro.TREMBLE_X).sum(axis=1) * step - mean).max(), 1e-3)
            self.assertLess(np.abs(up.sum(axis=1) * step - (1 - share)).max(), 1e-9)
            self.assertLess(np.abs(np.gradient(mean, micro.TREMBLE_T)[1:-1] / micro.C_PM
                                   - velocity[1:-1]).max(), 0.01)
        # The period read from the graph is T.
        _, _, velocity, _, _ = micro.dirac_packet(0.4, 3)
        peak = 30 + int(np.argmax(velocity[30:70]))
        self.close(micro.TREMBLE_T[peak], results("dirac", p=0.4)["T"], 0.03)
        slope, intercept = journal_fit("dirac", [{"p": p} for p in (0, 0.2, 0.4, 0.6, 0.8, 1)])
        self.close(math.sqrt(intercept) * 4.135668, 2 * 0.510999, 1e-4)
        self.close(slope, (2 / 4.135668) ** 2, 1e-4)

    def test_photon_statistics(self):
        numbers = (1, 2, 4, 6, 8, 10, 12)
        for light, slope, intercept in ((0, 0, 1), (1, 1, 1)):
            for eta in (1, 0.5):
                found = journal_fit("field-quantization", [{"light": light, "n": n, "eta": eta} for n in numbers])
                self.close(found[0], slope, 0.05, 0.02)
                self.close(found[1], intercept, 0.12)
        self.assertEqual(results("field-quantization", light=2)["F"], 0)
        self.close(results("field-quantization", light=2, eta=0.5)["F"], 0.5, 0.03)
        n = np.arange(400.0)
        for light in (0, 1, 2):
            law = micro.photon_law(light, 5, 0.6, n)
            self.close(law.sum(), 1, 1e-9)
            self.close((law * n).sum(), 3, 1e-9)

    def test_nucleus(self):
        # The diffraction formula against direct integration over a uniform ball.
        r = np.linspace(0, 1, 20001)
        for q in (1.5, 4, 7):
            self.close(float(micro.sphere_factor(q)), (3 * np.trapezoid(r * np.sin(q * r) / q, r)) ** 2, 1e-5)
        self.assertLess(float(micro.sphere_factor(micro.FIRST_ZERO)), 1e-20)
        slope, _ = journal_fit("nucleus", [{"A": a} for a in (12, 27, 56, 120, 197, 208)])
        self.close(slope ** (1 / 3), 1.2, 0.02)
        lead = [results("nucleus", A=208, E=e) for e in (500, 800)]
        self.assertEqual(lead[0]["R"], lead[1]["R"])
        self.close(lead[0]["theta"], 14.3, 0.01)
        self.close(lead[1]["theta"], 8.95, 0.01)

    def test_particle_decays(self):
        for record, (mass, m1, m2, *_, visible) in micro.RECORDS.items():
            for p in (0.1, 3):
                for turn in (0, 60, 180):
                    pair = micro.two_body(mass, m1, m2, p, math.cos(math.radians(turn)))
                    for (e, x, y), m in zip(pair, (m1, m2)):
                        self.close(e**2 - x**2 - y**2, m**2, 1e-6, 1e-9)
                    self.close(pair[0][0] + pair[1][0], math.hypot(p, mass))
                    self.close(pair[0][1] + pair[1][1], p)
            slope, intercept = journal_fit("particles", [{"record": record, "p": p}
                                                         for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)])
            self.close(slope, 1, 1e-6)
            self.close(math.sqrt(intercept), mass if visible else m1, 1e-6)
        self.close(results("particles", record=5)["P"], 0.449, 0.002)

    def test_shell_model(self):
        def magic(kappa):
            return WORKS["nuclear-models"].run(kappa=kappa).note.split("числами ")[1].split(". ")[0]
        self.assertEqual(magic(0), "2, 8, 20, 40, 70, 112")
        self.assertEqual(magic(0.06), "2, 8, 20, 28, 50, 82, 126")
        # Spin–orbit coupling keeps the centre of gravity of every level.
        kinds, energies = micro.shell_levels(np.array([0.0, 0.06]))
        weight = np.array([j + 1 for _, _, j in kinds])
        for n in range(7):
            mine = np.array([kind[0] == n for kind in kinds])
            self.assertEqual(weight[mine].sum(), (n + 1) * (n + 2))
            self.close(np.average(energies[1][mine], weights=weight[mine]), n + 1.5, 1e-9)
        slope, intercept = journal_fit("nuclear-models", [{"A": 17, "l": l} for l in range(1, 7)])
        self.close(slope / (41 / 17 ** (1 / 3)), 0.06)
        self.close(intercept, 0)
        oxygen = results("nuclear-models", A=17, l=2, n=9)
        self.assertEqual(oxygen["j"], 2.5)
        self.close(oxygen["split"], 5.08, 0.07)

    def test_z_resonance(self):
        for species in (2, 3, 4):
            slope, intercept = journal_fit("standard-model", [
                {"nu": species, "E": e} for e in (89.2, 89.7, 90.2, 90.7, 91.2, 91.7, 92.2, 92.7, 93.2)])
            width = 2 * math.sqrt(intercept / slope)
            self.close((width - 1.744 - 0.252) / 0.167, species, 0.02)
        # Peak and width measured at LEP.
        self.close(float(micro.z_cross_section(micro.Z_MASS, 3)), 41.5, 0.005)
        self.close(micro.z_width(3), 2.495, 0.002)

    def test_muon_pairs(self):
        self.close(micro.pair_cross_section(10, 0.5)[0], 0.8686, 1e-3)
        self.close(micro.pair_cross_section(10, 0)[0] * 4, 0.8686, 2e-3)
        grid = np.linspace(-1, 1, 20001)
        for spin, side in ((0.5, 0.40625), (0, 0.6875)):
            law = micro.angular_law(grid, spin, 1.0)
            self.close(np.trapezoid(law, grid), 1, 1e-6)
            inner = np.abs(grid) <= 0.5
            self.close(np.trapezoid(law[inner], grid[inner]), side, 1e-6)
            self.close(results("qed", spin=spin)["side"], side, 0.05)
        for seed in (1, 2, 3):
            slope, _ = journal_fit("qed", [{"E": e, "seed": seed} for e in (6, 8, 10, 14, 20, 30)])
            self.close(1 / math.sqrt(3 * slope / (4 * math.pi * 389400)), 137.04, 0.012)


if __name__ == "__main__":
    unittest.main()

"""Nuclear experiments agree with independent calculations and conservation laws."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import nuclear as nuc

WORKS = {item.slug: item for item in nuc.EXPERIMENTS}


def run(name, **values):
    return WORKS[f"nuclear.{name}"].run(**values)


class NuclearTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6, absolute=1e-9):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=absolute),
                        f"{value} != {expected}")

    def test_formal_requirements(self):
        for item in nuc.EXPERIMENTS:
            self.assertEqual(experiment_issues(item), [], item.slug)

    def test_rutherford_head_on_and_deflection(self):
        # Closest head-on approach: all the kinetic energy becomes potential.
        r = run("atom", Z=79, E=5, b=0).results
        self.close(r["rmin"], 2 * 79 * 1.43996 / 5)
        self.close(r["theta"], 180)
        self.assertIsNone(r["tan"])
        for z, energy, b in ((79, 5, 20), (13, 8, 3), (47, 3, 90)):
            item = run("atom", Z=z, E=energy, b=b)
            body, t = item.bodies[0], item.time
            x, y, r = body.x, body.y, np.hypot(body.x, body.y)
            self.close(r.min(), item.results["rmin"], 2e-3)
            # Energy and angular momentum from the drawn motion itself.
            vx, vy = np.gradient(x, t, edge_order=2), np.gradient(y, t, edge_order=2)
            k = 2 * z * 1.43996
            far = slice(1, 60)
            v2 = (vx**2 + vy**2)[far] / 299.792**2
            total = 3727.4 * v2 / 2 + k / r[far]
            self.assertLess(np.abs(total / energy - 1).max(), 0.02)
            v0 = 299.792 * math.sqrt(2 * energy / 3727.4)
            momentum = (x * vy - y * vx)[far]
            self.assertLess(np.abs(momentum + b * v0).max(), 0.02 * b * v0)
            # Far from the nucleus the velocity turns by the scattering angle: extrapolate to 1/r = 0
            # through the exact momentum transfer 2v·sin(θ/2) along the axis of symmetry.
            axis = np.array([x[np.argmin(r)], y[np.argmin(r)]]) / r.min()
            expected = math.degrees(math.pi - 2 * math.acos(-axis[0]))
            self.close(item.results["theta"], expected, 2e-2)

    def test_binding_energy(self):
        # Textbook reference points of the semi-empirical formula.
        self.close(float(nuc.weizsacker(56, 26)) / 56, 8.79, 0.01)
        self.close(float(nuc.weizsacker(238, 92)) / 238, 7.57, 0.01)
        self.close(float(nuc.weizsacker(208, 82)) / 208, 7.87, 0.01)
        for a in (27, 125, 209):
            grid = np.linspace(1, a, 200001)
            smooth = nuc.weizsacker(a, grid) - nuc.PAIRING * nuc.pair_of(a, grid) / math.sqrt(a)
            self.close(float(nuc.stable_charge(a)), grid[np.argmax(smooth)], 1e-4)
        # Odd isobars lie on an exact parabola.
        points = [run("binding-energy", A=125, Z=z).results for z in (46, 50, 55, 59)]
        slope, start = np.polyfit([q["dZ"] ** 2 for q in points], [q["B"] for q in points], 1)
        for q in points:
            self.close(q["B"], slope * q["dZ"] ** 2 + start, 1e-9)
        self.close(slope, -(0.711 / 5 + 4 * 23.7 / 125))
        self.assertIsNone(run("binding-energy", A=20, Z=30).results["B"])

    def test_reactor(self):
        for k in (0.996, 1.0005, 1.004):
            item = run("fission-fusion", k=k, life=0.5)
            rho, period = (k - 1) / k, item.results["T"]
            # Inhour equation.
            self.close(rho, 5e-4 / period + 0.0065 / (1 + 0.08 * period), 1e-9)
            # Direct numerical solution of both equations by implicit steps.
            n, c, h = 1.0, 0.0065 / 5e-4 / 0.08, item.time[-1] / 40000
            matrix = np.array([[(rho - 0.0065) / 5e-4, 0.08], [0.0065 / 5e-4, -0.08]])
            step = np.linalg.solve(np.eye(2) - h / 2 * matrix, np.eye(2) + h / 2 * matrix)
            n, c = np.linalg.matrix_power(step, 40000) @ [n, c]
            self.close(item.results["P"], n, 1e-4)
        self.close(run("fission-fusion", k=1.001, delayed=0).results["T"], 1e-4 * 1001, 1e-9)
        steady = run("fission-fusion", k=1.0)
        self.assertIsNone(steady.results["T"])
        self.assertLess(np.abs(steady.curves[0].y - 1).max(), 1e-12)

    def test_decay(self):
        a = run("decays", T=55.6, N0=2000, t=60, seed=3)
        self.assertEqual(a.results, run("decays", T=55.6, N0=2000, t=60, seed=3).results)
        self.assertEqual(a.results["N"] + a.results["D"], 2000)
        self.assertEqual(int((a.clouds[1].x[-1] > -1).sum()), a.results["N"])
        share = 2 ** (-60 / 55.6)
        counts = [run("decays", T=55.6, N0=2000, t=60, seed=s).results["N"] for s in range(1, 31)]
        sigma = math.sqrt(2000 * share * (1 - share))
        self.assertLess(abs(np.mean(counts) - 2000 * share), 4 * sigma / math.sqrt(30))
        self.assertLess(abs(np.std(counts) / sigma - 1), 0.5)
        # Half-life from the logarithm of the count.
        times = np.arange(10, 160, 10)
        logs = [math.log(run("decays", T=55.6, N0=2000, t=t, seed=5).results["N"]) for t in times]
        self.close(-math.log(2) / np.polyfit(times, logs, 1)[0], 55.6, 0.08)

    def test_tracker(self):
        for event, (p, q, m) in enumerate(nuc.TRACKS, 1):
            item = run("detectors", event=event, B=1)
            r = item.results
            # SI: R = p/(eB); one GeV/c is 5.344286e-19 kg·m/s.
            self.close(r["R"], p * 5.344286e-19 / 1.602177e-19, 1e-5)
            self.close(p * math.sqrt((0.299792 * r["t"] / r["l"]) ** 2 - 1), m, 1e-4)
            self.close(r["s"], 1000 / (8 * r["R"]), 0.03)
            x, y = item.bodies[0].x, item.bodies[0].y
            self.assertLess(y[-1] * q, 0)
            self.assertTrue(np.allclose(x**2 + (y + q * r["R"]) ** 2, r["R"] ** 2))
            self.close(np.interp(r["t"], item.time, np.hypot(x, y)), 1, 1e-4)
        self.assertIsNone(run("detectors", event=1, B=4).results["s"])


if __name__ == "__main__":
    unittest.main()

"""Electrodynamics models against direct integration and conservation laws."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import electro_general as eg

ITEMS = {item.slug: item for item in eg.EXPERIMENTS}


def run(name, **values):
    return ITEMS["electro." + name].run(**values)


class ElectroGeneralTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_corners(self):
        for item in eg.EXPERIMENTS:
            self.assertEqual(experiment_issues(item, limit=2), [], item.slug)

    def test_induced_charge_and_pressure_on_the_plane(self):
        q, h = 5e-9, 0.05
        r = np.tan(np.linspace(0, math.pi / 2, 20001)[:-1]) * h
        middle, ring = (r[1:] + r[:-1]) / 2, math.pi * np.diff(r**2)
        sigma = np.array([run("conductors", r=x * 100).results["sigma"] for x in (0, 0.03, 0.1)])
        exact = -q * h / (2 * math.pi * (h**2 + np.array([0, 0.03, 0.1]) ** 2) ** 1.5) * 1e9
        np.testing.assert_allclose(sigma, exact)
        density = -q * h / (2 * math.pi * (h**2 + middle**2) ** 1.5)
        self.close((density * ring).sum(), -q, 1e-3)
        # The electrostatic pressure σ²/2ε₀ pulls the plane with the force of the image.
        force = (density**2 / (2 * eg.EPS0) * ring).sum()
        self.close(run("conductors").results["F"] * 1e-6, force, 1e-4)
        inside = (density * ring)[middle < 0.07].sum() / -q
        self.close(run("conductors", r=7).results["share"], 100 * inside, 1e-2)

    def test_density_is_the_normal_field(self):
        heat = run("conductors", q=-4, h=6).heatmaps[0].values
        step = (heat[0, 100] - 0) / 0.001  # the first row is 1 mm above the plane
        near = run("conductors", q=-4, h=6, r=0.1).results["sigma"] * 1e-9
        self.close(-eg.EPS0 * step, near, 2e-3)

    def test_field_lines_and_equipotentials(self):
        x, y = eg.image_field_line(5, 1.0)
        mx, my = (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2
        near, far = np.hypot(mx, my - 5) ** 3, np.hypot(mx, my + 5) ** 3
        ex, ey = mx / near - mx / far, (my - 5) / near - (my + 5) / far
        dx, dy = np.diff(x), np.diff(y)
        sine = (ex * dy - ey * dx) / np.hypot(ex, ey) / np.hypot(dx, dy)
        self.assertLess(np.abs(sine[2:]).max(), 0.01)
        x, y = eg.image_equipotential(5, 0.1)
        np.testing.assert_allclose(1 / np.hypot(x, y - 5) - 1 / np.hypot(x, y + 5), 0.1, atol=1e-9)

    def test_loop_field_matches_direct_biot_savart(self):
        angle = 2 * math.pi * np.arange(4000) / 4000
        for z, rho in ((0.3, 0.4), (-0.7, 1.3), (1.5, 0.05)):
            apart = np.array([rho - np.cos(angle), -np.sin(angle), 0 * angle + z])
            element = np.array([-np.sin(angle), np.cos(angle), 0 * angle])
            field = (np.cross(element, apart, axis=0) / np.linalg.norm(apart, axis=0) ** 3).mean(axis=1) / 2
            bz, br, _ = eg.loop_field(1.0, np.array(z), np.array(rho))
            self.close(float(bz), field[2], 1e-8)
            self.close(float(br), field[0], 1e-8)
            h = 1e-4
            flux = [float(eg.loop_field(1.0, np.array(z), np.array(rho + s))[2]) for s in (-h, h)]
            self.close((flux[1] - flux[0]) / (2 * h) / rho, float(bz), 1e-5)

    def test_coils(self):
        r = run("biot-savart", R=10, N=100, I=2).results
        self.close(r["B"], eg.MU0 * 100 * 2 / 0.2 * 1000)
        pair = {"kind": 1, "R": 10, "N": 100, "I": 2}
        self.close(run("biot-savart", d=1, **pair).results["B"],
                   (4 / 5) ** 1.5 * eg.MU0 * 100 * 2 / 0.1 * 1000)
        drops = {d: abs(run("biot-savart", d=d, **pair).results["drop"]) for d in (0.8, 1, 1.2)}
        self.assertEqual(min(drops, key=drops.get), 1)
        self.close(drops[1], 100 * 144 / 125 * 0.25**4, 0.1)
        self.close(run("biot-savart", kind=-1).results["B"], 0)
        # Circulation along the whole axis equals μ₀NI.
        s = np.linspace(-300, 300, 600001)
        self.close((0.5 * (1 + s**2) ** -1.5).sum() * (s[1] - s[0]), 1, 1e-4)

    def test_contour_lies_on_the_level(self):
        x, y = np.linspace(-2, 2, 81), np.linspace(-2, 2, 81)
        cx, cy = eg.contour(x, y, np.hypot(*np.meshgrid(x, y)), 1.0)
        radius = np.hypot(cx, cy)
        self.assertLess(np.nanmax(np.abs(radius - 1)), 2e-3)
        length = np.nansum(np.hypot(np.diff(cx), np.diff(cy)))
        self.close(length, 2 * math.pi, 5e-3)

    def test_hysteresis_energy(self):
        for material in eg.MAGNETS:
            for amplitude in (20, 100, 1000, 3000):
                item = run("magnetics", material=material, Hm=amplitude, f=50)
                loss = item.results["W"]
                # Work of the pinning forces: 4κJ for every group of domains.
                saturation, width, coercive = eg.MAGNETS[material]
                k = 2 * coercive * (np.arange(eg.CELLS) + 0.5) / eg.CELLS
                turn = np.maximum(amplitude - k, 0)
                friction = (4 * k * saturation * eg.langevin(turn / width)).mean()
                self.close(loss, friction, 2e-3)
                # Area of the drawn loop, the last full period.
                h, b = item.bodies[0].x[1000:], item.bodies[0].y[1000:]
                area = (h[1:] + h[:-1]) @ np.diff(b) / 2
                self.close(area, loss, 0.02)
                self.close(b[0], b[-1])
                self.close(item.results["P"], loss * 50 / 1000)
                self.assertGreater(item.results["Hc"], 0)
        # Far beyond the pinning fields the coercive field tends to their mean value.
        self.close(run("magnetics", material=1, Hm=3000).results["Hc"], 40, 1e-3)

    def test_pinned_field_matches_step_by_step_friction(self):
        phase = np.linspace(0, 9, 3601)
        h = 100 * np.sin(math.pi / 2 * phase)
        k = np.array([5.0, 40, 90, 150])
        state, steps = np.zeros(4), []
        for value in h:
            state = np.clip(state, value - k, value + k)
            steps.append(state)
        np.testing.assert_allclose(eg.pinned_field(h, phase, 100, k), steps, atol=1e-2)

    def test_rayleigh_law_in_weak_fields(self):
        weak = [run("magnetics", material=2, Hm=x).results["W"] for x in (20, 40)]
        self.assertGreater(weak[1] / weak[0], 7.5)
        self.assertLess(weak[1] / weak[0], 8.5)

    def test_rc_satisfies_equation_and_settles(self):
        item = run("transients", R=10, C=10, pulse=300, E=10)
        t, u, source = item.time, item.curves[0].y, item.curves[2].y
        rate = (u[1:] - u[:-1]) / np.diff(t)
        smooth = source[1:] == source[:-1]
        residual = 100 * rate + (u[1:] + u[:-1]) / 2 - source[:-1]
        self.assertLess(np.abs(residual[smooth]).max(), 2e-3)
        self.close(np.interp(item.results["t_half"], t, u), 5, 1e-3)
        long = eg.capacitor_voltage(np.array([39 * 300 - 1e-6 * 300, 40 * 300 - 1e-6 * 300]), 10, 100, 300)
        self.close(long[0], item.results["umax"], 1e-4)
        self.close(long[1], item.results["umin"], 1e-3)
        swing = item.results["umax"] - item.results["umin"]
        self.close(swing, 10 * math.tanh(300 / 200))
        self.assertIsNone(run("transients", R=50, C=20, pulse=10).results["t_half"])


if __name__ == "__main__":
    unittest.main()

"""School electricity: models against independent integrals and conservation laws."""
import math
import unittest

import numpy as np

from src.model.experiments import electro_school as es
from src.model.experiments.core import STILL

BY_SLUG = {item.slug: item for item in es.EXPERIMENTS}


def run(name, **values):
    return BY_SLUG["electro." + name].run(**values)


class ElectroSchoolTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_coulomb(self):
        # k = 1/(4πε₀): 20 nC and 20 nC at 10 cm.
        expected = 400e-18 / (4 * math.pi * 8.854e-12 * 0.01) * 1000
        self.close(run("coulomb", q1=20, q2=-20, r=10).results["F"], expected, 1e-3)
        self.close(run("coulomb", r=30).results["F"] * 9, run("coulomb", r=10).results["F"])
        self.assertEqual(run("coulomb", q1=0).results["F"], 0)

    def test_wire(self):
        r = run("ohm", rho=0.017, l=100, S=0.1, U=3.4).results
        self.close(r["R"], 17)
        self.close(r["I"], 0.2)
        self.assertIsNone(run("ohm", U=0).results["R"])

    def test_circuits_obey_kirchhoff_and_energy(self):
        for kind in (0, 1):
            r = run("circuits", kind=kind, R1=15, R2=60, U=9).results
            self.close(r["U1"], 15 * r["I1"])
            self.close(r["U2"], 60 * r["I2"])
            self.close(9 * r["I"], r["U1"] * r["I1"] + r["U2"] * r["I2"])
            if kind:
                self.close(r["I1"] + r["I2"], r["I"])
                self.close(9 / r["I"], 12)
            else:
                self.close(r["U1"] + r["U2"], 9)

    def test_magnetic_field_obeys_circulation_and_biot_savart(self):
        # Circulation along a square: around both wires and around the first one only.
        for edge, current in ((14, 5), (6, 12)):
            s = np.linspace(-edge, edge, 40001)
            total = 0
            for i, c in ((12, 0), (-7, 9)):
                total += np.trapezoid(es.wire_field(i, s - c, 0 * s - edge)[0]
                                      - es.wire_field(i, s - c, 0 * s + edge)[0]
                                      + es.wire_field(i, 0 * s + edge - c, s)[1]
                                      - es.wire_field(i, 0 * s - edge - c, s)[1], s)
            self.close(total * 1e-8, 4e-7 * math.pi * current, 1e-5)
        z = np.linspace(-500, 500, 2000001)
        integral = 1e-7 * 10 * np.trapezoid(0.05 / (0.05**2 + z**2) ** 1.5, z)
        self.close(run("magnetic-field").results["B"], integral * 1e6, 1e-5)
        self.close(run("magnetic-field", I2=10).results["B"], 0)

    def test_field_lines_are_level_lines_of_the_vector_potential(self):
        x = np.linspace(-5, 5, 81)
        px, py = es.contours(x**2 + x[:, None] ** 2, x, x, [9.0])
        self.assertLess(np.nanmax(np.abs(np.hypot(px, py) - 3)), 5e-3)
        # Total length of the segments is the circumference.
        self.close(np.nansum(np.hypot(px[1::3] - px[::3], py[1::3] - py[::3])), 6 * math.pi, 2e-3)

    def test_induction(self):
        item = run("induction", v=1.5, N=100, m=0.8)
        emf = item.curves[1].y / 1000
        t = item.time
        z = -0.15 + 1.5 * t
        # Flux from the field of the dipole integrated over the area of one turn.
        rho = (np.arange(4000) + 0.5) * es.COIL / 4000
        s2 = rho**2 + z[:, None] ** 2
        field = 1e-7 * 0.8 * (3 * z[:, None] ** 2 / s2 - 1) / s2**1.5
        flux = (field * 2 * math.pi * rho).sum(axis=1) * es.COIL / 4000
        near = np.abs(z) > 0.01  # the plane through the dipole itself is singular
        expected = -100 * np.gradient(flux, t)
        good = near & np.roll(near, 1) & np.roll(near, -1)
        self.assertLess(np.abs(emf - expected)[good][2:-2].max(), 2e-3 * emf.max())
        self.close(item.results["E"], 1000 * np.abs(emf).max(), 1e-3)
        # The impulse of the EMF is the full change of flux: zero after the passage.
        self.assertLess(abs(np.trapezoid(emf, t)), 1e-12)
        self.close(run("induction", v=2).results["E"], 2 * run("induction", v=1).results["E"])
        self.assertLess(run("induction", pole=1).curves[1].y[200], 0)

    def test_field_is_minus_gradient_of_potential(self):
        h = 0.001

        def phi(x, y):
            return es.ball_field(7, x + 10, y)[0] + es.ball_field(-4, x - 10, y)[0]

        for x, y in ((0, 0), (5, 8), (-25, 3)):
            ex = -(phi(x + h, y) - phi(x - h, y)) / (2 * h / 100)
            ey = -(phi(x, y + h) - phi(x, y - h)) / (2 * h / 100)
            self.close(run("field-potential", q1=7, q2=-4, x=x, y=y).results["E"], math.hypot(ex, ey), 1e-5)
        middle = run("field-potential", q1=5, q2=5, x=0, y=0).results
        self.close(middle["E"], 0)
        self.close(middle["phi"], 2 * 8.99e9 * 5e-9 / 0.1)

    def test_field_lines_end_on_the_other_charge(self):
        lines = run("field-potential", q1=5, q2=-5).lines
        line = lines[1]
        ends = np.hypot(line.x - 10, line.y)
        self.assertLess(np.nanmin(ends), 1.5)

    def test_flux_matches_direct_integration(self):
        n = 400
        u = (np.arange(n) + 0.5) * 2 / n - 1
        for x in (6.0, 15.0):
            # Cube with half-edge 10 cm, 1 nC on the axis: E·n over the six faces.
            a, b = np.meshgrid(10 * u, 10 * u)
            parts = [np.stack([0 * a + s * 10, a, b])[order] for s in (1, -1)
                     for order in ([0, 1, 2], [1, 0, 2], [1, 2, 0])]
            normals = [(axis, s) for s in (1, -1) for axis in (0, 1, 2)]
            out = into = 0
            for point, (axis, s) in zip(parts, normals):
                r = point - np.array([x, 0, 0])[:, None, None]
                flow = (s * r[axis] / (r**2).sum(axis=0) ** 1.5) * (20 / n) ** 2
                out += flow[flow > 0].sum()
                into += flow[flow < 0].sum()
            scale = 1e-9 / (4 * math.pi * es.EPS0)
            r = run("gauss", q=1, R=10, x=x, shape=1).results
            self.close(r["out"], scale * out, 1e-3)
            self.close(r["in"], scale * into, 1e-3)
            # Sphere of the same size.
            c = (np.arange(200000) + 0.5) / 100000 - 1
            cosine = (10 - x * c) * 100 / (100 + x**2 - 20 * x * c) ** 1.5 * 2 * math.pi / 100000
            r = run("gauss", q=1, R=10, x=x, shape=0).results
            self.close(r["out"], scale * cosine[cosine > 0].sum(), 1e-3)
            self.close(r["flux"], scale * cosine.sum() if x < 10 else 0, 1e-3)
        self.assertIsNone(run("gauss", R=10, x=10).results["flux"])

    def test_still_schemes(self):
        self.assertIs(run("gauss").time, STILL)


if __name__ == "__main__":
    unittest.main()

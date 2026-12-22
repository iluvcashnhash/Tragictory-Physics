"""Models of ``mechanics_more`` agree with independent solutions."""
import math
import unittest

import numpy as np

from src.model.experiments import mechanics_more as more
from src.model.experiments.core import G, integrate

BY_FUNCTION = {item.model.__name__: item for item in more.EXPERIMENTS}


def run(name, **values):
    return BY_FUNCTION[name].run(**values)


class MechanicsMoreTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_slide_energy(self):
        free = run("slide", H=2, mu=0, m=3)
        self.assertLess(np.ptp(free.curves[2].y), 1e-9)
        self.close(free.curves[2].y[0], 6 * G)
        self.close(free.results["h2"], 2)
        rough = run("slide", H=2, mu=.2, m=1)
        self.close(rough.results["h2"], 1.2)
        self.close(rough.results["path"], 10)
        self.close(rough.bodies[0].y[rough.bodies[0].x > 2].max(), 1.2, 1e-3)
        # Friction works only on the floor, and the whole energy is spent there.
        x, y = rough.bodies[0].x, rough.bodies[0].y
        floor = np.abs(x) < 2
        self.close(np.abs(np.diff(x))[floor[1:] & floor[:-1]].sum(), 10, .02)
        self.assertLess(rough.curves[2].y[-1], 1e-9)
        self.assertIsNone(run("slide", H=1, mu=.5).results["h2"])

    def test_slide_motion_is_consistent(self):
        """The drawn point moves with the speed of the model and stays on the track."""
        t, x, y, speed = more.slide_motion(3, .1, 16)
        drawn = np.hypot(np.gradient(x, t), np.gradient(y, t))
        self.assertLess(np.abs(drawn - speed)[2:-2].max(), .15)
        # Free descent along the slope: compare with s'' = −g·dy/ds.
        s = integrate(lambda q: np.array([q[1], -G * q[0] / (4 * more.CYCLOID)]),
                      np.array([math.sqrt(8 * more.CYCLOID * 3), 0]), t[:100])
        self.assertLess(np.abs(np.abs(s[:, 1]) - speed[:100]).max(), 1e-6)

    def test_beam(self):
        for x in (0, 1, 2.5):
            r = run("beam", x=x, b=3, m=10, M=8).results
            self.close(r["N1"] + r["N2"], 18 * G)
            # Moments about the second support.
            self.close(r["N1"] * 3, 8 * G * 1 + 10 * G * (3 - x))
        self.close(run("beam", b=3, m=10, M=8).results["edge"], 3.8)
        self.close(run("beam", x=3.8, b=3, m=10, M=8).results["N2"], 18 * G)
        self.assertIsNone(run("beam", x=3.9, b=3, m=10, M=8).results["N1"])
        self.assertIsNone(run("beam", x=0, b=4, m=1, M=1).results["edge"])

    def test_carriage(self):
        calm = run("carriage", a=4, L=.5, beta=1)
        self.close(-calm.curves[0].y[-1], -calm.results["alpha"], 1e-3)
        self.close(calm.results["tan"], 4 / G)
        # Without damping the thread swings symmetrically about the new vertical.
        free = run("carriage", a=5, L=1, beta=0)
        self.close(free.curves[0].y.max(), 2 * free.results["alpha"], 1e-3)
        # Free motion with gravity turned by α conserves energy.
        angle = np.radians(free.curves[0].y - free.results["alpha"])
        rate = np.gradient(angle, free.time)
        energy = rate**2 / 2 - free.results["felt"] * np.cos(angle)
        self.assertLess(np.ptp(energy[3:-3]), .02)
        small = run("carriage", a=.5, L=1, beta=0)
        turns = np.nonzero(np.diff(np.sign(small.curves[0].y - small.results["alpha"])))[0]
        measured = 2 * (small.time[turns[-1]] - small.time[turns[0]]) / (len(turns) - 1)
        self.close(measured, small.results["T"], .01)

    def test_tumbling(self):
        moments = more.principal_moments(more.SIDES[0])
        spin = np.array([.2, 6, 0])
        rates, axes = more.free_rotation(moments, spin, 10, 1500)
        energy, momentum = (moments * rates**2).sum(1), np.linalg.norm(moments * rates, axis=1)
        self.assertLess(np.ptp(energy) / energy[0], 1e-6)
        self.assertLess(np.ptp(momentum) / momentum[0], 1e-6)
        # The angular momentum stays vertical and the axes stay orthonormal.
        space = np.einsum("ti,tij->tj", moments * rates, axes)
        self.assertLess(np.abs(space / momentum[0] - [0, 0, 1]).max(), 1e-5)
        self.assertLess(np.abs(axes @ axes.transpose(0, 2, 1) - np.eye(3)).max(), 1e-5)
        self.assertLess(np.abs(np.linalg.det(axes) - 1).max(), 1e-5)
        # Crossings of zero by ω₂ are separated by the elliptic-integral time.
        t = np.linspace(0, 10, 1500)
        i = np.nonzero(np.diff(np.sign(rates[:, 1])))[0]
        moments_of_turn = t[i] + (t[1] - t[0]) * rates[i, 1] / (rates[i, 1] - rates[i + 1, 1])
        for gap in np.diff(moments_of_turn):
            self.close(gap, more.flip_time(moments, spin), 1e-4)

    def test_tumbling_growth_and_stability(self):
        i1, i2, i3 = more.principal_moments(more.SIDES[0])
        growth = 5 * math.sqrt((i2 - i1) * (i3 - i2) / (i1 * i3))
        first, second = (run("tumbling", tilt=e).results["T"] for e in (.2, .4))
        self.close((first - second) / math.log(2), 2 / growth, 1e-3)
        self.close(run("tumbling", w=10).results["T"] * 2, run("tumbling", w=5).results["T"])
        for axis in (1, 3):
            r = run("tumbling", axis=axis, tilt=1).results
            self.assertIsNone(r["T"])
            self.assertLess(r["dev"], 5)
        self.assertGreater(run("tumbling", axis=2, tilt=1).results["dev"], 170)

    def test_logistic(self):
        self.close(run("logistic", r=4).results["lam"], math.log(2), .01)
        # Multipliers of the fixed point and of the 2-cycle are known exactly.
        self.close(run("logistic", r=2.6).results["lam"], math.log(.6), 1e-3)
        self.close(run("logistic", r=3.2).results["lam"], math.log(abs(4 + 6.4 - 3.2**2)) / 2, 1e-3)
        for r, period in ((2.9, 1), (3.1, 2), (3.5, 4), (3.55, 8), (3.835, 3), (3.9, None), (3, None)):
            self.assertEqual(run("logistic", r=r).results["period"], period)
        # For r = 4 the map has the solution sin²(2ⁿφ).
        phi = math.asin(math.sqrt(.3))
        exact = np.sin(2.0 ** np.arange(20) * phi) ** 2
        self.assertLess(np.abs(run("logistic", r=4, x0=.3).curves[0].y[:20] - exact).max(), 1e-8)

    def test_bifurcation_map(self):
        density = more.bifurcation_map(0)
        column = int((3.2 - 2.5) / 1.5 * 480)
        rows = np.nonzero(density[:, column])[0]
        r = 2.5 + 1.5 * (column + .5) / 480
        root = math.sqrt((r + 1) * (r - 3))
        for value in ((r + 1 - root) / (2 * r), (r + 1 + root) / (2 * r)):
            self.assertIn(int(value * 300), rows)
        self.assertLessEqual(len(rows), 4)


if __name__ == "__main__":
    unittest.main()

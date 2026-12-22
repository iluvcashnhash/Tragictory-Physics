"""Relativity models agree with invariants, geodesic equations and exact integrals."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import relativity as rel
from src.model.experiments.core import integrate
from src.model.experiments.university import elliptic_k
from src.model.lab_analysis import fit_line

BY_SLUG = {item.slug.split(".")[1]: item for item in rel.EXPERIMENTS}


def results(name, **values):
    return BY_SLUG[name].run(**values).results


class RelativityTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_catalogue(self):
        for item in rel.EXPERIMENTS:
            with self.subTest(item.slug):
                self.assertEqual(experiment_issues(item, limit=2), [])

    def test_both_light_pulses_move_with_speed_c(self):
        for beta in (0, .6, .95):
            run = BY_SLUG["postulates"].run(beta=beta, arm=1.5)
            for body in run.bodies:
                speed = np.hypot(np.diff(body.x), np.diff(body.y)) / np.diff(run.time)
                # A few intervals contain a reflection.
                self.assertLess(np.sort(np.abs(speed / rel.LIGHT - 1))[-9], 1e-9)
            self.close((run.results["T0"] / run.results["T"]) ** 2, 1 - beta**2)

    def test_lorentz_boost(self):
        r = results("lorentz", beta=.6, x=4, t=2)
        self.close(r["x1"], 1.25 * (4 - 1.2))
        self.close(r["t1"], 1.25 * (2 - 2.4))
        self.close(r["t1"] ** 2 - r["x1"] ** 2, r["s2"])
        back = rel.boost(-.6, r["x1"], r["t1"])
        self.close(back[0], 4)
        self.close(back[1], 2)
        # The green points lie on the primed axes: t′ = 0 and x′ = 0.
        run = BY_SLUG["lorentz"].run(beta=.6, x=4, t=2)
        on_x, on_t = run.bodies[1:]
        self.close(rel.boost(.6, on_x.x[0], on_x.y[0])[1], 0)
        self.close(rel.boost(.6, on_t.x[0], on_t.y[0])[0], 0)
        self.close(rel.boost(.6, on_t.x[0], on_t.y[0])[1], r["t1"])

    def test_energy_and_momentum(self):
        for beta in (.01, .5, .99):
            r = results("relativistic-energy", beta=beta, particle=938.272)
            self.close(r["E"] ** 2 - r["p"] ** 2, 938.272**2)
            self.close(r["p"] / r["E"], beta)
        slow = results("relativistic-energy", beta=.01)
        self.close(slow["K"], slow["K0"], 1e-4)
        # Work of the force: dE = v·dp.
        beta = np.linspace(0, .9, 20001)
        momentum = beta / np.sqrt(1 - beta**2) * rel.ELECTRON
        work = ((beta[1:] + beta[:-1]) / 2 * np.diff(momentum)).sum()
        self.close(results("relativistic-energy", beta=.9)["K"], work, 1e-6)

    def test_constant_force(self):
        run = BY_SLUG["relativistic-dynamics"].run(field=1, t=5)
        r, t = run.results, run.time
        rate = rel.LIGHT / rel.ELECTRON
        # dv/dt = a·(1 − v²)^(3/2), dx/dt = v, dτ/dt = √(1 − v²), integrated numerically.
        path = integrate(lambda s: np.array([rate * (1 - s[0] ** 2) ** 1.5, rel.LIGHT * s[0],
                                             math.sqrt(1 - s[0] ** 2)]), np.zeros(3), t)
        self.close(r["beta"], path[-1, 0], 1e-7)
        self.close(r["x"], path[-1, 1], 1e-7)
        self.close(r["tau"], path[-1, 2], 1e-7)
        self.close(r["K"], (1 / math.sqrt(1 - r["beta"] ** 2) - 1) * rel.ELECTRON)
        times = np.array([1, 2, 3, 5, 10])
        fit = fit_line(1 / times**2, [results("relativistic-dynamics", field=1, t=k)["beta"] ** -2 for k in times])
        self.close(fit.intercept, 1)
        self.close(fit.slope, 1 / rate**2)

    def test_orbit_satisfies_geodesic_equation(self):
        # u″ + u = 1/(2ℓ²) + 3u²/2 for u = 1/r in units of the gravitational radius.
        latus, e = 6, .5
        ell2 = latus**2 / (2 * latus - 3 - e**2)
        run = BY_SLUG["schwarzschild"].run(p=latus, e=e)
        angle = np.unwrap(np.arctan2(run.bodies[0].y, run.bodies[0].x))
        radius = np.hypot(run.bodies[0].x, run.bodies[0].y)
        grid = np.linspace(0, angle[-1], 8000)
        path = integrate(lambda s: np.array([s[1], 1 / (2 * ell2) + 1.5 * s[0] ** 2 - s[0]]),
                         np.array([(1 + e) / latus, 0]), grid)
        self.assertLess(np.abs(np.interp(angle, grid, path[:, 0]) - 1 / radius).max(), 1e-4)

    def test_orbit_conserves_energy_and_momentum(self):
        latus, e = 6, .5
        ell2 = latus**2 / (2 * latus - 3 - e**2)
        run = BY_SLUG["schwarzschild"].run(p=latus, e=e)
        x, y, t = run.bodies[0].x, run.bodies[0].y, run.time
        r = np.hypot(x, y)
        spin = np.gradient(np.unwrap(np.arctan2(y, x)), t)
        # r²·dφ/dt / (1 − 1/r) = ℓ/ε, and ε² = (1 − 1/r)(1 + ℓ²/r²) at the turning point.
        energy2 = (1 - 1 / r[0]) * (1 + ell2 / r[0] ** 2)
        ratio = r**2 * spin / (1 - 1 / r)
        self.assertLess(np.abs(ratio[5:-5] / math.sqrt(ell2 / energy2) - 1).max(), 2e-3)

    def test_precession(self):
        for latus, e in ((5, .3), (15, .5), (60, .8)):
            # Exact value through the complete elliptic integral.
            k = math.sqrt(2 * e / (latus - 3 + e))
            exact = 4 * elliptic_k(k) / math.sqrt(1 - (3 - e) / latus) - 2 * math.pi
            self.close(results("schwarzschild", p=latus, e=e)["dphi"], math.degrees(exact), 1e-5)
        weak = results("schwarzschild", p=60, e=.5)["dphi"]
        self.close(weak, 540 / 60, .05)
        self.assertGreater(weak, 540 / 60)
        self.assertIsNone(results("schwarzschild", e=0)["dphi"])

    def test_chirp_follows_energy_balance(self):
        m1, m2 = 36 * rel.SUN_TIME, 29 * rel.SUN_TIME

        def separation(ms):
            return results("gravitational-waves", tau=ms)["a"] / rel.LIGHT_KM
        a, h = separation(200), 10
        # −dE/dt = P with E = −m₁m₂/2a and P = 32·(m₁m₂)²(m₁+m₂)/5a⁵ (G = c = 1).
        rate = (separation(200 - h) - separation(200 + h)) / (2 * h / 1000)
        self.close(-m1 * m2 / (2 * a**2) * rate, 32 / 5 * (m1 * m2) ** 2 * (m1 + m2) / a**5, 2e-3)
        # Kepler's third law with the frequency of the wave doubled.
        f = results("gravitational-waves", tau=200)["f"]
        self.close((math.pi * f) ** 2 * a**3, m1 + m2)
        self.assertIsNone(results("gravitational-waves", m1=50, m2=50, tau=10)["f"])

    def test_wave_phase_matches_frequency_and_amplitude(self):
        run = BY_SLUG["gravitational-waves"].run(m1=30, m2=30, D=400, tau=300)
        wave, t = run.curves[0].y, run.time
        zeros = t[1:][np.diff(np.sign(wave)) != 0]
        middle = np.argmin(np.abs(zeros + .3))
        measured = 1 / (zeros[middle + 1] - zeros[middle - 1])
        self.close(measured, run.results["f"], .02)
        # h = 4μa²Ω²/D for an observer on the axis (G = c = 1).
        a = run.results["a"] / rel.LIGHT_KM
        omega = math.pi * run.results["f"]
        distance = 400 * rel.MEGAPARSEC / rel.LIGHT_KM
        self.close(run.results["h"] * 1e-21, 4 * 15 * rel.SUN_TIME * a**2 * omega**2 / distance)
        slope = math.log(results("gravitational-waves", tau=100)["f"]
                         / results("gravitational-waves", tau=400)["f"]) / math.log(1 / 4)
        self.close(slope, -3 / 8)


if __name__ == "__main__":
    unittest.main()

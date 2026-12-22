"""Models of the advanced optics, relativity and quantum batch agree with independent results."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import waves_quanta as w
from src.model.lab_analysis import fit_line, transform

BY_SLUG = {item.slug: item for item in w.EXPERIMENTS}


def results(slug, **values):
    return BY_SLUG[slug].run(**values).results


def journal(slug, key, values, **fixed):
    """Follow the steps: vary one parameter and fit the suggested graph."""
    item = BY_SLUG[slug]
    (kx, fx), (ky, fy) = item.axes
    rows = [item.defaults() | fixed | {key: v} for v in values]
    rows = [row | item.model(row).results for row in rows]
    return fit_line([transform(fx, r[kx]) for r in rows], [transform(fy, r[ky]) for r in rows])


class WavesQuantaTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9), f"{value} != {expected}")

    def test_every_corner_and_text(self):
        for item in w.EXPERIMENTS:
            with self.subTest(slug=item.slug):
                self.assertEqual(experiment_issues(item, limit=5), [])
                self.assertTrue(150 <= len(item.scene) <= 450)
                self.assertTrue(150 <= len(item.idea) <= 450)
                self.assertTrue(250 <= len(item.explanation) <= 700)

    def test_two_lenses(self):
        slug = "optics.geometric-matrix"
        fit = journal(slug, "L", (14, 15, 16, 18, 20))
        self.close(fit.slope, 0.00625)
        self.close(fit.intercept, -0.075)
        for f1, f2, gap in ((20, -8, 15), (20, 10, 5), (13, 25, 7)):
            r = results(slug, F1=f1, F2=f2, L=gap)
            # Two successive applications of the thin lens formula.
            image = f1 - gap
            self.close(1 / r["s"], 1 / f2 + 1 / image)
            self.close(r["F"], -2 / (r["theta"] / 1000))
        self.assertIsNone(results(slug, L=12)["F"])

    def test_laser(self):
        slug = "optics.lasers"
        fit = journal(slug, "P", (3, 5, 7, 9, 12))
        self.close(-fit.intercept / fit.slope, 15 * (0.04 + math.log(1 / 0.94)))
        self.assertEqual(results(slug, P=1)["out"], 0)
        best = max(np.arange(0.8, 0.99, 0.02), key=lambda r: results(slug, P=10, R=r)["out"])
        self.close(best, 0.88)

    def test_laser_transient(self):
        t = np.linspace(0, 1500, 1501)
        life = 0.02
        n, s = w.laser_spikes(4, life, t, 20)
        self.close(n[-1], 1, 1e-3)
        self.close(s[-300:].mean(), 3, 1e-2)
        # Threshold is reached at τ·ln(r/(r − 1)); light stays negligible before it.
        reach = w.UPPER_LIFE * math.log(4 / 3)
        self.assertLess(abs(t[np.argmax(n >= 1)] - reach), 1.5)
        self.assertLess(s[:60].max(), 1e-3)
        # Small oscillations have the period 2π√(τ·τc/(r − 1)).
        tail = s[600:900] - 3
        crossings = np.flatnonzero((tail[:-1] < 0) & (tail[1:] >= 0))
        period = np.diff(crossings).mean()
        self.close(period, 2 * math.pi * math.sqrt(w.UPPER_LIFE * life / 3), 0.02)

    def test_second_harmonic(self):
        slug = "optics.nonlinear-optics"
        omega, n = 2 * math.pi * w.C / 1.064e-6, 1.65
        eta0 = 2 * omega**2 * 4e-24 * 1e-4 * 1e10 / (w.EPS0 * w.C**3 * n**3)
        for intensity in (1, 10, 200):
            self.close(results(slug, L=10, dk=0, I=intensity)["eta"] / 100,
                       math.tanh(math.sqrt(eta0 * intensity)) ** 2, 1e-6)
        for length in (1, 3, 5):
            half = length / 2
            self.close(results(slug, L=length, dk=1, I=1)["eta"] / 100,
                       eta0 * (length / 10) ** 2 * (math.sin(half) / half) ** 2, 0.02)
        path = np.abs(w.shg_amplitudes(0.2, 1.3, np.linspace(0, 20, 801))) ** 2
        self.assertLess(np.abs(path.sum(axis=1) - 1).max(), 1e-6)
        self.close(journal(slug, "L", (2, 4, 6, 8, 10)).slope, 0.045, 0.02)
        self.assertIsNone(results(slug, dk=0)["Lc"])

    def test_twins(self):
        slug = "relativity.minkowski"
        fit = journal(slug, "V", (-0.8, -0.6, -0.3, 0))
        self.close(fit.slope, 1)
        self.close(fit.intercept, 100)
        for frame in (-0.8, 0, 0.5):
            self.close(results(slug, V=frame, beta=0.8)["tau"], 6)
            # Uniform change of velocity: mean of √(1 − β²u²) over u from 0 to 1.
            smooth = 5 * (math.sqrt(1 - 0.64) + math.asin(0.8) / 0.8)
            self.close(results(slug, V=frame, beta=0.8, turn=100)["tau"], smooth, 1e-5)

    def test_equivalence(self):
        slug = "relativity.equivalence"
        fit = journal(slug, "h", (10, 22.5, 50, 75, 100))
        self.close(fit.slope * 1e-15 * w.C**2, 9.8)
        self.close(results(slug, mode=0)["shift"], results(slug, mode=1)["shift"])
        self.assertEqual(results(slug, mode=2)["shift"], 0)
        # Doppler shift between a source at the floor and the ceiling of a rocket, solved exactly
        # for the emission of two crests; units h = c = 1, small acceleration.
        a, dt = 1e-3, 1e-3

        def arrival(t0):
            floor = (math.sqrt(1 + (a * t0) ** 2) - 1) / a
            return self.ceiling(a / (1 + a), floor, t0)  # Rindler acceleration of the ceiling
        first, second = arrival(0.0), arrival(dt)
        self.close(1 - dt / (second - first), a, 0.01)

    @staticmethod
    def ceiling(accel, start, t0):
        """Proper time at which light from (t0, start) reaches the accelerated ceiling."""
        low, high = t0, t0 + 3
        for _ in range(100):
            t = (low + high) / 2
            place = 1 + (math.sqrt(1 + (accel * t) ** 2) - 1) / accel
            low, high = (t, high) if start + t - t0 < place else (low, t)
        return math.asinh(accel * low) / accel

    def test_matter_ball(self):
        slug = "relativity.einstein-equations"
        unit = 2 * math.pi * w.GRAVITY * 1e9 * 100
        moments = (0.1, 0.15, 0.2, 0.25, 0.3)
        for pressure, factor in ((0, 1), (1 / 3, 2), (-1, -2)):
            self.close(journal(slug, "t", moments, w=pressure).slope, unit * factor, 0.04)
        t = np.linspace(0, 0.6, 121)
        # Radiation and vacuum: closed solutions of the Friedmann equations started from rest.
        rate = 8 * math.pi * w.GRAVITY * 2e9 / 3
        self.assertLess(np.abs(w.ball_axes(2e9, 1 / 3, 0, t)[:, 0] - np.sqrt(1 - rate * t**2)).max(), 1e-5)
        self.assertLess(np.abs(w.ball_axes(2e9, -1, 0, t)[:, 0] - np.cosh(math.sqrt(rate) * t)).max(), 1e-6)
        tide = results(slug, rho=0, tide=1, t=0.1)
        self.close(tide["loss"], 100 * 0.1**4 / 2, 0.01)
        self.close(tide["shape"], math.cosh(math.sqrt(2) * 0.1) / math.cos(0.1), 1e-6)

    def test_light_pressure(self):
        slug = "quantum.photons"
        for reflect in (0, 1):
            slope = journal(slug, "P", (10, 20, 30, 40, 50), rho=reflect).slope
            self.close((1 + reflect) / (slope * 1e-9), w.C)
        red, green = results(slug, wave=1064), results(slug, wave=530)
        self.close(red["F"], green["F"])
        self.close(green["N"] * 1e18 * 2 * w.H / 530e-9 * 1e9, green["F"])

    def test_moseley(self):
        slug = "quantum.many-electron"
        fit = journal(slug, "Z", (13, 20, 26, 29, 42, 47))
        self.close(fit.slope, math.sqrt(0.0136057 * 0.75), 0.02)
        self.assertLess(abs(-fit.intercept / fit.slope - 1.27), 0.1)
        self.assertIsNone(results(slug, Z=29, U=8)["E"])
        self.assertIsNotNone(results(slug, Z=29, U=9)["E"])
        for z, (_, alpha, beta, edge, shells) in w.ANODES.items():
            self.assertEqual(sum(shells), z)
            self.assertTrue(alpha < beta < edge)

    def test_spin(self):
        slug = "quantum.angular-momentum-quantum"
        fit = journal(slug, "alpha", range(0, 181, 30))
        self.assertLess(abs(fit.slope - 0.5), 0.01)
        self.assertLess(abs(fit.intercept - 0.5), 0.01)
        for angle in range(0, 181, 15):
            # Rotation operator exp(−iα·σy/2) applied to the state «up».
            up = np.array([math.cos(math.radians(angle) / 2), math.sin(math.radians(angle) / 2)])
            tilted = np.array([[math.cos(math.radians(angle)), math.sin(math.radians(angle))],
                               [math.sin(math.radians(angle)), -math.cos(math.radians(angle))]])
            chance = (1 + np.array([1, 0]) @ tilted @ [1, 0]) / 2
            self.close(up[0] ** 2, chance)
            share = results(slug, alpha=angle)["w"]
            self.assertLess(abs(share - chance), 4 * math.sqrt(max(chance * (1 - chance), 1e-9) / 9000) + 1e-9)
        self.assertLess(abs(results(slug, alpha=90, third=1)["w3"] - 0.5), 0.03)
        self.assertIsNone(results(slug, alpha=180, third=1)["w3"])

    def test_condensate(self):
        slug = "condensed.superfluidity"
        fit = journal(slug, "T", (60, 100, 140, 160, 180, 200))
        critical = (-1 / fit.slope) ** (1 / 3)
        self.close(fit.intercept, 1)
        self.close(critical, 0.94 * w.HBAR * 2 * math.pi * 100 * 1e5 ** (1 / 3) / w.KB * 1e9, 1e-3)
        self.assertEqual(results(slug, T=300)["share"], 0)
        # Direct sum over the levels of the trap: occupied excited states at µ → 0.
        n = np.arange(1, 4000)
        step = w.HBAR * 2 * math.pi * 100 / (w.KB * 140e-9)
        excited = ((n + 1) * (n + 2) / 2 / np.expm1(n * step)).sum()
        self.assertLess(abs(1 - excited / 1e5 - results(slug, T=140)["share"]), 0.03)

    def test_picture_contains_all_atoms(self):
        # The Bose cloud is a sum of Gaussians of width σ/√k; the frame cuts off their edges.
        k = np.arange(1, 400)
        for temperature in (140, 250):
            run = BY_SLUG["condensed.superfluidity"].run(T=temperature)
            depth = -np.log1p(-np.clip(run.heatmaps[0].values[-1], 0, 1 - 1e-15))
            atoms = depth.sum() * (2.5e-6) ** 2 / w.CROSS_SECTION / 1e5
            width = math.sqrt(w.KB * temperature * 1e-9 / w.RUBIDIUM * ((200 * math.pi) ** -2 + 0.02**2)) * 1e6
            weight = w.fugacity(temperature / 209.507) ** k / k**3.0
            seen = [math.erf(125 / width * math.sqrt(n / 2)) * math.erf(250 / width * math.sqrt(n / 2)) for n in k]
            share = run.results["share"]
            self.close(atoms, share + (1 - share) * (weight * seen).sum() / weight.sum(), 2e-3)


if __name__ == "__main__":
    unittest.main()

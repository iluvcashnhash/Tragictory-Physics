"""Exchange, relaxation, circuits and field experiments against independent results."""
import math
import unittest

import numpy as np

from src.model.experiments import fields as fl
from src.model.experiments.core import integrate
from src.model.lab_analysis import fit_line, transform

BY_SLUG = {item.slug: item for item in fl.EXPERIMENTS}


def results(slug, **values):
    return BY_SLUG[slug].run(**values).results


def journal(slug, key, places, axes=None, **values):
    """Follow the steps: change one slider and fit the suggested graph."""
    (x, tx), (y, ty) = axes or BY_SLUG[slug].axes
    rows = [values | {key: place} | results(slug, **values, **{key: place}) for place in places]
    return fit_line([transform(tx, row[x]) for row in rows], [transform(ty, row[y]) for row in rows])


class FieldsTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_explanations(self):
        self.assertEqual(len(BY_SLUG), 10)
        for item in fl.EXPERIMENTS:
            for text, low, high in ((item.scene, 150, 450), (item.idea, 150, 450), (item.explanation, 250, 700)):
                self.assertTrue(low <= len(text) <= high, (item.slug, len(text)))

    def test_adsorption_isotherm(self):
        pressures = (5, 8, 10, 15, 20, 30, 50)
        fit = journal("thermal.grand-ensemble", "p", pressures, T=80, eps=100)
        self.close(fit.slope, 18.9, .01)
        self.close(fit.intercept, 1, .01)
        self.close(fl.half_pressure(80, .1 * fl.CHARGE), 18.8e3, .002)
        self.close(journal("thermal.grand-ensemble", "p", (30, 50, 80, 100), T=90, eps=100).slope, 127, .02)

    def test_adsorption_chemical_potential_and_fluctuations(self):
        r = results("thermal.grand-ensemble", T=80, p=20, eps=100)
        # μ of an ideal gas, kT ln(nλ³), from the momentum integral of one atom.
        kt = 1.380649e-23 * 80
        wave = 6.62607015e-34 / math.sqrt(2 * math.pi * 39.948 * 1.66053907e-27 * kt)
        self.close(r["mu"], kt * math.log(20e3 / kt * wave**3) / 1.602176634e-22)
        # ⟨ΔN²⟩ = kT ∂⟨N⟩/∂μ, the derivative being taken between two pressures.
        near, far = (results("thermal.grand-ensemble", T=80, p=p, eps=100) for p in (17, 23))
        slope = 200 * (far["theta"] - near["theta"]) / (far["mu"] - near["mu"])
        self.close(r["var"], kt / 1.602176634e-22 * slope, .06)

    def test_relaxation_time_and_viscosity(self):
        moments = (.1, .2, .3, .4, .5, .6)
        for p, slope in ((100, -4.41), (50, -2.2)):
            fit = journal("thermal.kinetics", "t", moments, gas=1, p=p, T=300)
            self.close(fit.slope, slope, .01)
            self.close(-p / fit.slope, 22.7, .001)  # kPa·ns = μPa·s, table value for argon

    def test_velocity_distribution(self):
        v, h = np.linspace(-8, 8, 401, retstep=True)
        across = np.arange(.01, 8, .02)
        f = fl.beams(v[:, None], across[None, :])
        weight = 2 * math.pi * across * .02 * h
        self.close((f * weight).sum(), 1, 1e-3)
        self.close((f * weight * (v[:, None]**2 + across**2)).sum(), 3, 1e-3)
        # Separate beams: S₀ − S = (3/2) ln 10 − ln 2.
        self.close(float(fl.entropy_deficit(1)[0]), 1.5 * math.log(10) - math.log(2), 1e-3)
        lack = fl.entropy_deficit(np.linspace(1, 0, 40))
        self.assertTrue((np.diff(lack) < 0).all())
        self.assertAlmostEqual(lack[-1], 0)
        self.close(float(np.divide(*fl.entropy_deficit([.002, .001]))), 4, .05)

    def test_bridge_equations(self):
        for u, r1, r2, r3, r4 in ((6, 100, 200, 100, 150), (12, 50, 10, 300, 180), (2, 200, 500, 50, 120)):
            i1, i2, i3, i4, ig = fl.bridge_currents(u, r1, r2, r3, r4)
            # Independent route: three loop currents (battery loop, upper and lower triangles).
            g = fl.GALVANOMETER
            matrix = [[r3 + r4, -r3, -r4], [-r3, r1 + g + r3, -g], [-r4, -g, r2 + r4 + g]]
            whole, left, right = np.linalg.solve(matrix, [u, 0, 0])
            for value, expected in zip((i1, i2, i3, i4, ig), (left, right, whole - left, whole - right, left - right)):
                self.close(value, expected)
            heat = i1**2 * r1 + i2**2 * r2 + i3**2 * r3 + i4**2 * r4 + ig**2 * g
            self.close(heat, u * (i1 + i3))

    def test_bridge_balance(self):
        for sample, (_, unknown) in enumerate(fl.SAMPLES):
            points = []
            for r3 in (50, 60, 75, 100, 150, 200):
                r2 = 100 * unknown / r3
                self.assertEqual(r2 % 5, 0)
                for u in (6, 12):
                    r = results("electro.kirchhoff", sample=sample, U=u, R1=100, R2=r2, R3=r3)
                    self.assertEqual(r["IG"], 0)
                points.append((1 / r3, r2))
            self.close(fit_line(*zip(*points)).slope, 100 * unknown)

    def test_faraday_constant(self):
        for metal, molar, valence in ((0, 63.546, 2), (1, 107.868, 1), (2, 58.693, 2)):
            fit = journal("electro.media-current", "t", (10, 20, 30, 40, 50, 60), metal=metal, I=1)
            self.close(molar / valence / fit.slope, 6.02214076e23 * 1.602176634e-19)
            self.assertAlmostEqual(fit.intercept, 0)
        r = results("electro.media-current", metal=0, I=2, t=15)
        self.close(r["q"], 1800)
        self.close(r["m"], .593, 1e-3)

    def test_dielectric_shapes(self):
        for shape, factor in enumerate((1, .5, 1 / 3, 0)):
            fit = journal("electro.dielectrics", "eps", (1, 3, 5, 7, 10, 15, 20), shape=shape)
            self.assertAlmostEqual(fit.slope, factor)
            self.assertAlmostEqual(fit.intercept, 1 - factor)

    def test_dielectric_boundary_conditions(self):
        for shape in (1, 2):
            for angle in np.linspace(.1, 3, 9):
                c, s = math.cos(angle), math.sin(angle)
                (ix, iy), (ox, oy) = (fl.polarised_field(shape, 7, r * c, r * s) for r in (1 - 1e-9, 1 + 1e-9))
                self.close(float(ox * c + oy * s), 7 * float(ix * c + iy * s), 1e-6)  # normal D
                self.close(float(-ox * s + oy * c), float(-ix * s + iy * c), 1e-6)  # tangential E
            # The outer field has neither sources nor vortices.
            h, x, y = 1e-4, 1.3, .7
            f = lambda dx, dy: np.array(fl.polarised_field(shape, 7, x + dx, y + dy), float)
            dx, dy = (f(h, 0) - f(-h, 0)) / 2 / h, (f(0, h) - f(0, -h)) / 2 / h
            around = f(0, 0)[1] / y if shape == 2 else 0  # third axis of a body of revolution
            self.assertAlmostEqual(dx[0] + dy[1] + around, 0, 5)
            self.assertAlmostEqual(dx[1] - dy[0], 0, 5)

    def test_displacement_current(self):
        for place in (0, 1):
            fit = journal("electro.maxwell-equations", "r", (6, 7, 8, 9, 10, 12), place=place, a=5, I=100)
            self.close(fit.slope, 2000, 1e-6)
        inner = journal("electro.maxwell-equations", "r", (1, 2, 3, 4, 5), (("r", "x"), ("B", "x")),
                        place=1, a=5, I=100)
        self.close(inner.slope, 80)
        self.assertAlmostEqual(inner.intercept, 0, 4)
        for a, f in ((5, 1), (8, 7)):
            e0 = results("electro.maxwell-equations", a=a, f=f, I=100)["E0"] * 1e3
            self.close(2 * math.pi * f * 1e6 * fl.EPS0 * e0 * math.pi * (a / 100)**2, .1)

    def test_coaxial_energy_flow(self):
        fit = journal("electro.poynting", "r", (2, 2.5, 3, 4, 6, 9), U=100, R=50, a=1, b=10)
        self.close(fit.slope * 2 * math.pi * math.log(10), 200)
        nodes, weights = np.polynomial.legendre.leggauss(12)
        for pole in (0, 1):
            total = sum(w * 2 * results("electro.poynting", U=300, R=75, a=1, b=5, r=3 + 2 * x, pole=pole)["S"]
                        * 2 * math.pi * (3 + 2 * x) for x, w in zip(nodes, weights))
            self.close(total, 300**2 / 75, 1e-4)
        r = results("electro.poynting", U=100, R=50, a=1, b=10, r=4)
        energy = fl.EPS0 * (r["E"] * 1e3)**2 / 2 + fl.MU0 * r["H"]**2 / 2
        self.close(r["S"] * 1e6 / energy / fl.C, r["speed"], 1e-6)
        self.close(results("electro.poynting", R=138, a=1, b=10)["speed"], 1, 1e-6)
        for outside in (.5, 12):
            self.assertEqual(results("electro.poynting", a=1, b=10, r=outside)["S"], 0)

    def test_aharonov_bohm(self):
        fit = journal("electro.gauge", "B", (-1, -.5, 0, .5, 1), R=2)
        self.close(math.pi * 2e-6**2 / (fit.slope * 1e3), 4.135667696e-15)
        self.close(fit.slope, 3.04, 1e-3)
        plain, shifted = (results("electro.gauge", B=1, R=2, chi=chi) for chi in (0, 1))
        self.close(shifted["up"] - plain["up"], 1)
        self.close(shifted["N"], plain["N"])
        # rot A is B inside and zero outside, with any gauge term.
        h = 1e-9
        for x, y, field in ((.5e-6, .3e-6, 1e-3), (3e-6, -1e-6, 0)):
            a = lambda dx, dy: np.array(fl.solenoid_potential(x + dx, y + dy, 1e-3 * math.pi * 4e-12, 2e-6, 1e-9), float)
            curl = (a(h, 0) - a(-h, 0))[1] / 2 / h - (a(0, h) - a(0, -h))[0] / 2 / h
            self.assertAlmostEqual(curl, field, 8)

    def test_field_transformation(self):
        e, by, bz, beta = 1.3, .4, .9, -.7
        gamma = 1 / math.sqrt(1 - beta**2)
        # Tensor F^{μν} of the lesson in units of E, transformed index by index.
        tensor = np.array([[0, 0, -e, 0], [0, 0, -bz, by], [e, bz, 0, 0], [0, -by, 0, 0]])
        boost = np.eye(4)
        boost[:2, :2] = [[gamma, -gamma * beta], [-gamma * beta, gamma]]
        moved = boost @ tensor @ boost.T
        ey1, ez1, by1, bz1 = fl.boosted(e, by, bz, beta)
        for value, expected in ((ey1, moved[2, 0]), (ez1, moved[3, 0]), (by1, moved[1, 3]), (bz1, moved[2, 1])):
            self.close(value, expected)

    def test_field_invariants(self):
        speeds = (-.6, -.3, 0, .3, .6, .8, .9)
        for angle in (90, 45, 0):
            fit = journal("electro.covariant", "beta", speeds, E=.9, cB=1.5, angle=angle)
            self.close(fit.slope, 1)
            self.close(fit.intercept, .81 - 2.25)
        self.assertEqual(results("electro.covariant", beta=.6)["E1"], 0)
        self.close(results("electro.covariant", beta=.6)["cB1"], 1.2)
        self.assertEqual(results("electro.covariant", E=1.5, cB=.9, beta=.6)["cB1"], 0)

    def test_oscillator_frequencies(self):
        for resonance, plasma, loss in ((12, 13, .5), (0, 6, .1)):
            fit = journal("electro.macroscopic-media", "w", (2, 3, 4, 5, 6, 7, 8), w0=resonance, wp=plasma, g=loss)
            self.close(1 / math.sqrt(-fit.slope), plasma, .002)
            self.assertAlmostEqual(math.sqrt(abs(fit.intercept / fit.slope)), resonance, delta=.11)

    def test_oscillator_equation_of_motion(self):
        omega, resonance, plasma, loss = 1.3, 1.0, .8, .4
        time = np.linspace(0, 40 * 2 * math.pi / omega, 8001)
        state = integrate(lambda s: np.array([s[1], math.cos(s[2]) - loss * s[1] - resonance**2 * s[0], omega]),
                          np.zeros(3), time)
        last = time >= time[-1] - 2 * math.pi / omega - 1e-9
        t, x = time[last][:-1], state[last, 0][:-1]
        response = 2 * np.mean(x * np.exp(1j * omega * t))
        self.close(abs(1 + plasma**2 * response - fl.permittivity(omega, resonance, plasma, loss)) + 1, 1, 1e-4)

    def test_energy_balance_at_the_surface(self):
        r = results("electro.macroscopic-media", w=11, w0=12, wp=13, g=.5)
        index = complex(r["n"], r["kappa"])
        self.close(1 - r["refl"] / 100, r["n"] * abs(2 / (1 + index))**2)
        self.close(r["n"]**2 - r["kappa"]**2 - 1, r["chi"])
        metal = [results("electro.macroscopic-media", w=w, w0=0, wp=6, g=.1)["refl"] for w in (3, 8)]
        self.close(metal[0], 96.2, .002)
        self.close(metal[1], 4.15, .002)


if __name__ == "__main__":
    unittest.main()

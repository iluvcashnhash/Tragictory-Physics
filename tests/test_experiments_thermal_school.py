"""Heat and molecular models agree with balance equations and exact solutions."""
import math
import unittest

import numpy as np

from src.model.experiment_check import experiment_issues
from src.model.experiments import thermal_school as school

WORKS = {item.slug.split(".")[1]: item for item in school.EXPERIMENTS}


class ThermalSchoolTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9), f"{value} != {expected}")

    def test_every_corner(self):
        for item in school.EXPERIMENTS:
            with self.subTest(item.slug):
                self.assertEqual(experiment_issues(item, limit=2), [])

    def test_brownian_square_grows_linearly(self):
        work = WORKS["brownian"]
        # Known value: water at 20 °C has a viscosity of 1.00 mPa·s.
        self.close(school.water_viscosity(20), 1.00e-3, 0.01)
        diffusion = 1.380649e-23 * 293.15 / (6 * math.pi * school.water_viscosity(20) * 0.5e-6) * 1e12
        mean = {t: np.mean([work.run(r=.5, T=20, t=t, seed=s).results["r2"] for s in range(1, 11)])
                for t in (30, 120)}
        for t, value in mean.items():
            self.close(value, 4 * diffusion * t, 0.03)
        self.assertEqual(work.run().results, work.run().results)
        run = work.run(r=.5, t=60)
        self.assertLess(abs(run.clouds[0].x[-1].mean()), 4 * math.sqrt(2 * diffusion * 60 / 299))

    def test_rod_solves_heat_equation(self):
        share, moments = np.linspace(0, 1, 101), np.linspace(0.02, 0.3, 2801)
        u = school.rod_profile(share, moments)
        rate = np.gradient(u, moments, axis=0)[1:-1, 1:-1]
        bend = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / 0.01**2
        self.assertLess(np.abs(rate - bend).max(), 0.02)
        # A short time after the start the rod is as good as infinite: T = erfc(x/2√at).
        early = school.rod_profile(share, np.array([0.004]))[0]
        exact = np.array([math.erfc(x / 2 / math.sqrt(0.004)) for x in share])
        self.assertLess(np.abs(early - exact).max(), 1e-6)
        run = WORKS["heat-transfer"].run(k=400., L=20, S=2, T=100)
        self.close(run.results["P"], 400 * 2e-4 * 100 / 0.2)
        profile = run.lines[0].y[-1]
        self.assertLess(np.abs(profile - np.linspace(100, 0, 101)).max(), 1)
        double = WORKS["heat-transfer"].run(k=400., L=40, S=2, T=100)
        self.close(double.results["tau"] / run.results["tau"], 4)

    def test_calorimeter_balance(self):
        for body, specific in {1: 380, 2: 920, 3: 460, 4: 130}.items():
            r = WORKS["heat-capacity"].run(body=body, m1=300, t1=90, m2=150, t2=10).results
            self.close(r["Q"], specific * 0.3 * r["fall"])
            self.close(r["Q"], 4200 * 0.15 * (r["theta"] - 10))
        run = WORKS["heat-capacity"].run(body=1, m1=300, t1=90, m2=150, t2=10)
        energy = 380 * .3 * run.curves[0].y + 4200 * .15 * run.curves[1].y
        self.assertLess(np.ptp(energy) / energy[0], 1e-12)

    def test_heating_curve_spends_the_right_energy(self):
        r = WORKS["phase-transitions"].run(kind=1, m=.5, P=500).results
        self.close(r["Q"], 165)
        self.close(r["tau"] * 60 * 500, 3.3e5 * .5)
        self.close(r["tau2"] / r["tau"], 23 / 3.3)
        run = WORKS["phase-transitions"].run(kind=1, m=1, P=1000)
        total = 2100 * 40 + 3.3e5 + 4200 * 100 + 2.3e6 + 2000 * 40
        self.close(run.time[-1] * 60 * 1000, total)
        self.assertIsNone(WORKS["phase-transitions"].run(kind=2).results["tau2"])

    def test_impacts_give_ideal_pressure(self):
        for values in ({}, {"T": 900, "N": 400}, {"M": 4.0}, {"M": 44.0, "N": 100, "T": 500}):
            work = WORKS["ideal-gas"]
            p = work.defaults() | values
            r = work.run(**values).results
            self.close(r["p"] * 1000, p["N"] * 1.380649e-23 * p["T"] / 8e-24, 0.03)
            self.close(r["v"], math.sqrt(3 * 8.314463 * p["T"] / (p["M"] / 1000)), 1e-6)
            self.close(r["E"], 1.5 * 1.380649e-2 * p["T"], 1e-9)
        # The number of impacts agrees with bouncing followed step by step.
        x, v, hits = 3.0, -1.7, 0
        for _ in range(100000):
            x += v * 1e-3
            if x < 0 or x > 20:
                v, hits = -v, hits + 1
        self.assertEqual(school.wall_hits(np.array([3.0]), np.array([-1.7]), np.array([100.0]), 20)[0, 0], hits)

    def test_processes_obey_state_equation(self):
        for kind, fixed in enumerate(("T2", "p2", "V2")):
            for k in (.4, 1, 2.5):
                run = WORKS["gas-laws"].run(kind=kind, k=k, nu=1.5, T1=400, V1=30)
                r = run.results
                self.close(r["p2"] * r["V2"], 1.5 * 8.314463 * r["T2"], 1e-6)
                start = {"T2": 400, "V2": 30, "p2": 1.5 * 8.314463 * 400 / 30}
                self.close(r[fixed], start[fixed], 1e-6)

    def test_discs_conserve_energy_and_reach_maxwell(self):
        mass = 0.04 / 6.02214076e23
        t, places, velocities, _ = school.disc_gas(30, mass, 300, 120)
        energy = (velocities**2).sum(axis=(1, 2))
        self.assertLess(np.ptp(energy) / energy[0], 1e-9)
        self.close(mass * energy[0] / 2 / 120, 1.380649e-23 * 300)
        self.assertGreater(places.min(), 0)
        self.assertLess(places[:, 0].max(), 30)
        self.assertLess(places[:, 1].max(), 18)
        for values in ({}, {"T": 1000}, {"N": 160, "L": 20}):
            work = WORKS["molecular-model"]
            p, r = work.defaults() | values, work.run(**values).results
            self.close(r["mean"] / r["v"], math.sqrt(math.pi) / 2, 0.03)
            # Equation of state of hard discs: p = nkT/(1 − η)² with η the covered share.
            covered = p["N"] * math.pi * 0.17**2 / (p["L"] * 18)
            ideal = p["N"] * 1.380649e-23 * p["T"] / (p["L"] * 18e-18) * 1000
            self.close(r["p"], ideal / (1 - covered) ** 2, 0.06)


if __name__ == "__main__":
    unittest.main()

"""University optics experiments against independent analytic results."""
import math
import unittest

import numpy as np

from src.model.experiments import optics_general as og

BY_SLUG = {item.slug.split(".")[1]: item for item in og.EXPERIMENTS}


def run(slug, **values):
    return BY_SLUG[slug].run(**values)


class OpticsGeneralTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-6):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_michelson_counts_fringes(self):
        item = run("interferometers", wave=500, x0=0, shift=5, spread=0.02)
        self.close(item.results["N"], 20)
        signal = item.curves[0].y
        peaks = ((signal[1:-1] > signal[:-2]) & (signal[1:-1] >= signal[2:])).sum()
        self.assertEqual(peaks, 19)  # the first and the last maximum lie at the ends

    def test_coherence_is_the_fourier_transform_of_the_line(self):
        wave, spread, path = 0.6, 0.0004, 700.0  # µm
        k = 1 / wave
        width = spread / wave**2  # full width at half maximum in wavenumbers
        q = np.linspace(k - 4 * width, k + 4 * width, 20001)
        line = np.exp(-4 * math.log(2) * ((q - k) / width) ** 2)
        gamma = abs(np.sum(line * np.exp(2j * math.pi * q * path)) / line.sum())
        self.close(og.coherence(path, wave, spread), gamma)
        r = run("interferometers", wave=600, spread=0.4, x0=0.35).results
        self.close(r["V"], gamma)

    def test_fresnel_integrals(self):
        # Values from standard tables.
        for u, c, s in ((1, 0.7798934, 0.4382591), (2, 0.4882534, 0.3434157)):
            value = complex(og.fresnel(u))
            self.close(value.real, c, 1e-5)
            self.close(value.imag, s, 1e-5)
        left, right = complex(og.fresnel(29.9999999)), complex(og.fresnel(30.0000001))
        self.assertLess(abs(left - right), 1e-5)

    def test_single_slit(self):
        r = run("fresnel-fraunhofer", b=0.2, wave=600, length=3).results
        self.close(r["x1"], 600e-6 * 3000 / 0.2, 5e-3)
        self.close(r["I0"], 0.2**2 / (600e-6 * 3000), 1e-2)
        # The light that enters the slit is found on the screen.
        x = np.linspace(-400, 400, 400001)
        flux = np.trapezoid(og.slit_intensity(x, 1.0, 600e-6, 2000.0), x)
        self.close(flux, 1.0, 5e-3)
        # Direct summation of secondary waves in the near zone.
        source = np.linspace(-0.5, 0.5, 20001)
        for point in (0.0, 0.3, 0.8):
            wave = np.exp(1j * math.pi * (point - source) ** 2 / (600e-6 * 300))
            direct = abs(np.trapezoid(wave, source)) ** 2 / (600e-6 * 300)
            self.close(float(og.slit_intensity(point, 1.0, 600e-6, 300.0)), direct, 1e-4)
        self.assertIsNone(run("fresnel-fraunhofer", b=2, length=0.2).results["x1"])

    def test_grating_equation_and_resolution(self):
        r = run("gratings", N=1000, d=3, wave=600, m=2).results
        self.close(math.sin(math.radians(r["phi"])), 0.4)
        self.close(r["min"], 0.3)
        self.assertIsNone(run("gratings", d=1, m=3).results["phi"])
        # The factor equals the sum of N phasors.
        for c in (0.013, 0.24, 0.5, 2.0007):
            direct = abs(np.exp(2j * math.pi * c * np.arange(50)).sum()) ** 2 / 2500
            self.close(float(og.grating_factor(np.array(c), 50)), direct, 1e-9)
        # Rayleigh: the middle of the dip is 8/π² of the maximum.
        r = run("gratings", N=1000, wave=600, gap=0.6, m=1).results
        self.assertAlmostEqual(r["dip"], 8 / math.pi**2, delta=0.04)

    def test_reflection(self):
        r = run("fresnel-formulas", n1=1, n2=1.5, angle=0).results
        self.close(r["Rs"], 0.04)
        self.close(r["Rp"], 0.04)
        brewster = math.atan(1.5)
        self.assertLess(abs(og.fresnel_amplitudes(1, 1.5, brewster)[1]), 1e-12)
        # Energy balance with independently written transmission coefficients.
        for n1, n2, angle in ((1, 1.5, 0.9), (1.7, 1.2, 0.4)):
            rs, rp = og.fresnel_amplitudes(n1, n2, angle)
            c1, c2 = math.cos(angle), math.sqrt(1 - (n1 / n2 * math.sin(angle)) ** 2)
            ts, tp = 2 * n1 * c1 / (n1 * c1 + n2 * c2), 2 * n1 * c1 / (n2 * c1 + n1 * c2)
            for r, t in ((rs, ts), (rp, tp)):
                self.close(abs(r) ** 2 + t**2 * n2 * c2 / (n1 * c1), 1)
        r = run("fresnel-formulas", n1=1.5, n2=1, angle=60).results
        self.close(r["Rs"], 1)
        self.close(r["Rp"], 1)
        self.assertIsNone(r["psi"])

    def test_wave_plate(self):
        for beta in (0, 30, 90, 137):  # Malus
            r = run("crystals", d=0, beta=beta).results
            self.close(r["I"], math.sin(math.radians(beta)) ** 2)
        for values in (dict(d=33, alpha=20, beta=70), dict(d=7, alpha=65, beta=10, dn=-0.172)):
            item = run("crystals", **values)
            r, t = item.results, item.time
            # Intensity is the time average of the squared projection on the analyser.
            x, y = item.bodies[1].x, item.bodies[1].y
            self.close(r["I"], 2 * np.trapezoid(x**2 + y**2, t) / t[-1], 1e-5)
            size = np.hypot(item.bodies[0].x, item.bodies[0].y)
            self.close(r["ratio"], size.min() / size.max(), 2e-2)
        # sin²2α·sin²(δ/2) between crossed polarisers.
        r = run("crystals", d=20, alpha=30, beta=0).results
        self.close(r["I"], 0.75 * math.sin(math.radians(r["delta"] / 2)) ** 2)

    def test_spatial_filter(self):
        plain = run("fourier-optics", kind=0, mask=0)
        slide, _, image = plain.heatmaps
        self.assertLess(np.abs(slide.values - image.values).max(), 1e-9)
        for period in (40, 100, 200):
            x1 = run("fourier-optics", period=period).results["x1"]
            slide = og.transparency(0, period / 1000)
            power = np.abs(np.fft.fft2(slide)[0]) ** 2
            u = np.fft.fftfreq(og.SIZE, og.PIXEL) * og.LASER * og.FOCUS
            band = (u > 0.5 * x1) & (u < 1.5 * x1)
            step = og.LASER * og.FOCUS / (og.SIZE * og.PIXEL)
            self.assertAlmostEqual(u[band][power[band].argmax()], x1, delta=step)
        # Complementary filters share the energy.
        share = [run("fourier-optics", mask=m, r=1).results["eta"] for m in (1, 2)]
        self.close(sum(share), 1)
        # A diaphragm narrower than the first order removes the mesh.
        wide = run("fourier-optics", mask=1, r=2, period=80).results["K"]
        narrow = run("fourier-optics", mask=1, r=1, period=80).results["K"]
        self.assertGreater(wide, 10 * narrow)
        # A phase object is invisible until its zero order is removed.
        seen = lambda **v: np.ptp(run("fourier-optics", kind=2, **v).heatmaps[2].values[118:138, 96:160])
        self.assertLess(seen(mask=0), 0.01)
        self.assertGreater(seen(mask=2, r=0.1), 0.3)


if __name__ == "__main__":
    unittest.main()

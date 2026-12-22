"""School optics: models against independent geometry, conservation laws and reference data."""
import math
import unittest

import numpy as np

from src.model.experiments import optics_school as opt

BY_SLUG = {item.slug.split(".")[1]: item for item in opt.EXPERIMENTS}


def run(name, **values):
    return BY_SLUG[name].run(**values)


class OpticsSchoolTest(unittest.TestCase):
    def close(self, value, expected, tolerance=1e-9):
        self.assertTrue(math.isclose(value, expected, rel_tol=tolerance, abs_tol=1e-9),
                        f"{value} != {expected}")

    def test_shadow_edges_and_brightness(self):
        r = run("light-rays", source=4, disc=8, a=20, b=30).results
        # Straight lines through the edges (0, ±2) and (20, 4) continued to x = 50.
        self.close(r["umbra"] / 2, 2 + (4 - 2) * 50 / 20)
        self.close(r["outer"] / 2, -2 + (4 + 2) * 50 / 20)
        self.close(r["outer"] - r["umbra"], 2 * r["strip"])
        self.assertEqual(run("light-rays", source=12, disc=4, a=20, b=50).results["umbra"], 0)

    def test_visible_part_of_lamp_by_counting_rays(self):
        rng = np.random.default_rng(5)
        points = rng.uniform(-3, 3, (400_000, 2))
        points = points[np.hypot(*points.T) < 3]
        for y in (0.0, 7.0, 9.0, 11.0):
            # Where the ray from a lamp point to the screen point crosses the plane of the disc.
            crossing = points + (np.array([y, 0]) - points) * 25 / 55
            seen = (np.hypot(*crossing.T) > 4).mean()
            model = opt.visible_source(np.array([y]), 6, 8, 25, 30)[0]
            self.assertLess(abs(seen - model), 0.004)
        # The disc covers only the middle of a larger lamp.
        self.close(opt.visible_source(np.zeros(1), 12, 4, 20, 50)[0], 1 - (2 * 1.4 / 6) ** 2, 1e-6)

    def test_mirror_gives_the_shortest_path(self):
        shown = run("mirrors", d=35, e=60, h=45)
        path = shown.curves[0]
        self.close(path.x[np.argmin(path.y)], shown.marker, 0.01)
        self.close(shown.results["path"], path.y.min(), 1e-4)
        # Straight line from the image (35, 12) to the eye (−60, 45).
        self.close(shown.results["path"], math.hypot(95, 33))
        self.close(math.tan(math.radians(shown.results["i"])), (shown.marker - 12) / 35)

    def test_snell_and_reversibility(self):
        there = run("refraction", n1=1.0, n2=1.33, alpha=60).results
        self.close(there["a"] / there["b"], 1.33)
        self.close(math.sin(math.radians(there["beta"])), math.sin(math.pi / 3) / 1.33)
        self.assertIsNone(run("refraction", n1=1.5, n2=1.0, alpha=42).results["beta"])
        self.assertIsNotNone(run("refraction", n1=1.5, n2=1.0, alpha=41).results["beta"])

    def test_eye(self):
        # Without accommodation a −4 D eye is sharp at 25 cm; a −4 D lens moves this to infinity.
        self.close(run("eye", error=-4, d=25).results["spot"], 0)
        self.close(run("eye", error=-4, d=500, lens=-4).results["spot"], 4 * 17 * 0.2)
        for error, lens, d, reserve in ((-4, 0, 60, 0), (3, -5, 20, 2), (0, 6, 400, 0)):
            shown = run("eye", error=error, lens=lens, d=d, reserve=reserve)
            focus = shown.results["focus"]
            # Total power, dioptres, straight from the lens formula.
            self.close(1000 / focus + 100 / d,
                       1000 / 17 - error + lens + shown.results["used"], 1e-9)
            # Similar triangles between the pupil, the focus and the retina.
            self.close(shown.results["spot"], 4000 * abs(17 - focus) / focus)
        self.close(run("eye", error=0, reserve=10, d=25).results["used"], 4)

    def test_thin_lens(self):
        for kind, focal, d in ((1, 10, 25), (1, 10, 6), (-1, 8, 30)):
            shown = run("thin-lens", kind=kind, focal=focal, d=d, h=3)
            f = shown.results["f"]
            self.close(1 / d + 1 / f, kind / focal)
            tip = shown.results["gain"] * 3
            # Every ray drawn after the lens (or its continuation) passes through the image tip.
            after = [l for l in shown.lines if l.x[0] == 0 and l.x[1] > 0 and l.color in
                     (opt.YELLOW, opt.GREEN, opt.VIOLET)]
            self.assertEqual(len(after), 3)
            for line in after:
                slope = (line.y[1] - line.y[0]) / line.x[1]
                self.close(line.y[0] + slope * f, tip)
        self.assertIsNone(run("thin-lens", d=10, focal=10).results["f"])

    def test_fresnel(self):
        self.close(float(opt.fresnel(1.5, 1, 0)), 0.04)
        brewster = math.degrees(math.atan(1.5))
        beta = 90 - brewster
        self.close(float(opt.fresnel(1, 1.5, brewster)),
                   math.sin(math.radians(brewster - beta)) ** 2 / 2)
        # Reversed light has the same reflected share.
        back = math.degrees(math.asin(math.sin(math.radians(50)) / 1.5))
        self.close(float(opt.fresnel(1, 1.5, 50)), float(opt.fresnel(1.5, 1, back)))
        self.close(run("total-reflection", n1=1.5, n2=1, alpha=60).results["reflected"], 100)
        self.close(math.sin(math.radians(run("total-reflection").results["critical"])), 1 / 1.5)
        self.assertIsNone(run("total-reflection", n1=1.3, n2=1.5).results["critical"])

    def test_double_slit_against_huygens_sum(self):
        wave, gap, width, distance = 600, 0.2, 0.04, 2.0
        strip = (np.arange(4000) + 0.5) / 4000 * width - width / 2
        slits = np.concatenate([strip - gap / 2, strip + gap / 2])
        x = np.array([0, 1.7, 3.0, 6.0, 11.0, 24.0])
        wavelength, far = wave * 1e-6, distance * 1000
        phase = 2 * math.pi * x[:, None] * slits / (wavelength * far)
        exact = np.abs(np.exp(-1j * phase).sum(axis=1) / 4000) ** 2
        model = opt.slit_intensity(x, wave, gap, width, distance, 2)
        self.assertLess(np.abs(exact - model).max(), 1e-5)
        self.close(run("wave-optics").results["spacing"], 6)
        # Interference redistributes energy but does not create it.
        curves = run("wave-optics", gap=0.5, distance=1).curves
        self.close(curves[0].y.sum(), curves[1].y.sum(), 0.01)

    def test_prism(self):
        for glass, index in enumerate((1.4585, 1.5168, 1.6200, 1.7283)):
            self.close(float(opt.glass_index(glass, 587.6)), index, 1e-4)
        n = float(opt.glass_index(1, 550))
        least = 2 * math.degrees(math.asin(n / 2))
        angles = np.linspace(40, 60, 4001)
        turns = [float(opt.prism_angles(n, 60, a)[2]) for a in angles]
        self.close(min(turns), least - 60, 1e-6)
        self.close(angles[int(np.argmin(turns))], least / 2, 1e-3)
        # The drawn ray obeys Snell's law on the second face.
        shown = run("dispersion", glass=1, alpha=50, wave=550)
        inside, outside = shown.lines[-2], shown.lines[-1]
        normal = np.array([math.cos(math.pi / 6), math.sin(math.pi / 6)])
        sines = []
        for line in (inside, outside):
            way = np.array([line.x[1] - line.x[0], line.y[1] - line.y[0]])
            sines.append(math.sqrt(1 - (way @ normal / np.linalg.norm(way)) ** 2))
        self.close(sines[1] / sines[0], n, 1e-9)
        self.assertIsNone(run("dispersion", glass=3, alpha=35).results["delta"])


if __name__ == "__main__":
    unittest.main()

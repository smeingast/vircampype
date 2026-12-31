"""Vendored crowdsource (external/crowdsource): files, imports and the patches."""

import contextlib
import hashlib
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from vircampype.external import crowdsource
from vircampype.external.crowdsource import crowdsource_base as cb

SIGMA = 2.2 / 2.3548  # Gaussian PSF with a FWHM of 2.2 px


class GaussPSF:
    """Analytic Gaussian with the calling convention of crowdsource PSF objects."""

    def __init__(self, sigma: float = SIGMA):
        self.sigma = sigma

    def __call__(self, x, y, stampsz=59, deriv=False):
        shape = np.broadcast(x, y).shape
        sx, sy = (np.atleast_1d(q) - np.round(np.atleast_1d(q)) for q in (x, y))
        grid = np.arange(stampsz) - stampsz // 2
        xc = grid[None, :, None] - sx[:, None, None]
        yc = grid[None, None, :] - sy[:, None, None]
        p = np.exp(-(xc**2 + yc**2) / 2 / self.sigma**2) / (2 * np.pi * self.sigma**2)
        out = [p] + ([xc / self.sigma**2 * p, yc / self.sigma**2 * p] if deriv else [])
        out = [o.astype("f4") if shape else o[0].astype("f4") for o in out]
        return out if deriv else out[0]


def scene(n: int = 200, step: int = 20) -> np.ndarray:
    """Image with unit noise and stars of S/N 4 to 40 at fractional positions."""
    rng = np.random.default_rng(1)
    grid = np.arange(step, n - step + 1, step)
    x, y = (g.ravel() + rng.uniform(-0.5, 0.5, g.size) for g in np.meshgrid(grid, grid))
    flux = np.geomspace(4, 40, x.size) * np.sqrt(4 * np.pi) * SIGMA
    image, psf = rng.normal(size=(n, n)), GaussPSF()
    for x0, y0, f0 in zip(x, y, flux):
        i, j = int(np.round(x0)), int(np.round(y0))
        image[i - 9 : i + 10, j - 9 : j + 10] += f0 * psf(x0, y0, stampsz=19)
    return image


def fit(image: np.ndarray, scale: float = 1.0) -> np.ndarray:
    with contextlib.redirect_stdout(io.StringIO()):
        result = cb.fit_im(
            (image * scale).astype("f4"),
            GaussPSF(),
            weights=np.full(image.shape, 1 / scale, "f4"),
        )
    return result["stars"]


class TestVendoredFiles(unittest.TestCase):
    def test_files_are_as_recorded(self):
        folder = Path(crowdsource.__file__).parent
        for name, digest in crowdsource.SHA256.items():
            with self.subTest(name=name):
                data = (folder / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_modules_come_from_this_package(self):
        # An installed crowdsource must not be picked up
        self.assertEqual(cb.psfmod.__name__, "vircampype.external.crowdsource.psf")


class TestPatches(unittest.TestCase):
    def test_patch_1_pruning_does_not_depend_on_image_units(self):
        image = scene()
        one, faint, bright = (fit(image, s) for s in (1.0, 0.01, 100.0))
        self.assertGreater(len(one), 60)
        self.assertEqual(len(faint), len(one))
        self.assertEqual(len(bright), len(one))

    def test_patch_2_new_source_keeps_derivative_columns(self):
        x, y = np.array([30.0, 60.0]), np.array([30.0, 60.0])
        psfs = [[p.astype("f4") for p in GaussPSF()(x, y, stampsz=19, deriv=True)]]
        ones = np.ones((90, 90), "f4")
        guess = np.array([100.0, 0.0])  # known source, new source
        mat, colnorm, _, _ = cb.build_sparse_matrix(
            [ones], [ones], psfs, x, y, psfderiv=True, guess=guess
        )
        norm = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=0))).ravel()
        np.testing.assert_allclose(norm, 1, rtol=1e-5)
        # columns: 2 fluxes, then dx and dy per source; new source unscaled
        np.testing.assert_allclose(colnorm[2:4], 100 * colnorm[4:6], rtol=1e-5)

    def peaks(self, weight: np.ndarray, psf=None, keepsat: bool = False) -> set:
        """Peaks with the sharpness test of a scene, zeros of the weight are masked."""
        x, y, *_ = cb.peakfind(
            [scene().astype("f4")],
            [np.zeros(weight.shape, "f4")],
            [weight],
            np.full(weight.shape, cb.sharp_maskbit, "u4"),
            [psf or GaussPSF()],
            keepsat=keepsat,
        )
        return set(zip(x.tolist(), y.tolist()))

    def test_patch_3_one_band_with_most_pixels_masked(self):
        weight = np.ones((200, 200), "f4")
        full = self.peaks(weight)
        self.assertGreater(len(full), 60)
        weight[:, 80:] = 0
        for keepsat in (True, False):
            # away from the edge of the mask; none in it after the first pass
            part = self.peaks(weight, keepsat=keepsat)
            self.assertEqual(
                {p for p in part if p[1] < 76}, {p for p in full if p[1] < 76}
            )
            if not keepsat:
                self.assertLess(max(p[1] for p in part), 80)

    def test_patch_3_peak_on_a_masked_pixel(self):
        # a bright star with a masked center is a peak in the first pass only
        weight = np.ones((200, 200), "f4")
        star = (180, 160)
        self.assertIn(star, self.peaks(weight))
        weight[star] = 0
        self.assertIn(star, self.peaks(weight, keepsat=True))
        self.assertNotIn(star, self.peaks(weight, keepsat=False))

    def test_patch_3_sharpness_of_a_peak_with_a_masked_center(self):
        """A flat peak passes the relaxed test, which holds only for a masked center."""
        weight = np.ones((200, 200), "f4")
        wide = GaussPSF(3 * SIGMA)
        image = np.zeros((200, 200), "f4")
        image[91:110, 91:110] = 1e4 * wide(100, 100, stampsz=19)
        args = [image], [np.zeros_like(image)], [weight]
        dq = np.full(weight.shape, cb.sharp_maskbit, "u4")
        for masked in (False, True):
            weight[100, 100] = not masked
            x, y, *_ = cb.peakfind(*args, dq, [GaussPSF()], keepsat=True)
            self.assertEqual((100, 100) in set(zip(x, y)), masked)

    def test_patch_3_psf_for_the_peaks(self):
        ones = np.ones((200, 200), "f4")
        psf = SimpleNamespace(detection=GaussPSF())
        self.assertEqual(self.peaks(ones, psf), self.peaks(ones))

    def test_patch_5_history(self):
        image = scene().astype("f4")
        with contextlib.redirect_stdout(io.StringIO()):
            result = cb.fit_im(image, GaussPSF())
            many = cb.fit_im(image, GaussPSF(), fewstars=0, maxiter=5)["iter_history"]
        history = result["iter_history"]
        self.assertEqual(set(history[0]), {"titer", "xn", "yn", "converged"})
        self.assertEqual([h["converged"] for h in history], [True] * 4)
        self.assertEqual([h["converged"] for h in many], [False] * 5)

    def test_patch_7_no_pixels_for_the_sky(self):
        image, weight = np.full((100, 100), 5.0, "f4"), np.zeros((100, 100), "f4")
        weight[20:40, 40] = 1  # 20 good pixels in one bin are enough
        np.testing.assert_allclose(cb.sky_im(image, weight), image, rtol=1e-5)
        weight[20, 40] = 0
        with self.assertRaisesRegex(ValueError, "no bin of 20 px has 20 good pixels"):
            cb.sky_im(image, weight)

    def masked_star(self, start, scale=1.0, core=10, **kwargs) -> tuple:
        """(result, center of the star): a star of 1e6 with a masked core that reads low,
        between three normal ones, listed at ``start``; all in units of ``scale``."""
        psf, center = GaussPSF(4.0), (93.3, 87.6)  # along the first axis, the second
        image = np.random.default_rng(1).normal(size=(200, 200))
        for (x, y), flux in ((center, 1e6), ((30, 40), 3e3), ((150, 30), 3e3)):
            i, j = np.arange(200) - x, np.arange(200) - y
            r2 = i[:, None] ** 2 + j[None, :] ** 2
            image += flux * np.exp(-r2 / 2 / 16) / (2 * np.pi * 16)
        r = np.hypot(*(np.mgrid[:200, :200] - np.array(center)[:, None, None]))
        weight = (r > core).astype("f4")
        image[r < 9] = -500
        listed = [np.array([start[0]]), np.array([start[1]])]
        with contextlib.redirect_stdout(io.StringIO()):
            result = cb.fit_im(
                (image * scale).astype("f4"),
                psf,
                (weight / scale).astype("f4"),
                blist=listed,
                **kwargs,
            )
        return result, center

    def test_patches_6_and_10_listed_star(self):
        """A star with a masked core comes from the list only, not from a peak on a masked
        pixel, and is fitted at its center."""
        result, center = self.masked_star((95.0, 86.5))
        new = [len(h["xn"]) for h in result["iter_history"]]
        self.assertEqual(new, [2, 0, 0, 0])
        stars = result["stars"]
        self.assertEqual(sorted(stars["listed"]), [-1, -1, 0])
        (star,) = stars[stars["listed"] == 0]
        self.assertLess(np.hypot(star["x"] - center[0], star["y"] - center[1]), 0.05)
        self.assertAlmostEqual(star["flux"] / 1e6, 1, delta=0.03)

    def test_patch_10_listed_star_does_not_go_far(self):
        start = np.array([97.3, 90.6])  # 5 px from the star
        for limit in (3.0, 1.0):
            result, center = self.masked_star(start, maxmove=limit)
            (star,) = result["stars"][result["stars"]["listed"] == 0]
            moved = np.array([star["x"], star["y"]]) - start
            self.assertAlmostEqual(np.hypot(*moved), limit, places=4)
            expected = (np.array(center) - start) * limit / 5
            np.testing.assert_allclose(moved, expected, atol=0.1)

    def test_patch_10_listed_star_does_not_depend_on_image_units(self):
        """All of its 19 px stamp is masked, so it has no S/N."""
        one, small = (
            self.masked_star((95.0, 86.5), s, core=14)[0]["stars"] for s in (1, 0.005)
        )
        np.testing.assert_array_equal(one["listed"], small["listed"])
        self.assertIn(0, small["listed"])
        np.testing.assert_allclose(small["flux"] / 0.005, one["flux"], rtol=1e-3)

    def test_patch_10_no_positive_flux_in_the_last_pass(self):
        """The star goes, and the pass is done again. Nothing of it is left: model, sky and
        the other stars do not depend on how negative it was."""
        original, results = cb.fit_once, []

        def fit_once(ims, x, y, psfs, **kwargs):
            calls.append(len(x))
            (flux, *rest), (model,), sky = original(ims, x, y, psfs, **kwargs)
            if len(calls) == 5:
                stamp = [[psfs[0][0][-1]]]  # the star of the list comes last
                change = np.array([last - flux[-1]], "f4")
                model = model + cb.build_model(
                    x[-1:], y[-1:], change, *model.shape, psflist=stamp
                )
                flux[-1] = last
            return (flux, *rest), [model], sky

        for last in (-1e-3, -1e5):
            calls = []
            with mock.patch.object(cb, "fit_once", fit_once):
                results.append(self.masked_star((95.0, 86.5))[0])
            self.assertEqual(calls, [3] * 5 + [2])
        for result in results:
            self.assertEqual(result["stars"]["listed"].tolist(), [-1, -1])
            light = result["model"][0] - result["sky"][0]
            self.assertEqual(light[93, 88], 0)
            self.assertGreater(light.max(), 10)
        a, b = results
        np.testing.assert_allclose(b["sky"][0], a["sky"][0], atol=0.01)
        np.testing.assert_allclose(b["model"][0], a["model"][0], atol=0.01)
        np.testing.assert_allclose(b["stars"]["flux"], a["stars"]["flux"], rtol=1e-3)
        self.assertEqual([a["passes"], b["passes"]], [6, 6])

    def close(self, listed, flux=(), **kwargs) -> np.ndarray:
        """Stars of an image with one star at (50, 50), with the fluxes of the last ones of
        the first pass replaced by ``flux``; they do not move in it."""
        image = np.random.default_rng(1).normal(size=(200, 200))
        image[41:60, 41:60] += 1e4 * GaussPSF()(50, 50, stampsz=19)
        original, calls = cb.fit_once, []

        def fit_once(ims, x, y, *args, **kwargs):
            calls.append(len(x))
            result = original(ims, x, y, *args, **kwargs)
            if len(calls) == 1 and flux:
                result[0][0][len(x) - len(flux) : len(x)] = flux
                result[0][0][3 * len(x) - 2 * len(flux) :] = 0  # dx, dy
            return result

        blist = [np.array(c, float) for c in zip(*listed)]
        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(cb, "fit_once", fit_once),
        ):
            stars = cb.fit_im(image.astype("f4"), GaussPSF(), blist=blist, **kwargs)
        stars = stars["stars"]
        return stars[np.hypot(stars["x"] - 50, stars["y"] - 50) < 2]

    def test_patch_10_listed_star_at_a_peak(self):
        """Only the listed star stays, also with little flux, but not with none. One pass
        with a search for peaks: a peak that is lost there does not come back."""
        for flux, listed in ((5.0, 0), (-1.0, -1)):
            with self.subTest(flux=flux):
                stars = self.close([(50.0, 50.3)], flux=(flux,), maxiter=1)
                self.assertEqual(stars["listed"].tolist(), [listed])
                self.assertGreater(stars["flux"][0], 8000)

    def test_patch_10_two_listed_stars_at_one_place(self):
        """The one with more flux stays, at the same flux the first."""
        (star,) = self.close([(50.0, 50.6), (50.4, 49.8)])
        self.assertGreaterEqual(star["listed"], 0)
        self.assertAlmostEqual(star["flux"] / 1e4, 1, delta=0.02)
        for flux, first in (((3, 2), 0), ((2, 3), 1), ((2, 2), 0), ((-1, 2), 1)):
            with self.subTest(flux=flux):
                stars = self.close([(50.0, 50.3)] * 2, flux, maxiter=1)
                self.assertEqual(stars["listed"].tolist(), [first])

    def test_patch_10_listed_star_is_known_by_its_row(self):
        """Not by its position: the peak 3 px from a listed star is another source."""
        image = np.random.default_rng(1).normal(size=(200, 200))
        image[50 - 9 : 50 + 10, 50 - 9 : 50 + 10] += 1e4 * GaussPSF()(
            50, 50, stampsz=19
        )
        image[150, 150] = -100
        listed = [np.array([100.4, 150.0, 50.0]), np.array([100.3, 150.0, 53.0])]
        image[96:105, 96:105] += 5  # faint light at the first of the list
        sizes = []

        def get_sizes(x, y, imbs, listed, **_):
            sizes.append((x.tolist(), listed.tolist()))
            return np.where(listed, 59, 19)

        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(cb, "get_sizes", get_sizes),
        ):
            stars = cb.fit_im(image.astype("f4"), GaussPSF(), blist=listed)["stars"]
        x, on = sizes[0]
        self.assertEqual(x[-3:], np.float32(listed[0]).tolist())
        self.assertEqual(on, [False] * (len(x) - 3) + [True] * 3)
        self.assertIn(0, stars["listed"])
        self.assertNotIn(1, stars["listed"])  # a hole
        near = np.hypot(stars["x"] - 50, stars["y"] - 50) < 1
        self.assertEqual(stars["listed"][near].tolist(), [-1])

    def test_patch_8_sky_of_a_gradient(self):
        """Bins of 20 px, of 25 px and of both 20 and 21 px."""
        for shape, npix in (((100, 100), 20), ((100, 100), 25), ((103, 105), 20)):
            x, y = np.mgrid[: shape[0], : shape[1]]
            image = (5 + 0.25 * x - 0.5 * y).astype("f4")
            sky = cb.sky_im(image, npix=npix)
            inside = np.s_[npix:-npix, npix:-npix]
            np.testing.assert_allclose(sky[inside], image[inside], atol=1e-4)

    def test_patch_9_no_source_left(self):
        """A listed star where there is a hole: it goes, and its model with it."""
        image = np.random.default_rng(1).normal(size=(200, 200))
        image[95:106, 95:106] -= 100
        listed = [np.array([100.0]), np.array([100.0])]
        with contextlib.redirect_stdout(io.StringIO()):
            result = cb.fit_im(
                image.astype("f4"), GaussPSF(), blist=listed, threshold=20
            )
        self.assertEqual(len(result["stars"]), 0)
        np.testing.assert_array_equal(result["model"][0], result["sky"][0])


if __name__ == "__main__":
    unittest.main()

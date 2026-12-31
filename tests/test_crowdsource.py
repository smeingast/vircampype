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

    def test_patches_4_and_5_limit_and_history(self):
        image = scene().astype("f4")
        with contextlib.redirect_stdout(io.StringIO()):
            result = cb.fit_im(image, GaussPSF())
            with self.assertRaisesRegex(cb.MaxStarsError, "in pass 1, more than 9"):
                cb.fit_im(image, GaussPSF(), maxstars=9)
            many = cb.fit_im(image, GaussPSF(), fewstars=0, maxiter=5)["iter_history"]
        history = result["iter_history"]
        self.assertEqual(set(history[0]), {"titer", "xn", "yn", "converged"})
        self.assertEqual([h["converged"] for h in history], [True] * 4)
        self.assertEqual([h["converged"] for h in many], [False] * 5)

    def test_patch_4_limit_crossed_in_a_later_pass(self):
        """The companion 3 px from a star is a peak only when the star is subtracted."""
        image, psf = np.random.default_rng(1).normal(size=(200, 200)), GaussPSF()
        for x, y, flux in ((100, 100, 1e4), (100, 103, 3e3), (50, 50, 1e4)):
            image[x - 9 : x + 10, y - 9 : y + 10] += flux * psf(x, y, stampsz=19)
        image = image.astype("f4")
        with contextlib.redirect_stdout(io.StringIO()):
            result = cb.fit_im(image, psf, threshold=20)
            found = np.cumsum([len(h["xn"]) for h in result["iter_history"]])
            self.assertEqual((found[0], found[-1], len(result["stars"])), (2, 3, 3))
            last = 1 + int(np.argmax(found == 3))
            self.assertEqual(
                len(cb.fit_im(image, psf, threshold=20, maxstars=3)["stars"]), 3
            )
            with (
                mock.patch.object(cb, "fit_once", wraps=cb.fit_once) as fit,
                self.assertRaisesRegex(
                    cb.MaxStarsError, f"3 sources .* in pass {last}, more than 2"
                ),
            ):
                cb.fit_im(image, psf, threshold=20, maxstars=2)
        self.assertEqual(fit.call_count, last - 1)

    def test_patch_7_no_pixels_for_the_sky(self):
        image, weight = np.full((100, 100), 5.0, "f4"), np.zeros((100, 100), "f4")
        weight[20:40, 40] = 1  # 20 good pixels in one bin are enough
        np.testing.assert_allclose(cb.sky_im(image, weight), image, rtol=1e-5)
        weight[20, 40] = 0
        with self.assertRaisesRegex(ValueError, "no bin of 20 px has 20 good pixels"):
            cb.sky_im(image, weight)

    def test_patch_6_listed_star(self):
        """A star with a masked core comes from the list only, not from a peak on a masked
        pixel, and is fitted at its center."""
        psf, center = GaussPSF(4.0), (93.3, 87.6)  # along the first axis, the second
        image = np.random.default_rng(1).normal(size=(200, 200))
        stamp = np.s_[93 - 74 : 93 + 75, 88 - 74 : 88 + 75]
        image[stamp] += 1e6 * psf(*center, stampsz=149)
        r = np.hypot(*(np.mgrid[:200, :200] - np.array(center)[:, None, None]))
        weight = (r > 10).astype("f4")
        image[r < 9] = -500
        listed = [np.array([95.0]), np.array([86.5]), np.zeros(1)]
        with contextlib.redirect_stdout(io.StringIO()):
            result = cb.fit_im(image.astype("f4"), psf, weight, blist=listed)
        self.assertEqual([len(h["xn"]) for h in result["iter_history"]], [0] * 4)
        stars = result["stars"]
        d = np.hypot(stars["x"] - center[0], stars["y"] - center[1])
        self.assertEqual((d < 12).sum(), 1)
        star = stars[np.argmin(d)]
        self.assertLess(d.min(), 0.05)
        self.assertAlmostEqual(star["flux"] / 1e6, 1, delta=0.03)

    def test_patch_6_listed_star_replaces_a_good_peak(self):
        """A peak on good pixels within 5 px of a listed star is not a second source."""
        image = np.random.default_rng(1).normal(size=(200, 200))
        psf = GaussPSF()
        for x, y in ((100, 100), (100, 107)):
            image[x - 9 : x + 10, y - 9 : y + 10] += 1e4 * psf(x, y, stampsz=19)
        listed = [np.array([99.25]), np.array([99.5]), np.zeros(1)]
        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(cb, "get_sizes", wraps=cb.get_sizes) as sizes,
        ):
            result = cb.fit_im(image.astype("f4"), psf, blist=listed)
        peaks = result["iter_history"][0]
        self.assertIn((100, 100), set(zip(peaks["xn"], peaks["yn"])))
        x, y = sizes.call_args_list[0].args[:2]  # sources of the first pass
        near = np.hypot(x - 100, y - 100) < 12
        self.assertEqual(
            sorted(zip(x[near].tolist(), y[near].tolist())), [(99.25, 99.5), (100, 107)]
        )
        stars = result["stars"]
        d = np.hypot(stars["x"] - 100, stars["y"] - 100)
        self.assertEqual((d < 5).sum(), 1)
        self.assertLess(d.min(), 0.05)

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
        listed = [np.array([100.0]), np.array([100.0]), np.zeros(1)]
        with contextlib.redirect_stdout(io.StringIO()):
            result = cb.fit_im(
                image.astype("f4"), GaussPSF(), blist=listed, threshold=20
            )
        self.assertEqual(len(result["stars"]), 0)
        np.testing.assert_array_equal(result["model"][0], result["sky"][0])


if __name__ == "__main__":
    unittest.main()

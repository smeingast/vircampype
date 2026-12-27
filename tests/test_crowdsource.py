"""Vendored crowdsource (external/crowdsource): files, imports and the two patches."""

import contextlib
import hashlib
import io
import unittest
from pathlib import Path

import numpy as np

from vircampype.external import crowdsource
from vircampype.external.crowdsource import crowdsource_base as cb

SIGMA = 2.2 / 2.3548  # Gaussian PSF with a FWHM of 2.2 px


class GaussPSF:
    """Analytic Gaussian with the calling convention of crowdsource PSF objects."""

    def __call__(self, x, y, stampsz=59, deriv=False):
        shape = np.broadcast(x, y).shape
        sx, sy = (np.atleast_1d(q) - np.round(np.atleast_1d(q)) for q in (x, y))
        grid = np.arange(stampsz) - stampsz // 2
        xc = grid[None, :, None] - sx[:, None, None]
        yc = grid[None, None, :] - sy[:, None, None]
        p = np.exp(-(xc**2 + yc**2) / 2 / SIGMA**2) / (2 * np.pi * SIGMA**2)
        out = [p] + ([xc / SIGMA**2 * p, yc / SIGMA**2 * p] if deriv else [])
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


if __name__ == "__main__":
    unittest.main()

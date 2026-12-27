"""Wing laws of the tile PSF photometry (tools/psfwing.py)."""

import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools import psfwing
from vircampype.tools.psfinputs import psf_inputs
from vircampype.tools.psfwing import (
    RADII,
    RNORM,
    Wing,
    load_wings,
    measure_wings,
    saturated_stars,
)

SIZE = 1400
SATURATE = 40000.0


def _header(crpix1=SIZE / 2 + 0.5, crpix2=SIZE / 2 + 0.5, **cards):
    h = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"})
    h["CRVAL1"], h["CRVAL2"], h["CRPIX1"], h["CRPIX2"] = 280.0, -37.0, crpix1, crpix2
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -1e-4, 0.0, 0.0, 1e-4
    h.update(cards)
    return h


class Law:
    """Moffat surface brightness (beta 2) in units of the flux inside 6 px."""

    def __init__(self, fwhm: float):
        self.alpha = fwhm / 2 / np.sqrt(2**0.5 - 1)
        r = np.hypot(*np.mgrid[-6:7, -6:7])
        self.norm = 1.0
        self.norm = 1 / self(r[r <= RNORM]).sum()

    def __call__(self, r):
        return self.norm * (1 + (r / self.alpha) ** 2) ** -2

    def flux(self, a, b):
        r = np.arange(a, b, 0.01) + 0.005
        return (2 * np.pi * r * self(r) * 0.01).sum()


def _render(law, x, y, flux) -> np.ndarray:
    image = np.random.default_rng(2).normal(3.0, 1.0, (SIZE, SIZE))
    for x0, y0, f0 in zip(x, y, flux):
        ya, xa = max(0, int(y0) - 300), max(0, int(x0) - 300)
        yy, xx = np.ogrid[ya : min(SIZE, ya + 600), xa : min(SIZE, xa + 600)]
        box = np.s_[ya : ya + yy.size, xa : xa + xx.size]
        image[box] += f0 * law(np.hypot(xx - x0, yy - y0))
    return image.astype("f4")


class TestWing(unittest.TestCase):
    def test_power_law(self):
        r = np.array([4.0, 6.0, 10.0, 20.0, 40.0])
        wing = Wing(r, 0.01 * r**-3)
        at = np.array([0.1, 0.5, 2.0, 5.0, 33.0, 200.0])  # flat below 0.5 px
        np.testing.assert_allclose(wing(at), 0.01 * np.maximum(at, 0.5) ** -3)
        expected = 2 * np.pi * 0.01 * (1 / 6 - 1 / 30)
        self.assertAlmostEqual(wing.flux(6, 30) / expected, 1, places=4)

    def test_values_are_checked(self):
        r = np.arange(1.0, 7.0)
        for s in (np.r_[np.ones(5), 0], np.r_[np.ones(5), np.nan], np.ones(6)[:4]):
            with self.assertRaises(PipelineValueError):
                Wing(r[: len(s)], s)


class TestStackLaw(unittest.TestCase):
    def test_law_of_known_profiles(self):
        law, rng = Law(2.5), np.random.default_rng(3)
        sample = np.repeat([0, 1, 2], [40, 12, 8])
        flux = np.r_[
            rng.uniform(5e4, 2e5, 40), rng.uniform(1e6, 1e7, 12), np.full(8, 3e8)
        ]
        sky = rng.uniform(-5, 5, sample.size)
        profile = flux[:, None] * law(RADII) + sky[:, None]
        profile[sample < 2] = np.where(RADII < 155, profile[sample < 2], np.nan)
        n6 = np.full(sample.size, 113)
        d = dict(sample=sample, npix=np.where(sample > 0, 100, 0), profile=profile)
        d |= dict(H=25 - 2.5 * np.log10(flux), f6=flux + n6 * sky, n6=n6)
        s, found, c = psfwing._stack_law(d)
        r = (RADII > 3.5) & (RADII < 90)
        np.testing.assert_allclose(s[r], law(RADII[r]), rtol=0.01)
        np.testing.assert_allclose(found, flux, rtol=0.01)
        np.testing.assert_allclose(c, sky, atol=0.1)


class TestMeasureWings(unittest.TestCase):
    """A tile, and a stack with another seeing in each of its two detectors."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = tmp.name
        rng = np.random.default_rng(1)
        grid = np.arange(75, SIZE - 60, 125)
        x, y = (g.ravel() + rng.uniform(-5, 5, g.size) for g in np.meshgrid(grid, grid))
        flux = rng.uniform(1.5e5, 2.5e5, x.size)
        sat = np.meshgrid((262, 700, 1138), (262, 700, 1138))
        sx, sy = (g.ravel() + rng.uniform(-3, 3, 9) for g in sat)
        far = np.hypot(x[:, None] - sx, y[:, None] - sy).min(axis=1) > 40
        cls.x = np.r_[x[far], sx]
        cls.y = np.r_[y[far], sy]
        cls.flux = np.r_[flux[far], np.full(9, 4e6)]
        cls.tile_law, cls.stack_laws = Law(2.6), (Law(2.3), Law(3.2))

        path = os.path.join(cls.folder, "T{}")
        cls.path_tile = path.format(".fits")
        ones = np.ones((SIZE, SIZE), "f4")
        image = _render(cls.tile_law, cls.x, cls.y, cls.flux)
        header = _header(FILTER="H", SATURATE=SATURATE, GAIN=100.0)
        cls.satmap = (image > 0.95 * SATURATE).astype("u1")
        for data, suffix in (
            (image, ".fits"),
            (ones, ".weight.fits"),
            (cls.satmap, ".satmap.fits"),
        ):
            fits.writeto(path.format(suffix), data, header)
        catalog = Table({"NUMBER": np.arange(cls.x.size)})
        catalog["XWIN_IMAGE"], catalog["YWIN_IMAGE"] = cls.x + 1, cls.y + 1
        catalog["FLUX_MAX"] = image[
            np.rint(cls.y).astype(int), np.rint(cls.x).astype(int)
        ]
        catalog["FLAGS"] = np.where(cls.flux > 1e6, 4, 0)
        catalog["ELLIPTICITY"], catalog["IMAFLAGS_ISO"] = 0.02, 0
        hdus = [fits.PrimaryHDU(), fits.BinTableHDU(), fits.BinTableHDU(catalog)]
        fits.HDUList(hdus).writeto(path.format(".full.fits.ctab"))

        ra, dec = WCS(header).all_pix2world(sx, sy, 0)
        cls.path_2mass = path.format("_2mass.fits")
        mag = np.full(9, 10.6)
        table = Table({"RAJ2000": ra, "DEJ2000": dec, "Hmag": mag})
        table.add_row((ra[0], dec[0] + 5e-4, 14.0))  # fainter neighbor at 5 px
        table.write(cls.path_2mass)

        half = SIZE // 2
        images = [_render(law, cls.x, cls.y, cls.flux) for law in cls.stack_laws]
        parts = [images[0][:, :half], images[1][:, half:]]
        maps = [(p > 0.95 * SATURATE).astype("u1") for p in parts]
        cls.path_stack = path.format("_01.stack.fits")
        for data, suffix in (
            (parts, ".fits"),
            ([ones[:, :half]] * 2, ".weight.fits"),
            (maps, ".satmap.fits"),
        ):
            hdul = fits.HDUList([fits.PrimaryHDU(header=fits.Header({"FILTER": "H"}))])
            for k, d in enumerate(data):
                h = _header(SIZE / 2 + 0.5 - k * half)
                h["SATURATE"], h["GAIN"], h["OFFSET_I"] = SATURATE, 40.0, 1
                hdul.append(fits.ImageHDU(d, h))
            hdul.writeto(cls.path_stack.replace(".fits", suffix))
        cls.inputs = psf_inputs(cls.path_tile, [cls.path_stack])

    def test_saturated_stars(self):
        header = fits.getheader(self.path_tile)
        t = saturated_stars(self.satmap, header, self.path_2mass)
        self.assertEqual(len(t), 9)
        order = np.lexsort((np.rint(t["x"] / 400), np.rint(t["y"] / 400)))
        np.testing.assert_allclose(t["x"][order], self.x[-9:], atol=0.5)
        np.testing.assert_allclose(t["y"][order], self.y[-9:], atol=0.5)
        np.testing.assert_allclose(t["H_2MASS"], 10.6)  # the brighter one of two
        self.assertEqual(t["npix"].sum(), self.satmap.sum())

    def test_profile_of_a_star(self):
        field = psfwing._read_field(self.inputs, self.path_2mass)
        tree = cKDTree(np.c_[field.x, field.y])
        k = len(self.x) - 5  # the bright star in the center
        x, y, flux = self.x[k], self.y[k], self.flux[k]
        profile, _, n6 = psfwing._profile(field, tree, x, y, 160, 14, 0.02)
        r = (RADII > 15) & (RADII < 30)  # outside the saturated core
        np.testing.assert_allclose(profile[r] - 3, flux * self.tile_law(RADII[r]), 0.1)
        self.assertAlmostEqual(n6, np.pi * RNORM**2, delta=6)
        self.assertTrue(np.isnan(profile[RADII > 165]).all())
        near_edge = psfwing._profile(field, tree, 100.0, y, 160, 14, 0.02)
        self.assertIsNone(near_edge)

    def test_scales_and_laws_of_a_stack(self):
        hdus = measure_wings(self.inputs, self.path_2mass)
        self.assertEqual([h.name for h in hdus], ["SCALE", "I_1"])
        wings, scale = load_wings(hdus)
        self.assertEqual(sorted(scale), [(1, 1), (1, 2)])
        # flux in 6-30 px: about 0.11 in the tile, between the detectors in the stack
        w = [law.flux(6, 30) for law in self.stack_laws]
        t, w_tile = hdus[0].data, hdus[0].header["W_TILE"]
        self.assertAlmostEqual(w_tile, self.tile_law.flux(6, 30), delta=0.01)
        self.assertTrue(w[0] < t["W_STACK"][0] < w[1])
        # difference between the detectors: light at 6.5-12 px
        light = [law.flux(6.5, 12) for law in self.stack_laws]
        dev = light[1] - light[0]
        self.assertAlmostEqual(t["DEV"][1] - t["DEV"][0], dev, delta=0.1 * dev)
        self.assertGreater(t["NSTARS"].min(), 15)
        g = (1 + w_tile) / (1 + t["W_STACK"] + t["DEV"])
        np.testing.assert_allclose([scale[1, 1], scale[1, 2]], g, rtol=1e-12)
        # the outer halo is that of the tile
        g_stack = (1 + w_tile) / (1 + t["W_STACK"][0])
        tile_law = psfwing._tile_law(psfwing._read_field(self.inputs, self.path_2mass))
        np.testing.assert_allclose(wings[1](70.0), tile_law(70.0) / g_stack, rtol=1e-12)

    def test_no_usable_star_names_the_file(self):
        satmap = np.ones((SIZE, SIZE), "u1")
        with fits.open(self.path_stack.replace(".fits", ".satmap.fits")) as f:
            path = os.path.join(self.folder, "all_saturated.fits")
            for h in f[1:]:
                h.data = satmap[:, : SIZE // 2]
            f.writeto(path, overwrite=True)
        stacks = tuple(replace(s, path_satmap=path) for s in self.inputs.stacks)
        with self.assertRaisesRegex(PipelineValueError, "T_01.stack.fits: wing law"):
            measure_wings(replace(self.inputs, stacks=stacks), self.path_2mass)


if __name__ == "__main__":
    unittest.main()

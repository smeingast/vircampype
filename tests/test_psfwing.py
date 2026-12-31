"""Wing laws of the tile PSF photometry (tools/psfwing.py)."""

import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools import psfwing
from vircampype.tools.psfinputs import psf_inputs
from vircampype.tools.psfwing import (
    R_NEAR,
    RADII,
    RNORM,
    Wing,
    load_wings,
    measure_wings,
    saturated_stars,
)

NY, NX = SHAPE = 1920, 2560
SATURATE = 40000.0


def _header(crpix1=NX / 2 + 0.5, crpix2=NY / 2 + 0.5, **cards):
    h = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"})
    h["CRVAL1"], h["CRVAL2"], h["CRPIX1"], h["CRPIX2"] = 280.0, -37.0, crpix1, crpix2
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -1e-4, 0.0, 0.0, 1e-4
    h.update(cards)
    return h


class Law:
    """Moffat surface brightness in units of the flux inside 6 px; with beta 1.5 the
    halo is close to that of VIRCAM."""

    def __init__(self, fwhm: float, beta: float = 1.5):
        self.alpha, self.beta = fwhm / 2 / np.sqrt(2 ** (1 / beta) - 1), beta
        r = np.hypot(*np.mgrid[-6:7, -6:7])
        self.norm = 1.0
        self.norm = 1 / self(r[r <= RNORM]).sum()

    def __call__(self, r):
        return self.norm * (1 + (r / self.alpha) ** 2) ** -self.beta

    def flux(self, a, b):
        r = np.arange(a, b, 0.01) + 0.005
        return (2 * np.pi * r * self(r) * 0.01).sum()


def _render(law, x, y, flux) -> np.ndarray:
    image = np.random.default_rng(2).normal(3.0, 1.0, SHAPE)
    for x0, y0, f0 in zip(x, y, flux):
        half = 300 if f0 < 1e6 else NX
        ya, xa = max(0, int(y0) - half), max(0, int(x0) - half)
        yy, xx = np.ogrid[ya : min(NY, ya + 2 * half), xa : min(NX, xa + 2 * half)]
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
        r, one = np.arange(1.0, 7.0), np.ones(6)
        for a, b, message in (
            (r, np.r_[one[:5], 0], "positive"),
            (r, np.r_[one[:5], np.nan], "finite"),
            (np.r_[np.nan, r[1:]], one, "finite"),
            (r[:4], one[:4], "5 or more"),
            (r, one[:5], "pairs"),
            (r[[0, 2, 1, 3, 4, 5]], one, "increase"),
            (r, one, "outer slope 0, must be negative"),
            (r, np.r_[r[:3] ** -3, 0.03, 0.04, 0.05], "outer slope .*negative"),
        ):
            with (
                self.subTest(message),
                self.assertRaisesRegex(PipelineValueError, message),
            ):
                Wing(a, b)


class TestLoadWings(unittest.TestCase):
    def tables(self, rows=((1, 1, 1.0), (1, 2, 1.01), (2, 1, 0.99)), offsets=(1, 2)):
        t = Table(rows=list(rows), names=("OFFSET", "DETECTOR", "G"))
        law = Table({"R": np.arange(4.0, 10), "S": np.arange(4.0, 10) ** -3})
        laws = [fits.BinTableHDU(law, name=f"I_{o}") for o in offsets]
        of_tile = Table({"R": np.arange(4.0, 10), "S": np.arange(4.0, 10) ** -2})
        laws.append(fits.BinTableHDU(of_tile, name="TILE_LAW"))
        return [fits.BinTableHDU(t, name="SCALE"), *laws]

    def rising(self, k: int) -> list[fits.BinTableHDU]:
        """The law of table k grows outwards."""
        tables = self.tables()
        tables[k].data["S"] = 1 / tables[k].data["S"]
        return tables

    def test_tables(self):
        wings, scale, tile_law = load_wings(self.tables(), "T")
        self.assertEqual(sorted(wings), [1, 2])
        self.assertAlmostEqual(float(wings[1](5.0)), 5**-3)
        self.assertAlmostEqual(float(tile_law(5.0)), 5**-2)
        self.assertEqual(scale, {(1, 1): 1.0, (1, 2): 1.01, (2, 1): 0.99})

    def test_tables_that_are_not_complete(self):
        bad = self.tables()
        bad[1].columns.change_name("S", "T")
        for tables, message in (
            (self.tables()[1:], "^T: needs one table SCALE, has 0"),
            (self.tables()[:-1], "^T: needs one table TILE_LAW, has 0"),
            (self.tables(offsets=(1, 2, 2)), r"^T\[I_2\]: second"),
            (self.tables(offsets=(1, 2, "01")), r"^T\[I_01\]: second"),
            (self.tables(offsets=(1,)), r"^T: wing laws of stacks \[1\]"),
            (self.tables(offsets=(1, 2, 3)), r"^T: wing laws of stacks \[1, 2, 3\]"),
            (self.tables(rows=[(1, 1, 1.0), (1, 1, 1.0)]), r"^T\[SCALE\]: .*twice"),
            (self.tables(rows=[(1, 1, 0.0)]), r"^T\[SCALE\]: .*bad G"),
            (self.tables(rows=[(1, 1, np.nan)]), r"^T\[SCALE\]: .*bad G"),
            (bad, r"^T\[I_1\]: .*S"),
            (self.rising(1), r"^T\[I_1\]: wing law: outer slope 3"),
            (self.rising(-1), r"^T\[TILE_LAW\]: wing law: outer slope 2"),
        ):
            with (
                self.subTest(message),
                self.assertRaisesRegex(PipelineValueError, message),
            ):
                load_wings(tables, "T")


class TestStackLaw(unittest.TestCase):
    def test_law_of_known_profiles(self):
        law, rng = Law(2.5, beta=2.0), np.random.default_rng(3)
        sample = np.repeat([0, 1, 2], [40, 12, 8])
        flux = np.r_[
            rng.uniform(5e4, 2e5, 40), rng.uniform(1e6, 1e7, 12), np.full(8, 3e8)
        ]
        sky = rng.uniform(-5, 5, sample.size)
        profile = flux[:, None] * law(RADII) + sky[:, None]
        profile[sample < 2] = np.where(RADII < 155, profile[sample < 2], np.nan)
        n6 = np.full(sample.size, 113)
        d = dict(sample=sample, npix=np.where(sample > 0, 100, 0), profile=profile)
        d |= dict(mag=25 - 2.5 * np.log10(flux), f6=flux + n6 * sky, n6=n6)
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
        # a row of five stars whose halo is measured (H < 7.5), a row of five that join it
        # to the core, and above them unsaturated stars, far from the halos
        cls.mag = np.array([5.3, 5.9, 5.0, 5.6, 5.1, 9.2, 8.0, 8.8, 8.4, 9.6])
        sx = np.tile(420 + 430 * np.arange(5), 2) + rng.uniform(-3, 3, 10)
        sy = np.repeat([420, 830], 5) + rng.uniform(-3, 3, 10)
        # at random: on a grid the light of the neighbors would depend on the radius
        x, y = rng.uniform(50, NX - 50, 200), rng.uniform(1090, NY - 50, 200)
        cls.x, cls.y = np.r_[x, sx], np.r_[y, sy]
        # the magnitudes must belong to the fluxes: the law starts from them
        flux = rng.uniform(1.5e5, 2.5e5, x.size)
        cls.flux = np.r_[flux, 10 ** (-0.4 * (cls.mag - 25))]
        cls.tile_law, cls.stack_laws = Law(2.6), (Law(2.3), Law(3.2))

        path = os.path.join(cls.folder, "T{}")
        cls.path_tile = path.format(".fits")
        ones = np.ones(SHAPE, "f4")
        image = _render(cls.tile_law, cls.x, cls.y, cls.flux)
        header = _header(FILTER="H", SATURATE=SATURATE, GAIN=100.0)
        cls.satmap = (image > 0.95 * SATURATE).astype("u1")
        for data, suffix in (
            (image, ".fits"),
            (ones, ".weight.fits"),
            (cls.satmap, ".satmap.fits"),
        ):
            fits.writeto(path.format(suffix), data, header)
        catalog = Table({"XWIN_IMAGE": cls.x + 1, "YWIN_IMAGE": cls.y + 1})
        catalog["FLUX_MAX"] = image[
            np.rint(cls.y).astype(int), np.rint(cls.x).astype(int)
        ]
        catalog["FLAGS"] = np.where(cls.flux > 1e6, 4, 0)
        catalog["ELLIPTICITY"] = 0.02
        catalog["NUMBER"] = catalog["IMAFLAGS_ISO"] = 0  # psf_inputs asks for them
        hdus = [fits.PrimaryHDU(), fits.BinTableHDU(), fits.BinTableHDU(catalog)]
        fits.HDUList(hdus).writeto(path.format(".full.fits.tab"))

        ra, dec = WCS(header).all_pix2world(sx, sy, 0)
        cls.path_2mass = path.format("_2mass.fits")
        table = Table({"RAJ2000": ra, "DEJ2000": dec, "Hmag": cls.mag})
        table.add_row((ra[0], dec[0] + 5e-4, 14.0))  # fainter neighbor at 5 px
        table.write(cls.path_2mass)

        half = NX // 2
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
                h = _header(NX / 2 + 0.5 - k * half)
                h["SATURATE"], h["GAIN"], h["OFFSET_I"] = SATURATE, 40.0, 1
                hdul.append(fits.ImageHDU(d, h))
            hdul.writeto(cls.path_stack.replace(".fits", suffix))
        cls.inputs = psf_inputs(cls.path_tile, [cls.path_stack])

    def test_saturated_stars(self):
        header = fits.getheader(self.path_tile)
        xy = np.array([self.x, self.y])
        t = saturated_stars(self.satmap, header, self.path_2mass, "Hmag", xy)
        self.assertEqual(len(t), 10)
        order = np.lexsort((t["x"], np.rint(t["y"] / 400)))
        np.testing.assert_allclose(t["x"][order], self.x[-10:], atol=0.5)
        np.testing.assert_allclose(t["y"][order], self.y[-10:], atol=0.5)
        # one of them has two 2MASS stars: the brighter one
        np.testing.assert_allclose(t["MAG"][order], self.mag)
        self.assertEqual(t["npix"].sum(), self.satmap.sum())

    def stars(self, rows, reference, catalog=((-500.0, 0.0),)) -> Table:
        """Stars of a map with a letter X on saturated pixels, for 2MASS stars at x, y
        (0-based, from the first pixel of the map) with a magnitude, and sources of the
        tile catalog at x, y."""
        satmap = np.zeros(SHAPE, "u1")
        part = np.array([[c == "X" for c in row] for row in rows])
        satmap[1000 : 1000 + part.shape[0], 800 : 800 + part.shape[1]] = part
        x, y, mag = np.array(reference, float).T
        header = fits.getheader(self.path_tile)
        ra, dec = WCS(header).all_pix2world(x + 800, y + 1000, 0)
        path = os.path.join(self.folder, "stars.fits")
        table = Table({"RAJ2000": ra, "DEJ2000": dec, "Hmag": mag})
        table.write(path, overwrite=True)
        xy = np.array(catalog).T + np.array([[800], [1000]])
        t = saturated_stars(satmap, header, path, "Hmag", xy)
        t["x"], t["y"] = t["x"] - 800, t["y"] - 1000
        return t

    def test_broken_ring_is_one_star(self):
        rows = (
            "  XX   ",
            " X   X ",
            "X     X",
            "       ",
            "X      ",
            " X   X ",
            "  X X  ",
        )
        # a faint neighbor is nearer to one of the pieces; a star that moved since 2MASS
        neighbor = (6.0, 8.0, 16.0)
        for reference, mag in (
            ([(4.0, 3.0, 8.5), neighbor], 8.5),
            ([(23.0, 3.0, 8.5)], np.nan),
        ):
            t = self.stars(rows, reference)
            self.assertEqual((len(t), t["npix"][0]), (1, 11))
            np.testing.assert_allclose([t["x"][0], t["y"][0]], 3, atol=0.6)
            np.testing.assert_equal(t["MAG"][0], mag)

    def test_center_without_arm_and_ghost(self):
        disk = np.hypot(*np.mgrid[-12:13, -12:13]) <= 12
        disk &= np.hypot(*np.mgrid[-12:13, -12:13]) > 5  # the core is not marked
        area = np.zeros((80, 160), bool)
        area[20:45, 10:35] = disk
        area[31:34, 34:90] = True  # an arm along a spike
        area[60:70, 110:150] = True  # a ghost
        rows = ["".join("X" if v else " " for v in row) for row in area]
        t = self.stars(rows, [(25.0, 30.0, 2.0), (120.0, 40.0, 15.0)])
        # the ghost does not count as a part of the star
        self.assertEqual((len(t), t["npix"][0]), (1, area[:50].sum()))
        np.testing.assert_allclose([t["x"][0], t["y"][0]], [22, 32], atol=0.5)

    def test_two_saturated_neighbors_stay_two(self):
        rows = ("XX          XX", "XX          XX")
        t = self.stars(rows, [(0.5, 0.5, 9.0), (12.5, 0.5, 9.8)])
        np.testing.assert_allclose(np.sort(t["x"]), [0.5, 12.5])
        np.testing.assert_allclose(np.sort(t["MAG"]), [9.0, 9.8])

    def test_group_far_from_its_2mass_star(self):
        """A star of its own if the tile catalog has a source on it, else nothing. The
        2MASS star does not need a group."""
        rows = ("XX" + 60 * " " + "XX", "XX" + 60 * " " + "XX")
        near, far, reference = [0.5, 0.5], [62.5, 0.5], [(0.0, 0.0, 5.0)]
        for catalog, x, mag in (
            ([near], [0.5], [5.0]),
            ([near, (62.5, 4.0)], [0.5], [5.0]),  # a source next to it
            ([near, far], [0.5, 62.5], [5.0, np.nan]),
        ):
            t = self.stars(rows, reference, catalog)
            np.testing.assert_allclose(t["x"], x)
            np.testing.assert_equal(np.array(t["MAG"]), mag)
            self.assertEqual(set(t["npix"]), {4})
        self.assertEqual(len(self.stars(("X",), [(40.0, 0.0, 5.0)])), 0)

    def test_close_pair_with_one_2mass_star(self):
        rows = ("XX     XX", "XX     XX")
        star, sources = [(2.0, 0.5, 9.0)], [(0.5, 0.5), (7.5, 0.5)]
        t = self.stars(rows, star, sources)
        np.testing.assert_allclose(np.sort(t["x"]), [0.5, 7.5])
        self.assertTrue(np.isnan(t["MAG"]).all())
        # pieces of a ring: not every one has a source
        t = self.stars(rows, star, sources[:1])
        self.assertEqual((len(t), t["npix"][0], t["MAG"][0]), (1, 8, 9.0))

    def test_no_saturated_pixel(self):
        self.assertEqual(len(self.stars((" ",), [(0, 0, 9.0)])), 0)

    def test_other_band(self):
        with self.assertRaisesRegex(PipelineValueError, "band Y is not one of"):
            measure_wings(replace(self.inputs, band="Y"), self.path_2mass)

    def test_profile_of_a_star(self):
        field = psfwing._read_field(self.inputs, self.path_2mass)
        tree = cKDTree(np.c_[field.x, field.y])
        k = len(self.x) - 8  # the brightest star, in the middle of the lower row
        x, y, flux = self.x[k], self.y[k], self.flux[k]
        profile, _, n6 = psfwing._profile(field, tree, x, y, 160, 14, 0.02)
        r = (RADII > 15) & (RADII < 30)  # outside the saturated core
        np.testing.assert_allclose(profile[r] - 3, flux * self.tile_law(RADII[r]), 0.01)
        self.assertAlmostEqual(n6, np.pi * RNORM**2, delta=6)
        self.assertTrue(np.isnan(profile[RADII > 165]).all())
        near_edge = psfwing._profile(field, tree, 100.0, y, 160, 14, 0.02)
        self.assertIsNone(near_edge)

    def test_law_of_the_tile(self):
        field = psfwing._read_field(self.inputs, self.path_2mass)
        law, radius = psfwing._tile_law(field)
        self.assertGreater(law.r[-1], 150)
        self.assertGreaterEqual(radius, 150)
        for r_max, rtol in ((50, 0.012), (100, 0.05)):
            r = law.r[law.r < r_max]
            np.testing.assert_allclose(law(r), self.tile_law(r), rtol=rtol)

    def test_law_ends_at_a_gap(self):
        """A ring beyond one without signal is noise, also if it is positive."""
        s = np.where(RADII > R_NEAR, RADII**-3.0, np.nan)
        s[(RADII > 100) & (RADII < 120)] = -1e-9
        with (
            mock.patch.object(psfwing, "_measure_profiles"),
            mock.patch.object(psfwing, "_stack_law", return_value=(s, None, None)),
        ):
            law, radius = psfwing._tile_law(None)
        self.assertEqual(radius, 95)
        self.assertTrue(80 < law.r[-1] < radius)

    def test_scales_and_laws_of_a_stack(self):
        hdus = measure_wings(self.inputs, self.path_2mass)
        self.assertEqual([h.name for h in hdus], ["SCALE", "TILE_LAW", "I_1"])
        wings, scale, tile_law = load_wings(hdus, "T")
        self.assertEqual(sorted(scale), [(1, 1), (1, 2)])
        # flux in 6-30 px: about 0.3 in the tile, between the detectors in the stack
        w = [law.flux(6, 30) for law in self.stack_laws]
        self.assertGreaterEqual(hdus[0].header["PSFWINGR"], 150)
        t, w_tile = hdus[0].data, hdus[0].header["W_TILE"]
        self.assertAlmostEqual(w_tile, self.tile_law.flux(6, 30), delta=0.003)
        self.assertTrue(w[0] < t["W_STACK"][0] < w[1])
        r = RADII[(RADII > 6) & (RADII < 30)]
        self.assertTrue((wings[1](r) > self.stack_laws[0](r)).all())
        self.assertTrue((wings[1](r) < self.stack_laws[1](r)).all())
        # difference between the detectors: light at 6.5-12 px
        light = [law.flux(6.5, 12) for law in self.stack_laws]
        dev = light[1] - light[0]
        self.assertAlmostEqual(t["DEV"][1] - t["DEV"][0], dev, delta=0.05 * dev)
        self.assertGreater(t["NSTARS"].min(), 15)
        g = (1 + w_tile) / (1 + t["W_STACK"] + t["DEV"])
        np.testing.assert_allclose([scale[1, 1], scale[1, 2]], g, rtol=1e-12)
        # the measured law of the tile, not that of the stack
        r = RADII[(RADII > 4) & (RADII < 50)]
        np.testing.assert_allclose(tile_law(r), self.tile_law(r), rtol=0.012)
        # the outer halo is that of the tile
        g_stack = (1 + w_tile) / (1 + t["W_STACK"][0])
        r = np.array([35.0, 50.0, 70.0])
        np.testing.assert_allclose(wings[1](r), self.tile_law(r) / g_stack, rtol=0.025)

    def changed_file(self, suffix, change) -> str:
        """Copy of a file of the tile or stack after ``change(hdul)``."""
        path = os.path.join(self.folder, "changed" + os.path.basename(suffix))
        with fits.open(suffix) as f:
            change(f)
            f.writeto(path, overwrite=True)
        return path

    def test_no_usable_star_names_the_file(self):
        def saturated(hdul):
            for h in hdul[1:]:
                h.data = np.ones_like(h.data)

        path = self.changed_file(
            self.path_stack.replace(".fits", ".satmap.fits"), saturated
        )
        stacks = tuple(replace(s, path_satmap=path) for s in self.inputs.stacks)
        with self.assertRaisesRegex(
            PipelineValueError, "T_01.stack.fits: wing law: no unsaturated star"
        ):
            measure_wings(replace(self.inputs, stacks=stacks), self.path_2mass)

    def test_magnitudes_of_the_band_of_the_tile(self):
        """In Ks the stars are chosen by Kmag; their H is no use then."""

        def red(hdul):
            table = Table(hdul[1].data)
            table["Kmag"] = table["Hmag"]
            table["Hmag"] = 13.0
            hdul[1] = fits.BinTableHDU(table)

        path = self.changed_file(self.path_2mass, red)
        with self.assertLogs("vircampype.tools.psfwing", "INFO") as logs:
            old = measure_wings(self.inputs, self.path_2mass)
        n = old[0].data["NSTARS"]
        expected = f"{(n < 15).sum()} of 2 detectors have fewer than 15 unsaturated"
        self.assertIn(expected, "".join(logs.output))
        new = measure_wings(replace(self.inputs, band="Ks"), path)
        for a, b in zip(new, old):
            for c in a.data.names:
                np.testing.assert_array_equal(a.data[c], b.data[c])
        with self.assertRaisesRegex(PipelineValueError, "no saturated star usable"):
            measure_wings(self.inputs, path)

    def test_law_not_measured_far_enough(self):
        # without the stars of H < 7.5 there is no halo to measure: extrapolated
        def faint(hdul):
            hdul[1].data["Hmag"][hdul[1].data["Hmag"] < 7.5] = 12.0

        path = self.changed_file(self.path_2mass, faint)
        with self.assertLogs("vircampype.tools.psfwing", "INFO") as logs:
            hdus = measure_wings(self.inputs, path)
        radius = hdus[0].header["PSFWINGR"]
        self.assertTrue(30 <= radius < 150)
        self.assertRegex(logs.output[0], rf"T.fits: wing law .* to {radius:g} px")
        law = load_wings(hdus, "T")[0][1]
        self.assertTrue((np.diff(law(RADII[RADII > 20])) < 0).all())
        # the flux in 6-30 px sets the scale of every detector
        message = r"T.fits: wing law measured only out to 27 px, not 30"
        with (
            mock.patch.object(psfwing, "_reached", return_value=27.0),
            self.assertRaisesRegex(PipelineValueError, message),
        ):
            measure_wings(self.inputs, path)

    def test_law_that_grows_outwards_names_the_file(self):
        s = 1e-3 * RADII**-3.0
        s = np.where(RADII > 27, 1e-3 * (27**-3.0) * (RADII / 27), s)
        law = s, *psfwing._stack_law(self.profiles())[1:]
        for calls, name in (([law], "T.fits"), ([mock.DEFAULT, law], "T_01.stack")):
            with (
                self.subTest(name),
                mock.patch.object(
                    psfwing, "_stack_law", wraps=psfwing._stack_law, side_effect=calls
                ),
                self.assertRaisesRegex(PipelineValueError, f"{name}.*: outer slope"),
            ):
                measure_wings(self.inputs, self.path_2mass)

    def profiles(self) -> dict[str, np.ndarray]:
        return psfwing._measure_profiles(
            psfwing._read_field(self.inputs, self.path_2mass)
        )

    def test_missing_inputs_are_named(self):
        def without(hdul):
            hdul[2].columns.del_col("ELLIPTICITY")

        catalog = self.changed_file(self.inputs.path_catalog, without)
        bare = tuple(replace(s, path_satmap=None) for s in self.inputs.stacks)
        for changes, message in (
            ({"path_catalog": catalog}, "changedT.full.fits.tab: .*ELLIPTICITY"),
            ({"stacks": ()}, "T.fits: no stacks"),
            ({"stacks": bare}, "T.fits: no saturation maps"),
        ):
            with (
                self.subTest(message),
                self.assertRaisesRegex(PipelineValueError, message),
            ):
                measure_wings(replace(self.inputs, **changes), self.path_2mass)
        header, xy = fits.getheader(self.path_tile), np.array([self.x, self.y])
        with self.assertRaisesRegex(PipelineFileNotFoundError, "none.fits"):
            path = os.path.join(self.folder, "none.fits")
            saturated_stars(self.satmap, header, path, "Hmag", xy)
        with self.assertRaisesRegex(PipelineValueError, "T_2mass.fits: .*Jmag"):
            saturated_stars(self.satmap, header, self.path_2mass, "Jmag", xy)


if __name__ == "__main__":
    unittest.main()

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
from vircampype.tools.psfinputs import ClipLog, PsfInputs, psf_inputs
from vircampype.tools.psfwing import (
    R_NEAR,
    RADII,
    RNORM,
    Wing,
    load_wings,
    measure_wings,
    saturated_records,
)
from vircampype.tools.satmap import saturation_map_path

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


def _clip_log(inputs: PsfInputs, x=(), y=()) -> ClipLog:
    """Tile pixels (0-based) that the coadd rejected in every detector that has them."""
    pixels = np.array(
        [(a + 1, b + 1) for a, b in zip(x, y)], [("x", "i4"), ("y", "i4")]
    )
    keys = [(s.exposure, s.detector) for s in inputs.detectors]
    return ClipLog("T.clip.log", dict.fromkeys(keys, pixels))


def _measure(inputs: PsfInputs, path_2mass: str) -> list[fits.BinTableHDU]:
    return measure_wings(inputs, path_2mass, _clip_log(inputs))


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
        t = Table(rows=list(rows), names=("EXPOSURE", "DETECTOR", "G"))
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
            (self.tables(offsets=(1,)), r"^T: wing laws of exposures \[1\]"),
            (self.tables(offsets=(1, 2, 3)), r"^T: wing laws of exposures \[1, 2, 3\]"),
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


class TestWingLaw(unittest.TestCase):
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
        s, found, c = psfwing._wing_law(d)
        r = (RADII > 3.5) & (RADII < 90)
        np.testing.assert_allclose(s[r], law(RADII[r]), rtol=0.01)
        np.testing.assert_allclose(found, flux, rtol=0.01)
        np.testing.assert_allclose(c, sky, atol=0.1)


class TestSaturatedRecords(unittest.TestCase):
    @staticmethod
    def records(*rows: str) -> tuple[list[tuple[float, float]], list[str]]:
        """Centers x, y, and a map with the number of the record on its pixels. X in the
        input is a marked pixel, + one above and - one below half of SATURATE."""
        chars = np.array([list(row) for row in rows])
        image = np.select([chars == "+", chars == "-"], [51.0, 49.0], -500.0)
        image[chars == "n"] = np.nan
        t, pixels = saturated_records(chars == "X", image, 100.0)
        out = np.full(chars.shape, " ")
        out[pixels[0], pixels[1]] = pixels[2].astype(str)
        assert np.bincount(pixels[2], minlength=len(t)).tolist() == t["NPIX"].tolist()
        centers = list(zip(t["x"].round(3).tolist(), t["y"].round(3).tolist()))
        return centers, ["".join(row) for row in out]

    def test_ring_that_is_marked_in_part(self):
        """One marked pixel; the core reads low and is part of the star."""
        centers, regions = self.records(
            "         ",
            "  -+++-  ",
            " -++ ++- ",
            " -+   X- ",
            " -++ ++- ",
            "  -+++-  ",
        )
        self.assertEqual(centers, [(4, 3)])
        self.assertEqual(
            regions,
            [
                "         ",
                "   000   ",
                "  00000  ",
                "  00000  ",
                "  00000  ",
                "   000   ",
            ],
        )

    def test_pieces_of_a_ring_and_islands(self):
        """Pieces that touch over a corner are one region, and marked pixels in the hole
        of a region belong to it."""
        centers, regions = self.records(
            "  XX+  ",
            " X   + ",
            "X  X  +",
            "+     X",
            "X     +",
            " X   X ",
            "  X++  ",
        )
        self.assertEqual((centers, sum("0" in r for r in regions)), ([(3, 3)], 7))
        self.assertEqual("".join(regions).count("0"), 37)

    def test_two_stars(self):
        """Two while their bright regions do not touch, whatever the distance."""
        rows = ("X+ +X", "++ ++")
        self.assertEqual(self.records(*rows)[0], [(0.5, 0.5), (3.5, 0.5)])
        rows = ("X+++X", "++-++")
        self.assertEqual(len(self.records(*rows)[0]), 1)  # known limit

    def test_only_with_a_marked_pixel(self):
        """Bright stars that are not saturated, and pixels without data."""
        centers, regions = self.records("++ nXn", "++ n-n")
        self.assertEqual((centers, regions), ([(4, 0)], ["    0 ", "      "]))
        self.assertEqual(self.records("+++", "+ +")[0], [])
        self.assertEqual(self.records("X  ", "   ", "  X")[0], [(0, 0), (2, 2)])

    def test_same_stars_from_any_type_of_image(self):
        """The pixel is above the level only in double precision."""
        image = np.array([[90.0, 50.000001]])
        for dtype in ("f4", "f8", ">f8"):
            records, pixels = saturated_records(
                np.array([[1, 0]]), image.astype(dtype), 100.0
            )
            with self.subTest(dtype=dtype):
                self.assertEqual(records["NPIX"].tolist(), [1])
                self.assertEqual(pixels.dtype, np.dtype("i4"))

    def test_center_without_the_arm(self):
        disk = np.hypot(*np.mgrid[-12:13, -12:13]) <= 12
        area = np.zeros((60, 120), bool)
        area[20:45, 10:35] = disk
        area[31:34, 34:90] = True  # an arm along a spike
        rows = ["".join("X" if v else " " for v in row) for row in area]
        ((x, y),) = self.records(*rows)[0]
        np.testing.assert_allclose([x, y], [22, 32], atol=0.5)


class TestMeasureWings(unittest.TestCase):
    """A tile, and an exposure with another seeing in each of its two detectors."""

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
        cls.tile_law, cls.detector_laws = Law(2.6), (Law(2.3), Law(3.2))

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
        images = [_render(law, cls.x, cls.y, cls.flux) for law in cls.detector_laws]
        parts = [images[0][:, :half], images[1][:, half:]]
        maps = [(p > 0.95 * SATURATE).astype("u1") for p in parts]
        cls.path_exposure = path.format("_01.resamp.fits")
        for data, suffix in (
            (parts, ".fits"),
            ([ones[:, :half]] * 2, ".weight.fits"),
            (maps, ".satmap.fits"),
        ):
            hdul = fits.HDUList([fits.PrimaryHDU(header=fits.Header({"FILTER": "H"}))])
            for k, d in enumerate(data):
                h = _header(NX / 2 + 0.5 - k * half)
                h["SATURATE"], h["GAIN"] = SATURATE, 40.0
                hdul.append(fits.ImageHDU(d, h))
            hdul.writeto(cls.path_exposure.replace(".fits", suffix))
        cls.inputs = psf_inputs(
            cls.path_tile, [cls.path_exposure], [saturation_map_path(cls.path_exposure)]
        )

    def test_records_and_magnitudes(self):
        t = psfwing._read_field(self.inputs, self.path_2mass).sat
        self.assertEqual(len(t), 10)
        order = np.lexsort((t["x"], np.rint(t["y"] / 400)))
        np.testing.assert_allclose(t["x"][order], self.x[-10:], atol=0.5)
        np.testing.assert_allclose(t["y"][order], self.y[-10:], atol=0.5)
        # one of them has two 2MASS stars: the brighter one
        np.testing.assert_allclose(t["MAG"][order], self.mag)
        self.assertGreaterEqual(t["NPIX"].sum(), self.satmap.sum())

    def test_magnitude_of_a_star_on_a_region(self):
        """The brightest star on the pixels or next to them, whatever its distance from
        the center."""
        satmap = np.zeros(SHAPE)
        satmap[500, 600:650] = satmap[700, 600] = 1
        records, pixels = saturated_records(satmap, satmap, 100.0)
        header = fits.getheader(self.path_tile)
        x = np.array([650.4, 610.0, 651.6, 600.0, 640.0])
        y = np.array([501.4, 499.0, 500.0, 702.0, 502.0])
        ra, dec = WCS(header).all_pix2world(x, y, 0)
        table = Table({"RAJ2000": ra, "DEJ2000": dec, "Hmag": [8.0, 9, 5, 6, 4]})
        path = os.path.join(self.folder, "region.fits")
        table.write(path, overwrite=True)
        psfwing._add_magnitudes(records, pixels, header, path, "Hmag")
        np.testing.assert_array_equal(records["MAG"], [8, np.nan])
        # a star outside the tile cannot be the one of a region at its edge
        satmap[:] = 0
        satmap[300, 0] = satmap[0, 300] = satmap[-1, 400] = satmap[400, -1] = 1
        records, pixels = saturated_records(satmap, satmap, 100.0)
        ny, nx = SHAPE
        x = np.array([-1.0, 0.0, 300.0, 400.0, nx])
        y = np.array([300.0, 301.0, -1.0, ny, 400.0])
        ra, dec = WCS(header).all_pix2world(x, y, 0)
        table = Table({"RAJ2000": ra, "DEJ2000": dec, "Hmag": [3.0, 9, 3, 3, 3]})
        table.write(path, overwrite=True)
        psfwing._add_magnitudes(records, pixels, header, path, "Hmag")
        found = dict(zip(records["x"], records["MAG"]))
        self.assertEqual(found.pop(0), 9)
        self.assertEqual(len(found), 3)
        self.assertTrue(np.isnan(list(found.values())).all())
        none, no_pixels = saturated_records(satmap * 0, satmap, 100.0)
        psfwing._add_magnitudes(none, no_pixels, header, path, "Hmag")
        self.assertEqual((len(none), none.colnames), (0, ["x", "y", "NPIX", "MAG"]))

    def test_star_without_a_magnitude(self):
        """Its record stays, and its light keeps the stars around it out of the law."""

        def without(hdul):
            hdul[1].data["DEJ2000"][-3] += 30 / 3600  # not near any record

        path = self.changed_file(self.path_2mass, without)
        field = psfwing._read_field(self.inputs, path)
        self.assertEqual((len(field.sat), np.isnan(field.sat["MAG"]).sum()), (10, 1))
        x, y = (field.sat[c][np.isnan(field.sat["MAG"])][0] for c in ("x", "y"))
        found = psfwing._measure_profiles(field)
        near = np.hypot(found["x"] - x, found["y"] - y) < 250
        self.assertFalse(near.any())
        everything = psfwing._read_field(self.inputs, self.path_2mass)
        found = psfwing._measure_profiles(everything)
        self.assertTrue((np.hypot(found["x"] - x, found["y"] - y) < 250).any())

    def test_record_next_to_a_star(self):
        """A record without a magnitude keeps every star near it out of the law, at any
        distance from it; only its own record does not count for a saturated star."""
        field = psfwing._read_field(self.inputs, self.path_2mass)

        def stars(x=None, y=None):
            sat = field.sat.copy()
            if x is not None:
                sat.add_row((x, y, 1, np.nan))
            d = psfwing._measure_profiles(replace(field, sat=sat))
            return {(k, *xy) for k, *xy in zip(d["sample"], d["x"], d["y"])}

        everything = stars()
        self.assertEqual({k for k, *_ in everything}, {0, 1, 2})
        for sample, radius in ((0, 250), (1, 260), (2, 420)):
            x, y = min(s for s in everything if s[0] == sample)[1:]
            for d in (0, 2, 5, 6, radius - 1, radius + 1):
                with self.subTest(sample=sample, d=d):
                    found = (sample, x, y) in stars(x, y - d)
                    self.assertEqual(found, d > radius)

    def test_pixels_of_the_profiles(self):
        field = psfwing._read_field(self.inputs, self.path_2mass)
        d = psfwing._measure_profiles(field)
        for x, sample, npix in zip(d["x"], d["sample"], d["npix"]):
            record = field.sat["NPIX"][field.sat["x"] == x]
            self.assertEqual(npix, record[0] if sample else 0)

    def test_other_band(self):
        with self.assertRaisesRegex(PipelineValueError, "band Y is not one of"):
            _measure(replace(self.inputs, band="Y"), self.path_2mass)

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
            mock.patch.object(psfwing, "_wing_law", return_value=(s, None, None)),
        ):
            law, radius = psfwing._tile_law(None)
        self.assertEqual(radius, 95)
        self.assertTrue(80 < law.r[-1] < radius)

    def test_scales_and_laws_of_an_exposure(self):
        hdus = _measure(self.inputs, self.path_2mass)
        self.assertEqual([h.name for h in hdus], ["SCALE", "TILE_LAW", "I_001"])
        wings, scale, tile_law = load_wings(hdus, "T")
        self.assertEqual(sorted(scale), [(1, 1), (1, 2)])
        # flux in 6-30 px: about 0.3 in the tile, between the detectors in the exposure
        w = [law.flux(6, 30) for law in self.detector_laws]
        self.assertGreaterEqual(hdus[0].header["PSFWINGR"], 150)
        t, w_tile = hdus[0].data, hdus[0].header["W_TILE"]
        self.assertAlmostEqual(w_tile, self.tile_law.flux(6, 30), delta=0.003)
        self.assertTrue(w[0] < t["W_EXP"][0] < w[1])
        r = RADII[(RADII > 6) & (RADII < 30)]
        self.assertTrue((wings[1](r) > self.detector_laws[0](r)).all())
        self.assertTrue((wings[1](r) < self.detector_laws[1](r)).all())
        # difference between the detectors: light at 6.5-12 px
        light = [law.flux(6.5, 12) for law in self.detector_laws]
        dev = light[1] - light[0]
        self.assertAlmostEqual(t["DEV"][1] - t["DEV"][0], dev, delta=0.05 * dev)
        self.assertGreater(t["NSTARS"].min(), 15)
        g = (1 + w_tile) / (1 + t["W_EXP"] + t["DEV"])
        np.testing.assert_allclose([scale[1, 1], scale[1, 2]], g, rtol=1e-12)
        # the measured law of the tile, not that of the exposure
        r = RADII[(RADII > 4) & (RADII < 50)]
        np.testing.assert_allclose(tile_law(r), self.tile_law(r), rtol=0.012)
        # the outer halo is that of the tile
        g_exp = (1 + w_tile) / (1 + t["W_EXP"][0])
        r = np.array([35.0, 50.0, 70.0])
        np.testing.assert_allclose(wings[1](r), self.tile_law(r) / g_exp, rtol=0.025)

    def test_rejected_pixels_are_not_measured(self):
        """Hits in the exposure that are not in the tile, next to the core of 2 of 3
        unsaturated stars."""
        clean = _measure(self.inputs, self.path_2mass)[0]
        hit = np.arange(len(self.x) - 10) % 3 > 0
        x, y = (np.rint(a[:-10][hit]).astype(int) for a in (self.x + 3, self.y))

        def hits(hdul):
            for h, s in zip(hdul[1:], self.inputs.detectors):
                on = (x >= s.x0) & (x < s.x0 + s.shape[1])
                h.data[y[on], x[on] - s.x0] += 20000

        path = self.changed_file(self.path_exposure, hits)
        detectors = tuple(replace(s, path=path) for s in self.inputs.detectors)
        inputs = replace(self.inputs, detectors=detectors)
        log = _clip_log(inputs, x, y)
        image, weight, good = psfwing._paste(list(detectors), SHAPE, log)
        for a in (image, weight, good):
            self.assertFalse(a[y, x].any())
        self.assertEqual((weight == 0).sum(), len(set(zip(x, y))))
        # a detector outside of the tile, as in a mosaic of a fixed region, adds nothing
        for x0, y0 in ((SHAPE[1] + 1, 0), (0, -detectors[0].shape[0] - 1)):
            outside = replace(detectors[0], x0=x0, y0=y0)
            more = psfwing._paste([*detectors, outside], SHAPE, log)
            for a, b in zip((image, weight, good), more):
                np.testing.assert_array_equal(a, b)
        with_hits = _measure(inputs, self.path_2mass)[0]
        without = measure_wings(inputs, self.path_2mass, log)[0]
        self.assertTrue((without.data["NSTARS"] < 0.5 * clean.data["NSTARS"]).all())
        g, bad, same = (h.data["G"] for h in (clean, with_hits, without))
        self.assertTrue((bad - g > 0.015).all())
        np.testing.assert_allclose(same, g, atol=0.002)

    def changed_file(self, suffix, change) -> str:
        """Copy of a file of the tile or exposure after ``change(hdul)``."""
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
            self.path_exposure.replace(".fits", ".satmap.fits"), saturated
        )
        detectors = tuple(replace(s, path_satmap=path) for s in self.inputs.detectors)
        with self.assertRaisesRegex(
            PipelineValueError, "T_01.resamp.fits: wing law: no unsaturated star"
        ):
            _measure(replace(self.inputs, detectors=detectors), self.path_2mass)

    def test_magnitudes_of_the_band_of_the_tile(self):
        """In Ks the stars are chosen by Kmag; their H is no use then."""

        def red(hdul):
            table = Table(hdul[1].data)
            table["Kmag"] = table["Hmag"]
            table["Hmag"] = 13.0
            hdul[1] = fits.BinTableHDU(table)

        path = self.changed_file(self.path_2mass, red)
        with self.assertLogs("vircampype.tools.psfwing", "INFO") as logs:
            old = _measure(self.inputs, self.path_2mass)
        n = old[0].data["NSTARS"]
        expected = f"{(n < 15).sum()} of 2 detectors have fewer than 15 unsaturated"
        self.assertIn(expected, "".join(logs.output))
        new = _measure(replace(self.inputs, band="Ks"), path)
        for a, b in zip(new, old):
            for c in a.data.names:
                np.testing.assert_array_equal(a.data[c], b.data[c])
        with self.assertRaisesRegex(PipelineValueError, "no saturated star usable"):
            _measure(self.inputs, path)

    def test_law_not_measured_far_enough(self):
        # without the stars of H < 7.5 there is no halo to measure: extrapolated
        def faint(hdul):
            hdul[1].data["Hmag"][hdul[1].data["Hmag"] < 7.5] = 12.0

        path = self.changed_file(self.path_2mass, faint)
        with self.assertLogs("vircampype.tools.psfwing", "INFO") as logs:
            hdus = _measure(self.inputs, path)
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
            _measure(self.inputs, path)

    def test_law_that_grows_outwards_names_the_file(self):
        s = 1e-3 * RADII**-3.0
        s = np.where(RADII > 27, 1e-3 * (27**-3.0) * (RADII / 27), s)
        law = s, *psfwing._wing_law(self.profiles())[1:]
        for calls, name in (([law], "T.fits"), ([mock.DEFAULT, law], "T_01.resamp")):
            with (
                self.subTest(name),
                mock.patch.object(
                    psfwing, "_wing_law", wraps=psfwing._wing_law, side_effect=calls
                ),
                self.assertRaisesRegex(PipelineValueError, f"{name}.*: outer slope"),
            ):
                _measure(self.inputs, self.path_2mass)

    def profiles(self) -> dict[str, np.ndarray]:
        return psfwing._measure_profiles(
            psfwing._read_field(self.inputs, self.path_2mass)
        )

    def test_missing_inputs_are_named(self):
        def without(hdul):
            hdul[2].columns.del_col("ELLIPTICITY")

        catalog = self.changed_file(self.inputs.path_catalog, without)
        bare = tuple(replace(s, path_satmap=None) for s in self.inputs.detectors)
        for changes, message in (
            ({"path_catalog": catalog}, "changedT.full.fits.tab: .*ELLIPTICITY"),
            ({"detectors": ()}, "T.fits: no exposures"),
            ({"detectors": bare}, "T.fits: no saturation maps"),
        ):
            with (
                self.subTest(message),
                self.assertRaisesRegex(PipelineValueError, message),
            ):
                _measure(replace(self.inputs, **changes), self.path_2mass)
        for path, message in (
            (os.path.join(self.folder, "none.fits"), "none.fits"),
            (
                self.changed_file(
                    self.path_2mass, lambda f: f[1].columns.del_col("Hmag")
                ),
                "Hmag",
            ),
        ):
            with (
                self.subTest(message),
                self.assertRaisesRegex(
                    (PipelineFileNotFoundError, PipelineValueError),
                    f"{path}: .*{message}",
                ),
            ):
                psfwing._read_field(self.inputs, path)

    def test_positions_that_are_not_finite(self):
        def bad_source(hdul):
            hdul[2].data["YWIN_IMAGE"][3] = np.nan

        def bad_star(hdul):
            hdul[1].data["RAJ2000"][3] = np.nan

        catalog = self.changed_file(self.inputs.path_catalog, bad_source)
        with self.assertRaisesRegex(
            PipelineValueError, f"{catalog}: 1 sources without a position"
        ):
            psfwing._read_field(replace(self.inputs, path_catalog=catalog), "")
        path = self.changed_file(self.path_2mass, bad_star)
        with self.assertRaisesRegex(PipelineValueError, f"{path}: star without a pos"):
            psfwing._read_field(self.inputs, path)


if __name__ == "__main__":
    unittest.main()

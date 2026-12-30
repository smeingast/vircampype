"""Zero point, SX sources and forced rows of the PSF photometry (tools/psfrows.py)."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
from astropy.wcs import WCS

from tests.test_psffit import SATSTAR, SmallTile
from vircampype.pipeline.errors import PipelineError, PipelineValueError
from vircampype.tools import psffit, psfmix, psfrows
from vircampype.tools.psfrows import (
    POSITION_ERRORS,
    Reference,
    assign_sources,
    forced_rows,
    magnitude,
    read_reference,
    read_sx,
    zero_point,
)


def _header() -> fits.Header:
    """0.36 arcsec per pixel."""
    h = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"})
    h["CRVAL1"], h["CRVAL2"], h["CRPIX1"], h["CRPIX2"] = 280.0, -37.0, 1500.5, 1500.5
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -1e-4, 0.0, 0.0, 1e-4
    return h


class TestZeroPoint(unittest.TestCase):
    ZP = 24.7

    def setUp(self):
        rng = np.random.default_rng(1)
        n = 400
        grid = np.meshgrid(np.arange(20) * 140 + 100.0, np.arange(20) * 140 + 100.0)
        x, y = (g.ravel() + rng.uniform(-9, 9, n) for g in grid)
        self.mag = rng.uniform(12, 15, n)
        ra, dec = WCS(_header()).all_pix2world(x, y, 0)
        flux = 10 ** (-0.4 * (self.mag - self.ZP))
        self.cat = Table({"X_TILE": x, "Y_TILE": y, "RA": ra, "DEC": dec})
        self.cat["FLUX"], self.cat["DFLUX"] = flux, 0.001 * flux
        self.cat["VALID"], self.cat["SUPPORT"] = True, 1.0
        err = np.full(n, 0.02)
        noise = rng.normal(0, 0.02, n)
        self.ref = Reference(
            (12.0, 14.5), SkyCoord(ra, dec, unit="deg"), self.mag + noise, err
        )

    def fit(self, cat=None, ref=None):
        return zero_point("T", cat or self.cat, _header(), ref or self.ref)[0]

    def test_zero_point(self):
        zp, err, n = self.fit()
        self.assertAlmostEqual(zp, self.ZP, delta=4 * 0.02 / np.sqrt(n))
        # drawn from 9 blocks only, so the error itself is uncertain
        self.assertAlmostEqual(err * np.sqrt(n) / 0.02, 1, delta=0.6)
        inside = (self.ref.mag >= 12) & (self.ref.mag <= 14.5)
        self.assertLessEqual(n, inside.sum())
        self.assertGreater(n, 0.95 * inside.sum())
        nan = (np.nan, 0, 0)
        with (
            mock.patch.object(psfrows, "get_zeropoint", return_value=nan),
            self.assertRaisesRegex(PipelineError, "^T: get_zeropoint gives nan"),
        ):
            self.fit()

    def test_share_and_calibrators(self):
        self.cat["FLUX"][5] *= 3  # clipped
        near = self.cat[:3].copy()  # neighbors 5 px from the first three rows
        near["X_TILE"] += 5
        near["FLUX"] *= [0.02, 0.005, 0.02]
        cat = vstack([self.cat, near])
        (zp, _, n), share, used = zero_point("T", cat, _header(), self.ref)
        x, y, flux = (np.asarray(cat[c]) for c in ("X_TILE", "Y_TILE", "FLUX"))
        expected = psfrows._neighbor_share(x, y, flux, psfrows.ISO_RADIUS / 0.36)
        np.testing.assert_array_equal(share, expected)
        np.testing.assert_allclose(share[:4], [0.02, 0.005, 0.02, 0])
        self.assertEqual((len(used), used.sum()), (len(cat), n))
        self.assertFalse(used[[0, 2, 5]].any() or used[-3:].any())
        self.assertLess(share[used].max(), psfrows.ISO_SHARE)
        i = np.flatnonzero(used)  # row k of the first 400 is star k of the reference
        w = 1 / (
            self.ref.err[i] ** 2
            + np.hypot(psfrows.FLUX_SCALE * 2.5 / np.log(10) * 0.001, 0.0095) ** 2
        )
        mean = np.average(self.ref.mag[i] + 2.5 * np.log10(flux[i]), weights=w)
        self.assertAlmostEqual(mean, zp, places=9)

    def test_stars_that_do_not_count(self):
        n = self.fit()[2]
        # all of these are 0.3 mag off, which the clipping alone would not catch
        cat = self.cat.copy()
        third = np.arange(len(cat)) % 3 == 0
        cat["FLUX"][third] *= 1.3
        self.assertGreater(abs(self.fit(cat)[0] - self.ZP), 0.02)
        for change in (
            lambda t: t["VALID"].__setitem__(third, False),
            lambda t: t["SUPPORT"].__setitem__(third, 0.9998),
            lambda t: t["RA"].__setitem__(third, np.nan),
        ):
            bad = cat.copy()
            change(bad)
            zp, _, left = self.fit(bad)
            self.assertAlmostEqual(zp, self.ZP, delta=0.005)
            self.assertLess(left, 0.75 * n)

    def test_neighbors(self):
        x = np.array([100.0, 105.0, 200.0, 300.0, 300.0])
        flux = np.array([100.0, 2.0, 5.0, np.nan, 7.0])
        share = psfrows._neighbor_share(x, np.zeros(5), flux, 8.0)
        np.testing.assert_allclose(share, [0.02, 50, 0, np.nan, 0])

    def test_too_few_stars(self):
        ref = Reference((14.4, 14.5), self.ref.sky, self.ref.mag, self.ref.err)
        with self.assertRaisesRegex(PipelineValueError, "^T: zero point needs 100"):
            self.fit(ref=ref)
        far = SkyCoord(self.ref.sky.ra, self.ref.sky.dec + 1 * self.ref.sky.dec.unit)
        ref = Reference((12.0, 14.5), far, self.ref.mag, self.ref.err)
        with self.assertRaisesRegex(PipelineValueError, " 0 matched"):
            self.fit(ref=ref)

    def test_magnitude(self):
        mag = magnitude(np.array([100.0, 0.0, -5.0, np.nan]), 25.0)
        np.testing.assert_allclose(mag, [20.0, np.nan, np.nan, np.nan])


class TestReference(unittest.TestCase):
    def test_limits_and_cleaning(self):
        table = Table({"RAJ2000": [1.0, 2.0, 3.0], "DEJ2000": [4.0, 5.0, 6.0]})
        table["Kmag"] = np.ma.masked_array([12.0, 13.0, 14.0], [False, False, True])
        table["e_Kmag"] = [0.01, 0.02, 0.03]
        master = SimpleNamespace(
            key_ra="RAJ2000",
            key_dec="DEJ2000",
            path_mag_lo_auto="lo.json",
            paths_full=["M.tab"],
            setup=SimpleNamespace(phot_reference_catalog="2MASS"),
            mag_lim=lambda band: (11.754, 14.5),
            translate_passband=lambda band: "Kmag",
            get_purge_index=lambda passband: np.array([False, True, True]),
            file2table=lambda file_index: [table],
        )
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "T.ctab")

            def write(**cards):
                hdu = fits.BinTableHDU(Table({"A": [1.0]}))
                hdu.header.update(
                    {f"HIERARCH PYPE REFMAG {k}": v for k, v in cards.items()}
                )
                hdul = [fits.PrimaryHDU(), fits.BinTableHDU(), hdu]
                fits.HDUList(hdul).writeto(path, overwrite=True)

            write(LO=11.75, HI=14.5)
            ref = read_reference(master, "Ks", path)
            self.assertEqual(ref.limits, (11.754, 14.5))
            self.assertEqual((ref.mag.tolist(), ref.err.tolist()), ([13.0], [0.02]))
            self.assertAlmostEqual(ref.sky.ra.deg[0], 2.0)
            with self.assertRaisesRegex(PipelineValueError, "T.ctab: band Y"):
                read_reference(master, "Y", path)
            master.setup.phot_reference_catalog = "UKIDSS"
            with self.assertRaisesRegex(PipelineValueError, "UKIDSS, not 2MASS"):
                read_reference(master, "Ks", path)
            master.setup.phot_reference_catalog = "2MASS"
            table.rename_column("e_Kmag", "other")
            with self.assertRaisesRegex(PipelineValueError, "M.tab: .*e_Kmag"):
                read_reference(master, "Ks", path)
            write(LO=11.5, HI=14.5)
            with self.assertRaisesRegex(PipelineValueError, r"T.ctab: .*lo.json"):
                read_reference(master, "Ks", path)
            write(LO=11.75)
            with self.assertRaisesRegex(PipelineValueError, "T.ctab: .*REFMAG HI"):
                read_reference(master, "Ks", path)


class TestReadSx(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.sources = os.path.join(tmp.name, "T.sources.fits")
        self.ctab = os.path.join(tmp.name, "T.full.fits.ctab")
        self.x = np.array([10.0, 50.0, 90.0, 130.0])  # the full catalog
        self.used = np.array([2, 0, 3])  # its rows in the list
        ra, dec = WCS(_header()).all_pix2world(self.x[self.used], 0 * self.used, 0)
        self.table = Table({"ID": ["c", "a", "d"], "RA_ICRS": ra, "DEC_ICRS": dec})
        self.table["MAG"] = [15.0, 16.0, np.nan]
        self.table["CFLG"] = [False, True, False]
        for k, c in enumerate(POSITION_ERRORS):
            self.table[c] = np.arange(3.0) + k

    def read(self, x=None):
        fits.BinTableHDU(self.table).writeto(self.sources, overwrite=True)
        full = Table({"XWIN_IMAGE": (self.x if x is None else x) + 1})
        full["YWIN_IMAGE"], full["MAG_AUTO_CAL"] = 1.0, [11.0, 12.0, 13.0, 99.0]
        hdul = [fits.PrimaryHDU(), fits.BinTableHDU(), fits.BinTableHDU(full)]
        fits.HDUList(hdul).writeto(self.ctab, overwrite=True)
        return read_sx(self.sources, self.ctab, _header())

    def test_columns(self):
        t = self.read()
        self.assertEqual(t["SX_ID"].tolist(), ["c", "a", "d"])
        self.assertEqual(t["SX_VALID"].tolist(), [True, False, False])
        np.testing.assert_allclose(t["MAG_TOTAL"], [13.0, 11.0, np.nan])
        np.testing.assert_allclose(t["X"], self.x[self.used], atol=1e-6)
        np.testing.assert_allclose(t["RADECCORR"], [2, 3, 4])

    def test_lists_that_do_not_belong_together(self):
        with self.assertRaisesRegex(PipelineValueError, "ctab: rows do not belong"):
            self.read(self.x + 0.02)
        with self.assertRaisesRegex(PipelineValueError, "ctab: no sources, or"):
            self.read(np.where(self.x == 50, np.nan, self.x))
        with self.assertRaisesRegex(PipelineValueError, "ctab: rows do not belong"):
            self.table["RA_ICRS"][1] = self.table["RA_ICRS"][0]
            self.read()
        self.table["ID"][1] = "c"
        with self.assertRaisesRegex(PipelineValueError, "sources.fits: identifiers"):
            self.read()
        self.table["ID"] = ["c", "a", "d"]
        self.table["CFLG"] = True
        with self.assertRaisesRegex(PipelineValueError, "sources.fits: no valid"):
            self.read()
        self.table.remove_column("CFLG")
        with self.assertRaisesRegex(PipelineValueError, "sources.fits: .*CFLG"):
            self.read()


class TestAssignSources(unittest.TestCase):
    """Positions on a line; FWHM 2.2 px, matches within 0.9 px."""

    def assign(self, sx, cat):
        """``sx``: (x, valid), ``cat``: (x, valid, flux)."""
        x, valid = zip(*sx)
        s = Table({"X": x, "Y": np.zeros(len(x)), "SX_VALID": valid})
        s["SX_ID"] = [f"S{k}" for k in range(len(s))]
        x, valid, flux = zip(*cat)
        c = Table(
            {"X_TILE": x, "Y_TILE": np.zeros(len(x)), "VALID": valid, "FLUX": flux}
        )
        added = assign_sources(s, c, 2.2, 0.9)
        return c["SX_ROW"].tolist(), c["SX_MATCH"].tolist(), added.tolist()

    def test_match_link_and_forced(self):
        sx = [(0.0, True), (10.0, True), (20.0, True), (30.0, False)]
        cat = [
            (0.8, True, 1.0),
            (11.5, True, 1.0),
            (30.1, True, 1.0),
            (50.0, True, 1.0),
        ]
        self.assertEqual(self.assign(sx, cat), ([0, 1, 3, -1], [1, 2, 1, 0], [2]))

    def test_match_radius(self):
        args = Table({"X": [0.0], "Y": [0.0], "SX_VALID": [True], "SX_ID": ["S0"]})
        cat = Table({"X_TILE": [0.8], "Y_TILE": [0.0], "VALID": [True], "FLUX": [1.0]})
        for radius, match in ((0.9, 1), (0.7, 2)):  # 2: only a link
            assign_sources(args, cat, 2.2, radius)
            self.assertEqual(cat["SX_MATCH"].tolist(), [match])

    def test_valid_ones_are_matched_first(self):
        # the invalid SX source is closer, and the row that is not valid is closer
        sx, cat = [(0.0, False), (0.5, True)], [(0.1, True, 1.0)]
        self.assertEqual(self.assign(sx, cat), ([1], [1], []))
        sx, cat = [(0.0, True)], [(0.1, False, 1.0), (0.5, True, 1.0)]
        self.assertEqual(self.assign(sx, cat), ([-1, 0], [0, 1], []))
        # with no valid row the other one counts
        self.assertEqual(self.assign(sx, cat[:1]), ([0], [1], []))

    def test_links_need_a_free_valid_row(self):
        sx = [(0.0, True), (1.5, True)]
        self.assertEqual(self.assign(sx, [(0.1, True, 1.0)]), ([0], [1], [1]))
        self.assertEqual(self.assign(sx[:1], [(1.5, False, 1.0)]), ([-1], [0], [0]))
        self.assertEqual(self.assign(sx[:1], [(2.3, True, 1.0)]), ([-1], [0], [0]))

    def test_order_of_the_links(self):
        # the closest pair first: S1 takes the row, S0 the other one
        sx = [(0.0, True), (3.0, True)]
        cat = [(1.5, True, 1.0), (-2.0, True, 1.0)]
        self.assertEqual(self.assign([(0.0, True), (2.9, True)], cat)[0], [1, 0])
        # same distance: the brighter row; same row: the smaller identifier
        cat = [(-1.5, True, 1.0), (1.5, True, 2.0)]
        self.assertEqual(self.assign(sx[:1], cat)[0], [-1, 0])
        self.assertEqual(self.assign(sx, cat[1:]), ([0], [2], [1]))


class TestForcedRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.addClassCleanup(psfmix._close_weights)
        cls.tile = SmallTile(tmp.name)

    def test_flux_at_fixed_positions(self):
        tile, images = self.tile, self.tile.path("T.images.fits")
        # a model without sources: every star is still in the residual
        sky = np.full(tile.inputs.shape, 20.0, "f4")
        hdus = [fits.PrimaryHDU(np.zeros_like(sky)), fits.ImageHDU(sky, name="SKY")]
        fits.HDUList(hdus).writeto(images)
        rng = np.random.default_rng(1)
        k = rng.permutation(tile.x.size)[:150]  # in all blocks, in any order
        x = np.r_[tile.x[k], 230.0, SATSTAR[0]]
        y = np.r_[tile.y[k], 915.0, SATSTAR[1]]
        with tile.fit(2) as fit:
            t = forced_rows(fit, x, y, 1.0, images)
            with self.assertRaisesRegex(PipelineValueError, "T.fits: forced positions"):
                forced_rows(fit, x - 500, y, 1.0, images)
            none = forced_rows(fit, [], [], 1.0, images)
            other = tile.path("other.images.fits")
            hdus[1] = fits.ImageHDU(sky[:-1], name="SKY")
            fits.HDUList(hdus).writeto(other)
            with self.assertRaisesRegex(PipelineValueError, "other.images.fits: image"):
                forced_rows(fit, x, y, 1.0, other)
            fits.writeto(other, sky, overwrite=True)
            with self.assertRaisesRegex(PipelineValueError, "other.images.fits: .*SKY"):
                forced_rows(fit, x, y, 1.0, other)
        self.assertEqual((len(none), none.dtype), (0, t.dtype))
        np.testing.assert_array_equal(t["X_TILE"], x)
        np.testing.assert_array_equal(t["Y_TILE"], y)
        self.assertEqual(sorted(set(t["BLOCK"])), [0, 1, 100, 101])
        stars, no_data, saturated = t[:150], t[150], t[151]
        pull = (stars["FLUX"] - tile.flux[k]) / stars["DFLUX"]
        self.assertLess(abs(np.median(pull)), 0.4)
        self.assertAlmostEqual(1.4826 * np.median(np.abs(pull)), 1, delta=0.35)
        self.assertTrue(stars["VALID"].all())
        np.testing.assert_allclose(stars["SUPPORT"], 1)
        self.assertAlmostEqual(np.median(stars["RCHI2"]), 1, delta=0.2)
        np.testing.assert_allclose(
            stars["FRACFLUX"], 1, rtol=1e-6
        )  # nothing else there
        pull = stars["SPREAD_MODEL"] / stars["DSPREAD_MODEL"]
        self.assertLess(abs(np.median(pull)), 0.4)
        self.assertAlmostEqual(1.4826 * np.median(np.abs(pull)), 1, delta=0.35)
        for name in ("FLUX", "DFLUX", "SNR", *psfrows.STATISTICS, *psffit.SHAPES):
            self.assertTrue(np.isnan(no_data[name]))
        self.assertFalse(no_data["VALID"] or saturated["VALID"])
        self.assertLess(saturated["SUPPORT"], 0.8)

    def test_share_of_the_light(self):
        """Two thirds of all light belong to sources of the fit."""
        tile, images = self.tile, self.tile.path("share.images.fits")
        sky = np.full(tile.inputs.shape, 20.0, "f4")
        model = np.nan_to_num(fits.getdata(tile.inputs.path_tile) - sky) * 2 / 3
        hdus = [fits.PrimaryHDU(model.astype("f4")), fits.ImageHDU(sky, name="SKY")]
        fits.HDUList(hdus).writeto(images)
        fit = tile.fit()
        psffit._load(fit.tile)
        block = fit.blocks[0]
        k = np.flatnonzero(block.in_core(tile.x, tile.y))[:20]
        t = psfrows._forced_block(block, tile.x[k], tile.y[k], 1.0, images)
        np.testing.assert_allclose(t["FRACFLUX"], 1 / 3, rtol=1e-4)

    def test_shapes_of_both_kinds_of_rows(self):
        """The same source in the fit or not, with a neighbor that is subtracted or none."""
        tile, images = self.tile, self.tile.path("shapes.images.fits")
        fit = tile.fit()
        psffit._load(fit.tile)
        block = fit.blocks[0]
        k = np.flatnonzero(block.in_core(tile.x, tile.y))[:40]
        x, y, flux = tile.x[k], tile.y[k], tile.flux[k]
        plain, crowded = psffit.read_window(block), psffit.read_window(block)
        psf = psffit.window_psf(block, plain)
        stars, neighbors = np.zeros((2, *tile.inputs.shape), "f4")
        for image, shift, f in ((stars, 0, flux), (neighbors, 3, 2 * flux)):
            i, j = (np.round(v).astype(int) for v in (y, x + shift))
            for a, c, s in zip(i, j, psf(y, x + shift, stampsz=19) * f[:, None, None]):
                image[a - 9 : a + 10, c - 9 : c + 10] += s
        crowded.image = plain.image + neighbors
        sky = np.full(tile.inputs.shape, 20.0, "f4")
        forced = []
        for win, model in ((plain, 0 * sky), (crowded, neighbors)):
            hdus = [fits.PrimaryHDU(model), fits.ImageHDU(sky, name="SKY")]
            fits.HDUList(hdus).writeto(images, overwrite=True)
            with mock.patch.object(psfrows, "read_window", return_value=win):
                forced.append(psfrows._forced_block(block, x, y, 1.0, images))
        residual = crowded.image - sky - neighbors - stars
        fitted = psffit._fitted_shapes(residual, crowded.good, x, y, flux, psf)
        for c, v in zip(psffit.SHAPES, fitted):
            self.assertTrue(np.isfinite(v).all())
            np.testing.assert_allclose(forced[1][c], forced[0][c], atol=1e-3)
            np.testing.assert_allclose(v, forced[0][c], atol=1e-3)

    def test_window_without_pixels(self):
        fit = self.tile.fit()
        psffit._load(fit.tile)
        block = fit.blocks[0]
        win = psffit.read_window(block)
        win.good[:] = False
        x, y = np.array([5.0, 80.0]), np.array([7.0, 9.0])
        with mock.patch.object(psfrows, "read_window", return_value=win):
            t = psfrows._forced_block(block, x, y, 1.0, "")
        np.testing.assert_array_equal(t["X_TILE"], x)
        self.assertFalse(t["VALID"].any() or t["SUPPORT"].any())
        for name in ("FLUX", "DFLUX", "SNR", *psfrows.STATISTICS, *psffit.SHAPES):
            self.assertTrue(np.isnan(t[name]).all())


if __name__ == "__main__":
    unittest.main()

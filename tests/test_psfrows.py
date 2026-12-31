"""Zero point and SX sources of the PSF photometry (tools/psfrows.py)."""

import os
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
from astropy.wcs import WCS

from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools import psfrows
from vircampype.tools.photometry import get_zeropoint
from vircampype.tools.psfrows import (
    Reference,
    assign_sources,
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
        grid = np.meshgrid(np.arange(20) * 200 + 100.0, np.arange(20) * 200 + 100.0)
        x, y = (g.ravel() + rng.uniform(-9, 9, n) for g in grid)
        self.mag = rng.uniform(12, 15, n)
        ra, dec = WCS(_header()).all_pix2world(x, y, 0)
        flux = 10 ** (-0.4 * (self.mag - self.ZP))
        self.cat = Table({"X_TILE": x, "Y_TILE": y, "RA": ra, "DEC": dec})
        self.cat["FLUX"], self.cat["DFLUX"] = flux, 0.001 * flux
        self.cat["VALID"], self.cat["SUPPORT"] = True, 1.0
        err = np.full(n, 0.02)
        noise = rng.normal(0, 0.02, n)
        sky = SkyCoord(ra, dec, unit="deg")
        self.ref = Reference((12.0, 14.5), sky, self.mag + noise, err, sky[:0], err[:0])

    def fit(self, cat=None, ref=None):
        return zero_point("T", cat or self.cat, _header(), ref or self.ref)[0]

    def test_zero_point(self):
        zp, err, n = self.fit()
        self.assertAlmostEqual(zp, self.ZP, delta=4 * 0.02 / np.sqrt(n))
        # drawn from 16 blocks only, so the error itself is uncertain
        self.assertAlmostEqual(err * np.sqrt(n) / 0.02, 1, delta=0.6)
        inside = (self.ref.mag >= 12) & (self.ref.mag <= 14.5)
        self.assertLessEqual(n, inside.sum())
        self.assertGreater(n, 0.95 * inside.sum())

    def test_same_estimator_as_the_pipeline(self):
        self.cat["FLUX"][::25] *= 1.5  # clipped
        sky = SkyCoord(self.cat["RA"], self.cat["DEC"], unit="deg")
        flux, dflux = (np.asarray(self.cat[c]) for c in ("FLUX", "DFLUX"))
        error = psfrows.FLUX_SCALE * 2.5 / np.log(10) * dflux / flux
        expected, _ = get_zeropoint(
            skycoord1=sky,
            mag1=-2.5 * np.log10(flux),
            magerr1=np.hypot(error, psfrows.ZP_WEIGHT_FLOOR),
            skycoord2=self.ref.sky,
            mag2=self.ref.mag,
            magerr2=self.ref.err,
            mag_limits_ref=self.ref.limits,
        )
        self.assertAlmostEqual(self.fit()[0], float(expected), places=12)

    def test_reference_without_an_error(self):
        """These stars have no part in the clipping: they would widen its limits, and the
        outliers of the others would stay."""
        mag, err = self.ref.mag.copy(), self.ref.err.copy()
        k = np.arange(len(mag))
        mag[k % 10 == 0] += 0.2  # outliers with an error
        clean = self.fit(ref=replace(self.ref, mag=mag))
        self.assertAlmostEqual(clean[0], self.ZP, delta=0.005)
        bad = k % 4 == 1
        mag[bad] += np.where(k[bad] % 8 == 1, 0.5, -0.5)
        for value in (np.nan, 0.0, -9.0, np.inf):
            err[bad] = value
            with self.subTest(error=value):
                got = self.fit(ref=replace(self.ref, mag=mag, err=err))
                self.assertAlmostEqual(got[0], self.ZP, delta=0.005)
                self.assertLess(got[2], 0.8 * clean[2])
        with self.assertRaisesRegex(PipelineValueError, "^T: .* matched, 0 with an"):
            self.fit(ref=replace(self.ref, err=np.zeros(len(mag))))

    def test_too_few_blocks(self):
        """Stars in one corner give an error of the zero point that is too small."""
        cat = self.cat.copy()
        cat["VALID"] = (cat["X_TILE"] < 3000) & (cat["Y_TILE"] < 3000)
        with self.assertRaisesRegex(PipelineValueError, "^T: .* in 9 blocks"):
            self.fit(cat)
        cat["VALID"] |= cat["Y_TILE"] < 1000  # one block more
        self.assertGreater(self.fit(cat)[1], 0)
        cat["FLUX"][cat["X_TILE"] > 3000] *= 1.3  # its stars are all clipped
        with self.assertRaisesRegex(PipelineValueError, "^T: .* in 9 blocks"):
            self.fit(cat)

    def test_error_from_the_calibrators_only(self):
        """A block that is clipped away has no part in the error: it is that of the
        catalog without the block."""
        away = (self.cat["X_TILE"] < 1000) & (self.cat["Y_TILE"] < 1000)
        expected = self.fit(self.cat[~away])
        self.cat["FLUX"][away] *= 1.3
        self.assertEqual(self.fit(), expected)

    def test_error_is_from_whole_blocks(self):
        """Blocks with their own offsets: the error is that of the block means, far above
        the error from the scatter of the stars."""
        rng = np.random.default_rng(5)
        offsets = rng.normal(0, 0.05, 20)
        blocks = [np.arange(30) + 30 * j for j in range(20)]
        diff = np.repeat(offsets, 30) + rng.normal(0, 0.01, 600)
        w = rng.uniform(1, 3, 600)
        error = psfrows._block_error(blocks, diff, w)
        self.assertEqual(error, psfrows._block_error(blocks, diff, w))
        means = [np.average(diff[b], weights=w[b]) for b in blocks]
        self.assertAlmostEqual(error / (np.std(means) / np.sqrt(20)), 1, delta=0.25)
        self.assertGreater(error, 3 * np.std(diff) / np.sqrt(600))
        # stars of one block are drawn together
        x, y = (
            np.array([10.0, 990.0, 1000.0, 10.0]),
            np.array([5.0, 999.0, 5.0, 1000.0]),
        )
        members = sorted(b.tolist() for b in psfrows._blocks(x, y))
        self.assertEqual(members, [[0, 1], [2], [3]])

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
        ref = replace(self.ref, limits=(14.4, 14.5))
        with self.assertRaisesRegex(PipelineValueError, "^T: zero point needs 100"):
            self.fit(ref=ref)
        far = SkyCoord(self.ref.sky.ra, self.ref.sky.dec + 1 * self.ref.sky.dec.unit)
        ref = replace(self.ref, sky=far)
        with self.assertRaisesRegex(PipelineValueError, " 0 matched"):
            self.fit(ref=ref)

    def test_magnitude(self):
        mag = magnitude(np.array([100.0, 0.0, -5.0, np.nan]), 25.0)
        np.testing.assert_allclose(mag, [20.0, np.nan, np.nan, np.nan])


class TestReference(unittest.TestCase):
    def test_limits_and_cleaning(self):
        table = Table({"RAJ2000": np.arange(1.0, 7), "DEJ2000": np.arange(4.0, 10)})
        mag = [12.0, 13.0, 14.0, 5.0, 11.7, 11.76]
        table["Kmag"] = np.ma.masked_array(mag, [False, False, True, *[False] * 3])
        table["e_Kmag"] = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
        clean = np.array([False, True, True, False, True, False])
        master = SimpleNamespace(
            key_ra="RAJ2000",
            key_dec="DEJ2000",
            path_mag_lo_auto="lo.json",
            paths_full=["M.tab"],
            setup=SimpleNamespace(phot_reference_catalog="2MASS"),
            mag_lim=lambda band: (11.754, 14.5),
            translate_passband=lambda band: "Kmag",
            get_purge_index=lambda passband: clean,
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
            self.assertEqual(ref.mag.tolist(), [13.0, 11.7])
            self.assertEqual(ref.err.tolist(), [0.02, 0.05])
            np.testing.assert_allclose(ref.sky.ra.deg, [2, 5])
            # brighter than the limit, also with bad flags
            self.assertEqual(ref.bright_mag.tolist(), [5.0, 11.7])
            np.testing.assert_allclose(ref.bright_sky.dec.deg, [7, 8])
            # without a position: an error only for a bright star, masked ones have no mag
            table["RAJ2000"][[1, 2]] = np.nan
            table["Kmag"][5], table["Kmag"].mask[4] = 11.754, True
            table["DEJ2000"][4] = np.nan
            ref = read_reference(master, "Ks", path)
            self.assertEqual((ref.mag.tolist(), ref.bright_mag.tolist()), ([], [5.0]))
            table["DEJ2000"][3] = np.nan
            message = "M.tab: 1 stars brighter than 11.754 mag without a position"
            with self.assertRaisesRegex(PipelineValueError, message):
                read_reference(master, "Ks", path)
            table["DEJ2000"][3] = 7.0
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
        assign_sources(s, c, 2.2, 0.9)
        return c["SX_ROW"].tolist(), c["SX_MATCH"].tolist()

    def test_match_link_and_none(self):
        sx = [(0.0, True), (10.0, True), (20.0, True), (30.0, False)]
        cat = [
            (0.8, True, 1.0),
            (11.5, True, 1.0),
            (30.1, True, 1.0),
            (50.0, True, 1.0),
        ]
        self.assertEqual(self.assign(sx, cat), ([0, 1, 3, -1], [1, 2, 1, 0]))

    def test_match_radius(self):
        args = Table({"X": [0.0], "Y": [0.0], "SX_VALID": [True], "SX_ID": ["S0"]})
        cat = Table({"X_TILE": [0.8], "Y_TILE": [0.0], "VALID": [True], "FLUX": [1.0]})
        for radius, match in ((0.9, 1), (0.7, 2)):  # 2: only a link
            assign_sources(args, cat, 2.2, radius)
            self.assertEqual(cat["SX_MATCH"].tolist(), [match])

    def test_valid_ones_are_matched_first(self):
        # the invalid SX source is closer, and the row that is not valid is closer
        sx, cat = [(0.0, False), (0.5, True)], [(0.1, True, 1.0)]
        self.assertEqual(self.assign(sx, cat), ([1], [1]))
        sx, cat = [(0.0, True)], [(0.1, False, 1.0), (0.5, True, 1.0)]
        self.assertEqual(self.assign(sx, cat), ([-1, 0], [0, 1]))
        # with no valid row the other one counts
        self.assertEqual(self.assign(sx, cat[:1]), ([0], [1]))

    def test_links_need_a_free_valid_row(self):
        sx = [(0.0, True), (1.5, True)]
        self.assertEqual(self.assign(sx, [(0.1, True, 1.0)]), ([0], [1]))
        self.assertEqual(self.assign(sx[:1], [(1.5, False, 1.0)]), ([-1], [0]))
        self.assertEqual(self.assign(sx[:1], [(2.3, True, 1.0)]), ([-1], [0]))

    def test_order_of_the_links(self):
        # the closest pair first: S1 takes the row, S0 the other one
        sx = [(0.0, True), (3.0, True)]
        cat = [(1.5, True, 1.0), (-2.0, True, 1.0)]
        self.assertEqual(self.assign([(0.0, True), (2.9, True)], cat)[0], [1, 0])
        # same distance: the brighter row; same row: the smaller identifier
        cat = [(-1.5, True, 1.0), (1.5, True, 2.0)]
        self.assertEqual(self.assign(sx[:1], cat)[0], [-1, 0])
        self.assertEqual(self.assign(sx, cat[1:]), ([0], [2]))


if __name__ == "__main__":
    unittest.main()

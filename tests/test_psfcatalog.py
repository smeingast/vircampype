"""Catalog of the PSF photometry (tools/psfcatalog.py)."""

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from tests.test_sdpcheck import PHOTOMETRY, RAW_FILES, _observation, _prov
from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools import psfcatalog
from vircampype.tools.psfcatalog import (
    PSF_COLUMNS,
    build_catalog,
    join_rows,
    magnitude_errors,
    read_statistics,
    write_catalog,
)
from vircampype.tools.psfinputs import PsfInputs, pixel_scale
from vircampype.tools.psfrows import STATISTICS
from vircampype.tools.sdpcheck import check_product
from vircampype.tools.tabletools import SOURCE_COLUMNS

SIZE = 400
FLOOR = (4.0, 9.0, -0.4)  # mas, mas, correlation


def _wcs_cards(angle: float = 95.0) -> dict:
    """1/3 arcsec per pixel, turned as the CrA tiles."""
    a, s = np.radians(angle), 1 / 3 / 3600
    cards = {"CTYPE1": "RA---ZEA", "CTYPE2": "DEC--ZEA"}
    cards |= {"CUNIT1": "deg", "CUNIT2": "deg", "CRVAL1": 280.0, "CRVAL2": -37.0}
    cards |= {"CRPIX1": SIZE / 2 + 0.5, "CRPIX2": SIZE / 2 + 0.5}
    cards |= {"CD1_1": -s * np.cos(a), "CD1_2": -s * np.sin(a)}
    return cards | {"CD2_1": -s * np.sin(a), "CD2_2": s * np.cos(a)}


class Files:
    """A tile without sources, its catalogs and maps, and rows as the fit gives them."""

    def __init__(self, folder: str):
        self.base = os.path.join(folder, "T")
        header = _observation(fluxcal=True)
        for cards in (_prov(RAW_FILES), _wcs_cards(), PHOTOMETRY):
            header.update(cards)
        self.wcs = WCS(header)
        shape = (SIZE, SIZE)
        fits.writeto(f"{self.base}.fits", np.zeros(shape, "f4"), header)
        satmap = np.zeros(shape, "i2")
        satmap[200, 300] = 2
        fits.writeto(f"{self.base}.satmap.fits", satmap)
        small = fits.Header(_wcs_cards())
        for k in ("CRPIX1", "CRPIX2"):
            small[k] = (small[k] - 0.5) / 4 + 0.5
        for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
            small[k] *= 4
        epoch = 58000.0 + np.indices((100, 100))[1]  # by column
        nimg = np.full((100, 100), 2, "i2")
        nimg[:, 90:] = 0
        for kind, data in (("mjd.eff", epoch), ("exptime", nimg * 30.0)):
            fits.writeto(f"{self.base}.{kind}.fits", data, small)
        fits.writeto(f"{self.base}.nimg.fits", nimg, small)

        # SX: rows of the full catalog; the source list has all but the last
        self.sx_x = np.array([50.0, 150.0, 250.0, 350.0, 30.0])
        self.sx_y = np.array([50.0, 60.0, 70.0, 80.0, 350.0])
        self.full = Table()
        ra, dec = self.wcs.all_pix2world(self.sx_x, self.sx_y, 0)
        self.full["ALPHAWIN_SKY"], self.full["DELTAWIN_SKY"] = ra, dec
        self.full["BACKGROUND"] = [0.0, 1.0, 0.0, -1.0, 6.0]
        self.stats = Table({"ASTRMS1": np.full(5, FLOOR[0], "f4")})
        self.stats["ASTRMS2"] = np.full(5, FLOOR[1], "f4")
        self.stats["ASTRMS_CORR"] = np.full(5, FLOOR[2], "f4")
        self.source = "GAIA"
        self.field = fits.Header({"SEXBKDEV": 10.0})
        self.sx = Table({"SX_ID": [f"S{k}" for k in range(4)]})
        self.sx["RA"], self.sx["DEC"] = ra[:4], dec[:4]
        self.sx["RAERR"], self.sx["DECERR"] = 20.0, 10.0
        self.sx["RADECCORR"] = 0.5
        # the ellipse of these errors, but its angle before they were rounded
        self.sx["ERRMAJ"], self.sx["ERRMIN"] = 20.82, 8.317
        self.sx["ERRPA"] = 73.2
        self.sx["SX_VALID"] = [True, False, True, True]
        self.sx["MAG_TOTAL"] = [14.0, 15.0, np.nan, 17.0]
        self.inputs = PsfInputs(
            band="H",
            path_tile=f"{self.base}.fits",
            path_weight="",
            path_satmap=f"{self.base}.satmap.fits",
            path_catalog=f"{self.base}.full.fits.tab",
            shape=shape,
            saturate=1.0,
            gain=1.0,
            n_sources=5,
            stacks=(),
        )

    def write_catalogs(self) -> None:
        cards = self.field.tostring().ljust(160)
        image = np.array([[cards[k : k + 80] for k in (0, 80)]], dtype="U80")
        column = fits.Column("Field Header Card", "160A", dim="(80, 2)", array=image)
        for table, name in ((self.full, "ctab"), (self.stats, "ctab.stats")):
            hdu = fits.BinTableHDU(table)
            hdu.header["HIERARCH PYPE REFMAG LO"] = 12.25
            if name == "ctab.stats" and self.source:
                hdu.header["HIERARCH PYPE ASTRMS SRC"] = self.source
            hdus = [fits.PrimaryHDU(), fits.BinTableHDU.from_columns([column]), hdu]
            path = f"{self.base}.full.fits.{name}"
            fits.HDUList(hdus).writeto(path, overwrite=True)

    def fitted(self) -> Table:
        """0, 1: at SX 0 and 1; 2: valid, faint; 3: no flux; 4: no gradient; 5: bright
        background; 6: near the saturated pixel."""
        x = np.array([50.2, 150.0, 120.0, 220.0, 60.0, 40.0, 300.0])
        y = np.array([50.0, 60.0, 200.0, 150.0, 160.0, 340.0, 259.9])
        t = Table({"X_TILE": x, "Y_TILE": y, "BLOCK": np.zeros(7, "i4")})
        t["VALID"] = [True, True, True, False, False, True, True]
        t["RA"], t["DEC"] = self.wcs.all_pix2world(x, y, 0)
        t["FLUX"] = [1e4, 1e4, 60.0, -5.0, 1e3, 1e4, 1e4]
        t["DFLUX"] = [10.0, 10.0, 10.0, 10.0, np.inf, 10.0, 10.0]
        t["DX"] = np.array([0.05, 0.05, 0.2, 0.2, 1e20, 0.05, 0.05], "f4")
        t["DY"] = np.array([0.01, 0.01, 0.2, 0.2, 1e20, 0.01, 0.01], "f4")
        t["SUPPORT"] = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
        for c in STATISTICS:
            t[c] = np.array([0.5, 0.25, 1, 1, 0, 1, 1], "f4")  # 0: not measured
        t["FWHM"] = [2.4, np.nan, 3.0, 2.4, 2.4, 2.4, 2.4]  # px
        t["ELLIPTICITY"] = [0.1, np.nan, 0.3, 0.1, 0.1, 0.1, 0.1]
        t["SX_ROW"] = [0, 1, -1, -1, -1, -1, -1]
        t["SX_MATCH"] = np.array([1, 2, 0, 0, 0, 0, 0], "i2")
        return t

    def forced(self, added) -> Table:
        t = Table({"X_TILE": self.sx_x[added], "Y_TILE": self.sx_y[added]})
        t["BLOCK"] = np.zeros(len(added), "i4")
        t["VALID"], t["FLUX"], t["DFLUX"], t["SUPPORT"] = True, 1e3, 10.0, 0.9
        for c in STATISTICS:
            t[c] = np.arange(len(added)) + 2.0
        t["FWHM"], t["ELLIPTICITY"] = 3.6, 0.2
        return t

    def build(self, rows: Table | None = None, floor: float = 0.01):
        self.write_catalogs()
        if rows is None:
            added = np.array([2, 3])
            rows = join_rows(self.fitted(), self.forced(added), self.sx, added)
        statistics = read_statistics(f"{self.base}.full.fits.ctab")
        args = (rows, self.sx, self.inputs, statistics, 25.0, floor, "VISIONS")
        return build_catalog(*args)


class TestCatalog(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.files = Files(tmp.name)

    def test_position_errors_on_a_rotated_tile(self):
        """Against shifts of the pixel position drawn at random and put on the sky."""
        files, rng, n = self.files, np.random.default_rng(1), 400_000
        t = files.build()[0]
        dx, dy = rng.normal(0, 0.785 * np.array([0.05, 0.01]), (n, 2)).T
        ra, dec = files.wcs.all_pix2world(50.2 + dx, 50.0 + dy, 0)
        a1, a2, r = FLOOR
        floor = [[a1**2, r * a1 * a2], [r * a1 * a2, a2**2]]
        f1, f2 = rng.multivariate_normal([0, 0], floor, n).T
        u = (ra - t["RA_ICRS"]) * np.cos(np.radians(t["DEC_ICRS"])) * 3.6e6 + f1
        v = (dec - t["DEC_ICRS"]) * 3.6e6 + f2
        cov = np.cov(u, v)
        self.assertAlmostEqual(t["RAERR"] / np.sqrt(cov[0, 0]), 1, delta=0.005)
        self.assertAlmostEqual(t["DECERR"] / np.sqrt(cov[1, 1]), 1, delta=0.005)
        self.assertAlmostEqual(t["RADECCORR"], np.corrcoef(u, v)[0, 1], delta=0.005)
        self.assertGreater(t["DECERR"], 1.5 * t["RAERR"])  # x runs along Dec
        value, axis = np.linalg.eigh(cov)
        self.assertAlmostEqual(t["ERRMIN"] / np.sqrt(value[0]), 1, delta=0.005)
        self.assertAlmostEqual(t["ERRMAJ"] / np.sqrt(value[1]), 1, delta=0.005)
        angle = np.degrees(np.arctan2(axis[0, 1], axis[1, 1]))  # E of N
        self.assertLess(abs((angle - t["ERRPA"] + 90) % 180 - 90), 1)
        self.assertTrue(0 <= t["ERRPA"] < 180)

    def test_columns(self):
        t = self.files.build()
        self.assertEqual(t.colnames, [c[0] for c in PSF_COLUMNS])
        self.assertEqual(t["ORIGIN"].tolist(), [0] * 7 + [1] * 2)
        self.assertEqual(t["SX_ID"].tolist(), ["S0", "S1", *[""] * 5, "S2", "S3"])
        self.assertEqual(t["SX_MATCH"].tolist(), [1, 2, 0, 0, 0, 0, 0, 3, 3])
        self.assertEqual(t["VALID"].tolist(), [True] * 3 + [False] * 2 + [True] * 4)
        # S/N 5.3 with the scale; forced rows are never good
        self.assertEqual(np.flatnonzero(t["GOOD"]).tolist(), [0, 1, 5, 6])
        np.testing.assert_allclose(t["SX_SEP"][[0, 1, 7]], [0.2 / 3, 0, 0], atol=1e-5)
        np.testing.assert_allclose(
            t["SX_MAGTOT"], [14, 15, *[np.nan] * 5, np.nan, 17], atol=1e-5
        )
        np.testing.assert_allclose(
            t["SNR"][[0, 2, 3]], np.array([1e3, 6, -0.5]) / 1.135
        )
        self.assertAlmostEqual(t["MAG"][0], 15, places=5)
        err = np.hypot(1.0857 * 1.135e-3, 0.01)
        self.assertAlmostEqual(t["MAGERR"][0], err, places=6)
        # no flux: no magnitude; no error: neither MAGERR nor SNR nor position errors
        self.assertTrue(np.isnan(t["MAG"][3]) and np.isnan(t["MAGERR"][3]))
        for c in ("SNR", "MAGERR", "RAERR", "DECERR", "RADECCORR", "ERRMAJ", "ERRPA"):
            self.assertTrue(np.isnan(t[c][4]), c)
        self.assertEqual(np.isnan(t["RAERR"]).sum(), 1)
        for c in ("FRACFLUX", "RCHI2", "SPREAD_MODEL", "SPREADERR"):
            expected = [0.5, 0.25, 1, 1, np.nan, 1, 1, 2, 3]
            np.testing.assert_array_equal(np.asarray(t[c]), expected, c)
        # sizes in arcsec, only of valid rows
        size = [0.8, np.nan, 1, np.nan, np.nan, 0.8, 0.8, 1.2, 1.2]
        np.testing.assert_allclose(np.asarray(t["FWHM"]), size, rtol=1e-6)
        e = [0.1, np.nan, 0.3, np.nan, np.nan, 0.1, 0.1, 0.2, 0.2]
        np.testing.assert_allclose(np.asarray(t["ELLIPTICITY"]), e, rtol=1e-6)
        # forced rows: everything of the position from SX
        np.testing.assert_allclose(t["RA_ICRS"][7:], self.files.sx["RA"][2:])
        for c in ("RAERR", "DECERR", "RADECCORR", "ERRMAJ", "ERRMIN", "ERRPA"):
            sx = np.asarray(self.files.sx[c][2:], "f4")
            np.testing.assert_array_equal(np.asarray(t[c][7:]), sx, c)
        # statistics images: 4 x 4 px per pixel, no exposures right of column 90
        np.testing.assert_allclose(t["MJD"][:3], [58012, 58037, 58030])
        self.assertEqual(t["EXPTIME"][0], 60)

    def test_surroundings(self):
        """Row 5: 0.6 sigma above the median; row 6: 59.9 px from a saturated pixel."""
        t = self.files.build()
        self.assertEqual(np.flatnonzero(t["EFLG"]).tolist(), [5, 6])
        rows = self.files.fitted()
        rows["Y_TILE"][6] = 260.1
        added = np.array([2, 3])
        rows = join_rows(rows, self.files.forced(added), self.files.sx, added)
        t = self.files.build(rows)
        self.assertEqual(np.flatnonzero(t["EFLG"]).tolist(), [5])
        header = fits.getheader(self.files.inputs.path_tile)
        self.assertAlmostEqual(pixel_scale(header), 1 / 3)  # 20 arcsec are 60 px
        fits.writeto(self.files.inputs.path_satmap, np.zeros((9, 9)), overwrite=True)
        t = self.files.build()
        self.assertEqual(np.flatnonzero(t["EFLG"]).tolist(), [5])
        self.files.field["SEXBKDEV"] = 0.0
        with self.assertRaisesRegex(PipelineValueError, "ctab: SEXBKDEV = 0"):
            self.files.build()

    def test_magnitude_errors(self):
        snr = np.array([1000.0, 6.0, 5.99, 0.0, -3.0, np.nan], "f4")
        err, good = magnitude_errors(snr, 0.0)
        np.testing.assert_allclose(
            err, 1.085736 / np.array([1e3, 6, 5.99, *[np.nan] * 3]), rtol=1e-6
        )
        self.assertEqual(good.tolist(), [True, True, False, False, False, False])
        err, good = magnitude_errors(snr, 0.1)
        self.assertAlmostEqual(err[0], np.hypot(0.1, 0.00108574), places=7)
        self.assertEqual(good.tolist(), [True, False, False, False, False, False])

    def test_every_valid_source_has_one_row(self):
        files, added = self.files, np.array([2, 3])
        with self.assertRaisesRegex(PipelineValueError, "1 valid SX sources without"):
            join_rows(files.fitted(), files.forced(added[:1]), files.sx, added[:1])
        fitted = files.fitted()
        fitted["SX_ROW"][2] = 0
        with self.assertRaisesRegex(PipelineValueError, " 1 with more than one"):
            join_rows(fitted, files.forced(added), files.sx, added)
        files.sx["SX_VALID"][2:] = False
        none = np.zeros(0, int)
        rows = join_rows(files.fitted(), files.forced(none), files.sx, none)
        self.assertEqual(len(rows), 7)
        self.assertEqual(len(files.build(rows)), 7)

    def test_astrometric_floor(self):
        files = self.files
        files.stats["ASTRMS1"][0] = np.nan  # then the floor of the nearest other row
        files.stats["ASTRMS1"][1] = 100.0
        t = files.build()
        self.assertGreater(t["RAERR"][0], 100)
        self.assertLess(t["RAERR"][5], 20)
        for column, value in (("ASTRMS2", 0.0), ("ASTRMS_CORR", 1.1)):
            old = files.stats[column][1]
            files.stats[column][1] = value
            with self.assertRaisesRegex(PipelineValueError, "stats: .* not legal"):
                files.build()
            files.stats[column][1] = old
        files.stats["ASTRMS_CORR"][1] = np.nan
        with self.assertRaisesRegex(PipelineValueError, "stats: .* not legal"):
            files.build()
        files.stats["ASTRMS_CORR"][1] = 0.0
        files.full["DELTAWIN_SKY"] += 0.2
        with self.assertRaisesRegex(PipelineValueError, r"up to 1\d.\d arcmin"):
            files.build()

    def test_statistics_table_belongs_to_the_catalog(self):
        files = self.files
        for source in ("", "OTHER"):
            files.source = source
            with self.assertRaisesRegex(PipelineValueError, "stats: origin of"):
                files.build()
        files.source = "SCAMP"
        files.write_catalogs()
        path = f"{files.base}.full.fits.ctab.stats"
        self.assertEqual(read_statistics(path.removesuffix(".stats"))[2], "SCAMP")
        for change in (
            lambda f: f[2].header.set("HIERARCH PYPE REFMAG LO", 12.0),
            lambda f: f[1].data.field(0).__setitem__((0, 1), "OTHER   = 1"),
            lambda f: f.__setitem__(2, fits.BinTableHDU(f[2].data[:4], f[2].header)),
        ):
            files.write_catalogs()
            with fits.open(path, mode="update") as f:
                change(f)
            with self.assertRaisesRegex(PipelineValueError, "stats: not made from"):
                read_statistics(f"{files.base}.full.fits.ctab")

    def test_rows_that_cannot_be_published(self):
        added = np.array([2, 3])
        for change, message in (
            (lambda t: t["RA"].__setitem__(4, np.nan), "rows without a position"),
            (lambda t: t["DX"].__setitem__(0, 1e20), "1 valid rows without a legal"),
            (lambda t: t["FLUX"].__setitem__(0, np.nan), "valid rows without MAG"),
            (lambda t: t["DFLUX"].__setitem__(0, 0), "valid rows without MAGERR"),
        ):
            rows = self.files.fitted()
            change(rows)
            rows = join_rows(rows, self.files.forced(added), self.files.sx, added)
            with self.assertRaisesRegex(PipelineValueError, f"T.fits: .*{message}"):
                self.files.build(rows)
        rows = self.files.fitted()
        for c in ("RA", "DEC"):
            rows[c][2] = rows[c][3]
        rows = join_rows(rows, self.files.forced(added), self.files.sx, added)
        with self.assertRaisesRegex(PipelineValueError, "T.fits: 1 IDs not unique"):
            self.files.build(rows)

    def test_written_catalog(self):
        files = self.files
        path = f"{files.base}.psf.sources.fits"
        catalog = files.build()
        for _ in range(2):  # replaces its own output
            numbers = ((24.9, 0.0012, 345), 1.14, "a" * 64, 240.0, "GAIA")
            write_catalog(path, catalog, files.inputs, 0.01, *numbers)
        self.assertEqual(check_product(path, "SCIENCE.SRCTBL", final=False), [])
        self.assertFalse([f for f in os.listdir(os.path.dirname(path)) if "tmp" in f])
        with fits.open(path) as f:
            self.assertEqual((len(f), f[1].name), (2, "HDU01"))
            self.assertEqual(f[0].header["PHOTIERR"], 0.01)
            h = f[1].header
            expected = {"REFMAGLO": 12.25, "PSFZP": 24.9, "PSFZPERR": 0.0012}
            expected |= {"PSFNZP": 345, "PSFKSIG": 1.14, "PSFMIXID": "a" * 64}
            expected |= {
                "PSFWINGR": 240,
                "ASTRFSRC": "GAIA",
                "CSCOMMIT": "e648ee9+2 patches",
            }
            expected |= {"PHOTZP": PHOTOMETRY["PHOTZP"]}
            self.assertEqual({k: h[k] for k in expected}, expected)
            for hdu in f:
                self.assertTrue(all(c.is_blank for c in hdu.header.cards[-36:]))
            for k, (name, tform, *_, comment, _) in enumerate(PSF_COLUMNS, 1):
                cards = [h[f"{c}{k}"] for c in ("TTYPE", "TFORM", "TCOMM")]
                self.assertEqual(cards, [name, tform, comment])
                a, b = np.asarray(f[1].data[name]), np.asarray(catalog[name])
                np.testing.assert_array_equal(a, b, name)

    @staticmethod
    def write_half(hdul, path, *args, **kwargs):
        with open(path, "w") as f:
            f.write("half")
        raise OSError("disk full")

    def test_refresh(self):
        """Another floor: as if written with it, however often; back: the first file."""
        files, tile = self.files, self.files.inputs.path_tile
        path, other = (f"{files.base}.{k}.fits" for k in ("psf.sources", "other"))
        numbers = ((24.9, 0.0012, 345), 1.14, "a" * 64, 240.0, "GAIA")
        rows = files.fitted()
        rows["FLUX"][2] = 72.0  # S/N 6.34: GOOD with the floor 0.01, not with 0.07
        added = np.array([2, 3])
        rows = join_rows(rows, files.forced(added), files.sx, added)

        files.write_catalogs()

        def write(name, floor):
            statistics = read_statistics(f"{files.base}.full.fits.ctab")
            args = (rows, files.sx, files.inputs, statistics, 24.9, floor, "VISIONS")
            catalog = build_catalog(*args)
            write_catalog(name, catalog, files.inputs, floor, *numbers)

        def content(name):
            with open(name, "rb") as f:
                return f.read()

        def set_photzper(value):
            with fits.open(tile, mode="update") as f:
                f[0].header["PHOTZPER"] = value

        write(path, 0.01)
        first, photzper = content(path), fits.getheader(tile)["PHOTZPER"]
        good = fits.getdata(path, 1)["GOOD"].sum()
        set_photzper(0.0123)
        write(other, 0.07)
        for _ in range(2):
            psfcatalog.refresh_catalog(path, tile, 0.07)
            self.assertEqual(content(path), content(other))
        self.assertEqual(fits.getdata(path, 1)["GOOD"].sum(), good - 1)
        self.assertEqual(fits.getheader(path, 1)["PHOTZPER"], 0.0123)
        self.assertEqual(fits.getheader(path)["PHOTIERR"], 0.07)
        set_photzper(photzper)
        psfcatalog.refresh_catalog(path, tile, 0.01)
        self.assertEqual(content(path), first)
        # a write that fails: nothing changes, nothing is left
        with (
            patch.object(fits.HDUList, "writeto", self.write_half),
            self.assertRaisesRegex(PipelineValueError, "sources.fits: disk full"),
        ):
            psfcatalog.refresh_catalog(path, tile, 0.07)
        self.assertEqual(content(path), first)
        self.assertFalse([f for f in os.listdir(os.path.dirname(path)) if "tmp" in f])
        with self.assertRaisesRegex(PipelineFileNotFoundError, "none.fits"):
            psfcatalog.refresh_catalog(f"{files.base}.none.fits", tile, 0.01)

    def test_columns_shared_with_the_sextractor_list(self):
        """Same name, same type and unit."""
        old = {c[0]: c for c in SOURCE_COLUMNS}
        shared = [c for c in PSF_COLUMNS if c[0] in old]
        self.assertEqual(len(shared), 16)
        for c in shared:
            self.assertEqual(c[:4], old[c[0]][:4])
        self.assertLessEqual(max(len(c[4]) for c in PSF_COLUMNS), 68)


if __name__ == "__main__":
    unittest.main()

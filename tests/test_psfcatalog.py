"""Catalog of the PSF photometry (tools/psfcatalog.py)."""

import os
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS

from tests.test_sdpcheck import PHOTOMETRY, RAW_FILES, _observation, _prov
from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools import psfcatalog
from vircampype.tools.psfcatalog import (
    PSF_COLUMNS,
    STATISTICS,
    PositionErrors,
    build_catalog,
    calibrate_positions,
    halo_level,
    magnitude_errors,
    quality_flag,
    write_catalog,
)
from vircampype.tools.psfinputs import PsfInputs
from vircampype.tools.psfrows import Reference
from vircampype.tools.psfwing import Wing
from vircampype.tools.sdpcheck import check_product
from vircampype.tools.tabletools import SOURCE_COLUMNS, quality_grade

SIZE = 400
FLOOR = (4.0, 9.0, -0.4)  # mas, mas, correlation
POSITIONS = PositionErrors(1.2, FLOOR, 3000, 2000)


def _wcs_cards(angle: float = 95.0) -> dict:
    """1/3 arcsec per pixel, turned."""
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
        header["BACKSIG"] = 5.0
        for cards in (_prov(RAW_FILES), _wcs_cards(), PHOTOMETRY):
            header.update(cards)
        self.wcs = WCS(header)
        shape = (SIZE, SIZE)
        fits.writeto(f"{self.base}.fits", np.zeros(shape, "f4"), header)
        # the sources of SX
        self.sx_x = np.array([50.0, 150.0, 250.0, 350.0])
        self.sx_y = np.array([50.0, 60.0, 70.0, 80.0])
        ra, dec = self.wcs.all_pix2world(self.sx_x, self.sx_y, 0)
        self.sx = Table({"SX_ID": [f"S{k}" for k in range(4)]})
        self.sx["RA"], self.sx["DEC"] = ra, dec
        self.sx["SX_VALID"] = [True, False, True, True]
        self.sx["MAG_TOTAL"] = [14.0, 15.0, np.nan, 17.0]
        # a star of 12 mag 8 px from row 6, and wings that fall as r^-3
        star = self.wcs.all_pix2world(300.0, 251.9, 0)
        self.reference = Reference(
            (12.25, 14.5),
            SkyCoord([], [], unit="deg"),
            np.zeros(0),
            np.zeros(0),
            SkyCoord([star[0]], [star[1]], unit="deg"),
            np.array([12.0]),
        )
        r = np.geomspace(4, 200, 20)
        self.law = Wing(r, 0.2 * r**-3)
        self.inputs = PsfInputs(
            band="H",
            path_tile=f"{self.base}.fits",
            path_weight="",
            path_satmap="",
            path_catalog=f"{self.base}.full.fits.tab",
            shape=shape,
            saturate=1.0,
            gain=1.0,
            n_sources=5,
            detectors=(),
        )

    def fitted(self) -> Table:
        """0, 1: at SX 0 and 1; 2: faint; 3: no flux; 4: no gradient; 5: extended; 6:
        extended and next to the bright star."""
        x = np.array([50.2, 150.0, 120.0, 220.0, 60.0, 40.0, 300.0])
        y = np.array([50.0, 60.0, 200.0, 150.0, 160.0, 340.0, 259.9])
        t = Table({"X_TILE": x, "Y_TILE": y, "BLOCK": np.zeros(7, "i4")})
        t["VALID"] = [True, True, True, False, False, True, True]
        t["RA"], t["DEC"] = self.wcs.all_pix2world(x, y, 0)
        t["FLUX"] = [1e4, 1e4, 60.0, -5.0, 1e3, 1e4, 1e4]
        t["DFLUX"] = [10.0, 10.0, 10.0, 10.0, np.inf, 10.0, 10.0]
        t["DX"] = [0.05, 0.05, 0.2, 0.2, np.inf, 0.05, 0.05]
        t["DY"] = [0.01, 0.01, 0.2, 0.2, np.inf, 0.01, 0.01]
        t["XYCORR"] = [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        t["SUPPORT"] = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
        for c in STATISTICS:
            t[c] = np.array([0.5, 0.25, 1, 1, 0, 1, 1], "f4")  # 0: not measured
        t["SPREAD_MODEL"] = np.array([0.01, -0.02, 0, 0, 0, 0.0101, 0.5], "f4")
        t["FWHM"] = [2.4, np.nan, 3.0, 2.4, 2.4, 2.4, 2.4]  # px
        t["ELLIPTICITY"] = [0.1, np.nan, 0.3, 0.1, 0.1, 0.1, 0.1]
        t["MJD"], t["EXPTIME"] = 58000.0 + x // 4, np.full(7, 60, "f4")
        t["SX_ROW"] = [0, 1, -1, -1, -1, -1, -1]
        t["SX_MATCH"] = np.array([1, 2, 0, 0, 0, 0, 0], "i2")
        return t

    def build(self, rows: Table | None = None, floor: float = 0.01):
        return build_catalog(
            rows=self.fitted() if rows is None else rows,
            sx=self.sx,
            inputs=self.inputs,
            positions=POSITIONS,
            reference=self.reference,
            law=self.law,
            zp=25.0,
            floor=floor,
            survey="SURVEY",
        )

    def write(
        self, path: str, catalog, floor: float = 0.01, mix_id: str = "a" * 64
    ) -> None:
        write_catalog(
            path=path,
            catalog=catalog,
            inputs=self.inputs,
            floor=floor,
            limits=self.reference.limits,
            zero_point=(25.0, 0.0012, 345),
            k_sigma=1.14,
            mix_id=mix_id,
            wing_radius=240.0,
            positions=POSITIONS,
            mag5=20.5,
        )


class TestCatalog(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.files = Files(tmp.name)

    def test_position_errors_on_a_rotated_tile(self):
        """Against shifts of the pixel position drawn at random and put on the sky."""
        files, rng, n = self.files, np.random.default_rng(1), 400_000
        t = files.build()[0]
        cov = 1.2**2 * np.array([[25, 3], [3, 1]]) * 1e-4  # with the scale
        dx, dy = rng.multivariate_normal([0, 0], cov, n).T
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
        files, rows = self.files, self.files.fitted()
        t = files.build()
        self.assertEqual(t.colnames, [c[0] for c in PSF_COLUMNS])
        gone = {"ORIGIN", "EFLG", "VALID", "GOOD", "PFLG"}
        self.assertFalse(gone & set(t.colnames))
        # the rows of the fit and no others: S2 and S3 have none
        np.testing.assert_array_equal(t["RA_ICRS"], rows["RA"])
        np.testing.assert_array_equal(t["DEC_ICRS"], rows["DEC"])
        self.assertEqual(t["SX_ID"].tolist(), ["S0", "S1", *[""] * 5])
        self.assertEqual(t["SX_MATCH"].tolist(), [1, 2, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(t["SX_SEP"][:2], [0.2 / 3, 0], atol=1e-5)
        np.testing.assert_allclose(t["SX_MAGTOT"], [14, 15, *[np.nan] * 5], atol=1e-5)
        self.assertEqual(t["QFLG"].tolist(), ["A", "A", "C", "X", "X", "E", "H"])
        np.testing.assert_allclose(t["SNR"][[0, 2, 3]], np.array([1e3, 6, -0.5]) / 1.07)
        self.assertAlmostEqual(t["MAG"][0], 15, places=5)
        err = np.hypot(1.0857 * 1.07e-3, 0.01)
        self.assertAlmostEqual(t["MAGERR"][0], err, places=6)
        # no flux: no magnitude; no error: neither MAGERR nor SNR nor position errors
        self.assertTrue(np.isnan(t["MAG"][3]) and np.isnan(t["MAGERR"][3]))
        for c in ("SNR", "MAGERR", "RAERR", "DECERR", "RADECCORR", "ERRMAJ", "ERRPA"):
            self.assertTrue(np.isnan(t[c][4]), c)
        self.assertEqual(np.isnan(t["RAERR"]).sum(), 1)
        for c in ("FRACFLUX", "RCHI2", "SPREADERR"):
            expected = [0.5, 0.25, 1, 1, np.nan, 1, 1]
            np.testing.assert_array_equal(np.asarray(t[c]), expected, c)
        # sizes in arcsec, only of usable rows
        size = [0.8, np.nan, 1, np.nan, np.nan, 0.8, 0.8]
        np.testing.assert_allclose(np.asarray(t["FWHM"]), size, rtol=1e-6)
        e = [0.1, np.nan, 0.3, np.nan, np.nan, 0.1, 0.1]
        np.testing.assert_allclose(np.asarray(t["ELLIPTICITY"]), e, rtol=1e-6)
        np.testing.assert_allclose(t["MJD"][:3], [58012, 58037, 58030])
        self.assertEqual(t["EXPTIME"][0], 60)

    def test_halo(self):
        """Against all stars one by one; also inside the wing table and off the tile."""
        files, rng = self.files, np.random.default_rng(1)
        x, y = rng.uniform(-100, 500, (2, 40))
        mag = rng.uniform(4, 12, 40)
        ra, dec = files.wcs.all_pix2world(x, y, 0)
        ref = replace(
            files.reference, bright_sky=SkyCoord(ra, dec, unit="deg"), bright_mag=mag
        )
        rows = Table(dict(zip(("X_TILE", "Y_TILE"), rng.uniform(0, 400, (2, 500)))))
        rows["X_TILE"][:40], rows["Y_TILE"][:40] = x + 1, y  # on the stars
        header = fits.getheader(files.inputs.path_tile)
        halo = halo_level("T", rows, header, ref, 25.0, files.law)
        r = np.hypot(rows["X_TILE"] - x[:, None], rows["Y_TILE"] - y[:, None])
        # S = 0.2 r^-3, BACKSIG 5
        every = 10 ** (-0.4 * (mag[:, None] - 25)) * 0.2 * np.maximum(r, 3.5) ** -3 / 5
        np.testing.assert_allclose(halo, every.max(axis=0), rtol=1e-6)
        self.assertGreater(len(set(every.argmax(axis=0))), 10)
        # a law that is no power law and ends at 60 px; most rows are farther away
        short = Wing(
            np.array([4.0, 8, 15, 30, 60]), np.array([1, 0.2, 0.1, 1e-3, 1e-4])
        )
        self.assertGreater((r.min(axis=0) > 60).sum(), 50)
        halo = halo_level("T", rows, header, ref, 25.0, short)
        s = short(np.minimum(np.maximum(r, 3.5), 60))
        slope = np.log(1e-3) / np.log(60 / 15)  # of the last three values
        s *= (np.maximum(r, 60) / 60) ** slope
        every = 10 ** (-0.4 * (mag[:, None] - 25)) * s / 5
        np.testing.assert_allclose(halo, every.max(axis=0), rtol=1e-9)
        none = replace(ref, bright_sky=ref.bright_sky[:0], bright_mag=mag[:0])
        halo = halo_level("T", rows, header, none, 25.0, files.law)
        self.assertFalse(halo.any())
        lost = SkyCoord(np.append(ra, np.nan), np.append(dec, np.nan), unit="deg")
        lost = replace(ref, bright_sky=lost, bright_mag=np.append(mag, 5.0))
        with self.assertRaisesRegex(PipelineValueError, "^T: 1 bright 2MASS stars"):
            halo_level("T", rows, header, lost, 25.0, files.law)
        with self.assertRaisesRegex(PipelineValueError, "^T: zero point nan"):
            halo_level("T", rows, header, ref, np.nan, files.law)
        del header["BACKSIG"]
        with self.assertRaisesRegex(PipelineValueError, "^T: BACKSIG missing"):
            halo_level("T", rows, header, ref, 25.0, files.law)

    def test_halo_of_a_law_that_rises(self):
        """The farther and fainter star can have the brighter halo."""
        files, r = self.files, np.array([4.0, 10, 20, 40, 60, 100])
        wing = Wing(r, np.array([1e-2, 1e-4, 1e-4, 1e-3, 1e-4, 1e-5]))
        ra, dec = files.wcs.all_pix2world([100.0, 150.0], [200.0, 200.0], 0)
        ref = replace(
            files.reference,
            bright_sky=SkyCoord(ra, dec, unit="deg"),
            bright_mag=np.array([10.0, 10.5]),
        )
        rows = Table({"X_TILE": [110.0], "Y_TILE": [200.0]})
        header = fits.getheader(files.inputs.path_tile)
        halo = halo_level("T", rows, header, ref, 25.0, wing)
        np.testing.assert_allclose(halo, [10 ** (0.4 * 14.5) * 1e-3 / 5], rtol=1e-6)

    def test_halo_of_a_flat_or_short_law(self):
        """Against the law for every row and star: with an outer slope near 0, where
        flux^(2 / slope) is 0 as a float, and with a table that ends below 3.5 px."""
        files, rng = self.files, np.random.default_rng(1)
        header = fits.getheader(files.inputs.path_tile)
        x, y = [100.0, 250.0], [200.0, 220.0]
        ra, dec = files.wcs.all_pix2world(x, y, 0)
        sky = SkyCoord(ra, dec, unit="deg")
        rows = Table(dict(zip(("X_TILE", "Y_TILE"), rng.uniform(0, 400, (2, 500)))))
        rows["X_TILE"][:3], rows["Y_TILE"][:3] = [103.2, 110, 200], 200
        rows["X_TILE"][3], rows["Y_TILE"][3] = 310, 220  # at the end of the table
        r = [np.hypot(rows["X_TILE"] - a, rows["Y_TILE"] - b) for a, b in zip(x, y)]
        flat = ([4, 8, 15, 30, 60], [1e-2, 1e-3, 1e-6, 9.95e-7, 9.9e-7])
        for mag, (radii, s), winners in (
            ([10.0, 24.0], flat, 1),
            ([27.5, 24.0], flat, 2),  # the first too faint for the short way, wins near
            ([20.0, 24.0], ([1, 1.5, 2, 2.5, 3], [1, 0.5, 0.2, 0.1, 0.05]), 2),
        ):
            ref = replace(files.reference, bright_sky=sky, bright_mag=np.array(mag))
            law, flux = (
                Wing(np.array(radii), np.array(s)),
                10 ** (-0.4 * (np.array(mag) - 25)),
            )
            every = [f * law(np.maximum(d, 3.5)) / 5 for f, d in zip(flux, r)]
            self.assertEqual(len(set(np.argmax(every, axis=0))), winners)
            halo = halo_level("T", rows, header, ref, 25.0, law)
            np.testing.assert_allclose(halo, np.max(every, axis=0), rtol=1e-9)
        ref = replace(ref, bright_mag=np.array([-80.0, 10.0]))  # more than a float32
        with self.assertRaisesRegex(
            PipelineValueError, "^T: HALO of 1 rows not finite"
        ):
            halo_level("T", rows, header, ref, 25.0, files.law)

    def test_no_sextractor_source(self):
        files, rows = self.files, self.files.fitted()
        files.sx = files.sx[:0]
        rows["SX_ROW"], rows["SX_MATCH"] = -1, np.int16(0)
        t = files.build(rows)
        self.assertEqual(t["SX_ID"].tolist(), [""] * 7)
        for c in ("SX_SEP", "SX_MAGTOT"):
            self.assertTrue(np.isnan(t[c]).all(), c)

    def test_quality_flag(self):
        """The first that applies of X, H, E and the grades of the SExtractor list."""
        err = np.array([0.1085, 0.1086, 0.1550, 0.1552, 0.2171, 0.2172, 9.0])
        n = len(err)
        grades = ["A", "B", "B", "C", "C", "D", "D"]
        usable, zero = np.ones(n, bool), np.zeros(n)
        self.assertEqual(quality_grade(err, ~usable).tolist(), grades)
        flag = quality_flag(err, usable, zero + 0.999, zero + 0.01)
        self.assertEqual(flag.tolist(), grades)
        halo, spread = np.array([[1, 0, 1, 0], [0.011, 0.011, 0, np.nan]])
        flag = quality_flag(err[:4], usable[:4], halo, spread)
        self.assertEqual(flag.tolist(), ["H", "E", "H", "C"])
        flag = quality_flag(err[:4], ~usable[:4], halo, spread)
        self.assertEqual(flag.tolist(), ["X"] * 4)

    def test_magnitude_errors(self):
        snr = np.array([1000.0, 6.0, 0.0, -3.0, np.nan], "f4")
        err = magnitude_errors(snr, 0.0)
        expected = 1.085736 / np.array([1e3, 6, *[np.nan] * 3])
        np.testing.assert_allclose(err, expected, rtol=1e-6)
        err = magnitude_errors(snr, 0.1)
        self.assertAlmostEqual(err[0], np.hypot(0.1, 0.00108574), places=7)

    def test_grade_of_the_stored_error(self):
        """MAGERR is 0.21713999 before and 0.21714000 after it is stored as float32."""
        files, rows = self.files, self.files.fitted()
        rows["FLUX"][2] = 10 * psfcatalog.FLUX_SCALE * 5.004959
        path = f"{files.base}.psf.sources.fits"
        files.write(path, files.build(rows, 0.0095), 0.0095)
        for _ in range(2):
            t = fits.getdata(path, 1)
            self.assertAlmostEqual(t["MAGERR"][2], 0.21714, places=7)
            grade = quality_grade(t["MAGERR"], np.zeros(len(t), bool))
            self.assertEqual((t["QFLG"][2], grade[2]), ("D", "D"))
            psfcatalog.refresh_catalog(path, 0.0095)

    def gaia_field(self, n, seed=1):
        """Isolated stars with position errors of 0.1 to 50 mas that are 1.3 times too
        small, a floor, and a Gaia catalog of 10 years before with errors."""
        rng = np.random.default_rng(seed)
        t = Table({"RA": rng.uniform(280, 281, n), "DEC": rng.uniform(-37, -36, n)})
        t["MJD"], t["VALID"], t["SUPPORT"] = 57754.0, True, 1.0
        t["DX"] = 10 ** rng.uniform(-1, 1.7, n) / 1000 * 3  # px of 1 / 3 arcsec
        t["DY"], t["XYCORR"] = 0.7 * t["DX"], 0.5
        header = fits.getheader(self.files.inputs.path_tile)
        cd = WCS(header).pixel_scale_matrix * 3.6e6
        x, y = rng.normal(0, 1, (2, n))
        y = 0.5 * x + np.sqrt(0.75) * y
        shift = 1.3 * cd @ np.array([x * t["DX"], y * t["DY"]])
        a1, a2, r = FLOOR
        shift += rng.multivariate_normal(
            [0, 0], [[a1**2, r * a1 * a2], [r * a1 * a2, a2**2]], n
        ).T
        errors, motions = np.full((2, n), 1.0), np.array([[0.3], [0.6]]) * np.ones(n)
        shift += rng.normal(0, 1, (2, n)) * np.hypot(errors, 10 * motions)
        ra = t["RA"] - shift[0] / np.cos(np.radians(t["DEC"])) / 3.6e6
        stars = SkyCoord(
            ra,
            t["DEC"] - shift[1] / 3.6e6,
            unit="deg",
            pm_ra_cosdec=np.zeros(n) * u.mas / u.yr,
            pm_dec=np.zeros(n) * u.mas / u.yr,
            obstime=Time(57754.0 - 3652.5, format="mjd"),
        )
        return t, header, np.zeros(n), (stars, errors, motions)

    def test_scale_and_floor_of_the_positions(self):
        rows, header, share, gaia = self.gaia_field(20000)
        # what must not count: neighbors, rows not valid, Gaia stars without errors
        shifted = np.arange(20000) % 4
        rows["DEC"][shifted == 1] += 50 / 3.6e6
        rows["DEC"][shifted == 2] -= 50 / 3.6e6
        share[shifted == 1], rows["VALID"][shifted == 2] = 0.02, False
        gaia[2][:, :200] = np.nan
        with self.assertLogs(psfcatalog.log, "INFO") as logs:
            p = calibrate_positions("T", rows, header, share, gaia)
        self.assertIn("PSF positions of T against Gaia, 9900 isolated", logs.output[0])
        self.assertAlmostEqual(p.scale, 1.3, delta=0.07)
        np.testing.assert_allclose(p.floor, FLOOR, atol=0.5)
        self.assertGreater(p.n_scale, 1000)
        self.assertGreater(p.n_floor, 1000)

    def test_too_few_stars_for_the_positions(self):
        """The default values, with 0 stars in the numbers, and the log says so."""
        rows, header, share, gaia = self.gaia_field(20000)
        few = np.arange(20000) < 40
        default = PositionErrors(psfcatalog.POS_SCALE, psfcatalog.POS_FLOOR, 0, 0)
        with self.assertLogs(psfcatalog.log, "INFO") as logs:
            p = calibrate_positions("T", rows[few], header, share[few], gaia)
        self.assertEqual(p, default)
        self.assertEqual(logs.output[0].count("default"), 2)
        rows["DEC"] += 1  # no Gaia star at all
        self.assertEqual(calibrate_positions("T", rows, header, share, gaia), default)

    def test_shift_against_gaia_is_no_error(self):
        """A common shift of all positions does not change scale and floor."""
        rows, header, share, gaia = self.gaia_field(20000)
        expected = calibrate_positions("T", rows, header, share, gaia)
        self.assertGreater(min(expected.n_scale, expected.n_floor), 1000)
        rows["DEC"] += 20 / 3.6e6
        p = calibrate_positions("T", rows, header, share, gaia)
        self.assertAlmostEqual(p.scale, expected.scale, delta=0.02)
        np.testing.assert_allclose(p.floor, expected.floor, atol=0.1)

    def test_positions_that_do_not_fit_gaia(self):
        """Errors ten times too large: nothing is believed, the defaults with a warning."""
        rows, header, share, gaia = self.gaia_field(20000)
        rows["DX"], rows["DY"] = rows["DX"] * 10, rows["DY"] * 10
        with self.assertLogs(psfcatalog.log, "WARNING") as logs:
            p = calibrate_positions("T", rows, header, share, gaia)
        self.assertEqual(
            p, PositionErrors(psfcatalog.POS_SCALE, psfcatalog.POS_FLOOR, 0, 0)
        )
        self.assertIn("the defaults are taken", logs.output[0])

    def test_rows_that_cannot_be_published(self):
        for change, message in (
            (lambda t: t["RA"].__setitem__(4, np.nan), "rows without a position"),
            (lambda t: t["DX"].__setitem__(0, np.inf), "1 usable rows without a legal"),
            (lambda t: t["FLUX"].__setitem__(0, np.nan), "usable rows without MAG"),
            (lambda t: t["DFLUX"].__setitem__(0, 0), "usable rows without MAGERR"),
        ):
            rows = self.files.fitted()
            change(rows)
            with self.assertRaisesRegex(PipelineValueError, f"T.fits: .*{message}"):
                self.files.build(rows)
        rows = self.files.fitted()
        for c in ("RA", "DEC"):
            rows[c][2] = rows[c][3]
        with self.assertRaisesRegex(PipelineValueError, "T.fits: 1 IDs not unique"):
            self.files.build(rows)

    def test_inputs_before_the_fit(self):
        """What would stop the catalog after the fit, without any row of it."""
        files, path = self.files, self.files.inputs.path_tile
        sky = SkyCoord(np.full(100, 280.0), np.full(100, -37.0), unit="deg")
        mag = np.full(100, 13.0)
        ref = replace(files.reference, sky=sky, mag=mag, err=mag)
        psfcatalog.check_inputs(path, ref, files.law)
        for few in (
            replace(ref, mag=np.append(mag[1:], 15.0)),
            replace(ref, err=np.append(mag[1:], np.nan)),
        ):
            with self.assertRaisesRegex(PipelineValueError, "T.fits: .*2MASS has 99 w"):
                psfcatalog.check_inputs(path, few, files.law)
        lost = replace(ref, bright_sky=SkyCoord([np.nan], [0.0], unit="deg"))
        with self.assertRaisesRegex(PipelineValueError, "T.fits: 1 bright 2MASS"):
            psfcatalog.check_inputs(path, lost, files.law)
        for card in ("BACKSIG", "PHOTSYS", "PSF_FWHM", "ELLIPTIC"):
            with fits.open(path) as f:
                value = f[0].header.pop(card)
                f.writeto(path, overwrite=True)
            with self.assertRaisesRegex(PipelineValueError, f"T.fits: .*{card}"):
                psfcatalog.check_inputs(path, ref, files.law)
            fits.setval(path, card, value=value)
        with self.assertRaisesRegex(PipelineValueError, "psf_photometric_error_floor"):
            psfcatalog.photometric_floor(-0.01, "H")

    def test_written_catalog(self):
        files = self.files
        path = f"{files.base}.psf.sources.fits"
        catalog = files.build()
        for _ in range(2):  # replaces its own output
            files.write(path, catalog)
        # an ESO source list but for the cards of the SExtractor photometry
        cards = ("PHOTZP", "PHOTZPER", "ABMAGLIM", "ABMAGSAT")
        problems = check_product(path, "SCIENCE.SRCTBL", final=False)
        self.assertEqual(len(problems), 2 * len(cards), problems)
        for problem in problems:
            self.assertRegex(problem, "|".join(cards))
        self.assertFalse([f for f in os.listdir(os.path.dirname(path)) if "tmp" in f])
        with fits.open(path) as f:
            self.assertEqual((len(f), f[1].name), (2, "HDU01"))
            self.assertEqual(f[0].header["PHOTIERR"], 0.01)
            h = f[1].header
            expected = {"REFMAGLO": 12.25, "REFMAGHI": 14.5, "PSFZP": 25.0}
            expected |= {"PSFZPERR": 0.0012, "PSFERRV": 5}
            expected |= {"PSFFSCAL": 1.07, "PSFMAG5": 20.5}
            expected |= {"PSFNZP": 345, "PSFKSIG": 1.14, "PSFMIXID": "a" * 64}
            expected |= {
                "PSFWINGR": 240,
                "PSFPSCAL": 1.2,
                "PSFNPSCL": 3000,
                "ASTRFLRA": 4.0,
                "ASTRFLDE": 9.0,
                "ASTRFLCO": -0.4,
                "ASTRFLN": 2000,
                "ASTRFSRC": "GAIA",
                "CSCOMMIT": "e648ee9+9 patches",
            }
            expected |= {k: PHOTOMETRY[k] for k in ("PSF_FWHM", "ELLIPTIC", "PHOTSYS")}
            self.assertEqual({k: h[k] for k in expected}, expected)
            self.assertFalse([k for k in cards if k in h])
            for hdu in f:
                self.assertTrue(all(c.is_blank for c in hdu.header.cards[-36:]))
            for k, (name, tform, *_, comment, _) in enumerate(PSF_COLUMNS, 1):
                cards = [h[f"{c}{k}"] for c in ("TTYPE", "TFORM", "TCOMM")]
                self.assertEqual(cards, [name, tform, comment])
                a, b = np.asarray(f[1].data[name]), np.asarray(catalog[name])
                np.testing.assert_array_equal(a, b, name)

    def test_limiting_magnitude(self):
        """Stars over a sky of uneven noise, of which only S/N > 4 (true noise) is found:
        the magnitude at which the average star has S/N 5. Other rows do not count."""
        rng, n, limit = np.random.default_rng(3), 40_000, 20.0
        mag = rng.uniform(16, 21.5, n)
        noise = np.exp(rng.normal(0, 0.2, n))  # relative
        snr = 5 * 10 ** (-0.4 * (mag - limit)) / noise
        found = snr > 4
        t = Table({"MAG": mag[found], "SNR": snr[found]})
        t["QFLG"], t["SUPPORT"], share = "D", 1.0, np.zeros(len(t))
        # a quarter each: extended, next to a bad pixel, next to another star
        k = np.arange(len(t)) % 4
        t["MAG"][k > 0] -= 2
        t["QFLG"][k == 1], t["SUPPORT"][k == 2], share[k == 3] = "E", 0.99, 0.02
        mag5 = psfcatalog.limiting_magnitude("T", t, share)
        self.assertAlmostEqual(mag5, limit, delta=0.03)
        t["QFLG"] = "X"
        with self.assertRaisesRegex(PipelineValueError, "T: no isolated star with S/N"):
            psfcatalog.limiting_magnitude("T", t, share)

    def test_columns_from_the_cards(self):
        """MAG, SNR, MAGERR and HALO made again with the cards of the written file."""
        files, rows = self.files, self.files.fitted()
        path = f"{files.base}.psf.sources.fits"
        files.write(path, files.build(rows, 0.012), 0.012)
        t, h = fits.getdata(path, 1, header=True)
        flux, error = np.asarray(rows["FLUX"]), np.asarray(rows["DFLUX"])
        ok = t["QFLG"] != "X"
        mag = h["PSFZP"] - 2.5 * np.log10(flux[ok])
        np.testing.assert_allclose(t["MAG"][ok], mag, rtol=1e-6)
        snr = flux[ok] / (h["PSFFSCAL"] * error[ok])
        np.testing.assert_allclose(t["SNR"][ok], snr, rtol=1e-6)
        floor = fits.getheader(path)["PHOTIERR"]
        err = np.hypot(2.5 / np.log(10) / snr, floor)
        np.testing.assert_allclose(t["MAGERR"][ok], err, rtol=1e-6)
        r = np.hypot(
            rows["X_TILE"] - 300, rows["Y_TILE"] - 251.9
        )  # of the star, 12 mag
        halo = 10 ** (-0.4 * (12 - h["PSFZP"])) * 0.2 * r**-3 / 5
        np.testing.assert_allclose(t["HALO"], halo, rtol=1e-4)

    def test_refresh(self):
        """Another floor: as if written with it, however often; back: the first file."""
        files = self.files
        path, other = (f"{files.base}.{k}.fits" for k in ("psf.sources", "other"))
        rows = files.fitted()
        rows["FLUX"][2] = 53.7  # S/N 5.02: C with the floor 0.01, D with 0.07

        def content(name):
            with open(name, "rb") as f:
                return f.read()

        files.write(path, files.build(rows, 0.01), 0.01)
        files.write(other, files.build(rows, 0.07), 0.07)
        first = content(path)
        self.assertEqual("".join(fits.getdata(path, 1)["QFLG"]), "AACXXEH")
        for _ in range(2):
            psfcatalog.refresh_catalog(path, 0.07)
            self.assertEqual(content(path), content(other))
        self.assertEqual("".join(fits.getdata(path, 1)["QFLG"]), "AADXXEH")
        self.assertEqual(fits.getheader(path)["PHOTIERR"], 0.07)
        psfcatalog.refresh_catalog(path, 0.01)
        self.assertEqual(content(path), first)
        # a write that fails: nothing changes, nothing is left
        with (
            patch.object(psfcatalog, "set_cards", side_effect=OSError("disk full")),
            self.assertRaisesRegex(PipelineValueError, "sources.fits: disk full"),
        ):
            psfcatalog.refresh_catalog(path, 0.07)
        self.assertEqual(content(path), first)
        self.assertFalse([f for f in os.listdir(os.path.dirname(path)) if "tmp" in f])
        with self.assertRaisesRegex(PipelineFileNotFoundError, "none.fits"):
            psfcatalog.refresh_catalog(f"{files.base}.none.fits", 0.01)

    def test_floor_of_the_band(self):
        """Without a value in the setup, in the step and in the refresh."""
        floors = [psfcatalog.photometric_floor(None, b) for b in ("J", "H", "Ks")]
        self.assertEqual(floors, [0.01, 0.014, 0.01])
        self.assertEqual(psfcatalog.photometric_floor(0.0, "H"), 0.0)
        files = self.files
        path = f"{files.base}.psf.sources.fits"
        files.write(path, files.build(floor=0.05), 0.05)
        psfcatalog.refresh_catalog(path, None)
        self.assertEqual(fits.getheader(path)["PHOTIERR"], 0.014)  # FILTER H
        err = np.hypot(1.0857 * 1.07e-3, 0.014)
        self.assertAlmostEqual(fits.getdata(path, 1)["MAGERR"][0], err, places=6)
        fits.setval(path, "FILTER", value="Ks", ext=0)
        psfcatalog.refresh_catalog(path, None)
        self.assertEqual(fits.getheader(path)["PHOTIERR"], 0.01)

    def test_refresh_of_other_columns(self):
        """The two columns are written as bytes: only into a table as written here."""
        files = self.files
        path = f"{files.base}.psf.sources.fits"
        files.write(path, files.build())
        with fits.open(path) as f:
            table = Table(f[1].data)
            table["QFLG"] = np.asarray(table["QFLG"]).astype("U2")
            f[1] = fits.BinTableHDU(table, header=f[1].header)
            f.writeto(path, overwrite=True)
        with self.assertRaisesRegex(
            PipelineValueError, "sources.fits: MAGERR, QFLG or"
        ):
            psfcatalog.refresh_catalog(path, 0.07)

    def test_refresh_of_a_sealed_file(self):
        """It loses its checksums, for the finalizer to write new ones. Damaged: refused."""
        files, floor = self.files, 0.070049
        path = f"{files.base}.psf.sources.fits"
        files.write(path, files.build())
        size = os.path.getsize(path)
        with fits.open(path, mode="update") as f:
            for hdu in f:
                hdu.add_checksum()
        psfcatalog.refresh_catalog(path, floor)
        self.assertEqual(fits.getheader(path)["PHOTIERR"], floor)
        with fits.open(path, mode="update") as f:
            for hdu in f:
                self.assertFalse({"CHECKSUM", "DATASUM"} & set(hdu.header))
                hdu.add_checksum()
            start = f.fileinfo(1)["datLoc"]
        self.assertEqual(os.path.getsize(path), size)
        with open(path, "r+b") as f:
            f.seek(start)
            f.write(b"Z")  # of the first ID
        with self.assertRaisesRegex(PipelineValueError, "DATASUM does not match"):
            psfcatalog.refresh_catalog(path, 0.01)

    def test_error_floor_that_is_no_floor(self):
        """The rule of the setup, also without it."""
        files = self.files
        path = f"{files.base}.psf.sources.fits"
        files.write(path, files.build())
        with open(path, "rb") as f:
            before = f.read()
        for floor in (np.float32(0.01), np.int64(0)):  # numbers of numpy are numbers
            np.testing.assert_allclose(
                psfcatalog.magnitude_errors([100.0], floor),
                np.hypot(0.0108574, floor),
                1e-5,
            )
        for floor in (-0.01, np.nan, np.inf, True):
            error = "psf_photometric_error_floor must be a number >= 0"
            with self.assertRaisesRegex(PipelineValueError, error):
                files.build(floor=floor)
            with self.assertRaisesRegex(PipelineValueError, f"sources.fits: {error}"):
                psfcatalog.refresh_catalog(path, floor)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), before)

    def test_refresh_of_a_damaged_file(self):
        files = self.files
        path = f"{files.base}.psf.sources.fits"
        for column, value, message in (
            ("QFLG", "", "psf.sources.fits: QFLG .'', 'Q'., not one of ABCDEHX"),
            ("SNR", np.nan, "psf.sources.fits: 1 usable rows without a positive SNR"),
            ("SNR", 0.0, "psf.sources.fits: 1 usable rows without a positive SNR"),
            ("PSFERRV", 4, "psf.sources.fits: error model 4 .PSFERRV., this version"),
        ):
            with self.subTest(column=column, value=value):
                files.write(path, files.build())
                with fits.open(path, mode="update") as f:
                    if column == "PSFERRV":
                        f[1].header[column] = value
                    else:
                        f[1].data[column][0] = value
                    if column == "QFLG":
                        f[1].data[column][1] = "Q"
                with open(path, "rb") as f:
                    before = f.read()
                with self.assertRaisesRegex(PipelineValueError, message):
                    psfcatalog.refresh_catalog(path, 0.01)
                with open(path, "rb") as f:
                    self.assertEqual(f.read(), before)

    def test_columns_shared_with_the_sextractor_list(self):
        """Same name, same type and unit."""
        old = {c[0]: c for c in SOURCE_COLUMNS}
        shared = [c for c in PSF_COLUMNS if c[0] in old]
        self.assertEqual(len(shared), 17)
        for c in shared:
            self.assertEqual(c[:4], old[c[0]][:4])
        self.assertLessEqual(max(len(c[4]) for c in PSF_COLUMNS), 68)


if __name__ == "__main__":
    unittest.main()

"""QC plots of the PSF photometry (tools/psfqc.py)."""

import os
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import QTable, Table
from astropy.time import Time
from matplotlib.text import Text

from tests import test_psfrows
from vircampype.pipeline.errors import (
    PipelineError,
    PipelineFileNotFoundError,
    PipelineValueError,
)
from vircampype.tools import psfqc, psfrows
from vircampype.tools.psfrows import Reference


class TestPlots(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = lambda name: os.path.join(tmp.name, name)
        # 1100 x 72 px: more rows than are read at once, and incomplete bins
        shape = (1100, 72)
        rng = np.random.default_rng(1)
        self.left = rng.normal(0, 1, shape).astype("f4")  # what the fit left
        model, sky = np.full(shape, 7, "f4"), np.full(shape, 20, "f4")
        tile, weight, satmap = self.left + model + sky, np.ones(shape), np.zeros(shape)
        tile[:32, :32], weight[:32, :11] = 500, 0  # 21 of 32 columns are left
        satmap[2, 20] = 1
        tile[2, 20], tile[2, 21] = 1e6, np.nan
        weight[1056:1088, :25] = 0  # 7 of 32 columns are left
        fits.writeto(self.path("T.fits"), tile.astype("f4"))
        fits.writeto(self.path("T.weight.fits"), weight.astype("f4"))
        fits.writeto(self.path("T.satmap.fits"), satmap.astype("u1"))
        hdus = [fits.PrimaryHDU(model), fits.ImageHDU(sky, name="SKY")]
        fits.HDUList(hdus).writeto(self.path("images.fits"))
        self.inputs = SimpleNamespace(
            band="H",
            shape=shape,
            path_tile=self.path("T.fits"),
            path_weight=self.path("T.weight.fits"),
            path_satmap=self.path("T.satmap.fits"),
        )

        n = 60
        ra, mag = 280 + np.arange(n) * 0.01, np.linspace(12, 17.9, n)
        sky, err = SkyCoord(ra, np.full(n, -37.0), unit="deg"), np.full(n, 0.02)
        self.ref = Reference((12.0, 14.5), sky, mag, err, sky[:0], mag[:0])
        self.sources = Table({"ID": [f"S{k:02d}" for k in range(n)], "MAG": mag})
        self.sources["CLS"], self.sources["CFLG"] = 0.9, False
        self.sources["CLS"][3], self.sources["CFLG"][4] = 0.1, True
        self.sources["RA_ICRS"], self.sources["DEC_ICRS"] = ra, -37.0
        self.catalog = QTable({"RA_ICRS": ra[::-1], "DEC_ICRS": np.full(n, -37.0)})
        self.catalog["MAG"] = (mag[::-1] + 0.25).astype("f4")
        self.catalog["QFLG"], self.catalog["SX_MATCH"] = "A", 1
        self.catalog["SX_ID"] = self.sources["ID"][::-1]
        self.catalog["QFLG"][:2] = "X"  # S59, S58
        self.catalog["QFLG"][3:6] = ["H", "E", "D"]  # usable
        self.catalog["SX_ID"][2], self.catalog["SX_MATCH"][2] = "", 0  # S57
        self.catalog["SNR"], self.catalog["SUPPORT"] = 100.0, 1.0

    def compare(self, name="compare.pdf"):
        self.sources.write(self.path("T.sources.fits"), overwrite=True)
        sources = psfqc.read_sources(self.path("T.sources.fits"))
        header = test_psfrows._header()
        left = psfqc.binned_residual(self.inputs, self.path("images.fits"))
        psfqc.plot_compare(
            self.path(name),
            self.catalog,
            psfqc.fitted_rows("T.psf.sources.fits", self.catalog, sources, header),
            sources,
            self.ref,
            self.inputs,
            psfqc.Residuals(
                np.zeros(0), np.zeros(0, bool), left, 0, *[np.zeros(0)] * 3
            ),
            50,
        )

    def test_residual(self):
        out = psfqc.binned_residual(self.inputs, self.path("images.fits"))
        self.assertEqual(out.shape, (34, 2))
        self.assertAlmostEqual(out[1, 1], self.left[32:64, 32:64].mean(), places=5)
        self.assertAlmostEqual(out[33, 1], self.left[1056:1088, 32:64].mean(), places=5)
        self.assertAlmostEqual(out[0, 0], 500 - 27, places=4)
        self.assertEqual(np.argwhere(np.isnan(out)).tolist(), [[33, 0]])

    def test_plots(self):
        with mock.patch.object(
            psfqc, "draw_phot_reference", wraps=psfqc.draw_phot_reference
        ) as draw:
            psfqc.plot_reference(
                self.path("phot.pdf"), self.catalog, self.ref, "H", dpi=50
            )
            self.compare()
        (_, x, y, *_), (_, a, b, *_) = (c.args for c in draw.call_args_list)
        self.assertEqual((len(x), len(a)), (58, 55))  # S3 and S4 are no good stars
        np.testing.assert_allclose(y, -0.25, atol=1e-5)
        np.testing.assert_allclose(b, 0.25, atol=1e-5)
        for name in ("phot.pdf", "compare.pdf"):
            self.assertGreater(os.path.getsize(self.path(name)), 5000)

    def test_other_source_list(self):
        self.sources["ID"][10] = "other"
        with self.assertRaisesRegex(PipelineValueError, "T.psf.sources.fits: SX_ID of"):
            self.compare()

    def test_empty_source_list(self):
        self.sources = self.sources[:0]
        with self.assertRaisesRegex(PipelineValueError, "T.sources.fits: no sources"):
            self.compare()


class TestRowsFromDisk(unittest.TestCase):
    """The plots get what the fit had from the file of the catalog."""

    ZP = test_psfrows.TestZeroPoint.ZP
    setUp = test_psfrows.TestZeroPoint.setUp

    def test_positions_and_links(self):
        cat, header = self.cat, test_psfrows._header()
        cat["RA"], cat["DEC"] = psfrows._wcs(header).all_pix2world(
            cat["X_TILE"], cat["Y_TILE"], 0
        )
        c = Table({n: np.zeros(len(cat), "f4") for n in psfqc.CATALOG_COLUMNS})
        c["RA_ICRS"], c["DEC_ICRS"] = cat["RA"], cat["DEC"]
        c["QFLG"] = np.full(len(cat), "A")
        c["SX_MATCH"], c["SX_ID"] = np.zeros(len(cat), "i2"), np.zeros(len(cat), "U20")
        c["SX_MATCH"][[7, 9]], c["SX_ID"][[7, 9]] = [1, 2], ["S3", "S1"]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "T.psf.sources.fits")
            c.write(path)
            catalog = psfqc.read_catalog(path)
        sources = Table({"ID": ["S3", "S2", "S1"]})
        rows = psfqc.fitted_rows(path, catalog, sources, header)
        self.assertEqual(rows["SX_ROW"][[6, 7, 8, 9]].tolist(), [-1, 0, -1, 2])
        for name in ("X_TILE", "Y_TILE"):
            np.testing.assert_allclose(rows[name], cat[name], atol=1e-5)


class TestNewPlots(unittest.TestCase):
    """600 x 700 px with a grid of stars; the model has 98 % of their light."""

    N = 100

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = lambda name: os.path.join(tmp.name, name)
        rng = np.random.default_rng(1)
        n, shape = self.N, (600, 700)
        grid = np.meshgrid(np.arange(10) * 65 + 50.0, np.arange(10) * 55 + 50.0)
        x, y = (g.ravel() + rng.uniform(-0.5, 0.5, n) for g in grid)
        self.mag = np.linspace(12.1, 14.4, n)
        flux = 10 ** (-0.4 * (self.mag - 25))
        yy, xx = np.indices(shape)
        light = np.zeros(shape)
        for a, b, f in zip(x, y, flux):
            r2 = (xx - a) ** 2 + (yy - b) ** 2
            light += f * np.exp(-r2 / 2) / (2 * np.pi)
        satmap = np.zeros(shape, "u1")
        satmap[int(y[0]) + 8, int(x[0])] = 1  # in the stamp of the first star
        images = {"T": light + 20, "T.weight": np.ones(shape), "T.satmap": satmap}
        for name, image in images.items():
            fits.writeto(self.path(f"{name}.fits"), image.astype("f4"))
        sky = fits.ImageHDU(np.full(shape, 20, "f4"), name="SKY")
        model = fits.PrimaryHDU((0.98 * light).astype("f4"))
        fits.HDUList([model, sky]).writeto(self.path("images.fits"))
        self.inputs = SimpleNamespace(
            band="H",
            shape=shape,
            path_tile=self.path("T.fits"),
            path_weight=self.path("T.weight.fits"),
            path_satmap=self.path("T.satmap.fits"),
        )

        ra = 280 + np.arange(n) * 0.01
        sky = SkyCoord(ra, np.full(n, -37.0), unit="deg")
        mag, err = self.mag + 0.03, np.full(n, 0.02)
        self.ref = Reference((12.0, 14.5), sky, mag, err, sky[:0], mag[:0])
        self.sources = Table({"ID": [f"S{k:03d}" for k in range(n)]})
        self.sources["MAG"], self.sources["CLS"] = self.mag - 0.02, 0.9
        self.sources["CFLG"] = False
        self.sources["RA_ICRS"] = ra + 0.02 / 3600 * np.arange(n) % 2
        self.sources["DEC_ICRS"] = -37.0
        self.sources.write(self.path("T.sources.fits"))
        self.fitted = Table({"X_TILE": x, "Y_TILE": y, "FLUX": flux})
        self.fitted["SX_ROW"] = np.arange(n)
        c = QTable({"RA_ICRS": ra, "DEC_ICRS": np.full(n, -37.0), "MAG": self.mag})
        c["QFLG"] = np.resize(["A", "B", "C"], n)  # all of them clean
        c["SX_MATCH"], c["SUPPORT"], c["SNR"] = 1, 1.0, 100.0
        c["FRACFLUX"], c["SPREAD_MODEL"], c["SPREADERR"] = 0.95, 0.001, 0.001
        c["SX_MAGTOT"] = self.mag - 0.1
        c["RCHI2"], c["MJD"], c["MAGERR"] = 2.0, 57754.0, 0.01
        c["RAERR"], c["DECERR"] = 3.0, 6.0
        # Gaia - PSF: scatter of 5 and 10 mas about 2 and -3 mas, no error of the motion
        mas, dec = 1 / 3.6e6, np.radians(-37)
        offsets = rng.normal((2, -3), (5, 10), (n, 2)).T * mas
        self.gaia = (
            SkyCoord(
                ra + offsets[0] / np.cos(dec),
                -37 + offsets[1],
                pm_ra_cosdec=np.zeros(n) * u.mas / u.yr,
                pm_dec=np.zeros(n) * u.mas / u.yr,
                obstime=Time(57754.0, format="mjd"),
                unit="deg",
            ),
            np.array([np.full(n, 4.0), np.full(n, 8.0)]),
            np.zeros((2, n)),
        )
        self.offsets = offsets / mas
        self.catalog = c
        self.share, self.calibrators = np.zeros(n), np.ones(n, bool)

    def plot(self, name):
        """Axes of a plot; its file must be there."""
        catalog, common = self.catalog, {"fitted": self.fitted, "inputs": self.inputs}
        zp = {"share": self.share, "ref": self.ref}
        sources = {"sources": psfqc.read_sources(self.path("T.sources.fits"))}
        if name == "residuals":
            path, images = self.path("T.psf.qc.fits"), self.path("images.fits")
            psfqc.write_residuals(
                path,
                catalog,
                **common,
                **zp,
                calibrators=self.calibrators,
                path_images=images,
                mix_id="a" * 64,
            )
            kept = psfqc.read_residuals(path, len(catalog))
            catalog, common = None, {"residuals": kept}
        extra = {
            "residuals": {},
            "phot2d": zp | sources,
            "detections": sources,
            "neighbors": zp | {"calibrators": self.calibrators, "fwhm": 2.4},
            "morphology": sources,
            "astrometry": sources | {"gaia": self.gaia},
            "quality": {"ref": self.ref},
        }[name]
        if name == "quality":
            del common["fitted"]
        path, figures = self.path(f"{name}.pdf"), []
        save = psfqc._save

        def kept(fig, *args):
            figures.append(fig)
            save(fig, *args)

        if catalog is not None:
            common["catalog"] = catalog
        with mock.patch.object(psfqc, "_save", kept):
            getattr(psfqc, f"plot_{name}")(path=path, dpi=50, **common, **extra)
        self.assertGreater(os.path.getsize(path), 5000)
        return figures[0].axes

    def texts(self, axes):
        return [t.get_text() for ax in axes for t in ax.texts]

    def test_residuals(self):
        left, middle, top, low, *_ = self.plot("residuals")
        star, rest = (np.asarray(ax.images[0].get_array()) for ax in (left, middle))
        self.assertEqual(star.shape, (25, 25))
        self.assertEqual(np.unravel_index(star.argmax(), star.shape), (12, 12))
        self.assertAlmostEqual(rest[12, 12], 2.0, delta=0.05)
        self.assertAlmostEqual(low.lines[0].get_ydata()[0], 2.0, delta=0.6)
        self.assertLess(abs(low.lines[0].get_ydata()[-1]), 0.01)
        # the star next to the saturated pixel is not used
        self.assertEqual(self.texts([top]), ["99 stars"])

    def test_residuals_without_the_error_floor(self):
        """The stars of the kept file do not depend on the grade, so that it is right
        also after a refresh with another floor. It is small."""
        self.catalog["QFLG"][:40] = "D"
        self.assertEqual(self.texts(self.plot("residuals")[2:3]), ["99 stars"])
        self.catalog["QFLG"][1:4] = ["X", "H", "E"]
        self.assertEqual(self.texts(self.plot("residuals")[2:3]), ["96 stars"])
        self.assertLess(os.path.getsize(self.path("T.psf.qc.fits")), 40000)

    def test_share_and_calibrators_of_the_fit(self):
        """By row in the kept file, which names tile and PSF; not for another catalog."""
        self.share = np.linspace(0, 0.5, self.N) + 0.01  # 0.01: not isolated
        self.share[3], self.calibrators[::3] = np.nan, False
        self.plot("residuals")
        path = self.path("T.psf.qc.fits")
        kept = psfqc.read_residuals(path, self.N)
        np.testing.assert_array_equal(kept.share, self.share)  # no rounding
        np.testing.assert_array_equal(kept.calibrators, self.calibrators)
        header = fits.getheader(path)
        self.assertEqual((header["PROV1"], header["PSFMIXID"]), ("T.fits", "a" * 64))
        with self.assertRaisesRegex(PipelineValueError, "T.psf.qc.fits: 100 rows, the"):
            psfqc.read_residuals(path, self.N + 1)

    def test_stamps(self):
        rng = np.random.default_rng(1)
        image = rng.normal(size=(2100, 60)).astype("f4")
        path = self.path("tall.fits")
        fits.writeto(path, image)
        x, y = np.array([10.4, 48.6, 30.0]), np.array([1023.0, 1024.4, 2088.0])
        cuts = psfqc._stamps([(path, 0)], image.shape, x, y, 10)[0]
        for cut, i, j in zip(cuts, (1023, 1024, 2088), (10, 49, 30)):
            np.testing.assert_array_equal(cut, image[i - 10 : i + 11, j - 10 : j + 11])

    def test_median_map(self):
        rng = np.random.default_rng(1)
        n = 40000
        x, y = rng.uniform(-0.5, 9999.5, (2, n))
        z = rng.normal(5, 20, n) + 30 * (x >= 4999.5)
        shape = (10000, 10000)
        self.assertEqual([psfqc._map_bin(k, shape) for k in (n, 1000)], [500, 2000])
        image = psfqc._median_map(x, y, z, shape, 500)
        self.assertEqual(image.shape, (20, 20))
        error = 1.2533 * 20 / np.sqrt(100)
        self.assertAlmostEqual(np.std(image[:, :10]), error, delta=0.4)
        self.assertAlmostEqual(image[:, :10].mean(), 5, delta=0.8)
        self.assertAlmostEqual(image[:, 10:].mean(), 35, delta=0.8)
        # equal bins also if the size does not divide the tile, stars on the edge kept
        image = psfqc._median_map(x, y, x, shape, 6000)
        np.testing.assert_allclose(image, [[2500, 7500]] * 2, atol=100)
        edge = np.full(10, 9999.8)
        image = psfqc._median_map(edge, edge, edge, shape, 6000)
        self.assertEqual(np.argwhere(np.isfinite(image)).tolist(), [[1, 1]])
        few = psfqc._median_map(x[:9], y[:9], z[:9], shape, 10000)
        self.assertTrue(np.isnan(few).all())

    def test_phot2d(self):
        self.catalog["SNR"][:7] = 10
        self.share[7:12] = 0.5
        left, right, *_ = self.plot("phot2d")
        for ax, n, value in ((left, 100, 30), (right, 88, 20)):
            image = np.ma.filled(ax.images[0].get_array(), np.nan)
            np.testing.assert_allclose(image[np.isfinite(image)], value, atol=1e-3)
            self.assertEqual(self.texts([ax]), [f"{n} stars, scatter 0 mmag"])

    def test_phot2d_same_bins(self):
        """The panel with fewer stars sets the size of the bins of both."""
        self.catalog["SNR"][:70] = 10
        with mock.patch.object(psfqc, "MAP_BIN", 1):
            left, right, *_ = self.plot("phot2d")
        size = int(np.ceil(np.sqrt(psfqc.MAP_STARS * 600 * 700 / 30)))
        for ax in (left, right):
            shape = ax.images[0].get_array().shape
            self.assertEqual(shape, (-(-600 // size), -(-700 // size)))

    def test_detections(self):
        self.catalog["SX_MATCH"][:30] = 0
        self.catalog["SX_MATCH"][30:35] = 2
        self.catalog["QFLG"][[0, 1, 30, 40, 50, 51]] = ["X", "D", "H", "E", "X", "H"]
        self.catalog["MAG"][0] = np.nan
        top, _, right, *_ = self.plot("detections")
        labels = [t.get_text() for t in top.get_legend().get_texts()]
        names = ["SExtractor", "PSF, in SExtractor", "PSF only"]
        self.assertEqual(labels, names)
        numbers = [np.nansum(p.get_data().values) for p in top.patches]
        self.assertEqual(numbers, [100, 66, 28])
        self.assertEqual(np.nansum(right.images[0].get_array()), 28)

    def test_rings(self):
        rng = np.random.default_rng(1)
        xy = rng.uniform(0, 1000, (200000, 2))
        xy[:200] = rng.uniform(100, 900, (200, 2))
        mag = np.r_[np.full(200, 12.0), np.full(199800, 15.0)]
        count, area, edges = psfqc._ring_density(xy, mag, np.arange(200), 2.0)
        self.assertEqual((len(edges), edges[-1]), (31, 15))
        self.assertAlmostEqual(area.sum(), np.pi * 15**2)
        expected = 200 * 0.2 * area * 4  # 0.2 rows per px^2, 4 px^2 per FWHM^2
        self.assertLess(np.max(np.abs(count - expected) / np.sqrt(expected)), 5)

    def test_neighbors(self):
        self.share[:40], self.calibrators[:40] = 0.1, False
        _, right = self.plot("neighbors")
        labels = [t.get_text() for t in right.get_legend().get_texts()]
        self.assertEqual(labels[:2], ["Calibration stars", "Other stars"])
        numbers = [len(points.get_offsets()) for points in right.collections[:2]]
        self.assertEqual(numbers, [40, 60])  # others first

    def test_neighbors_reference_of_the_window(self):
        """A nearer 2MASS star outside the window does not hide the one of the zero point."""
        ra, dec, ref = self.catalog["RA_ICRS"], self.catalog["DEC_ICRS"], self.ref
        sky = SkyCoord(np.r_[ra + 0.5 / 3600, ra], np.r_[dec, dec], unit="deg")
        mag = np.r_[ref.mag, np.full(self.N, 16.0)]
        self.ref = replace(ref, sky=sky, mag=mag, err=np.r_[ref.err, ref.err])
        right = self.plot("neighbors")[1]
        y = right.collections[1].get_offsets()[:, 1]  # of the calibration stars
        np.testing.assert_allclose(y, np.full(self.N, 0.03))

    def test_neighbors_without_coverage(self):
        """One pixel of weight 0 in its box, 25 px away: the star is not used."""
        x, y = (int(self.fitted[c][0]) for c in ("X_TILE", "Y_TILE"))
        edges = np.arange(0, 15.5, 0.5)
        area = np.pi * np.diff(edges**2)
        rings = mock.Mock(return_value=(3 * area, area, edges))
        with mock.patch.object(psfqc, "_ring_density", rings):
            before = self.plot("neighbors")[0]
            with fits.open(self.path("T.weight.fits"), mode="update") as hdus:
                hdus[0].data[y - 25, x - 25] = 0
            after = self.plot("neighbors")[0]
        self.assertEqual(self.texts([before]), ["100 bright stars"])
        self.assertEqual(self.texts([after]), ["99 bright stars"])
        np.testing.assert_allclose(after.lines[0].get_ydata(), 1)

    def test_morphology(self):
        """Extended rows are shown, those in halos or without a measurement are not."""
        self.catalog["SPREAD_MODEL"][:30], self.catalog["QFLG"][:30] = 0.0201, "E"
        self.catalog["QFLG"][[40, 50]], self.catalog["SX_MAGTOT"][[40, 50]] = "H", 9.0
        self.catalog["MAGERR"][10:13] = 0.3  # E rows of grade D
        self.catalog["SPREAD_MODEL"][60], self.catalog["QFLG"][60] = 0.0201, "X"
        left, right, *_ = self.plot("morphology")
        self.assertEqual(np.nansum(left.collections[0].get_array()), 94)
        y = right.lines[0].get_ydata()  # of the stars
        self.assertEqual(np.isfinite(y).sum(), 2)
        np.testing.assert_allclose(y[np.isfinite(y)], 0.1, atol=1e-6)

    def test_astrometry(self):
        self.catalog["SX_MATCH"][:10] = 0
        top, low, right = self.plot("astrometry")
        sigma = 1.4826 * np.median(
            np.abs(self.offsets - np.median(self.offsets, axis=1)[:, None]), axis=1
        )
        # bins 12-12.5 to 14-14.5, some with too few stars: compare with the sample
        for k in range(2):
            y = top.lines[k].get_ydata()
            self.assertEqual(len(y), 5)
            self.assertAlmostEqual(np.nanmean(y), (-2, 3)[k], delta=1.5 * (k + 1))
            y = right.lines[k].get_ydata()
            self.assertAlmostEqual(
                np.nanmean(y), sigma[k] / (5, 10)[k], delta=0.3, msg=str(y)
            )
        self.assertEqual(self.texts([top, low, right]), ["100 stars"])

    def test_astrometry_without_sextractor_sources(self):
        self.catalog["SX_MATCH"], self.fitted["SX_ROW"] = 0, -1
        none = psfqc.read_sources(self.path("T.sources.fits"))[:0]
        with mock.patch.object(psfqc, "read_sources", return_value=none):
            axes = self.plot("astrometry")
        self.assertEqual(self.texts(axes), ["too few sources (0)", "100 stars"])

    def test_astrometry_epoch(self):
        """The error of the proper motion counts from the epoch of the Gaia errors."""
        errors_pm = self.gaia[2]
        before = [line.get_ydata() for line in self.plot("astrometry")[2].lines[:2]]
        self.catalog["MJD"] = 57754.0 + 10 * 365.25
        errors_pm[:] = [[0.5], [1.0]]
        after = [line.get_ydata() for line in self.plot("astrometry")[2].lines[:2]]
        for old, new, error in zip(before, after, (5, 10)):
            ratio = error / np.hypot(error, error)  # 10 years of 0.5 and 1 mas / yr
            np.testing.assert_allclose(new, old * ratio, rtol=1e-3)

    def test_read_gaia(self):
        columns = {"ra_error": [[[1e-8, 2e-8]]], "dec_error": [[[3e-8, 4e-8]]]}
        columns |= {"pmra_error": [[[0.1, 0.2]]], "pmdec_error": [[[0.3, 0.4]]]}
        master = SimpleNamespace(
            paths_full=["M.tab"], skycoord=[["stars"]], get_columns=columns.__getitem__
        )
        stars, errors, errors_pm = psfqc.read_gaia(master)
        self.assertEqual(stars, "stars")
        np.testing.assert_allclose(errors, [[0.036, 0.072], [0.108, 0.144]])
        np.testing.assert_allclose(errors_pm, [[0.1, 0.2], [0.3, 0.4]])
        del columns["dec_error"]
        with self.assertRaisesRegex(PipelineError, "M.tab"):
            psfqc.read_gaia(master)
        master.paths_full = []
        master.setup = SimpleNamespace(folders={"master_object": "/run/master/"})
        message = "No master astrometry .* /run/master/"
        with self.assertRaisesRegex(PipelineFileNotFoundError, message):
            psfqc.read_gaia(master)

    def test_quality(self):
        self.catalog["SX_MATCH"][::2] = 0
        self.catalog["FRACFLUX"][::2] = 0.3
        # all in one bin: 20 rows of each kind are needed for its medians
        self.catalog["MAG"] = 12.6
        left, right, *_ = self.plot("quality")
        for line, value in (
            (left.lines[0], 2),
            (right.lines[0], 0.95),
            (right.lines[1], 0.3),
        ):
            y = line.get_ydata()
            np.testing.assert_allclose(y[np.isfinite(y)], value, atol=1e-6)
            self.assertEqual(np.isfinite(y).sum(), 1)
        self.assertLess(left.get_xlim()[0], 11.1)

    def test_short_texts(self):
        """No titles, and neither SX nor GOOD in any text of a figure."""
        names = ("residuals", "phot2d", "detections", "neighbors", "morphology")
        for name in (*names, "astrometry", "quality"):
            figure = self.plot(name)[0].figure
            for part in figure.findobj(Text):
                self.assertNotRegex(part.get_text(), r"\bSX\b|GOOD|\brows\b")
            self.assertEqual(figure.get_suptitle() + figure.get_supxlabel(), "")
            self.assertEqual({ax.get_title() for ax in figure.axes}, {""})
            above = [
                t for ax in figure.axes for t in ax.texts if t.get_position()[1] > 1
            ]
            for part in above:
                self.assertRegex(part.get_text(), r"^\d+ stars, scatter \d+ mmag$")

    def test_too_few(self):
        names = ("residuals", "phot2d", "detections", "neighbors", "morphology")
        names += ("astrometry", "quality")
        for n in (5, 0):
            self.catalog, self.fitted = self.catalog[:n], self.fitted[:n]
            self.share, self.calibrators = self.share[:n], self.calibrators[:n]
            for name in names:
                with self.subTest(name=name, n=n):
                    axes = self.plot(name)
                    k = 4 if name == "residuals" and n == 5 else n
                    self.assertIn(f"too few sources ({k})", self.texts(axes))

    def test_flags_of_a_catalog_read_from_a_file(self):
        flags = [*"ABCDEHX"]
        QTable({"QFLG": flags}).write(self.path("flags.fits"))
        read = QTable.read(self.path("flags.fits"))
        for catalog in (QTable({"QFLG": flags}), read):
            self.assertEqual(psfqc._clean(catalog).tolist(), [True] * 3 + [False] * 4)
            self.assertEqual(psfqc._usable(catalog).tolist(), [True] * 6 + [False])
        two = QTable({"QFLG": ["AX", "X"]})  # not cut to its first letter
        self.assertEqual(psfqc._has_flag(two, "A").tolist(), [False, False])

    def test_nothing_in_the_axes(self):
        """Enough rows, but none in the range of the density."""
        self.catalog["SPREAD_MODEL"] = 5.0
        self.catalog["RCHI2"] = self.catalog["FRACFLUX"] = 1e6
        self.assertIn("too few sources (0)", self.texts(self.plot("morphology")[:1]))
        notes = self.texts(self.plot("quality"))
        self.assertEqual(notes.count("too few sources (0)"), 2)

    def test_too_few_per_bin(self):
        """Enough rows, but less than 20 in each bin."""
        self.catalog["MAG"] = np.linspace(8, 18, self.N)
        self.catalog["SPREAD_MODEL"] = np.linspace(-0.019, 0.019, self.N)
        axes = self.plot("astrometry")
        notes = self.texts(axes)
        self.assertEqual(notes.count("too few sources (100)"), 3, notes)
        right = self.plot("morphology")[1:2]
        self.assertEqual(self.texts(right), ["too few sources (100)"])

    def test_named_errors(self):
        os.remove(self.path("T.weight.fits"))
        for name in ("residuals", "neighbors"):
            with self.assertRaisesRegex(PipelineError, "T.weight.fits"):
                self.plot(name)


if __name__ == "__main__":
    unittest.main()

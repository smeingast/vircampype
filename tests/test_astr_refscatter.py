"""Astrometric residual scatter QC against Gaia (gaia_refscatter and its plot)."""

import io
import os
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time

from vircampype.fits.tables.sextractor import plot_sources_refscatter
from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.plottools import draw_astr_refscatter
from vircampype.tools.wcstools import gaia_refscatter, median_sigma_mad

EPOCH = Time(2017.0, format="jyear")
MAS = 1 / 3.6e6  # deg


def _gaia(ra, dec, pmra=0.0, pmdec=0.0):
    ra, dec = np.atleast_1d(ra).astype(float), np.atleast_1d(dec).astype(float)
    return SkyCoord(
        ra=ra * u.deg,
        dec=dec * u.deg,
        pm_ra_cosdec=np.broadcast_to(pmra, ra.shape) * u.mas / u.yr,
        pm_dec=np.broadcast_to(pmdec, ra.shape) * u.mas / u.yr,
        obstime=EPOCH,
        frame="icrs",
    )


def _run(ra, dec, gaia, mjd=None, cflg=None, magerr=None):
    n = len(ra)
    return gaia_refscatter(
        ra=ra,
        dec=dec,
        mjd=np.full(n, EPOCH.mjd) if mjd is None else mjd,
        cflg=np.zeros(n, dtype=bool) if cflg is None else cflg,
        magerr=np.full(n, 0.01) if magerr is None else magerr,
        reference=gaia,
    )


class TestGaiaRefscatter(unittest.TestCase):
    def test_identical_coordinates(self):
        ra, dec = 10 + np.arange(5) * 0.01, np.full(5, -30.0)
        res = _run(ra, dec, _gaia(ra, dec))
        np.testing.assert_array_equal(res["rows"], np.arange(5))
        np.testing.assert_allclose(res["dx"], 0, atol=1e-6)
        np.testing.assert_allclose(res["dy"], 0, atol=1e-6)

    def test_signs_mas_and_cos_dec(self):
        # +100 mas in RA coordinate at Dec 60 is +50 mas on the sky; Dec -40 mas
        ra, dec = np.array([10.0, 10.01]), np.array([60.0, 60.01])
        res = _run(ra + 100 * MAS, dec - 40 * MAS, _gaia(ra, dec))
        np.testing.assert_allclose(res["dx"], 50, atol=0.05)
        np.testing.assert_allclose(res["dy"], -40, atol=0.01)

    def test_ra_wrap(self):
        # Gaia 10 mas west of RA 0, the source 10 mas east of it
        res = _run([10 * MAS], [0.0], _gaia([360 - 10 * MAS], [0.0]))
        np.testing.assert_allclose(res["dx"], 20, atol=0.01)

    def test_proper_motion_per_source_epoch(self):
        # Two stars moving 100 mas/yr east, observed 1 and 3 yr after the reference
        # epoch: compared with Gaia at their own epochs, both offsets vanish
        ra, dec = np.array([10.0, 10.01]), np.array([-30.0, -30.0])
        dt = np.array([1.0, 3.0])
        cos = np.cos(np.radians(dec))
        mjd = EPOCH.mjd + dt * 365.25
        res = _run(ra + 100 * dt * MAS / cos, dec, _gaia(ra, dec, pmra=100.0), mjd=mjd)
        self.assertEqual(len(res["dx"]), 2)
        np.testing.assert_allclose(res["dx"], 0, atol=0.5)
        np.testing.assert_allclose(res["dy"], 0, atol=0.5)

    def test_reference_without_proper_motion_excluded(self):
        gaia = _gaia([10.0, 10.01], [-30.0, -30.0], pmra=np.array([np.nan, 0.0]))
        res = _run([10.0, 10.01], [-30.0, -30.0], gaia)
        np.testing.assert_array_equal(res["rows"], [1])
        empty = _run([10.0], [-30.0], gaia[:1])
        self.assertEqual(len(empty["dx"]), 0)
        self.assertEqual(empty["stats"]["all"][0], 0)
        self.assertTrue(np.isnan(empty["stats"]["all"][1]))

    def test_one_to_one_and_match_radius(self):
        # Gaia star 0: two sources 0.2" and 0.1" away (the closer wins);
        # Gaia stars 1, 2: sources 0.49" (kept) and 0.51" (rejected) away
        gaia = _gaia([10.0, 10.01, 10.02], [-30.0, -30.0, -30.0])
        dec = np.array([-30.0, -30.0, -30.0, -30.0])
        ddec = np.array([200.0, -100.0, 490.0, 510.0]) * MAS
        res = _run([10.0, 10.0, 10.01, 10.02], dec + ddec, gaia)
        np.testing.assert_array_equal(res["rows"], [1, 2])
        np.testing.assert_allclose(res["dy"], [-100, 490], atol=0.01)

    def test_unusable_sources_excluded(self):
        n = 6
        ra, dec = 10 + np.arange(n) * 0.01, np.full(n, -30.0)
        ra_in = np.ma.array(ra.copy(), mask=[0, 0, 0, 0, 0, 1])
        ra_in[1] = np.nan
        mjd = np.full(n, EPOCH.mjd)
        mjd[2], mjd[3] = np.nan, 0.0
        cflg = np.array([False, False, False, False, True, False])
        res = _run(ra_in, dec, _gaia(ra, dec), mjd=mjd, cflg=cflg)
        np.testing.assert_array_equal(res["rows"], [0])

    def test_high_snr_membership(self):
        magerr = np.array([0.0217, 0.021714, 0.03, 0.0, np.nan])
        ra, dec = 10 + np.arange(5) * 0.01, np.full(5, -30.0)
        res = _run(ra, dec, _gaia(ra, dec), magerr=magerr)
        np.testing.assert_array_equal(res["hisnr"], [True, False, False, False, False])
        self.assertEqual(res["stats"]["hisnr"][0], 1)

    def test_median_sigma_mad(self):
        med, sig = median_sigma_mad(np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 1000.0]))
        self.assertAlmostEqual(med, 0.5)
        self.assertAlmostEqual(sig, 1.4826 * 1.5)
        self.assertTrue(np.all(np.isnan(median_sigma_mad(np.array([])))))


class TestRefscatterPlot(unittest.TestCase):
    def _result(self, n=500, n_hisnr=100, seed=1):
        rng = np.random.default_rng(seed)
        dx, dy = rng.normal(1, 10, n), rng.normal(-1, 12, n)
        dx[0] = 300.0  # inside the match radius, outside the frame
        hisnr = np.arange(n) < n_hisnr
        stats = {}
        for key, sel in (("all", np.ones(n, dtype=bool)), ("hisnr", hisnr)):
            mx, sx = median_sigma_mad(dx[sel])
            my, sy = median_sigma_mad(dy[sel])
            stats[key] = (int(sel.sum()), mx, my, sx, sy)
        return dict(rows=np.arange(n), dx=dx, dy=dy, hisnr=hisnr, stats=stats)

    def test_auto_range(self):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        res = self._result()
        draw_astr_refscatter(ax, res)
        lo, hi = ax.get_xlim()
        r95 = np.percentile(np.maximum(np.abs(res["dx"]), np.abs(res["dy"])), 95)
        self.assertEqual(lo, -hi)
        self.assertEqual(hi % 5, 0)
        self.assertTrue(r95 <= hi < r95 + 5)

    def test_render(self):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        rows = draw_astr_refscatter(ax, self._result(), half_range=100)
        self.assertEqual(ax.get_xlim(), (-100, 100))
        self.assertEqual(ax.get_ylim(), (-100, 100))
        self.assertTrue(ax.collections[0].get_rasterized())
        self.assertEqual(len(ax.collections[0].get_offsets()), 499)
        self.assertEqual(len(ax.lines), 2 + 4)  # zero lines, grey and red marginals
        self.assertTrue(rows[1].startswith("All") and "500" in rows[1])
        self.assertTrue(rows[2].startswith("High S/N"))
        self.assertIn("Outside frame: 1 (0.2%)", rows)
        fig.savefig(io.BytesIO(), format="pdf")

    def test_render_few_high_snr(self):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        rows = draw_astr_refscatter(ax, self._result(n=20, n_hisnr=9))
        self.assertEqual(len(ax.lines), 2 + 2)  # no red marginals
        self.assertFalse(any(r.startswith("High S/N") for r in rows))

    def test_file_pools_tables_and_skips_sparse(self):
        ra = 10 + np.arange(30) * 0.001
        dec = np.full(30, -30.0)

        def _hdu(sel):
            t = Table(
                dict(
                    RA_ICRS=ra[sel] + 5 * MAS,
                    DEC_ICRS=dec[sel],
                    MJD=np.full(sel.sum(), EPOCH.mjd),
                    CFLG=np.zeros(sel.sum(), dtype=bool),
                    MAGERR=np.full(sel.sum(), 0.01),
                )
            )
            return fits.BinTableHDU(t)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.sources.fits")
            first = np.arange(30) < 12
            fits.HDUList([fits.PrimaryHDU(), _hdu(first), _hdu(~first)]).writeto(path)
            out = os.path.join(tmp, "x.pdf")
            res = plot_sources_refscatter(path, _gaia(ra, dec), out)
            self.assertEqual(res["stats"]["all"][0], 30)
            self.assertTrue(os.path.exists(out))

            # Fewer than 10 matches: no plot
            out2 = os.path.join(tmp, "y.pdf")
            self.assertIsNone(plot_sources_refscatter(path, _gaia(ra, dec)[:9], out2))
            self.assertFalse(os.path.exists(out2))

            # Missing column
            fits.HDUList(
                [fits.PrimaryHDU(), fits.BinTableHDU(Table(dict(MJD=[1.0])))]
            ).writeto(path, overwrite=True)
            with self.assertRaises(PipelineValueError):
                plot_sources_refscatter(path, _gaia(ra, dec), out)


if __name__ == "__main__":
    unittest.main()

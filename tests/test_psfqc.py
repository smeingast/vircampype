"""QC plots of the PSF photometry (tools/psfqc.py)."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import QTable, Table

from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools import psfqc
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
        self.ref = Reference(
            (12.0, 14.5),
            SkyCoord(ra, np.full(n, -37.0), unit="deg"),
            mag,
            np.full(n, 0.02),
        )
        self.sources = Table({"ID": [f"S{k:02d}" for k in range(n)], "MAG": mag})
        self.sources["CLS"], self.sources["CFLG"] = 0.9, False
        self.sources["CLS"][3], self.sources["CFLG"][4] = 0.1, True
        self.catalog = QTable({"RA_ICRS": ra[::-1], "DEC_ICRS": np.full(n, -37.0)})
        self.catalog["MAG"] = (mag[::-1] + 0.25).astype("f4")
        self.catalog["VALID"], self.catalog["ORIGIN"] = True, 0
        self.catalog["SX_MATCH"] = 1
        self.catalog["SX_ID"] = self.sources["ID"][::-1]
        self.catalog["VALID"][0] = False  # S59
        self.catalog["ORIGIN"][1], self.catalog["SX_MATCH"][1] = 1, 3  # S58
        self.catalog["SX_ID"][2], self.catalog["SX_MATCH"][2] = "", 0  # S57

    def compare(self, name="compare.pdf"):
        self.sources.write(self.path("T.sources.fits"), overwrite=True)
        psfqc.plot_compare(
            self.path(name),
            self.catalog,
            self.path("T.sources.fits"),
            self.ref,
            self.inputs,
            self.path("images.fits"),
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
        with self.assertRaisesRegex(PipelineValueError, "T.sources.fits: without"):
            self.compare()

    def test_empty_source_list(self):
        self.sources = self.sources[:0]
        with self.assertRaisesRegex(PipelineValueError, "T.sources.fits: no sources"):
            self.compare()


if __name__ == "__main__":
    unittest.main()

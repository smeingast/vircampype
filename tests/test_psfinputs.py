"""Inputs of the tile PSF photometry (tools/psfinputs.py)."""

import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools.psfinputs import (
    ClipLog,
    PsfInputs,
    psf_inputs,
    read_band,
    replacing,
)
from vircampype.tools.satmap import saturation_map_path

WCS = {
    "CTYPE1": "RA---TAN",
    "CTYPE2": "DEC--TAN",
    "CRVAL1": 280.0,
    "CRVAL2": -37.0,
    "CD1_1": -1e-4,
    "CD1_2": 0.0,
    "CD2_1": 0.0,
    "CD2_2": 1e-4,
}


def _header(crpix1, crpix2, **cards):
    h = fits.Header(WCS)
    h["CRPIX1"], h["CRPIX2"] = crpix1, crpix2
    for k, v in cards.items():
        h[k] = v
    return h


class TestReplacing(unittest.TestCase):
    def test_two_runs_at_once(self):
        """Each has its own temporary file; the last one done stays."""
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = os.path.join(folder, "a.fits")
        with replacing(path) as one:
            with open(one, "w") as f:
                f.write("one")
            with replacing(path) as two:
                self.assertNotEqual(one, two)
                self.assertEqual(os.path.splitext(two)[1], ".fits")
                with open(two, "w") as f:
                    f.write("two")
            with open(one) as f:
                self.assertEqual(f.read(), "one")
        with open(path) as f:
            self.assertEqual(f.read(), "one")
        with self.assertRaises(ZeroDivisionError), replacing(path) as tmp:
            with open(tmp, "w") as f:
                f.write("half")
            raise ZeroDivisionError
        self.assertEqual(os.listdir(folder), ["a.fits"])


class TestClipLog(unittest.TestCase):
    def test_reject_in_a_part_of_a_detector(self):
        """The part begins at column 10 and row 20 of the tile. Pixels next to it must not
        come back at its other side."""
        x, y = (11, 15, 10, 16, 12, 12), (21, 23, 22, 22, 20, 24)  # 1-based
        pixels = np.array(list(zip(x, y)), [("x", "i4"), ("y", "i4")])
        s = SimpleNamespace(exposure=2, detector=7)
        weight = np.ones((3, 5))
        ClipLog("log", {(2, 7): pixels}).reject(weight, s, 10, 20)
        self.assertEqual(np.argwhere(weight == 0).tolist(), [[0, 0], [2, 4]])


class TestPsfInputs(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.d = self._tmp.name
        self.tile = os.path.join(self.d, "T.fits")
        h = _header(50.5, 40.5, FILTER="J", SATURATE=3000.0, GAIN=200.0)
        for suffix, dtype in ((".fits", "f4"), (".weight.fits", "f4")):
            fits.PrimaryHDU(np.zeros((80, 100), dtype), header=h).writeto(
                self.tile.replace(".fits", suffix)
            )
        fits.PrimaryHDU(np.zeros((80, 100), "u1"), header=h).writeto(
            self.tile.replace(".fits", ".satmap.fits")
        )
        self._catalog(("NUMBER", "XWIN_IMAGE", "YWIN_IMAGE", "IMAFLAGS_ISO"))
        self.exposure = self._exposure(1, [(50.5, 40.5), (10.5, 20.5)])

    def _catalog(self, names):
        cols = [fits.Column(name=n, format="E", array=np.arange(3.0)) for n in names]
        path = self.tile.replace(".fits", ".full.fits.tab")
        fits.HDUList(
            [fits.PrimaryHDU(), fits.BinTableHDU(), fits.BinTableHDU.from_columns(cols)]
        ).writeto(path, overwrite=True)

    def _exposure(self, offset, crpixes, band="J", suffixes=None):
        path = os.path.join(self.d, f"T_{offset:02d}.resamp.fits")
        suffixes = suffixes or (".fits", ".weight.fits", ".satmap.fits")
        for suffix in suffixes:
            hdus = [fits.PrimaryHDU(header=fits.Header({"FILTER": band}))]
            for cx, cy in crpixes:
                h = _header(cx, cy, SATURATE=5000.0, GAIN=40.0)
                hdus.append(fits.ImageHDU(np.zeros((20, 30), "f4"), header=h))
            fits.HDUList(hdus).writeto(path.replace(".fits", suffix), overwrite=True)
        return path

    def inputs(self, *paths: str) -> PsfInputs:
        return psf_inputs(self.tile, paths, [saturation_map_path(p) for p in paths])

    def test_inputs(self):
        inp = self.inputs(self.exposure)
        self.assertEqual((inp.band, inp.shape, inp.n_sources), ("J", (80, 100), 3))
        self.assertEqual((inp.saturate, inp.gain), (3000.0, 200.0))
        self.assertEqual(len(inp.detectors), 2)
        s = inp.detectors[1]
        self.assertEqual((s.exposure, s.detector, s.hdu), (1, 2, 2))
        self.assertEqual((s.x0, s.y0, s.shape), (40, 20, (20, 30)))
        self.assertEqual((s.saturate, s.gain), (5000.0, 40.0))
        self.assertTrue(s.path_satmap.endswith("T_01.resamp.satmap.fits"))

    def fails(self, message, error=PipelineValueError):
        with self.assertRaisesRegex(error, message):
            self.inputs(self.exposure)

    def test_missing_file_is_named(self):
        os.remove(self.exposure.replace(".fits", ".weight.fits"))
        self.fails("T_01.resamp.weight.fits", PipelineFileNotFoundError)
        os.remove(self.tile.replace(".fits", ".satmap.fits"))
        self.fails("T.satmap.fits", PipelineFileNotFoundError)

    def test_missing_extension_is_named(self):
        with fits.open(self.tile.replace(".fits", ".full.fits.tab")) as hdul:
            path = hdul.filename()
            first = fits.HDUList([h.copy() for h in hdul[:2]])
        first.writeto(path, overwrite=True)
        self.fails("T.full.fits.tab: ")

    def test_no_detectors_is_named(self):
        for suffix in (".satmap.fits", ".weight.fits", ".fits"):
            path = self.exposure.replace(".fits", suffix)
            fits.PrimaryHDU(header=fits.Header({"FILTER": "J"})).writeto(
                path, overwrite=True
            )
            with self.subTest(suffix):
                self.fails(f"^{os.path.basename(path)}: no detector")

    def test_missing_card_is_named(self):
        maps = self.exposure.replace(".fits", ".satmap.fits")
        with fits.open(maps, mode="update") as hdul:
            hdul[2] = fits.ImageHDU()  # NAXIS = 0, no NAXIS1 and NAXIS2
        self.fails(r"T_01.resamp.fits satmap\[2\]: .*NAXIS2")
        with fits.open(self.exposure, mode="update") as hdul:
            hdul[2].data = None
        self.fails(r"T_01.resamp.fits\[2\]: .*NAXIS2")
        fits.PrimaryHDU(header=fits.Header({"FILTER": "J"})).writeto(
            self.tile, overwrite=True
        )
        self.fails("T.fits: .*NAXIS2")

    def test_unreadable_file_is_named(self):
        tile, exposure = (p.removesuffix(".fits") for p in (self.tile, self.exposure))
        # damaged in the reverse order of reading: the newest one is found first
        for path in (
            f"{exposure}.satmap.fits",
            f"{exposure}.weight.fits",
            f"{exposure}.fits",
            f"{tile}.full.fits.tab",
            f"{tile}.satmap.fits",
            f"{tile}.weight.fits",
            f"{tile}.fits",
        ):
            with open(path, "r+b") as f:
                f.truncate(1000)
            with self.subTest(path):
                self.fails(f"{path}: ")

    def test_fail_loud(self):
        self._catalog(("NUMBER", "XWIN_IMAGE", "YWIN_IMAGE"))
        with self.assertRaisesRegex(PipelineValueError, "IMAFLAGS_ISO"):
            self.inputs(self.exposure)
        self._catalog(("NUMBER", "XWIN_IMAGE", "YWIN_IMAGE", "IMAFLAGS_ISO"))
        with self.assertRaisesRegex(PipelineValueError, "band"):
            self.inputs(self._exposure(2, [(1.5, 1.5)], band="H"))
        with self.assertRaisesRegex(PipelineValueError, "T_03"):  # non-integer offset
            self.inputs(self._exposure(3, [(1.25, 1.5)]))
        with self.assertRaisesRegex(PipelineValueError, "given twice"):
            self.inputs(self.exposure, self.exposure)
        exposure = self._exposure(4, [(1.5, 1.5)], suffixes=(".fits", ".weight.fits"))
        with self.assertRaises(PipelineFileNotFoundError):  # no exposure satmap
            self.inputs(exposure)
        with self.assertRaisesRegex(PipelineValueError, "no exposures"):
            self.inputs()

    def test_grids_and_cards(self):
        weight = self.tile.replace(".fits", ".weight.fits")
        fits.PrimaryHDU(np.zeros((80, 99), "f4"), header=_header(50.5, 40.5)).writeto(
            weight, overwrite=True
        )
        with self.assertRaisesRegex(PipelineValueError, "T.fits weight"):
            self.inputs(self.exposure)
        fits.PrimaryHDU(np.zeros((80, 100), "f4"), header=_header(51.5, 40.5)).writeto(
            weight, overwrite=True
        )
        with self.assertRaisesRegex(PipelineValueError, "T.fits weight"):
            self.inputs(self.exposure)
        fits.PrimaryHDU(np.zeros((80, 100), "f4"), header=_header(50.5, 40.5)).writeto(
            weight, overwrite=True
        )
        satmap = self.exposure.replace(".fits", ".satmap.fits")
        with fits.open(satmap, mode="update") as hdul:
            del hdul[2]
        with self.assertRaisesRegex(PipelineValueError, "satmap has another layout"):
            self.inputs(self.exposure)
        exposure = self._exposure(5, [(1.5, 1.5)])
        with fits.open(exposure, mode="update") as hdul:
            hdul[1].header["SATURATE"] = 0.0
        with self.assertRaisesRegex(
            PipelineValueError, r"T_05.resamp.fits\[1\]: SATURATE"
        ):
            self.inputs(exposure)
        with fits.open(exposure, mode="update") as hdul:
            hdul[1].header["SATURATE"] = 5000.0
        maps = [os.path.join(self.d, f"map_{k}.fits") for k in (1, 2)]
        for old, new in zip((exposure, self.exposure), maps):
            os.rename(old.replace(".fits", ".satmap.fits"), new)
        with self.assertRaises(PipelineFileNotFoundError):
            self.inputs(exposure, self.exposure)
        with self.assertRaisesRegex(PipelineValueError, "1 saturation maps for 2 exp"):
            psf_inputs(self.tile, [exposure, self.exposure], maps[:1])

    def test_read_band(self):
        self.assertEqual(read_band(fits.Header({"FILTER": "Ks"}), "x"), "Ks")
        h = fits.Header({"FILTER": "Ks"})
        h["HIERARCH ESO INS FILT1 NAME"] = "Ks"
        self.assertEqual(read_band(h, "x"), "Ks")
        for bad in ({"FILTER": "Y"}, {"FILTER": "K"}, {}):
            with self.assertRaises(PipelineValueError):
                read_band(fits.Header(bad), "x")
        h = fits.Header({"FILTER": "J"})
        h["HIERARCH ESO INS FILT1 NAME"] = "H"
        with self.assertRaises(PipelineValueError):
            read_band(h, "x")


if __name__ == "__main__":
    unittest.main()

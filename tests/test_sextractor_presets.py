"""SExtractor run settings: class_star and completeness derive their detection from
the 'full' preset, 'full' runs use each image's measured FWHM as SEEING_FWHM, and
memory overflows in 'full' catalogs are reported."""

import os
import re
import sys
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

import numpy as np
from astropy.io import fits
from astropy.table import Table

from tests.test_cube import make_test_setup
from tests.test_sdpcheck import make_products
from vircampype.fits.images.sky import Tile
from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools.astromatic import AstromaticSetup, SextractorSetup
from vircampype.tools.completeness import completeness_sextractor_config
from vircampype.tools.productmeta import set_cards
from vircampype.tools.systemtools import read_yml
from vircampype.tools.tabletools import count_overflow_flags

# Settings every run derived from 'full' must share with it
_DETECTION_KEYS = [
    "DETECT_TYPE",
    "DETECT_MINAREA",
    "DETECT_MAXAREA",
    "THRESH_TYPE",
    "DETECT_THRESH",
    "ANALYSIS_THRESH",
    "FILTER",
    "DEBLEND_NTHRESH",
    "DEBLEND_MINCONT",
    "CLEAN",
    "CLEAN_PARAM",
    "MASK_TYPE",
    "BACK_TYPE",
    "MEMORY_OBJSTACK",
    "MEMORY_PIXSTACK",
    "MEMORY_BUFSIZE",
]


# Effective detection/memory settings of the completeness runs before 3.3 (the old
# completeness.yml on top of default.config); only DETECT_MAXAREA changed on purpose
_COMPLETENESS_LEGACY = {
    "DETECT_TYPE": "CCD",
    "DETECT_MINAREA": "3",
    "DETECT_MAXAREA": "500000",  # was 10000
    "THRESH_TYPE": "RELATIVE",
    "DETECT_THRESH": "1.5",
    "ANALYSIS_THRESH": "1.5",
    "FILTER": "Y",
    "DEBLEND_NTHRESH": "32",
    "DEBLEND_MINCONT": "0.0001",
    "CLEAN": "Y",
    "CLEAN_PARAM": "1.0",
    "MASK_TYPE": "CORRECT",
    "RESCALE_WEIGHTS": "Y",
    "WEIGHT_GAIN": "Y",
    "BACK_TYPE": "AUTO",
    "BACK_VALUE": "0.0",
    "BACK_FILTTHRESH": "0.0",
    "MEMORY_OBJSTACK": "20000",
    "MEMORY_PIXSTACK": "2000000",
    "MEMORY_BUFSIZE": "2048",
}


def _default_config(path: str) -> dict[str, str]:
    """Settings of a SExtractor default.config file."""
    settings = {}
    with open(path) as f:
        for line in f:
            parts = line.split("#")[0].split(None, 1)
            if parts:
                settings[parts[0]] = parts[1].replace(" ", "") if len(parts) > 1 else ""
    return settings


def _options(cmd: str) -> dict[str, list[str]]:
    """All '-KEY value' pairs of a SExtractor command (a key may repeat)."""
    tokens = cmd.split()
    opts = {}
    for i, tok in enumerate(tokens[:-1]):
        if re.fullmatch(r"-[A-Z_]+", tok):
            opts.setdefault(tok[1:], []).append(tokens[i + 1])
    return opts


def _write_ldac(path: str, table: Table) -> None:
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.BinTableHDU(name="LDAC_IMHEAD"),
            fits.BinTableHDU(table, name="LDAC_OBJECTS"),
        ]
    ).writeto(path, overwrite=True)


def _fwhm_table(fwhm: list[float], flags: list[int]) -> Table:
    n = len(fwhm)
    t = Table()
    t["XWIN_IMAGE"] = np.full(n, 100.0)
    t["YWIN_IMAGE"] = np.full(n, 100.0)
    t["SNR_WIN"] = np.full(n, 100.0)
    t["FLUX_RADIUS"] = np.full(n, 1.5)
    t["FWHM_IMAGE"] = np.array(fwhm)
    t["ELLIPTICITY"] = np.full(n, 0.05)
    t["ISOAREA_IMAGE"] = np.full(n, 20)
    t["FLAGS"] = np.array(flags, dtype=np.int16)
    return t


class TestSextractorPresets(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.setup = make_test_setup(self._tmp.name)
        make_products(folder=self.setup.folders["tile"], name=self.setup.name)
        self.tile = Tile(setup=self.setup, file_paths=self.setup.path_coadd)
        patcher = patch.object(
            AstromaticSetup,
            "bin",
            new_callable=PropertyMock,
            return_value=sys.executable,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sxs = SextractorSetup(setup=self.setup)
        self.full = {
            k: str(v).replace(" ", "")
            for k, v in read_yml(self.sxs.path_yml(preset="full")).items()
        }
        self.path_map = self.setup.path_coadd.removesuffix(".fits") + ".satmap.fits"
        self.path_fwhm = self.tile.paths_source_tables(preset="fwhm")[0]
        set_cards(self.setup.path_coadd, [("GAINREF", 50.0, "Gain at R")])

    def _full_cmd(self) -> str:
        return self.tile.sextractor(preset="full", return_cmds=True, silent=True)[0]

    def _write_inputs(self):
        fits.PrimaryHDU(np.zeros((8, 8), np.uint8)).writeto(self.path_map)
        # The FLAGS=1 source (FWHM 7.9 px) is cleaned out: median of 3, 4, 5 px
        _write_ldac(self.path_fwhm, _fwhm_table([3.0, 4.0, 5.0, 7.9], [0, 0, 0, 1]))

    # ---- class_star and completeness follow 'full' ----------------------- #
    def test_no_separate_detection_presets(self):
        for preset in ("class_star", "completeness"):
            self.assertFalse(os.path.exists(self.sxs.path_yml(preset=preset)))

    def test_class_star_uses_full_settings(self):
        # Single-image settings (the dual-image tail is the same for both presets,
        # see test_dual_detection.py)
        self.tile.dual_detection = False
        cmd = self.tile.sextractor(preset="class_star", return_cmds=True, silent=True)[
            0
        ]
        opts = _options(cmd)
        for key in _DETECTION_KEYS:
            self.assertEqual(opts[key], [self.full[key]], key)
        self.assertEqual(opts["FILTER_NAME"], [self.sxs.default_filter])
        self.assertEqual(opts["BACK_SIZE"], [str(self.setup.sex_back_size)])
        self.assertEqual(opts["BACK_FILTERSIZE"], [str(self.setup.sex_back_filtersize)])
        self.assertEqual(
            opts["PARAMETERS_NAME"], [self.sxs.path_param(preset="class_star")]
        )
        # SEEING_FWHM is appended per file by build_class_star_library
        self.assertNotIn("SEEING_FWHM", opts)

    def test_completeness_uses_full_settings(self):
        opts = _options(completeness_sextractor_config(self.setup))
        for key in _DETECTION_KEYS:
            self.assertEqual(opts[key], [self.full[key]], key)
        self.assertEqual(opts["FILTER_NAME"], [self.sxs.default_filter])
        self.assertEqual(opts["BACK_SIZE"], [str(self.setup.sex_back_size)])
        self.assertEqual(opts["BACK_FILTERSIZE"], [str(self.setup.sex_back_filtersize)])
        self.assertEqual(
            opts["PARAMETERS_NAME"], [self.sxs.path_param(preset="completeness")]
        )
        self.assertEqual(opts["VERBOSE_TYPE"], ["QUIET"])
        for key in ("CATALOG_NAME", "WEIGHT_IMAGE", "WEIGHT_TYPE", "GAIN_KEY"):
            self.assertNotIn(key, opts)

    def test_completeness_keeps_legacy_settings(self):
        effective = _default_config(self.sxs.default_config)
        effective.update(
            {
                k: v[-1]
                for k, v in _options(completeness_sextractor_config(self.setup)).items()
            }
        )
        for key, value in _COMPLETENESS_LEGACY.items():
            self.assertEqual(effective[key], value, key)

    def test_full_overflow_settings(self):
        self.assertEqual(self.full["DETECT_MAXAREA"], "500000")
        self.assertEqual(self.full["MEMORY_PIXSTACK"], "2000000")
        self.assertEqual(self.full["MEMORY_OBJSTACK"], "20000")
        self.assertEqual(self.full["MEMORY_BUFSIZE"], "2048")

    # ---- SEEING_FWHM of 'full' runs --------------------------------------- #
    def test_full_seeing_from_fwhm_catalog(self):
        self._write_inputs()
        # The pixel scale comes from the image WCS (fixture: 1/3"), not the setup
        self.setup.coadd_pixel_scale = 0.5
        opts = _options(self._full_cmd())
        expected = f"{4.0 * 9.2592593e-05 * 3600:.3f}"
        self.assertEqual(opts["SEEING_FWHM"], [expected])

    def test_full_missing_fwhm_catalog_raises(self):
        fits.PrimaryHDU(np.zeros((8, 8), np.uint8)).writeto(self.path_map)
        with self.assertRaisesRegex(PipelineFileNotFoundError, self.path_fwhm):
            self._full_cmd()

    def test_full_no_clean_fwhm_sources_raises(self):
        fits.PrimaryHDU(np.zeros((8, 8), np.uint8)).writeto(self.path_map)
        _write_ldac(self.path_fwhm, _fwhm_table([3.0], [1]))
        with self.assertRaisesRegex(PipelineValueError, self.path_fwhm):
            self._full_cmd()

    # ---- Overflow diagnostics --------------------------------------------- #
    def test_count_overflow_flags(self):
        path = os.path.join(self._tmp.name, "cat.fits")
        t1 = Table({"FLAGS": np.array([0, 64, 64 | 128, 3], dtype=np.int16)})
        t2 = Table({"FLAGS": np.array([128, 2], dtype=np.int16)})
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.BinTableHDU(name="LDAC_IMHEAD"),
                fits.BinTableHDU(t1, name="LDAC_OBJECTS"),
                fits.BinTableHDU(name="LDAC_IMHEAD"),
                fits.BinTableHDU(t2, name="LDAC_OBJECTS"),
            ]
        ).writeto(path)
        self.assertEqual(count_overflow_flags(path), (2, 2))

    def _run_full(self, flags: list[int]):
        """Run the 'full' extraction with a stub writing a catalog with flags."""

        def fake_run(cmds, **kwargs):
            for cmd in cmds:
                path_cat = cmd.split("-CATALOG_NAME ")[1].split(" ")[0]
                _write_ldac(path_cat, Table({"FLAGS": np.array(flags, np.int16)}))

        self.setup.overwrite = True
        for path in (self.setup.path_coadd_det, self.setup.path_coadd_det_rms):
            open(path, "w").close()  # detection images (dual-image run)
        with (
            patch("vircampype.fits.images.sky.run_commands_shell_parallel", fake_run),
            patch("vircampype.fits.images.sky.copy_keywords"),
        ):
            self.tile.sextractor(preset="full", silent=True)
        path_full = self.tile.paths_source_tables(preset="full")[0]
        self.assertTrue(os.path.isfile(path_full))
        return path_full

    def test_full_run_warns_on_overflow(self):
        self._write_inputs()
        with self.assertLogs("vircampype.fits.images.sky", level="WARNING") as cm:
            path_full = self._run_full([0, 64, 128, 128])
        self.assertEqual(len(cm.output), 1)
        self.assertIn(path_full, cm.output[0])
        self.assertIn("1 sources with FLAGS & 64", cm.output[0])
        self.assertIn("2 with FLAGS & 128", cm.output[0])

    def test_full_run_silent_without_overflow(self):
        self._write_inputs()
        with self.assertNoLogs("vircampype.fits.images.sky", level="WARNING"):
            self._run_full([0, 2, 3])


class TestScampCatalogColumns(unittest.TestCase):
    def test_scamp_catalog_has_elongation(self):
        # SCAMP's ELLIPTICITY_MAX cut reads ELONGATION; without it the cut is silently off
        # No SExtractor binary needed (CI has none): only the param file is read
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                AstromaticSetup,
                "bin",
                new_callable=PropertyMock,
                return_value=sys.executable,
            ),
        ):
            sxs = SextractorSetup(setup=make_test_setup(tmp))
            with open(sxs.path_param(preset="scamp")) as f:
                columns = [line.split()[0] for line in f if line.strip()]
        self.assertIn("ELONGATION", columns)


if __name__ == "__main__":
    unittest.main()

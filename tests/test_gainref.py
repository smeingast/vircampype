"""Tile gain at SExtractor's reference weight: GAINREF = K * R, with K from the
pawprint gains per second, exposure map and weight, and R from the LDAC header; the
tile full and class_star runs read it with GAIN_KEY GAINREF."""

import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import numpy as np
from astropy.io import fits
from astropy.table import Table

from tests.test_cube import make_test_setup
from tests.test_sdpcheck import make_products
from tests.test_sextractor_presets import _fwhm_table, _write_ldac
from vircampype.fits.images.sky import SkyImagesResampled, Stacks, Tile
from vircampype.pipeline.errors import PipelineValueError
from vircampype.pipeline.main import Pipeline
from vircampype.tools.astromatic import AstromaticSetup
from vircampype.tools.gainref import (
    check_catalog_gain,
    gain_per_second,
    gain_per_weight,
    reference_weight,
    sextractor_options,
)
from vircampype.tools.productmeta import set_cards


def _write_ldac_header(path: str, cards: dict, table: Table | None = None) -> None:
    """LDAC catalog whose image header (LDAC_IMHEAD) holds cards."""
    header = fits.Header(cards)
    lines = [c.image for c in header.cards]
    imhead = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="Field Header Card",
                format=f"{80 * len(lines)}A",
                dim=f"(80, {len(lines)})",
                array=np.array([lines]),
            )
        ],
        name="LDAC_IMHEAD",
    )
    if table is None:
        table = Table({"FLAGS": np.zeros(1, np.int16)})
    objects = fits.BinTableHDU(table)
    fits.HDUList([fits.PrimaryHDU(), imhead, objects]).writeto(path, overwrite=True)


class TestGainPerSecond(unittest.TestCase):
    def test_median_over_detectors(self):
        primaries = [
            fits.Header({"DIT": 2.0, "NDIT": 3}),
            fits.Header({"DIT": 10.0, "NDIT": 1}),
        ]
        data = [
            [fits.Header({"GAIN": g}) for g in (6.0, 12.0)],  # 1, 2 e-/ADU/s
            [fits.Header({"GAIN": g}) for g in (40.0, 30.0)],  # 4, 3 e-/ADU/s
        ]
        rate = gain_per_second(["a", "b"], primaries, data, "GAIN", "DIT", "NDIT")
        self.assertAlmostEqual(rate, 2.5)

    def test_invalid_values_raise(self):
        good = fits.Header({"DIT": 2.0, "NDIT": 3})
        for primary, gain in (
            (fits.Header({"NDIT": 3}), 6.0),  # no DIT
            (fits.Header({"DIT": 2.0, "NDIT": 0}), 6.0),
            (good, None),  # no GAIN
            (good, -1.0),
        ):
            data = [[fits.Header({} if gain is None else {"GAIN": gain})]]
            with self.assertRaisesRegex(PipelineValueError, "paw.fits"):
                gain_per_second(["paw.fits"], [primary], data, "GAIN", "DIT", "NDIT")


class TestGainPerWeightAndReference(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.exp = os.path.join(self._tmp.name, "t.expmap.fits")
        self.wei = os.path.join(self._tmp.name, "t.weight.fits")

    def test_k_with_empty_area(self):
        # Three coverage levels with different weight per second, one empty quarter
        expmap = np.array([[10.0, 20.0], [30.0, 0.0]], np.float32)
        weight = np.array([[1.0, 4.0], [2.0, 0.0]], np.float32)
        fits.writeto(self.exp, expmap)
        fits.writeto(self.wei, weight)
        # rate * expmap / weight on covered pixels: 20, 10, 30 -> median 20
        self.assertAlmostEqual(gain_per_weight(self.exp, self.wei, 2.0, step=1), 20.0)

    def test_k_errors(self):
        fits.writeto(self.exp, np.ones((2, 2), np.float32))
        fits.writeto(self.wei, np.ones((2, 3), np.float32))
        with self.assertRaisesRegex(PipelineValueError, "shape"):
            gain_per_weight(self.exp, self.wei, 1.0, step=1)
        fits.writeto(self.wei, np.zeros((2, 2), np.float32), overwrite=True)
        with self.assertRaisesRegex(PipelineValueError, "No pixel"):
            gain_per_weight(self.exp, self.wei, 1.0, step=1)
        fits.writeto(self.exp, np.zeros((2, 2), np.float32), overwrite=True)
        fits.writeto(self.wei, np.ones((2, 2), np.float32), overwrite=True)
        with self.assertRaisesRegex(PipelineValueError, "K"):
            gain_per_weight(self.exp, self.wei, 1.0, step=1)
        os.remove(self.exp)
        with self.assertRaisesRegex(PipelineValueError, "not found"):
            gain_per_weight(self.exp, self.wei, 1.0, step=1)

    def test_k_ignores_non_finite_weights(self):
        fits.writeto(self.exp, np.full((1, 3), 10.0, np.float32))
        fits.writeto(self.wei, np.array([[np.inf, np.nan, 2.0]], np.float32))
        self.assertAlmostEqual(gain_per_weight(self.exp, self.wei, 1.0, step=1), 5.0)

    def test_reference_weight(self):
        path = os.path.join(self._tmp.name, "t.fwhm.fits.tab")
        _write_ldac_header(path, {"SEXMWSCL": 0.98, "SEXBKDEV": 7.0, "GAIN": 155.0})
        self.assertAlmostEqual(reference_weight(path), (0.98 / 7.0) ** 2)

    def test_reference_weight_errors(self):
        path = os.path.join(self._tmp.name, "t.fwhm.fits.tab")
        _write_ldac_header(path, {"SEXBKDEV": 7.0})
        with self.assertRaisesRegex(PipelineValueError, "SEXMWSCL missing"):
            reference_weight(path)
        _write_ldac_header(path, {"SEXMWSCL": 0.98, "SEXBKDEV": 0.0})
        with self.assertRaisesRegex(PipelineValueError, "SEXBKDEV"):
            reference_weight(path)
        fits.HDUList([fits.PrimaryHDU()]).writeto(path, overwrite=True)
        with self.assertRaisesRegex(PipelineValueError, "No image header"):
            reference_weight(path)
        os.remove(path)
        with self.assertRaisesRegex(PipelineValueError, "not found"):
            reference_weight(path)

    def test_check_catalog_gain(self):
        path = os.path.join(self._tmp.name, "t.full.fits.tab")
        _write_ldac_header(path, {"SEXGAIN": 75.1742889362})
        check_catalog_gain(path, 75.17428893621)  # equal within rounding
        ctab = os.path.join(self._tmp.name, "t.full.fits.ctab")
        missing = os.path.join(self._tmp.name, "t.cs.fits.tab")
        open(ctab, "w").close()
        with self.assertRaisesRegex(PipelineValueError, "delete") as ctx:
            check_catalog_gain(path, 155.17, dependents=[ctab, missing])
        self.assertIn(f"delete {path}, {ctab} and rerun", str(ctx.exception))
        _write_ldac_header(path, {"GAIN": 75.0})
        with self.assertRaisesRegex(PipelineValueError, "SEXGAIN missing") as ctx:
            check_catalog_gain(path, 75.0, dependents=[ctab, missing])
        self.assertIn(f"delete {path}, {ctab} and rerun", str(ctx.exception))
        _write_ldac_header(path, {"SEXGAIN": 0.0})
        with self.assertRaisesRegex(PipelineValueError, "Non-positive") as ctx:
            check_catalog_gain(path, 75.0, dependents=[ctab])
        self.assertIn(f"delete {path}, {ctab} and rerun", str(ctx.exception))


class TestGainKey(unittest.TestCase):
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
        path_map = self.setup.path_coadd.removesuffix(".fits") + ".satmap.fits"
        fits.PrimaryHDU(np.zeros((8, 8), np.uint8)).writeto(path_map)
        _write_ldac(
            self.tile.paths_source_tables(preset="fwhm")[0], _fwhm_table([4.0], [0])
        )

    def _gain_key(self, preset: str) -> str:
        cmd = self.tile.sextractor(preset=preset, return_cmds=True, silent=True)[0]
        return sextractor_options(cmd)["GAIN_KEY"]

    def test_tile_full_and_class_star_use_gainref(self):
        set_cards(self.setup.path_coadd, [("GAINREF", 75.0, "Gain at R")])
        self.assertEqual(self._gain_key("full"), "GAINREF")
        self.assertEqual(self._gain_key("class_star"), "GAINREF")
        self.assertEqual(self._gain_key("fwhm"), self.setup.keywords.gain)

    def test_stacks_and_pawprints_keep_gain(self):
        self.assertFalse(Stacks.use_gainref)
        self.assertFalse(SkyImagesResampled.use_gainref)

    def test_full_run_without_gainref_raises(self):
        self.setup.overwrite = True
        with self.assertRaisesRegex(PipelineValueError, "GAINREF missing"):
            self.tile.sextractor(preset="full", silent=True)

    def test_commands_need_valid_gainref(self):
        # Also the returned commands (build_class_star_library uses them)
        for preset in ("full", "class_star"):
            with self.assertRaisesRegex(PipelineValueError, "GAINREF missing"):
                self.tile.sextractor(preset=preset, return_cmds=True, silent=True)
        set_cards(self.setup.path_coadd, [("GAINREF", 0.0, "Gain at R")])
        with self.assertRaisesRegex(PipelineValueError, "Non-positive"):
            self.tile.sextractor(preset="full", return_cmds=True, silent=True)

    def test_full_run_with_gainref_runs(self):
        set_cards(self.setup.path_coadd, [("GAINREF", 75.0, "Gain at R")])
        self.setup.overwrite = True
        for path in (self.setup.path_coadd_det, self.setup.path_coadd_det_rms):
            open(path, "w").close()  # detection images (dual-image run)

        def fake_run(cmds, **kwargs):
            self.assertIn(" -GAIN_KEY GAINREF ", cmds[0])
            path_cat = cmds[0].split("-CATALOG_NAME ")[1].split(" ")[0]
            _write_ldac(path_cat, Table({"FLAGS": np.zeros(1, np.int16)}))

        with (
            patch("vircampype.fits.images.sky.run_commands_shell_parallel", fake_run),
            patch("vircampype.fits.images.sky.copy_keywords"),
        ):
            self.tile.sextractor(preset="full", silent=True)
        self.assertTrue(os.path.isfile(self.tile.paths_source_tables(preset="full")[0]))

    def test_orphaned_catalog_products_raise(self):
        pipeline = Pipeline.__new__(Pipeline)
        pipeline.setup = self.setup
        pipeline.log = logging.getLogger("test_gainref")
        sources = self.setup.path_coadd_sources  # the public catalog (make_products)
        os.remove(sources)
        pipeline._check_tile_catalog_orphans()  # nothing on disk
        ctab = self.setup.path_coadd.removesuffix(".fits") + ".full.fits.ctab"
        open(ctab, "w").close()
        open(sources, "w").close()
        with self.assertRaisesRegex(PipelineValueError, "is missing") as ctx:
            pipeline._check_tile_catalog_orphans()
        self.assertIn(ctab, str(ctx.exception))
        self.assertIn(self.setup.path_coadd_sources, str(ctx.exception))
        self.setup.overwrite = True  # everything is rebuilt
        pipeline._check_tile_catalog_orphans()
        self.setup.overwrite = False
        _write_ldac(
            self.tile.paths_source_tables(preset="full")[0], _fwhm_table([4.0], [0])
        )
        pipeline._check_tile_catalog_orphans()  # full catalog present

    def _pipeline_stub(self):
        primary = fits.Header()
        primary[self.setup.keywords.dit] = 2.0
        primary[self.setup.keywords.ndit] = 3
        resampled = SimpleNamespace(
            paths_full=["paw.fits"],
            headers_primary=[primary],
            headers_data=[[fits.Header({"GAIN": 12.0})] * 2],
        )
        log = logging.getLogger("test_gainref")
        stub = SimpleNamespace(
            tile=self.tile, resampled=resampled, setup=self.setup, log=log
        )
        stub._tile_catalog_dependents = lambda: Pipeline._tile_catalog_dependents(stub)
        return stub

    def test_write_tile_gainref(self):
        # Fixture: expmap 60 s and weight 1 everywhere; rate 12 / (2 x 3) = 2
        # -> K = 120; R = (0.5 / 5)^2 = 0.01 -> GAINREF = 1.2
        _write_ldac_header(
            self.tile.paths_source_tables(preset="fwhm")[0],
            {"SEXMWSCL": 0.5, "SEXBKDEV": 5.0},
            table=_fwhm_table([4.0], [0]),
        )
        set_cards(self.setup.path_coadd, [("GAIN", 10.0, "SWarp gain")])
        Pipeline._write_tile_gainref(self._pipeline_stub())
        header = fits.getheader(self.setup.path_coadd, 0)
        self.assertAlmostEqual(header["GAINREF"], 1.2)
        self.assertEqual(header["GAIN"], 10.0)

    def test_write_tile_gainref_settings_mismatch_raises(self):
        self.setup.sex_back_size = 32
        stub = self._pipeline_stub()
        original = Tile.sextractor

        def fake(tile, preset="scamp", **kwargs):
            cmd = original(tile, preset=preset, **kwargs)
            if preset == "fwhm":
                cmd = [c.replace("-BACK_SIZE 32 ", "-BACK_SIZE 64 ") for c in cmd]
            return cmd

        with (
            patch.object(Tile, "sextractor", fake),
            self.assertRaisesRegex(PipelineValueError, "BACK_SIZE differs"),
        ):
            Pipeline._write_tile_gainref(stub)

    def test_write_tile_gainref_needs_weight_gain(self):
        original = Tile.sextractor

        def fake(tile, preset="scamp", **kwargs):
            cmd = original(tile, preset=preset, **kwargs)
            return [c.replace("-WEIGHT_GAIN Y ", "-WEIGHT_GAIN N ") for c in cmd]

        with (
            patch.object(Tile, "sextractor", fake),
            self.assertRaisesRegex(PipelineValueError, "WEIGHT_GAIN Y"),
        ):
            Pipeline._write_tile_gainref(self._pipeline_stub())

    def test_write_tile_gainref_needs_rescale_weights(self):
        original = Tile.sextractor

        def fake(tile, preset="scamp", **kwargs):
            cmd = original(tile, preset=preset, **kwargs)
            return [
                c.replace("-RESCALE_WEIGHTS Y ", "-RESCALE_WEIGHTS N ") for c in cmd
            ]

        with (
            patch.object(Tile, "sextractor", fake),
            self.assertRaisesRegex(PipelineValueError, "RESCALE_WEIGHTS Y"),
        ):
            Pipeline._write_tile_gainref(self._pipeline_stub())

    def test_write_tile_gainref_refuses_detection_image(self):
        self.setup.sex_detection_image_path = "detection.fits"
        with self.assertRaisesRegex(PipelineValueError, "detection image"):
            Pipeline._write_tile_gainref(self._pipeline_stub())

    def test_rejected_catalog_leaves_tile_untouched(self):
        _write_ldac_header(
            self.tile.paths_source_tables(preset="fwhm")[0],
            {"SEXMWSCL": 0.5, "SEXBKDEV": 5.0},
            table=_fwhm_table([4.0], [0]),
        )
        set_cards(self.setup.path_coadd, [("GAIN", 10.0, "SWarp gain")])
        base = self.setup.path_coadd.removesuffix(".fits")
        path_full = f"{base}.full.fits.tab"
        _write_ldac_header(path_full, {"SEXGAIN": 10.0})  # extracted with SWarp gain
        dependents = [f"{base}.full.fits.ctab", f"{base}.cs.fits.tab"]
        dependents += [self.setup.path_coadd_sources]  # the public catalog
        for p in dependents:
            open(p, "a").close()
        before = Path(self.setup.path_coadd).read_bytes()
        with self.assertRaisesRegex(PipelineValueError, "and rerun") as ctx:
            Pipeline._write_tile_gainref(self._pipeline_stub(), path_reused=path_full)
        for p in [path_full] + dependents:
            self.assertIn(p, str(ctx.exception))
        # the files of the PSF photometry count only with the switch on, the kept mix only
        # if the run has the exposures to make it again
        setup = self.setup
        psf = [setup.path_coadd_psf_sources, setup.path_coadd_psf_qc]
        psf.append(setup.path_coadd_psfmix)
        for path in psf:
            open(path, "a").close()
        for switch, exposures, expected in (
            (False, True, []),
            (True, False, psf[:2]),
            (True, True, psf),
        ):
            setup.build_psf_photometry = switch
            stub = self._pipeline_stub()
            stub._psf_from_exposures = lambda: exposures
            with self.assertRaisesRegex(PipelineValueError, "and rerun") as ctx:
                Pipeline._write_tile_gainref(stub, path_reused=path_full)
            self.assertEqual([p for p in psf if p in str(ctx.exception)], expected)
        self.assertEqual(Path(self.setup.path_coadd).read_bytes(), before)

    def test_write_tile_gainref_needs_tile_gain(self):
        _write_ldac_header(
            self.tile.paths_source_tables(preset="fwhm")[0],
            {"SEXMWSCL": 0.5, "SEXBKDEV": 5.0},
            table=_fwhm_table([4.0], [0]),
        )
        self.assertNotIn("GAIN", fits.getheader(self.setup.path_coadd, 0))
        with self.assertRaisesRegex(PipelineValueError, "GAIN missing"):
            Pipeline._write_tile_gainref(self._pipeline_stub())


if __name__ == "__main__":
    unittest.main()

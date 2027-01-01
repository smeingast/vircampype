"""Dual-image detection of the tile catalogs: SExtractor commands (full, class_star),
the single-image runs that stay, the photometry_tile ordering and resume checks around
<tile>.background.fits, and a real SExtractor dual run."""

import contextlib
import logging
import os
import re
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
from astropy.io import fits

from tests.test_cube import make_test_setup
from tests.test_detection import _header, _scene
from tests.test_gainref import _write_ldac_header
from tests.test_sdpcheck import make_products
from tests.test_sextractor_presets import _fwhm_table, _write_ldac
from vircampype.fits.images.sky import SkyImagesResampled, Stacks, Tile
from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.pipeline.main import Pipeline
from vircampype.tools.astromatic import AstromaticSetup
from vircampype.tools.detection import build_background, dual_options
from vircampype.tools.gainref import sextractor_options
from vircampype.tools.productmeta import set_cards


class _Stop(Exception):
    pass


class _TileCase(unittest.TestCase):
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
        self.path_map = self.setup.path_coadd.removesuffix(".fits") + ".satmap.fits"
        fits.PrimaryHDU(np.zeros((8, 8), np.uint8)).writeto(self.path_map)
        _write_ldac(
            self.tile.paths_source_tables(preset="fwhm")[0],
            _fwhm_table([3.0, 4.0, 5.0], [0, 0, 0]),
        )
        set_cards(self.setup.path_coadd, [("GAINREF", 50.0, "Gain at R")])
        self.det, self.rms = self.setup.path_coadd_det, self.setup.path_coadd_det_rms
        self.dual = dual_options(self.rms, self.setup.path_coadd_weight)

    def write_detection_images(self):
        for path in (self.det, self.rms):
            open(path, "w").close()


class TestTileCommands(_TileCase):
    def _cmd(self, preset, **kwargs):
        return self.tile.sextractor(
            preset=preset, return_cmds=True, silent=True, **kwargs
        )[0]

    def _class_star_cmd(self) -> str:
        """The command build_class_star_library actually runs."""
        captured = []

        def fake_run(cmd, **kwargs):
            captured.append(cmd)
            raise _Stop

        with (
            patch("vircampype.fits.images.sky.run_command_shell", fake_run),
            self.assertRaises(_Stop),
        ):
            self.tile.build_class_star_library()
        return captured[0]

    def test_full_command_is_dual(self):
        cmd = self._cmd("full")
        image = f"{self.det},{self.setup.path_coadd}[0]"
        self.assertTrue(cmd.split(" -STARNNW_NAME ")[0].endswith(f" {image}"))
        self.assertTrue(cmd.endswith(" " + self.dual))
        opts = sextractor_options(cmd)
        self.assertEqual(opts["WEIGHT_TYPE"], "MAP_RMS,MAP_WEIGHT")
        self.assertEqual(opts["BACK_TYPE"], "MANUAL,AUTO")
        self.assertEqual(opts["GAIN_KEY"], "GAINREF")

    def test_fwhm_command_unchanged(self):
        def cmd():  # without the random temporary catalog name
            return re.sub(r"-CATALOG_NAME \S+", "", self._cmd("fwhm"))

        dual = cmd()
        self.tile.dual_detection = False
        self.assertEqual(dual, cmd())
        self.assertNotIn(self.det, dual)

    def test_stacks_and_pawprints_stay_single_image(self):
        self.assertFalse(Stacks.dual_detection)
        self.assertFalse(SkyImagesResampled.dual_detection)
        self.assertTrue(Tile.dual_detection)
        for cls in (Stacks, SkyImagesResampled):
            with self.subTest(cls.__name__):
                images = cls(setup=self.setup, file_paths=self.setup.path_coadd)
                if not os.path.isfile(images.paths_saturation_maps[0]):
                    shutil.copy(self.path_map, images.paths_saturation_maps[0])
                cmd = images.sextractor(preset="full", return_cmds=True, silent=True)[0]
                image = cmd.split(" -STARNNW_NAME ")[0].rsplit(" ", 1)[-1]
                self.assertEqual(image, self.setup.path_coadd)
                self.assertNotIn(self.det, cmd)
                self.assertNotIn("MAP_RMS", cmd)

    def test_class_star_matches_full(self):
        self.write_detection_images()
        for cap in (False, True):
            with self.subTest(cap=cap):
                self.setup.sex_winpos_cap = cap
                kwargs = {}
                if cap:
                    path_map = self.setup.path_coadd.replace(
                        ".fits", ".winsig.map.fits"
                    )
                    open(path_map, "w").close()
                    kwargs["winpos_sigmap"] = [path_map]
                full, cs = self._cmd("full", **kwargs), self._class_star_cmd()
                for cmd in (full, cs):
                    image = cmd.split(" -STARNNW_NAME ")[0].rsplit(" ", 1)[-1]
                    self.assertEqual(image, f"{self.det},{self.setup.path_coadd}[0]")
                    self.assertIn(" " + self.dual, cmd)
                o_full, o_cs = sextractor_options(full), sextractor_options(cs)
                self.assertEqual(o_full.get("WINPOS_SIGMAP"), o_cs.get("WINPOS_SIGMAP"))
                self.assertEqual("WINPOS_SIGMAP" in o_cs, cap)
                differ = {
                    "PARAMETERS_NAME",
                    "SEEING_FWHM",
                    "PHOT_APERTURES",
                    "FLAG_IMAGE",
                    "FLAG_TYPE",
                    "CATALOG_NAME",
                }
                for key in (set(o_full) | set(o_cs)) - differ:
                    self.assertEqual(o_full.get(key), o_cs.get(key), key)

    def test_missing_detection_images_raise(self):
        self.setup.overwrite = True
        with self.assertRaisesRegex(PipelineFileNotFoundError, "Detection image"):
            self.tile.sextractor(preset="full", silent=True)
        self.setup.overwrite = False
        with self.assertRaisesRegex(PipelineFileNotFoundError, "Detection image"):
            self._class_star_cmd()

    def test_legacy_detection_image_refused(self):
        for path in (self.setup.path_coadd, "/nonexistent/det.fits"):
            with self.subTest(path):
                self.setup.sex_detection_image_path = path
                with self.assertRaisesRegex(
                    PipelineValueError, "sex_detection_image_path"
                ):
                    self._cmd("full")

    def test_classification_tile_inside_detection_images(self):
        calls = []

        @contextlib.contextmanager
        def images():
            calls.append("enter")
            try:
                yield
            finally:
                calls.append("exit")

        def library():
            calls.append("library")
            raise _Stop

        stub = SimpleNamespace(
            tile=SimpleNamespace(build_class_star_library=library),
            _tile_detection_images=images,
        )
        with self.assertRaises(_Stop):
            Pipeline.classification_tile.__wrapped__(stub)
        self.assertEqual(calls, ["enter", "library", "exit"])

    def test_build_tile_background_inputs(self):
        path_fwhm = self.tile.paths_source_tables(preset="fwhm")[0]
        tile = MagicMock(wraps=self.tile)
        tile.paths_source_tables = self.tile.paths_source_tables
        tile._median_fwhm_pixels = lambda idx: 3.5
        stub = SimpleNamespace(
            tile=tile, setup=self.setup, log=logging.getLogger("test_dual_detection")
        )
        _write_ldac_header(path_fwhm, {"SEXMWSCL": 0.85})
        with patch("vircampype.tools.detection.build_background") as build:
            Pipeline._build_tile_background(stub)
        kwargs = build.call_args.kwargs
        self.assertEqual((kwargs["fwhm_px"], kwargs["sigfac"]), (3.5, 0.85))
        self.assertEqual(kwargs["path_out"], self.setup.path_coadd_background)
        _write_ldac_header(path_fwhm, {"SEXGAIN": 1.0})
        with (
            patch("vircampype.tools.detection.build_background") as build,
            self.assertRaisesRegex(PipelineValueError, "SEXMWSCL missing"),
        ):
            Pipeline._build_tile_background(stub)
        build.assert_not_called()


# --------------------------------------------------------------------------- #
class TestPhotometryTileFlow(_TileCase):
    """Order of the full catalog and its background; resume checks."""

    def _stub(self, calls):
        tile = MagicMock(wraps=self.tile)
        tile.paths_source_tables = self.tile.paths_source_tables
        path_cat = self.tile.paths_source_tables(preset="full")[0]

        def sextractor(preset, **kwargs):
            calls.append(("sextractor", preset, os.path.isfile(path_cat)))
            if preset == "full" and not os.path.isfile(path_cat):
                _write_ldac(path_cat, _fwhm_table([4.0], [0]))

        tile.sextractor = sextractor

        def build():
            calls.append(("background", None, os.path.isfile(path_cat)))
            open(self.setup.path_coadd_background, "w").close()

        @contextlib.contextmanager
        def images():
            calls.append(("images", None, None))
            yield

        stub = SimpleNamespace(
            tile=tile,
            setup=self.setup,
            log=logging.getLogger("test_dual_detection"),
            _check_tile_catalog_orphans=lambda: None,
            _write_tile_gainref=lambda path_reused=None: None,
            _build_tile_background=build,
            _tile_detection_images=images,
            sources_tile_full=MagicMock(),
            sources_tile_cal=MagicMock(),
        )
        stub._tile_catalog_dependents = lambda: Pipeline._tile_catalog_dependents(stub)
        stub._validate_tile_background = lambda path: (
            Pipeline._validate_tile_background(stub, path)
        )
        return stub, path_cat

    def _run(self, stub):
        Pipeline.photometry_tile.__wrapped__(stub)

    def test_rebuild_removes_old_catalog_before_background(self):
        calls = []
        stub, path_cat = self._stub(calls)
        _write_ldac(path_cat, _fwhm_table([4.0], [0]))
        self.setup.overwrite = True
        self._run(stub)
        self.assertEqual(
            calls,
            [
                ("sextractor", "fwhm", True),
                ("background", None, False),  # old catalog already gone
                ("images", None, None),
                ("sextractor", "full", False),
            ],
        )

    def test_interrupted_rebuild_resumes(self):
        calls = []
        stub, path_cat = self._stub(calls)
        _write_ldac(path_cat, _fwhm_table([4.0], [0]))
        self.setup.overwrite = True

        def broken():
            raise _Stop

        stub._build_tile_background = broken
        with self.assertRaises(_Stop):
            self._run(stub)
        self.assertFalse(os.path.isfile(path_cat))  # no old catalog left to reuse
        # Resume without overwrite: rebuilt, not reused
        self.setup.overwrite = False
        calls.clear()
        stub, _ = self._stub(calls)
        self._run(stub)
        self.assertIn(("background", None, False), calls)
        self.assertTrue(os.path.isfile(path_cat))

    def test_reuse_needs_valid_background(self):
        calls = []
        stub, path_cat = self._stub(calls)
        _write_ldac(path_cat, _fwhm_table([4.0], [0]))
        with open(self.setup.path_coadd, "rb") as f:
            tile_bytes = f.read()
        gainref = MagicMock()
        stub._write_tile_gainref = gainref
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt):
                if corrupt:
                    with open(self.setup.path_coadd_background, "w") as f:
                        f.write("not a FITS file")
                with self.assertRaisesRegex(
                    PipelineValueError, "reset from 'photometry_tile'"
                ) as ctx:
                    self._run(stub)
                self.assertIn(path_cat, str(ctx.exception))
                # raised before the fwhm run and GAINREF: the tile is untouched
                self.assertEqual(calls, [])
                gainref.assert_not_called()
                with open(self.setup.path_coadd, "rb") as f:
                    self.assertEqual(f.read(), tile_bytes)
        with patch("vircampype.tools.detection.read_background"):  # a valid one
            self._run(stub)
        self.assertNotIn(("images", None, None), calls)
        self.assertNotIn("background", [c[0] for c in calls])
        self.assertIn(("sextractor", "full", True), calls)

    def _check_stub(self, photometry_done):
        stub = SimpleNamespace(
            tile=self.tile,
            setup=self.setup,
            log=logging.getLogger("test_dual_detection"),
            status=SimpleNamespace(photometry_tile=photometry_done),
        )
        stub._validate_tile_background = lambda path: (
            Pipeline._validate_tile_background(stub, path)
        )
        return stub

    def test_check_tile_background(self):
        path_cat = self.tile.paths_source_tables(preset="full")[0]
        stub = self._check_stub(photometry_done=True)
        Pipeline._check_tile_background(stub)  # no catalog
        _write_ldac(path_cat, _fwhm_table([4.0], [0]))
        with self.assertRaisesRegex(PipelineValueError, "reset from 'photometry_tile'"):
            Pipeline._check_tile_background(stub)
        self.setup.overwrite = True  # photometry_tile still to run: rebuilt anyway
        Pipeline._check_tile_background(self._check_stub(photometry_done=False))
        # completed step: no bypass; a valid background passes
        with self.assertRaises(PipelineValueError):
            Pipeline._check_tile_background(stub)
        image, weight, satmap, _, _ = _scene(ny=300, nx=260, seed=9)
        tmp = self._tmp.name
        paths = [os.path.join(tmp, n) for n in ("i.fits", "w.fits", "s.fits")]
        fits.PrimaryHDU(image, header=_header(300, 260)).writeto(paths[0])
        fits.PrimaryHDU(weight).writeto(paths[1])
        fits.PrimaryHDU(satmap).writeto(paths[2])
        build_background(*paths, self.setup.path_coadd_background, 3.0, 0.9)
        # made for a 300 x 260 image, the tile fixture is 8 x 8
        with self.assertRaisesRegex(PipelineValueError, "made for a 300 x 260"):
            Pipeline._check_tile_background(stub)

    def test_archive_keeps_background(self):
        files = []
        for name in ("a.background.fits", "a.winsig.map.fits", "a.weight.fits"):
            path = os.path.join(self.setup.folders["tile"], name)
            fits.PrimaryHDU(np.zeros((2, 2), np.float32)).writeto(path)
            files.append(path)
        stub = SimpleNamespace(
            setup=self.setup,
            _path_archive_marker=os.path.join(self._tmp.name, "marker"),
            shallow_clean=lambda: None,
        )
        with patch("vircampype.pipeline.main.compress_images") as compress:
            Pipeline.archive.__wrapped__(stub)
        compressed = compress.call_args[0][0]
        self.assertIn(files[2], compressed)
        self.assertNotIn(files[0], compressed)
        self.assertNotIn(files[1], compressed)

    def test_archive_keeps_inputs_and_output_of_the_psf_photometry(self):
        """With the switch on, or with a PSF catalog of an earlier run; the archive of
        other runs stays as it was."""
        folder, name = self.setup.folders["tile"], self.setup.name
        kinds = ("psfmix", "psf.sources", "sources", "mjd.eff", "exptime", "nimg")
        kinds += ("satmap", "psf.qc")
        psf = [os.path.join(folder, f"{name}.{k}.fits") for k in kinds]
        other = os.path.join(folder, "other.sources.fits")
        for path in (*psf, other):
            fits.PrimaryHDU(np.zeros((2, 2), np.float32)).writeto(path, overwrite=True)
        stub = SimpleNamespace(
            setup=self.setup,
            _path_archive_marker=os.path.join(self._tmp.name, "marker"),
            shallow_clean=lambda: None,
            _path_statistics_tile=lambda mode: psf[3].replace("mjd.eff", mode),
        )
        for switch, catalog in ((True, True), (False, True), (False, False)):
            self.setup.build_psf_photometry = switch
            if not catalog:
                os.remove(psf[1])
            with patch("vircampype.pipeline.main.compress_images") as compress:
                Pipeline.archive.__wrapped__(stub)
            compressed = set(compress.call_args[0][0]) & {*psf, other}
            expected = {other} if catalog else {*psf, other} - {psf[1]}
            self.assertEqual(compressed, expected)


@unittest.skipIf(shutil.which("sex") is None, "SExtractor binary not available")
class TestDualSmoke(unittest.TestCase):
    """Real SExtractor: a dual run with D = I - const returns a catalog."""

    def test_dual_run(self):
        from vircampype.tools.astromatic import SextractorSetup, sextractor2imagehdr
        from vircampype.tools.systemtools import run_command_shell, yml2config

        with tempfile.TemporaryDirectory() as tmp:
            setup = make_test_setup(tmp)
            rng = np.random.default_rng(10)
            img = 100 + rng.normal(size=(128, 128)).astype(np.float32)
            img[60:65, 60:65] += 50
            w = np.ones((128, 128), np.float32)
            hdr = _header(128, 128)
            paths = {n: os.path.join(tmp, f"{n}.fits") for n in ("i", "w", "d", "r")}
            fits.PrimaryHDU(img, header=hdr).writeto(paths["i"])
            fits.PrimaryHDU(w).writeto(paths["w"])
            fits.PrimaryHDU(img - 100, header=hdr).writeto(paths["d"])
            fits.PrimaryHDU(3 * w).writeto(paths["r"])  # detection RMS 3
            sxs = SextractorSetup(setup=setup)
            cat = os.path.join(tmp, "c.cat")
            ss = yml2config(
                path_yml=sxs.path_yml(preset="fwhm"),
                skip=["catalog_name", "weight_image"],
                filter_name=sxs.default_filter,
                parameters_name=sxs.path_param(preset="fwhm"),
                gain_key="GAINREF",
                satur_key="SATURATE",
            )
            cmd = (
                f"{sxs.bin} -c {sxs.default_config} {paths['d']},{paths['i']} "
                f"-STARNNW_NAME {sxs.default_nnw} -CATALOG_NAME {cat} "
                f"-WEIGHT_IMAGE {paths['w']} {ss} "
                f"{dual_options(paths['r'], paths['w'])} -DETECT_THRESH 5"
            )
            run_command_shell(cmd=cmd, silent=True, raise_on_error=True)
            with fits.open(cat) as hdul:
                self.assertGreaterEqual(len(hdul[2].data), 1)
            # The LDAC cards keep the measurement values (noise 1, not the
            # detection RMS 3): check_catalog_gain/reference_weight stay valid
            head = sextractor2imagehdr(cat)[0]
            self.assertLess(abs(head["SEXBKDEV"] - 1), 0.1)
            self.assertEqual(head["SEXGAIN"], 75.0)


if __name__ == "__main__":
    unittest.main()

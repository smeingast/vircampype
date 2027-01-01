"""Pipeline steps of the PSF photometry: what they read, their order, cleaning up."""

import logging
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from astropy.io import fits
from astropy.table import Table

from tests.test_cube import make_test_setup
from vircampype.fits.images.sky import SkyImagesResampled, Tile
from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.pipeline.main import Pipeline
from vircampype.pipeline.status import PipelineStatus

TOOLS = "vircampype.tools"


class StepCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.setup = make_test_setup(
            tmp.name, build_psf_photometry=True, n_jobs=3, n_jobs_psf=2, silent=True
        )
        self.path = self.setup.path_coadd
        self.master = SimpleNamespace(paths_full=["2mass.fits"])
        self.tile = SimpleNamespace(
            setup=self.setup,
            paths_full=[self.path],
            paths_weights=[self.path.replace(".fits", ".weight.fits")],
            get_master_photometry=lambda: self.master,
            get_master_astrometry=lambda: "gaia",
        )

    def patch(self, module: str, **objects) -> None:
        for name, value in objects.items():
            p = patch(f"{TOOLS}.{module}.{name}", value)
            p.start()
            self.addCleanup(p.stop)


class TestPsfMix(StepCase):
    """Made from the exposures, or kept if they are gone. All without stacks."""

    def setUp(self):
        super().setUp()
        self.assertFalse(self.setup.build_stacks)
        folder = self.setup.folders["resampled"]
        self.exposures = [f"{folder}{n}.resamp.fits" for n in "BA"]
        for path in self.exposures:
            open(path, "w").close()
        self.pipeline = Pipeline.__new__(Pipeline)
        self.pipeline.setup, self.pipeline.status = self.setup, PipelineStatus()
        self.pipeline.status.resampled = True
        self.pipeline.path_status = f"{self.setup.folders['temp']}status.p"
        self.pipeline.log = logging.getLogger("test")
        resampled = MagicMock(
            paths_tile_inputs=self.exposures, paths_saturation_maps="m"
        )
        for name, value in (
            ("_paths_resampled", self.exposures),
            ("resampled", resampled),
            ("tile", Mock()),
        ):
            p = patch.object(Pipeline, name, value)
            p.start()
            self.addCleanup(p.stop)

    def remove_exposures(self) -> None:
        for path in self.exposures:
            os.remove(path)

    def write_mix(self, **cards) -> None:
        header = fits.Header({"TILE": self.setup.name, "NHDU": 1, **cards})
        path = self.setup.path_coadd_psfmix
        fits.PrimaryHDU(header=header).writeto(path, checksum=True, overwrite=True)

    def test_kept_file_is_checked_at_the_start(self):
        """A missing, damaged or old file stops the run before all steps, if the exposures
        are gone or the step is finished."""
        check, path = self.pipeline.check_psf_mix, self.setup.path_coadd_psfmix
        for finished in (True, False):
            self.pipeline.status.psf_mix_tile = finished
            if not finished:
                self.remove_exposures()
            with self.subTest(finished=finished):
                with self.assertRaisesRegex(PipelineFileNotFoundError, "psfmix.fits"):
                    check()
                self.write_mix()
                with self.assertRaisesRegex(
                    PipelineValueError, "another version: reset the run from 'tile'"
                ):
                    check()
                self.write_mix(MIXVERS=1)
                with self.assertRaisesRegex(PipelineValueError, "needs one table"):
                    check()
                os.truncate(path, 1000)
                with self.assertRaisesRegex(PipelineValueError, "psfmix.fits: "):
                    check()
                os.remove(path)
        self.pipeline.status.resampled = False  # a new run
        check()
        self.pipeline.status.resampled = True
        self.setup.build_psf_photometry = False
        check()

    def test_kept_file_of_a_finished_run(self):
        """Only its header is read: there, of this tile and version."""
        check, status = self.pipeline.check_psf_mix, self.pipeline.status
        status.psf_mix_tile = status.psf_photometry_tile = True
        with self.assertRaisesRegex(PipelineFileNotFoundError, "psfmix.fits"):
            check()
        for cards, message in (
            ({"TILE": "U", "MIXVERS": 1}, "psfmix.fits: of tile U, not "),
            ({}, "another version"),
        ):
            self.write_mix(**cards)
            with self.assertRaisesRegex(PipelineValueError, message):
                check()
        self.write_mix(MIXVERS=1)
        check()
        status.psf_photometry_tile = False  # the fit is still to run
        with self.assertRaisesRegex(PipelineValueError, "needs one table"):
            check()

    def test_tile_without_clip_log(self):
        check = self.pipeline.check_psf_mix
        check()
        self.pipeline.status.tile = True
        with self.assertRaisesRegex(
            PipelineFileNotFoundError, "no clip log .*clip.log: reset .* 'tile'"
        ):
            check()
        open(self.setup.path_coadd_cliplog, "w").close()
        check()

    def test_part_of_the_exposures(self):
        """No PSF from a part of them, and no silent use of the kept file."""
        os.remove(self.exposures[1])
        for run in (
            self.pipeline.check_psf_mix,
            self.pipeline.build_psf_models_resampled,
            self.pipeline.psf_mix_tile,
        ):
            with self.assertRaisesRegex(PipelineValueError, "1 of 2 .*A.resamp.fits"):
                run()
        self.pipeline.resampled.build_psf_models.assert_not_called()
        self.pipeline.tile.build_psf_mix.assert_not_called()
        self.assertFalse(self.pipeline.status.psf_mix_tile)

    def test_steps_with_exposures(self):
        self.pipeline.build_psf_models_resampled()
        self.pipeline.psf_mix_tile()
        self.pipeline.resampled.build_psf_models.assert_called_once_with()
        self.pipeline.tile.build_psf_mix.assert_called_once_with(
            self.pipeline.resampled
        )
        status = PipelineStatus()
        status.load(self.pipeline.path_status)
        self.assertTrue(status.psf_models_resampled and status.psf_mix_tile)
        self.pipeline.build_psf_models_resampled()  # finished
        self.pipeline.resampled.build_psf_models.assert_called_once_with()

    def test_steps_without_exposures(self):
        self.remove_exposures()
        self.pipeline.build_psf_models_resampled()
        self.pipeline.psf_mix_tile()
        self.pipeline.resampled.build_psf_models.assert_not_called()
        self.pipeline.tile.build_psf_mix.assert_called_once_with(None)

    def test_clean_up_removes_the_models_with_the_exposures(self):
        """The kept file holds the models."""
        folder = self.setup.folders["psf"]
        for name in ("A.resamp.psf", "A.resamp.cat"):
            open(f"{folder}{name}", "w").close()
        self.write_mix()
        self.pipeline.shallow_clean()
        self.assertEqual(os.listdir(folder), [])
        self.assertEqual(os.listdir(self.setup.folders["resampled"]), [])
        self.assertTrue(os.path.isfile(self.setup.path_coadd_psfmix))

    def test_order_of_the_steps(self):
        """Without stacks; the models need the saturation maps of the pawprints."""
        pipeline = MagicMock(setup=self.setup)
        Pipeline.process_science.__wrapped__(pipeline)
        names = [c[0] for c in pipeline.method_calls]
        steps = ("resample", "build_saturation_maps_resampled")
        steps += ("build_psf_models_resampled", "build_tile", "build_public_catalog")
        steps += ("psf_mix_tile", "psf_photometry_tile", "qc_psf_photometry_tile")
        self.assertEqual([n for n in names if n in steps], list(steps))
        self.assertNotIn("build_stacks", names)
        self.assertLess(names.index("check_psf_mix"), names.index("resample"))

    def test_models_use_the_inputs_of_the_tile(self):
        images = self.pipeline.resampled
        images.setup = self.setup
        build = Mock()
        self.patch("psfmodel", build_exposure_psf_models=build)
        SkyImagesResampled.build_psf_models(images)
        build.assert_called_once_with(self.exposures, "m", self.setup)

    def test_build_or_check(self):
        calls = Mock()
        self.patch("psfmix", check_mix=calls.check, write_mix=calls.write)
        self.patch("psfmix", mix_id=lambda path: "ID")
        self.patch("psfinputs", psf_inputs=calls.inputs, read_clip_log=calls.log)
        self.patch("psfwing", measure_wings=calls.wings)
        path = self.setup.path_coadd_psfmix
        Tile.build_psf_mix(self.tile, None)
        calls.check.assert_called_once_with(path, self.path, self.tile.paths_weights[0])
        calls.write.assert_not_called()
        Tile.build_psf_mix(self.tile, self.pipeline.resampled)
        calls.check.assert_called_once()
        calls.inputs.assert_called_once_with(self.path, self.exposures, "m")
        inputs, wings = calls.inputs.return_value, calls.wings.return_value
        calls.log.assert_called_once_with(self.setup.path_coadd_cliplog, inputs)
        folder, log = self.setup.folders["psf"], calls.log.return_value
        calls.wings.assert_called_once_with(inputs, "2mass.fits", log)
        calls.write.assert_called_once_with(path, inputs, folder, wings, log)


class TestPsfCatalog(StepCase):
    def setUp(self):
        super().setUp()
        self.header = fits.Header({"CARD": 1})
        fits.writeto(self.path, np.zeros((2, 2), "f4"), self.header)
        self.calls = calls = MagicMock()
        fit = calls.TileFit.return_value
        fit.__enter__.return_value = fit
        fit.noise.return_value = (1.1, "blocks")
        calls.read_mix.return_value.wing_radius = 270.0
        calls.psf_inputs.return_value.band = "H"
        calls.calibrate_positions.return_value = "positions"

        def write_images(k_sigma, blocks, path):
            fits.writeto(path, np.zeros((2, 2), "f4"))
            return "cat"

        fit.fit.side_effect = write_images
        self.fit = fit
        calls.read_sx.return_value = Table({"X": [1.0, 2.0], "Y": [3.0, 4.0]})
        calls.zero_point.return_value = (24.9, 0.001, 345), "share", "calibrators"
        calls.build_catalog.return_value = "catalog"
        calls.limiting_magnitude.return_value = 20.5
        calls.write_residuals.side_effect = self.residuals
        self.patch("psffit", TileFit=calls.TileFit)
        self.patch("psfinputs", psf_inputs=calls.psf_inputs)
        self.patch("psfmix", read_mix=calls.read_mix, mix_id=lambda path: "ID")
        for n in ("read_reference", "read_sx", "zero_point", "assign_sources"):
            self.patch("psfrows", **{n: getattr(calls, n)})
        names = ("check_inputs", "calibrate_positions", "build_catalog")
        for n in (*names, "limiting_magnitude", "write_catalog"):
            self.patch("psfcatalog", **{n: getattr(calls, n)})
        for n in ("read_gaia", "write_residuals"):
            self.patch("psfqc", **{n: getattr(calls, n)})

    def residuals(self, **_):
        """Before the catalog, while model and sky are there."""
        self.calls.write_catalog.assert_not_called()
        self.assertTrue(os.path.exists(self.setup.path_coadd_psf_images))

    def test_catalog(self):
        calls, setup = self.calls, self.setup
        self.fit.tile.name = setup.name

        def zero_point(*args):  # the processes of the fit have ended
            self.fit.__exit__.assert_called_once()
            return (24.9, 0.001, 345), "share", "calibrators"

        calls.zero_point.side_effect = zero_point
        Tile.build_psf_catalog(self.tile)
        path_ctab = self.path.replace(".fits", ".full.fits.ctab")
        inputs = calls.psf_inputs.return_value
        mix = calls.read_mix.return_value
        calls.psf_inputs.assert_called_once_with(self.path, detectors=mix.detectors)
        calls.TileFit.assert_called_once_with(
            inputs=inputs,
            path_background=setup.path_coadd_background,
            mix=mix,
            n_workers=2,
        )
        calls.read_reference.assert_called_once_with(
            self.master, inputs.band, path_ctab
        )
        calls.read_gaia.assert_called_once_with("gaia")
        args = calls.read_sx.call_args[0]
        self.assertEqual(args[:2], (setup.path_coadd_sources, path_ctab))
        self.assertEqual(args[2]["CARD"], 1)
        self.fit.fit.assert_called_once_with(1.1, "blocks", setup.path_coadd_psf_images)
        args = calls.calibrate_positions.call_args[0]
        self.assertEqual(args[:2], (setup.name, "cat"))
        self.assertEqual(args[3:], ("share", calls.read_gaia.return_value))
        calls.assign_sources.assert_called_once()
        reference = calls.read_reference.return_value
        calls.check_inputs.assert_called_once_with(self.path, reference, mix.tile_law)
        kwargs = calls.build_catalog.call_args[1]
        self.assertEqual(kwargs["rows"], "cat")  # the rows of the fit and no others
        self.assertIs(kwargs["reference"], reference)
        self.assertIs(kwargs["law"], mix.tile_law)
        self.assertEqual(kwargs["positions"], "positions")
        self.assertEqual(kwargs["zp"], 24.9)
        self.assertEqual(kwargs["floor"], 0.014)  # of H, not that of the SX list
        calls.write_catalog.assert_called_once_with(
            path=setup.path_coadd_psf_sources,
            catalog="catalog",
            inputs=inputs,
            floor=0.014,
            limits=reference.limits,
            zero_point=(24.9, 0.001, 345),
            k_sigma=1.1,
            mix_id="ID",
            wing_radius=270.0,
            positions="positions",
            mag5=20.5,
        )
        calls.limiting_magnitude.assert_called_once_with(setup.name, "catalog", "share")
        calls.write_residuals.assert_called_once_with(
            path=setup.path_coadd_psf_qc,
            catalog="catalog",
            fitted="cat",
            share="share",
            calibrators="calibrators",
            ref=reference,
            inputs=inputs,
            path_images=setup.path_coadd_psf_images,
            mix_id="ID",
        )
        self.assertFalse(os.path.exists(setup.path_coadd_psf_images))

    def test_error_floor_of_the_setup(self):
        self.setup.psf_photometric_error_floor = 0.03
        Tile.build_psf_catalog(self.tile)
        for f in (self.calls.build_catalog, self.calls.write_catalog):
            self.assertEqual(f.call_args[1]["floor"], 0.03)

    def test_inputs_before_the_fit(self):
        for name in ("read_reference", "read_sx", "read_gaia", "check_inputs"):
            f = getattr(self.calls, name)
            f.side_effect = PipelineValueError(name)
            with self.assertRaisesRegex(PipelineValueError, name):
                Tile.build_psf_catalog(self.tile)
            f.side_effect = None
        self.setup.psf_photometric_error_floor = -1.0
        with self.assertRaisesRegex(PipelineValueError, "psf_photometric_error_floor"):
            Tile.build_psf_catalog(self.tile)
        self.calls.TileFit.assert_not_called()

    def test_failure_leaves_no_images(self):
        self.calls.zero_point.side_effect = PipelineValueError("too few stars")
        with self.assertRaisesRegex(PipelineValueError, "too few stars"):
            Tile.build_psf_catalog(self.tile)
        self.assertFalse(os.path.exists(self.setup.path_coadd_psf_images))
        self.calls.write_catalog.assert_not_called()

    def test_images_that_cannot_be_removed(self):
        with (
            patch("os.remove", side_effect=PermissionError("images")),
            self.assertRaisesRegex(PermissionError, "images"),
        ):
            Tile.build_psf_catalog(self.tile)


class TestPsfPlots(StepCase):
    PLOTS = {
        "plot_reference": "phot.1D",
        "plot_compare": "compare",
        "plot_residuals": "residuals",
        "plot_phot2d": "phot.2D",
        "plot_detections": "detections",
        "plot_neighbors": "neighbors",
        "plot_morphology": "morphology",
        "plot_astrometry": "astrom",
        "plot_quality": "quality",
    }

    def test_plots(self):
        """All from files, the rows of the fit from the catalog."""
        calls, setup = MagicMock(), self.setup
        fits.writeto(self.path, np.zeros((2, 2), "f4"))
        table = fits.BinTableHDU(header=fits.Header({"PSFZP": 24.9}))
        path = setup.path_coadd_psf_sources
        fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)
        calls.read_catalog.return_value = [1, 2, 3]
        calls.read_background.return_value = {"FWHMPIX": 2.4}, None, None
        self.patch("detection", read_background=calls.read_background)
        self.patch("psfinputs", psf_inputs=calls.psf_inputs)
        self.patch("psfmix", read_mix=calls.read_mix)
        self.patch("psfrows", read_reference=calls.read_reference)
        readers = ("read_catalog", "read_gaia", "read_residuals", "read_sources")
        for n in (*readers, "fitted_rows", *self.PLOTS):
            self.patch("psfqc", **{n: getattr(calls, n)})
        Tile.plot_qc_psf_photometry(self.tile)
        args = calls.fitted_rows.call_args[0]
        catalog, sources = (
            f.return_value for f in (calls.read_catalog, calls.read_sources)
        )
        self.assertEqual(args[:3], (path, catalog, sources))
        calls.read_sources.assert_called_once_with(setup.path_coadd_sources)
        # share and calibrators of the fit, from the file of as many rows
        calls.read_residuals.assert_called_once_with(setup.path_coadd_psf_qc, 3)
        fitted, kept = calls.fitted_rows.return_value, calls.read_residuals.return_value
        for name, kind in self.PLOTS.items():
            kwargs = getattr(calls, name).call_args[1]
            path = f"{setup.folders['qc_photometry']}{setup.name}.psf.{kind}.pdf"
            self.assertEqual(kwargs["path"], path)
            self.assertIs(kwargs.get("fitted", fitted), fitted)
            self.assertIs(kwargs.get("catalog", catalog), catalog)
            self.assertIs(kwargs.get("share", kept.share), kept.share)
        for name in ("plot_phot2d", "plot_neighbors"):
            self.assertIs(getattr(calls, name).call_args[1]["share"], kept.share)
        kwargs = calls.plot_neighbors.call_args[1]
        self.assertIs(kwargs["calibrators"], kept.calibrators)
        self.assertEqual(kwargs["fwhm"], 2.4)


class TestStatus(StepCase):
    """The real steps and status file of a pipeline."""

    def pipeline(self, tile) -> Pipeline:
        """As ``Pipeline(setup)``, without the test of SExtractor."""
        pipeline = Pipeline.__new__(Pipeline)
        pipeline.setup, pipeline.status = self.setup, PipelineStatus()
        pipeline.path_status = os.path.join(self.setup.folders["temp"], "status.p")
        if os.path.exists(pipeline.path_status):
            pipeline.status.load(pipeline.path_status)
        p = patch.object(Pipeline, "tile", tile)
        p.start()
        self.addCleanup(p.stop)
        return pipeline

    def test_plot_that_fails(self):
        """It stops the run; the next run makes the plots and no new fit."""
        tile = Mock()
        tile.plot_qc_psf_photometry.side_effect = ValueError("plot")
        for run in range(2):
            pipeline = self.pipeline(tile)
            self.assertEqual(pipeline.status.psf_photometry_tile, run == 1)
            pipeline.psf_photometry_tile()
            with self.assertRaisesRegex(ValueError, "plot"):
                pipeline.qc_psf_photometry_tile()
        tile.build_psf_catalog.assert_called_once()
        self.assertEqual(tile.plot_qc_psf_photometry.call_count, 2)
        self.setup.qc_plots = False
        pipeline = self.pipeline(tile)
        pipeline.qc_psf_photometry_tile()
        self.assertEqual(tile.plot_qc_psf_photometry.call_count, 2)
        self.assertTrue(pipeline.status.qc_psf_photometry_tile)


if __name__ == "__main__":
    unittest.main()

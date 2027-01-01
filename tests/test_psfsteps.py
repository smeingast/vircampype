"""Pipeline steps of the PSF photometry: what they read, their order, cleaning up."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from astropy.io import fits
from astropy.table import Table

from tests.test_cube import make_test_setup
from vircampype.fits.images.sky import Tile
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
    def test_check_at_the_start(self):
        """Without stacks a missing or damaged file stops the run before all steps."""
        stub = SimpleNamespace(setup=self.setup)
        with self.assertRaisesRegex(PipelineFileNotFoundError, "psfmix.fits"):
            Pipeline.check_psf_mix(stub)
        header = fits.Header({"TILE": self.setup.name, "NHDU": 1})
        path = self.setup.path_coadd_psfmix
        fits.PrimaryHDU(header=header).writeto(path)
        with self.assertRaisesRegex(PipelineValueError, "no CHECKSUM"):
            Pipeline.check_psf_mix(stub)
        fits.PrimaryHDU(header=header).writeto(path, checksum=True, overwrite=True)
        with self.assertRaisesRegex(PipelineValueError, "psfmix.fits: needs one table"):
            Pipeline.check_psf_mix(stub)
        os.remove(path)
        self.setup.build_stacks = True
        Pipeline.check_psf_mix(stub)
        self.setup.build_stacks = self.setup.build_psf_photometry = False
        Pipeline.check_psf_mix(stub)

    def test_from_stacks_or_kept(self):
        stub = SimpleNamespace(setup=self.setup, tile=Mock())
        stub.stacks = SimpleNamespace(paths_full=["a.stack.fits"])
        for stacks, expected in ((True, ["a.stack.fits"]), (False, None)):
            self.setup.build_stacks = stacks
            Pipeline.psf_mix_tile.__wrapped__(stub)
            stub.tile.build_psf_mix.assert_called_with(paths_stacks=expected)

        calls = Mock()
        self.patch("psfmix", check_mix=calls.check, write_mix=calls.write)
        self.patch("psfmix", mix_id=lambda path: "ID")
        self.patch("psfinputs", psf_inputs=calls.inputs)
        self.patch("psfwing", measure_wings=calls.wings)
        path = self.setup.path_coadd_psfmix
        Tile.build_psf_mix(self.tile, None)
        calls.check.assert_called_once_with(path, self.path, self.tile.paths_weights[0])
        calls.write.assert_not_called()
        Tile.build_psf_mix(self.tile, ["a.stack.fits"])
        calls.check.assert_called_once()
        calls.inputs.assert_called_once_with(self.path, ["a.stack.fits"])
        inputs, wings = calls.inputs.return_value, calls.wings.return_value
        calls.wings.assert_called_once_with(inputs, "2mass.fits")
        folder = self.setup.folders["psf"]
        calls.write.assert_called_once_with(path, inputs, folder, wings)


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
        calls.psf_inputs.assert_called_once_with(self.path, [], stacks=mix.stacks)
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

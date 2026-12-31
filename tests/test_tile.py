"""The tile image is in the primary, its weight in <name>.weight.fits: Tile reads the
primary, SExtractor gets [0] and the weight file."""

import os
import sys
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

import numpy as np
from astropy.io import fits

from tests.test_cube import make_test_setup
from tests.test_sdpcheck import make_products
from tests.test_sextractor_presets import _fwhm_table, _write_ldac
from vircampype.fits.images.sky import SkyImagesResampled, Stacks, Tile
from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools.astromatic import AstromaticSetup
from vircampype.tools.productmeta import set_cards
from vircampype.tools.satmap import SATURATION_FRACTION


class TestTile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.setup = make_test_setup(self._tmp.name)
        self.path = self.setup.path_coadd

    def _make_tile(self):
        paths = make_products(
            folder=self.setup.folders["tile"], name=self.setup.name, final=False
        )
        self.assertEqual(os.path.abspath(paths["tile"]), os.path.abspath(self.path))
        return Tile(setup=self.setup, file_paths=self.path)

    def test_tile_reads_primary(self):
        tile = self._make_tile()
        self.assertEqual(tile.iter_data_hdu, [range(0, 1)])
        self.assertEqual(tile.n_data_hdu, [1])
        self.assertEqual(tile.headers_data[0][0]["BUNIT"], "adu")
        self.assertEqual(tile.headers_primary[0]["OBJECT"], "TINY")

    def test_tile_with_provenance_extension(self):
        paths = make_products(
            folder=self.setup.folders["tile"],
            name=self.setup.name,
            final=False,
            prov_extension=True,
        )
        tile = Tile(setup=self.setup, file_paths=paths["tile"])
        self.assertEqual(tile.iter_data_hdu, [range(0, 1)])
        self.assertEqual(tile.headers_data[0][0]["BUNIT"], "adu")

    def test_tile_sextractor_paths(self):
        tile = self._make_tile()
        weight = self.path.removesuffix(".fits") + ".weight.fits"
        self.assertEqual(tile.paths_sextractor, [self.path + "[0]"])
        self.assertEqual(tile.paths_sextractor_weights, [weight])
        self.assertEqual(weight, self.setup.path_coadd_weight)

    def test_tile_sextractor_command(self):
        tile = self._make_tile()
        path_map = self.path.removesuffix(".fits") + ".satmap.fits"
        set_cards(self.path, [("GAINREF", 50.0, "Gain at R")])
        with patch.object(
            AstromaticSetup,
            "bin",
            new_callable=PropertyMock,
            return_value=sys.executable,
        ):
            with self.assertRaisesRegex(PipelineFileNotFoundError, "Saturation map"):
                tile.sextractor(preset="full", return_cmds=True, silent=True)
        fits.PrimaryHDU(np.zeros((8, 8), np.uint8)).writeto(path_map)
        _write_ldac(tile.paths_source_tables(preset="fwhm")[0], _fwhm_table([4.0], [0]))
        with patch.object(
            AstromaticSetup,
            "bin",
            new_callable=PropertyMock,
            return_value=sys.executable,
        ):
            cmd = tile.sextractor(preset="full", return_cmds=True, silent=True)[0]
        # Dual-image run: detection on D, measurement on the tile primary
        self.assertIn(f" {self.setup.path_coadd_det},{self.path}[0] ", cmd)
        self.assertIn(f"-WEIGHT_IMAGE {self.setup.path_coadd_weight} ", cmd)
        self.assertIn(f"-FLAG_IMAGE {path_map} -FLAG_TYPE MAX ", cmd)
        self.assertEqual(cmd.count("-FLAG_IMAGE "), 1)  # not also from the preset
        self.assertEqual(cmd.count("-FLAG_TYPE "), 1)

    def test_mef_tile_fails_loud(self):
        os.makedirs(self.setup.folders["tile"], exist_ok=True)
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.ImageHDU(np.ones((8, 8), np.float32), name="SCI"),
                fits.ImageHDU(np.ones((8, 8), np.float32), name="CONF"),
            ]
        ).writeto(self.path)
        tile = Tile(setup=self.setup, file_paths=self.path)
        with self.assertRaises(PipelineValueError) as ctx:
            tile.iter_data_hdu
        self.assertIn("tile", str(ctx.exception))

    def test_stacks_paths_unchanged(self):
        paths = [f"{self.setup.folders['stacks']}stack_{i}.fits" for i in (1, 2)]
        stacks = Stacks(setup=self.setup, file_paths=paths)
        self.assertEqual(stacks.paths_sextractor, stacks.paths_full)


class TestSaturationMapPaths(unittest.TestCase):
    """Builders and FLAG_IMAGE readers use the same map names; pawprint maps are
    rebuilt only when missing or older than their image."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.setup = make_test_setup(self._tmp.name, build_stacks=True)

    def test_map_names(self):
        tile = Tile(setup=self.setup, file_paths=self.setup.path_coadd)
        self.assertEqual(
            tile.paths_saturation_maps,
            [self.setup.path_coadd.removesuffix(".fits") + ".satmap.fits"],
        )
        path_stack = f"{self.setup.folders['stacks']}{self.setup.name}_01.stack.fits"
        stacks = Stacks(setup=self.setup, file_paths=[path_stack])
        self.assertEqual(
            stacks.paths_saturation_maps,
            [path_stack.removesuffix(".fits") + ".satmap.fits"],
        )
        path_paw = f"{self.setup.folders['resampled']}paw.proc.final.resamp.fits"
        paw = SkyImagesResampled(setup=self.setup, file_paths=[path_paw])
        self.assertEqual(
            paw.paths_saturation_maps,
            [f"{self.setup.folders['statistics']}paw.proc.final.resamp.satmap.fits"],
        )

    def test_pawprint_map_rebuilt_when_older_than_image(self):
        os.makedirs(self.setup.folders["resampled"], exist_ok=True)
        os.makedirs(self.setup.folders["statistics"], exist_ok=True)
        path_paw = f"{self.setup.folders['resampled']}paw.resamp.fits"
        fits.PrimaryHDU().writeto(path_paw)
        paw = SkyImagesResampled(setup=self.setup, file_paths=[path_paw])
        path_map = paw.paths_saturation_maps[0]
        hdu_map = fits.PrimaryHDU()
        hdu_map.header["SATFRAC"] = SATURATION_FRACTION
        hdu_map.writeto(path_map)
        t_image = os.path.getmtime(path_paw)
        target = "vircampype.tools.satmap.build_pawprint_saturation_map"
        for t_map, rebuilt in ((t_image - 100, True), (t_image + 100, False)):
            os.utime(path_map, (t_map, t_map))
            with patch(target, return_value=0) as build:
                paw.build_saturation_maps()
            self.assertEqual(build.called, rebuilt)
        # Rebuilt when weight is newer than map even if image is older
        path_weight = path_paw.replace(".fits", ".weight.fits")
        fits.PrimaryHDU().writeto(path_weight)
        os.utime(path_map, (t_image + 100, t_image + 100))
        os.utime(path_weight, (t_image + 200, t_image + 200))
        with patch(target, return_value=0) as build:
            paw.build_saturation_maps()
        self.assertTrue(build.called)
        # Rebuilt when made with another saturation level, even if newer than both
        fits.setval(path_map, "SATFRAC", value=0.95)
        os.utime(path_map, (t_image + 300, t_image + 300))
        with patch(target, return_value=0) as build:
            paw.build_saturation_maps()
        self.assertTrue(build.called)
        os.remove(path_map)
        with patch(target, return_value=0) as build:
            paw.build_saturation_maps()
        self.assertTrue(build.called)


class TestStacksLayout(unittest.TestCase):
    """The S1 stack MEF (16 extensions) and its S2 weight next to it."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.setup = make_test_setup(self._tmp.name, build_stacks=True)
        self.paths = make_products(
            folder=self.setup.folders["stacks"],
            name=self.setup.name,
            n_stacks=1,
            final=False,
        )
        self.stacks = Stacks(setup=self.setup, file_paths=self.paths["stacks"])

    def test_iter_data_hdu(self):
        self.assertEqual(self.stacks.iter_data_hdu, [range(1, 17)])

    def test_sextractor_paths(self):
        self.assertEqual(self.stacks.paths_sextractor, self.stacks.paths_full)
        self.assertEqual(self.stacks.paths_sextractor_weights, self.paths["weights"])

    def test_master_weight_is_stack_weight(self):
        weight = self.stacks.get_master_weight_global()
        self.assertEqual(weight.paths_full, self.paths["weights"])


if __name__ == "__main__":
    unittest.main()

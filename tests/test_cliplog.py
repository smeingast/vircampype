"""Clip log of the coadd of the tile (``SkyImagesResampled.build_tile``), with SWarp."""

import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from astropy.io import fits

from tests.test_cube import make_test_setup
from tests.test_pawprints import EARLIER, _write_resampled
from tests.test_sdpcheck import WCS
from vircampype.fits.images import sky
from vircampype.fits.images.sky import SkyImagesResampled
from vircampype.pipeline.errors import PipelineError
from vircampype.tools.psfinputs import detector_hdus

# exposure (number of the file in the input list), detector, row, column: one bad pixel
SPIKES = {(2, 1, 5, 20), (1, 7, 30, 14), (4, 16, 0, 31)}


@unittest.skipUnless(shutil.which("swarp"), "needs SWarp")
class TestClipLog(unittest.TestCase):
    """Four exposures of 16 detectors with 32 x 32 px."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.setup = setup = make_test_setup(
            tmp.name,
            local_cache_dir=os.path.join(tmp.name, "cache"),
            swarp_post_sleep=0,
            silent=True,
        )
        background = mock.Mock(return_value=(0.0, 1.0, 0.0))  # needs a larger tile
        p = mock.patch.object(sky, "background_statistics", background)
        p.start()
        self.addCleanup(p.stop)
        paths = []
        for i in (3, 1, 4, 2):
            cards = {"stamp": f"2019-03-27_09-0{i}", "arcfile": f"VCAM.{i}.fits"}
            path, _ = _write_resampled(setup.folders["resampled"], **EARLIER | cards)
            paths.append(path)
        self.images = SkyImagesResampled(setup=setup, file_paths=paths)
        for number, detector, row, column in SPIKES:
            path = self.images.paths_tile_inputs[number - 1]
            with fits.open(path, mode="update") as f:
                f[detector].data[row, column] = 1e5
        header = fits.Header(WCS)
        header["CRPIX1"] = header["CRPIX2"] = 16.5
        header["NAXIS"], header["NAXIS1"], header["NAXIS2"] = 2, 152, 152
        header.totextfile(setup.path_coadd_header)

    def test_log_and_exposures_have_the_same_order(self):
        """Every line is a bad pixel of the detector that its input number gives in the
        list of the PSF."""
        self.images.build_tile()
        lines = np.loadtxt(self.setup.path_coadd_cliplog, ndmin=2)
        paths = self.images.paths_tile_inputs
        tile = fits.getheader(self.setup.path_coadd)
        detectors = detector_hdus(paths, tile, "Ks", paths)
        self.assertEqual(len(detectors), 64)
        found = set()
        for k, x, y in lines[:, :3].astype(int).tolist():
            s = detectors[k]
            found.add((s.exposure, s.detector, y - 1 - s.y0, x - 1 - s.x0))
        self.assertEqual(found, SPIKES)
        cache = os.listdir(self.setup.local_cache_dir)
        self.assertEqual([f for f in cache if f.startswith("swarp_clip")], [])

    def test_tile_without_log_is_made_again(self):
        self.images.build_tile()
        with mock.patch.object(sky, "run_command_shell") as run:
            self.images.build_tile()
            run.assert_not_called()
        os.remove(self.setup.path_coadd_cliplog)
        self.images.build_tile()
        self.assertTrue(os.path.isfile(self.setup.path_coadd_cliplog))

    def test_old_tile_that_cannot_be_removed(self):
        """The run stops, and weight and log stay those of the old image."""
        self.images.build_tile()
        setup, remove = self.setup, os.remove
        paths = (setup.path_coadd, setup.path_coadd_weight, setup.path_coadd_cliplog)
        before = [os.stat(p).st_ino for p in paths]

        def locked(path, *args, **kwargs):
            if path == setup.path_coadd:
                raise PermissionError(f"locked: {path}")
            remove(path, *args, **kwargs)

        setup.overwrite = True
        with (
            mock.patch("os.remove", locked),
            self.assertRaisesRegex(PermissionError, "locked"),
        ):
            self.images.build_tile()
        self.assertEqual([os.stat(p).st_ino for p in paths], before)
        self.images.build_tile()
        self.assertFalse(set(before) & {os.stat(p).st_ino for p in paths})

    def test_no_log_of_swarp(self):
        """The tile is not written without it."""

        def run(*args, **kwargs):
            out = _run(*args, **kwargs)
            log = kwargs["cmd"].split("-CLIP_LOGNAME ")[1].split()[0]
            os.remove(log)
            return out

        _run = sky.run_command_shell
        with (
            mock.patch.object(sky, "run_command_shell", side_effect=run),
            self.assertRaisesRegex(PipelineError, "no clip log"),
        ):
            self.images.build_tile()
        self.assertFalse(os.path.exists(self.setup.path_coadd))


if __name__ == "__main__":
    unittest.main()

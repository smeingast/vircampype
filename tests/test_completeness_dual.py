"""Completeness runs detect dual-image like the tile catalog: D and RMS cut from the
frozen tile detection background at the sub-tile origin; temporaries removed."""

import os
import sys
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

import numpy as np
from astropy.io import fits
from astropy.table import Table

from tests.test_cube import make_test_setup
from tests.test_detection import _header, _scene
from tests.test_sextractor_presets import _write_ldac
from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools import completeness
from vircampype.tools.astromatic import AstromaticSetup
from vircampype.tools.detection import build_background, dual_options, model_cutout


class TestCompletenessDual(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name
        self.setup = make_test_setup(self.dir, completeness_iterations=2)
        patcher = patch.object(
            AstromaticSetup,
            "bin",
            new_callable=PropertyMock,
            return_value=sys.executable,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        image, weight, satmap, _, _ = _scene(ny=300, nx=260, seed=8)
        self.image, self.weight = image, weight
        paths = [os.path.join(self.dir, n) for n in ("t.fits", "t.w.fits", "t.s.fits")]
        fits.PrimaryHDU(image, header=_header(300, 260)).writeto(paths[0])
        fits.PrimaryHDU(weight).writeto(paths[1])
        fits.PrimaryHDU(satmap).writeto(paths[2])
        self.background = os.path.join(self.dir, "t.background.fits")
        build_background(*paths, self.background, 3.0, 0.9)
        # sub-tile at (x0, y0) as written by tile_fits
        self.x0, self.y0 = 60, 110
        sl = np.s_[self.y0 : self.y0 + 150, self.x0 : self.x0 + 180]
        sub = os.path.join(self.dir, "sub")
        os.makedirs(sub)
        hdr = _header(300, 260)
        hdr["TIL_X0"], hdr["TIL_Y0"] = self.x0, self.y0
        self.sub_image = os.path.join(sub, "comp.fits")
        self.sub_weight = os.path.join(sub, "comp.weight.fits")
        fits.PrimaryHDU(image[sl], header=hdr).writeto(self.sub_image)
        fits.PrimaryHDU(weight[sl], header=hdr).writeto(self.sub_weight)
        self.sl = sl

    def test_dual_commands_and_cleanup(self):
        cmds, dets = [], []

        def fake_run(cmd, **kwargs):
            cmds.append(cmd)
            if "-IMAGE_NAME " in cmd:  # SkyMaker: an empty sky
                path = cmd.split("-IMAGE_NAME ")[1].split(" ")[0]
                fits.PrimaryHDU(np.zeros((150, 180), np.float32)).writeto(path)
                return "", ""
            det_path, img_path = cmd.split(" -STARNNW_NAME ")[0].split()[-1].split(",")
            dets.append((fits.getdata(det_path), fits.getdata(img_path)))
            path_cat = cmd.split("-CATALOG_NAME ")[1].split(" ")[0]
            t = Table({"XWIN_IMAGE": [10.0], "YWIN_IMAGE": [10.0]})
            _write_ldac(path_cat, t)
            return "", ""

        info = {
            "image": self.sub_image,
            "weight": self.sub_weight,
            "psf_model": "psf",
            "grid_index": (0, 0),
        }
        with (
            patch.object(completeness, "run_command_shell", fake_run),
            patch.object(completeness, "_psfex_to_fits", return_value="psf.fits"),
        ):
            completeness.measure_completeness(
                info,
                self.setup,
                iterations=2,
                n_stars=20,
                background_path=self.background,
            )
        sex = [c for c in cmds if "-CATALOG_NAME " in c]
        self.assertEqual(len(sex), 3)  # original + 2 iterations
        base = self.sub_image.removesuffix(".fits")
        rms = base + ".det.rms.fits"
        for cmd in sex:
            self.assertIn(f" {base}.det.fits,", cmd)
            self.assertTrue(cmd.endswith(" " + dual_options(rms, self.sub_weight)))
        # D = image - M at the sub-tile offset (frozen tile model), 0 where invalid
        m, _ = model_cutout(self.background, (300, 260))
        d, img = dets[0]
        good = (self.weight[self.sl] > 0) & np.isfinite(img)
        np.testing.assert_array_equal(d[good], (img - m[self.sl])[good])
        self.assertTrue(np.all(d[~good] == 0))
        # every temporary removed
        left = set(os.listdir(os.path.dirname(self.sub_image)))
        self.assertEqual(left, {"comp.fits", "comp.weight.fits"})

    def test_cleanup_after_error_mid_loop(self):
        n_sex = []

        def fake_run(cmd, **kwargs):
            if "-IMAGE_NAME " in cmd:
                path = cmd.split("-IMAGE_NAME ")[1].split(" ")[0]
                fits.PrimaryHDU(np.zeros((150, 180), np.float32)).writeto(path)
                return "", ""
            n_sex.append(cmd)
            if len(n_sex) == 2:  # first iteration: SExtractor fails
                raise RuntimeError("boom")
            path_cat = cmd.split("-CATALOG_NAME ")[1].split(" ")[0]
            _write_ldac(path_cat, Table({"XWIN_IMAGE": [1.0], "YWIN_IMAGE": [1.0]}))
            return "", ""

        info = {"image": self.sub_image, "weight": self.sub_weight, "psf_model": "p"}
        with (
            patch.object(completeness, "run_command_shell", fake_run),
            patch.object(completeness, "_psfex_to_fits", return_value="psf.fits"),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            completeness.measure_completeness(
                info,
                self.setup,
                iterations=2,
                n_stars=20,
                background_path=self.background,
            )
        self.assertEqual(len(n_sex), 2)
        left = set(os.listdir(os.path.dirname(self.sub_image)))
        self.assertEqual(left, {"comp.fits", "comp.weight.fits"})

    def test_weight_and_background_required(self):
        info = {"image": self.sub_image, "weight": None, "psf_model": "psf"}
        with self.assertRaisesRegex(PipelineValueError, "no weight"):
            completeness.measure_completeness(
                info, self.setup, background_path=self.background
            )
        info["weight"] = self.sub_weight
        with self.assertRaisesRegex(PipelineValueError, "no detection background"):
            completeness.measure_completeness(info, self.setup)


if __name__ == "__main__":
    unittest.main()

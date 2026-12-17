"""Detection background of the tile (tools/detection.py, algorithm v3.2): helpers,
model, noise factor, product and detection images on synthetic data."""

import math
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools import detection as det

SIGFAC = 0.9


def _header(ny: int, nx: int) -> fits.Header:
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "RA---ZEA", "DEC--ZEA"
    h["CRVAL1"], h["CRVAL2"] = 285.46, -36.99
    h["CRPIX1"], h["CRPIX2"] = nx / 2 + 0.5, ny / 2 + 0.5
    h["CD1_1"], h["CD1_2"] = -3.1653e-05, -8.7014e-05
    h["CD2_1"], h["CD2_2"] = -8.7014e-05, 3.1653e-05
    h["GAINREF"] = (75.0, "Gain at R")
    h["SATURATE"] = 30000.0
    return h


def _gauss_star(shape, x, y, sigma, peak):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return peak * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))


def _write(path, data, header=None):
    fits.PrimaryHDU(data, header=header).writeto(path, overwrite=True)


class _Files(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name

    def p(self, name):
        return os.path.join(self.dir, name)

    def write_tile(self, image, weight, satmap):
        ny, nx = image.shape
        paths = self.p("tile.fits"), self.p("tile.weight.fits"), self.p("tile.sat.fits")
        _write(paths[0], image.astype(np.float32), _header(ny, nx))
        _write(paths[1], weight.astype(np.float32))
        _write(paths[2], satmap.astype(np.uint8))
        return paths

    def build(self, image, weight, satmap, fwhm=3.0, sigfac=SIGFAC, name="bg.fits"):
        pi, pw, ps = self.write_tile(image, weight, satmap)
        out = self.p(name)
        det.build_background(pi, pw, ps, out, fwhm, sigfac)
        return out


# --------------------------------------------------------------------------- #
class TestHelpers(unittest.TestCase):
    def test_grow_equals_disk_dilation(self):
        rng = np.random.default_rng(1)
        mask = rng.random((120, 90)) > 0.998
        mask[0, 0] = mask[-1, 50] = True  # seeds on the border
        for r in (3, 15):
            ref = ndimage.binary_dilation(mask, det._disk(r))
            np.testing.assert_array_equal(det.grow(mask, r), ref)

    def test_grow_empty_mask(self):
        # scipy's EDT on a mask without seeds invents a corner disk
        empty = np.zeros((40, 30), bool)
        self.assertFalse(det.grow(empty, 15).any())
        self.assertFalse(det._grow_taxicab(empty, 10).any())

    def test_taxicab_equals_cross_iterations(self):
        rng = np.random.default_rng(2)
        mask = rng.random((100, 80)) > 0.997
        cross = ndimage.generate_binary_structure(2, 1)
        ref = ndimage.binary_dilation(mask, cross, iterations=10)
        np.testing.assert_array_equal(det._grow_taxicab(mask, 10), ref)

    def test_binned_median(self):
        arr = np.arange(20 * 12, dtype=np.float32).reshape(20, 12)
        mask = np.zeros(arr.shape, bool)
        mask[0:8, 0:8] = True  # all masked -> NaN
        mask[8:16, 0:8] = np.arange(64).reshape(8, 8) < 32  # exactly 50 % left
        mask[8:16, 8:12] = True
        out = det._binned_median(arr, mask, 8)
        self.assertEqual(out.shape, (3, 2))
        self.assertTrue(np.isnan(out[0, 0]))
        self.assertEqual(out[1, 0], np.median(arr[8:16, 0:8][~mask[8:16, 0:8]]))
        # NaN-padded edge bins: 8 x 4 (50 %) valid, 4 x 8 valid (50 %), 4 x 4 not
        self.assertEqual(out[0, 1], np.median(arr[0:8, 8:12]))
        self.assertEqual(out[2, 0], np.median(arr[16:20, 0:8]))
        self.assertTrue(np.isnan(out[2, 1]))
        self.assertTrue(np.isnan(out[1, 1]))

    def test_clipped_mode(self):
        rng = np.random.default_rng(3)
        v = rng.normal(10.0, 2.0, 20000).astype(np.float32)
        self.assertLess(abs(det.clipped_mode(v) - 10.0), 5 * 2.0 / math.sqrt(20000))
        # skewed: |mean - med| >= 0.3 sigma -> the median
        s = np.concatenate([np.zeros(600), np.full(400, 10.0), [11.0]])
        self.assertEqual(det.clipped_mode(s), np.median(s))
        self.assertTrue(np.isnan(det.clipped_mode(np.array([]))))

    def test_upsample_constant_and_cutout(self):
        g = np.full((5, 7), 3.25)
        np.testing.assert_array_equal(
            det.upsample_grid(g, 8, 0, 37, 0, 50), np.float32(3.25)
        )
        rng = np.random.default_rng(4)
        g = rng.normal(size=(6, 9))
        full = det.upsample_grid(g, 8, 0, 45, 0, 70)
        cut = det.upsample_grid(g, 8, 13, 40, 21, 66)
        np.testing.assert_array_equal(cut, full[13:40, 21:66])
        # bin centres carry the grid value (odd bin: the centre is a pixel)
        full7 = det.upsample_grid(g, 7, 0, 42, 0, 63)
        self.assertAlmostEqual(float(full7[3 * 7 + 3, 2 * 7 + 3]), g[3, 2], places=5)

    def test_noise_factor(self):
        q = np.full((6, 6), 1.0)
        qdet, sig = det._noise_factor(q)  # constant: no lower half
        self.assertEqual(sig, 0.0)
        np.testing.assert_array_equal(qdet, 1.0)
        q[:, 3:] = 2.0
        q[:, 5] = np.nan  # border meshes without q: nearest mesh with q
        q[2, 1] = np.nan  # hole: nearest, not reset to 1
        qdet, _ = det._noise_factor(q)
        np.testing.assert_array_equal(qdet[:, 5], qdet[:, 4])
        self.assertTrue((qdet[:, 5] > 1.5).all())
        self.assertEqual(qdet[2, 1], qdet[2, 0])
        self.assertTrue((qdet >= 1.0).all())
        # no mesh with q at all: 1 everywhere
        qdet, sig = det._noise_factor(np.full((4, 5), np.nan))
        np.testing.assert_array_equal(qdet, 1.0)
        self.assertEqual(sig, 0.0)


class TestMargin(unittest.TestCase):
    def _margin(self, peak, r_dil=4, sat=None, fwhm=3.0):
        shape = (101, 101)
        s1 = fwhm / 2.355
        img = _gauss_star(shape, 50, 50, s1, peak).astype(np.float32)
        good = np.ones(shape, bool)
        sw = np.ones(shape, np.float32)
        d = det._norm_dog(img, good, s1, 4 * s1)
        src = np.zeros(shape, bool)
        ok = good if sat is None else good & ~sat
        disks = {r: det._disk(r) for r in range(1, det.MARGIN_CAP + 1)}
        n = det._add_margin(src, d, 0.44 * sw, sw, ok, r_dil, disks)
        return n, src

    def test_radius_law(self):
        n, src = self._margin(15.0)  # below 20 sigma_W
        self.assertEqual((n, src.sum()), (0, 0))
        n, src = self._margin(200.0)  # 1 dex -> 3 + 10 px
        self.assertEqual(n, 1)
        self.assertEqual(src.sum(), det._disk(13).sum())
        n, src = self._margin(2000.0)  # 3 + 20 px -> cap
        self.assertEqual(src.sum(), det._disk(15).sum())

    def test_no_disk_within_source_mask_radius(self):
        n, src = self._margin(200.0, r_dil=13)
        self.assertEqual((n, src.sum()), (0, 0))

    def test_no_seeds_in_saturation_mask(self):
        sat = np.zeros((101, 101), bool)
        sat[45:56, 45:56] = True
        n, src = self._margin(2000.0, sat=sat)
        self.assertEqual((n, src.sum()), (0, 0))


# --------------------------------------------------------------------------- #
def _scene(ny=1500, nx=1000, seed=5):
    """Sky + 300 px nebula wave + stars + saturated blob, noise from the weight;
    zero-weight border, one NaN pixel with W > 0, one fully masked block."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:ny, :nx]
    weight = np.full((ny, nx), 4.0, np.float32)
    weight[:, :40] = 0.0  # zero-weight border
    weight[700:, 500:] = 2.0  # different depth
    sigma = (SIGFAC / np.sqrt(np.where(weight > 0, weight, 1))).astype(np.float32)
    truth = 100.0 + 2.0 * np.sin(2 * np.pi * xx / 300) * np.cos(2 * np.pi * yy / 300)
    image = truth + rng.normal(size=(ny, nx)) * sigma
    s1 = 3.0 / 2.355
    for _ in range(150):  # stars in the upper half only
        x, y = rng.uniform(60, nx - 20), rng.uniform(20, ny // 2 - 20)
        peak = 10 ** rng.uniform(0, 3) * 0.45
        ix, iy = int(x), int(y)
        sl = np.s_[iy - 15 : iy + 16, ix - 15 : ix + 16]
        image[sl] += _gauss_star(image.shape, x, y, s1, peak)[sl]
    satmap = np.zeros((ny, nx), np.uint8)
    blob = np.s_[ny // 5 : ny // 5 + 10, nx // 3 : nx // 3 + 10]
    image[blob] = 5e4  # saturated blob
    satmap[blob] = 1
    block = np.s_[2 * ny // 3 : 2 * ny // 3 + 40, nx // 5 : nx // 5 + 40]
    satmap[block] = 1  # block masked through every fine bin
    image[block] = 5e4
    image[ny // 2 + 50, nx // 2 + 50] = np.nan  # NaN pixel with W > 0
    image[weight <= 0] = 0.0
    return image.astype(np.float32), weight, satmap, truth, sigma


class TestBuild(_Files):
    @classmethod
    def setUpClass(cls):
        cls.scene = _scene()

    def test_model_and_detection_images(self):
        image, weight, satmap, truth, sigma = self.scene
        out = self.build(image, weight, satmap)
        h0, m8, qdet = det.read_background(out, parent_shape=image.shape)
        self.assertEqual(m8.shape, (188, 125))
        self.assertEqual(qdet.shape, (24, 16))
        self.assertTrue(np.isfinite(m8).all() and (m8 != 0).all())
        m, q = det.model_cutout(out, image.shape)
        # bias and percentiles in the source-free lower half, away from the masks
        err = (m - truth) / sigma
        clean = (weight > 0) & ~det.grow(satmap > 0, 64)
        clean[: image.shape[0] // 2 + 20] = False
        clean[:, :48] = False
        self.assertLess(abs(np.median(err[clean])), 0.05)
        # (tail: bins filled from the 64 px level, which cannot follow the wave)
        self.assertLess(np.percentile(np.abs(err[clean]), 95), 0.25)
        self.assertLess(np.percentile(np.abs(err[clean]), 99), 0.75)
        # the masked block carries the coarse sky (no hole, no zero)
        # the masked block (and its grown margin) takes the coarse sky: no hole, no
        # zero, within the sky + nebula range around it
        block, around = np.s_[985:1055, 185:255], np.s_[872:1168, 72:368]
        self.assertGreater(m[block].min(), truth[around].min())
        self.assertLess(m[block].max(), truth[around].max())
        d, rms = det.detection_arrays(image, weight, m, q, SIGFAC)
        good = (weight > 0) & np.isfinite(image)
        self.assertLess(abs(np.median(d[good] / sigma[good])), 0.05)
        # the NaN pixel is invalid and does not spread
        self.assertEqual((d[800, 550], rms[800, 550]), (0.0, np.float32(1e30)))
        self.assertTrue(np.all(rms[799:802, 549:552][[0, 2], :] < 1e29))
        self.assertTrue(np.all(np.isfinite(d)))
        self.assertTrue(np.all(rms[:, :40] == np.float32(1e30)))
        self.assertTrue(np.all(rms[good] < 1e29))
        self.assertEqual(h0["DETALGO"], "v3.2")
        self.assertAlmostEqual(h0["SIGFAC"], SIGFAC)
        # DoG noise of white noise: sum of the squared DoG kernel
        s1, s2 = 3.0 / 2.355, 4 * 3.0 / 2.355
        k_white = math.sqrt(
            1 / (4 * math.pi * s1**2)
            + 1 / (4 * math.pi * s2**2)
            - 1 / (math.pi * (s1**2 + s2**2))
        )
        self.assertLess(abs(h0["DOGK"] - k_white), 0.03)

    def test_strip_seams(self):
        image, weight, satmap, _, _ = self.scene
        grids = []
        for strip, name in ((512, "a.fits"), (4096, "b.fits")):
            with (
                patch.object(det, "STRIP", strip),
                patch.object(det, "_dog_noise_factor", return_value=0.45),
            ):
                out = self.build(image, weight, satmap, name=name)
            grids.append(det.read_background(out)[1:])
        np.testing.assert_array_equal(grids[0][0], grids[1][0])
        np.testing.assert_array_equal(grids[0][1], grids[1][1])

    def test_invalid_inputs_raise(self):
        image, weight, satmap, _, _ = self.scene
        for fwhm, sigfac in ((0.0, SIGFAC), (3.0, np.nan), (-1.0, SIGFAC)):
            with self.assertRaises(PipelineValueError):
                self.build(image, weight, satmap, fwhm=fwhm, sigfac=sigfac)
        pi, pw, ps = self.write_tile(image, weight, satmap)
        _write(ps, satmap[:-1])
        with self.assertRaisesRegex(PipelineValueError, "does not match the shape"):
            det.build_background(pi, pw, ps, self.p("x.fits"), 3.0, SIGFAC)

    def test_no_valid_pixels_raises(self):
        image, _, satmap, _, _ = self.scene
        with self.assertRaises(PipelineValueError):
            self.build(image[:200, :300], np.zeros((200, 300)), satmap[:200, :300])
        self.assertFalse(os.path.exists(self.p("bg.fits")))


class TestNoiseFactor(_Files):
    def test_white_noise_and_quadrant(self):
        ny, nx = 768, 700
        rng = np.random.default_rng(6)
        weight = np.full((ny, nx), 4.0, np.float32)
        weight[:, nx - 40 :] = 0.0  # last mesh column: 20/60 px valid, no q
        sigma = SIGFAC / 2.0
        fac = np.ones((ny, nx), np.float32)
        fac[384:, 384:] = 1.5  # mesh-aligned quadrant
        image = 50.0 + rng.normal(size=(ny, nx)) * sigma * fac
        satmap = np.zeros((ny, nx), np.uint8)
        satmap[520:560, 520:560] = 1  # covered mesh (8, 8) without usable pixels
        out = self.build(image.astype(np.float32), weight, satmap)
        _, _, qdet = det.read_background(out)
        interior_one = qdet[:5, :5]
        self.assertGreaterEqual(np.mean(qdet[:6, :10] == 1.0), 0.9)
        self.assertTrue(np.all(interior_one == 1.0))
        quad = qdet[7:12, 7:10]  # interior of the noisy quadrant
        self.assertLess(np.abs(quad - 1.5).max(), 0.1)
        self.assertLess(abs(qdet[8, 8] - 1.5), 0.1)  # nearest mesh with q
        # meshes without q (tile border) take the nearest mesh with q
        np.testing.assert_array_equal(qdet[:, 10], qdet[:, 9])
        m, q = det.model_cutout(out, (ny, nx))
        _, rms = det.detection_arrays(image, weight, m, q, SIGFAC)
        x = nx - 45  # valid pixel inside the border mesh, next to q ~ 1.5
        ratio = rms[600, x] / np.float32(sigma)
        self.assertAlmostEqual(float(ratio), float(q[600, x]), places=5)
        self.assertGreater(ratio, 1.05)


# --------------------------------------------------------------------------- #
class TestProduct(_Files):
    def setUp(self):
        super().setUp()
        image, weight, satmap, _, _ = _scene(ny=300, nx=260, seed=7)
        self.image, self.weight = image, weight
        self.out = self.build(image, weight, satmap)

    def test_layout_and_wcs(self):
        with fits.open(self.out) as hdul:
            self.assertEqual(
                [h.name for h in hdul], ["PRIMARY", "BACKGROUND", "NOISEFAC"]
            )
            h0 = hdul[0].header
            for key in (
                "TILE",
                "TILENX",
                "TILENY",
                "DETALGO",
                "SIGFAC",
                "FWHMPIX",
                "DOGK",
                "SIGEMP",
                "QNSIG",
                "MASKFRAC",
            ):
                self.assertIn(key, h0)
            self.assertEqual(
                (h0["TILENX"], h0["TILENY"], h0["TILE"]), (260, 300, "tile.fits")
            )
            self.assertEqual(hdul[1].data.shape, (38, 33))
            self.assertEqual(hdul[2].data.shape, (5, 5))
            self.assertEqual(hdul[1].header["BUNIT"], "adu")
            self.assertEqual(hdul[1].data.dtype, np.dtype(">f4"))
            w_tile = WCS(_header(300, 260))
            for ext, b in ((1, 8), (2, 64)):
                self.assertEqual(hdul[ext].header["GRIDSIZE"], b)
                w_grid = WCS(hdul[ext].header)
                c = (2 * b + (b - 1) / 2, 3 * b + (b - 1) / 2)  # cell (y=3, x=2)
                ra_t, dec_t = w_tile.pixel_to_world_values(*c)
                ra_g, dec_g = w_grid.pixel_to_world_values(2, 3)
                self.assertAlmostEqual(float(ra_t), float(ra_g), places=9)
                self.assertAlmostEqual(float(dec_t), float(dec_g), places=9)

    def test_mismatch_raises(self):
        with self.assertRaisesRegex(PipelineValueError, "made for a 300 x 260"):
            det.read_background(self.out, parent_shape=(300, 261))
        with self.assertRaisesRegex(PipelineValueError, "outside"):
            det.model_cutout(self.out, (100, 100), x0=200, y0=0)
        with fits.open(self.out, mode="update") as hdul:
            hdul[0].header["TILENX"] = 300
        with self.assertRaisesRegex(PipelineValueError, "grid shapes"):
            det.read_background(self.out)
        with self.assertRaises(PipelineFileNotFoundError):
            det.read_background(self.p("missing.fits"))

    def test_bad_products_rejected(self):
        def edit(ext, key, value):
            def change(hdul):
                hdul[ext].header[key] = value

            return change

        def grid(ext, value):
            def change(hdul):
                hdul[ext].data[0, 0] = value

            return change

        cases = {
            "algorithm": edit(0, "DETALGO", "v3.1"),
            "grid sizes": edit(1, "GRIDSIZE", 16),
            "noise grid size": edit(2, "GRIDSIZE", 32),
            "SIGFAC": edit(0, "SIGFAC", 0.0),
            "TILENX zero": edit(0, "TILENX", 0),
            "TILENX bool": edit(0, "TILENX", True),
            "non-finite": grid(1, np.nan),
            "non-positive": grid(2, 0.0),
        }
        for name, change in cases.items():
            with self.subTest(name):
                path = self.p("bad.fits")
                with fits.open(self.out) as hdul:
                    change(hdul)
                    hdul.writeto(path, overwrite=True)
                with self.assertRaises(PipelineValueError):
                    det.read_background(path)
        with open(self.p("junk.fits"), "w") as f:
            f.write("not a FITS file")
        with self.assertRaisesRegex(PipelineValueError, "Invalid detection"):
            det.read_background(self.p("junk.fits"))
        for shape in ((0, 10), (10, 0)):
            with self.assertRaisesRegex(PipelineValueError, "outside"):
                det.model_cutout(self.out, shape)

    def test_cutout_equals_full_window(self):
        m, q = det.model_cutout(self.out, (300, 260))
        mc, qc = det.model_cutout(self.out, (90, 70), x0=101, y0=57)
        np.testing.assert_array_equal(mc, m[57:147, 101:171])
        np.testing.assert_array_equal(qc, q[57:147, 101:171])

    def test_write_detection_images(self):
        pd, pr = self.p("d.fits"), self.p("d.rms.fits")
        with patch.object(det, "STRIP", 128):  # several strips
            det.write_detection_images(
                self.p("tile.fits"), self.p("tile.weight.fits"), self.out, pd, pr
            )
        hd = fits.getheader(pd)
        for key in ("GAINREF", "SATURATE", "CD1_1", "CRPIX2", "CTYPE1"):
            self.assertEqual(hd[key], _header(300, 260)[key])
        d, rms = fits.getdata(pd), fits.getdata(pr)
        bad = ~(self.weight > 0) | ~np.isfinite(self.image)
        self.assertTrue(np.all(d[bad] == 0) and np.all(rms[bad] == np.float32(1e30)))
        m, q = det.model_cutout(self.out, (300, 260))
        good = ~bad
        expect = np.float32(SIGFAC) / np.sqrt(self.weight[good]) * q[good]
        np.testing.assert_array_equal(rms[good], expect)
        np.testing.assert_array_equal(d[good], (self.image - m)[good])

    def test_write_detection_images_replaces_outputs(self):
        pd, pr = self.p("d.fits"), self.p("d.rms.fits")
        for path in (pd, pr):  # stale outputs (StreamingHDU would append to them)
            fits.PrimaryHDU(np.ones((3, 3), np.float32)).writeto(path)
        args = (self.p("tile.fits"), self.p("tile.weight.fits"), self.out, pd, pr)
        det.write_detection_images(*args)
        for path in (pd, pr):
            with fits.open(path) as hdul:
                self.assertEqual(len(hdul), 1)
                self.assertEqual(hdul[0].data.shape, (300, 260))
        # an error leaves no output behind
        with (
            patch.object(det, "detection_arrays", side_effect=RuntimeError("boom")),
            self.assertRaises(RuntimeError),
        ):
            det.write_detection_images(*args)
        self.assertFalse(os.path.exists(pd) or os.path.exists(pr))

    def test_context_removes_files(self):
        pd, pr = self.p("d.fits"), self.p("d.rms.fits")
        args = (self.p("tile.fits"), self.p("tile.weight.fits"), self.out, pd, pr)
        with det.detection_images(*args):
            self.assertTrue(os.path.isfile(pd) and os.path.isfile(pr))
        self.assertFalse(os.path.exists(pd) or os.path.exists(pr))
        with self.assertRaises(RuntimeError), det.detection_images(*args):
            raise RuntimeError("boom")
        self.assertFalse(os.path.exists(pd) or os.path.exists(pr))

    def test_dual_options(self):
        self.assertEqual(
            det.dual_options("r.fits", "w.fits"),
            "-WEIGHT_TYPE MAP_RMS,MAP_WEIGHT -WEIGHT_IMAGE r.fits,w.fits "
            "-RESCALE_WEIGHTS N,Y -BACK_TYPE MANUAL,AUTO -BACK_VALUE 0.0,0.0 "
            "-INTERP_TYPE ALL,ALL -INTERP_MAXXLAG 16,16 -INTERP_MAXYLAG 16,16",
        )


if __name__ == "__main__":
    unittest.main()

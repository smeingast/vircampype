"""Completeness speed-ups keep the output bitwise: star lists drawn from positions
computed once equal the 3.5.1 generator, detection_d equals the D of
detection_arrays, and per-sub-tile checkpoints restore exact results in input
order (resume after an interruption)."""

import os
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_cube import make_test_setup
from vircampype.tools import astromatic, completeness
from vircampype.tools.completeness import (
    _checkpoint_keys,
    _draw_stars,
    _generate_star_list,
    _load_checkpoint,
    _valid_positions,
    _write_checkpoint,
)
from vircampype.tools.detection import detection_arrays, detection_d


def _star_list_351(
    out_path, image_shape, n_stars, mag_range, border=30, valid_mask=None, seed=None
):
    """_generate_star_list of vircampype 3.5.1, verbatim (the reference)."""
    ny, nx = image_shape
    rng = np.random.default_rng(seed)
    if valid_mask is not None:
        bordered_mask = np.zeros_like(valid_mask)
        bordered_mask[border : ny - border, border : nx - border] = valid_mask[
            border : ny - border, border : nx - border
        ]
        valid_y, valid_x = np.where(bordered_mask)
        if len(valid_y) == 0:
            return np.empty((0, 3))
        indices = rng.integers(0, len(valid_y), size=n_stars)
        x = valid_x[indices] + 1.0 + rng.uniform(-0.5, 0.5, size=n_stars)
        y = valid_y[indices] + 1.0 + rng.uniform(-0.5, 0.5, size=n_stars)
    else:
        x = rng.uniform(border + 0.5, nx - border + 0.5, size=n_stars)
        y = rng.uniform(border + 0.5, ny - border + 0.5, size=n_stars)
    mag = rng.uniform(mag_range[0], mag_range[1], size=n_stars)
    stars = np.column_stack([x, y, mag])
    with open(out_path, "w") as f:
        for sx, sy, sm in stars:
            f.write(f"100 {sx:.3f} {sy:.3f} {sm:.4f}\n")
    return stars


class _Tmp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name
        # no Astromatic binaries needed (CI): an empty file per configured name
        bin_dir = os.path.join(self.dir, "bin")
        os.makedirs(bin_dir)

        def fake_which(name):
            path = os.path.join(bin_dir, name)
            open(path, "a").close()
            return path

        patcher = patch.object(astromatic, "which", fake_which)
        patcher.start()
        self.addCleanup(patcher.stop)


class TestStarListsBitwise(_Tmp):
    def _masks(self):
        rng = np.random.default_rng(4)
        holes = rng.random((157, 211)) > 0.3
        holes[:, :50] = False
        yield (157, 211), holes, 30
        yield (157, 211), holes, 0
        yield (40, 70), np.ones((40, 70), bool), 20  # 2 * border >= ny
        yield (90, 64), np.ones((90, 64), bool), 5
        yield (90, 64), None, 30
        yield (90, 64), np.zeros((90, 64), bool), 30

    def test_split_equals_351(self):
        ref, new = (os.path.join(self.dir, n) for n in ("ref.lis", "new.lis"))
        for shape, mask, border in self._masks():
            for seed in ([0, 0, 0], [3, 1, 24], 7):
                for path in (ref, new):
                    if os.path.exists(path):
                        os.remove(path)
                kw = dict(image_shape=shape, n_stars=137, mag_range=(15.0, 23.5))
                a = _star_list_351(ref, border=border, valid_mask=mask, seed=seed, **kw)
                b = _generate_star_list(
                    new, border=border, valid_mask=mask, seed=seed, **kw
                )
                self.assertEqual(a.tobytes(), b.tobytes())
                self.assertEqual(os.path.exists(ref), os.path.exists(new))
                if os.path.exists(ref):
                    with open(ref, "rb") as fa, open(new, "rb") as fb:
                        self.assertEqual(fa.read(), fb.read())
                # the path measure_completeness takes: positions once, draws per seed
                if mask is not None:
                    pos = _valid_positions(shape, mask, border)
                    if len(pos):
                        c = _draw_stars(
                            shape, 137, (15.0, 23.5), border, positions=pos, seed=seed
                        )
                        self.assertEqual(a.tobytes(), c.tobytes())
                    else:
                        self.assertEqual(a.shape, (0, 3))


class TestDetectionD(unittest.TestCase):
    def test_equals_detection_arrays(self):
        rng = np.random.default_rng(2)
        shape = (64, 48)
        m = rng.normal(100, 2, shape).astype(np.float32)
        q = rng.uniform(0.8, 1.2, shape).astype(np.float32)
        weight = rng.uniform(0.5, 4, shape).astype(np.float32)
        weight[0, :5] = [0.0, -1.0, np.nan, np.inf, 1e-30]
        image = rng.normal(100, 5, shape)  # float64 input
        image[1, :4] = [np.nan, np.inf, -np.inf, 1e40]  # 1e40 -> inf in float32
        image[2, 0] = -0.0
        good_w = np.isfinite(weight) & (weight > 0)
        for img in (image, image.astype(np.float32), image.astype(">f8")):
            d_ref, _ = detection_arrays(img, weight, m, q, 1.7)
            d = detection_d(img, good_w, m)
            self.assertEqual(d.dtype, np.float32)
            self.assertEqual(d.tobytes(), d_ref.tobytes())


class TestCheckpoints(_Tmp):
    def setUp(self):
        super().setUp()
        self.setup = make_test_setup(self.dir)
        self.files = {}
        for name in ("image", "weight", "psf_model", "background"):
            path = os.path.join(self.dir, f"{name}.fits")
            with open(path, "wb") as f:
                f.write(b"x" * 10)
            self.files[name] = path
        self.tile = {
            "image": self.files["image"],
            "weight": self.files["weight"],
            "psf_model": self.files["psf_model"],
            "grid_index": (1, 2),
        }
        self.kwargs = dict(
            zp=None,
            background_path=self.files["background"],
            iterations=3,
            mag_range=(15.0, 23.5),
            mag_bin=0.25,
            n_stars=60,
        )
        self.result = [
            {
                "mag_center": np.arange(3) + 0.125,
                "completeness": np.array([100.0, 1 / 3, np.nan]),
                "completeness_err": np.array([0.0, 0.1, np.nan]),
                "comp90": 21.37,
                "comp50": np.nan,
                "fit_params": None,
                "grid_index": (2, 4),
            }
        ]

    def key(self, **kw):
        return _checkpoint_keys([self.tile], self.setup, {**self.kwargs, **kw})[0]

    def test_round_trip_exact(self):
        path = os.path.join(self.dir, "a.comp.pkl")
        for result in (self.result, None):
            _write_checkpoint(path, self.key(), result)
            found, res = _load_checkpoint(path, self.key())
            self.assertTrue(found)
            self.assertEqual(pickle.dumps(res), pickle.dumps(result))
        self.assertEqual(os.listdir(self.dir).count("a.comp.pkl"), 1)

    def test_key_resolves_zp(self):
        self.assertEqual(self.key(), self.key(zp=self.setup.target_zp))
        self.assertNotEqual(self.key(), self.key(zp=self.setup.target_zp + 0.01))

    def test_setup_fields_in_key(self):
        base = self.key()
        for override in (
            {"completeness_match_radius": 1.5},
            {"completeness_tile_size_arcmin": 10.0},
            {"completeness_resolution_arcmin": 5.0},
            {"bin_sex": "sex2"},
            {"bin_skymaker": "sky2"},
            {"sex_back_size": 128},
            {"target_zp": 20.0},
        ):
            setup = make_test_setup(self.dir, **override)
            self.assertNotEqual(
                _checkpoint_keys([self.tile], setup, self.kwargs)[0], base, override
            )
        with patch("vircampype.__version__", "0.0.0"):
            self.assertNotEqual(self.key(), base)

    def test_unknown_module_pickle_is_deleted(self):
        path = os.path.join(self.dir, "a.comp.pkl")
        with open(path, "wb") as f:  # a pickle of a class from a missing module
            f.write(b"\x80\x04\x95\x14\x00\x00\x00\x00\x00\x00\x00\x8c")
            f.write(b"\x07nomodul\x94\x8c\x03Cls\x94\x93\x94.")
        self.assertEqual(_load_checkpoint(path, self.key()), (False, None))
        self.assertFalse(os.path.exists(path))

    def test_stale_or_corrupt_is_deleted(self):
        path = os.path.join(self.dir, "a.comp.pkl")
        variants = [
            dict(iterations=4),
            dict(mag_bin=0.5),
            dict(n_stars=61),
            dict(mag_range=(15.0, 23.0)),
        ]
        for kw in variants:
            _write_checkpoint(path, self.key(), self.result)
            self.assertEqual(_load_checkpoint(path, self.key(**kw)), (False, None))
            self.assertFalse(os.path.exists(path))
        for name, fpath in self.files.items():  # any input rewritten
            _write_checkpoint(path, self.key(), self.result)
            st = os.stat(fpath)
            os.utime(fpath, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
            self.assertEqual(_load_checkpoint(path, self.key()), (False, None), name)
        self.tile["grid_index"] = (2, 1)
        key_other_grid = self.key()
        self.tile["grid_index"] = (1, 2)
        self.assertNotEqual(key_other_grid, self.key())
        with open(path, "wb") as f:
            f.write(b"not a pickle")
        self.assertEqual(_load_checkpoint(path, self.key()), (False, None))
        self.assertFalse(os.path.exists(path))
        self.assertEqual(_load_checkpoint(path, self.key()), (False, None))


class TestRunCompletenessResume(_Tmp):
    """run_completeness (serial): restored sub-tiles are not measured again, results
    stay in input order, degraded results are not checkpointed."""

    def setUp(self):
        super().setUp()
        self.psf_dir = os.path.join(self.dir, "psf")
        os.makedirs(self.psf_dir)
        self.tiles = []
        for i in range(4):
            info = {"grid_index": (i, 0)}
            for name in ("image", "weight", "psf_model"):
                info[name] = os.path.join(self.dir, f"t{i}.{name}.fits")
                with open(info[name], "wb") as f:
                    f.write(b"x")
            self.tiles.append(info)
        self.background = os.path.join(self.dir, "bg.fits")
        with open(self.background, "wb") as f:
            f.write(b"x")

    def run_completeness(self, measured, degraded=(), overwrite=False):
        setup = make_test_setup(self.dir, n_jobs=1, overwrite=overwrite)

        def fake_measure(tile_info, status=None, **kwargs):
            i = tile_info["grid_index"][0]
            measured.append(i)
            if i in degraded:
                status["degraded"] = True
            return None if i == 2 else [{"grid_index": (i, 0), "v": float(i)}]

        with (
            patch.object(completeness, "read_background"),
            patch("vircampype.tools.fitstools.tile_fits", return_value=(self.tiles, 0)),
            patch.object(completeness, "build_psf_models", return_value=self.tiles),
            patch.object(completeness, "measure_completeness", fake_measure),
            patch.object(completeness.fits, "open"),
        ):
            return completeness.run_completeness(
                "tile.fits",
                "tile.weight.fits",
                setup,
                tiles_dir=self.dir,
                psf_dir=self.psf_dir,
                zp=25.0,
                background_path=self.background,
            )

    def ckpts(self):
        return sorted(f for f in os.listdir(self.psf_dir) if f.endswith(".comp.pkl"))

    def test_resume(self):
        measured = []
        first = self.run_completeness(measured, degraded=(1,))
        self.assertEqual(measured, [0, 1, 2, 3])
        self.assertEqual([r["v"] for r in first], [0.0, 1.0, 3.0])
        # the degraded sub-tile has no checkpoint; the None result has one
        self.assertEqual(len(self.ckpts()), 3)
        measured = []
        second = self.run_completeness(measured)
        self.assertEqual(measured, [1])
        self.assertEqual(second, first)
        measured = []
        self.assertEqual(self.run_completeness(measured), first)  # all restored
        self.assertEqual(measured, [])
        measured = []
        self.run_completeness(measured, overwrite=True)
        self.assertEqual(measured, [0, 1, 2, 3])

    def test_remove_checkpoints(self):
        self.run_completeness([])
        self.assertEqual(len(self.ckpts()), 4)
        part = os.path.join(self.psf_dir, "t0.image.comp.pkl.123.part")
        open(part, "wb").close()  # left by a run killed during a write
        completeness.remove_checkpoints(self.psf_dir)
        self.assertEqual(self.ckpts(), [])
        self.assertFalse(os.path.exists(part))
        completeness.remove_checkpoints(os.path.join(self.dir, "missing"))


if __name__ == "__main__":
    unittest.main()

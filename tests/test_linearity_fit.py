import unittest

import numpy as np

from vircampype.external.mmm import mmm
from vircampype.fits.images.flat import linearity_fit_points, robust_level


class TestRobustLevel(unittest.TestCase):
    def test_skewed_channel_returns_median_not_mode(self):
        rng = np.random.default_rng(0)
        # Skewed pixel distribution (gamma), mode != median, plus NaNs/outliers
        data = 20000.0 + 400.0 * rng.gamma(2.0, 1.0, size=(512, 128))
        truth = np.median(data)
        data[:5, :5] = np.nan
        data[10, :20] = 1e6
        level = robust_level(data)
        self.assertAlmostEqual(level / truth, 1.0, delta=2e-4)
        # The mode estimator is biased low for this distribution
        self.assertLess(mmm(data[np.isfinite(data)])[0], truth - 50)

    def test_all_nan(self):
        self.assertTrue(np.isnan(robust_level(np.full((4, 4), np.nan))))


class TestLinearityFitPoints(unittest.TestCase):
    def test_points_above_fraction_excluded(self):
        t = np.arange(1.0, 7.0)
        cds_sat = 40000.0 * t / (t + 1.0011)
        flux = np.array(
            [
                1000.0,
                10000.0,
                20000.0,
                0.84 * cds_sat[3],
                0.86 * cds_sat[4],
                0.95 * cds_sat[5],
            ]
        )
        mask, fb = linearity_fit_points(t, flux, 40000.0, 0.85)
        self.assertFalse(fb)
        np.testing.assert_array_equal(mask, [True, True, True, True, False, False])

    def test_fallback_to_cds_saturation_cut(self):
        t = np.arange(1.0, 7.0)
        cds_sat = 40000.0 * t / (t + 1.0011)
        flux = np.array(
            [
                1000.0,
                0.50 * cds_sat[1],
                0.90 * cds_sat[2],
                0.95 * cds_sat[3],
                0.99 * cds_sat[4],
                1.05 * cds_sat[5],
            ]
        )
        mask, fb = linearity_fit_points(t, flux, 40000.0, 0.85)
        self.assertTrue(fb)
        np.testing.assert_array_equal(mask, [True, True, True, True, True, False])

    def test_short_dit_cds_saturation_excludes_overexposed_points(self):
        # At DIT = 2 s, raw full well 24000 scales to 24000 * 2 / 3.0011 = 15994 ADU.
        # A 17000 ADU point is below unscaled 0.85 * 24000 = 20400 but saturated in CDS.
        t = np.array([1.0, 2.0, 4.0, 6.0, 8.0, 10.0])
        flux = np.array([5000.0, 17000.0, 10000.0, 12000.0, 14000.0, 15000.0])
        mask, fb = linearity_fit_points(t, flux, 24000.0, 0.85)
        self.assertFalse(fb)
        self.assertFalse(mask[1])


class TestRawSaturationAndMissingLinearity(unittest.TestCase):
    def test_raw_saturation_limit_respects_cds_and_turnover(self):
        from vircampype.tools.mathtools import raw_saturation_limit

        # Detector 5 at DIT = 1.0011 s: CDS ceiling is half of 24000, with 3% margin
        lim_lin = raw_saturation_limit(24000.0, 1.0011, [0.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(lim_lin, 0.97 * 12000.0, places=3)

        # Strongly sublinear channel whose turnover sits below the CDS ceiling
        coeff_sub = [0.0, 1.0, -2e-5, -1e-10]
        lim_turn = raw_saturation_limit(33000.0, 2.0, [coeff_sub])
        self.assertLess(lim_turn, 0.97 * 33000.0 * 2.0 / 3.0011)

    def test_empty_fits_files_read_sequence_does_not_loop(self):
        import tempfile

        from tests.test_cube import make_test_setup
        from vircampype.fits.tables.linearity import MasterLinearity

        with tempfile.TemporaryDirectory() as d:
            setup = make_test_setup(d)
            empty = MasterLinearity(setup=setup, file_paths=[])
            self.assertEqual(empty._read_sequence_from_data_headers("TEST"), [])

    def test_missing_master_linearity_raises_immediately(self):
        import tempfile
        from unittest.mock import patch

        from tests.test_cube import make_test_setup
        from vircampype.fits.images.common import FitsImages
        from vircampype.fits.tables.linearity import MasterLinearity
        from vircampype.pipeline.errors import PipelineFileNotFoundError

        with tempfile.TemporaryDirectory() as d:
            setup = make_test_setup(d)
            imgs = FitsImages(setup=setup, file_paths=[])
            empty_lin = MasterLinearity(setup=setup, file_paths=[])

            class _FakeTables:
                linearity = empty_lin

            with patch.object(imgs, "get_master_tables", return_value=_FakeTables()):
                with self.assertRaises(PipelineFileNotFoundError):
                    imgs.get_master_linearity()

    def test_twilight_flat_masks_short_dit_cds_saturation_before_linearization(self):
        import tempfile
        from unittest.mock import patch

        from astropy.time import Time

        from tests.test_cube import make_test_setup
        from vircampype.data.cube import ImageCube
        from vircampype.fits.images.flat import FlatTwilight

        with tempfile.TemporaryDirectory() as d:
            setup = make_test_setup(d)
            setup.qc_plots = False
            setup.flat_n_min = 3
            setup.flat_min_flux = 500.0
            setup.saturation_override = {1: 24000.0}

            # 4 twilight frames at DIT=1.0011 s (CDS ceiling = 12000, 0.97*12000 = 11640):
            # plane 0 is >50% saturated (12500 ADU -> discarded cleanly, no NaN header crash);
            # planes 1-3 are clean (8000, 7000, 6000 ADU) with a 1.1x bright half on cols[:32]
            ny, nx = 64, 64
            coeff = [0.0, 1.0, -5e-6, -1e-11]
            kk = 1.0011 / 1.0011
            f = (1 + kk) ** np.arange(4) - kk ** np.arange(4)

            def _fwd(x):
                return sum(
                    c * fj * x**j for j, (c, fj) in enumerate(zip(coeff, f))
                ).astype(np.float32)

            resp = np.ones((ny, nx), dtype=np.float32)
            resp[:, :32] = 1.1
            raw = np.empty((4, ny, nx), dtype=np.float32)
            # Plane 0: 75% saturated (> 11640) and 25% depressed (3000 on bright half)
            # so only the >50% whole-plane discard keeps the bright/dim ratio unbiased
            raw[0] = 12500.0
            raw[0, :32, :32] = 3000.0
            raw[1] = _fwd(8000.0 * resp)
            raw[2] = _fwd(7000.0 * resp)
            raw[3] = _fwd(6000.0 * resp)

            class _FakeMaster:
                basenames2log = "fake"

                def __len__(self):
                    return 4

                def hdu2cube(self, hdu_index, dtype=None):
                    if dtype == np.uint8:
                        return ImageCube(
                            setup=setup, cube=np.zeros((4, ny, nx), dtype=np.uint8)
                        )
                    return ImageCube(
                        setup=setup, cube=np.zeros((4, ny, nx), dtype=np.float32)
                    )

                def hdu2coeff(self, hdu_index):
                    return [[0.0, 1.0, -5e-6, -1e-11]] * 4

            class _FakeTwilight(FlatTwilight):
                def __init__(self):
                    self.setup = setup
                    self.paths_full = [f"{d}/f{i}.fits" for i in range(4)]

                @property
                def n_files(self):
                    return 4

                @property
                def basenames2log(self):
                    return "fake"

                def split_lag(self, max_lag):
                    return [self]

                def split_keywords(self, keywords):
                    return [self]

                def __len__(self):
                    return 4

                def check_compatibility(self, **kw):
                    pass

                @property
                def passband(self):
                    return ["J"] * 4

                @property
                def mjd(self):
                    return [60000.0 + 0.001 * i for i in range(4)]

                @property
                def mjd_mean(self):
                    return 60000.0015

                @property
                def time_obs_mean(self):
                    return Time(60000.0015, format="mjd")

                @property
                def dit(self):
                    return [1.0011] * 4

                @property
                def dit_norm(self):
                    return np.array([1.0011] * 4)

                @property
                def ndit(self):
                    return [1] * 4

                @property
                def iter_data_hdu(self):
                    return [[1]] * 4

                def get_master_bpm(self):
                    return _FakeMaster()

                def get_master_dark(self):
                    return _FakeMaster()

                def get_master_linearity(self):
                    return _FakeMaster()

                def hdu2cube(self, hdu_index, dtype=np.float32):
                    return ImageCube(setup=setup, cube=raw.copy())

            captured = {}

            def _capture_mef(cube_obj, path, prime_header, data_headers):
                captured["cube"] = cube_obj.cube.copy()
                captured["headers"] = data_headers

            ft = _FakeTwilight()
            with patch.object(ImageCube, "write_mef", _capture_mef):
                ft.build_master_twilight_flat()

            flat_out = captured["cube"][0]
            # Saturated uniform plane 0 was discarded, so bright/dim ratio stays ~1.10
            ratio = np.nanmedian(flat_out[:, :32]) / np.nanmedian(flat_out[:, 32:])
            self.assertAlmostEqual(ratio, 1.1, delta=0.01)
            # Header flux card for discarded plane 0 must be finite (no Astropy NaN error)
            self.assertEqual(captured["headers"][0]["HIERARCH PYPE FLAT FLUX 0"], 0.0)

            # If 2 of 4 planes are saturated (< flat_n_min=3), must raise instead of writing NaNs
            raw[1] = 12500.0
            from vircampype.pipeline.errors import PipelineValueError

            with patch.object(ImageCube, "write_mef", _capture_mef):
                with self.assertRaises(PipelineValueError):
                    ft.build_master_twilight_flat()

    def test_master_linearity_fits_date_obs_and_undefined_nl10000(self):
        import os
        import tempfile

        from astropy.io import fits
        from astropy.time import Time

        from tests.test_cube import make_test_setup
        from vircampype.data.cube import ImageCube
        from vircampype.fits.images.flat import FlatLampLin
        from vircampype.fits.tables.linearity import MasterLinearity

        with tempfile.TemporaryDirectory() as d:
            setup = make_test_setup(d)
            setup.qc_plots = True
            setup.linearity_reference_adu = 10000.0

            # 6-DIT underilluminated ramp reaching only ~5000 ADU (< ref_adu=10000)
            dits = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            ny, nx = 16, 256  # 16 channels x 16 px
            coeff = [0.0, 1.0, -5e-6, -1e-11]
            flat_cube = np.empty((len(dits), ny, nx), dtype=np.float32)
            for i, t in enumerate(dits):
                kk = 1.0011 / t
                f = (1 + kk) ** np.arange(4) - kk ** np.arange(4)
                x = 800.0 * t
                flat_cube[i] = sum(
                    c * fj * x**j for j, (c, fj) in enumerate(zip(coeff, f))
                )
            dark_cube = np.zeros_like(flat_cube)

            class _FakeBPM:
                basenames2log = "fake"

                def hdu2cube(self, hdu_index, dtype=None):
                    return ImageCube(
                        setup=setup, cube=np.zeros((len(dits), ny, nx), dtype=np.uint8)
                    )

            class _FakeDarks:
                dit = dits
                ndit = [1] * len(dits)
                mjd_mean = 60000.5

                def __len__(self):
                    return len(dits)

                def split_lag(self, max_lag):
                    return [self]

                def hdu2cube(self, hdu_index):
                    return ImageCube(setup=setup, cube=dark_cube.copy())

            class _FakeLinFlats(FlatLampLin):
                def __init__(self):
                    self.setup = setup
                    self.paths_full = [f"{d}/lin{i}.fits" for i in range(len(dits))]

                @property
                def n_files(self):
                    return len(dits)

                @property
                def basenames2log(self):
                    return "fake"

                def __len__(self):
                    return len(dits)

                def split_lag(self, max_lag):
                    return [self]

                def check_compatibility(self, **kw):
                    pass

                @property
                def dit(self):
                    return dits

                @property
                def texptime(self):
                    return dits

                @property
                def ndit(self):
                    return [1] * len(dits)

                @property
                def mjd_mean(self):
                    return 60000.5

                @property
                def time_obs_mean(self):
                    return Time(60000.5, format="mjd")

                @property
                def iter_data_hdu(self):
                    return [[1]] * len(dits)

                def get_master_bpm(self):
                    return _FakeBPM()

                def hdu2cube(self, hdu_index):
                    return ImageCube(setup=setup, cube=flat_cube.copy())

            os.makedirs(setup.folders["master_common"], exist_ok=True)
            os.makedirs(setup.folders["qc_linearity"], exist_ok=True)
            fl = _FakeLinFlats()
            fl.build_master_linearity(darks=_FakeDarks())

            outpath = (
                f"{setup.folders['master_common']}"
                f"MASTER-LINEARITY.MJD_{fl.mjd_mean:0.4f}.fits.tab"
            )
            self.assertTrue(os.path.isfile(outpath))
            with fits.open(outpath) as hdul:
                date_obs = hdul[0].header[setup.keywords.date_ut]
                self.assertEqual(date_obs, Time(60000.5, format="mjd").fits)
                self.assertIn("T", date_obs)
                self.assertIsNone(hdul[1].header["HIERARCH PYPE QC NL10000"])
            ml = MasterLinearity(setup=setup, file_paths=outpath)
            self.assertTrue(np.isnan(ml.nl10000[0][0]))


if __name__ == "__main__":
    unittest.main()

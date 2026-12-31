import math
import unittest

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.units import Unit

from tests.test_sdpcheck import WCS
from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.photometry import (
    aperture_error_inflation,
    clipped_weighted_mean,
    get_default_extinction,
    get_zeropoint,
    illumination_correction_level,
    limiting_magnitude,
    photometric_cards,
    psf_summary,
    resampling_noise_correlation,
    saturation_magnitude,
    saturation_magnitude_peak,
    vega2ab,
)


class _FakeSetup:
    apertures = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    resampling_kernel = "lanczos3"
    coadd_pixel_scale = 1 / 3
    native_pixel_scale = 0.337
    photometric_error_noise_scale = 1.0
    photometric_error_background_beta = 0.0084
    photometric_error_background_dmax = 8.0


def _make_catalog(n=100, fwhm=2.7, mag_bright=9.5):
    from astropy.table import Table

    rng = np.random.default_rng(3)
    t = Table()
    t["CLASS_STAR"] = np.full(n, 0.95)
    t["FLAGS"] = np.zeros(n, dtype=int)
    t["SNR_WIN"] = np.full(n, 200.0)
    t["FWHM_IMAGE"] = rng.normal(fwhm, 0.05, n)
    t["MAG_AUTO_CAL"] = np.linspace(mag_bright, 16.0, n)
    # A brighter but saturation-flagged star must not set the saturation limit
    t["FLAGS"][0] = 4
    t["MAG_AUTO_CAL"][0] = mag_bright - 1.0
    return t


class TestLimitingAndSaturationMagnitude(unittest.TestCase):
    def test_limiting_magnitude_matches_noise_formula(self):
        from astropy.io import fits

        setup = _FakeSetup()
        table = _make_catalog()
        hdr = fits.Header()
        zps = [24.0, 24.44, 24.65, 24.77, 24.84, 24.89]
        for i, zp in enumerate(zps):
            hdr[f"HIERARCH PYPE ZP MAG_APER {i}"] = zp
        backsig = 5.72
        result = limiting_magnitude(table, hdr, backsig, setup)
        # 1.35 x 2.7 px = 3.6 px -> aperture index 1 (4 px)
        kappa = aperture_error_inflation(
            [4.0],
            kernel="lanczos3",
            scale_ratio=setup.coadd_pixel_scale / setup.native_pixel_scale,
            noise_scale=1.0,
            background_beta=0.0084,
            background_dmax=8.0,
        )[0]
        expected = 24.44 - 2.5 * np.log10(5 * kappa * backsig * np.sqrt(np.pi * 4.0))
        self.assertAlmostEqual(result, expected, places=6)
        self.assertAlmostEqual(result, 19.36, delta=0.05)

    def test_limiting_magnitude_nan_without_stars_or_keywords(self):
        from astropy.io import fits

        setup = _FakeSetup()
        table = _make_catalog()
        self.assertTrue(np.isnan(limiting_magnitude(table, fits.Header(), 5.0, setup)))
        table["CLASS_STAR"] = 0.1
        hdr = fits.Header()
        hdr["HIERARCH PYPE ZP MAG_APER 1"] = 24.4
        self.assertTrue(np.isnan(limiting_magnitude(table, hdr, 5.0, setup)))

    def test_saturation_magnitude_tenth_brightest_unflagged_star(self):
        table = _make_catalog(mag_bright=9.5)
        # Row 0 is brighter but flagged; rows 1-99 are clean, sorted by magnitude
        self.assertAlmostEqual(
            saturation_magnitude(table), float(table["MAG_AUTO_CAL"][10]), places=6
        )
        # A few unflagged (saturated) stars far brighter do not set the limit
        table["MAG_AUTO_CAL"][1:4] = 7.0
        self.assertAlmostEqual(
            saturation_magnitude(table), float(table["MAG_AUTO_CAL"][10]), places=6
        )
        # Fewer than 10 clean stars: undefined
        self.assertTrue(np.isnan(saturation_magnitude(table[:5])))
        table["CLASS_STAR"] = 0.1
        self.assertTrue(np.isnan(saturation_magnitude(table)))

    def test_saturation_magnitude_is_the_bright_limit(self):
        table = _make_catalog(mag_bright=9.5)
        hdr = fits.Header()
        hdr["HIERARCH PYPE REFMAG LO"] = 11.25
        self.assertEqual(saturation_magnitude(table, header=hdr), 11.25)
        self.assertAlmostEqual(
            saturation_magnitude(table, header=fits.Header()),
            float(table["MAG_AUTO_CAL"][10]),
            places=6,
        )


class _CardsSetup(_FakeSetup):
    photometric_error_floor = 0.01


def _make_cards_catalog(n=100):
    t = _make_catalog(n=n)
    rng = np.random.default_rng(5)
    t["FWHM_WORLD"] = t["FWHM_IMAGE"] / 3 / 3600
    t["ELLIPTICITY"] = 0.05 + rng.normal(0, 0.005, n)
    # One clean star with a wild ellipticity must be clipped
    t["ELLIPTICITY"][5] = 0.9
    return t


def _cards_headers():
    catalog_header = fits.Header()
    for i, zp in enumerate([24.0, 24.44, 24.65, 24.77, 24.84, 24.89]):
        catalog_header[f"HIERARCH PYPE ZP MAG_APER {i}"] = zp
        catalog_header[f"HIERARCH PYPE ZP MAG_APER_MATCHED {i}"] = 25.0 + 0.01 * i
        catalog_header[f"HIERARCH PYPE ZP ERR MAG_APER_MATCHED {i}"] = 0.02
    image_header = fits.Header(WCS)
    image_header["BACKSIG"] = 5.0
    image_header["SATURATE"] = 30000.0
    return catalog_header, image_header


class TestPhotometricCards(unittest.TestCase):
    def test_cards(self):
        setup = _CardsSetup()
        table = _make_cards_catalog()
        catalog_header, image_header = _cards_headers()
        cards = photometric_cards(table, catalog_header, image_header, setup, "H")
        self.assertEqual(
            [c[0] for c in cards],
            [
                "PHOTZP",
                "PHOTZPER",
                "PHOTSYS",
                "ABMAGLIM",
                "ABMAGSAT",
                "PSF_FWHM",
                "ELLIPTIC",
            ],
        )
        values = {key: value for key, value, _ in cards}
        for key, value in values.items():
            self.assertIsInstance(value, str if key == "PHOTSYS" else float)
        self.assertEqual(values["PHOTSYS"], "VEGA")

        zps = 25.0 + 0.01 * np.arange(6)
        self.assertEqual(values["PHOTZP"], round(float(np.mean(zps)), 4))
        self.assertEqual(
            values["PHOTZPER"],
            # The setup's error floor (0.01) does not enter PHOTZPER
            round(math.sqrt(0.02**2 + float(np.std(zps)) ** 2), 4),
        )

        mask = (table["FLAGS"] == 0) & (table["CLASS_STAR"] > 0.8)
        fwhm_pix = sigma_clipped_stats(table["FWHM_IMAGE"][mask], sigma=3, maxiters=5)[
            0
        ]
        self.assertAlmostEqual(values["PSF_FWHM"], fwhm_pix / 3, delta=0.01)
        # Unclipped, the 0.9 outlier would shift the mean to ~0.059
        self.assertAlmostEqual(values["ELLIPTIC"], 0.05, delta=0.003)

        maglim = limiting_magnitude(table, catalog_header, 5.0, setup)
        self.assertEqual(values["ABMAGLIM"], round(float(vega2ab(maglim, "H")), 3))

        fwhm_arcsec = psf_summary(table)[0]
        sigma = fwhm_arcsec / (1 / 3) / 2.3548
        frac = math.erf(1 / (2 * math.sqrt(2) * sigma)) ** 2
        magsat = float(np.mean(zps)) - 2.5 * math.log10(30000.0 / frac)
        self.assertAlmostEqual(values["ABMAGSAT"], magsat + 1.39, delta=1e-3)
        self.assertLess(values["ABMAGSAT"], values["ABMAGLIM"])

    def test_too_few_stars(self):
        table = _make_cards_catalog()
        table["CLASS_STAR"][5:] = 0.1
        # Row 0 is flagged, so only rows 1-4 are clean point sources
        self.assertTrue(np.all(np.isnan(psf_summary(table))))
        catalog_header, image_header = _cards_headers()
        with self.assertRaises(PipelineValueError):
            photometric_cards(table, catalog_header, image_header, _CardsSetup(), "H")

    def test_missing_zero_point_raises(self):
        catalog_header, image_header = _cards_headers()
        del catalog_header["HIERARCH PYPE ZP MAG_APER_MATCHED 3"]
        with self.assertRaisesRegex(PipelineValueError, "MAG_APER_MATCHED 3"):
            photometric_cards(
                _make_cards_catalog(),
                catalog_header,
                image_header,
                _CardsSetup(),
                "H",
            )

    def test_saturation_magnitude_peak(self):
        expected = 25 - 2.5 * math.log10(
            30000 / math.erf(1 / (2 * math.sqrt(2) * 2.4 / 2.3548)) ** 2
        )
        self.assertAlmostEqual(
            saturation_magnitude_peak(30000, 2.4, 25.0), expected, delta=1e-3
        )
        self.assertAlmostEqual(
            saturation_magnitude_peak(30000, 2.4, 25.0),
            25 - 2.5 * math.log10(30000 / 0.14159),
            delta=1e-3,
        )
        self.assertLess(
            saturation_magnitude_peak(30000, 4.8, 25.0),
            saturation_magnitude_peak(30000, 2.4, 25.0),
        )
        self.assertTrue(np.isnan(saturation_magnitude_peak(0.0, 2.4, 25.0)))
        self.assertTrue(np.isnan(saturation_magnitude_peak(30000, 0.0, 25.0)))


class TestVega2AB(unittest.TestCase):
    def test_j_band(self):
        self.assertAlmostEqual(vega2ab(10.0, "J"), 10.91)

    def test_h_band(self):
        self.assertAlmostEqual(vega2ab(10.0, "H"), 11.39)

    def test_ks_band(self):
        self.assertAlmostEqual(vega2ab(10.0, "Ks"), 11.85)

    def test_case_insensitive(self):
        self.assertAlmostEqual(vega2ab(10.0, "j"), 10.91)
        self.assertAlmostEqual(vega2ab(10.0, "h"), 11.39)
        self.assertAlmostEqual(vega2ab(10.0, "ks"), 11.85)

    def test_unsupported_passband(self):
        with self.assertRaises(ValueError):
            vega2ab(10.0, "Z")

    def test_array_input(self):
        mags = np.array([10.0, 11.0, 12.0])
        result = vega2ab(mags, "J")
        np.testing.assert_array_almost_equal(result, [10.91, 11.91, 12.91])


class TestGetDefaultExtinction(unittest.TestCase):
    def test_j_band(self):
        self.assertAlmostEqual(get_default_extinction("J"), 0.11)

    def test_h_band(self):
        self.assertAlmostEqual(get_default_extinction("H"), 0.06)

    def test_ks_band(self):
        self.assertAlmostEqual(get_default_extinction("Ks"), 0.07)

    def test_k_band(self):
        self.assertAlmostEqual(get_default_extinction("K"), 0.07)

    def test_case_insensitive(self):
        self.assertAlmostEqual(get_default_extinction("j"), 0.11)

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            get_default_extinction("Z")

    def test_whitespace(self):
        self.assertAlmostEqual(get_default_extinction("  J  "), 0.11)


class TestIlluminationCorrectionLevel(unittest.TestCase):
    """Shape from the MAG_AUTO grids, level from the aperture-corrected grids."""

    def setUp(self):
        rng = np.random.default_rng(3)
        n = 6
        # Detectors sit at different zero points (several 0.01 mag)
        self.det_zp = rng.normal(25.0, 0.03, n)
        # True illumination pattern of each detector
        self.pattern = rng.normal(0.0, 0.005, (n, 8, 8))
        # PSF change over the focal plane: seen by the 6 px aperture only
        self.psf = np.linspace(-0.02, 0.02, 8)[None, None, :] * np.ones((n, 8, 1))
        self.apcors = list(rng.normal(-0.35, 0.02, n))
        self.auto_loss = 0.09  # flux lost by MAG_AUTO, changes with the seeing
        truth = self.det_zp[:, None, None] + self.pattern
        self.truth = truth
        # zp = ref - mag: MAG_AUTO is too faint by auto_loss
        self.zp_shape = list(truth - self.auto_loss)
        # 6 px grids, fitted with the detector corrections; the exposure median is
        # the correct one
        apcor = np.median(self.apcors)
        self.zp_level = [
            t + p - (a - apcor) for t, p, a in zip(truth, self.psf, self.apcors)
        ]

    def test_shape_from_auto_level_from_aperture(self):
        grids, apcor, shift = illumination_correction_level(
            self.zp_shape, self.zp_level, self.apcors
        )
        self.assertAlmostEqual(apcor, float(np.median(self.apcors)))
        # The PSF term is symmetric, so the level is the flux loss of MAG_AUTO
        self.assertAlmostEqual(shift, self.auto_loss, places=10)
        for got, want in zip(grids, self.truth):
            # Shape of MAG_AUTO: the PSF term of the 6 px grids does not enter
            np.testing.assert_allclose(got, want, atol=1e-10)

    def test_seeing_change_of_auto_does_not_move_the_result(self):
        """A different MAG_AUTO flux loss (seeing) gives the same final grids."""
        first, _, _ = illumination_correction_level(
            self.zp_shape, self.zp_level, self.apcors
        )
        other = [z - 0.03 for z in self.zp_shape]
        second, _, shift = illumination_correction_level(
            other, self.zp_level, self.apcors
        )
        self.assertAlmostEqual(shift, self.auto_loss + 0.03, places=10)
        for a, b in zip(first, second):
            np.testing.assert_allclose(a, b, atol=1e-10)

    def test_one_shift_for_all_detectors(self):
        """The shift is one number: detector zero points do not change it."""
        _, _, shift = illumination_correction_level(
            self.zp_shape, self.zp_level, self.apcors
        )
        moved = np.linspace(-0.2, 0.2, len(self.zp_shape))
        _, _, shift_moved = illumination_correction_level(
            [z + m for z, m in zip(self.zp_shape, moved)],
            [z + m for z, m in zip(self.zp_level, moved)],
            self.apcors,
        )
        self.assertAlmostEqual(shift, shift_moved, places=10)

    def test_shift_is_the_median_of_the_cell_differences(self):
        """Not the mean of the differences, not the median of the detector medians
        and not the difference of the two medians."""
        shape = [
            np.full((2, 2), 25.0),
            np.full((2, 2), 24.0),
            np.full((1, 5), 24.5),
            np.full((1, 5), 24.6),
        ]
        diff = [
            np.full((2, 2), 0.10),
            np.array([[0.12, 0.12], [0.12, 1.50]]),  # outlier cell
            np.full((1, 5), 0.20),
            np.full((1, 5), 0.20),
        ]
        level = [s + d for s, d in zip(shape, diff)]
        grids, _, shift = illumination_correction_level(shape, level, [-0.3] * 4)
        cells = np.concatenate([d.ravel() for d in diff])
        self.assertAlmostEqual(shift, float(np.median(cells)))
        self.assertAlmostEqual(shift, 0.20)
        self.assertNotAlmostEqual(shift, float(np.mean(cells)), places=3)
        self.assertNotAlmostEqual(
            shift, float(np.median([np.median(d) for d in diff])), places=3
        )
        both = (
            np.concatenate([g.ravel() for g in level]),
            np.concatenate([g.ravel() for g in shape]),
        )
        self.assertNotAlmostEqual(
            shift, float(np.median(both[0]) - np.median(both[1])), places=3
        )
        for got, want in zip(grids, shape):
            np.testing.assert_allclose(got, want + shift)

    def test_constant_mode_and_nan_cells(self):
        """One cell per detector (constant mode); NaN cells are ignored."""
        shape = [np.full((1, 1), 24.9), np.full((1, 1), 25.0), np.full((1, 1), 25.1)]
        level = [np.full((1, 1), 25.0), np.full((1, 1), 25.1), np.full((1, 1), np.nan)]
        grids, apcor, shift = illumination_correction_level(
            shape, level, [-0.3, -0.3, -0.3]
        )
        self.assertAlmostEqual(shift, 0.1)
        self.assertAlmostEqual(apcor, -0.3)
        np.testing.assert_allclose([g.item() for g in grids], [25.0, 25.1, 25.2])

    def test_no_finite_level_raises(self):
        with self.assertRaises(PipelineValueError):
            illumination_correction_level(
                [np.full((2, 2), 25.0)], [np.full((2, 2), np.nan)], [-0.3]
            )


class TestGetZeropoint(unittest.TestCase):
    def test_median_zeropoint(self):
        # Create perfectly matched catalogs with a known ZP of 5.0
        rng = np.random.default_rng(42)
        n = 50
        ra = 10.0 + rng.uniform(-0.001, 0.001, n)
        dec = 20.0 + rng.uniform(-0.001, 0.001, n)
        sc1 = SkyCoord(ra=ra * Unit("deg"), dec=dec * Unit("deg"))
        sc2 = SkyCoord(ra=ra * Unit("deg"), dec=dec * Unit("deg"))
        mag1 = 15.0 + rng.normal(0, 0.01, n)
        mag2 = mag1 + 5.0  # ZP = 5.0

        zp, zp_err = get_zeropoint(sc1, mag1, sc2, mag2, method="median")
        self.assertAlmostEqual(float(zp), 5.0, delta=0.1)
        self.assertLess(float(zp_err), 0.5)

    def test_weighted_zeropoint(self):
        rng = np.random.default_rng(42)
        n = 50
        ra = 10.0 + rng.uniform(-0.001, 0.001, n)
        dec = 20.0 + rng.uniform(-0.001, 0.001, n)
        sc1 = SkyCoord(ra=ra * Unit("deg"), dec=dec * Unit("deg"))
        sc2 = SkyCoord(ra=ra * Unit("deg"), dec=dec * Unit("deg"))
        mag1 = 15.0 + rng.normal(0, 0.01, n)
        mag2 = mag1 + 3.0  # ZP = 3.0
        magerr1 = np.full(n, 0.02)
        magerr2 = np.full(n, 0.02)

        zp, zp_err = get_zeropoint(
            sc1, mag1, sc2, mag2, magerr1=magerr1, magerr2=magerr2, method="weighted"
        )
        self.assertAlmostEqual(float(zp), 3.0, delta=0.1)

    def test_weighted_error_excludes_clipped_outliers(self):
        # The ZP error must be the SEM of the kept sample, not of all matches:
        # 5 % gross outliers used to inflate it by several times.
        rng = np.random.default_rng(7)
        n = 300
        ra = 10.0 + rng.uniform(-0.01, 0.01, n)
        dec = 20.0 + rng.uniform(-0.01, 0.01, n)
        sc = SkyCoord(ra=ra * Unit("deg"), dec=dec * Unit("deg"))
        sigma = 0.03  # scatter of the per-star ZP differences
        mag1 = 15.0 + rng.normal(0, 0.001, n)
        mag2 = mag1 + 25.0 + rng.normal(0, sigma, n)
        mag2[:15] += rng.uniform(0.5, 1.0, 15)  # outliers
        magerr = np.full(n, sigma)

        zp, zp_err = get_zeropoint(
            sc, mag1, sc, mag2, magerr1=magerr, magerr2=magerr, method="weighted"
        )
        self.assertAlmostEqual(float(zp), 25.0, delta=0.01)
        self.assertLess(float(zp_err), 1.5 * sigma / np.sqrt(n - 15))
        self.assertGreater(float(zp_err), 0.5 * sigma / np.sqrt(n))

    def test_weighted_ignores_stars_without_a_reference_error(self):
        rng = np.random.default_rng(8)
        n = 50
        sc = SkyCoord(ra=10.0 + np.arange(n) * 0.01, dec=np.full(n, 20.0), unit="deg")
        mag1, err = 15.0 + rng.normal(0, 0.01, n), np.full(n, 0.02)
        mag2 = mag1 + 3.0 + rng.normal(0, 0.02, n)
        mag2[3] += 0.03
        good = np.arange(n) != 3
        expected = np.average((mag2 - mag1)[good])
        below = err.copy()  # a masked value does not count, whatever is stored there
        below[3] = 1e-3
        for err2 in (np.where(good, err, np.nan), np.ma.array(below, mask=~good)):
            zp, zp_err = get_zeropoint(sc, mag1, sc, mag2, magerr1=err, magerr2=err2)
            with self.subTest(type(err2).__name__):
                self.assertAlmostEqual(float(zp), expected, places=10)
                self.assertTrue(0 < float(zp_err) < 0.01)

    def test_weighted_column_without_a_star(self):
        """One aperture without any magnitude."""
        sc = SkyCoord(ra=10.0 + np.arange(9) * 0.01, dec=np.full(9, 20.0), unit="deg")
        mag1, err = np.full((9, 2), 15.0), np.full((9, 2), 0.02)
        mag1[:, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "No star with magnitudes and errors"):
            get_zeropoint(sc, mag1, sc, mag1[:, 0], magerr1=err, magerr2=err[:, 0])

    def test_clipped_weighted_mean(self):
        diff = np.array([25.0, 25.02, 25.04, 24.99, 24.96, 25.06, 27.0, np.nan])
        weights = np.array([1.0, 1, 1, 1, 0, -5, 1, 1])
        mean, used = clipped_weighted_mean(diff, weights)
        np.testing.assert_array_equal(np.flatnonzero(used), [0, 1, 2, 3])
        self.assertAlmostEqual(mean, diff[:4].mean(), places=12)
        for weight in (0.0, -1.0, np.nan):
            mean, used = clipped_weighted_mean(diff, np.full(8, weight))
            self.assertTrue(np.isnan(mean) and not used.any())
        both, _ = clipped_weighted_mean(
            np.c_[diff, diff], np.c_[weights, np.zeros(8)]
        )  # one zero point per column
        np.testing.assert_allclose(both, [diff[:4].mean(), np.nan])

    def test_weighted_without_errors_raises(self):
        sc = SkyCoord(ra=[10.0] * Unit("deg"), dec=[20.0] * Unit("deg"))
        mag = np.array([15.0])
        with self.assertRaises(ValueError):
            get_zeropoint(sc, mag, sc, mag, method="weighted")

    def test_mag_limits_ref(self):
        rng = np.random.default_rng(42)
        n = 50
        ra = 10.0 + rng.uniform(-0.001, 0.001, n)
        dec = 20.0 + rng.uniform(-0.001, 0.001, n)
        sc1 = SkyCoord(ra=ra * Unit("deg"), dec=dec * Unit("deg"))
        sc2 = SkyCoord(ra=ra * Unit("deg"), dec=dec * Unit("deg"))
        mag1 = 15.0 + rng.normal(0, 0.01, n)
        mag2 = mag1 + 5.0

        # Restrict reference to a narrow range that excludes some sources
        zp, zp_err = get_zeropoint(
            sc1, mag1, sc2, mag2, mag_limits_ref=(19.5, 20.5), method="median"
        )
        self.assertAlmostEqual(float(zp), 5.0, delta=0.2)

    def test_unsupported_method(self):
        sc = SkyCoord(ra=[10.0] * Unit("deg"), dec=[20.0] * Unit("deg"))
        mag = np.array([15.0])
        with self.assertRaises(ValueError):
            get_zeropoint(sc, mag, sc, mag + 1, method="unsupported")


if __name__ == "__main__":
    unittest.main()


class TestResamplingNoiseCorrelation(unittest.TestCase):
    """Noise-correlation factor of SWarp resampling for aperture errors."""

    APER = (3.0, 5.0, 8.0, 16.0, 30.0)

    def test_lanczos3_reference_values(self):
        # Independent Monte-Carlo (300 random phases/centrings) and an end-to-end
        # SWarp + SExtractor simulation give 1.056 / 1.086 at D = 5 / 8 px.
        k = resampling_noise_correlation(self.APER, "lanczos3", 0.987)
        np.testing.assert_allclose(k[1:3], [1.056, 1.086], atol=0.004)

    def test_increases_with_aperture_towards_asymptote(self):
        # kappa grows with D and stays below the infinite-aperture limit
        # 1 / (r * <sum w^2>) = 1.1203 for Lanczos3 at r = 1.
        k = resampling_noise_correlation(self.APER, "lanczos3", 1.0)
        self.assertTrue(np.all(np.diff(k) > 0))
        self.assertLess(k[-1], 1.1203)
        self.assertGreater(k[-1], 1.10)

    def test_kernel_ordering(self):
        # Wider-correlation kernels inflate more: bilinear > lanczos2 > lanczos3 > lanczos4.
        f = {
            kk: resampling_noise_correlation([8.0], kk, 0.987)[0]
            for kk in ("bilinear", "lanczos2", "lanczos3", "lanczos4")
        }
        self.assertGreater(f["bilinear"], f["lanczos2"])
        self.assertGreater(f["lanczos2"], f["lanczos3"])
        self.assertGreater(f["lanczos3"], f["lanczos4"])

    def test_nearest_one_to_one_has_no_correlation(self):
        # Nearest neighbour at equal scale copies pixels: no correlation, so the
        # factor tends to 1 for large apertures (below 1 only through
        # SExtractor's area-weighted variance of fractional boundary pixels).
        k = resampling_noise_correlation([30.0], "nearest", 1.0)[0]
        self.assertAlmostEqual(k, 1.0, delta=0.015)

    def test_invalid_kernel_raises(self):
        with self.assertRaises(ValueError):
            resampling_noise_correlation([5.0], "cubic", 1.0)

    def test_inflation_formula(self):
        d = np.array(self.APER)
        kr = resampling_noise_correlation(d, "lanczos3", 0.99)
        k = aperture_error_inflation(
            d, "lanczos3", 0.99, noise_scale=1.1, background_beta=0.01
        )
        np.testing.assert_allclose(k, np.sqrt(1.21 * kr**2 + 0.01 * np.pi * d**2 / 4))
        np.testing.assert_allclose(aperture_error_inflation(d, "lanczos3", 0.99), kr)

    def test_background_term_capped(self):
        d = np.array(self.APER)
        kr = resampling_noise_correlation(d, "lanczos3", 0.99)
        k = aperture_error_inflation(
            d, "lanczos3", 0.99, background_beta=0.01, background_dmax=8.0
        )
        dc = np.minimum(d, 8.0)
        np.testing.assert_allclose(k, np.sqrt(kr**2 + 0.01 * np.pi * dc**2 / 4))
        # below the cap the term is unchanged
        k_nocap = aperture_error_inflation(d, "lanczos3", 0.99, background_beta=0.01)
        np.testing.assert_allclose(k[d <= 8.0], k_nocap[d <= 8.0])


class TestMatchedApertureZp(unittest.TestCase):
    def test_matches_photometric_cards_formula_and_missing_key_raises(self):
        from types import SimpleNamespace

        from vircampype.tools.photometry import matched_aperture_zp

        setup = SimpleNamespace(
            apertures=[3.0, 6.0, 12.0], photometric_error_floor=0.01
        )
        hdr = fits.Header()
        zps = [24.98, 25.00, 25.02]
        errs = [0.004, 0.005, 0.006]
        for i, (z, e) in enumerate(zip(zps, errs)):
            hdr[f"HIERARCH PYPE ZP MAG_APER_MATCHED {i}"] = z
            hdr[f"HIERARCH PYPE ZP ERR MAG_APER_MATCHED {i}"] = e

        zp, zperr = matched_aperture_zp(hdr, setup)
        self.assertAlmostEqual(zp, 25.0)
        # Formal calibration error only; the floor (0.01) stays out
        self.assertAlmostEqual(zperr, np.sqrt(0.005**2 + np.std(zps) ** 2))

        del hdr["HIERARCH PYPE ZP MAG_APER_MATCHED 2"]
        with self.assertRaises(PipelineValueError):
            matched_aperture_zp(hdr, setup)

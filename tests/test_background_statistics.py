import unittest

import numpy as np

from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.imagetools import background_statistics


def reference_mesh(values):
    """Plain clipping loop on the pixel values of one mesh."""
    values = values.astype(np.float64)
    clipped, sigma_last = values, None
    for _ in range(100):
        median, mean, sigma = np.median(clipped), np.mean(clipped), np.std(clipped)
        if sigma_last is not None and abs(sigma - sigma_last) < 1e-4 * sigma_last:
            break
        sigma_last = sigma
        clipped = values[np.abs(values - median) <= 3 * sigma]
    if abs(mean - median) < 0.3 * sigma:
        return 2.5 * median - 1.5 * mean, sigma, (mean - median) / sigma
    return median, sigma, (mean - median) / sigma


def reference(image, weight=None):
    """Plain loop over the meshes; returns the medians and the number of meshes."""
    result = []
    for y in range(0, image.shape[0], 256):
        for x in range(0, image.shape[1], 256):
            pixels = image[y : y + 256, x : x + 256].ravel()
            good = np.isfinite(pixels)
            if weight is not None:
                good = good & (weight[y : y + 256, x : x + 256].ravel() > 0)
            if good.sum() / pixels.size >= 0.5:
                result.append(reference_mesh(pixels[good]))
    return np.median(np.array(result), axis=0), len(result)


def noise(shape, level=10.0, sigma=5.0, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(level, sigma, shape).astype(np.float32)


def add_stars(image, n, seed=2):
    """Add n Gaussian stars (sigma 1.5 px) with a power-law flux distribution."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-6:7, -6:7]
    psf = np.exp(-(xx**2 + yy**2) / (2 * 1.5**2))
    for _ in range(n):
        y = rng.integers(6, image.shape[0] - 6)
        x = rng.integers(6, image.shape[1] - 6)
        peak = min(10 * (1 + rng.pareto(0.8)), 5e4)
        image[y - 6 : y + 7, x - 6 : x + 7] += (peak * psf).astype(np.float32)
    return image


class TestBackgroundStatistics(unittest.TestCase):
    def assert_matches_reference(self, image, weight=None, n_meshes=None):
        expected, n = reference(image, weight)
        if n_meshes is not None:
            self.assertEqual(n, n_meshes)
        result = background_statistics(image, weight)
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
        self.assertTrue(all(isinstance(r, float) for r in result))
        return result

    def test_reference_gaussian(self):
        self.assert_matches_reference(noise((512, 768)), n_meshes=6)

    def test_reference_stars(self):
        for n_stars in (300, 3000, 15000):
            with self.subTest(n_stars=n_stars):
                image = add_stars(noise((512, 512)), n_stars)
                skew = self.assert_matches_reference(image, n_meshes=4)[2]
                self.assertGreater(skew, 0)
                self.assertLess(skew, 0.3)

    def test_reference_median_branch(self):
        # 30 % of the area of each mesh is 5 sigma brighter: skew > 0.3
        image = noise((512, 512))
        image[:77] += 25
        image[256:333] += 25
        skew = self.assert_matches_reference(image, n_meshes=4)[2]
        self.assertGreater(skew, 0.3)

    def test_reference_weight(self):
        image = add_stars(noise((512, 1024)), 1000)
        weight = np.ones(image.shape, np.float32)
        # One mesh fully masked, one 60 % masked, one 40 % masked; bad values there
        weight[:256, :256] = 0
        weight[:154, 256:512] = 0
        weight[:102, 512:768] = 0
        image[weight == 0] = 1e4
        self.assert_matches_reference(image, weight, n_meshes=6)

    def test_reference_nan(self):
        image = noise((512, 512))
        rng = np.random.default_rng(3)
        image[rng.random(image.shape) < 0.1] = np.nan
        image[300:310, 300:310] = np.inf
        image[:256, :200] = np.nan
        self.assert_matches_reference(image, n_meshes=3)
        self.assert_matches_reference(image, np.ones_like(image), n_meshes=3)

    def test_reference_partial_meshes(self):
        self.assert_matches_reference(add_stars(noise((600, 700)), 1000), n_meshes=9)

    def test_reference_small_image(self):
        self.assert_matches_reference(noise((100, 60)), n_meshes=1)

    def test_big_endian_input(self):
        # FITS data are big-endian
        image = add_stars(noise((300, 300)), 200)
        self.assertEqual(
            background_statistics(image), background_statistics(image.astype(">f4"))
        )

    def test_gaussian_noise(self):
        for level, sigma in ((0.0, 5.0), (10.0, 5.0), (20000.0, 30.0)):
            with self.subTest(level=level, sigma=sigma):
                mode, sig, skew = background_statistics(
                    noise((1024, 1024), level, sigma)
                )
                self.assertLess(abs(mode - level), 0.02 * sigma)
                self.assertLess(abs(sig / sigma - 1), 0.02)
                self.assertLess(abs(skew), 0.01)

    def test_independent_of_image_size(self):
        small = add_stars(noise((1024, 1024)), 4000)
        large = add_stars(noise((2048, 2048), seed=5), 16000, seed=6)
        stats_small, stats_large = map(background_statistics, (small, large))
        self.assertLess(abs(stats_large[1] / stats_small[1] - 1), 0.03)
        self.assertLess(abs(stats_large[0] - stats_small[0]), 0.03 * stats_small[1])

    def test_mesh_below_half_is_skipped(self):
        image = noise((256, 512))
        image[:, 256:] = noise((256, 256), level=500.0, sigma=50.0)
        weight = np.ones_like(image)
        weight[:127, 256:] = 0
        # 50.4 % usable: both meshes count
        self.assertGreater(background_statistics(image, weight)[1], 20)
        weight[:129, 256:] = 0
        # 49.6 % usable: only the first mesh counts
        self.assertEqual(
            background_statistics(image, weight), background_statistics(image[:, :256])
        )

    def test_constant_mesh_is_skipped(self):
        image = noise((256, 512))
        image[:, 256:] = 0
        self.assertEqual(
            background_statistics(image), background_statistics(image[:, :256])
        )

    def test_extreme_outlier(self):
        # The outlier must not destroy the precision of the small values
        values = np.ones(65536, np.float32)
        values[:32768] = -1
        values[0] = -1e9
        image = np.random.default_rng(7).permutation(values).reshape(256, 256)
        sigma = self.assert_matches_reference(image, n_meshes=1)[1]
        self.assertAlmostEqual(sigma, 1, places=4)

    def test_large_value_range(self):
        # The median must keep its precision next to very large values
        image = np.array([[10] * 5, [1e18] * 4 + [1e23]], np.float32)
        mode = self.assert_matches_reference(image, n_meshes=1)[0]
        self.assertEqual(mode, 10)

    def test_overflowing_mesh_is_skipped(self):
        image = noise((256, 768)).astype(np.float64)
        image[:, 512:] = 1e200
        image[::2, 512:] = -1e200
        expected = background_statistics(image[:, :512])
        self.assertTrue(np.all(np.isfinite(expected)))
        for state in ("warn", "raise"):
            with self.subTest(state), np.errstate(over=state, invalid=state):
                self.assertEqual(background_statistics(image), expected)
                with self.assertRaises(PipelineValueError):
                    background_statistics(image[:, 512:])

    def test_no_usable_mesh_raises(self):
        image = noise((300, 300))
        cases = {
            "masked": (image, np.zeros_like(image)),
            "NaN": (np.full_like(image, np.nan), None),
            "constant": (np.ones_like(image), None),
        }
        for label, (data, weight) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(PipelineValueError, "tile_x.fits"):
                    background_statistics(data, weight, name="tile_x.fits")


if __name__ == "__main__":
    unittest.main()

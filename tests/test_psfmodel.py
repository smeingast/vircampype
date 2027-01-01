"""Stack PSF models (tools/psfmodel.py): star selection, cutouts, LDAC writing, FWHM,
plots and the setup switch. The SExtractor and PSFEx runs are checked on real stacks
(dev run), not here."""

import os
import shutil
import tempfile
import unittest
from subprocess import CalledProcessError
from unittest import mock

import numpy as np
from astropy.io import fits
from numpy.lib import recfunctions
from scipy.ndimage import map_coordinates

from tests.test_cube import make_test_setup
from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools import psfmix
from vircampype.tools import psfmodel as pm
from vircampype.tools import psfwing

COLUMNS = (
    "XWIN_IMAGE",
    "YWIN_IMAGE",
    "FWHM_IMAGE",
    "SNR_WIN",
    "FLAGS",
    "FLAGS_WEIGHT",
    "ELLIPTICITY",
    "FLUX_RADIUS",
    "ISOAREA_IMAGE",
    "FLUX_MAX",
)


def catalog(n_stars=200, seed=1, shape=(500, 500)):
    """Stars on a FWHM 2.5 px locus, S/N 30-1500, inside the image."""
    rng = np.random.default_rng(seed)
    n = n_stars
    cat = np.zeros(n, dtype=[(c, "f8") for c in COLUMNS])
    cat["XWIN_IMAGE"] = rng.uniform(40, shape[1] - 40, n)
    cat["YWIN_IMAGE"] = rng.uniform(40, shape[0] - 40, n)
    cat["FWHM_IMAGE"] = rng.normal(2.5, 0.05, n)
    cat["SNR_WIN"] = rng.uniform(30, 1500, n)
    cat["ELLIPTICITY"] = 0.05
    cat["FLUX_RADIUS"] = 1.3
    cat["ISOAREA_IMAGE"] = 30
    cat["FLUX_MAX"] = 100.0
    return cat


def program(folder: str, name: str, script: str) -> str:
    """A bash script in place of SExtractor or PSFEx. ``script`` finds the value of the
    option -X in the variable X, and the first argument after the configuration file in
    ``input``."""
    path = os.path.join(folder, name)
    head = 'input=$3; while [ $# -gt 1 ]; do case "$1" in -*) k=${1#-}; '
    head += 'printf -v "$k" "%s" "$2";; esac; shift; done\n'
    with open(path, "w") as f:
        f.write(f"#!/bin/bash\n{head}{script}\n")
    os.chmod(path, 0o755)
    return path


class TestUnusablePixels(unittest.TestCase):
    def test_rule(self):
        data = np.ones((7, 7), "f4")
        weight = np.ones((7, 7), "f4")
        satmap = np.zeros((7, 7), "u1")
        satmap[3, 3] = 2
        weight[0, 0] = 0
        data[6, 6] = np.nan
        bad = pm.unusable_pixels(data, weight, satmap)
        cross = {(3, 3), (2, 3), (4, 3), (3, 2), (3, 4)}
        expected = cross | {(0, 0), (6, 6)}
        self.assertEqual({tuple(i) for i in np.argwhere(bad)}, expected)


class TestSelectPsfStars(unittest.TestCase):
    def test_locus_and_cuts(self):
        cat = catalog()
        unusable = np.zeros((500, 500), bool)
        good, info = pm.select_psf_stars(cat, saturate=1000.0, unusable=unusable)
        self.assertTrue(good.all())
        self.assertAlmostEqual(info["fwhm_locus"], 2.5, delta=0.05)
        self.assertAlmostEqual(info["fwhm_min"], 0.9 * info["fwhm_locus"])
        self.assertAlmostEqual(info["fwhm_max"], 1.3 * info["fwhm_locus"])

        bad = catalog()
        bad["FWHM_IMAGE"][:10] = 5.0  # off the locus (galaxies)
        bad["FLUX_MAX"][10] = 900.0  # above 0.8 SATURATE
        bad["FLAGS"][11] = 4  # saturated flag
        bad["XWIN_IMAGE"][12] = 15.0  # too close to the edge
        bad["SNR_WIN"][13] = 10.0
        bad["ELLIPTICITY"][14] = 0.5
        bad["FLAGS_WEIGHT"][15] = 1
        r = int(round(bad["YWIN_IMAGE"][16] - 1)) + pm.HALF
        c = int(round(bad["XWIN_IMAGE"][16] - 1)) - 3
        unusable[r, c] = True  # inside the cutout of star 16 (and maybe others)
        good, info = pm.select_psf_stars(bad, saturate=1000.0, unusable=unusable)
        near = (np.abs(np.round(bad["YWIN_IMAGE"] - 1) - r) <= pm.HALF) & (
            np.abs(np.round(bad["XWIN_IMAGE"] - 1) - c) <= pm.HALF
        )
        self.assertTrue(near[16])
        self.assertFalse(good[:17].any())
        np.testing.assert_array_equal(good[17:], ~near[17:])

    def test_too_few_locus_stars(self):
        cat = catalog(n_stars=8)
        good, info = pm.select_psf_stars(cat, 1000.0, np.zeros((500, 500), bool))
        self.assertFalse(good.any())
        self.assertEqual(info["selected"], 0)

    def test_one_rule_for_every_seeing_and_depth(self):
        """The low cut is 0.9 times the locus: also in very good seeing, and with few or
        no stars of S/N above 100."""
        for fwhm, brightest in ((1.55, 1000), (2.5, 1000), (2.5, 99)):
            cat = catalog(n_stars=300)
            cat["FWHM_IMAGE"] = np.linspace(0.93, 1.07, 300) * fwhm
            cat["FWHM_IMAGE"][:20] = 0.88 * fwhm
            cat["SNR_WIN"] = np.linspace(51, brightest, 300)
            good, _ = pm.select_psf_stars(cat, 1000.0, np.zeros((500, 500), bool))
            with self.subTest(fwhm=fwhm, brightest=brightest):
                self.assertFalse(good[:20].any())
                self.assertTrue(good[20:].all())

    def test_unusable_bright_stars_do_not_bias_the_locus(self):
        # Clean stars at FWHM=2.5 (moderate S/N) plus broadened saturated stars of high
        # S/N whose cutouts touch unusable (satmap) pixels
        clean = catalog(n_stars=80, seed=2)
        clean["XWIN_IMAGE"] = np.linspace(40, 220, 80)
        clean["YWIN_IMAGE"] = np.linspace(40, 220, 80)
        clean["FWHM_IMAGE"] = 2.5
        clean["SNR_WIN"] = np.linspace(30, 150, 80)

        sat = catalog(n_stars=60, seed=3)
        sat["XWIN_IMAGE"] = np.linspace(280, 460, 60)
        sat["YWIN_IMAGE"] = np.linspace(280, 460, 60)
        sat["FWHM_IMAGE"] = 3.1  # still inside 1.3x of 2.5, would inflate the locus
        sat["SNR_WIN"] = np.linspace(200, 1500, 60)

        cat = np.concatenate([clean, sat])
        unusable = np.zeros((500, 500), bool)
        for row in sat:
            unusable[
                int(round(row["YWIN_IMAGE"] - 1)), int(round(row["XWIN_IMAGE"] - 1))
            ] = True

        good, info = pm.select_psf_stars(cat, saturate=1000.0, unusable=unusable)
        self.assertAlmostEqual(info["fwhm_locus"], 2.5, delta=0.05)
        self.assertTrue(good[:80].all())
        self.assertFalse(good[80:].any())


class TestCutoutsAndFwhm(unittest.TestCase):
    def test_cutouts(self):
        data = np.arange(100 * 100, dtype="f4").reshape(100, 100)
        background = np.full_like(data, 5)
        out = pm.psf_cutouts(data, background, np.array([50.4]), np.array([30.6]))
        self.assertEqual(out.shape, (1, 25, 25))
        self.assertEqual(out[0, 12, 12], data[31, 50] - 5)
        self.assertEqual(out[0, 0, 0], data[31 - 12, 50 - 12] - 5)

    def test_fwhm(self):
        y, x = np.mgrid[:49, :49] - 24
        sigma = 1.1  # image pixels, sampled every 0.5 px
        stamp = np.exp(-(x**2 + y**2) * 0.25 / (2 * sigma**2))
        self.assertAlmostEqual(pm.psf_fwhm(stamp, 0.5), 2.3548 * sigma, delta=0.03)


class TestWriteLdac(unittest.TestCase):
    def test_header_bytes_kept(self):
        with tempfile.TemporaryDirectory() as d:
            cards = [f"KEY{i:02d}   = {i}".ljust(80) for i in range(5)]
            cards.append("END".ljust(80))
            text = "".join(cards)
            head = fits.BinTableHDU.from_columns(
                [fits.Column(name="Field Header Card", format=f"{len(text)}A")],
                nrows=1,
            )
            head.header["EXTNAME"] = "LDAC_IMHEAD"
            head.header["TDIM1"] = f"(80, {len(cards)})"
            cols = [fits.Column(name="X", format="E", array=np.arange(3.0))]
            objects = fits.BinTableHDU.from_columns(cols, name="LDAC_OBJECTS")
            src = os.path.join(d, "src.cat")
            fits.HDUList([fits.PrimaryHDU(), head, objects]).writeto(src)
            with fits.open(src) as h:  # write the spaces verbatim
                loc = h[1].fileinfo()["datLoc"]
            with open(src, "r+b") as f:
                f.seek(loc)
                f.write(text.encode())

            out = os.path.join(d, "out.cat")
            with fits.open(src) as h:
                pm._write_ldac(out, src, [fits.PrimaryHDU(), h[1].copy(), h[2].copy()])
            with fits.open(out) as h:
                loc = h[1].fileinfo()["datLoc"]
                np.testing.assert_array_equal(h[2].data["X"], np.arange(3.0))
            with open(out, "rb") as f:
                f.seek(loc)
                self.assertEqual(f.read(len(text)), text.encode())


def model_hdu(planes: np.ndarray, zero=(50.0, 40.0), scale=(100.0, 80.0)):
    """PSF_DATA extension of a PSFEx model (degree 2 in XWIN_IMAGE, YWIN_IMAGE)."""
    n = planes.shape[-1]
    col = fits.Column(
        name="PSF_MASK",
        format=f"{planes.size}E",
        dim=f"({n}, {n}, {len(planes)})",
        array=[planes],
    )
    h = fits.BinTableHDU.from_columns([col], name="PSF_DATA")
    cards = dict(
        POLNAXIS=2,
        POLNGRP=1,
        POLNAME1="XWIN_IMAGE",
        POLNAME2="YWIN_IMAGE",
        POLDEG1=2,
        POLZERO1=zero[0],
        POLZERO2=zero[1],
        POLSCAL1=scale[0],
        POLSCAL2=scale[1],
        PSF_SAMP=0.5,
        ACCEPTED=100,
        CHI2=1.0,
    )
    for k, v in cards.items():
        h.header[k] = v
    return h


def gaussian(n=49, sx=1.0, sy=1.0, sampling=0.5):
    y, x = (np.mgrid[:n, :n] - n // 2) * sampling
    return np.exp(-(x**2) / (2 * sx**2) - y**2 / (2 * sy**2))


class TestModelEvaluation(unittest.TestCase):
    def test_polynomial_terms(self):
        # plane k is the constant k + 1: model = sum_k (k + 1) * term_k
        planes = np.stack([np.full((5, 5), k + 1.0) for k in range(6)])
        h = model_hdu(planes)
        stamp = pm.psf_model_at(h.header, planes, 150.0, 120.0)  # xp = 1, yp = 1
        self.assertAlmostEqual(stamp[0, 0], sum(range(1, 7)))
        stamp = pm.psf_model_at(h.header, planes, 250.0, 40.0)  # xp = 2, yp = 0
        self.assertAlmostEqual(stamp[0, 0], 1 + 2 * 2 + 3 * 4)
        stamp = pm.psf_model_at(h.header, planes, 50.0, 200.0)  # xp = 0, yp = 2
        self.assertAlmostEqual(stamp[0, 0], 1 + 4 * 2 + 6 * 4)
        with self.assertRaises(PipelineValueError):
            pm.psf_model_at(h.header, planes[:5], 1.0, 1.0)

    def test_bad_position_or_card(self):
        """They stop, and do not give a model."""
        planes = np.stack([gaussian()] * 6)
        for card, value, x in (
            ("POLSCAL1", 0.0, 30.0),
            ("POLSCAL2", -80.0, 30.0),
            ("POLZERO1", 50.0, np.nan),
            ("POLZERO1", 50.0, np.inf),
        ):
            h = model_hdu(planes).header
            h[card] = value
            for xx in (x, np.array([1.0, x])):
                with (
                    self.subTest(card=card, x=xx),
                    self.assertRaises(PipelineValueError),
                ):
                    pm.psf_model_at(h, planes, xx, xx)

    def test_many_positions_in_one_call(self):
        rng = np.random.default_rng(4)
        planes = rng.normal(size=(6, 9, 9))
        h = model_hdu(planes).header
        x, y = rng.uniform(1, 100, (2, 50))
        stamps = pm.psf_model_at(h, planes, x, y)
        one = [pm.psf_model_at(h, planes, a, b) for a, b in zip(x, y)]
        np.testing.assert_allclose(stamps, one, rtol=0, atol=1e-14)
        self.assertEqual(pm.psf_model_at(h, planes, x[:0], y[:0]).shape, (0, 9, 9))
        reads = mock.Mock(wraps=h.get)
        with mock.patch.object(h, "get", reads):
            pm.psf_model_at(h, planes, x, y)
        self.assertLessEqual(reads.call_count, 4)  # not once per position

    def test_ellipticity(self):
        self.assertAlmostEqual(pm.psf_ellipticity(gaussian(), 0.5), 0.0, places=6)
        e = pm.psf_ellipticity(gaussian(sx=1.2, sy=0.9), 0.5)
        self.assertAlmostEqual(e, 1 - 0.9 / 1.2, delta=0.01)
        self.assertTrue(np.isnan(pm.psf_ellipticity(np.zeros((49, 49)), 0.5)))


class TestPlots(unittest.TestCase):
    def test_plots_are_written(self):
        stamp = gaussian(sx=1.1, sy=1.1).astype("f4")
        planes = np.stack([stamp] + [np.zeros_like(stamp)] * 5)
        hdus = [fits.PrimaryHDU()] + [model_hdu(planes) for _ in range(16)]
        infos = [
            {
                "hdu": i,
                "accepted": 100,
                "fwhm": 2.6,
                "ellipticity": 0.02,
                "chi2": 1.0,
                "selected": 3,
                "detected": 5,
                "fwhm_min": 2.2,
                "fwhm_max": 3.0,
                "shape": (80, 100),
            }
            for i in range(1, 17)
        ]
        rng = np.random.default_rng(2)
        points = [
            (rng.uniform(1, 5, 5), rng.uniform(10, 500, 5), np.arange(5) < 3)
        ] * 16
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "T_01.stack.psf")
            fits.HDUList(hdus).writeto(path)
            weight = os.path.join(d, "T_01.stack.weight.fits")
            fits.HDUList(
                [fits.PrimaryHDU()]
                + [fits.ImageHDU(np.ones((80, 100), "f4")) for _ in range(16)]
            ).writeto(weight)
            stars = os.path.join(d, "T_01.stack.cat")
            cols = [
                fits.Column(name=c, format="D", array=np.array([10.0, 50.0]))
                for c in ("XWIN_IMAGE", "YWIN_IMAGE")
            ]
            table = fits.BinTableHDU.from_columns(cols)
            fits.HDUList(
                [fits.PrimaryHDU()] + [fits.BinTableHDU(), table] * 16
            ).writeto(stars)
            out = {k: os.path.join(d, f"{k}.png") for k in ("fwhm", "ellipticity")}
            pm.plot_stack_models(path, infos, os.path.join(d, "models.png"))
            pm.plot_stack_selection(infos, points, "T", os.path.join(d, "sel.png"))
            pm.plot_stack_variation(path, weight, stars, infos, out, n_grid=3)
            pm.plot_stack_summary({"T_01.stack.fits": infos}, os.path.join(d, "s.png"))
            for name in ("models", "sel", "fwhm", "ellipticity", "s"):
                self.assertTrue(os.path.getsize(os.path.join(d, f"{name}.png")) > 0)


class TestSelectStack(unittest.TestCase):
    """``_select_stack`` and ``_check_models`` on files as SExtractor and PSFEx write
    them."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name
        image = os.path.join(self.folder, "T_01.stack.fits")
        self.files = pm._stack_files(
            image, pm.saturation_map_path(image), self.folder, self.folder
        )
        for key in ("image", "weight", "satmap", "background"):
            value = 1 if key == "weight" else 0
            data = np.full((500, 500), value, "u1" if key == "satmap" else "f4")
            hdu = fits.ImageHDU(data, fits.Header({"SATURATE": 1000.0}))
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(self.files[key])
        head = fits.Column(name="Field Header Card", format="80A", array=["END"])
        hdus = [fits.BinTableHDU.from_columns([head], name="LDAC_IMHEAD")]
        hdus.append(fits.BinTableHDU(catalog(), name="LDAC_OBJECTS"))
        fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(self.files["sex"])

    def test_selection(self):
        with mock.patch.object(pm, "plot_stack_selection") as plot:
            (info,) = pm._select_stack(self.files, None)
            plot.assert_not_called()
            pm._select_stack(self.files, "selection.png")
            self.assertEqual(plot.call_args[0][3], "selection.png")
        self.assertGreaterEqual(info["selected"], pm.MIN_STARS)
        with fits.open(self.files["stars"]) as hdul:
            self.assertEqual(hdul[2].data["VIGNET"].shape, (info["selected"], 25, 25))

    def fails(self, message):
        with self.assertRaisesRegex(PipelineValueError, message):
            pm._select_stack(self.files, None)

    def test_source_of_the_ldac_headers_is_named(self):
        with fits.open(self.files["sex"]) as hdul:
            hdus = [h.copy() for h in hdul]
        os.truncate(self.files["sex"], 3000)
        with self.assertRaisesRegex(PipelineValueError, f"^{self.files['sex']}: "):
            pm._write_ldac(self.files["stars"], self.files["sex"], hdus)

    def test_damaged_input_is_named(self):
        for size in (300_000, 1000):  # in the pixels or the table, in the first header
            for key in ("background", "satmap", "weight", "image", "sex"):
                with open(self.files[key], "r+b") as f:
                    whole = f.read()
                    f.truncate(min(size, len(whole) - 2880))
                with self.subTest(key, size=size):
                    self.fails(self.files[key])
                with open(self.files[key], "wb") as f:
                    f.write(whole)
        with fits.open(self.files["sex"]) as hdul:
            start = hdul[1].fileinfo()["datLoc"]
            whole = [h.copy() for h in hdul]
        # inside the header of extension 1, before and inside its data
        for size in (3000, start, start + 40):
            fits.HDUList(whole).writeto(self.files["sex"], overwrite=True)
            os.truncate(self.files["sex"], size)
            with self.subTest("sex", size=size):
                self.fails(self.files["sex"])
        fits.HDUList(whole[:2]).writeto(self.files["sex"], overwrite=True)
        self.fails(f"^{self.files['sex']}: 1 extensions for 1 detectors")
        columns = [c for c in whole[2].columns if c.name != "FLUX_MAX"]
        table = fits.BinTableHDU.from_columns(columns)
        fits.HDUList([*whole[:2], table]).writeto(self.files["sex"], overwrite=True)
        self.fails(rf"^{self.files['sex']}\[2\]: no \['FLUX_MAX'\]")
        with fits.open(self.files["image"], mode="update") as hdul:
            del hdul[1].header["SATURATE"]
        self.fails(r"T_01.*\[1\]: SATURATE")

    def test_programming_errors_keep_their_type(self):
        """Only what is wrong with a file is a pipeline error that names it."""
        hdu = model_hdu(np.stack([gaussian().astype("f4")] * 6))
        for name, run in (
            ("select_psf_stars", lambda: pm._select_stack(self.files, None)),
            ("psf_fwhm", lambda: pm._check_model(hdu, "T", {"hdu": 1})),
            ("psf_ellipticity", lambda: pm._check_model(hdu, "T", {"hdu": 1})),
        ):
            with (
                self.subTest(name),
                mock.patch.object(pm, name, side_effect=KeyError("bug")),
                self.assertRaises(KeyError),
            ):
                run()


class TestFailedPrograms(unittest.TestCase):
    """A program that fails after it wrote readable files stops the step."""

    setUp = TestSelectStack.setUp

    def run_step(self, end_sex: str, end_psfex: str) -> None:
        with tempfile.TemporaryDirectory() as d:
            for key in ("image", "weight", "satmap"):
                os.symlink(
                    self.files[key], os.path.join(d, os.path.basename(self.files[key]))
                )
            planes = np.stack([gaussian().astype("f4")] * 6)
            model = os.path.join(d, "model.psf")
            fits.HDUList([fits.PrimaryHDU(), model_hdu(planes)]).writeto(model)
            sex = f'[ -s "$input" ] && cp {self.files["sex"]} "$CATALOG_NAME"\n'
            sex += f'cp {self.files["background"]} "$CHECKIMAGE_NAME"\n{end_sex}'
            psfex = '[ -s "$input" ] || exit 9\n'
            psfex += f'cp "{model}" "$PSF_DIR/T_01.stack.psf"\n{end_psfex}'
            setup = make_test_setup(
                d,
                build_psf_photometry=True,
                build_stacks=True,
                qc_plots=False,
                bin_sex=program(d, "sex", sex),
                bin_psfex=program(d, "psfex", psfex),
            )
            pm.build_stack_psf_models([os.path.join(d, "T_01.stack.fits")], setup)

    def test_step_stops(self):
        for ends, name, code in (
            (("exit 3", ""), "/sex", 3),
            (("", "exit 4"), "/psfex", 4),
        ):
            with self.subTest(name), self.assertRaises(CalledProcessError) as e:
                self.run_step(*ends)
            self.assertEqual(e.exception.returncode, code)
            self.assertIn(name, e.exception.cmd)

    def test_path_with_a_space(self):
        """SExtractor and PSFEx split it, also if the shell does not."""
        with tempfile.TemporaryDirectory(prefix="one tile ") as d:
            setup = make_test_setup(d, build_psf_photometry=True)
            with self.assertRaisesRegex(PipelineValueError, "one tile .*no spaces"):
                pm.build_stack_psf_models([os.path.join(d, "T_01.stack.fits")], setup)


class TestQcPlots(unittest.TestCase):
    def test_only_with_qc_plots(self):
        """The programs are replaced, SExtractor by one that leaves empty files."""
        plots = ("plot_stack_models", "plot_stack_variation", "plot_stack_summary")
        others = ("_correct_stack_models", "_select_stack")
        new = dict.fromkeys(plots + others, mock.DEFAULT)
        for on in (True, False):
            with self.subTest(qc_plots=on), tempfile.TemporaryDirectory() as d:
                setup = make_test_setup(
                    d,
                    build_psf_photometry=True,
                    build_stacks=True,
                    qc_plots=on,
                    bin_sex=program(
                        d, "sex", 'touch "$CATALOG_NAME" "$CHECKIMAGE_NAME"'
                    ),
                    bin_psfex=program(d, "psfex", "exit 0"),
                )
                stack = os.path.join(d, "T_01.stack.fits")
                for suffix in (".fits", ".weight.fits", ".satmap.fits"):
                    open(stack.replace(".fits", suffix), "w").close()
                with mock.patch.multiple(pm, **new) as mocks:
                    mocks["_select_stack"].return_value = [{"hdu": 1}]
                    pm.build_stack_psf_models([stack], setup)
                self.assertEqual([mocks[n].called for n in plots], [on] * 3)
                path = mocks["_select_stack"].call_args[0][1]
                self.assertEqual(path is not None, on)


class TestSetupSwitch(unittest.TestCase):
    def test_needs_tile(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(PipelineValueError, "needs build_tile"):
                make_test_setup(d, build_psf_photometry=True, build_tile=False)
            for stacks in (True, False):  # without: the kept file of an earlier run
                setup = make_test_setup(
                    d, build_psf_photometry=True, build_stacks=stacks
                )
                self.assertEqual(os.path.isdir(setup.folders["psf"]), stacks)
                shutil.rmtree(setup.folders["object"])
            self.assertTrue(setup.folders["psf"].endswith("processing/psf/"))


class TestEmpiricalResidualCorrection(unittest.TestCase):
    def _synthetic_psf_and_stars(self, n_stars=400, sigma=0.78, seed=7):
        rng = np.random.default_rng(seed)
        hdr = fits.Header(
            {
                "POLNAXIS": 2,
                "POLNGRP": 1,
                "POLNAME1": "XWIN_IMAGE",
                "POLNAME2": "YWIN_IMAGE",
                "POLDEG1": 2,
                "POLZERO1": 500.0,
                "POLSCAL1": 500.0,
                "POLZERO2": 500.0,
                "POLSCAL2": 500.0,
                "PSF_SAMP": 0.5,
            }
        )
        yy, xx = (np.mgrid[:49, :49] - 24) * 0.5
        true_psf = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        true_psf /= true_psf.sum() * 0.25  # unit integral per image pixel

        # Perturbed PSFEx model with an artificial negative ringing dip at dx = -2 px
        model_psf = true_psf.copy()
        model_psf[24, 20] = -0.006 * true_psf.max()
        coeffs = np.zeros((6, 49, 49), dtype=float)
        coeffs[0] = model_psf

        dtype = [
            ("XWIN_IMAGE", "f8"),
            ("YWIN_IMAGE", "f8"),
            ("SNR_WIN", "f8"),
            ("VIGNET", "f4", (25, 25)),
        ]
        cat = np.zeros(n_stars, dtype=dtype)
        cat["XWIN_IMAGE"] = rng.uniform(50, 950, n_stars)
        cat["YWIN_IMAGE"] = rng.uniform(50, 950, n_stars)
        cat["SNR_WIN"] = rng.uniform(80, 1000, n_stars)
        grid = np.arange(-12, 13, dtype=float)
        for i in range(n_stars):
            x0 = cat["XWIN_IMAGE"][i] - 1.0
            y0 = cat["YWIN_IMAGE"][i] - 1.0
            dx, dy = x0 - np.round(x0), y0 - np.round(y0)
            sy, sx = np.broadcast_arrays(
                24 + (grid[:, None] - dy) / 0.5, 24 + (grid[None, :] - dx) / 0.5
            )
            flux = rng.uniform(5000, 30000)
            cat["VIGNET"][i] = (
                flux * map_coordinates(true_psf, [sy, sx], order=3, mode="constant")
            ).astype("f4")
        return hdr, coeffs, true_psf, cat

    def _flux_errors(self, planes, truth, hdr) -> np.ndarray:
        """Error of the fitted flux of a star, model and star both through the renderer of
        the tile, for the four half-pixel phases at three places of the detector."""
        r = np.geomspace(4, 300, 20)
        renderer = psfmix._Renderer(psfwing.Wing(r, 2e-4 * (r / 6) ** -3), "T")
        x, y, dx, dy = (
            q.ravel().astype(float)
            for q in np.meshgrid([260, 500, 740], [500], [0, 0.49], [0, 0.49])
        )
        star, model = (
            renderer.stamps(
                renderer.cores(pm.psf_model_at(hdr, p, x, y)), dy, dx, 19, False
            )[0]
            for p in (truth, planes)
        )
        return (star * model).sum((1, 2)) / (model * model).sum((1, 2)) - 1

    def _observe(self, truth, hdr, cat, flux, noise=5.0, neighbors=0) -> None:
        """New cutouts of the stars in ``cat``: spatial model ``truth``, noise, and per
        star ``neighbors`` others at random places with fluxes that do not depend on its
        own."""
        rng = np.random.default_rng(11)
        g = np.arange(-12.0, 13)
        x, y = cat["XWIN_IMAGE"], cat["YWIN_IMAGE"]
        for i, p in enumerate(pm.psf_model_at(hdr, truth, x, y)):
            image = rng.normal(0, noise, (25, 25))
            places = [(0.0, 0.0, flux[i])]
            for r, a in rng.uniform((1.5, 0), (12, 2 * np.pi), (neighbors, 2)):
                places.append((r * np.cos(a), r * np.sin(a), 60 / rng.uniform(0.03, 1)))
            for ex, ey, f in places:
                dx, dy = (q[i] - np.round(q[i]) + e for q, e in ((x, ex), (y, ey)))
                at = np.broadcast_arrays(
                    24 + (g[:, None] - dy) * 2, 24 + (g[None, :] - dx) * 2
                )
                image += f * map_coordinates(p, at, order=3)
            cat["VIGNET"][i] = image
        cat["SNR_WIN"] = flux / 40

    def test_recovers_the_psf(self):
        hdr, coeffs, true_psf, cat = self._synthetic_psf_and_stars()
        out, why = pm.correct_psf_residuals(hdr, coeffs, cat)
        self.assertEqual(why, "")
        self.assertLess(
            abs(out[0, 24, 20] - true_psf[24, 20]),
            0.3 * abs(coeffs[0, 24, 20] - true_psf[24, 20]),
        )
        np.testing.assert_array_equal(out[1:], coeffs[1:])
        delta = out[0] - coeffs[0]
        r = np.hypot(*(np.mgrid[:49, :49] - 24)) * 0.5
        self.assertFalse(delta[r >= pm.CORR_RADIUS + 0.5].any())
        for i, j in np.ndindex(2, 2):  # every half-pixel phase keeps its sum
            self.assertAlmostEqual(delta[i::2, j::2].sum(), 0, places=10)

    def _ringing_model(self, n: int, sigma=0.8):
        """Header, true planes with a width that changes over the detector, the planes of
        a model that rings, and stars without cutouts: in one phase only 1 in 8."""
        hdr, _, _, cat = self._synthetic_psf_and_stars(n_stars=n)
        r = np.hypot(*(np.mgrid[:49, :49] - 24)) * 0.5
        rng = np.random.default_rng(2)

        def gauss(s):
            return np.exp(-(r**2) / 2 / s**2) / (2 * np.pi * s**2)

        truth = np.zeros((6, 49, 49))
        truth[0], truth[1] = gauss(sigma), gauss(sigma + 0.05) - gauss(sigma - 0.05)
        model = truth.copy()
        ringing = 0.02 * np.cos(np.pi * r) * np.exp(-(r**2) / 8)
        model[0] += ringing * truth.max()
        half = rng.integers(2, size=(2, n))
        half[:, half.any(0) & (rng.random(n) < 0.4)] = 0
        for c, h in zip(("XWIN_IMAGE", "YWIN_IMAGE"), half):
            cat[c] = np.round(cat[c]) + 0.5 * h + rng.uniform(-0.2, 0.2, n)
        return hdr, truth, model, cat

    def test_flux_of_a_spatial_model(self):
        """Noisy stars, a PSF that changes over the detector, few stars in some phases and
        planes as PSFEx stores them. All fluxes stay good to 8 mmag (most of it is the same
        for all stars and goes into the zero point), and they differ less with the
        position."""
        hdr, truth, model, cat = self._ringing_model(400)
        self._observe(truth, hdr, cat, np.geomspace(4e3, 4e4, 400))
        out, why = pm.correct_psf_residuals(hdr, model.astype("f4"), cat)
        self.assertEqual(why, "")
        before, after = (self._flux_errors(q, truth, hdr) for q in (model, out))
        self.assertGreater(np.ptp(before), 0.008)
        self.assertLess(np.ptp(after), 0.007)
        self.assertLess(np.abs(after).max(), 0.008)

    def test_neighbors_do_not_disturb_the_correction(self):
        hdr, truth, model, cat = self._ringing_model(400)
        flux = np.geomspace(4e3, 4e4, 400)
        self._observe(truth, hdr, cat, flux, neighbors=5)
        ring = np.hypot(*np.mgrid[-12:13, -12:13])
        light = cat["VIGNET"][:, (ring > 4) & (ring < 9)].mean(1) * 113 / flux
        self.assertGreater(light.mean(), 0.01)  # of the star, on the area of 6 px
        out, _ = pm.correct_psf_residuals(hdr, model, cat)
        errors = self._flux_errors(out, truth, hdr)
        self.assertLess(np.ptp(errors), 0.007)
        self.assertLess(np.abs(errors).max(), 0.008)

    def test_models_that_stay(self):
        """The reason is given."""
        hdr, coeffs, _, cat = self._synthetic_psf_and_stars()
        wide, wide_coeffs, _, wide_cat = self._synthetic_psf_and_stars(sigma=1.27)
        faint = cat.copy()
        faint["SNR_WIN"][:201] = 49
        centered = cat.copy()
        for c in ("XWIN_IMAGE", "YWIN_IMAGE"):
            centered[c] = np.round(centered[c])
        for h, planes, stars, message in (
            (wide, wide_coeffs, wide_cat, "FWHM 3.0"),
            (hdr, coeffs, faint, "199 stars, 200 needed"),
            (hdr, coeffs, centered, r"\[400, 0, 0, 0\] stars in the half-pixel phases"),
        ):
            with self.subTest(message):
                out, why = pm.correct_psf_residuals(h, planes, stars)
                self.assertRegex(why, message)
                np.testing.assert_array_equal(out, planes)

    def test_star_without_a_positive_flux(self):
        """It is left out, and counts no longer for the stars needed."""
        hdr, coeffs, _, cat = self._synthetic_psf_and_stars()
        negative = cat.copy()
        negative["VIGNET"][7] *= -1
        out, why = pm.correct_psf_residuals(hdr, coeffs, negative)
        expected, _ = pm.correct_psf_residuals(hdr, coeffs, np.delete(cat, 7))
        self.assertEqual(why, "")
        np.testing.assert_array_equal(out, expected)
        self.assertFalse(np.array_equal(out[0], coeffs[0]))
        out, why = pm.correct_psf_residuals(hdr, coeffs, negative[:200])
        self.assertEqual(why, "199 stars, 200 needed")
        np.testing.assert_array_equal(out, coeffs)

    def test_bad_model(self):
        hdr, coeffs, _, cat = self._synthetic_psf_and_stars()
        with self.assertRaisesRegex(PipelineValueError, "49 x 49 .* not .47, 47"):
            pm.correct_psf_residuals(hdr, coeffs[:, 1:-1, 1:-1], cat)

    def _write(self, folder: str, planes: list[np.ndarray], hdr, cat) -> dict[str, str]:
        """Model file with one detector per entry of ``planes``, all with the same stars
        if ``cat`` is not a list."""
        files = {k: os.path.join(folder, f"T_01.stack.{k}") for k in ("psf", "cat")}
        models, stars = [fits.PrimaryHDU()], [fits.PrimaryHDU()]
        cats = cat if isinstance(cat, list) else [cat] * len(planes)
        for p, c in zip(planes, cats, strict=True):
            models.append(model_hdu(p.astype("f4")))
            models[-1].header.update(hdr)
            stars += [fits.BinTableHDU(), fits.BinTableHDU(c)]
        fits.HDUList(models).writeto(files["psf"], overwrite=True)
        fits.HDUList(stars).writeto(files["cat"], overwrite=True)
        return {"model": files["psf"], "stars": files["cat"]}

    def test_correct_stack_models(self):
        """The second detector has a wide PSF, the third too few stars."""
        hdr, coeffs, _, cat = self._synthetic_psf_and_stars()
        wide = self._synthetic_psf_and_stars(sigma=1.27)[1]
        with tempfile.TemporaryDirectory() as d:
            stars = [cat, cat, cat[:199]]
            files = self._write(d, [coeffs, wide, coeffs], hdr, stars)
            infos = [{"hdu": 1}, {"hdu": 2}, {"hdu": 3}]
            with self.assertLogs(pm.log) as logs:
                pm._correct_stack_models(files, infos)
            self.assertRegex(
                " ".join(logs.output),
                r"psf\[2\]: .* not corrected: FWHM 3.*psf\[3\]: .*: 199 stars",
            )
            self.assertEqual(
                sorted(os.listdir(d)), ["T_01.stack.cat", "T_01.stack.psf"]
            )
            expected = (pm.correct_psf_residuals(hdr, coeffs, cat)[0], wide, coeffs)
            with fits.open(files["model"]) as f:
                for hdu, info, planes, on in zip(
                    f[1:], infos, expected, (True, False, False), strict=True
                ):
                    self.assertEqual(
                        (hdu.header["PSFCORR"], info["corrected"]), (on, on)
                    )
                    self.assertEqual(info["accepted"], 100)
                    new = np.asarray(hdu.data["PSF_MASK"][0], dtype=float)
                    np.testing.assert_allclose(new, planes, atol=1e-7)
                    self.assertAlmostEqual(info["fwhm"], pm.psf_fwhm(new[0], 0.5))

    def test_file_that_cannot_be_corrected(self):
        """The error names the file, and the model file stays as it was. The checks are
        those of the corrected models too."""
        hdr, coeffs, _, cat = self._synthetic_psf_and_stars()
        nan, saddle = coeffs.copy(), coeffs.copy()
        nan[0, 24, 24] = np.nan
        saddle[4] = (
            -5 * coeffs[0]
        )  # term xy: positive in the center, not in two corners
        no_cutouts = recfunctions.drop_fields(cat, "VIGNET")
        for name, second, cards, stars, message in (
            ("NaN", nan, {}, cat, r"T_01.stack.psf\[2\]: .*not finite"),
            ("corner", saddle, {}, cat, r"T_01.stack.psf\[2\]: .*not positive"),
            ("few", coeffs, {"ACCEPTED": 49}, cat, r"T_01.stack.psf\[1\]: .* 49 stars"),
            ("cutouts", coeffs, {}, no_cutouts, "^/.*T_01.stack.cat: .*VIGNET"),
        ):
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                files = self._write(
                    d, [coeffs, second], fits.Header({**hdr, **cards}), stars
                )
                with open(files["model"], "rb") as f:
                    before = f.read()
                with self.assertRaisesRegex(PipelineValueError, message):
                    pm._correct_stack_models(files, [{"hdu": 1}, {"hdu": 2}])
                with open(files["model"], "rb") as f:
                    self.assertEqual(f.read(), before)
                self.assertEqual(len(os.listdir(d)), 2)

    def test_missing_or_damaged_files(self):
        hdr, coeffs, _, cat = self._synthetic_psf_and_stars()
        with tempfile.TemporaryDirectory() as d:
            files = self._write(d, [coeffs], hdr, cat)
            for key in ("model", "stars"):
                other = os.path.join(d, "none")
                with self.assertRaisesRegex(PipelineFileNotFoundError, f"^{other}: "):
                    pm._correct_stack_models({**files, key: other}, [{"hdu": 1}])
            with self.assertRaisesRegex(PipelineValueError, "1 models for 2 detectors"):
                pm._correct_stack_models(files, [{"hdu": 1}, {"hdu": 2}])
            with open(files["model"], "r+b") as f:
                f.truncate(1000)
            with self.assertRaisesRegex(PipelineValueError, f"^{files['model']}: "):
                pm._correct_stack_models(files, [{"hdu": 1}])


if __name__ == "__main__":
    unittest.main()

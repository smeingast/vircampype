"""Fit of a tile with crowdsource (tools/psffit.py) on a small synthetic tile."""

import os
import pickle
import re
import shutil
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from functools import partial
from multiprocessing.connection import Connection
from unittest import mock

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from scipy import ndimage
from scipy.spatial import cKDTree

from vircampype.external.crowdsource import crowdsource_base as cb
from vircampype.pipeline.errors import (
    PipelineError,
    PipelineFileNotFoundError,
    PipelineValueError,
)
from vircampype.tools import psffit, psfmix
from vircampype.tools.detection import build_background
from vircampype.tools.miscellaneous import skycoord2visionsid
from vircampype.tools.psffit import SIZE, TileFit, make_blocks, read_window, window_psf
from vircampype.tools.psfinputs import PsfInputs, detector_hdus
from vircampype.tools.psfmix import write_mix

NOISE, SKY = 5.0, 20.0
SATURATE = 30000.0
SATSTAR = (700.3, 400.6)  # x, y


def _send_half_a_result(path: str) -> None:
    """In a worker: its result stops in the middle, then the file ``path`` is there."""

    def send(self, data):
        os.write(self.fileno(), bytes(data)[: len(data) // 2])
        with open(path, "w"):
            time.sleep(300)

    Connection._send = send


class SmallTile:
    """Files of a tile of one window (four blocks) with one exposure of the same size. The
    PSF is a Gaussian (``fwhm`` in px, ``corr`` = xy / (sx sy)) with a power law wing;
    ``step`` (px) between the stars."""

    def __init__(
        self, folder: str, fwhm: float = 2.355, corr: float = 0, step: int = 58
    ):
        self.folder, self.fwhm, self.corr = folder, fwhm, corr
        rng = np.random.default_rng(1)
        header = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"})
        header["CRVAL1"], header["CRVAL2"] = 280.0, -37.0
        header["CRPIX1"] = header["CRPIX2"] = 600.0
        header["CUNIT1"] = header["CUNIT2"] = "deg"
        header["CD1_1"], header["CD1_2"] = 0.0, -9.26e-5
        header["CD2_1"], header["CD2_2"] = -9.26e-5, 0.0
        header["FILTER"], header["OFFSET_I"] = "H", 1
        header["SATURATE"], header["GAIN"], header["GAINREF"] = SATURATE, 100.0, 100.0
        weight = np.full((SIZE, SIZE), 1 / NOISE**2, "f4")
        weight[900:930, 200:260] = 0  # no data
        self.path_tile = self.path("T.fits")
        self.path_mix = self.path("T.psfmix.fits")
        self.path_background = self.path("T.background.fits")
        paths = [self.path_tile, self.path("T.weight.fits"), self.path("T.satmap.fits")]

        # exposure and kept file
        hdus = [fits.PrimaryHDU(header=header), fits.ImageHDU(weight, header)]
        for name in (".fits", ".weight.fits", ".satmap.fits"):
            fits.HDUList(hdus).writeto(self.path(f"T_01.resamp{name}"))
        fits.writeto(paths[1], weight, header)
        for kind, value in (("mjd.eff", 58000.5), ("exptime", 60), ("nimg", 2)):
            data = np.full((SIZE, SIZE), value, "u2" if kind == "nimg" else "f8")
            fits.writeto(self.path(f"T.{kind}.fits"), data, header)
        blank = np.zeros((SIZE, SIZE), "f4")
        fits.writeto(self.path_tile, blank, header)
        fits.HDUList([fits.PrimaryHDU(), self._model()]).writeto(
            self.path("T_01.resamp.psf")
        )
        scale = Table(rows=[(1, 1, 1.0)], names=("EXPOSURE", "DETECTOR", "G"))
        r = np.geomspace(4, 300, 20)
        wing = Table({"R": r, "S": 2e-4 * (r / 6) ** -3})
        tables = [(scale, "SCALE"), (wing, "TILE_LAW"), (wing, "I_001")]
        self.inputs = PsfInputs(
            band="H",
            path_tile=self.path_tile,
            path_weight=paths[1],
            path_satmap=paths[2],
            path_catalog=self.path("T.full.fits.tab"),
            shape=(SIZE, SIZE),
            saturate=SATURATE,
            gain=100.0,
            n_sources=0,
            detectors=detector_hdus(
                [self.path("T_01.resamp.fits")],
                header,
                "H",
                [self.path("T_01.resamp.satmap.fits")],
            ),
        )
        tables = [fits.BinTableHDU(t, name=n) for t, n in tables]
        tables[0].header["PSFWINGR"] = 300.0
        self.tables, self.path_cliplog = tables, self.path("T.clip.log")
        open(self.path_cliplog, "w").close()
        self.write_mix()

        # stars at least 0.69 x step apart, drawn with the PSF that is fitted later
        grid = np.arange(25, SIZE - 25, step)
        far = step * 9 / 58
        x, y = (
            g.ravel() + rng.uniform(-far, far, g.size) for g in np.meshgrid(grid, grid)
        )
        far = np.hypot(x - SATSTAR[0], y - SATSTAR[1]) > 40
        far &= ~((np.abs(x - 230) < 45) & (np.abs(y - 915) < 30))
        self.x, self.y = x[far], y[far]
        self.flux = 10 ** rng.uniform(2.6, 4.8, self.x.size)  # S/N 20 to 3500
        image = rng.normal(SKY, NOISE, (SIZE + 400, SIZE + 400))
        mix = psfmix.read_mix(self.path_mix, self.path_tile)
        psf = psfmix.MixedPSF(mix, 0, 0, SIZE, "test")
        stars = zip(np.r_[self.x, SATSTAR[0]], np.r_[self.y, SATSTAR[1]])
        for (x0, y0), f in zip(stars, np.r_[self.flux, 1e7]):
            i, j = round(y0) + 200, round(x0) + 200
            stamp = psf(y0, x0, stampsz=399)
            image[i - 199 : i + 200, j - 199 : j + 200] += f * stamp
        image = image[200:-200, 200:-200].astype("f4")
        sat = image > SATURATE
        image[sat] = SATURATE
        i, j = round(SATSTAR[1]), round(SATSTAR[0])
        hollow = np.s_[i - 1 : i + 2, j - 1 : j + 2]  # reads low and is not marked
        image[hollow], sat[hollow] = -500, False
        image[weight == 0] = np.nan
        fits.writeto(self.path_tile, image, header, overwrite=True)
        fits.writeto(paths[2], sat.astype("u1"), header)
        build_background(*paths, self.path_background, fwhm_px=2.4, sigfac=1.0)
        cat = Table({"XWIN_IMAGE": self.x + 1, "YWIN_IMAGE": self.y + 1})
        cat["FLUX_MAX"] = (self.flux * 0.15).astype("f4")
        cat["NUMBER"], cat["IMAFLAGS_ISO"] = np.arange(len(cat)) + 1, 0
        hdus = [fits.PrimaryHDU(), fits.BinTableHDU(), fits.BinTableHDU(cat)]
        fits.HDUList(hdus).writeto(self.inputs.path_catalog)
        self.write_mix()

    def write_mix(self) -> None:
        write_mix(
            self.path_mix, self.inputs, self.folder, self.tables, self.path_cliplog
        )

    def strip(self, x: float, y: float, flux: float) -> None:
        """A star, and data only in the first 20 columns of tile and exposure."""
        mix = psfmix.read_mix(self.path_mix, self.path_tile)
        stamp = psfmix.MixedPSF(mix, 0, 0, SIZE, "test")(y, x, stampsz=59)
        i, j = round(y), round(x)
        with fits.open(self.path_tile, mode="update") as f:
            f[0].data[i - 29 : i + 30, : j + 30] += flux * stamp[:, 29 - j :]
            f[0].data[:, 20:] = np.nan
        for name in ("T.weight", "T.satmap", "T_01.resamp.weight"):
            with fits.open(self.path(f"{name}.fits"), mode="update") as f:
                f[-1].data[:, 20:] = 0
        psfmix._close_weights()
        self.write_mix()

    def tilt(self, slope: float) -> None:
        """The sum of the PSF model changes with x as 1 + slope x."""
        hdus = [fits.PrimaryHDU(), self._model(slope)]
        fits.HDUList(hdus).writeto(self.path("T_01.resamp.psf"), overwrite=True)

    def _model(self, slope: float | None = None) -> fits.BinTableHDU:
        y, x = np.mgrid[-24:25, -24:25] / 2 / (self.fwhm / 2.355)
        r2 = (x**2 + y**2 - 2 * self.corr * x * y) / (1 - self.corr**2)
        terms = [1.0] if slope is None else [1.0, slope, 0.0]  # 1, x, y
        n = len(terms)
        planes = (np.array(terms)[:, None, None] * np.exp(-r2 / 2))[None]
        column = fits.Column(
            name="PSF_MASK", format=f"{n * 2401}E", dim=f"(49,49,{n})", array=planes
        )
        hdu = fits.BinTableHDU.from_columns([column])
        cards = {"POLNAXIS": 2, "POLNGRP": 1, "POLDEG1": n // 2, "PSF_SAMP": 0.5}
        for k, name in ((1, "XWIN_IMAGE"), (2, "YWIN_IMAGE")):
            cards |= {f"POLNAME{k}": name, f"POLZERO{k}": 0.0, f"POLSCAL{k}": 1.0}
        hdu.header.update(cards)
        return hdu

    def path(self, name: str) -> str:
        return os.path.join(self.folder, name)

    def fit(self, n_workers: int = 1) -> TileFit:
        mix = psfmix.read_mix(self.path_mix, self.path_tile)
        return TileFit(self.inputs, self.path_background, mix, n_workers)


class TestBlocks(unittest.TestCase):
    def test_cores_cover_the_tile_once(self):
        shape = (2100, 1500)
        seen = np.zeros(shape, int)
        for b in make_blocks(shape):
            seen[b.on_tile] += 1
            self.assertTrue(
                0 <= b.x0 <= shape[1] - SIZE and 0 <= b.y0 <= shape[0] - SIZE
            )
            rows, columns = b.core
            self.assertEqual(rows.stop - rows.start, b.cy1 - b.cy0)
            self.assertTrue(rows.start >= 0 and columns.stop <= SIZE)
        self.assertTrue((seen == 1).all())
        x = np.array([1023.49, 1023.5, 1499.4])
        inside = [b.in_core(x, np.zeros(3)).tolist() for b in make_blocks(shape)[:2]]
        self.assertEqual(inside, [[True, False, False], [False, True, True]])

    def test_margin_holds_every_star_that_reaches_the_core(self):
        shape, half = (3 * SIZE, 3 * SIZE), psfmix.STAMP_MAX // 2
        for b in make_blocks(shape):
            for start, low, high, size in (
                (b.x0, b.cx0, b.cx1, shape[1]),
                (b.y0, b.cy0, b.cy1, shape[0]),
            ):
                self.assertLessEqual(start, max(0, low - half))
                self.assertGreaterEqual(start + SIZE, min(size, high + half))

    def test_numbers_of_the_blocks(self):
        numbers = [b.number for b in make_blocks((2100, 3000))]
        self.assertEqual(numbers, [0, 1, 2, 100, 101, 102, 200, 201, 202])
        numbers = [b.number for b in make_blocks((2100, 120 * 1024))]
        self.assertEqual(numbers, list(range(3 * 120)))  # unique on a wide tile

    def test_tile_smaller_than_a_window(self):
        with self.assertRaisesRegex(
            PipelineValueError, "^3000 x 1423 px, needs 1424 px"
        ):
            make_blocks((SIZE - 1, 3000))


class TestDoubleRows(unittest.TestCase):
    def test_one_row_per_source_at_the_edge_of_two_blocks(self):
        rows = [  # x, block, valid
            (0.0, 1, True),  # the lower block number
            (0.4, 2, True),
            (10.0, 1, False),  # a valid row wins against the lower number
            (10.4, 2, True),
            (20.0, 1, True),  # same block: two sources
            (20.4, 1, True),
            (30.0, 1, True),  # too far
            (31.0, 2, True),
            (41.4, 3, True),  # a chain: 40.7 goes, so it cannot take 41.4 with it
            (40.0, 1, True),
            (40.7, 2, True),
            (50.0, 1, False),
            (50.1, 2, False),
        ]
        x, block, valid = zip(*rows)
        cat = Table({"X_TILE": x, "Y_TILE": np.zeros(len(x))})
        cat["BLOCK"], cat["VALID"] = block, valid
        double = psffit._double_rows(cat, 0.9)
        self.assertEqual(np.flatnonzero(double).tolist(), [1, 2, 10, 12])
        self.assertEqual(len(psffit._double_rows(cat[:0], 0.9)), 0)

    def test_two_sources_of_one_block_near_a_row_of_the_other(self):
        """0.6 px from the row of the other block, 1.2 px from each other."""

        def double(y, block, valid=True):
            cat = Table({"X_TILE": np.where(np.array(block) == block[0], -0.1, 0.1)})
            cat["Y_TILE"], cat["BLOCK"], cat["VALID"] = y, block, valid
            return np.flatnonzero(psffit._double_rows(cat, 0.9)).tolist()

        self.assertEqual(double([0.0, -0.6, 0.59], [1, 2, 2]), [2])  # the nearest
        self.assertEqual(double([0.0, -0.6, 0.6], [1, 2, 2]), [1])
        # the other numbers: the two rows have priority, the single one goes
        self.assertEqual(double([0.0, -0.6, 0.6], [2, 1, 1]), [0])
        self.assertEqual(double([0.0, -0.6, 0.6], [2, 1, 1], [True, False, False]), [1])
        # two sources in both blocks: each has its partner
        self.assertEqual(double([0.0, 0.8, 0.3, 0.9], [1, 1, 2, 2]), [2, 3])


class TestTileFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.addClassCleanup(psfmix._close_weights)
        cls.tile = SmallTile(tmp.name)

    def in_process(self) -> TileFit:
        """The worker state in this process."""
        fit = self.tile.fit()
        psffit._load(fit.tile)
        return fit

    def test_window_masks(self):
        block = self.in_process().blocks[0]
        win = read_window(block)
        self.assertFalse(win.good[900:930, 200:260].any())
        i, j = round(SATSTAR[1]), round(SATSTAR[0])
        self.assertTrue(win.sat[i - 2 : i + 3, j - 2 : j + 3].all())  # hollow core
        self.assertFalse((win.good & win.sat).any())
        self.assertGreater(win.good.mean(), 0.998)
        self.assertEqual(win.satstars.tolist(), [0])
        np.testing.assert_allclose(win.start[:, 0], SATSTAR, atol=0.5)
        np.testing.assert_allclose(win.sigma[win.good], NOISE, rtol=0.15)

    def test_fit_of_a_tile(self):
        results = []
        for n in (1, 2):
            path = self.tile.path(f"images_{n}.fits")
            before = dict(os.environ)
            with self.tile.fit(n) as fit:
                k_sigma, blocks = fit.noise()
                results.append((k_sigma, fit.fit(k_sigma, blocks, path), path))
            self.assertEqual(dict(os.environ), before)
        (k_sigma, cat, path), (k_two, cat_two, path_two) = results
        self.assertAlmostEqual(k_sigma, 1, delta=0.1)
        self.assertAlmostEqual(fit.match_px, 0.3 / (9.26e-5 * 3600))  # 0.3 arcsec
        self.assertEqual(len(blocks), 4)

        # number of processes: the same bytes
        self.assertEqual(k_two, k_sigma)
        self.assertEqual(cat_two.colnames, cat.colnames)
        for c in cat.colnames:
            self.assertEqual(np.array(cat_two[c]).tobytes(), np.array(cat[c]).tobytes())
        with fits.open(path) as f, fits.open(path_two) as g:
            model, sky = f[0].data, f["SKY"].data
            np.testing.assert_array_equal(model, g[0].data)
            np.testing.assert_array_equal(sky, g["SKY"].data)

        # the stars come back with their flux, position and error
        tile = self.tile
        valid = cat[cat["VALID"]]
        d = np.hypot(
            valid["X_TILE"][:, None] - tile.x, valid["Y_TILE"][:, None] - tile.y
        )
        k = d.argmin(axis=0)
        self.assertEqual(len(set(k)), tile.x.size)
        others = np.delete(np.asarray(valid["SNR"]), k)  # peaks of the noise
        self.assertLess(len(others), 20)
        self.assertLess(others.max(initial=0), 7)
        self.assertLess(d.min(axis=0).max(), 0.2)
        found = valid[k]
        pull = (found["FLUX"] - tile.flux) / found["DFLUX"]
        self.assertAlmostEqual(np.median(pull), 0, delta=0.4)
        self.assertAlmostEqual(1.4826 * np.median(np.abs(pull)), 1, delta=0.35)
        pull = (found["X_TILE"] - tile.x) / found["DX"]  # DX belongs to X
        self.assertAlmostEqual(1.4826 * np.median(np.abs(pull)), 1, delta=0.4)
        np.testing.assert_allclose(found["SNR"], found["FLUX"] / found["DFLUX"])
        # a star has the size of its PSF
        psf = window_psf(fit.blocks[0], self.window()[1])
        own = np.asarray(psf(np.array([600.0]), np.array([600.0]), stampsz=19), float)
        zero, all_ = np.zeros(1), np.ones_like(own, bool)
        size = psffit.source_shapes(own, own, all_, zero, zero, fit.tile.fwhm)[0]
        bright = found[found["SNR"] > 100]
        np.testing.assert_allclose(bright["FWHM"], size[0], rtol=0.05)
        self.assertAlmostEqual(np.median(bright["FWHM"]) / size[0], 1, delta=0.005)
        self.assertLess(np.median(bright["ELLIPTICITY"]), 0.02)
        self.assertAlmostEqual(np.median(sky), SKY, delta=1)
        i, j = np.rint(tile.y).astype(int), np.rint(tile.x).astype(int)
        self.assertGreater(np.corrcoef(model[i, j], tile.flux)[0, 1], 0.95)

        # stamps: bright stars and the saturated one get larger ones
        self.assertEqual(set(cat["STAMPSZ"]), {19, 59, 399})
        d = np.hypot(cat["X_TILE"] - SATSTAR[0], cat["Y_TILE"] - SATSTAR[1])
        star = cat[np.argmin(d)]
        self.assertLess(d.min(), 0.3)
        self.assertEqual(star["STAMPSZ"], 399)
        self.assertFalse(star["VALID"])
        self.assertEqual(star["SATSTAR"], 0)
        self.assertEqual(set(cat["SATSTAR"]), {-1, 0})
        self.assertEqual((cat["STAMPSZ"] == 399).sum(), 1)
        self.assertAlmostEqual(star["FLUX"] / 1e7, 1, delta=0.05)

    def test_coverage(self):
        """A row without a finite epoch and exposure time > 0 is not VALID, and does not
        replace the row of the other block that has both."""
        tile = self.tile
        x = [1023.3, 500.0, 504.0, 508.0, 512.0, 516.0]  # block 0
        images = {"mjd.eff": 58000.5, "exptime": 60.0, "nimg": 2}
        for kind, value in images.items():
            images[kind] = np.full((SIZE, SIZE), value)
        images["nimg"][:, 1023] = 0
        images["mjd.eff"][:, 500], images["mjd.eff"][:, 504] = np.nan, 0
        images["exptime"][:, 508], images["exptime"][:, 512] = 0, np.inf
        path, header = tile.path("C.fits"), fits.getheader(tile.path_tile)
        fits.writeto(path, np.zeros((SIZE, SIZE), "f4"), header)
        for kind, data in images.items():
            fits.writeto(tile.path(f"C.{kind}.fits"), data, header)

        def rows(x, block):
            cat = Table({"X_TILE": x, "Y_TILE": np.full(len(x), 100.0)})
            cat["BLOCK"], cat["VALID"], cat["PSF_FALLBACK"] = block.number, True, 0.0
            cat["SATSTAR"] = -1
            for c in ("DFLUX", "DX", "DY", "SNR", "RCHI2", "DSPREAD_MODEL"):
                cat[c] = 1.0
            cat["XYCORR"] = 0.0
            if len(x) > 1:  # no error of the double row that has no coverage
                cat["DX"][0] = np.nan
            numbers = {"iterations": 5, "at_limit": 0, "noise": 1.0}
            return cat, *np.zeros((2, *image[block.on_tile].shape)), numbers

        fit, image = tile.fit(), images["nimg"]
        fit.tile = replace(fit.tile, path_tile=path)
        blocks = fit.blocks[:2]
        found = [rows(np.array(v), b) for v, b in zip((x, [1023.7]), blocks)]
        result = enumerate(found)
        with (
            mock.patch.object(fit, "run", return_value=result),
            self.assertLogs("vircampype.tools.psffit", "INFO") as logs,
        ):
            cat = fit.fit(1.0, blocks, tile.path("C.images.fits"))
        self.assertIn(
            " 1 double rows at their edges removed, 4 rows wi", logs.output[1]
        )
        self.assertEqual(cat["X_TILE"].tolist(), [*x[1:], 1023.7])
        self.assertEqual(cat["VALID"].tolist(), [False] * 4 + [True] * 2)
        self.assertEqual(cat["EXPTIME"].dtype, np.dtype("f4"))
        self.assertEqual(cat["EXPTIME"][-2:].tolist(), [60, 60])
        self.assertEqual(cat["MJD"][-1], 58000.5)
        header["CRPIX1"] += 1  # the three images must be on one grid
        fits.writeto(tile.path("C.exptime.fits"), data, header, overwrite=True)
        with (
            mock.patch.object(fit, "run", return_value=enumerate(found)),
            self.assertRaisesRegex(PipelineValueError, "C.exptime.fits: not on the"),
        ):
            fit.fit(1.0, blocks, tile.path("C.images.fits"))

    def test_failed_block_stops_the_run_and_is_named(self):
        with self.tile.fit(1) as fit:
            jobs = {k: (7, k) for k in (1, 2, 5)}
            done = dict(fit.run(divmod, jobs, "test"))
            self.assertEqual(done, {1: (7, 0), 2: (3, 1), 5: (1, 2)})
            jobs = {7: (-1,)} | {k: (0.5,) for k in range(20, 60)}
            start = time.monotonic()
            with self.assertLogs("vircampype.tools.psffit", "ERROR") as logs:
                with self.assertRaisesRegex(
                    PipelineError, "T, test: block 0007 failed: ValueError"
                ):
                    list(fit.run(time.sleep, jobs, "test"))
            self.assertIn("ValueError", logs.output[0])
            list(fit.run(divmod, {1: (1, 1)}, "test"))  # after what still ran
            self.assertLess(time.monotonic() - start, 10)  # not the 20 s of all jobs
            with self.assertRaisesRegex(
                PipelineError, "T, test: a worker process died"
            ):
                list(fit.run(os._exit, {1: (1,)}, "test"))
            # the pool is broken: now it is submit() that fails
            with self.assertRaisesRegex(
                PipelineError, "T, test: a worker process died"
            ):
                list(fit.run(divmod, {1: (1, 1)}, "test"))
        with fit:  # new processes
            self.assertEqual(dict(fit.run(divmod, {1: (1, 1)}, "test")), {1: (1, 0)})

    def test_error_does_not_wait_for_the_other_blocks(self):
        fit = self.tile.fit(2)
        with self.assertLogs("vircampype.tools.psffit", "ERROR"):
            with self.assertRaisesRegex(PipelineError, "block 0002 failed"), fit:
                workers = fit._pool._processes
                list(fit.run(divmod, {1: (1, 1)}, "test"))  # they are running
                start = time.monotonic()
                jobs = {k: (-1 if k == 2 else 300,) for k in range(1, 9)}
                list(fit.run(time.sleep, jobs, "test"))
        self.assertLess(time.monotonic() - start, 20)
        self.assertEqual(len(workers), 2)
        self.assertFalse(any(p.is_alive() for p in workers.values()))
        with fit:  # and it can be used again
            self.assertEqual(dict(fit.run(divmod, {1: (1, 1)}, "test")), {1: (1, 0)})

    def test_error_while_a_block_sends_its_result(self):
        """Without an end of the half result the pool would wait for the rest."""
        fit, sent = self.tile.fit(1), self.tile.path("half_is_sent")
        fit.__enter__()
        self.addCleanup(lambda: fit._pool and fit.__exit__(ValueError, None, None))
        fit._pool.submit(_send_half_a_result, sent)
        deadline = time.monotonic() + 60
        while not os.path.exists(sent) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(os.path.exists(sent))
        pool, (worker,) = fit._pool, fit._pool._processes.values()
        end = threading.Thread(target=fit.__exit__, args=(ValueError, None, None))
        end.start()
        end.join(20)
        waits = end.is_alive()
        if waits:  # the old way out, so that the test ends
            worker.kill()
            pool._result_queue._writer.close()
            end.join()
        self.assertFalse(waits)
        self.assertFalse(worker.is_alive())

    def test_workers_that_cannot_be_stopped(self):
        """The first error is reported, and all is cleaned up."""
        fit, before = self.tile.fit(1), dict(os.environ)
        broken = mock.patch.object(fit, "_kill_workers", side_effect=AttributeError)
        with self.assertLogs("vircampype.tools.psffit", "ERROR") as logs:
            with self.assertRaisesRegex(ValueError, "of the fit"), broken, fit:
                raise ValueError("of the fit")
        self.assertIn("could not be stopped", logs.output[0])
        self.assertEqual(dict(os.environ), before)
        self.assertIsNone(fit._pool)

    def test_output_of_crowdsource_goes_with_an_error(self):
        @psffit.keep_output()
        def fail():
            print("iteration 3")
            raise PipelineValueError("T: bad")

        with self.assertRaises(PipelineValueError) as caught:
            fail()
        error = pickle.loads(pickle.dumps(caught.exception))  # as from a worker
        self.assertEqual(error.crowdsource_output, "iteration 3\n")

    def window(self) -> tuple[psffit.Block, psffit.Window]:
        """The first window without any star: the image is the background."""
        block = self.in_process().blocks[0]
        win = read_window(block)
        win.image = win.background.copy()
        win.good = win.weight > 0
        win.to_sat = np.full(win.good.shape, np.inf)
        win.satstars, win.start = np.zeros(0, int), np.zeros((2, 0))
        return block, win

    def test_noise_of_the_core_only(self):
        """The noise of a block is that of its own core, not of the window around it: two
        blocks with the same window."""
        block, win = self.window()
        psf = window_psf(block, win)
        residual = np.random.default_rng(2).normal(0, 1, win.image.shape)
        residual[:, 1024:] *= 3
        w, none = np.ones(win.image.shape, "f4"), np.zeros(0)
        left, right = make_blocks((SIZE, SIZE))[:2]
        self.assertEqual((left.x0, right.x0, right.cx0), (0, 0, 1024))
        for b, expected in ((left, 1), (right, 3)):
            width = psffit._residual_width(win, residual, w, none, none, psf, b.core)
            self.assertAlmostEqual(width / expected, 1, delta=0.05)
        # too few pixels: no value
        win.good[:, 34:] = False
        found = psffit._residual_width(win, residual, w, none, none, psf, left.core)
        self.assertIsNone(found)

    def test_window_without_a_star(self):
        block, win = self.window()
        cat, model, sky, _ = psffit.fit_window(block, win, window_psf(block, win), 1.0)
        self.assertEqual(len(cat), 0)
        self.assertFalse(model.any())
        self.assertTrue(np.isfinite(sky).all())
        full = psffit._fit_block(block, 1.0)[0]
        with mock.patch.object(psffit, "read_window", return_value=win):
            none = psffit._fit_block(block, 1.0)[0]
            self.assertEqual((len(none), none.dtype), (0, full.dtype))
            # and without any noise there is no width
            self.assertEqual(psffit.noise_width(block), (True, None))

    def test_errors_are_for_the_noise_that_is_left(self):
        """K_SIGMA 1.5 times too large: the same errors, another threshold."""
        fit = self.in_process()
        block, logger = fit.blocks[0], "vircampype.tools.psffit"
        cats, lines = [], []
        for k_sigma in (1.0, 1.5):
            result = [(block.number, psffit._fit_block(block, k_sigma))]
            with (
                mock.patch.object(fit, "run", return_value=result),
                self.assertLogs(logger, "INFO") as logs,
            ):
                cat = fit.fit(k_sigma, [block], self.tile.path(f"k_{k_sigma}.fits"))
            lines.append(logs.output[0])
            cats.append(cat[np.asarray(cat["VALID"]) & (np.asarray(cat["FLUX"]) > 600)])
        a, b = cats
        self.assertGreater(len(a), 200)
        self.assertEqual(len(a), len(b))
        np.testing.assert_allclose(a["X_TILE"], b["X_TILE"], atol=0.05)
        for c in ("DFLUX", "DX", "DY", "SNR", "DSPREAD_MODEL", "RCHI2"):
            ratio = np.asarray(b[c], float) / np.asarray(a[c], float)
            self.assertAlmostEqual(np.median(ratio), 1, delta=0.03, msg=c)
        noise = [float(re.search(r"median ([\d.]+)", line)[1]) for line in lines]
        self.assertAlmostEqual(noise[0], 1, delta=0.05)
        self.assertAlmostEqual(noise[1] * 1.5 / noise[0], 1, delta=0.01)

    def test_position_errors_at_two_seeings(self):
        """Width of (position - truth) / error: x, y, and across the axes, for a PSF that
        is turned to them, so that the errors in x and y are correlated."""
        self.addCleanup(psfmix._close_weights)
        for fwhm in (1.8, 3.2):
            folder = self.enterContext(tempfile.TemporaryDirectory())
            tile = SmallTile(folder, fwhm, corr=0.4, step=30)
            fit = tile.fit()
            psffit._load(fit.tile)
            cat = psffit._fit_block(fit.blocks[0], 1.0)[0]
            cat = cat[np.asarray(cat["VALID"])]
            d, k = cKDTree(np.column_stack([tile.x, tile.y])).query(
                np.column_stack([cat["X_TILE"], cat["Y_TILE"]])
            )
            cat, k = cat[d < 0.5], k[d < 0.5]
            self.assertGreater(len(cat), 1000)
            dx, dy, corr = (np.asarray(cat[c]) for c in ("DX", "DY", "XYCORR"))
            x, y = cat["X_TILE"] - tile.x[k], cat["Y_TILE"] - tile.y[k]
            self.assertGreater(np.median(corr), 0.3)
            for pull in (
                np.append(x / dx, y / dy),
                (x + y) / np.sqrt(dx**2 + dy**2 + 2 * corr * dx * dy),
                (x - y) / np.sqrt(dx**2 + dy**2 - 2 * corr * dx * dy),
            ):
                width = 1.4826 * np.median(np.abs(pull))
                self.assertAlmostEqual(width, 1, delta=0.05, msg=f"{fwhm} px")

    def test_noise_between_the_blocks(self):
        """The value of a block at its center, no steps, no value: that of the nearest
        block with one."""
        blocks = make_blocks((2100, 3000))  # cores of 1024 px, the last 52 and 952 px
        noise = {0: 0.8, 1: 1.2, 2: 1.0, 100: 1.1, 101: None, 102: 1.3, 200: 0.9}
        x = np.array([511.5, 1535.5, 2523.5])
        rows = [[0.8, 1.2, 1.0], [1.1, None, 1.3], [0.9, 0.9, 1.3]]
        for y, row in zip((511.5, 1535.5, 2073.5), rows):
            found = psffit._noise_at(blocks, noise, x, np.full(3, y))
            if row[1] is None:  # three blocks are as near
                self.assertIn(found[1], (1.2, 1.1, 1.3))
                row[1] = found[1]
            np.testing.assert_allclose(found, row, rtol=1e-12)
        x = np.arange(-1, 3001.0)  # over all edges
        found = psffit._noise_at(blocks, noise, x, np.full(len(x), 100.0))
        self.assertLess(np.abs(np.diff(found)).max(), 0.4 / 1023)
        self.assertAlmostEqual(found[1025], 1.0, delta=1e-3)  # half way
        self.assertEqual((found[0], found[-1]), (0.8, 1.0))
        self.assertEqual(psffit._noise_at(blocks[:1], {0: None}, x[:1], x[:1]), [1])

    def star(self, win: psffit.Window, psf: psfmix.MixedPSF) -> float:
        """Adds a star at x = 300.3, y = 600.2 to a window; returns its flux."""
        flux = 90 * NOISE * 3
        win.image[571:630, 271:330] += flux * psf(600.2, 300.3, stampsz=59)
        return flux

    def records(self, satmap: np.ndarray, name: str) -> TileFit:
        """The worker state for the tile with another saturation map."""
        tile, path = self.tile, self.tile.path(f"{name}.satmap.fits")
        fits.writeto(path, satmap.astype("u1"), fits.getheader(tile.path_tile))
        mix = psfmix.read_mix(tile.path_mix, tile.path_tile)
        inputs = replace(tile.inputs, path_satmap=path)
        fit = TileFit(inputs, tile.path_background, mix, 1)
        psffit._load(fit.tile)
        return fit

    def test_partly_marked_ring_is_one_source(self):
        """One marked pixel, and the core below the sky: no other source on the ring."""
        satmap = fits.getdata(self.tile.inputs.path_satmap)
        rows, columns = np.nonzero(satmap)
        satmap[:] = 0
        satmap[rows[0], columns[0]] = 1
        fit = self.records(satmap, "ring")
        self.assertEqual(fit.tile.records.shape, (2, 1))
        np.testing.assert_allclose(fit.tile.records[:, 0], SATSTAR, atol=0.6)
        block, win = fit.blocks[0], read_window(fit.blocks[0])
        self.assertTrue(win.sat[rows, columns].all())
        i, j = round(SATSTAR[1]), round(SATSTAR[0])
        core = np.s_[i - 1 : i + 2, j - 1 : j + 2]
        self.assertTrue((win.image[core] < 0).all() and win.sat[core].all())
        cat = psffit._fit_block(block, 1.0)[0]
        d = np.hypot(cat["X_TILE"] - SATSTAR[0], cat["Y_TILE"] - SATSTAR[1])
        self.assertEqual((d < 20).sum(), 1)
        row = cat[np.argmin(d)]
        self.assertLess(d.min(), 0.3)
        self.assertEqual(
            (row["SATSTAR"], row["VALID"], row["STAMPSZ"]), (0, False, 399)
        )
        self.assertAlmostEqual(row["FLUX"] / 1e7, 1, delta=0.05)

    def test_mask_does_not_depend_on_the_window(self):
        """Pixels just outside a window count, those far away do not."""
        shape = 2 * SIZE, 2 * SIZE
        blocks = make_blocks(shape)
        x0 = {b.x0 for b in blocks}
        edges = sorted(x0 | {x + SIZE for x in x0})
        rng = np.random.default_rng(1)
        pixels = rng.integers(0, SIZE * 2, (2, 500))
        near = np.array(
            [(e + k, e + m) for e in edges for k in (-1, 0) for m in (-2, 1)]
        )
        near = near[(near >= 0).all(axis=1) & (near < 2 * SIZE).all(axis=1)]
        pixels = np.hstack([pixels, near.T])
        full = np.zeros(shape, bool)
        full[tuple(pixels)] = True
        full = ndimage.binary_dilation(full, np.ones((3, 3)))
        for b in blocks:
            window = np.s_[b.y0 : b.y0 + SIZE, b.x0 : b.x0 + SIZE]
            sat = psffit._to_saturated(b, pixels) == 0
            np.testing.assert_array_equal(sat, full[window])
        none = psffit._to_saturated(blocks[0], np.zeros((2, 0), int))
        self.assertTrue((none == np.inf).all())

    def test_zones_around_a_star_outside_the_window(self):
        """Sky and deblend zone are distances to the grown mask, inside the window or not."""
        fit = self.in_process()
        x, y = np.meshgrid(np.arange(SIZE), np.arange(SIZE))

        def zones(row, column):
            psffit._TILE[0] = replace(fit.tile, pixels=np.array([[row], [column]]))
            win = read_window(fit.blocks[0])
            stop = mock.patch.object(cb, "fit_im", side_effect=InterruptedError)
            with stop as solver, self.assertRaises(InterruptedError):
                psffit.fit_window(fit.blocks[0], win, None, 1.0)
            whole = solver.call_args.kwargs["dq"] & cb.nodeblend_maskbit > 0
            return win.sat, whole, psffit._blank_sky(win, fit.tile.fwhm)

        _, split, blank = zones(-9999, -9999)
        self.assertFalse(split.any())
        # one pixel at the last column, 1, 2, 30, 61 and 62 px outside
        for column in np.array([0, 1, 2, 30, 61, 62]) + SIZE - 1:
            away = np.hypot(
                np.maximum(column - 1 - x, 0), np.maximum(np.abs(y - 500) - 1, 0)
            )
            sat, whole, sky = zones(500, column)
            with self.subTest(column=column):
                np.testing.assert_array_equal(sat, away == 0)
                np.testing.assert_array_equal(whole, away <= 12)
                np.testing.assert_array_equal(sky, blank & (away > 60))
        self.assertGreater((blank & ~zones(500, SIZE + 1)[2]).sum(), 500)

    def test_two_records_of_one_star(self):
        """A ring with a gap and a pixel in it: two records, and the fit puts both on the
        star. One row, so that every ID is unique; the log names the other."""
        satmap = np.zeros((SIZE, SIZE))
        satmap[597:604, 297:304] = 1
        satmap[598:603, 298:303] = satmap[600, 303] = 0
        satmap[600, 300] = 1
        fit = self.records(satmap, "split")
        self.assertEqual(fit.tile.records.shape, (2, 2))
        block, win = fit.blocks[0], read_window(fit.blocks[0])
        self.assertTrue(win.sat[596:605, 296:305].all())
        win.image = win.background.copy()
        light = np.zeros((SIZE + 400, SIZE + 400), "f4")
        light[601:1000, 301:700] = 1e6 * window_psf(block, win)(600.2, 300.3, 399)
        win.image += light[200:-200, 200:-200]
        with mock.patch.object(psffit, "read_window", return_value=win):
            result = psffit._fit_block(block, 1.0)
        with (
            mock.patch.object(fit, "run", return_value=iter([(0, result)])),
            self.assertLogs("vircampype.tools.psffit", "INFO") as logs,
        ):
            cat = fit.fit(1.0, [block], self.tile.path("split.images.fits"))
        ids = skycoord2visionsid(SkyCoord(cat["RA"], cat["DEC"], unit="deg"))
        self.assertEqual(len(set(ids)), len(cat))
        (row,) = cat[cat["SATSTAR"] >= 0]
        self.assertAlmostEqual(row["X_TILE"], 300.3, delta=0.05)
        self.assertAlmostEqual(row["Y_TILE"], 600.2, delta=0.05)
        self.assertAlmostEqual(row["FLUX"] / 1e6, 1, delta=0.03)
        self.assertIn("1 saturated stars; 1 without a row", logs.output[-1])
        self.assertIn("(300, 600)", logs.output[-1])

    def test_repeated_last_pass_is_counted(self):
        block, win = self.window()
        psf = window_psf(block, win)
        self.star(win, psf)
        win.satstars, win.start = np.arange(1), np.array([[700.0], [300.0]])
        win.image[290:311, 690:711] += 20  # light, so that the record stays until then
        original, calls = cb.fit_once, []

        def fit_once(ims, x, y, *args, **kwargs):
            calls.append(len(x))
            result = original(ims, x, y, *args, **kwargs)
            if len(calls) == 5:
                k = np.argmin(np.hypot(x - 300, y - 700))
                result[0][0][k] = -1
            return result

        with mock.patch.object(cb, "fit_once", fit_once):
            cat, *_, numbers = psffit.fit_window(block, win, psf, 1.0)
        self.assertEqual(calls[5:], [calls[4] - 1])
        self.assertEqual(numbers["iterations"], 6)
        self.assertNotIn(0, cat["SATSTAR"])

    def test_bright_pixels_alone_are_not_masked(self):
        """Good pixels may be above SATURATE of the tile."""
        satmap = np.zeros((SIZE, SIZE))
        win = read_window(self.records(satmap, "zero").blocks[0])
        self.assertFalse(win.sat.any())
        self.assertTrue((win.image[win.good] >= SATURATE).any())

    def test_record_at_the_edge_of_the_tile(self):
        satmap = np.zeros((SIZE, SIZE))
        satmap[599:602, 0:3] = 1
        fit = self.records(satmap, "edge")
        self.assertEqual(fit.tile.records[:, 0].tolist(), [1, 600])
        block, win = fit.blocks[0], read_window(fit.blocks[0])
        self.assertFalse(win.good[598:603, 0:4].any())
        psf, light = window_psf(block, win), np.zeros((SIZE + 400, SIZE + 400), "f4")
        light[601:1000, 2:401] = 1e6 * psf(600.4, 1.3, stampsz=399)
        win.image += light[200:-200, 200:-200]
        with mock.patch.object(psffit, "read_window", return_value=win):
            cat = psffit._fit_block(block, 1.0)[0]
        (row,) = cat[cat["SATSTAR"] == 0]
        self.assertFalse(row["VALID"])
        self.assertAlmostEqual(row["X_TILE"], 1.3, delta=0.1)
        self.assertAlmostEqual(row["Y_TILE"], 600.4, delta=0.1)
        self.assertAlmostEqual(row["FLUX"] / 1e6, 1, delta=0.05)

    def test_record_that_the_fits_move_across_the_edge_of_two_blocks(self):
        """One row, of the block with the center of its pixels, whatever the two fits do;
        a star that is not saturated has one of the block where it is, or of both."""
        satmap = np.zeros((SIZE, SIZE))
        satmap[100, 1022:1025] = 1  # center at 1023, in block 0
        fit = self.records(satmap, "seam")
        blocks = fit.blocks[:2]
        self.assertEqual([b.cx0 for b in blocks], [0, 1024])

        def rows(x, star, near=()):
            """The catalog when fit_window returns a source at ``x`` in block 0 and in
            block 1, and in both a normal star at each of ``near``."""
            found = []
            for b, at in zip(blocks, x):
                cat = full[np.zeros(1 + len(near), int)]
                cat["X_TILE"], cat["Y_TILE"] = [at, *near], 100.0
                cat["BLOCK"], cat["SATSTAR"] = b.number, [star] + [-1] * len(near)
                cat["VALID"] = cat["SATSTAR"] < 0
                found.append((cat, *np.zeros((2, SIZE, SIZE), "f4"), dict(numbers)))
            with mock.patch.object(psffit, "fit_window", side_effect=found):
                result = [(b.number, psffit._fit_block(b, 1.0)) for b in blocks]
            with mock.patch.object(fit, "run", return_value=iter(result)):
                cat = fit.fit(1.0, blocks, self.tile.path("seam.images.fits"))
            return list(zip(cat["BLOCK"].tolist(), cat["X_TILE"].tolist()))

        block, win = self.window()
        psf = window_psf(block, win)
        self.star(win, psf)
        full, *_, numbers = psffit.fit_window(block, win, psf, 1.0)
        psffit._load(fit.tile)
        for x in (
            (1023.7, 1023.3),
            (1023.3, 1023.7),
            (1025.0, 1026.0),
            (1021.0, 1022.0),
        ):
            with self.subTest(x=x):
                self.assertEqual(rows(x, 0), [(0, x[0])])
        # a normal star next to it, which is VALID and in the other block, stays too, and
        # does not take the row of the record
        self.assertEqual(
            rows((1023.3, 1023.3), 0, [1023.6]), [(0, 1023.3), (1, 1023.6)]
        )
        self.assertEqual(
            rows((1023.7, 1023.7), 0, [1023.4]), [(0, 1023.7), (0, 1023.4)]
        )
        # a normal star that both blocks put into the other one is lost
        self.assertEqual(rows((1023.7, 1023.3), -1), [])
        self.assertEqual(rows((1023.3, 1023.7), -1), [(0, 1023.3)])  # one of two

    def test_log_of_the_records_without_a_row(self):
        """Saturated pixels without any light around them."""
        satmap = np.zeros((SIZE, SIZE))
        satmap[300:303, 500:503] = satmap[800, 90] = 1
        fit = self.records(satmap, "lost")
        block, win = fit.blocks[0], read_window(fit.blocks[0])
        win.image = win.background.copy()
        win.image[290:313, 490:513] -= 20  # a hole
        win.image[797:804, 87:94] += 20
        with mock.patch.object(psffit, "read_window", return_value=win):
            result = psffit._fit_block(block, 1.0)
        self.assertEqual(result[0]["SATSTAR"].max(), 1)
        self.assertNotIn(0, result[0]["SATSTAR"])
        with (
            mock.patch.object(fit, "run", return_value=iter([(0, result)])),
            self.assertLogs("vircampype.tools.psffit", "INFO") as logs,
        ):
            fit.fit(1.0, [block], self.tile.path("lost.images.fits"))
        self.assertIn("1 saturated stars; 1 without a row", logs.output[-1])
        self.assertIn("(501, 301)", logs.output[-1])
        # of many the first 20
        fit.tile = replace(fit.tile, records=np.tile(fit.tile.records, 15))
        with (
            mock.patch.object(fit, "run", return_value=iter([(0, result)])),
            self.assertLogs("vircampype.tools.psffit", "INFO") as logs,
        ):
            fit.fit(1.0, [block], self.tile.path("lost.images.fits"))
        self.assertIn("29 without a row", logs.output[-1])
        self.assertEqual(logs.output[-1].count("("), 20)
        self.assertTrue(logs.output[-1].endswith(", ..."))

    def test_more_memory_than_the_limit(self):
        """An error before anything is allocated, also if only one source is left after
        pruning. Many sources and large stamps count together."""
        block, win = self.window()
        psf = window_psf(block, win)
        self.star(win, psf)
        # two saturated stars where there is nothing
        win.satstars, win.start = np.arange(2), np.array([[700, 900], [300, 800.0]])
        need = 1.8e9 + 68 * (2 * 399**2 + 19**2) + 3 * 0.11e6
        with mock.patch.object(psffit, "MAX_BYTES", need):
            psffit.fit_window(block, win, psf, 1.0)
        error = "^3 sources, 2 of them saturated stars with stamps of 399 px, need about 1.8 GB"
        with (
            mock.patch.object(psffit, "MAX_BYTES", need - 1),
            mock.patch.object(psffit.cb, "build_psf_list") as stamps,
            self.assertRaisesRegex(PipelineError, error),
        ):
            psffit.fit_window(block, win, psf, 1.0)
        stamps.assert_not_called()

    def test_block_at_the_limit_of_passes(self):
        """Only if the last pass still found many new sources."""
        block, win = self.window()
        psf = window_psf(block, win)
        self.star(win, psf)
        for passes, at_limit in ((4, 0), (3, 0)):
            with mock.patch.object(psffit, "MAX_ITER", passes):
                numbers = psffit.fit_window(block, win, psf, 1.0)[3]
            self.assertEqual(numbers, {"iterations": passes + 1, "at_limit": at_limit})
        busy = psffit.cb.fit_im
        with mock.patch.object(psffit.cb, "fit_im", partial(busy, fewstars=0)):
            numbers = psffit.fit_window(block, win, psf, 1.0)[3]
        self.assertEqual(numbers, {"iterations": 11, "at_limit": 1})

    def test_window_with_little_coverage(self):
        for share in (0.6, 0.4):
            with self.subTest(share=share):
                block, win = self.window()
                win.good[:, round(share * SIZE) :] = False
                psf = window_psf(block, win)
                flux = self.star(win, psf)
                cat = psffit.fit_window(block, win, psf, 1.0)[0]
                self.assertEqual(len(cat), 1)
                self.assertTrue(cat["VALID"][0])
                self.assertAlmostEqual(cat["X_TILE"][0], 300.3, delta=0.01)
                self.assertAlmostEqual(cat["Y_TILE"][0], 600.2, delta=0.01)
                self.assertAlmostEqual(cat["FLUX"][0] / flux, 1, delta=0.01)

    def test_strip_beside_the_detection_grid(self):
        """Data only in 20 columns, where no point of the 64 px grid lies."""
        tile, star = SmallTile(self.enterContext(tempfile.TemporaryDirectory())), 1e4
        tile.strip(10.2, 300.4, star)
        with tile.fit() as fit:
            res = dict(fit.run(psffit.noise_width, {0: (fit.blocks[0],)}, "test"))
            self.assertEqual(res, {0: (True, None)})  # no sky far from the edge
            blocks = [b for b in fit.blocks if b.cx0 == 0]
            cat = fit.fit(1.0, blocks, tile.path("images.fits"))
        self.assertLess(cat["X_TILE"][cat["VALID"]].max(), 19.5)
        d = np.hypot(cat["X_TILE"] - 10.2, cat["Y_TILE"] - 300.4)
        row = cat[np.argmin(d)]
        self.assertTrue(row["VALID"])
        self.assertLess(d.min(), 0.05)
        self.assertLess(abs(row["FLUX"] - star) / row["DFLUX"], 5)
        self.assertAlmostEqual(row["FLUX"] / star, 1, delta=0.03)

    def test_psf_of_a_strip_is_that_of_its_pixels(self):
        """Not of the grid or the center of the window: the model is negative there."""
        tile = SmallTile(self.enterContext(tempfile.TemporaryDirectory()))
        tile.tilt(-1 / 600)
        tile.strip(10.2, 300.4, 1e4)
        fit = tile.fit()
        psffit._load(fit.tile)
        psf = window_psf(fit.blocks[0], read_window(fit.blocks[0]))
        one = psf(712.0, 10.0, stampsz=59)
        found = psf.detection(712.0, 712.0, stampsz=59)
        np.testing.assert_allclose(found, one, atol=2e-3 * one.max())

    def test_wings_measured_to_a_smaller_radius(self):
        """Also in a kept file that is used again: a warning if a stamp of 399 px needs
        more than the table of the tile has, below 30 px an error."""
        tile, path = self.tile, self.tile.path("short.psfmix.fits")
        logger = "vircampype.tools.psffit"
        for last, radius in ((202.0, 215.0), (180.0, 190.0), (20.0, 27.0)):
            r = np.geomspace(4, last, 20)
            law = Table({"R": r, "S": 2e-4 * (r / 6) ** -3})
            with fits.open(tile.path_mix) as f:
                f["SCALE"].header["PSFWINGR"] = radius
                f["TILE_LAW"].data = fits.BinTableHDU(law).data
                f.writeto(path, checksum=True, overwrite=True)
            if radius < 30:
                with self.assertRaisesRegex(PipelineValueError, "short.* to 27 px"):
                    psfmix.read_mix(path, tile.path_tile)
                continue
            args = tile.inputs, tile.path_background
            mix = psfmix.read_mix(path, tile.path_tile)
            if last < 199:
                with self.assertLogs(logger, "WARNING") as logs:
                    TileFit(*args, mix, 1)
                self.assertRegex(
                    logs.output[0], "short.* to 180 px, extrapolated to 199"
                )
            else:
                with self.assertNoLogs(logger, "WARNING"):
                    TileFit(*args, mix, 1)

    def test_inputs_are_named(self):
        tile = self.tile
        mix = psfmix.read_mix(tile.path_mix, tile.path_tile)
        path = tile.path("bad.background.fits")
        with fits.open(tile.path_background) as f:
            f[0].header["FWHMPIX"] = 0.0
            f.writeto(path)
        with self.assertRaisesRegex(PipelineValueError, "bad.background.fits: FWHMPIX"):
            TileFit(tile.inputs, path, mix, 1)
        path = tile.path("bad.full.fits.tab")
        with fits.open(tile.inputs.path_catalog) as f:
            f[2].data["XWIN_IMAGE"][5] = np.nan
            f.writeto(path)
        inputs = replace(tile.inputs, path_catalog=path)
        with self.assertRaisesRegex(
            PipelineValueError, "bad.full.fits.tab: 1 sources without a position"
        ):
            TileFit(inputs, tile.path_background, mix, 1)
        with self.assertRaisesRegex(PipelineValueError, "PSFWINGR"):
            other = tile.path("bad.psfmix.fits")
            with fits.open(tile.path_mix) as f:
                del f["SCALE"].header["PSFWINGR"]
                f.writeto(other, checksum=True)
            psfmix.read_mix(other, tile.path_tile)
        fit = self.in_process()
        psffit._TILE[0] = replace(fit.tile, path_weight=tile.path("none.fits"))
        with self.assertRaisesRegex(PipelineFileNotFoundError, "none.fits"):
            read_window(fit.blocks[0])

    def test_statistics_images_before_the_fit(self):
        """They are read after the fit; missing or damaged they stop it before."""
        for kind in ("mjd.eff", "exptime", "nimg"):
            path, away = (self.tile.path(f"{k}.fits") for k in (f"T.{kind}", "away"))
            os.rename(path, away)
            self.addCleanup(os.rename, away, path)
            with self.assertRaisesRegex(PipelineFileNotFoundError, f"T.{kind}.fits"):
                self.tile.fit()
            with open(away, "rb") as f:
                half = f.read()[:5760]
            with open(path, "wb") as f:
                f.write(half)
            with self.assertRaisesRegex(PipelineValueError, f"T.{kind}.fits"):
                self.tile.fit()
            self.doCleanups()

    def test_kept_file_is_checked(self):
        with fits.open(self.tile.path_tile) as f:
            data, header = f[0].data.copy(), f[0].header.copy()
        self.addCleanup(fits.writeto, self.tile.path_tile, data, header, overwrite=True)
        changed = data.copy()
        changed[5, 5] += 1
        fits.writeto(self.tile.path_tile, changed, header, overwrite=True)
        with self.assertRaisesRegex(PipelineValueError, "made with other pixels"):
            self.tile.fit()

    def test_exposures_of_another_weight(self):
        block = self.in_process().blocks[0]
        win = read_window(block)
        win.weight = win.weight * 1.02
        with self.assertRaisesRegex(
            PipelineValueError, "block 0000: exposure weights do"
        ):
            window_psf(block, win)

    def test_rejected_pixels_are_not_in_the_sum_of_the_weights(self):
        """Two exposures, and the coadd rejected 12 % of the pixels of the second: their
        weights add up to that of the tile with its clip log only."""
        tile = SmallTile(self.enterContext(tempfile.TemporaryDirectory()))
        for kind in ("fits", "weight.fits", "satmap.fits", "psf"):
            paths = (tile.path(f"T_{k:02d}.resamp.{kind}") for k in (1, 2))
            shutil.copy(*paths)
        images = [tile.path(f"T_{k:02d}.resamp.fits") for k in (1, 2)]
        header = fits.getheader(tile.path_tile)
        satmaps = [p.replace(".fits", ".satmap.fits") for p in images]
        detectors = detector_hdus(images, header, "H", satmaps)
        tile.inputs = replace(tile.inputs, detectors=detectors)
        rows = [(1, 1, 1.0), (2, 1, 1.0)]
        scale = Table(rows=rows, names=("EXPOSURE", "DETECTOR", "G"))
        scale = fits.BinTableHDU(scale, tile.tables[0].header, name="SCALE")
        _, tile_law, law = tile.tables
        second = fits.BinTableHDU(law.data, name="I_002")
        tile.tables = [scale, tile_law, law, second]
        with fits.open(tile.inputs.path_weight, mode="update") as f:
            f[0].data *= 2
            f[0].data[100:600, 300:800] /= 2
        y, x = np.mgrid[101:601, 301:801]  # 1-based
        rejected = np.column_stack([a.ravel() for a in (np.ones_like(x), x, y, x)])

        for lines, good in ((rejected, True), (rejected[:0], False)):
            np.savetxt(tile.path_cliplog, lines, "%4d %6d %6d %+10g")
            psfmix._close_weights()
            tile.write_mix()
            fit = tile.fit()
            psffit._load(fit.tile)
            block = fit.blocks[0]
            win = read_window(block)
            if good:
                psf = window_psf(block, win)
                np.testing.assert_allclose(
                    psf.total[win.good], win.weight[win.good], rtol=2e-3
                )
            else:
                with self.assertRaisesRegex(
                    PipelineValueError, r"add up .* 12\.\d% of the pixels"
                ):
                    window_psf(block, win)

    def test_too_few_blocks_with_a_noise_width(self):
        with self.tile.fit() as fit:
            res = [(b.number, (True, None)) for b in fit.blocks[:3]]
            res.append((fit.blocks[3].number, (True, 1.0)))
            with mock.patch.object(fit, "run", return_value=iter(res)):
                with self.assertRaisesRegex(
                    PipelineValueError, "in only 1 of 4 blocks with data"
                ):
                    fit.noise()
            res[0] = (res[0][0], (True, 1.2))  # half of the blocks are enough
            with mock.patch.object(fit, "run", return_value=iter(res)):
                k_sigma, blocks = fit.noise()
            self.assertAlmostEqual(k_sigma, 1.1)
            self.assertEqual(len(blocks), 4)

    def test_blocks_without_data_do_not_count_for_the_noise(self):
        tile = self.tile
        for name, first, expected in (("one", 1000, [0]), ("none", 0, [])):
            satmap = np.zeros((SIZE, SIZE), "u1")
            satmap[first:], satmap[:, first:] = 1, 1  # all cores but the first
            path = tile.path(f"{name}.satmap.fits")
            fits.writeto(path, satmap, fits.getheader(tile.path_tile))
            inputs = replace(tile.inputs, path_satmap=path)
            mix = psfmix.read_mix(tile.path_mix, tile.path_tile)
            args = (inputs, tile.path_background, mix, 1)
            with TileFit(*args) as fit:
                if expected:
                    k_sigma, blocks = fit.noise()
                    self.assertAlmostEqual(k_sigma, 1, delta=0.1)
                    self.assertEqual([b.number for b in blocks], expected)
                else:
                    with self.assertRaisesRegex(PipelineValueError, "only 0 of 0 bl"):
                        fit.noise()


class TestShapes(unittest.TestCase):
    FWHM = 2.4  # px, of the tile

    @staticmethod
    def gauss(a, b, angle, dy=0.0, dx=0.0) -> np.ndarray:
        """Stamp of 19 x 19 px, sigmas a and b, the major axis at an angle to x."""
        y, x = np.mgrid[-9:10, -9:10] - np.array([dy, dx])[:, None, None]
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        return np.exp(-(((c * x + s * y) / a) ** 2 + ((c * y - s * x) / b) ** 2) / 2)

    def shapes(self, stamps, own=None, good=None, dy=0.0, dx=0.0) -> tuple:
        stamps = stamps.reshape(-1, 19, 19)
        n = len(stamps)
        own = np.zeros_like(stamps) if own is None else own
        good = np.ones(stamps.shape, bool) if good is None else good
        shift = np.full(n, dy), np.full(n, dx)
        return psffit.source_shapes(stamps, own, good, *shift, self.FWHM)

    def empty(self, *args, **kw) -> None:
        self.assertEqual(
            [np.isnan(v).tolist() for v in self.shapes(*args, **kw)], [[True]] * 2
        )

    def test_gaussians(self):
        """Also turned and between pixels, up to twice as wide as the PSF."""
        for a, b in ((1.0, 1.0), (1.6, 1.1), (2.2, 1.5)):
            for angle in (0, 30, 90, 135):
                for dy, dx in ((0, 0), (0.5, -0.5), (-0.3, 0.2)):
                    stamp = 50 * self.gauss(a, b, angle, dy, dx)
                    size, e = self.shapes(stamp, dy=dy, dx=dx)
                    expected = 2.35482 * np.sqrt(a * b)
                    self.assertAlmostEqual(size[0] / expected, 1, delta=0.002)
                    self.assertAlmostEqual(e[0], 1 - b / a, delta=0.002)

    def test_masked_pixels_are_filled(self):
        """Whatever they contain, NaN too."""
        stamp = self.gauss(1.4, 1.1, 20)
        full = self.shapes(stamp)
        for value in (np.nan, np.inf, -500.0, 3e4):
            bad = stamp.copy()
            bad[8:10, 10:12] = value
            good = bad == stamp
            np.testing.assert_allclose(
                self.shapes(bad, stamp[None], good[None]), full, rtol=1e-12
            )
        self.empty(np.where(good, stamp, np.nan))  # not masked

    def test_no_usable_moments(self):
        stamp = self.gauss(1.2, 1.2, 0)
        self.empty(-stamp)  # negative flux
        self.empty(np.zeros((19, 19)))
        self.empty(np.full((19, 19), np.nan), np.full((1, 19, 19), np.nan))
        y, x = np.mgrid[-9:10, -9:10]
        self.empty(1.0 + 0.1 * (x**2 + y**2))  # wider than any source
        self.empty((np.hypot(x, y) == 0).astype(float))  # one pixel
        noise = np.random.default_rng(1).normal(0, 1, (500, 19, 19))
        size, e = self.shapes(noise)
        np.testing.assert_array_equal(np.isnan(size), np.isnan(e))
        self.assertGreater(np.isnan(size).sum(), 250)
        q = np.isfinite(e)
        self.assertTrue(((e[q] >= 0) & (e[q] < 1) & (size[q] > 0)).all())


class TestStampSizes(unittest.TestCase):
    def test_function_is_restored_after_an_error(self):
        before = cb.get_sizes
        with self.assertRaises(ZeroDivisionError):
            with psffit.stamp_sizes(np.zeros((40, 40))):
                self.assertIsNot(cb.get_sizes, before)
                raise ZeroDivisionError
        self.assertIs(cb.get_sizes, before)

    def test_estimate_of_the_memory(self):
        """Not below a measured peak (GB); many small and many large stamps together."""

        def estimate(small: int, large: int) -> float:
            n = small + large
            with (
                mock.patch.object(psffit, "MAX_BYTES", 0),
                psffit.stamp_sizes(np.zeros((9, 9))),
                self.assertRaisesRegex(PipelineError, "need about") as caught,
            ):
                cb.get_sizes(
                    np.zeros(n), np.zeros(n), None, listed=np.arange(n) < large
                )
            return float(re.search(r"about ([\d.]+) GB", str(caught.exception))[1])

        for small, large, measured in (
            (1000, 0, 1.6),
            (2600, 18, 2.3),
            (45_200, 0, 7.4),
            (71_400, 0, 7.8),
            (32_000, 146, 7.0),
            (0, 919, 11.0),
        ):
            with self.subTest(small=small, large=large):
                self.assertGreaterEqual(estimate(small, large), measured)
        self.assertLess(estimate(80_000, 0), psffit.MAX_BYTES / 1e9)
        self.assertLess(estimate(0, 919), psffit.MAX_BYTES / 1e9)
        self.assertGreater(estimate(79_239, 761), 19)

    def test_stamp_sizes(self):
        peak = np.zeros((60, 60))
        peak[10, 20], peak[30, 30] = 101, 1e6
        x, y = np.array([10.2, 20.0, 30.0, 50.0]), np.array([19.8, 10.0, 30.0, 50.0])
        with psffit.stamp_sizes(peak) as last:
            sizes = cb.get_sizes(x, y, None, listed=np.array([0, 0, 0, 1], bool))
        self.assertEqual(sizes.tolist(), [59, 19, 59, 399])
        self.assertIs(last[0], sizes)


if __name__ == "__main__":
    unittest.main()

"""Kept file and mixed PSF of the tile PSF photometry (tools/psfmix.py)."""

import io
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.table import Table

from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools import psfmix
from vircampype.tools.psfinputs import PsfInputs, detector_hdus, read_clip_log
from vircampype.tools.psfmix import MixedPSF, check_mix, mix_id, read_mix, write_mix
from vircampype.tools.satmap import saturation_map_path

SHAPE = (190, 200)  # tile
SIZE = 180  # window
SIGMA = {(1, 1): 1.0, (1, 2): 1.1, (2, 1): 1.4}  # PSF by offset and detector (px)
SCALE = {(1, 1): 1.01, (1, 2): 1.0, (2, 1): 0.97}
# first tile column and row, shape: rows 100-109 have no exposure in columns < 100,
# exposure 2 covers columns 100 and up
PLACE = {
    (1, 1): (0, 0, (100, 200)),
    (1, 2): (-5, 110, (80, 205)),
    (2, 1): (100, 3, (200, 120)),
}


def _header(x0=0, y0=0, **cards):
    h = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"})
    h["CUNIT1"] = h["CUNIT2"] = "deg"
    h["CRVAL1"], h["CRVAL2"], h["CRPIX1"], h["CRPIX2"] = 280.0, -37.0, 90 - x0, 95 - y0
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -1e-4, 0.0, 0.0, 1e-4
    h.update(cards)
    return h


def _weight(key):
    """Weights around 0.01 with a gradient; detector (2, 1) has a hole."""
    ny, nx = PLACE[key][2]
    y, x = np.mgrid[:ny, :nx]
    w = 0.01 * key[0] * (1 + 0.002 * x + 0.001 * y)
    if key == (2, 1):
        w[10:20, 30:40] = 0
        w[20, 30:40] = 1e-7  # below half a step
    return w.astype("f4")


def _model(sigma: float) -> fits.BinTableHDU:
    """PSFEx model of degree 1 (constant, x, y): Gaussian, 2 % wider per 100 px in x."""
    r2 = (np.mgrid[-24:25, -24:25] ** 2).sum(0) / 4

    def gauss(s):
        return np.exp(-r2 / 2 / s**2) / s**2

    slope = gauss(1.02 * sigma) - gauss(sigma)
    planes = np.array([gauss(sigma), slope, 0 * slope])
    column = fits.Column(
        name="PSF_MASK", format="7203E", dim="(49,49,3)", array=planes[None]
    )
    hdu = fits.BinTableHDU.from_columns([column], name="PSF_DATA")
    cards = {"POLNAXIS": 2, "POLNGRP": 1, "POLDEG1": 1, "PSF_SAMP": 0.5}
    for k, name in ((1, "XWIN_IMAGE"), (2, "YWIN_IMAGE")):
        cards |= {f"POLNAME{k}": name, f"POLZERO{k}": 50.0, f"POLSCAL{k}": 100.0}
    hdu.header.update(cards)
    return hdu


def _wings() -> list[fits.BinTableHDU]:
    r = np.geomspace(4, 300, 20)
    rows = [(*k, g) for k, g in SCALE.items()]
    scale = Table(rows=rows, names=("EXPOSURE", "DETECTOR", "G"))
    factors = {"TILE_LAW": 1.5, "I_001": 1, "I_002": 2}
    laws = {
        k: Table({"R": r, "S": 2e-4 * f * (r / 6) ** -3}) for k, f in factors.items()
    }
    first = fits.BinTableHDU(scale, name="SCALE")
    first.header["PSFWINGR"] = 240.0
    return [
        first,
        *(fits.BinTableHDU(t, name=k) for k, t in laws.items()),
    ]


class Files(unittest.TestCase):
    """Tile, two exposures (2 and 1 detectors) and their models on disk."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(psfmix._close_weights)
        self.folder = tmp.name
        self.tile = self.path("T.fits")
        rng = np.random.default_rng(1)
        header = _header(FILTER="H")
        for name in ("T.fits", "T.weight.fits"):
            data = rng.normal(5, 1, SHAPE).astype("f4")
            fits.writeto(self.path(name), data, header)
        paths = []
        for offset in (1, 2):
            keys = [k for k in PLACE if k[0] == offset]
            paths.append(self.path(f"T_{offset:02d}.resamp.fits"))
            for path, weight in (
                (paths[-1], False),
                (paths[-1].replace(".fits", ".weight.fits"), True),
                (paths[-1].replace(".fits", ".satmap.fits"), False),
            ):
                hdul = fits.HDUList([fits.PrimaryHDU(header=header)])
                for k in keys:
                    h = _header(*PLACE[k][:2], SATURATE=5e3, GAIN=40.0)
                    data = _weight(k) if weight else np.zeros(PLACE[k][2], "f4")
                    hdul.append(fits.ImageHDU(data, h))
                hdul.writeto(path)
            models = [fits.PrimaryHDU(), *(_model(SIGMA[k]) for k in keys)]
            fits.HDUList(models).writeto(self.path(f"T_{offset:02d}.resamp.psf"))
        satmaps = [saturation_map_path(p) for p in paths]
        detectors = detector_hdus(paths, header, "H", satmaps)
        self.inputs = PsfInputs(
            band="H",
            path_tile=self.tile,
            path_weight=self.path("T.weight.fits"),
            path_satmap="",
            path_catalog="",
            shape=SHAPE,
            saturate=3e3,
            gain=200.0,
            n_sources=0,
            detectors=detectors,
        )
        self.mix = self.path("T.psfmix.fits")
        self.cliplog = self.path("T.clip.log")
        self.coadd()

    def path(self, name: str) -> str:
        return os.path.join(self.folder, name)

    def write_cliplog(self, *lines: tuple[int, int, int]) -> None:
        """As SWarp writes it; lines: input, x and y on the tile (1-based)."""
        with open(self.cliplog, "w") as f:
            f.writelines(f"{k:4d} {x:6d} {y:6d} {-3.25:+10g}\n" for k, x, y in lines)

    def coadd(self, *lines: tuple[int, int, int]) -> None:
        """Weight of the tile without the rejected pixels of the exposures, and its log."""
        total = np.zeros(SHAPE, "f4")
        for k, s in enumerate(self.inputs.detectors):
            whole = np.zeros((300, 400), "f4")  # the tile begins at 10, 10
            rows, columns = (
                slice(10 + a, 10 + a + n) for a, n in zip((s.y0, s.x0), s.shape)
            )
            whole[rows, columns] = fits.getdata(s.path_weight, s.hdu)
            whole = whole[10:, 10:]
            for _, x, y in (line for line in lines if line[0] == k):
                whole[y - 1, x - 1] = 0
            total += whole[: SHAPE[0], : SHAPE[1]]
        fits.writeto(
            self.inputs.path_weight, total, _header(FILTER="H"), overwrite=True
        )
        self.write_cliplog(*lines)

    def write(self, **changes):
        inputs = replace(self.inputs, **changes)
        clip_log = read_clip_log(self.cliplog, inputs)
        write_mix(self.mix, inputs, self.folder, _wings(), clip_log)

    def check(self):
        check_mix(self.mix, self.tile, self.inputs.path_weight)


class TestKeptFile(Files):
    def test_round_trip(self):
        self.write()
        self.check()
        mix = read_mix(self.mix, self.tile)
        self.assertEqual((mix.scale, mix.wing_radius), (SCALE, 240))
        r = np.array([5.0, 50.0, 500.0])
        np.testing.assert_allclose(mix.wings[2](r), 4e-4 * (r / 6) ** -3)
        np.testing.assert_allclose(mix.tile_law(r), 3e-4 * (r / 6) ** -3)
        self.assertEqual(len(mix.detectors), 3)
        for s, old, (header, planes) in zip(
            mix.detectors, self.inputs.detectors, mix.models
        ):
            key = (s.exposure, s.detector)
            for name in (
                "exposure",
                "detector",
                "x0",
                "y0",
                "shape",
                "saturate",
                "gain",
            ):
                self.assertEqual(getattr(s, name), getattr(old, name))
            self.assertEqual((s.x0, s.y0, s.shape), PLACE[key])
            model = _model(SIGMA[key])
            np.testing.assert_array_equal(planes, model.data["PSF_MASK"][0])
            for card in model.header:
                if card != "EXTNAME":
                    self.assertEqual(header[card], model.header[card])
            weight = _weight(key)
            with fits.open(s.path_weight) as f:
                kept = f[s.hdu].data
            np.testing.assert_array_equal(kept > 0, weight > 0)
            step = np.median(weight[weight > 0]) / psfmix.LEVELS
            most = np.where(weight < step / 2, step, 0.501 * step)
            self.assertTrue((np.abs(kept - weight) <= most).all())

    def test_order_of_the_detectors_does_not_matter(self):
        self.write()
        first = mix_id(self.mix)
        self.write(detectors=self.inputs.detectors[::-1])
        self.assertEqual(mix_id(self.mix), first)
        keys = [
            (s.exposure, s.detector) for s in read_mix(self.mix, self.tile).detectors
        ]
        self.assertEqual(keys, sorted(keys))

    def test_content_that_is_not_complete(self):
        self.write()
        before = mix_id(self.mix)

        def changed(change) -> None:
            with fits.open(self.mix) as f:
                change(f)
                f.writeto(self.mix, overwrite=True, checksum=True)

        for change, message in (
            (lambda f: f.pop(f.index_of("I_002")), "psfmix.fits: .* laws of exposures"),
            (lambda f: f.pop(f.index_of("SCALE")), "psfmix.fits: .*one table SCALE"),
            (lambda f: f.pop(f.index_of("TILE_LAW")), "fits: .*one table TILE_LAW"),
            (lambda f: f["SCALE"].header.remove("PSFWINGR"), "fits: SCALE: PSFWINGR"),
            (
                lambda f: f.append(fits.BinTableHDU(f["I_001"].data, name="I_1")),
                r"\[I_1\]: second wing law of exposure 1",
            ),
            (
                lambda f: f.pop(f.index_of("PSF_001_02")),
                "fits: WEIGHT_001_02: .*PSF_001_02",
            ),
            (lambda f: f.pop(f.index_of("WEIGHT_002_01")), "scales of other detectors"),
            (lambda f: f["WEIGHT_001_01"].header.remove("GAIN"), "_001_01.*GAIN"),
            (lambda f: f[0].header.remove("BAND"), "psfmix.fits: .*BAND"),
        ):
            with self.subTest(message):
                changed(change)
                with self.assertRaisesRegex(PipelineValueError, message):
                    read_mix(self.mix, self.tile)
                self.write()
        # nothing unusable replaces a good file
        wings = _wings()
        wings[0].data["G"][1] = np.nan
        with self.assertRaisesRegex(PipelineValueError, r"\[SCALE\]: .*bad G"):
            clip_log = read_clip_log(self.cliplog, self.inputs)
            write_mix(self.mix, self.inputs, self.folder, wings, clip_log)
        self.assertEqual(mix_id(self.mix), before)

    def test_pixel_hash(self):
        def digest(*hdus) -> str:
            path = self.path("hash.fits")
            fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(path, overwrite=True)
            return psfmix._pixel_hash(path)

        data = np.arange(12.0).reshape(3, 4)
        first = digest(fits.ImageHDU(data))
        table = fits.BinTableHDU(Table({"A": [1.0]}))
        self.assertEqual(digest(table, fits.ImageHDU(data)), first)
        tiny = data + 1e-12 * (data == 5)  # lost in 32 bits
        for other in (tiny, data.reshape(4, 3), data.astype("f4")):
            self.assertNotEqual(digest(fits.ImageHDU(other)), first)
        with self.assertRaisesRegex(PipelineValueError, "hash.fits"):
            digest(table)

    def test_file_written_twice_has_the_same_identity(self):
        self.write()
        first = mix_id(self.mix)
        with fits.open(self.mix, mode="update", checksum=True) as f:
            f[0].header["CHECKSUM"] = "0" * 16  # as another time of writing
        self.assertEqual(mix_id(self.mix), first)
        self.write()
        self.assertEqual(mix_id(self.mix), first)
        path = self.path("T_02.resamp.weight.fits")
        with fits.open(path, mode="update") as f:
            f[1].data *= 1.005  # same integers, only BSCALE differs
        self.write()
        self.assertNotEqual(mix_id(self.mix), first)

    def test_damaged_or_foreign_file(self):
        with self.assertRaisesRegex(PipelineFileNotFoundError, "T.psfmix.fits"):
            self.check()
        self.write()
        with open(self.mix, "rb") as f:
            whole = f.read()

        def damaged(data: bytes, message: str):
            with open(self.mix, "wb") as f:
                f.write(data)
            with self.assertRaisesRegex(PipelineValueError, message):
                self.check()

        damaged(whole[: len(whole) - 2880], "T.psfmix.fits: damaged")
        k = whole.index(b"PSF_001_02") + 2880 * 3
        damaged(whole[:k] + bytes([whole[k] ^ 1]) + whole[k + 1 :], "damaged")
        with fits.open(io.BytesIO(whole), disable_image_compression=True) as f:
            last = f[-1].fileinfo()["hdrLoc"]
        damaged(whole[:last], "10 of 11 HDUs")
        bare = whole.replace(b"CHECKSUM=", b"CHECKSUX=").replace(
            b"DATASUM ", b"DATASUX "
        )
        damaged(bare, "no CHECKSUM or DATASUM in 11 HDUs")

    def test_file_of_another_version(self):
        """Refused by all that read it, with the step to start from."""
        for change in (
            lambda h: h.remove("MIXVERS"),
            lambda h: h.set("MIXVERS", psfmix.MIX_VERSION - 1),
            lambda h: h.set("MIXVERS", psfmix.MIX_VERSION + 1),
        ):
            self.write()
            with fits.open(self.mix, disable_image_compression=True) as f:
                change(f[0].header)
                f.writeto(self.mix, checksum=True, overwrite=True)
            for read in (
                self.check,
                lambda: psfmix.verify_mix(self.mix, "T"),
                lambda: read_mix(self.mix, self.tile),
                lambda: mix_id(self.mix),
            ):
                message = "T.psfmix.fits: is of another version: reset .* from 'tile'"
                with self.assertRaisesRegex(PipelineValueError, message):
                    read()

    def test_file_of_the_stacks(self):
        """Keys with two digits, OFFSET_I and no version."""
        hdus = [fits.PrimaryHDU(header=fits.Header({"TILE": "T", "BAND": "H"}))]
        hdus[0].header["NHDU"] = 2
        hdus.append(fits.ImageHDU(np.ones((3, 3), "i2"), name="WEIGHT_01_01"))
        hdus[1].header["OFFSET_I"] = 1
        fits.HDUList(hdus).writeto(self.mix, checksum=True)
        for read in (self.check, lambda: read_mix(self.mix, self.tile)):
            with self.assertRaisesRegex(PipelineValueError, "of another version"):
                read()

    def test_names_of_the_exposures(self):
        """Exposure k is file k, also if its name does not fit into a card."""
        path = self.inputs.detectors[-1].path
        new = self.path("a" * 90 + ".fits")
        os.rename(path, new)
        os.rename(path.replace(".fits", ".psf"), new.replace(".fits", ".psf"))
        detectors = [
            replace(s, path=new) if s.path == path else s for s in self.inputs.detectors
        ]
        self.write(detectors=tuple(detectors))
        self.check()
        header = fits.getheader(self.mix)
        self.assertEqual(header["EXP001"], "T_01.resamp.fits")
        self.assertEqual(header["EXP002"], os.path.basename(new))
        self.assertNotIn("EXP003", header)

    def test_file_that_is_not_complete(self):
        """Undamaged, but without something that is needed."""
        for name, message in (
            ("TILE_LAW", "needs one table TILE_LAW, has 0"),
            ("SCALE", "needs one table SCALE, has 0"),
            ("I_002", "wing laws of exposures"),
            ("PSF_001_02", "needs one HDU PSF_001_02"),
            ("WEIGHT_002_01", "needs one HDU WEIGHT_002_01"),
        ):
            with self.subTest(name):
                self.write()
                self.check()
                with fits.open(self.mix, disable_image_compression=True) as f:
                    del f[name]
                    f[0].header["NHDU"] = len(f)
                    f.writeto(self.mix, checksum=True, overwrite=True)
                with self.assertRaisesRegex(
                    PipelineValueError, f"T.psfmix.fits: {message}"
                ):
                    psfmix.verify_mix(self.mix, "T")

    def test_psf_model_that_is_there_twice(self):
        """``read_mix`` would take the first one."""
        self.write()
        with fits.open(self.mix, disable_image_compression=True) as f:
            f.append(f["PSF_001_02"].copy())
            f[0].header["NHDU"] = len(f)
            f.writeto(self.mix, checksum=True, overwrite=True)
        with self.assertRaisesRegex(PipelineValueError, "needs one HDU PSF_001_02$"):
            psfmix.verify_mix(self.mix, "T")

    def test_damaged_weight_is_named(self):
        """The weights are read window by window, long after the file was checked."""
        self.write()
        detector = read_mix(self.mix, self.tile).detectors[0]
        with fits.open(self.mix, disable_image_compression=True) as f:
            where = f[detector.hdu].fileinfo()
        with open(self.mix, "r+b") as f:
            f.seek(where["datLoc"] + where["datSpan"] // 2)
            f.write(b"\xff" * 1000)
        with self.assertRaisesRegex(
            PipelineValueError, rf"psfmix.fits\[{detector.hdu}\]: "
        ):
            psfmix._read_weight(detector, 0, 0, SIZE)

    def test_file_of_another_tile(self):
        self.write()
        other = self.path("U.fits")
        os.link(self.tile, other)
        with self.assertRaisesRegex(PipelineValueError, "of tile T, not U"):
            check_mix(self.mix, other, self.inputs.path_weight)
        with self.assertRaisesRegex(PipelineValueError, "of T H, not"):
            read_mix(self.mix, other)

    def test_pixels_of_the_tile_changed(self):
        self.write()
        with fits.open(self.tile, mode="update") as f:
            f[0].header["PHOTZPER"] = 0.01  # a header change is allowed
        self.check()
        for path in (self.tile, self.inputs.path_weight):
            with self.subTest(path=path), fits.open(path, mode="update") as f:
                f[0].data[17, 23] += 0.001
                f.flush()
                with self.assertRaisesRegex(PipelineValueError, f"than {path}"):
                    self.check()
                self.write()

    def test_band_and_grid_of_the_tile(self):
        self.write()
        data = fits.getdata(self.tile)
        for header, message in (
            (_header(FILTER="J"), "of T H"),
            (_header(x0=0.3, FILTER="H"), "fits: WEIGHT_001_01"),
        ):
            fits.writeto(self.tile, data, header, overwrite=True)
            with self.assertRaisesRegex(PipelineValueError, message):
                read_mix(self.mix, self.tile)

    def test_weights_that_cannot_be_kept(self):
        path = self.path("T_02.resamp.weight.fits")
        self.write()
        before = mix_id(self.mix)
        for value, message in ((5.0, "16-bit"), (np.nan, "no weight above 0")):
            with fits.open(path, mode="update") as f:
                if np.isnan(value):
                    f[1].data[:] = value
                f[1].data[0, 0] = value
            with self.assertRaisesRegex(PipelineValueError, message):
                self.write()
        # the old file is still there, and nothing else
        self.assertEqual(mix_id(self.mix), before)
        self.assertFalse([n for n in os.listdir(self.folder) if n.startswith("tmp")])

    def test_models(self):
        path = self.path("T_01.resamp.psf")
        with fits.open(path, mode="update") as f:
            f[2].header["PSF_SAMP"] = 0.4
        with self.assertRaisesRegex(PipelineValueError, "psf: HDU 2: PSF_SAMP"):
            self.write()
        with fits.open(path, mode="update") as f:
            f[2].header["PSF_SAMP"] = 0.5
            f[1].data["PSF_MASK"][0, 1, 3, 3] = np.nan
        with self.assertRaisesRegex(PipelineValueError, "psf: HDU 1: .*not finite"):
            self.write()
        for card, value, message in (
            ("POLDEG1", None, "POLDEG1"),
            ("POLDEG1", 2, "3 planes for 6 terms"),
            ("POLSCAL2", 0.0, "POLSCAL2 = 0.0 is not positive"),
            ("POLNAME1", "X_IMAGE", "expected one XWIN"),
        ):
            hdu = _model(1.0)
            hdu.header[card] = value
            if value is None:
                del hdu.header[card]
            with (
                self.subTest(message),
                self.assertRaisesRegex(PipelineValueError, f"^T: .*{message}"),
            ):
                psfmix._read_model(hdu, "T")
        with fits.open(path, mode="update") as f:
            del f[2]
        with self.assertRaisesRegex(PipelineValueError, "1 models, other than"):
            self.write()
        os.remove(path)
        with self.assertRaisesRegex(
            PipelineFileNotFoundError, "T_01.resamp.psf: .*from 'psf_models_resampled'"
        ):
            self.write()


class TestClipLog(Files):
    """Pixels of single exposures that the coadd rejected. Input 0 is detector 1 of
    exposure 1, input 2 detector 1 of exposure 2, see PLACE."""

    def kept(self) -> dict[tuple[int, int], np.ndarray]:
        """Weights in the kept file by exposure and detector."""
        out = {}
        with fits.open(self.mix) as f:
            for s in read_mix(self.mix, self.tile).detectors:
                out[s.exposure, s.detector] = np.array(f[s.hdu].data)
        return out

    def test_rejected_pixels_have_no_weight(self):
        self.write()
        before = self.kept()
        # the same tile pixel in two inputs, the corners, not sorted
        self.coadd((2, 151, 81), (0, 151, 81), (1, 1, 111), (0, 1, 1))
        self.write()
        after = self.kept()
        zero = {(1, 1): [(0, 0), (80, 150)], (1, 2): [(0, 5)], (2, 1): [(77, 50)]}
        for key, pixels in zero.items():
            self.assertTrue(all(before[key][p] > 0 for p in pixels))
            new = np.argwhere((before[key] > 0) & (after[key] == 0))
            self.assertEqual([tuple(p) for p in new], pixels)
            same = after[key] > 0
            step = 1e-2 * before[key].max()
            np.testing.assert_allclose(after[key][same], before[key][same], atol=step)
        # the mixture at the pixel is that of the other exposure
        psf = MixedPSF(read_mix(self.mix, self.tile), 10, 5, SIZE, "T")
        _, share = psf.mixture(np.array([75.0, 75.0]), np.array([141.0, 140.0]))
        self.assertEqual(psf.total[75, 140], 0)
        self.assertTrue((share[1][0] > 0) and (share[2][0] > 0))

    def block(self, k: int, x0: int, y0: int, n: int = 40) -> list[tuple]:
        """Lines for n x n pixels of input k from tile pixel (x0, y0), 1-based."""
        return [(k, x, y) for y in range(y0, y0 + n) for x in range(x0, x0 + n)]

    def test_log_of_something_else(self):
        """Empty, not complete, of another order or number of inputs, or shifted: no old
        file is replaced. Exposure 2 covers half of the tile."""
        good = self.block(0, 131, 31) + self.block(1, 21, 131) + self.block(2, 131, 131)
        self.coadd(*good)
        self.write()
        before = mix_id(self.mix)
        order = {0: 2, 1: 0, 2: 1}
        ratio, names = r"median ratio \d\.\d+, \d+\.\d+% of the pixels", "names input"
        for name, lines, message in (
            ("empty", [], ratio),
            ("half of the lines", good[::2], ratio),
            ("first half of the lines", good[: len(good) // 2], ratio),
            ("other order", [(order[k], x, y) for k, x, y in good], ratio),
            ("shifted in x", [(k, x - 1, y) for k, x, y in good], ratio),
            ("shifted in y", [(k, x, y - 1) for k, x, y in good], ratio),
            ("more inputs", [(k + 1, x, y) for k, x, y in good], f"{names} 3"),
            ("negative input", [(k - 1, x, y) for k, x, y in good], f"{names} -1"),
            ("one line", [*good, (480, 1, 1)], f"{names} 480"),
        ):
            with self.subTest(name):
                self.write_cliplog(*lines)
                with self.assertRaisesRegex(
                    PipelineValueError,
                    f"T.clip.log: .*{message}.*: delete the clip log and reset .* 'tile'",
                ):
                    self.write()
                self.assertEqual(mix_id(self.mix), before)

    def test_exposures_in_another_order(self):
        """Same footprint, other weights: every line is on a pixel with weight."""
        path = self.path("T_03.resamp{}")
        for kind in (".fits", ".weight.fits", ".psf"):
            shutil.copy(self.path(f"T_02.resamp{kind}"), path.format(kind))
        with fits.open(path.format(".weight.fits"), mode="update") as f:
            f[1].data *= 1.1
        third = replace(
            self.inputs.detectors[2],
            path=path.format(".fits"),
            path_weight=path.format(".weight.fits"),
            exposure=3,
        )
        self.inputs = replace(self.inputs, detectors=(*self.inputs.detectors, third))
        wings = _wings()
        rows = [*wings[0].data, (3, 1, 1.0)]
        scale = Table(rows=rows, names=wings[0].data.names)
        wings[0] = fits.BinTableHDU(scale, wings[0].header, name="SCALE")
        wings.append(fits.BinTableHDU(wings[-1].data, name="I_003"))
        good = self.block(2, 131, 131) + self.block(3, 111, 31)
        self.coadd(*good)
        args = self.mix, self.inputs, self.folder, wings
        write_mix(*args, read_clip_log(self.cliplog, self.inputs))
        self.write_cliplog(*((5 - k, x, y) for k, x, y in good))
        with self.assertRaisesRegex(PipelineValueError, "do not add up"):
            write_mix(*args, read_clip_log(self.cliplog, self.inputs))

    def test_log_with_few_lines(self):
        """Where SWarp rejects both of two inputs it writes x one too large, here beyond the
        detector: a large share of the lines of a small log."""
        for lines in ((), ((0, 1, 1),), ((0, 1, 1), (0, 200, 1), (2, 200, 11))):
            with self.subTest(lines=lines):
                self.coadd(*lines)
                self.write_cliplog(*((k, x + (x == 200), y) for k, x, y in lines))
                self.write()

    def test_limit_of_the_sum(self):
        """5 of 10000 pixels with weight may be off by more than 1 %, the rest by less."""
        for n, factor, rest, stops in (
            (5, 0, 1.009, False),
            (5, 1.011, 0.991, False),
            (6, 0, 1, True),
            (6, 0.989, 1, True),
            (0, 1, 1.02, True),
        ):
            weight = np.full((101, 100), 7.0, "f4")
            total = rest * weight
            total[0, :n] = factor * weight[0, :n]
            weight[100] = 0  # does not count
            path = self.path("sum.fits")
            fits.writeto(path, weight, overwrite=True)
            with self.subTest(n=n, factor=factor, rest=rest):
                if stops:
                    with self.assertRaisesRegex(PipelineValueError, "^log: .*add up"):
                        psfmix._check_sum(total, path, "log")
                else:
                    psfmix._check_sum(total, path, "log")

    def test_sum_of_the_stored_weights(self):
        """The sum is that of the weights as they are in the file: weights far below a
        step of the integers are one step there. Rows 100-109 have only exposure 2."""
        s = self.inputs.detectors[2]
        with fits.open(s.path_weight, mode="update") as f:
            f[s.hdu].data[97:107, :30] = 1e-7
        self.coadd()
        with self.assertRaisesRegex(PipelineValueError, "do not add up"):
            self.write()

    def test_detector_outside_of_the_tile(self):
        """As in a mosaic of a fixed region: it is kept, and is no part of the sum."""
        first, second, third = self.inputs.detectors
        for path in (third.path, third.path_weight, third.path_satmap):
            with fits.open(path, mode="update") as f:
                f[third.hdu].header["CRPIX1"] = 90 - 250
        self.inputs = replace(
            self.inputs, detectors=(first, second, replace(third, x0=250))
        )
        self.coadd((0, 1, 1))
        self.write()
        kept = read_mix(self.mix, self.tile).detectors
        self.assertEqual([s.x0 for s in kept], [first.x0, second.x0, 250])

    def test_missing_or_damaged(self):
        with open(self.cliplog, "w") as f:
            f.write("0 1 1 3.5\n0 2\n")
        with self.assertRaisesRegex(
            PipelineValueError,
            "T.clip.log: damaged or not readable: .*: delete the clip log and reset",
        ):
            self.write()
        for error in (OverflowError("too large"), PermissionError("denied")):
            with (
                self.subTest(error=error),
                mock.patch("numpy.loadtxt", side_effect=error),
                self.assertRaisesRegex(
                    PipelineValueError, "T.clip.log: damaged or not .*: delete the clip"
                ),
            ):
                self.write()
        os.remove(self.cliplog)
        with self.assertRaisesRegex(
            PipelineFileNotFoundError, "T.clip.log: no clip log .* from 'tile'"
        ):
            self.write()
        self.assertFalse(os.path.exists(self.mix))


class TestMixedPSF(Files):
    def setUp(self):
        super().setUp()
        self.write()
        self.read = read_mix(self.mix, self.tile)
        self.psf = MixedPSF(self.read, 10, 5, SIZE, "T window")

    def expected(self, key, row, col, half=9) -> np.ndarray:
        """Stamp of one detector at a window position, core as an analytic Gaussian."""
        x0, y0, _ = PLACE[key]
        # model at the source: linear mix of two Gaussians, 1-based detector column
        t = (round(col) + 10 - x0 + 1 + (col - round(col)) - 50) / 100
        g = np.arange(-half, half + 1)
        law = self.read.wings[key[0]]

        def stamp(dr, dc):
            r = np.hypot(g[:, None] - dr, g[None, :] - dc)
            u = np.clip((r - 5) / 2, 0, 1)
            blend = 0.5 * (1 + np.cos(np.pi * u))
            s = SIGMA[key]
            a, b = (np.exp(-(r**2) / 2 / q**2) / q**2 for q in (s, 1.02 * s))
            return (a + t * (b - a)) * blend, law(np.maximum(r, 0.5)) * (1 - blend)

        inner = np.hypot(g[:, None], g[None, :]) <= 6
        core, wing = stamp(0, 0)
        norm = (1 - wing[inner].sum()) / core[inner].sum()
        core, wing = stamp(row - round(row), col - round(col))
        return SCALE[key] * (norm * core + wing)

    def test_one_detector(self):
        for row, col in ((30.0, 40.0), (30.3, 40.0), (61.5, 20.8)):
            stamp = self.psf(row, col, stampsz=19)
            np.testing.assert_allclose(
                stamp, self.expected((1, 1), row, col), atol=2e-4
            )
        inner = np.hypot(*np.mgrid[-9:10, -9:10]) <= 6
        flux = self.psf(30.0, 40.0, stampsz=19)[inner].sum()
        self.assertAlmostEqual(flux, SCALE[1, 1], places=5)

    def test_mixture_by_weight(self):
        row, col = 30.2, 130.4  # exposures 1 and 2
        w = {k: self._weight_at(k, 30, 130) for k in ((1, 1), (2, 1))}
        total = sum(w.values())
        expected = sum(v / total * self.expected(k, row, col) for k, v in w.items())
        stamp = self.psf(row, col, stampsz=19)
        np.testing.assert_allclose(stamp, expected, atol=2e-4)
        # several sources and sizes at once give the same as one by one
        rows, cols = np.array([30.2, 61.5, 150.0]), np.array([130.4, 20.8, 99.0])
        for size in (19, 59):
            every = self.psf(rows, cols, stampsz=size)
            for one, r, c in zip(every, rows, cols):
                np.testing.assert_allclose(one, self.psf(r, c, size), atol=1e-7)

    def _weight_at(self, key, row, col):
        x0, y0, _ = PLACE[key]
        return float(_weight(key)[row + 5 - y0, col + 10 - x0])

    def test_position_without_exposure_takes_the_nearest_mixture(self):
        # window row 95 = tile row 100, columns below 90 are without an exposure
        self.assertEqual(self.psf.fallback(np.array([97.0]), np.array([30.0]))[0], 3)
        self.assertEqual(self.psf.fallback(np.array([94.0]), np.array([30.0]))[0], 0)
        near, gap = self.psf(94.0, 30.0, 19), self.psf(97.0, 30.0, 19)
        np.testing.assert_allclose(gap, near, atol=1e-6)
        with self.assertRaisesRegex(PipelineValueError, "no exposure at tile window"):
            MixedPSF(self.read, 10000, 0, SIZE, "T window")

    def test_arguments(self):
        for x, size, message in (
            (np.nan, 19, "not finite"),
            (30.0, 20, "stamp size 20"),
            (30.0, 401, "stamp size 401"),
            (30.0, 0, "stamp size 0"),
        ):
            with (
                self.subTest(message),
                self.assertRaisesRegex(PipelineValueError, message),
            ):
                self.psf(np.array([40.0, x]), 40.0, stampsz=size)

    def test_largest_stamp_goes_to_zero(self):
        """The measured wing out to 149 px, then times a cosine that ends at 199 px."""
        row, col, half = 30.4, 40.0, psfmix.STAMP_MAX // 2
        stamp = self.psf(row, col, stampsz=psfmix.STAMP_MAX)
        g = np.arange(-half, half + 1)
        r = np.hypot(g[:, None] - 0.4, g[None, :])
        law = SCALE[1, 1] * self.read.wings[1](np.maximum(r, 0.5))
        ring = (r > 10) & (r < 148)
        np.testing.assert_allclose(stamp[ring], law[ring], rtol=1e-3)
        cosine = (1 + np.cos(np.pi * (np.clip(r, 149, 199) - 149) / 50)) / 2
        far = r > 140
        level = law[half, half + 149]
        np.testing.assert_allclose(
            stamp[far] / level, (law * cosine)[far] / level, atol=1e-3
        )

    def test_derivatives(self):
        at = (np.array([30.2, 130.3]), np.array([130.4, 60.1]))
        psf, dx, dy = self.psf(*at, stampsz=31, deriv=True)
        np.testing.assert_array_equal(psf, self.psf(*at, stampsz=31))
        for got, step in ((dx, (0.01, 0)), (dy, (0, 0.01))):
            up, down = (
                self.psf(at[0] + s * step[0], at[1] + s * step[1], stampsz=31)
                for s in (1, -1)
            )
            np.testing.assert_allclose(got, (up - down) / 0.02, atol=5e-4)

    def test_detection_psf_is_a_mean(self):
        inner = np.hypot(*np.mgrid[-9:10, -9:10]) <= 6
        flux = self.psf.detection(0, 0, stampsz=19)[inner].sum()
        self.assertTrue(min(SCALE.values()) < flux < max(SCALE.values()))

    def test_replaced_file_is_read_anew(self):
        before = self.psf(30.0, 130.0, stampsz=19)
        with fits.open(self.path("T_02.resamp.weight.fits"), mode="update") as f:
            f[1].data *= 5
        self.coadd()
        self.write()
        again = MixedPSF(read_mix(self.mix, self.tile), 10, 5, SIZE, "T window")
        peak = again(30.0, 130.0, stampsz=19)[9, 9]
        self.assertLess(peak, 0.95 * before[9, 9])  # more of the wide PSF of exposure 2


if __name__ == "__main__":
    unittest.main()

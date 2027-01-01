"""Guards against mixing Gaia releases or reference cuts: the master astrometry, SCAMP
.ahead headers (cached, local, external), the statistics-table floor and the check at
the start of a (resumed) science run."""

import logging
import os
import tempfile
import unittest
from types import MethodType, SimpleNamespace
from unittest import mock

import numpy as np
from astropy.io import fits

from tests.test_cube import make_test_setup
from tests.test_sources_cards import _catalog_table
from vircampype.fits.common import FitsFiles
from vircampype.fits.images import sky
from vircampype.fits.images.sky import SkyImagesProcessed, SkyImagesProcessedScience
from vircampype.fits.tables import sextractor
from vircampype.fits.tables.sextractor import (
    PhotometricCalibratedSextractorCatalogs,
    SextractorCatalogs,
)
from vircampype.pipeline import main
from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.pipeline.main import Pipeline
from vircampype.pipeline.status import PipelineStatus
from vircampype.tools import gaiatools
from vircampype.tools.astromatic import check_ahead_gaia, read_aheaders, write_aheaders
from vircampype.tools.gaiatools import gaia_cards

CARDS = {key: value for key, value, _ in gaia_cards(1.4)}  # default gaia_ruwe_max
IMHEAD = fits.BinTableHDU.from_columns(
    [fits.Column(name="Field Header Card", format="10A", array=["x"])],
    name="LDAC_IMHEAD",
)


def write_master(folder: str, cards: dict, name="MASTER-ASTROMETRY.fits.tab") -> str:
    """Minimal master astrometry table; empty ``cards`` = a v3.1 (DR3) master."""
    path = os.path.join(folder, name)
    primary = fits.PrimaryHDU()
    primary.header["OBJECT"] = "MASTER-ASTROMETRY"
    primary.header["EPOCH"] = 2020.0
    primary.header.update(cards)
    columns = [
        fits.Column(name=name, format="D", array=np.zeros(3))
        for name in ("ra", "dec", "ra_error", "dec_error", "pmra", "pmdec")
    ]
    objects = fits.BinTableHDU.from_columns(columns, name="LDAC_OBJECTS")
    fits.HDUList([primary, IMHEAD, objects]).writeto(path, overwrite=True)
    return path


def write_ahead(path: str, cards: dict, n: int = 2) -> None:
    headers = []
    for _ in range(n):
        header = fits.Header({"CRVAL1": 280.0, "CRVAL2": -37.0})
        header.update(cards)
        headers.append(header)
    write_aheaders(headers, path)


def write_resampled(path: str, cards: list[dict]) -> None:
    """Resampled pawprint (or weight) with one detector header per ``cards`` item."""
    hdus = [fits.PrimaryHDU()]
    for item in cards:
        hdus.append(fits.ImageHDU(np.zeros((2, 2)), header=fits.Header(item)))
    fits.HDUList(hdus).writeto(path, overwrite=True)


def write_image(path: str, n: int = 2) -> None:
    """MEF image with ``n`` data HDUs (the detector count of its .ahead)."""
    hdus = [fits.PrimaryHDU()] + [fits.ImageHDU(np.zeros((2, 2))) for _ in range(n)]
    fits.HDUList(hdus).writeto(path)


class GuardCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.setup = make_test_setup(
            self._tmp.name, scamp_cache_dir=os.path.join(self._tmp.name, "cache")
        )
        self.master_object = self.setup.folders["master_object"]
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    def master(self):
        return FitsFiles(setup=self.setup).get_master_astrometry()


class TestMasterAstrometryGuard(GuardCase):
    def test_dr3_master_raises(self):
        write_master(self.master_object, {})
        with self.assertRaisesRegex(PipelineValueError, "GAIAREL = 'missing'"):
            self.master()

    def test_dr4_master_loads(self):
        write_master(self.master_object, CARDS)
        self.assertEqual(len(self.master()), 1)

    def test_other_cut_raises(self):
        # GAIANSS = True: a master from a test run with the (removed) NSS swap
        for key, value in (("GAIARUWE", 1.5), ("GAIANSS", True)):
            with self.subTest(key=key):
                write_master(self.master_object, CARDS | {key: value})
                with self.assertRaisesRegex(PipelineValueError, key):
                    self.master()

    def test_switched_off_thresholds_round_trip(self):
        # None is written as 'NONE' and must read back as a match
        with mock.patch.object(gaiatools, "IPD_MAX", None):
            self.setup.gaia_ruwe_max = None
            cards = {key: value for key, value, _ in gaia_cards(None)}
            self.assertEqual((cards["GAIARUWE"], cards["GAIAIPD"]), ("NONE", "NONE"))
            write_master(self.master_object, cards)
            self.assertEqual(len(self.master()), 1)
            path = os.path.join(self._tmp.name, "x.ahead")
            write_ahead(path, cards)
            check_ahead_gaia(path, None, n_headers=2)
            # A missing card is no match, even for a switched-off threshold
            write_ahead(path, {k: v for k, v in cards.items() if k != "GAIAIPD"})
            with self.assertRaisesRegex(PipelineValueError, "GAIAIPD = 'missing'"):
                check_ahead_gaia(path, None)
            # A cut master is no match for a run without the cut
            write_master(self.master_object, CARDS)
            with self.assertRaisesRegex(PipelineValueError, "GAIARUWE"):
                self.master()

    def test_existing_bad_master_is_not_reused(self):
        # build_master_astrometry checks an existing master instead of skipping it
        build = SkyImagesProcessed(setup=self.setup, file_paths=[])
        cases = (
            ({}, "GAIAREL"),
            (CARDS | {"GAIARUWE": 1.5}, "GAIARUWE"),
            (CARDS | {"OBJECT": "PARTIAL"}, "not a complete master"),
        )
        for cards, message in cases:
            with self.subTest(message=message):
                write_master(self.master_object, cards)
                with self.assertRaisesRegex(PipelineValueError, message):
                    build.build_master_astrometry()
        write_master(self.master_object, CARDS)
        build.build_master_astrometry()  # a matching master is reused

    def test_statistics_tables_do_not_fall_back_on_dr3_master(self):
        # A DR3 master anywhere the loader looks (here master_common, another name)
        # stops the run; the floor's try/except must not turn it into a fallback
        write_master(self.setup.folders["master_common"], {}, name="old.fits.tab")
        path_ctab = os.path.join(self._tmp.name, "stack.full.fits.ctab")
        hdul = fits.HDUList([fits.PrimaryHDU(), IMHEAD, _catalog_table()])
        hdul.writeto(path_ctab)
        catalogs = PhotometricCalibratedSextractorCatalogs(
            setup=self.setup, file_paths=[path_ctab]
        )
        with self.assertRaisesRegex(PipelineValueError, "GAIAREL"):
            catalogs.build_statistics_tables(astrms_fallback=(10.0, 12.0, 0.0))

    def test_two_masters_raise(self):
        # Same basename in both master directories; SCAMP would use one of them
        # unchecked. Warm cache first (the object master alone), then cold.
        write_master(self.master_object, CARDS)
        self.assertEqual(len(self.master()), 1)
        write_master(self.setup.folders["master_common"], {})
        with self.assertRaisesRegex(PipelineValueError, "More than one master"):
            self.master()

    def test_one_folder_for_both_master_directories(self):
        self.setup.folders["master_common"] = self.master_object
        write_master(self.master_object, CARDS)
        self.assertEqual(len(self.master()), 1)

    def test_header_cache_keyed_by_path(self):
        # Two files with one basename and different headers, cold and warm cache
        paths = []
        for idx, folder in enumerate(("a", "b")):
            os.makedirs(os.path.join(self._tmp.name, folder))
            path = os.path.join(self._tmp.name, folder, "same.fits")
            fits.PrimaryHDU(header=fits.Header({"IDX": idx})).writeto(path)
            paths.append(path)
        for _ in range(2):
            files = FitsFiles(setup=self.setup, file_paths=paths)
            values = [h["IDX"] for h in files.headers_primary]
            self.assertEqual(values, [0, 1])


class Reached(Exception):
    pass


class TestResumeCheck(GuardCase):
    """process_science checks the Gaia reference before any status flag can skip
    the master or SCAMP step (a resumed v3.1 / DR3 reduction)."""

    @property
    def marker(self):
        return os.path.join(self.setup.folders["temp"], "archive_in_progress")

    def run_science(self, **status):
        # One science frame, x; its SCAMP header is x.proc.final.ahead
        path_ahead = os.path.join(
            self.setup.folders["processed_final"], "x.proc.final.ahead"
        )
        fake = SimpleNamespace(
            setup=self.setup,
            status=PipelineStatus(**status),
            log=logging.getLogger("test"),
            process_raw_basic=mock.Mock(side_effect=Reached),
            check_psf_mix=mock.Mock(),
            check_psf_catalog=mock.Mock(),
            _paths_scamp_headers=[path_ahead],
            raw_science=mock.Mock(n_data_hdu=[2]),
            _path_archive_marker=self.marker,
            _paths_resampled=[
                os.path.join(
                    self.setup.folders["resampled"], "x.proc.final.ic.resamp.fits"
                )
            ],
            _paths_illumination_corrected=[
                os.path.join(self.setup.folders["illumcorr"], "x.proc.final.ic.fits")
            ],
        )
        fake.check_gaia_reference = MethodType(Pipeline.check_gaia_reference, fake)
        Pipeline.process_science.__wrapped__(fake)

    def test_resumed_dr3_reduction_raises(self):
        write_master(self.master_object, {})
        with self.assertRaisesRegex(PipelineValueError, "GAIAREL"):
            self.run_science(master_astrometry=True, astrometry=True, resampled=True)

    def test_dr3_ahead_with_dr4_master_raises(self):
        write_master(self.master_object, CARDS)
        path = os.path.join(self.setup.folders["processed_final"], "x.proc.final.ahead")
        write_ahead(path, {})
        with self.assertRaisesRegex(PipelineValueError, "x.proc.final.ahead"):
            self.run_science(master_astrometry=True, astrometry=True)

    def test_dr3_illumcorr_ahead_raises(self):
        # The .ic.ahead copies are what SWarp reads
        write_master(self.master_object, CARDS)
        path = os.path.join(self.setup.folders["illumcorr"], "x.proc.final.ic.ahead")
        write_ahead(path, {})
        with self.assertRaisesRegex(PipelineValueError, "x.proc.final.ic.ahead"):
            self.run_science(master_astrometry=True, astrometry=True, illumcorr=True)

    def test_truncated_ahead_of_present_image_raises(self):
        write_master(self.master_object, CARDS)
        base = os.path.join(self.setup.folders["processed_final"], "x.proc.final")
        write_image(f"{base}.fits", n=2)
        write_ahead(f"{base}.ahead", CARDS, n=1)
        with self.assertRaisesRegex(PipelineValueError, "1 headers of 2"):
            self.run_science(master_astrometry=True, astrometry=True)
        write_ahead(f"{base}.ahead", CARDS, n=2)
        with self.assertRaises(Reached):
            self.run_science(master_astrometry=True, astrometry=True)

    def test_status_without_ahead_raises(self):
        # SCAMP marked done, but its .ahead is gone (e.g. an old reduction with a
        # replaced master): the status would skip SCAMP unchecked
        write_master(self.master_object, CARDS)
        with self.assertRaisesRegex(PipelineValueError, "1 of 1 SCAMP headers"):
            self.run_science(master_astrometry=True, astrometry=True)
        # An archived run has deleted its .ahead files on purpose
        with self.assertRaises(Reached):
            self.run_science(master_astrometry=True, astrometry=True, archive=True)

    def test_status_without_master_raises(self):
        with self.assertRaisesRegex(PipelineValueError, "reset the status"):
            self.run_science(master_astrometry=True)

    def test_dr4_reduction_resumes(self):
        write_master(self.master_object, CARDS)
        path = os.path.join(self.setup.folders["processed_final"], "x.proc.final.ahead")
        write_ahead(path, CARDS)
        with self.assertRaises(Reached):
            self.run_science(master_astrometry=True, astrometry=True)

    def test_fresh_run_passes(self):
        with self.assertRaises(Reached):
            self.run_science()

    def test_status_without_ic_ahead_raises(self):
        # Illumination correction marked done, but a .ic.ahead (read by SWarp) is
        # gone: SWarp would fall back to the image WCS
        write_master(self.master_object, CARDS)
        path = os.path.join(self.setup.folders["processed_final"], "x.proc.final.ahead")
        write_ahead(path, CARDS)
        status = {"master_astrometry": True, "astrometry": True, "illumcorr": True}
        with self.assertRaisesRegex(PipelineValueError, "'illumcorr' is complete"):
            self.run_science(**status)
        path_ic = os.path.join(self.setup.folders["illumcorr"], "x.proc.final.ic.ahead")
        write_ahead(path_ic, CARDS)
        with self.assertRaises(Reached):
            self.run_science(**status)

    def test_resampled_run_checks_resampled_pawprints(self):
        # After resampling (e.g. a mosaic, which links only the resampled
        # pawprints) no .ahead is needed, but every resampled pawprint must be
        # there and every detector header must carry the Gaia cards
        write_master(self.master_object, CARDS)
        status = dict.fromkeys(
            ("master_astrometry", "astrometry", "illumcorr", "resampled"), True
        )
        path = os.path.join(
            self.setup.folders["resampled"], "x.proc.final.ic.resamp.fits"
        )
        with self.assertRaisesRegex(PipelineValueError, "1 of 1 resampled pawprints"):
            self.run_science(**status)
        # A weight alone does not count, and is not checked for cards
        weight = path.replace(".fits", ".weight.fits")
        write_resampled(weight, [{}, {}])
        with self.assertRaisesRegex(PipelineValueError, "1 of 1 resampled pawprints"):
            self.run_science(**status)
        write_resampled(path, [CARDS, CARDS])
        with self.assertRaises(Reached):
            self.run_science(**status)
        write_resampled(path, [CARDS, CARDS | {"GAIAREL": "DR3"}])
        with self.assertRaisesRegex(PipelineValueError, "Resampled pawprint.*DR3"):
            self.run_science(**status)
        # One resampled detector per detector of the exposure
        write_resampled(path, [CARDS])
        with self.assertRaisesRegex(PipelineValueError, "1 detectors, its exposure 2"):
            self.run_science(**status)
        # The pawprint needs its weight
        write_resampled(path, [CARDS, CARDS])
        os.remove(weight)
        with self.assertRaisesRegex(PipelineValueError, "has no weight"):
            self.run_science(**status)
        # A finished QC summary exempts nothing (a mosaic rebuilding its tile)
        os.remove(path)
        with self.assertRaisesRegex(PipelineValueError, "1 of 1 resampled pawprints"):
            self.run_science(**status, qc_summary=True)
        # Archived runs, and interrupted archives (marker), have deleted them
        with self.assertRaises(Reached):
            self.run_science(**status, archive=True)
        open(self.marker, "w").close()
        with self.assertRaises(Reached):
            self.run_science(**status)
        # ... but pawprints present are checked even with the marker: unarchived
        # and reset from 'tile', a restored stale pawprint must not be coadded
        write_resampled(path, [{}, {}])
        write_resampled(weight, [{}, {}])
        with self.assertRaisesRegex(PipelineValueError, "GAIAREL"):
            self.run_science(**status)
        write_resampled(path, [CARDS])
        with self.assertRaisesRegex(PipelineValueError, "1 detectors, its exposure 2"):
            self.run_science(**status)
        os.remove(weight)
        write_resampled(path, [CARDS, CARDS])
        with self.assertRaisesRegex(PipelineValueError, "has no weight"):
            self.run_science(**status)

    def test_interrupted_cleanup_keeps_pawprints_paired(self):
        # The cleanup deletes the science pawprints before their weights, so an
        # archive interrupted in between resumes (no pawprint without its weight)
        write_master(self.master_object, CARDS)
        folder = self.setup.folders["resampled"]
        path = os.path.join(folder, "x.proc.final.ic.resamp.fits")
        write_resampled(path, [CARDS, CARDS])
        write_resampled(path.replace(".fits", ".weight.fits"), [CARDS, CARDS])
        real_clean = main.clean_directory

        def clean(directory, pattern="*"):
            if directory == folder and pattern == "*":
                raise Reached  # interrupted before the weights go
            return real_clean(directory, pattern=pattern)

        fake = SimpleNamespace(setup=self.setup)
        with (
            mock.patch.object(main, "clean_directory", side_effect=clean),
            self.assertRaises(Reached),
        ):
            Pipeline.shallow_clean(fake)
        self.assertFalse(os.path.exists(path))
        open(self.marker, "w").close()
        status = dict.fromkeys(
            ("master_astrometry", "astrometry", "illumcorr", "resampled"), True
        )
        with self.assertRaises(Reached):
            self.run_science(**status)

    def test_archive_marker(self):
        # Written before the cleanup, kept after the archive, dropped by a reset
        fake = SimpleNamespace(
            setup=self.setup,
            status=PipelineStatus(),
            path_status=os.path.join(self.setup.folders["temp"], "status.p"),
            _path_archive_marker=self.marker,
        )
        fake.shallow_clean = mock.Mock(
            side_effect=lambda: self.assertTrue(os.path.isfile(self.marker))
        )
        Pipeline.archive.__wrapped__(fake)
        fake.shallow_clean.assert_called_once()
        self.assertTrue(os.path.isfile(self.marker))
        Pipeline.reset_status(fake)
        self.assertFalse(os.path.exists(self.marker))

    def test_partial_resampling_checks_kept_pawprints(self):
        # Resampling not finished: a kept pawprint of another reference (e.g. v3.1)
        # would be skipped by the resampling and end up in a GAIA-DR4 coadd
        write_master(self.master_object, CARDS)
        base = os.path.join(self.setup.folders["processed_final"], "x.proc.final")
        write_ahead(f"{base}.ahead", CARDS)
        path_ic = os.path.join(self.setup.folders["illumcorr"], "x.proc.final.ic.ahead")
        write_ahead(path_ic, CARDS)
        status = {"master_astrometry": True, "astrometry": True, "illumcorr": True}
        path = os.path.join(
            self.setup.folders["resampled"], "x.proc.final.ic.resamp.fits"
        )
        write_resampled(path.replace(".fits", ".weight.fits"), [{}, {}])
        write_resampled(path, [{}, {}])
        with self.assertRaisesRegex(PipelineValueError, "Delete it and its weight"):
            self.run_science(**status)
        write_resampled(path, [CARDS, CARDS])
        with self.assertRaises(Reached):
            self.run_science(**status)


class TestResampleGuard(GuardCase):
    """SWarp gets no image without a complete SCAMP header of this Gaia reference,
    and an existing resampled pawprint is kept only if complete and of this
    reference."""

    def setUp(self):
        super().setUp()
        self.path = os.path.join(
            self.setup.folders["illumcorr"], "x.proc.final.ic.fits"
        )
        write_image(self.path, n=2)
        self.path_ahead = self.path.replace(".fits", ".ahead")
        self.out = os.path.join(
            self.setup.folders["resampled"], "x.proc.final.ic.resamp.fits"
        )
        self.swarp_dir = os.path.join(self._tmp.name, "swarp", "")
        os.makedirs(self.swarp_dir)

    def resample(self):
        """Run the resampling; Reached if SWarp would run."""
        images = SkyImagesProcessedScience(setup=self.setup, file_paths=[self.path])
        swarp = mock.Mock(resample_suffix=".resamp.fits")
        with (
            mock.patch.object(sky, "SwarpSetup", return_value=swarp),
            mock.patch.object(sky, "yml2config", return_value=""),
            mock.patch.object(sky, "make_system_tempdir", return_value=self.swarp_dir),
            mock.patch.object(
                SkyImagesProcessedScience,
                "get_master_weight_image",
                return_value=mock.Mock(paths_full=["w.fits"]),
            ),
            mock.patch.object(sky, "run_command_shell", side_effect=Reached),
        ):
            images.resample()

    def test_resample_needs_complete_dr4_ahead(self):
        with self.assertRaisesRegex(PipelineFileNotFoundError, "not found"):
            self.resample()
        write_ahead(self.path_ahead, {})
        with self.assertRaisesRegex(PipelineValueError, "GAIAREL"):
            self.resample()
        write_ahead(self.path_ahead, CARDS, n=1)
        with self.assertRaisesRegex(PipelineValueError, "1 headers of 2"):
            self.resample()
        write_ahead(self.path_ahead, CARDS)
        with self.assertRaises(Reached):
            self.resample()

    def test_existing_pawprint_kept_only_if_valid(self):
        write_ahead(self.path_ahead, CARDS)
        write_resampled(self.out, [{}, {}])
        with self.assertRaisesRegex(PipelineFileNotFoundError, "weight"):
            self.resample()
        write_resampled(self.out.replace(".fits", ".weight.fits"), [{}, {}])
        with self.assertRaisesRegex(PipelineValueError, "GAIAREL"):
            self.resample()
        write_resampled(self.out, [CARDS])
        with self.assertRaisesRegex(PipelineValueError, "1 detectors, expected 2"):
            self.resample()
        write_resampled(self.out, [CARDS, CARDS])
        self.resample()  # kept, no SWarp run


class AheadCase(GuardCase):
    """Two SCAMP catalogs with two detectors each."""

    def setUp(self):
        super().setUp()
        self.paths = []
        for i in range(2):
            path = os.path.join(self._tmp.name, f"frame{i}.proc.final.scamp.fits.tab")
            hdus = [fits.PrimaryHDU(), IMHEAD, _catalog_table(5)]
            fits.HDUList(hdus + [IMHEAD, _catalog_table(5)]).writeto(path)  # 2 dets
            self.paths.append(path)
        self.aheads = [p.replace(".scamp.fits.tab", ".ahead") for p in self.paths]
        self.catalogs = SextractorCatalogs(setup=self.setup, file_paths=self.paths)

    def cached(self, path: str) -> str:
        return os.path.join(self.setup.scamp_cache_dir, os.path.basename(path))


class TestAheadGuards(AheadCase):
    def test_local_dr4_set_resumes(self):
        for path in self.aheads:
            write_ahead(path, CARDS)
        self.catalogs.scamp()  # returns at "already present", no SCAMP call

    def test_local_ahead_without_cards_raises(self):
        write_ahead(self.aheads[0], CARDS)
        write_ahead(self.aheads[1], {})
        with self.assertRaisesRegex(PipelineValueError, "frame1.proc.final.ahead"):
            self.catalogs.scamp()

    def test_local_ahead_mixed_headers_raise(self):
        write_ahead(self.aheads[0], CARDS)
        headers = read_aheaders(self.aheads[0])
        del headers[1]["GAIAREL"]
        write_aheaders(headers, self.aheads[1])
        with self.assertRaisesRegex(PipelineValueError, "GAIAREL"):
            self.catalogs.scamp()

    def test_truncated_ahead_raises(self):
        write_ahead(self.aheads[0], CARDS)
        write_ahead(self.aheads[1], CARDS, n=1)  # one detector header missing
        with self.assertRaisesRegex(PipelineValueError, "incomplete"):
            self.catalogs.scamp()
        with open(self.aheads[0]) as stream:
            text = stream.read()
        with open(self.aheads[1], "w") as stream:  # no closing END card
            stream.write(text.rsplit("END", 1)[0])
        with self.assertRaisesRegex(PipelineValueError, "incomplete"):
            self.catalogs.scamp()

    def test_end_only_ahead_raises(self):
        write_ahead(self.aheads[0], CARDS)
        with open(self.aheads[1], "w") as stream:
            stream.write("END\n")
        with self.assertRaisesRegex(PipelineValueError, "no headers"):
            check_ahead_gaia(self.aheads[1], 1.4)
        with self.assertRaisesRegex(PipelineValueError, "incomplete"):
            self.catalogs.scamp()

    def test_write_aheaders_leaves_no_partial_file(self):
        write_ahead(self.aheads[0], CARDS)
        self.assertEqual(len(read_aheaders(self.aheads[0])), 2)
        self.assertFalse(os.path.exists(self.aheads[0] + ".part"))

    def test_cached_ahead_without_cards_raises_before_restore(self):
        for path in self.aheads:
            write_ahead(self.cached(path), {})
        with self.assertRaisesRegex(PipelineValueError, "GAIAREL"):
            self.catalogs.scamp()
        self.assertFalse(any(os.path.exists(p) for p in self.aheads))

    def test_partial_cache_restores_nothing(self):
        write_ahead(self.cached(self.aheads[0]), CARDS)
        write_ahead(self.cached(self.aheads[1]), CARDS | {"GAIARUWE": 1.5})
        with self.assertRaisesRegex(PipelineValueError, "GAIARUWE"):
            self.catalogs.scamp()
        self.assertFalse(any(os.path.exists(p) for p in self.aheads))

    def test_cached_ahead_of_other_cut_raises(self):
        for path in self.aheads:
            write_ahead(self.cached(path), CARDS | {"GAIARUWE": 1.5})
        with self.assertRaisesRegex(PipelineValueError, "GAIARUWE"):
            self.catalogs.scamp()

    def test_cached_dr4_set_restored(self):
        for path in self.aheads:
            write_ahead(self.cached(path), CARDS)
        self.catalogs.scamp()
        self.assertTrue(all(os.path.isfile(p) for p in self.aheads))

    def test_external_headers(self):
        finals = [p.replace(".scamp.fits.tab", ".fits") for p in self.paths]
        aheads = [p.replace(".fits", ".ahead") for p in finals]
        fake = SimpleNamespace(
            setup=self.setup,
            processed_science_final=mock.Mock(n_data_hdu=[2, 2]),
            _paths_scamp_headers=aheads,
            _paths_processed_science_final=finals,
            log=logging.getLogger("test"),
        )
        self.setup.external_headers = True
        for path in finals:
            open(path, "w").close()
        run = Pipeline.calibrate_astrometry.__wrapped__
        for path in aheads:
            write_ahead(path, CARDS)
        run(fake)
        write_ahead(aheads[1], CARDS | {"GAIAREL": "DR3"})
        with self.assertRaisesRegex(PipelineValueError, "GAIAREL = 'DR3'"):
            run(fake)
        write_ahead(aheads[1], CARDS, n=1)  # truncated, ends with END
        with self.assertRaisesRegex(PipelineValueError, "1 headers of 2"):
            run(fake)
        with open(aheads[1], "w") as stream:
            stream.write("END\n")
        with self.assertRaisesRegex(PipelineValueError, "no headers"):
            run(fake)


class TestScampStamping(AheadCase):
    """The stamping and caching after a (mocked) SCAMP run."""

    def run_scamp(self, written: dict[str, int]):
        """Mocked SCAMP writes ``written`` (path: number of headers)."""
        write_master(self.master_object, CARDS)
        self.setup.warp_gaia = False

        def fake_scamp(*args, **kwargs):
            for path, n in written.items():  # raw output: no cards, FLXSCALE = 0
                write_ahead(path, {"FLXSCALE": 0.0}, n=n)
            return "", ""

        xml = {"AstromSigma_Internal": SimpleNamespace(data=np.array([[0.01]]))}
        real_read = sextractor.Table.read

        def read(path, *args, **kwargs):
            if kwargs.get("format") == "votable":
                return xml
            return real_read(path, *args, **kwargs)

        with (
            mock.patch.object(sextractor, "ScampSetup"),
            mock.patch.object(sextractor, "yml2config", return_value=""),
            mock.patch.object(sextractor, "wait_for_process_slot") as self.slot,
            mock.patch.object(sextractor, "run_command_shell", side_effect=fake_scamp),
            mock.patch.object(sextractor.Table, "read", side_effect=read),
            mock.patch.object(
                sextractor, "scamp_xml_radec_correlation", return_value=0.1
            ),
            mock.patch.object(
                sextractor, "scamp_xml_reference_rms_highsn", return_value=None
            ),
        ):
            self.catalogs.scamp()

    def test_headers_stamped_and_cached(self):
        self.run_scamp(dict.fromkeys(self.aheads, 2))
        self.slot.assert_called_once_with(
            executable="scamp", max_running=self.setup.max_scamp_running, timeout_s=7200
        )
        for path in self.aheads + [self.cached(p) for p in self.aheads]:
            headers = read_aheaders(path)
            self.assertEqual(len(headers), 2)
            for header in headers:
                self.assertNotIn("FLXSCALE", header)
                self.assertEqual(header["ASTCORR"], 0.1)
            check_ahead_gaia(path, 1.4, n_headers=2)

    def test_missing_ahead_raises(self):
        with self.assertRaisesRegex(PipelineValueError, "no header for 1 of 2"):
            self.run_scamp({self.aheads[0]: 2})
        self.assertFalse(os.listdir(self.setup.scamp_cache_dir))

    def test_short_ahead_raises(self):
        with self.assertRaisesRegex(PipelineValueError, "has 1 headers, expected 2"):
            self.run_scamp({self.aheads[0]: 2, self.aheads[1]: 1})
        self.assertFalse(os.listdir(self.setup.scamp_cache_dir))


if __name__ == "__main__":
    unittest.main()

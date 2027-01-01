import dataclasses
import os
import pickle
import unittest
from tempfile import NamedTemporaryFile

from vircampype.pipeline.errors import PipelineValueError
from vircampype.pipeline.status import (
    _PAWPRINT_STEPS,
    _SCIENCE_PREFIX,
    _STACK_STEPS,
    _TAIL,
    _TILE_STEPS,
    PipelineStatus,
    _running_version,
    check_status_version,
)


class TestPipelineStatus(unittest.TestCase):
    def test_update(self):
        status = PipelineStatus()
        self.assertFalse(status.master_bpm)
        status.update(master_bpm=True)
        self.assertTrue(status.master_bpm)

    def test_reset(self):
        status = PipelineStatus(
            master_bpm=True, processed_raw_basic=True, photometry_pawprints=True
        )
        status.reset()
        self.assertFalse(status.master_bpm)
        self.assertFalse(status.processed_raw_basic)
        self.assertFalse(status.photometry_pawprints)

    def test_save_and_read(self):
        status = PipelineStatus(
            master_bpm=True, processed_raw_basic=True, photometry_pawprints=True
        )

        # Save status to temporary file
        with NamedTemporaryFile(delete=False) as f:
            status.save(f.name)

        # Read status from temporary file
        new_status = PipelineStatus()
        new_status.load(f.name)

        # Check if new status is equal to the original status
        self.assertEqual(status.dict, new_status.dict)

        # Delete temporary file
        os.remove(f.name)

    def _all_true(self):
        status = PipelineStatus()
        for field in dataclasses.fields(status):
            setattr(status, field.name, True)
        status.archive = False
        return status

    def _false_names(self, status):
        return {k for k, v in status.dict.items() if not v}

    def test_field_coverage(self):
        calib = {
            "master_bpm",
            "master_linearity",
            "master_dark",
            "master_gain",
            "master_twilight_flat",
            "master_weight_global",
        }
        groups = _SCIENCE_PREFIX + _PAWPRINT_STEPS + _STACK_STEPS + _TILE_STEPS + _TAIL
        self.assertEqual(len(groups), len(set(groups)))
        self.assertEqual(set(groups) | calib, set(PipelineStatus().dict))

    def test_load_drops_phase3(self):
        with NamedTemporaryFile(delete=False) as f:
            pickle.dump(
                {"phase3": True, "master_bpm": True, "version": _running_version()}, f
            )
        try:
            status = PipelineStatus()
            with self.assertLogs("vircampype.pipeline.status", "WARNING"):
                status.load(f.name)
            self.assertNotIn("phase3", status.dict)
            self.assertTrue(status.master_bpm)
        finally:
            os.remove(f.name)

    def test_load_unknown_key_raises(self):
        with NamedTemporaryFile(delete=False) as f:
            pickle.dump({"bogus": True, "version": _running_version()}, f)
        try:
            with self.assertRaises(ValueError):
                PipelineStatus().load(f.name)
        finally:
            os.remove(f.name)

    def test_save_records_version(self):
        with NamedTemporaryFile(delete=False) as f:
            PipelineStatus(master_bpm=True).save(f.name)
        try:
            with open(f.name, "rb") as stream:
                self.assertEqual(pickle.load(stream)["version"], _running_version())
            self.assertNotIn("version", PipelineStatus().dict)
        finally:
            os.remove(f.name)

    def test_load_refuses_other_or_missing_version(self):
        # A pre-3.3 pickle (plain flags, no version) and one from another release
        for extra, started in (
            ({}, "a version before 3.3"),
            ({"version": "1.0"}, "v1.0"),
        ):
            with NamedTemporaryFile(delete=False) as f:
                pickle.dump({"master_bpm": True, "photometry_tile": True, **extra}, f)
            try:
                with self.assertRaisesRegex(PipelineValueError, "--reset all") as ctx:
                    PipelineStatus().load(f.name)
                self.assertIn(f"run started with {started}", str(ctx.exception))
            finally:
                os.remove(f.name)

    def test_reset_checks_version(self):
        with NamedTemporaryFile(delete=False) as f:
            pickle.dump({"master_bpm": True}, f)  # pre-3.3: no version
        try:
            with self.assertRaisesRegex(PipelineValueError, "--reset all"):
                check_status_version(f.name)
            PipelineStatus(master_bpm=True).save(f.name)
            check_status_version(f.name)  # same version passes
            with open(f.name, "wb") as stream:
                stream.write(b"corrupt")
            with self.assertLogs("vircampype.pipeline.status", "WARNING"):
                check_status_version(f.name)  # unreadable: reset recovers
        finally:
            os.remove(f.name)
        check_status_version(f.name)  # no status file

    def test_major_minor(self):
        import vircampype

        self.assertEqual(
            _running_version(), ".".join(vircampype.__version__.split(".")[:2])
        )

    def test_reset_from_prefix(self):
        status = self._all_true()
        status.reset_from("resampled")
        expected = {"resampled", "statistics_resampled", "photometry_pawprints"}
        expected |= {"saturation_maps_resampled"}
        expected |= (
            {"photerr_internal"}
            | set(_PAWPRINT_STEPS)
            | set(_STACK_STEPS)
            | set(_TILE_STEPS)
        )
        expected |= set(_TAIL)
        self.assertEqual(self._false_names(status), expected)

    def test_reset_from_pawprint_branch(self):
        status = self._all_true()
        status.reset_from("qc_astrometry_pawprints")
        self.assertEqual(
            self._false_names(status),
            {
                "qc_astrometry_pawprints",
                "statistics_pawprints",
                "classification_pawprints",
                "public_catalog_pawprints",
                "qc_summary",
                "archive",
            },
        )
        # the PSF photometry of the tile needs nothing of the pawprints
        status = self._all_true()
        status.reset_from("pawprints")
        self.assertEqual(
            self._false_names(status), set(_PAWPRINT_STEPS) | {"qc_summary", "archive"}
        )
        status = self._all_true()
        status.reset_from("stacks")
        self.assertTrue(status.pawprints)
        self.assertTrue(status.qc_astrometry_pawprints)

    def test_reset_from_stack_branch(self):
        status = self._all_true()
        status.reset_from("photometry_stacks")
        self.assertEqual(
            self._false_names(status),
            {
                "photometry_stacks",
                "qc_photometry_stacks",
                "qc_astrometry_stacks",
                "qc_psf_stacks",
                "statistics_stacks",
                "classification_stacks",
                "public_catalog_stacks",
            }
            | set(_TAIL),
        )

    def test_reset_from_tile_branch(self):
        status = self._all_true()
        status.reset_from("tile")
        self.assertEqual(self._false_names(status), set(_TILE_STEPS) | set(_TAIL))
        self.assertFalse(status.exposure_map)
        self.assertFalse(status.public_catalog)

    def test_reset_from_psf_photometry(self):
        """Any step before clears the PSF steps; the catalog can be made again alone, and
        its plots too."""
        plots = {"qc_psf_photometry_tile", "qc_summary", "archive"}
        psf = {"psf_mix_tile", "psf_photometry_tile", "qc_psf_photometry_tile"}
        for step in ("stacks", "psf_models_stacks", "tile", "public_catalog"):
            status = self._all_true()
            status.reset_from(step)
            self.assertLessEqual(psf, self._false_names(status), step)
        status = self._all_true()
        status.reset_from("psf_photometry_tile")
        self.assertEqual(self._false_names(status), {"psf_photometry_tile"} | plots)
        status = self._all_true()
        status.reset_from("qc_psf_photometry_tile")
        self.assertEqual(self._false_names(status), plots)

    def test_reset_from_tail(self):
        status = self._all_true()
        status.reset_from("qc_summary")
        self.assertEqual(self._false_names(status), {"qc_summary", "archive"})

    def test_reset_from_archive_guard(self):
        status = self._all_true()
        status.archive = True
        with self.assertRaises(ValueError):
            status.reset_from("tile")
        self.assertEqual(self._false_names(status), set())

    def test_reset_from_unknown_step(self):
        with self.assertRaises(ValueError):
            self._all_true().reset_from("master_bpm")
        with self.assertRaises(ValueError):
            self._all_true().reset_from("nonsense")


if __name__ == "__main__":
    unittest.main()

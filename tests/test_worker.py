import unittest
from unittest import mock

from vircampype.pipeline import worker
from vircampype.pipeline.worker import _parse_setup_overrides


class TestParseSetupOverrides(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(_parse_setup_overrides([]), {})

    def test_int(self):
        result = _parse_setup_overrides(["--n_jobs", "2"])
        self.assertEqual(result, {"n_jobs": 2})
        self.assertIsInstance(result["n_jobs"], int)

    def test_float(self):
        result = _parse_setup_overrides(["--target_zp", "23.5"])
        self.assertEqual(result, {"target_zp": 23.5})
        self.assertIsInstance(result["target_zp"], float)

    def test_bool_true(self):
        result = _parse_setup_overrides(["--build_stacks", "true"])
        self.assertEqual(result, {"build_stacks": True})

    def test_bool_false(self):
        result = _parse_setup_overrides(["--build_stacks", "false"])
        self.assertEqual(result, {"build_stacks": False})

    def test_string(self):
        result = _parse_setup_overrides(["--survey_name", "VISIONS"])
        self.assertEqual(result, {"survey_name": "VISIONS"})

    def test_dashes_to_underscores(self):
        result = _parse_setup_overrides(["--n-jobs", "4"])
        self.assertEqual(result, {"n_jobs": 4})

    def test_multiple(self):
        result = _parse_setup_overrides(
            ["--n_jobs", "2", "--build_stacks", "false", "--survey_name", "TEST"]
        )
        self.assertEqual(
            result, {"n_jobs": 2, "build_stacks": False, "survey_name": "TEST"}
        )

    def test_missing_value(self):
        with self.assertRaises(SystemExit):
            _parse_setup_overrides(["--n_jobs"])

    def test_missing_value_followed_by_flag(self):
        with self.assertRaises(SystemExit):
            _parse_setup_overrides(["--n_jobs", "--build_stacks"])

    def test_unrecognised_argument(self):
        with self.assertRaises(SystemExit):
            _parse_setup_overrides(["not_a_flag", "value"])


class TestTopLevelHandler(unittest.TestCase):
    def test_unhandled_exception_logged_critical_and_reraised(self):
        with mock.patch.object(worker, "_run_sort", side_effect=RuntimeError("boom")):
            with self.assertLogs("vircampype", level="CRITICAL") as cm:
                with self.assertRaises(RuntimeError):
                    worker.main(["--sort", "foo.fits"])
        self.assertTrue(any("aborting" in m for m in cm.output))

    def test_success_returns_zero(self):
        with mock.patch.object(worker, "_run_sort", return_value=None):
            self.assertEqual(worker.main(["--sort", "foo.fits"]), 0)


class TestResetProgressVersion(unittest.TestCase):
    """The CLI progress reset refuses a run of another version (and keeps its files)."""

    def setUp(self):
        import os
        import tempfile

        from tests.test_cube import make_test_setup

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.setup = make_test_setup(self._tmp.name)
        os.makedirs(self.setup.folders["temp"], exist_ok=True)
        self.path_status = os.path.join(self.setup.folders["temp"], "pipeline_status.p")

    def _reset(self):
        with mock.patch(
            "vircampype.pipeline.setup.Setup.load_pipeline_setup",
            return_value=self.setup,
        ):
            return worker.main(["--setup", "setup.yml", "--reset", "progress"])

    def test_old_status_refused(self):
        import os
        import pickle

        from vircampype.pipeline.errors import PipelineValueError

        with open(self.path_status, "wb") as f:
            pickle.dump({"master_bpm": True}, f)  # pre-3.3: no version
        with (
            mock.patch("logging.Logger.critical"),
            self.assertRaisesRegex(PipelineValueError, "--reset all"),
        ):
            self._reset()
        self.assertTrue(os.path.isfile(self.path_status))

    def test_same_version_resets(self):
        import os

        from vircampype.pipeline.status import PipelineStatus

        PipelineStatus(master_bpm=True).save(self.path_status)
        self.assertEqual(self._reset(), 0)
        self.assertFalse(os.path.isfile(self.path_status))


class TestRefreshArguments(unittest.TestCase):
    def test_refresh_dispatch_and_conflicts(self):
        with mock.patch.object(worker, "_run_pipeline", return_value=1) as run:
            status = worker.main(
                ["--check-refresh", "/old/x", "--setup", "s.yml", "--path_pype", "/p"]
            )
        self.assertEqual(status, 1)
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["check_refresh"], "/old/x")
        self.assertFalse(kwargs["refresh"])
        self.assertEqual(kwargs["path_pype"], "/p")

        for argv in (
            ["--refresh-photometry", "--check-refresh", "/old/x", "--setup", "s.yml"],
            ["--refresh-photometry", "--reset", "all", "--setup", "s.yml"],
        ):
            with self.assertRaises(SystemExit):
                worker.main(argv)


if __name__ == "__main__":
    unittest.main()

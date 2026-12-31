"""Regression tests for cross-verified pipeline audit fixes."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table

from tests.test_cube import make_test_setup
from tests.test_sdpcheck import make_products
from vircampype.data.cube import ImageCube
from vircampype.fits.common import FitsFiles
from vircampype.fits.images.common import FitsImages, MasterImages
from vircampype.fits.images.flat import FlatLampGain, FlatLampLin
from vircampype.fits.tables.linearity import MasterLinearity
from vircampype.fits.tables.sextractor import _sample_statistics_grid
from vircampype.fits.tables.sources import MasterPhotometry2Mass
from vircampype.pipeline import cluster
from vircampype.pipeline.errors import (
    PipelineError,
    PipelineFileNotFoundError,
    PipelineValueError,
)
from vircampype.pipeline.main import Pipeline
from vircampype.pipeline.setup import Setup
from vircampype.pipeline.status import PipelineStatus
from vircampype.pipeline.worker import _validate_reset_all_target
from vircampype.tools import productmeta, sdpcheck
from vircampype.tools.completeness import (
    build_completeness_image,
    build_psf_models,
    load_completeness_results,
    save_completeness_results,
)
from vircampype.tools.fitstools import fits2ldac, make_mef_image, tile_fits
from vircampype.tools.imagetools import (
    background_image,
    grid_value_2d,
    interpolate_image,
    upscale_image,
)
from vircampype.tools.photometry import _bright_point_sources
from vircampype.tools.statscoadd import StatisticsCoaddUnsupported, _Input, _place
from vircampype.tools.systemtools import run_commands_shell_parallel
from vircampype.tools.tabletools import (
    clean_source_table,
    interpolate_classification,
    scamp_xml_reference_rms_highsn,
    sextractor_nanify_bad_values,
)
from vircampype.tools.wcstools import _canonicalize_rotation


def _write_simple_mef(
    path: str,
    *,
    obj: str = "SCIENCE",
    mjd: float = 60000.0,
    dit: float = 10.0,
    ndit: int | None = 1,
    filt: str = "Ks",
    data: np.ndarray | None = None,
) -> None:
    phdr = fits.Header()
    phdr["OBJECT"] = obj
    phdr["MJD-OBS"] = mjd
    phdr["HIERARCH ESO DET DIT"] = dit
    if ndit is not None:
        phdr["HIERARCH ESO DET NDIT"] = ndit
    phdr["HIERARCH ESO INS FILT1 NAME"] = filt
    img = np.ones((4, 4), dtype=np.float32) if data is None else data
    fits.HDUList([fits.PrimaryHDU(header=phdr), fits.ImageHDU(data=img)]).writeto(
        path, overwrite=True
    )


class TestOrderPreservationAndMatching(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.setup = make_test_setup(self._tmp.name)

    def test_match_preserves_non_alphabetical_order(self):
        # Alphabetically a < b, but science files match b first then a
        p_a = os.path.join(self._tmp.name, "a_master.fits")
        p_b = os.path.join(self._tmp.name, "b_master.fits")
        p_s1 = os.path.join(self._tmp.name, "s1.fits")
        p_s2 = os.path.join(self._tmp.name, "s2.fits")
        _write_simple_mef(p_a, obj="MASTER-DARK", mjd=60010.0, dit=10.0, filt="Ks")
        _write_simple_mef(p_b, obj="MASTER-DARK", mjd=60001.0, dit=2.0, filt="J")
        _write_simple_mef(p_s1, obj="SCI", mjd=60001.1, dit=2.0, filt="J")
        _write_simple_mef(p_s2, obj="SCI", mjd=60010.1, dit=10.0, filt="Ks")

        masters = MasterImages(setup=self.setup, file_paths=[p_a, p_b])
        sci = FitsImages(setup=self.setup, file_paths=[p_s1, p_s2])

        matched_mjd = sci.match_mjd(match_to=masters, max_lag=5.0)
        self.assertEqual(matched_mjd.paths_full, [p_b, p_a])

        matched_exp = sci._match_exposure(
            match_to=masters, ignore_dit=False, ignore_ndit=True
        )
        self.assertEqual(matched_exp.paths_full, [p_b, p_a])

        matched_pb = sci.match_passband(match_to=masters)
        self.assertEqual(matched_pb.paths_full, [p_b, p_a])

        # Slicing and concatenation preserve order for unsorted matched collections
        self.assertEqual(matched_mjd[0:2].paths_full, [p_b, p_a])
        combined = matched_mjd[0] + matched_mjd[1]
        self.assertEqual(combined.paths_full, [p_b, p_a])

    def test_get_master_weight_image_strict_1s_lag(self):
        os.makedirs(self.setup.folders["master_object"], exist_ok=True)
        p_w = os.path.join(
            self.setup.folders["master_object"], "MASTER-WEIGHT-IMAGE.MJD_60000.fits"
        )
        p_s = os.path.join(self._tmp.name, "sci.fits")
        _write_simple_mef(p_w, obj="MASTER-WEIGHT-IMAGE", mjd=60000.0)
        _write_simple_mef(p_s, obj="SCI", mjd=60000.5)

        sci = FitsImages(setup=self.setup, file_paths=[p_s])
        with self.assertRaises(PipelineFileNotFoundError):
            sci.get_master_weight_image()

        _write_simple_mef(p_s, obj="SCI", mjd=60000.0)
        sci_exact = FitsImages(setup=self.setup, file_paths=[p_s])
        self.assertEqual(sci_exact.get_master_weight_image().paths_full, [p_w])

        # Two distinct exposures within 0.5 s cannot share a single weight map
        p_s2 = os.path.join(self._tmp.name, "sci2.fits")
        _write_simple_mef(p_s2, obj="SCI", mjd=60000.0 + 0.5 / 86400)
        sci_pair = FitsImages(setup=self.setup, file_paths=[p_s, p_s2])
        with self.assertRaises(PipelineFileNotFoundError):
            sci_pair.get_master_weight_image()

    def test_get_master_source_mask_prefers_canonical_six_decimal(self):
        os.makedirs(self.setup.folders["master_object"], exist_ok=True)
        mjd = 60000.123410
        p_old = os.path.join(
            self.setup.folders["master_object"],
            f"MASTER-SOURCE-MASK.{mjd:0.4f}.FIL_J.fits",
        )
        p_new = os.path.join(
            self.setup.folders["master_object"],
            f"MASTER-SOURCE-MASK.{mjd:0.6f}.FIL_J.fits",
        )
        p_ks = os.path.join(
            self.setup.folders["master_object"],
            f"MASTER-SOURCE-MASK.{mjd:0.6f}.FIL_Ks.fits",
        )
        p_s = os.path.join(self._tmp.name, "sci_sm.fits")
        _write_simple_mef(p_old, obj="MASTER-SOURCE-MASK", mjd=mjd, filt="J")
        _write_simple_mef(p_new, obj="MASTER-SOURCE-MASK", mjd=mjd, filt="J")
        _write_simple_mef(p_ks, obj="MASTER-SOURCE-MASK", mjd=mjd, filt="Ks")
        _write_simple_mef(p_s, obj="SCI", mjd=mjd, filt="J")
        sci = FitsImages(setup=self.setup, file_paths=[p_s])
        self.assertEqual(sci.get_master_source_mask().paths_full, [p_new])

        # Mixed-passband collection matches each exposure to its own filter mask
        p_s_ks = os.path.join(self._tmp.name, "sci_sm_ks.fits")
        _write_simple_mef(p_s_ks, obj="SCI", mjd=mjd, filt="Ks")
        sci_mix = FitsImages(setup=self.setup, file_paths=[p_s, p_s_ks])
        self.assertEqual(sci_mix.get_master_source_mask().paths_full, [p_new, p_ks])

        # Missing matching passband raises instead of falling back to another band
        p_s_h = os.path.join(self._tmp.name, "sci_sm_h.fits")
        _write_simple_mef(p_s_h, obj="SCI", mjd=mjd, filt="H")
        sci_h = FitsImages(setup=self.setup, file_paths=[p_s_h])
        with self.assertRaises(ValueError):
            sci_h.get_master_source_mask()

    def test_missing_darks_raise_pipeline_file_not_found(self):
        p = os.path.join(self._tmp.name, "flat.fits")
        _write_simple_mef(p, obj="FLAT")
        with self.assertRaises(PipelineFileNotFoundError):
            FlatLampLin(setup=self.setup, file_paths=[p]).build_master_linearity(None)
        with self.assertRaises(PipelineFileNotFoundError):
            FlatLampGain(setup=self.setup, file_paths=[p]).build_master_gain(None)

    def test_ndit_per_file_independent(self):
        p1 = os.path.join(self._tmp.name, "f1.fits")
        p2 = os.path.join(self._tmp.name, "f2.fits")
        _write_simple_mef(p1, ndit=4)
        _write_simple_mef(p2, ndit=None)
        imgs = FitsImages(setup=self.setup, file_paths=[p1, p2])
        self.assertEqual(imgs.ndit, [4, 1])

    def test_master_linearity_rejects_mixed_legacy_and_per_channel(self):
        p1 = os.path.join(self._tmp.name, "lin_legacy.fits")
        p2 = os.path.join(self._tmp.name, "lin_chan.fits")
        col = fits.Column(name="A", format="E", array=np.array([1.0], dtype=np.float32))
        h1 = fits.BinTableHDU.from_columns([col])
        h2 = fits.BinTableHDU.from_columns([col])
        h2.header["HIERARCH PYPE LINEARITY MODE"] = "channel"
        fits.HDUList([fits.PrimaryHDU(), h1]).writeto(p1)
        fits.HDUList([fits.PrimaryHDU(), h2]).writeto(p2)
        lin = MasterLinearity(setup=self.setup, file_paths=[p1, p2])
        with self.assertRaises(PipelineValueError):
            _ = lin.is_per_channel


class TestSetupStatusWorkerAndPipeline(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_setup_name_and_flat_type_and_n_jobs_validation(self):
        for bad_name in ("", "   ", "../evil", "a/b", "a\\b", ".", ".."):
            with self.assertRaises(ValueError):
                make_test_setup(self._tmp.name, name=bad_name)

        s = make_test_setup(self._tmp.name, flat_type=" Twilight ")
        self.assertEqual(s.flat_type, "twilight")

        with self.assertRaises(ValueError):
            make_test_setup(self._tmp.name, n_jobs_basic=0)
        for bad in (0, None, True, 2.5):  # None is not "all cores"
            with self.assertRaisesRegex(ValueError, "n_jobs_psf"):
                make_test_setup(self._tmp.name, n_jobs_psf=bad)
        for bad in (-0.02, np.nan, np.inf, None, True, "0.01"):
            with self.assertRaisesRegex(ValueError, "photometric_error_floor"):
                make_test_setup(self._tmp.name, photometric_error_floor=bad)
            if bad is not None:  # the value of the band
                with self.assertRaisesRegex(ValueError, "psf_photometric_error_floor"):
                    make_test_setup(self._tmp.name, psf_photometric_error_floor=bad)
        s = make_test_setup(self._tmp.name, photometric_error_floor=0)
        self.assertIsNone(s.psf_photometric_error_floor)
        self.assertEqual(s.photometric_error_floor, 0)
        s = make_test_setup(self._tmp.name, n_jobs=2, n_jobs_sex=1)
        self.assertEqual(s.n_jobs_psf, 2)  # its own number, at most n_jobs

        self.assertEqual(make_test_setup(self._tmp.name).max_scamp_running, 2)
        self.assertEqual(
            make_test_setup(self._tmp.name, max_scamp_running=4).max_scamp_running, 4
        )
        for bad in (0, -1, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                make_test_setup(self._tmp.name, max_scamp_running=bad)

        merged = Setup.load_pipeline_setup(
            {
                "name": "FieldA",
                "path_data": self._tmp.name,
                "path_pype": os.path.join(self._tmp.name, "pype"),
                "path_master_common": os.path.join(self._tmp.name, "mc"),
            },
            flat_type="sky",
        )
        self.assertEqual(merged.flat_type, "sky")

    def test_validate_reset_all_target_containment(self):
        s = make_test_setup(self._tmp.name)
        target = _validate_reset_all_target(s)
        self.assertEqual(target, Path(s.folders["object"]).resolve())

        # Reject if path_data is inside the reset target
        s_bad = make_test_setup(self._tmp.name)
        s_bad.path_data = os.path.join(s_bad.folders["object"], "raw/")
        with self.assertRaises(PipelineValueError):
            _validate_reset_all_target(s_bad)

        # Reject symlink at object directory leaf (must not delete symlink target)
        s_sym = make_test_setup(self._tmp.name, name="FieldSym")
        other = Path(s_sym.path_pype) / "OtherField"
        other.mkdir(parents=True, exist_ok=True)
        sym_leaf = Path(s_sym.folders["object"])
        if sym_leaf.exists():
            shutil.rmtree(sym_leaf)
        sym_leaf.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(other, sym_leaf)
        with self.assertRaises(PipelineValueError):
            _validate_reset_all_target(s_sym)

    def test_cluster_root_rejects_dotdot_escape(self):
        self.assertIsNone(cluster._root("/nas/../tmp/out", ["/nas"]))
        self.assertEqual(cluster._root("/nas/sub/out", ["/nas"]), 0)
        self.assertTrue(
            cluster._invalid_durable_paths(
                {"additional_source_masks": "/tmp/masks.txt"}, ["/nas"]
            )
        )
        cfg = cluster.ClusterConfig(
            image="img",
            nas=["/nas1", "/nas2"],
            configs="/nas2/cfg",
            queue="/nas1/../nas2/queue",
            nodes=[cluster.Node(name="n1", nas=["/mnt1", "/mnt2"])],
        )
        self.assertEqual(
            cfg.on_node(cfg.nodes[0], "/nas1/../nas2/queue"), "/mnt2/queue"
        )

    def test_status_atomic_save_and_archive_reset_preserves_qc_summary(self):
        path = os.path.join(self._tmp.name, "status.p")
        st = PipelineStatus()
        st.update(qc_summary=True, archive=False)
        st.save(path)
        self.assertFalse(any(f.endswith(".part") for f in os.listdir(self._tmp.name)))
        st.reset_from("archive")
        self.assertTrue(st.qc_summary)
        self.assertFalse(st.archive)

    def test_dark_all_handles_partial_subtypes(self):
        p = Pipeline.__new__(Pipeline)
        p._dark_all = None
        p._raw_split = {
            "dark_science": ["sci_dark"],
            "dark_lin": None,
            "dark_gain": None,
        }
        self.assertEqual(p.dark_all, ["sci_dark"])

    def test_run_commands_shell_parallel_raises_on_error(self):
        with self.assertRaises(subprocess.CalledProcessError):
            run_commands_shell_parallel(
                cmds=["exit 2", "true"],
                n_jobs=2,
                silent=True,
                raise_on_error=True,
            )


class TestPhotometryTableAndWcsFixes(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.setup = make_test_setup(self._tmp.name)

    def test_mag_lim_setup_single_sided_and_order_check(self):
        s_lo = make_test_setup(self._tmp.name, reference_mag_lo=13.0)
        mp = MasterPhotometry2Mass(setup=s_lo, file_paths=[])
        self.assertEqual(mp.mag_lim_setup("J"), (13.0, 15.5))

        s_bad = make_test_setup(
            self._tmp.name, reference_mag_lo=16.0, reference_mag_hi=15.0
        )
        mp_bad = MasterPhotometry2Mass(setup=s_bad, file_paths=[])
        with self.assertRaises(ValueError):
            mp_bad.mag_lim_setup("J")

    def test_sample_statistics_grid_handles_nan_coordinates(self):
        mjdeff = np.full((4, 4), 60000.0)
        exptime = np.full((4, 4), 120.0)
        nimg = np.full((4, 4), 2.0)
        m, e, n, off, bad = _sample_statistics_grid(
            np.array([1.0, np.nan, np.inf]),
            np.array([1.0, 1.0, 1.0]),
            mjdeff,
            exptime,
            nimg,
        )
        self.assertEqual(m[0], 60000.0)
        self.assertTrue(np.isnan(m[1]) and np.isnan(m[2]))
        self.assertEqual(list(off), [False, True, True])
        self.assertEqual(list(bad), [False, True, True])

    def test_clean_source_table_nan_coords_and_imaflags(self):
        t = Table(
            {
                "XWIN_IMAGE": [10.0, 50.0, np.nan, 90.0],
                "YWIN_IMAGE": [10.0, 50.0, 50.0, 90.0],
                "FLAGS": [0, 0, 0, 0],
                "IMAFLAGS_ISO": [0, 1, 0, 0],
                "SNR_WIN": [50.0, 50.0, 50.0, 50.0],
                "ELLIPTICITY": [0.0, 0.05, 0.05, 0.05],
                "ISOAREA_IMAGE": [20, 20, 20, 20],
            }
        )
        cleaned, mask = clean_source_table(t, nndis_limit=5, return_filter=True)
        self.assertEqual(list(mask), [True, False, False, True])
        self.assertEqual(len(cleaned), 2)

        # _bright_point_sources also filters IMAFLAGS_ISO == 0
        t["CLASS_STAR"] = [0.95, 0.95, 0.95, 0.95]
        t["FWHM_IMAGE"] = [3.0, 3.0, 3.0, 3.0]
        self.assertEqual(
            list(_bright_point_sources(t, snr_min=10.0)), [True, False, True, True]
        )

    def test_interpolate_classification_handles_nan_coords(self):
        src = Table(
            {
                "XWIN_IMAGE": [10.0, np.nan],
                "YWIN_IMAGE": [20.0, 20.0],
                "FWHM_WORLD_INTERP": [1.0 / 3600.0, 1.0 / 3600.0],
            }
        )
        cls = Table(
            {
                "XWIN_IMAGE": [10.0, np.nan],
                "YWIN_IMAGE": [20.0, 20.0],
                "CLASS_STAR_0.500": [0.8, 0.1],
                "CLASS_STAR_1.500": [0.6, 0.1],
            }
        )
        out = interpolate_classification(src, cls)
        self.assertAlmostEqual(float(out["CLASS_STAR_INTERP"][0]), 0.7, places=5)
        self.assertTrue(np.isnan(out["CLASS_STAR_INTERP"][1]))

    def test_sextractor_nanify_preserves_zero_ellipticity(self):
        t = Table({"ELLIPTICITY": [-0.1, 0.0, 0.2]})
        sextractor_nanify_bad_values(t)
        self.assertTrue(np.isnan(t["ELLIPTICITY"][0]))
        self.assertEqual(t["ELLIPTICITY"][1], 0.0)
        self.assertEqual(t["ELLIPTICITY"][2], 0.2)

    def test_scamp_xml_reference_rms_highsn_multi_fgroup(self):
        xml_path = os.path.join(self._tmp.name, "scamp.xml")
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.1"><RESOURCE>
  <TABLE name="Fields"><FIELD name="A" datatype="float"/><DATA><TABLEDATA><TR><TD>1</TD></TR></TABLEDATA></DATA></TABLE>
  <TABLE name="FGroups">
    <FIELD name="AstromSigma_Reference_HighSN" datatype="float" arraysize="2"/>
    <DATA><TABLEDATA>
      <TR><TD>0.036 0.072</TD></TR>
      <TR><TD>0.108 0.018</TD></TR>
    </TABLEDATA></DATA>
  </TABLE>
</RESOURCE></VOTABLE>"""
        with open(xml_path, "w") as f:
            f.write(xml)
        rms1, rms2 = scamp_xml_reference_rms_highsn(xml_path)
        self.assertAlmostEqual(rms1, 0.108 / 3600.0)
        self.assertAlmostEqual(rms2, 0.072 / 3600.0)

    def test_fits2ldac_tdim1_integer_and_make_mef_string_constant(self):
        p_in = os.path.join(self._tmp.name, "in.fits")
        p_out = os.path.join(self._tmp.name, "out.ldac")
        Table({"RA": [1.0, 2.0]}).write(p_in, format="fits", overwrite=True)
        fits2ldac(p_in, p_out)
        with fits.open(p_out) as hdul:
            tdim = hdul["LDAC_IMHEAD"].header["TDIM1"]
        self.assertNotIn(".", tdim)

        img_a = os.path.join(self._tmp.name, "im_a.fits")
        img_b = os.path.join(self._tmp.name, "im_b.fits")
        mef_out = os.path.join(self._tmp.name, "mef.fits")
        for p, val in ((img_a, 5.0), (img_b, 7.0)):
            h = fits.Header({"OFFSET": val})
            fits.PrimaryHDU(data=np.zeros((2, 2), dtype=np.float32), header=h).writeto(
                p
            )
        make_mef_image([img_a, img_b], mef_out, add_constant="OFFSET", overwrite=True)
        with fits.open(mef_out) as hdul:
            self.assertEqual(float(hdul[1].data[0, 0]), 5.0)
            self.assertEqual(float(hdul[2].data[0, 0]), 7.0)

    def test_canonicalize_rotation_square_footprint(self):
        sc = SkyCoord(ra=[10.0, 10.0, 10.5, 10.5], dec=[0.0, 0.5, 0.0, 0.5], unit="deg")
        rot = _canonicalize_rotation(
            sc, 0.0, proj_code="ZEA", enlarge=0.0, cdelt=1.0 / 3600.0
        )
        self.assertTrue(0.0 <= rot < 360.0)


class TestImageCubeCompletenessAndPhase3Fixes(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.setup = make_test_setup(self._tmp.name)

    def test_grid_value_2d_weights_and_upscale_spline_and_interpolate_image(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(0, 10, 400)
        y = rng.uniform(0, 10, 400)
        v = np.full(400, 10.0)
        w = np.ones(400)
        grid = grid_value_2d(
            x,
            y,
            v,
            0,
            0,
            10,
            10,
            nx=4,
            ny=4,
            conv=False,
            weights=w,
            upscale=False,
            interpolate_nan=False,
        )
        self.assertTrue(np.allclose(grid, 10.0))

        # Non-square spline upscale preserves shape and pixel-center linear ramp
        img = np.arange(20, dtype=float).reshape(4, 5)
        up = upscale_image(img, new_size=(10, 8), method="spline", order=1)
        self.assertEqual(up.shape, (8, 10))
        up_same = upscale_image(img, new_size=(5, 4), method="spline", order=1)
        np.testing.assert_allclose(up_same, img, atol=1e-6)

        # Zero-weight outliers do not poison sigma-clipping in grid_value_2d
        gx = np.full(11, 5.0)
        gy = np.full(11, 5.0)
        gv = np.array([10.0] + [100.0] * 10)
        gw = np.array([1.0] + [0.0] * 10)
        g_out = grid_value_2d(
            gx,
            gy,
            gv,
            0,
            0,
            10,
            10,
            nx=1,
            ny=1,
            conv=False,
            weights=gw,
            upscale=False,
            interpolate_nan=False,
        )
        self.assertAlmostEqual(float(g_out[0, 0]), 10.0)

        # interpolate_image does not leak global median from skipped NaN block
        arr = np.full((25, 25), 100.0)
        arr[:10, :10] = 10.0  # local region (larger than 9x9 Gaussian2DKernel(1))
        arr[0:4, 0:4] = np.nan  # large skipped NaN block (> max_bad_neighbors)
        arr[4, 4] = np.nan  # isolated NaN touching skipped block, surrounded by 10.0
        res = interpolate_image(arr, max_bad_neighbors=3)
        self.assertAlmostEqual(float(res[4, 4]), 10.0, delta=0.5)
        self.assertTrue(np.isnan(res[1, 1]))

    def test_background_image_masks_failed_mmm_tile(self):
        rng = np.random.default_rng(1)
        img = rng.normal(100.0, 2.0, size=(64, 64)).astype(np.float32)
        img[:32, :32] = np.nan
        bg, bg_std = background_image(img, mesh_size=32, mesh_filtersize=1)
        self.assertTrue(np.all(np.isfinite(bg)))
        self.assertTrue(np.all(bg_std > 0))

    def test_cube_mad_mask_extremum_apply_masks_plane_and_destripe(self):
        data = np.zeros((3, 4, 5), dtype=float)
        data[0] = 1.0
        data[1] = 2.0
        data[2] = 5.0
        cube = ImageCube(setup=self.setup, cube=data.copy())
        # Unsorted tuple axis works via keepdims=True
        mad_21 = cube.mad(axis=(2, 1))
        self.assertEqual(mad_21.shape, (3,))
        np.testing.assert_allclose(mad_21, 0.0)

        # _mask_max with +inf masks only the +inf plane; NaN/inf ties mask the inf
        data_inf = np.array([[[1.0]], [[2.0]], [[np.inf]]], dtype=float)
        c_inf = ImageCube(setup=self.setup, cube=data_inf)
        c_inf._mask_max()
        self.assertTrue(np.isnan(c_inf.cube[2, 0, 0]))
        self.assertEqual(c_inf.cube[0, 0, 0], 1.0)
        self.assertEqual(c_inf.cube[1, 0, 0], 2.0)

        c_tie_min = ImageCube(
            setup=self.setup, cube=np.array([[[np.nan]], [[np.inf]]], dtype=float)
        )
        c_tie_min._mask_min()
        self.assertTrue(np.all(np.isnan(c_tie_min.cube)))

        c_tie_max = ImageCube(
            setup=self.setup, cube=np.array([[[np.nan]], [[-np.inf]]], dtype=float)
        )
        c_tie_max._mask_max()
        self.assertTrue(np.all(np.isnan(c_tie_max.cube)))

        # apply_masks_plane clips per 2D plane (not per column)
        plane = np.full((1, 8, 8), 10.0)
        plane[0, 0, 0] = 1000.0
        c_plane = ImageCube(setup=self.setup, cube=plane)
        c_plane.apply_masks_plane(sigma_level=3.0, sigma_iter=1)
        self.assertTrue(np.isnan(c_plane.cube[0, 0, 0]))
        self.assertEqual(np.sum(np.isnan(c_plane.cube)), 1)

        # destripe with force_combine_planes=True rejects < 16 detectors
        c_small = ImageCube(setup=self.setup, cube=np.ones((4, 8, 8), dtype=np.float32))
        with self.assertRaises(ValueError):
            c_small.destripe(force_combine_planes=True)

    def test_statscoadd_place_rejects_mismatched_cd_matrix(self):
        w1 = {
            "CTYPE1": "RA---ZEA",
            "CTYPE2": "DEC--ZEA",
            "CUNIT1": "deg",
            "CUNIT2": "deg",
            "RADESYS": "ICRS",
            "CRVAL1": 10.0,
            "CRVAL2": 20.0,
            "EQUINOX": 2000.0,
            "CD1_1": -1e-4,
            "CD1_2": 0.0,
            "CD2_1": 0.0,
            "CD2_2": 1e-4,
        }
        w2 = dict(w1, CD1_1=-2e-4)
        a = _Input("a", 0, 4, 4, 2.0, 2.0, 60000.0, wcs=w1)
        b = _Input("b", 0, 4, 4, 2.0, 2.0, 60000.0, wcs=w2)
        with self.assertRaises(StatisticsCoaddUnsupported):
            _place([a, b])

    def test_completeness_grid_shape_weight_mask_and_nan_mag_center(self):
        hdr = fits.Header(
            {
                "CTYPE1": "RA---TAN",
                "CTYPE2": "DEC--TAN",
                "CRPIX1": 5.5,
                "CRPIX2": 5.5,
                "CRVAL1": 10.0,
                "CRVAL2": 20.0,
                "CD1_1": -1e-4,
                "CD1_2": 0.0,
                "CD2_1": 0.0,
                "CD2_2": 1e-4,
            }
        )
        w = np.ones((10, 10), dtype=np.float32)
        w[8:, :] = 0.0
        wpath = os.path.join(self._tmp.name, "w.fits")
        out = os.path.join(self._tmp.name, "comp.fits")
        fits.writeto(wpath, w)
        # Only (0, 0) present out of a 2x2 fine grid, with non-divisible resize_factor=0.3
        build_completeness_image(
            [{"grid_index": (0, 0), "comp90": 19.0}],
            hdr,
            (10, 10),
            out,
            resize_factor=0.3,
            weight_path=wpath,
            grid_shape=(2, 2),
        )
        img = fits.getdata(out)
        self.assertEqual(img.shape, (3, 3))
        self.assertEqual(float(img[0, 0]), 19.0)
        # Quadrant (0, 1) and zero-weight top row must be NaN
        self.assertTrue(np.isnan(img[0, 2]))
        self.assertTrue(np.all(np.isnan(img[2, :])))

        # WCS-aligned weight mask on 11x11 parent with resize_factor=0.25:
        # positive weight only in row 3 belongs to output row 0 (rows 0..3)
        w11 = np.zeros((11, 11), dtype=np.float32)
        w11[3, :] = 1.0
        w11_path = os.path.join(self._tmp.name, "w11.fits")
        out11 = os.path.join(self._tmp.name, "comp11.fits")
        fits.writeto(w11_path, w11)
        build_completeness_image(
            [{"grid_index": (0, 0), "comp90": 18.5}],
            hdr,
            (11, 11),
            out11,
            resize_factor=0.25,
            weight_path=w11_path,
        )
        img11 = fits.getdata(out11)
        self.assertTrue(np.all(img11[0, :] == 18.5))
        self.assertTrue(np.all(np.isnan(img11[1:, :])))

        # build_psf_models with weight=None emits ONLY -WEIGHT_TYPE NONE
        captured_cmds: list[str] = []

        def _capture_run(cmds, **_kw):
            captured_cmds.extend(cmds)

        tile_img = os.path.join(self._tmp.name, "sub.fits")
        fits.PrimaryHDU(data=np.zeros((4, 4), dtype=np.float32)).writeto(tile_img)
        with (
            patch(
                "vircampype.tools.astromatic.which",
                return_value=sys.executable,
            ),
            patch(
                "vircampype.tools.completeness.run_commands_shell_parallel",
                side_effect=_capture_run,
            ),
        ):
            build_psf_models(
                [{"image": tile_img, "weight": None}],
                setup=self.setup,
                psf_dir=self._tmp.name,
            )
        self.assertGreaterEqual(len(captured_cmds), 1)
        self.assertIn("-WEIGHT_TYPE NONE", captured_cmds[0])
        self.assertNotIn("MAP_WEIGHT", captured_cmds[0])

        # tile_fits rebuilds stale sub-tiles when source image is newer even if overwrite=False
        src_img = os.path.join(self._tmp.name, "src_tile.fits")
        tiles_dir = os.path.join(self._tmp.name, "tiles_mtime")
        fits.PrimaryHDU(data=np.ones((8, 8), dtype=np.float32), header=hdr).writeto(
            src_img
        )
        infos, n_w1 = tile_fits(
            src_img,
            tiles_dir,
            tile_size_arcmin=10.0,
            pixel_scale_arcsec=1.0,
            overwrite=False,
        )
        self.assertEqual(n_w1, 1)
        # Make source newer with new pixel values
        fits.PrimaryHDU(
            data=np.full((8, 8), 42.0, dtype=np.float32), header=hdr
        ).writeto(src_img, overwrite=True)
        t_sub = os.path.getmtime(infos[0]["image"])
        os.utime(src_img, (t_sub + 10, t_sub + 10))
        _, n_w2 = tile_fits(
            src_img,
            tiles_dir,
            tile_size_arcmin=10.0,
            pixel_scale_arcsec=1.0,
            overwrite=False,
        )
        self.assertEqual(n_w2, 1)
        self.assertEqual(float(fits.getdata(infos[0]["image"])[0, 0]), 42.0)

        # save_completeness_results preserves finite mag_center when completeness has NaN
        res_path = os.path.join(self._tmp.name, "results.fits")
        save_completeness_results(
            [
                {
                    "grid_index": (0, 0),
                    "mag_center": np.array([17.0, 18.0, 19.0], dtype=np.float32),
                    "completeness": np.array([100.0, np.nan, 0.0], dtype=np.float32),
                    "completeness_err": np.array([1.0, np.nan, 1.0], dtype=np.float32),
                    "comp90": 17.5,
                    "comp50": 18.0,
                    "fit_params": None,
                }
            ],
            res_path,
        )
        loaded, _ = load_completeness_results(res_path)
        self.assertTrue(np.all(np.isfinite(loaded[0]["mag_center"])))

    def test_sdpcheck_and_finalize_files_fixes(self):
        # scan_expmap excludes +inf from counts
        arr = np.array([[1.0, np.inf], [0.0, 2.0]], dtype=np.float32)
        not_finite, negative, counts = sdpcheck.scan_expmap(arr)
        self.assertTrue(not_finite)
        self.assertFalse(negative)
        self.assertNotIn(float("inf"), counts)
        self.assertEqual(counts, {1.0: 1, 2.0: 1})

        # _check_detectors handles multiple missing EXTNAME without KeyError
        hdus = [
            fits.ImageHDU(data=np.zeros((2, 2), dtype=np.float32)) for _ in range(2)
        ]
        problems = sdpcheck._check_detectors("x.fits", hdus)
        self.assertTrue(any("EXTNAME" in p for p in problems))

        # Empty PHASE3PROVENANCE fails _check_prov and _check_ncombine
        phdr = fits.Header({"PROVXTN": True, "NCOMBINE": 2})
        col = fits.Column(name="PROV", format="68A", array=np.array([], dtype="S68"))
        hdul = fits.HDUList(
            [
                fits.PrimaryHDU(header=phdr),
                fits.BinTableHDU.from_columns([col], name="PHASE3PROVENANCE"),
            ]
        )
        self.assertTrue(any("empty" in p for p in sdpcheck._check_prov(hdul, "x[0]")))
        self.assertTrue(
            any("NCOMBINE" in p for p in sdpcheck._check_ncombine(hdul, "x[0]"))
        )

        # _check_link resolves PHASE3CATALOG when PHASE3PROVENANCE is extension 1
        linked_cat = os.path.join(self._tmp.name, "linked.fits")
        prov_hdu = fits.BinTableHDU.from_columns(
            [fits.Column(name="PROV", format="68A", array=np.array([b"a.fits"]))],
            name="PHASE3PROVENANCE",
        )
        cat_hdu = fits.BinTableHDU.from_columns(
            [fits.Column(name="SOURCE_ID", format="K", array=np.array([1]))],
            name="PHASE3CATALOG",
        )
        fits.HDUList([fits.PrimaryHDU(), prov_hdu, cat_hdu]).writeto(linked_cat)
        src_hdr = fits.Header(
            {"TXRGF1": "linked.fits", "TXCTY1": "SOURCE_ID", "TFORM1": "K"}
        )
        self.assertEqual(
            sdpcheck._check_link(src_hdr, "1", {"linked.fits": linked_cat}, "src[1]"),
            [],
        )

        # finalize_files rejects corrupted pre-existing checksums
        prods = make_products(self._tmp.name, final=True)
        tile = prods["tile"]
        with fits.open(tile, mode="update") as h:
            h[0].header["DATASUM"] = "0000000000"
        with self.assertRaises(PipelineError):
            productmeta.finalize_files([(tile, "SCIENCE.IMAGE", ())])


if __name__ == "__main__":
    unittest.main()

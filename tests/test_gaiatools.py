"""Tests for the Gaia DR4 loader and reference cut (tools/gaiatools.py) on synthetic
Parquet trees in the ESA bulk layout (no NAS, no network)."""

import importlib.util
import os
import tempfile
import unittest
from unittest import mock

import astropy.units as u
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy_healpix import HEALPix

from vircampype.pipeline.errors import PipelineError, PipelineValueError
from vircampype.tools import gaiatools
from vircampype.tools.gaiatools import (
    _HTTPRangeFile,
    _matching_row_groups,
    _region_ranges,
    _to_astropy,
    download_gaia_cone,
    load_gaia_cone,
    select_gaia_references,
)

# Archive dtypes of the GaiaSource columns read by the loader
GAIA_SCHEMA = pa.schema(
    [
        ("source_id", pa.int64()),
        ("ref_epoch", pa.float64()),
        ("ra", pa.float64()),
        ("dec", pa.float64()),
        ("ra_error", pa.float32()),
        ("dec_error", pa.float32()),
        ("pmra", pa.float64()),
        ("pmdec", pa.float64()),
        ("pmra_error", pa.float32()),
        ("pmdec_error", pa.float32()),
        ("ra_pmra_corr", pa.float32()),
        ("dec_pmdec_corr", pa.float32()),
        ("ruwe", pa.float32()),
        ("ipd_frac_multi_peak", pa.int32()),
        ("astrometric_params", pa.int32()),
        ("astrometry_origin", pa.string()),
        ("unreliable_astrometry", pa.bool_()),
        ("phot_g_mean_mag", pa.float32()),
        ("phot_g_mean_flux", pa.float64()),
        ("phot_g_mean_flux_error", pa.float32()),
        ("parallax", pa.float64()),  # an extra column the loader must not need
    ]
)

# Regions of the synthetic trees: base pixels 0-B, base pixel 4 split into level 1
REGIONS = [c for c in "0123456789AB" if c != "4"] + ["40", "41", "42", "43"]

HP = HEALPix(nside=2**12, order="nested")
EDGE_DEC = 19.471220634490685  # border of base pixels 4 (below) and 0 at ra = 22.5


def pixel(ra: float, dec: float) -> int:
    return int(HP.lonlat_to_healpix(ra * u.deg, dec * u.deg))


def row(ra: float, dec: float, k: int = 0, id_at=None, **kwargs) -> dict:
    """A clean 5-parameter reference row; ``id_at`` = (ra, dec) of the ID pixel."""
    pix = pixel(*(id_at or (ra, dec)))
    values = {
        "source_id": (pix << 35) + k,
        "ref_epoch": 2017.5,
        "ra": ra,
        "dec": dec,
        "ra_error": 0.1,
        "dec_error": 0.1,
        "pmra": 5.0,
        "pmdec": -3.0,
        "pmra_error": 0.05,
        "pmdec_error": 0.05,
        "ra_pmra_corr": 0.1,
        "dec_pmdec_corr": -0.1,
        "ruwe": 1.0,
        "ipd_frac_multi_peak": 0,
        "astrometric_params": 95,
        "astrometry_origin": "all_source_astrometry",
        "unreliable_astrometry": False,
        "phot_g_mean_mag": 15.0,
        "phot_g_mean_flux": 1000.0,
        "phot_g_mean_flux_error": 1.0,
        "parallax": 1.0,
    }
    values.update(kwargs)
    return values


def make_table(rows: list[dict]):
    """Astropy table as returned by the loader."""
    names = gaiatools._GAIA_COLUMNS
    data = pa.Table.from_pylist(rows, schema=GAIA_SCHEMA).select(list(names))
    return _to_astropy(data)


def write_tree(
    table_dir: str,
    rows: list[dict],
    schema: pa.Schema,
    name: str,
    n_files: int = 1,
) -> None:
    """ESA layout: ``n_files`` files per region in separate sectors (rows by
    source_id pixel, dealt out in turn) plus the two inventories."""
    ranges = {rid: region_range(rid) for rid in REGIONS}
    md5, sizes = [], []
    for rid, (start, stop) in ranges.items():
        rows_region = [r for r in rows if start <= (r["source_id"] >> 35) < stop]
        for k in range(n_files):
            sector = f"00{k + 1}"
            rel = (
                f"./data/region={rid}/sector_{sector}/{name}_{rid}_{sector}_001.parquet"
            )
            path = os.path.join(table_dir, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            records = [
                {f.name: r.get(f.name) for f in schema} for r in rows_region[k::n_files]
            ]
            data = pa.Table.from_pylist(records, schema=schema)
            pq.write_table(data, path)
            open(path + ".ok", "w").close()  # marker files exist in the real copy
            md5.append(f"{'0' * 32}  {rel}\n")
            sizes.append(f"{rel}\t{os.path.getsize(path)}\n")
    with open(os.path.join(table_dir, "_MD5SUM.txt"), "w") as stream:
        stream.writelines(md5)
    with open(os.path.join(table_dir, "_data_file_sizes.txt"), "w") as stream:
        stream.writelines(sizes)


def region_range(rid: str) -> tuple[int, int]:
    level = len(rid) - 1
    index = "0123456789AB".index(rid[0]) * 4**level + (int(rid[1:], 4) if level else 0)
    return index * 4 ** (12 - level), (index + 1) * 4 ** (12 - level)


class GaiaTreeCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def gaia(self, rows: list[dict], n_files: int = 1) -> None:
        table_dir = os.path.join(self.root, "GaiaSource")
        write_tree(table_dir, rows, GAIA_SCHEMA, "GaiaSource", n_files)

    def cone(self, ra: float, dec: float, radius: float):
        return load_gaia_cone(self.root, SkyCoord(ra, dec, unit="deg"), radius)


class TestRegions(GaiaTreeCase):
    def test_region_ranges_tile_the_sky(self):
        self.gaia([row(45.0, 0.0)])
        ranges = _region_ranges(os.path.join(self.root, "GaiaSource"))
        self.assertEqual(set(ranges), set(REGIONS))
        self.assertEqual(ranges["0"], (0, 4**12))
        self.assertEqual(ranges["41"], ((4 * 4 + 1) * 4**11, (4 * 4 + 2) * 4**11))
        self.assertEqual(ranges["B"], (11 * 4**12, 12 * 4**12))

    def test_real_region_name(self):
        # Real names: base pixel + nested base-4 digits, e.g. region=7111 (level 3)
        regions = [c for c in "0123456789AB" if c != "7"] + ["70", "72", "73"]
        regions += ["710", "712", "713", "7110", "7111", "7112", "7113"]
        for rid in regions:
            os.makedirs(os.path.join(self.root, "data", f"region={rid}"))
        start, stop = _region_ranges(self.root)["7111"]
        self.assertEqual((start, stop), ((7 * 64 + 21) * 4**9, (7 * 64 + 22) * 4**9))
        # source_id >> 35 of rows read from the real GaiaSource_7111_001_002.parquet
        self.assertTrue(start <= 123135718 and 123207679 < stop)

    def test_incomplete_tree_raises(self):
        self.gaia([row(45.0, 0.0)])
        data = os.path.join(self.root, "GaiaSource", "data")
        os.rename(os.path.join(data, "region=42"), os.path.join(self.root, "moved"))
        with self.assertRaisesRegex(PipelineValueError, "do not tile"):
            self.cone(45.0, 0.0, 0.1)

    def test_overlapping_regions_raise(self):
        self.gaia([row(45.0, 0.0)])
        os.makedirs(os.path.join(self.root, "GaiaSource", "data", "region=4"))
        with self.assertRaisesRegex(PipelineValueError, "do not tile"):
            self.cone(45.0, 0.0, 0.1)

    def test_bad_region_name_raises(self):
        self.gaia([row(45.0, 0.0)])
        os.makedirs(os.path.join(self.root, "GaiaSource", "data", "region=C1"))
        with self.assertRaisesRegex(PipelineValueError, "Cannot parse"):
            self.cone(45.0, 0.0, 0.1)

    def test_missing_file_raises(self):
        self.gaia([row(44.9, 0.0), row(45.1, 0.0)])
        os.remove(
            os.path.join(
                self.root,
                "GaiaSource/data/region=5/sector_001/GaiaSource_5_001_001.parquet",
            )
        )
        with self.assertRaisesRegex(PipelineValueError, "missing"):
            self.cone(45.0, 0.0, 0.2)

    def test_short_file_raises(self):
        self.gaia([row(44.9, 0.0), row(45.1, 0.0)])
        path = os.path.join(
            self.root,
            "GaiaSource/data/region=5/sector_001/GaiaSource_5_001_001.parquet",
        )
        with open(path, "r+b") as stream:
            stream.truncate(os.path.getsize(path) - 10)
        with self.assertRaisesRegex(PipelineValueError, "incomplete copy"):
            self.cone(45.0, 0.0, 0.2)

    def test_inventories_must_agree(self):
        self.gaia([row(44.9, 0.0), row(45.1, 0.0)], n_files=2)
        path_md5 = os.path.join(self.root, "GaiaSource", "_MD5SUM.txt")
        with open(path_md5) as stream:
            lines = stream.readlines()
        with open(path_md5, "w") as stream:  # MD5 list misses a file of region 5
            stream.writelines([x for x in lines if "region=5/sector_002" not in x])
        with self.assertRaisesRegex(PipelineValueError, "do not list the same"):
            self.cone(45.0, 0.0, 0.2)
        with open(path_md5, "w") as stream:  # a duplicate entry
            stream.writelines(lines + [x for x in lines if "region=5/" in x][:1])
        with self.assertRaisesRegex(PipelineValueError, "do not list the same"):
            self.cone(45.0, 0.0, 0.2)

    def test_single_precision_position_raises(self):
        index = GAIA_SCHEMA.get_field_index("ra")
        schema = GAIA_SCHEMA.set(index, pa.field("ra", pa.float32()))
        table_dir = os.path.join(self.root, "GaiaSource")
        write_tree(table_dir, [row(45.1, 0.0)], schema, "GaiaSource")
        with self.assertRaisesRegex(PipelineValueError, "ra is float"):
            self.cone(45.1, 0.0, 0.1)

    def test_unused_region_not_checked(self):
        # Only the files of the regions that the cone touches must be complete
        self.gaia([row(44.9, 0.0), row(45.1, 0.0)])
        os.remove(
            os.path.join(
                self.root,
                "GaiaSource/data/region=B/sector_001/GaiaSource_B_001_001.parquet",
            )
        )
        self.assertEqual(len(self.cone(45.0, 0.0, 0.2)), 2)


class TestLoadGaiaCone(GaiaTreeCase):
    def test_cone_across_two_regions(self):
        self.gaia([row(44.9, 0.0, 1), row(45.1, 0.0, 2), row(45.5, 0.0, 3)])
        table = self.cone(45.0, 0.0, 0.2)
        np.testing.assert_allclose(sorted(table["ra"]), [44.9, 45.1])
        self.assertEqual(table["ra"].unit, u.deg)
        self.assertEqual(table["ra_error"].unit, u.mas)
        self.assertEqual(table["pmra"].unit, u.mas / u.yr)
        self.assertEqual(table["source_id"].dtype, np.int64)
        self.assertEqual(len(table.colnames), 20)

    def test_cone_across_ra_zero(self):
        self.gaia([row(359.95, 0.0, 1), row(0.05, 0.0, 2), row(0.5, 0.0, 3)])
        table = self.cone(0.0, 0.0, 0.1)
        np.testing.assert_allclose(sorted(table["ra"]), [0.05, 359.95])

    def test_multiple_files_and_batches(self):
        rows = [row(45.1 + 0.001 * k, 0.0, k) for k in range(7)]
        rows += [row(44.9 - 0.001 * k, 0.0, 10 + k) for k in range(5)]
        self.gaia(rows, n_files=3)
        with mock.patch.object(gaiatools, "_BATCH_SIZE", 2):
            table = self.cone(45.0, 0.0, 0.2)
        expected = sorted(r["source_id"] for r in rows)
        self.assertEqual(sorted(table["source_id"]), expected)

    def test_duplicate_across_files_and_batches_raises(self):
        rows = [row(45.1 + 0.001 * k, 0.0, k) for k in range(5)]
        rows += [row(45.2, 0.0, 0, id_at=(45.1, 0.0))]  # same source_id as rows[0]
        self.gaia(rows, n_files=2)
        with (
            mock.patch.object(gaiatools, "_BATCH_SIZE", 2),
            self.assertRaisesRegex(PipelineValueError, "Duplicate"),
        ):
            self.cone(45.0, 0.0, 0.3)

    def test_polar_cone(self):
        # Base pixels 0-3 meet at the pole: rows at all RAs, one just outside
        inside = [row(ra, 89.95, k) for k, ra in enumerate((0.0, 95.0, 185.0, 275.0))]
        self.gaia(inside + [row(10.0, 89.85, 9)])
        table = self.cone(123.0, 90.0, 0.1)
        expected = sorted(r["source_id"] for r in inside)
        self.assertEqual(sorted(table["source_id"]), expected)
        self.assertEqual(len({r["source_id"] >> 35 >> 24 for r in inside}), 4)

    def test_exact_cone_cut(self):
        # Inside the declination band but outside the cone (corner of the box)
        self.gaia([row(45.0, 0.0, 1), row(45.19, 0.19, 2)])
        self.assertEqual(len(self.cone(45.0, 0.0, 0.2)), 1)

    def test_straggler_inside_pad_found(self):
        # Stored in region 41 (source_id pixel below the edge), positioned in region 0
        straggler = row(22.5, EDGE_DEC + 0.05, id_at=(22.5, EDGE_DEC - 0.03))
        self.assertEqual(straggler["source_id"] >> 35 >> 22, 4 * 4 + 1)
        self.assertEqual(pixel(22.5, EDGE_DEC + 0.05) >> 24, 0)
        self.gaia([straggler, row(22.5, EDGE_DEC + 0.08, 1)])
        self.assertEqual(len(self.cone(22.5, EDGE_DEC + 0.08, 0.05)), 2)
        with mock.patch.object(gaiatools, "_PAD_DEG", 0.0):
            self.assertEqual(len(self.cone(22.5, EDGE_DEC + 0.08, 0.05)), 1)

    def test_nulls(self):
        self.gaia(
            [
                row(45.0, 0.0, 1, ruwe=None, ipd_frac_multi_peak=None),
                row(45.01, 0.0, 2, unreliable_astrometry=None, pmra=None),
            ]
        )
        table = self.cone(45.0, 0.0, 0.1)
        table.sort("source_id")
        self.assertTrue(np.isnan(table["ruwe"][0]))
        self.assertTrue(np.isnan(table["ipd_frac_multi_peak"][0]))
        self.assertEqual(table["ipd_frac_multi_peak"].dtype.kind, "f")
        self.assertTrue(np.isnan(table["pmra"][1]))
        # A null unreliable_astrometry counts as unreliable
        self.assertEqual(list(table["unreliable_astrometry"]), [False, True])

    def round_trip(self, name: str, **read_kwargs):
        """The cut study caches cones on disk: the reloaded table selects the same."""
        rows = [
            row(45.1, 0.0, 1),
            row(45.11, 0.0, 2, ruwe=None),
            row(45.12, 0.0, 3, unreliable_astrometry=None),
            row(45.13, 0.0, 4, ipd_frac_multi_peak=None, pmra=None),
        ]
        self.gaia(rows)
        table = self.cone(45.1, 0.0, 0.1)
        path = os.path.join(self.root, name)
        table.write(path)
        reloaded = Table.read(path, **read_kwargs)
        selected, counts = select_gaia_references(reloaded, 1.4, 5)
        expected, counts_expected = select_gaia_references(table, 1.4, 5)
        self.assertEqual(counts, counts_expected)
        self.assertEqual(counts["kept"], 1)
        self.assertEqual(list(selected["source_id"]), list(expected["source_id"]))

    def test_round_trip_through_fits(self):
        # By default astropy masks NaN when it reads FITS; masked input raises
        self.round_trip("cone.fits", mask_invalid=False)
        with self.assertRaisesRegex(PipelineValueError, "Masked"):
            select_gaia_references(
                Table.read(os.path.join(self.root, "cone.fits")), 1.4, 5
            )

    @unittest.skipUnless(
        importlib.util.find_spec("pandas"), "astropy reads Parquet only with pandas"
    )
    def test_round_trip_through_parquet(self):
        self.round_trip("cone.parquet")

    def test_missing_column_raises(self):
        self.gaia([row(45.0, 0.0)])
        path = os.path.join(
            self.root,
            "GaiaSource/data/region=5/sector_001/GaiaSource_5_001_001.parquet",
        )
        data = pq.read_table(path).drop_columns(["dec_pmdec_corr"])
        pq.write_table(data, path)
        sizes = os.path.join(self.root, "GaiaSource", "_data_file_sizes.txt")
        with open(sizes) as stream:
            lines = [
                f"{x.split()[0]}\t{os.path.getsize(path)}\n" if "region=5/" in x else x
                for x in stream
            ]
        with open(sizes, "w") as stream:
            stream.writelines(lines)
        with self.assertRaisesRegex(PipelineValueError, "dec_pmdec_corr"):
            self.cone(45.0, 0.0, 0.2)

    def test_duplicate_source_id_raises(self):
        self.gaia([row(45.1, 0.0, 1), row(45.11, 0.0, 1, id_at=(45.1, 0.0))])
        with self.assertRaisesRegex(PipelineValueError, "Duplicate"):
            self.cone(45.1, 0.0, 0.1)

    def test_unknown_origin_raises(self):
        self.gaia([row(45.1, 0.0, 1, astrometry_origin="something_new")])
        with self.assertRaisesRegex(PipelineValueError, "something_new"):
            self.cone(45.1, 0.0, 0.1)

    def test_empty_cone_raises(self):
        self.gaia([row(45.1, 0.0)])
        with self.assertRaisesRegex(PipelineValueError, "No Gaia sources"):
            self.cone(100.0, 0.0, 0.1)


class TestSelectGaiaReferences(unittest.TestCase):
    def select(self, rows, ruwe_max=1.4, ipd_max=5):
        return select_gaia_references(make_table(rows), ruwe_max, ipd_max)

    def test_truth_table(self):
        cases = [
            ({}, "kept"),
            ({"astrometry_origin": "gaia_source_environment"}, "origin"),
            ({"astrometry_origin": "crowded_field_source"}, "origin"),
            ({"astrometry_origin": "nss_two_body_orbit"}, "origin"),
            ({"astrometry_origin": "nss_acceleration_astro"}, "origin"),
            ({"astrometric_params": 3}, "astrometric_params"),
            ({"astrometric_params": 31}, "astrometric_params"),
            ({"astrometric_params": 2079}, "astrometric_params"),
            ({"astrometric_params": 3999}, "astrometric_params"),
            ({"unreliable_astrometry": True}, "unreliable_astrometry"),
            ({"unreliable_astrometry": None}, "unreliable_astrometry"),
            ({"pmra": None}, "astrometry"),
            ({"pmdec_error": None}, "astrometry"),
            ({"ra_error": -0.1}, "astrometry"),
            ({"pmra_error": 0.0}, "astrometry"),
            ({"ra_pmra_corr": None}, "astrometry"),
            ({"dec_pmdec_corr": 1.01}, "astrometry"),
            ({"ra_pmra_corr": -1.0}, "kept"),
            ({"phot_g_mean_flux": None}, "g_flux"),
            ({"phot_g_mean_flux": 0.0}, "g_flux"),
            ({"phot_g_mean_flux_error": float("nan")}, "g_flux"),
            ({"phot_g_mean_flux_error": -1.0}, "g_flux"),
            ({"phot_g_mean_mag": float("nan")}, "g_flux"),
            ({"ruwe": None}, "ruwe"),
            ({"ruwe": float("-inf")}, "ruwe"),
            ({"ruwe": 1.4}, "ruwe"),  # strict <
            ({"ruwe": 1.3999}, "kept"),
            ({"ipd_frac_multi_peak": None}, "ipd"),
            ({"ipd_frac_multi_peak": 5}, "ipd"),  # strict <
            ({"ipd_frac_multi_peak": 4}, "kept"),
            # Real code-3 / code-31 / NSS rows: first failing reason counts
            (
                {
                    "astrometric_params": 3,
                    "pmra": None,
                    "pmdec": None,
                    "unreliable_astrometry": None,
                },
                "astrometric_params",
            ),
            (
                {
                    "astrometry_origin": "gaia_source_environment",
                    "astrometric_params": 31,
                    "ruwe": None,
                },
                "origin",
            ),
        ]
        for kwargs, reason in cases:
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                # A clean row next to the tested one, so that one row survives
                rows = [row(45.0, 0.0, 0), row(45.0, 0.0, 1, **kwargs)]
                selected, counts = self.select(rows)
                expected = {key: 0 for key in counts} | {"kept": 1}
                expected[reason] += 1
                self.assertEqual(counts, expected)
                self.assertEqual(len(selected), expected["kept"])

    def test_counts_and_none_switches_off(self):
        rows = [
            row(45.0, 0.0, 1),
            row(45.0, 0.0, 2, ruwe=3.0),
            row(45.0, 0.0, 3, ipd_frac_multi_peak=50),
            row(45.0, 0.0, 4, ruwe=None, ipd_frac_multi_peak=None),
        ]
        _, counts = self.select(rows)
        self.assertEqual(
            counts,
            {
                "origin": 0,
                "astrometric_params": 0,
                "unreliable_astrometry": 0,
                "astrometry": 0,
                "g_flux": 0,
                "ruwe": 2,
                "ipd": 1,
                "kept": 1,
            },
        )
        # None switches the threshold off, never the rejection of nulls
        _, counts = self.select(rows, ruwe_max=None)
        self.assertEqual((counts["ruwe"], counts["ipd"], counts["kept"]), (1, 1, 2))
        _, counts = self.select(rows, ruwe_max=None, ipd_max=None)
        self.assertEqual((counts["ruwe"], counts["ipd"], counts["kept"]), (1, 0, 3))
        rows[3]["ruwe"] = 1.0
        _, counts = self.select(rows, ruwe_max=None, ipd_max=None)
        self.assertEqual((counts["ipd"], counts["kept"]), (1, 3))

    def test_masked_input_raises(self):
        # e.g. a study cache written to Parquet and read back with astropy
        table = Table(make_table([row(45.0, 0.0, 1), row(45.0, 0.0, 2)]), masked=True)
        table["pmra"].mask[1] = True
        with self.assertRaisesRegex(PipelineValueError, "Masked values in Gaia"):
            select_gaia_references(table, 1.4, 5)

    def test_no_survivor_raises(self):
        with self.assertRaisesRegex(PipelineValueError, "No Gaia reference"):
            self.select([row(45.0, 0.0, ruwe=2.0)])

    def test_epoch_of_rejected_rows_ignored(self):
        rows = [row(45.0, 0.0, 1), row(45.0, 0.0, 2, ref_epoch=2016.0, ruwe=3.0)]
        selected, _ = self.select(rows)
        self.assertEqual(list(selected["ref_epoch"]), [2017.5])

    def test_mixed_epoch_of_selected_rows_raises(self):
        rows = [row(45.0, 0.0, 1), row(45.0, 0.0, 2, ref_epoch=2016.0)]
        with self.assertRaisesRegex(PipelineValueError, "ref_epoch"):
            self.select(rows)

    def test_nonfinite_epoch_raises(self):
        with self.assertRaisesRegex(PipelineValueError, "ref_epoch"):
            self.select([row(45.0, 0.0, ref_epoch=None)])


def nss_row(k: int, **kwargs) -> dict:
    """GaiaSource NSS row: orbit model without proper motion, null ruwe/ipd."""
    values = {
        "astrometry_origin": "nss_two_body_orbit",
        "astrometric_params": 2079,
        "pmra": None,
        "pmdec": None,
        "pmra_error": None,
        "pmdec_error": None,
        "ra_pmra_corr": None,
        "dec_pmdec_corr": None,
        "ruwe": None,
        "unreliable_astrometry": None,
        "phot_g_mean_mag": 12.0,
        "phot_g_mean_flux": 5000.0,
        "phot_g_mean_flux_error": 2.0,
    }
    values.update(kwargs)
    return row(45.1, 0.0, k, **values)


class TestNssRowsDropped(GaiaTreeCase):
    def test_nss_rows_are_dropped(self):
        # NSS rows (no proper motion) fail the origin cut, with or without thresholds
        self.gaia([row(45.1, 0.0, 1), nss_row(2), nss_row(4)])
        table = self.cone(45.1, 0.0, 0.1)
        for ruwe_max, ipd_max in ((1.4, 5), (None, None)):
            selected, counts = select_gaia_references(table, ruwe_max, ipd_max)
            self.assertEqual(list(selected["source_id"] & 0xFF), [1])
            self.assertEqual(counts["origin"], 2)


class TestBuildMasterAstrometry(GaiaTreeCase):
    """build_master_astrometry on a synthetic tree, reloaded as the pipeline reads
    it: the epoch cards, obsdate and positions describe the same instant."""

    RA0, DEC0 = 150.0, 70.0  # high declination: RA motion is pmra / cos(dec)
    EPOCH_MEAN = 2021.3  # decimal year (pipeline convention)

    def build(self, warp_gaia: bool):
        from tests.test_cube import make_test_setup
        from vircampype.fits.common import FitsFiles
        from vircampype.fits.images.sky import SkyImagesProcessed

        rows = [
            row(self.RA0 + 0.01 * k, self.DEC0, k, pmra=100.0, pmdec=-50.0)
            for k in range(3)
        ]
        self.gaia(rows)
        setup = make_test_setup(
            self.root, local_gaia_catalog=self.root, warp_gaia=warp_gaia, silent=True
        )
        center = SkyCoord(self.RA0, self.DEC0, unit="deg")
        corners = SkyCoord(
            [self.RA0] * 2, [self.DEC0 - 0.05, self.DEC0 + 0.05], unit="deg"
        )
        cls = SkyImagesProcessed
        with (
            mock.patch.object(
                cls, "centroid_all", mock.PropertyMock(return_value=center)
            ),
            mock.patch.object(
                cls, "footprints_flat", mock.PropertyMock(return_value=corners)
            ),
            mock.patch.object(
                cls, "epoch_mean", mock.PropertyMock(return_value=self.EPOCH_MEAN)
            ),
            mock.patch.object(cls, "n_files", mock.PropertyMock(return_value=1)),
        ):
            cls(setup=setup, file_paths=[]).build_master_astrometry()
        master = FitsFiles(setup=setup).get_master_astrometry()
        return rows, master

    def check(self, warp_gaia: bool):
        from astropy.io import fits
        from astropy.time import Time

        rows, master = self.build(warp_gaia)
        header = master.headers_primary[0]
        for key, value, _ in gaiatools.gaia_cards(1.4):
            self.assertEqual(header[key], value)
        self.assertEqual(header["GAIAEP"], 2017.5)
        self.assertEqual(header["OBJECT"], "MASTER-ASTROMETRY")
        self.assertFalse(os.path.exists(master.paths_full[0] + ".part"))

        # EPOCH (decimal year), obsdate (Julian year) and the reloaded obstime agree
        gaia_time = Time(2017.5, format="jyear")
        epoch_time = (
            Time(self.EPOCH_MEAN, format="decimalyear") if warp_gaia else gaia_time
        )
        self.assertAlmostEqual(header["EPOCH"], epoch_time.utc.decimalyear, places=9)
        with fits.open(master.paths_full[0]) as hdul:
            obsdate = hdul[2].data["obsdate"]
            source_id = hdul[2].data["source_id"]
        np.testing.assert_allclose(obsdate, epoch_time.jyear, atol=1e-9)
        sc_master = master.skycoord[0][0]
        self.assertLess(abs((sc_master.obstime - epoch_time).to_value(u.s)), 1.0)

        # Moving the master to an observation epoch equals moving Gaia directly
        order = np.argsort(source_id)
        sc_master = sc_master[order]
        rows = sorted(rows, key=lambda r: r["source_id"])
        sc_gaia = SkyCoord(
            ra=[r["ra"] for r in rows] * u.deg,
            dec=[r["dec"] for r in rows] * u.deg,
            pm_ra_cosdec=[r["pmra"] for r in rows] * u.mas / u.yr,
            pm_dec=[r["pmdec"] for r in rows] * u.mas / u.yr,
            obstime=gaia_time,
        )
        obs_time = Time(2023.0, format="decimalyear")
        sep = sc_master.apply_space_motion(new_obstime=obs_time).separation(
            sc_gaia.apply_space_motion(new_obstime=obs_time)
        )
        self.assertLess(np.max(sep.to_value(u.mas)), 0.01)

        # RA offset at the master epoch follows pm_ra_cosdec (no extra cos(dec))
        dt = (epoch_time - gaia_time).to_value(u.yr)
        dra = (sc_master.ra.deg - sc_gaia.ra.deg) * np.cos(np.deg2rad(self.DEC0))
        np.testing.assert_allclose(dra * 3.6e6, 100.0 * dt, atol=0.01)

    def test_warp(self):
        self.check(warp_gaia=True)

    def test_no_warp(self):
        self.check(warp_gaia=False)


class _FakeResponse:
    """Minimal requests.Response stand-in for range and text GETs."""

    def __init__(self, status_code: int, body: bytes = b"", headers=None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self.closed = False

    @property
    def text(self) -> str:
        return self._body.decode("utf-8")

    def iter_content(self, chunk_size: int = 65536):
        for start in range(0, len(self._body), chunk_size):
            yield self._body[start : start + chunk_size]

    def close(self) -> None:
        self.closed = True


class _FakeCDNSession:
    """Serves a local ``GaiaSource/`` directory tree as an HTTP/Range CDN."""

    def __init__(self, root: str, base_url: str = "https://cdn.example/gdr4"):
        self.root = root
        self.base_url = base_url.rstrip("/")
        self.requests: list[tuple[str, str | None]] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url: str, headers=None, stream=False, timeout=None):
        range_hdr = (headers or {}).get("Range")
        self.requests.append((url, range_hdr))
        prefix = self.base_url + "/"
        if not url.startswith(prefix):
            return _FakeResponse(404)
        rel = url.removeprefix(prefix)
        path = os.path.join(self.root, rel)
        if not os.path.isfile(path):
            return _FakeResponse(404)
        with open(path, "rb") as stream_in:
            data = stream_in.read()
        if range_hdr is None:
            return _FakeResponse(200, data)
        span = range_hdr.removeprefix("bytes=")
        start_s, end_s = span.split("-", 1)
        start, end = int(start_s), int(end_s)
        chunk = data[start : end + 1]
        return _FakeResponse(
            206,
            chunk,
            headers={"Content-Range": f"bytes {start}-{end}/{len(data)}"},
        )


class TestRemoteCDN(GaiaTreeCase):
    """Online Gaia DR4 CDN fetch (HTTP byte-range Parquet reads + row-group pruning)."""

    BASE_URL = "https://cdn.example/gdr4"

    def test_remote_matches_local_cone(self):
        rows = [
            row(22.5, EDGE_DEC + 0.05, 1),
            row(22.5, EDGE_DEC - 0.05, 2),
            row(22.6, EDGE_DEC, 3),
            row(200.0, -50.0, 4),  # far away, different region
        ]
        self.gaia(rows, n_files=2)
        sc = SkyCoord(22.5, EDGE_DEC, unit="deg")
        local = load_gaia_cone(self.root, sc, 0.2)
        session = _FakeCDNSession(self.root, self.BASE_URL)
        with mock.patch("requests.Session", return_value=session):
            remote = download_gaia_cone(sc, 0.2, base_url=self.BASE_URL)
        self.assertEqual(remote.colnames, local.colnames)
        self.assertEqual(len(remote), len(local))
        for name in local.colnames:
            np.testing.assert_array_equal(
                np.asarray(remote[name]), np.asarray(local[name])
            )
            self.assertEqual(remote[name].unit, local[name].unit)
        # Only byte-range requests were used for Parquet files
        parquet_reqs = [
            r for u_req, r in session.requests if u_req.endswith(".parquet")
        ]
        self.assertTrue(parquet_reqs)
        self.assertTrue(all(r and r.startswith("bytes=") for r in parquet_reqs))

    def test_build_master_astrometry_online_default(self):
        from tests.test_cube import make_test_setup
        from vircampype.fits.common import FitsFiles
        from vircampype.fits.images.sky import SkyImagesProcessed

        ra0, dec0 = 150.0, 30.0
        rows = [row(ra0 + 0.01 * k, dec0, k) for k in range(3)]
        self.gaia(rows)
        # local_gaia_catalog left as None (default online fetch)
        setup = make_test_setup(self.root, warp_gaia=False, silent=True)
        self.assertIsNone(setup.local_gaia_catalog)
        center = SkyCoord(ra0, dec0, unit="deg")
        corners = SkyCoord([ra0, ra0], [dec0 - 0.05, dec0 + 0.05], unit="deg")
        session = _FakeCDNSession(self.root, gaiatools.GAIA_CDN_URL)
        cls = SkyImagesProcessed
        with (
            mock.patch("requests.Session", return_value=session),
            mock.patch.object(
                cls, "centroid_all", mock.PropertyMock(return_value=center)
            ),
            mock.patch.object(
                cls, "footprints_flat", mock.PropertyMock(return_value=corners)
            ),
            mock.patch.object(cls, "n_files", mock.PropertyMock(return_value=1)),
        ):
            cls(setup=setup, file_paths=[]).build_master_astrometry()
        master = FitsFiles(setup=setup).get_master_astrometry()
        self.assertEqual(len(master), 1)
        self.assertEqual(master.headers_primary[0]["GAIAREL"], "DR4")

    def test_row_group_pruning_dec_ra_wrap_pole_and_nulls(self):
        path = os.path.join(self.root, "multi_rg.parquet")
        groups = [
            [row(10.0, -40.0, 1)],  # rg 0: far in dec
            [row(180.0, 0.0, 2)],  # rg 1: far in ra
            [row(359.95, 0.0, 3)],  # rg 2: near RA=0 wrap
            [row(0.05, 0.0, 4)],  # rg 3: near RA=0 wrap
            [row(120.0, 89.8, 5)],  # rg 4: near north pole
            [row(0.02, -40.0, 6) | {"ra": None}],  # rg 5: null ra, far dec -> kept
            [row(180.0, 0.0, 7) | {"dec": None}],  # rg 6: null dec, far ra -> kept
            [
                row(10.0, -0.8999999999999998, 8)
            ],  # rg 7: float boundary at dec=-1.9, r=1
        ]
        writer = pq.ParquetWriter(path, GAIA_SCHEMA)
        try:
            for grp in groups:
                writer.write_table(pa.Table.from_pylist(grp, schema=GAIA_SCHEMA))
        finally:
            writer.close()

        pf = pq.ParquetFile(path)
        # Cone centered at RA=0.0, Dec=0.0, radius=0.2 keeps wrap + both null groups
        self.assertEqual(_matching_row_groups(pf, 0.0, 0.0, 0.2), [2, 3, 5, 6])
        # Polar cone skips RA pruning and keeps polar + both null groups
        self.assertEqual(_matching_row_groups(pf, 0.0, 89.9, 0.5), [4, 5, 6])
        # Floating-point boundary: matches row filter (abs(dec - (-1.9)) <= 1.0)
        self.assertIn(7, _matching_row_groups(pf, 10.0, -1.9, 1.0))

    def test_http_retries_and_errors(self):
        import requests

        data = b"0123456789abcdef"
        url = f"{self.BASE_URL}/GaiaSource/data/region=0/sector_001/x.parquet"
        calls = []

        class FlakySession:
            def __init__(self, responses):
                self._responses = list(responses)

            def get(self, u_req, headers=None, stream=False, timeout=None):
                calls.append((u_req, headers))
                item = self._responses.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        # 503 then ConnectionError then 206 succeeds
        sess = FlakySession(
            [
                _FakeResponse(503, headers={"Retry-After": "0"}),
                requests.ConnectionError("reset"),
                _FakeResponse(
                    206, data[4:10], headers={"Content-Range": "bytes 4-9/16"}
                ),
            ]
        )
        with mock.patch.object(gaiatools.time, "sleep"):
            rf = _HTTPRangeFile(sess, url, len(data))
            rf.seek(4)
            self.assertEqual(rf.read(6), data[4:10])
            self.assertEqual(rf.tell(), 10)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][1]["Accept-Encoding"], "identity")

        # 404 fails immediately without retrying
        calls.clear()
        with self.assertRaisesRegex(PipelineError, "HTTP 404"):
            _HTTPRangeFile(FlakySession([_FakeResponse(404)]), url, len(data)).read(4)
        self.assertEqual(len(calls), 1)

        # 200 OK (range ignored) fails without accepting the full body
        with self.assertRaisesRegex(PipelineError, "byte-range"):
            _HTTPRangeFile(
                FlakySession([_FakeResponse(200, data)]), url, len(data)
            ).read(4)

        # Encoded range response (Content-Encoding != identity) is rejected
        with self.assertRaisesRegex(PipelineError, "encoded byte-range"):
            _HTTPRangeFile(
                FlakySession(
                    [
                        _FakeResponse(
                            206,
                            data[:4],
                            headers={
                                "Content-Range": "bytes 0-3/16",
                                "Content-Encoding": "gzip",
                            },
                        )
                    ]
                ),
                url,
                len(data),
            ).read(4)

        # Content-Range with '*' total is rejected
        with self.assertRaisesRegex(PipelineError, "omits total file size"):
            _HTTPRangeFile(
                FlakySession(
                    [
                        _FakeResponse(
                            206, data[:4], headers={"Content-Range": "bytes 0-3/*"}
                        )
                    ]
                ),
                url,
                len(data),
            ).read(4)

        # Content-Range total mismatch raises PipelineValueError
        with self.assertRaisesRegex(PipelineValueError, "inventory lists 16"):
            _HTTPRangeFile(
                FlakySession(
                    [
                        _FakeResponse(
                            206, data[:4], headers={"Content-Range": "bytes 0-3/99"}
                        )
                    ]
                ),
                url,
                len(data),
            ).read(4)

        # Single retry budget: alternating 503 and truncated bodies stop at max_attempts
        calls.clear()
        mixed = [
            _FakeResponse(503, headers={"Retry-After": "0"}),
            _FakeResponse(206, data[:2], headers={"Content-Range": "bytes 0-3/16"}),
            _FakeResponse(503, headers={"Retry-After": "0"}),
            _FakeResponse(206, data[:2], headers={"Content-Range": "bytes 0-3/16"}),
        ]
        with (
            mock.patch.object(gaiatools.time, "sleep"),
            self.assertRaisesRegex(PipelineError, "Truncated read"),
        ):
            _HTTPRangeFile(FlakySession(mixed), url, len(data), max_attempts=4).read(4)
        self.assertEqual(len(calls), 4)

        # Retry-After exceeding the max wait stops immediately (numeric and HTTP-date)
        calls.clear()
        with self.assertRaisesRegex(PipelineError, "Retry-After"):
            _HTTPRangeFile(
                FlakySession([_FakeResponse(429, headers={"Retry-After": "120"})]),
                url,
                len(data),
            ).read(4)
        self.assertEqual(len(calls), 1)
        # HTTP-date Retry-After in the near past/present parses to 0s and retries
        calls.clear()
        past_date = "Wed, 21 Oct 2015 07:28:00 GMT"
        sess_date = FlakySession(
            [
                _FakeResponse(429, headers={"Retry-After": past_date}),
                _FakeResponse(206, data[:4], headers={"Content-Range": "bytes 0-3/16"}),
            ]
        )
        with mock.patch.object(gaiatools.time, "sleep") as sleep_mock:
            self.assertEqual(
                _HTTPRangeFile(sess_date, url, len(data)).read(4), data[:4]
            )
            sleep_mock.assert_called_once_with(0.0)

    def test_remote_inventory_validation(self):
        self.gaia([row(45.0, 0.0)])
        table_dir = os.path.join(self.root, "GaiaSource")
        # Remove one region from _data_file_sizes.txt -> fails full-sky tiling check
        path_sizes = os.path.join(table_dir, "_data_file_sizes.txt")
        with open(path_sizes) as stream:
            lines = [line for line in stream if "region=B/" not in line]
        with open(path_sizes, "w") as stream:
            stream.writelines(lines)
        session = _FakeCDNSession(self.root, self.BASE_URL)
        with (
            mock.patch("requests.Session", return_value=session),
            self.assertRaisesRegex(PipelineValueError, "do not tile the sky"),
        ):
            download_gaia_cone(
                SkyCoord(45.0, 0.0, unit="deg"), 0.2, base_url=self.BASE_URL
            )

        # Path traversal in inventory is rejected
        self.gaia([row(45.0, 0.0)])
        path_md5 = os.path.join(table_dir, "_MD5SUM.txt")
        with open(path_md5) as stream:
            bad_md5 = stream.read().replace("sector_001/", "../sector_001/")
        with open(path_md5, "w") as stream:
            stream.write(bad_md5)
        with open(path_sizes) as stream:
            bad_sizes = stream.read().replace("sector_001/", "../sector_001/")
        with open(path_sizes, "w") as stream:
            stream.write(bad_sizes)
        session = _FakeCDNSession(self.root, self.BASE_URL)
        with (
            mock.patch("requests.Session", return_value=session),
            self.assertRaisesRegex(PipelineValueError, "Unsafe relative path"),
        ):
            download_gaia_cone(
                SkyCoord(45.0, 0.0, unit="deg"), 0.2, base_url=self.BASE_URL
            )


if __name__ == "__main__":
    unittest.main()

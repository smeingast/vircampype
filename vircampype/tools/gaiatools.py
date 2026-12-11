"""Gaia DR4 astrometric reference stars from the local ESA bulk Parquet tables.

``root`` is the DR4 ``full_tables`` directory; only its ``GaiaSource/`` table is read,
in the ESA layout ``data/region=<id>/sector_*/*.parquet`` plus ``_MD5SUM.txt`` and
``_data_file_sizes.txt``. A region id is one base-pixel character (0-9, A, B) followed
by nested base-4 digits; it covers a range of HEALPix level-12 (nested) pixels, the
pixel encoded in ``source_id >> 35``.
"""

import logging
import os
from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table

from vircampype.pipeline.errors import PipelineValueError

# pyarrow and astropy-healpix are imported where the Parquet tables are read, so that
# everything else (calibration, the cards and guards) runs without them
if TYPE_CHECKING:
    import pyarrow as pa
    import pyarrow.parquet as pq

__all__ = [
    "GAIA_RELEASE",
    "IPD_MAX",
    "check_gaia_cards",
    "check_resampled_gaia",
    "gaia_cards",
    "is_masked",
    "load_gaia_cone",
    "select_gaia_references",
]

# Gaia data release of the reference catalog (written to GAIAREL; DR3/DR4 guards)
GAIA_RELEASE = "DR4"

# Reference-star cut defaults, set by the DR4 cut study (2026-12-10; VIRCAM tiles, SCAMP hold-out residuals):
# ipd < 5 needed (no cut was worse in all four tested tiles), ipd < 2 no better. Swapping NSS rows to their
# AllSourceAstrometry solution and dropping them were equal, so NSS rows are dropped (GAIANSS = False).
IPD_MAX = 5  # ipd_frac_multi_peak < IPD_MAX

_HEALPIX_LEVEL = 12
_NPIX = 12 * 4**_HEALPIX_LEVEL
_BASE_PIXELS = "0123456789AB"
_PAD_DEG = 0.1  # cone padding for the file selection (rows outside their region)
_BATCH_SIZE = 500_000


_ORIGIN_SINGLE_STAR = "all_source_astrometry"
_ORIGINS = {_ORIGIN_SINGLE_STAR, "gaia_source_environment", "crowded_field_source"}
_ASTROMETRIC_PARAMS_5P = 95

# GaiaSource columns read for the reference catalog
_GAIA_COLUMNS = (
    "source_id",
    "ref_epoch",
    "ra",
    "dec",
    "ra_error",
    "dec_error",
    "pmra",
    "pmdec",
    "pmra_error",
    "pmdec_error",
    "ra_pmra_corr",
    "dec_pmdec_corr",
    "ruwe",
    "ipd_frac_multi_peak",
    "astrometric_params",
    "astrometry_origin",
    "unreliable_astrometry",
    "phot_g_mean_mag",
    "phot_g_mean_flux",
    "phot_g_mean_flux_error",
)

# Astrometric columns that must be finite for a reference star
_ASTROMETRY_COLUMNS = (
    "ra",
    "dec",
    "ra_error",
    "dec_error",
    "pmra",
    "pmdec",
    "pmra_error",
    "pmdec_error",
    "ra_pmra_corr",
    "dec_pmdec_corr",
)

# pyarrow does not apply the units of the embedded VOTable metadata
_UNITS = {
    "ref_epoch": u.yr,
    "ra": u.deg,
    "dec": u.deg,
    "ra_error": u.mas,
    "dec_error": u.mas,
    "pmra": u.mas / u.yr,
    "pmdec": u.mas / u.yr,
    "pmra_error": u.mas / u.yr,
    "pmdec_error": u.mas / u.yr,
    "phot_g_mean_mag": u.mag,
    "phot_g_mean_flux": u.electron / u.s,
    "phot_g_mean_flux_error": u.electron / u.s,
}


def _region_ranges(table_dir: str) -> dict[str, tuple[int, int]]:
    """Level-12 pixel range ``[start, stop)`` of every ``region=<id>`` folder.

    Raises PipelineValueError for an unparsable region name or if the regions do not
    tile the ``12 * 4**12`` pixels of the sky exactly (e.g. an incomplete copy).
    """
    path_data = os.path.join(table_dir, "data")
    if not os.path.isdir(path_data):
        raise PipelineValueError(f"Gaia data folder not found: '{path_data}'")

    ranges = {}
    for name in os.listdir(path_data):
        if not name.startswith("region="):
            continue
        rid = name.removeprefix("region=")
        level = len(rid) - 1
        if (
            level < 0
            or level > _HEALPIX_LEVEL
            or rid[0] not in _BASE_PIXELS
            or any(c not in "0123" for c in rid[1:])
        ):
            raise PipelineValueError(
                f"Cannot parse Gaia region '{name}' in {path_data}"
            )
        index = _BASE_PIXELS.index(rid[0]) * 4**level + (
            int(rid[1:], 4) if level else 0
        )
        size = 4 ** (_HEALPIX_LEVEL - level)
        ranges[rid] = (index * size, (index + 1) * size)

    # The regions must cover every level-12 pixel exactly once
    edge = 0
    for start, stop in sorted(ranges.values()):
        if start != edge:
            raise PipelineValueError(
                f"Gaia regions in {path_data} do not tile the sky (gap or overlap at "
                f"level-12 pixel {edge}); incomplete copy?"
            )
        edge = stop
    if edge != _NPIX:
        raise PipelineValueError(
            f"Gaia regions in {path_data} do not tile the sky (they end at level-12 "
            f"pixel {edge} of {_NPIX}); incomplete copy?"
        )
    return ranges


def _files_for_pixels(table_dir: str, pixels: np.ndarray) -> list[tuple[int, int, str]]:
    """Parquet files of the regions that hold the given level-12 pixels.

    Returns ``(start, stop, path)`` per file, with the level-12 pixel range of its
    region. For these regions ``_MD5SUM.txt`` and ``_data_file_sizes.txt`` must list
    the same files once each, and every file must exist with the listed size;
    otherwise PipelineValueError.
    """
    ranges = _region_ranges(table_dir)
    pixels = np.unique(np.asarray(pixels, dtype=np.int64))
    regions = {
        rid: (start, stop)
        for rid, (start, stop) in ranges.items()
        if np.searchsorted(pixels, start) < np.searchsorted(pixels, stop)
    }

    # File inventories of the table
    path_md5 = os.path.join(table_dir, "_MD5SUM.txt")
    path_sizes = os.path.join(table_dir, "_data_file_sizes.txt")
    for path in (path_md5, path_sizes):
        if not os.path.isfile(path):
            raise PipelineValueError(f"Gaia file inventory not found: '{path}'")
    with open(path_md5) as stream:
        listed = [line.split(maxsplit=1)[1].strip() for line in stream if line.strip()]
    with open(path_sizes) as stream:
        size_lines = [line.rsplit(maxsplit=1) for line in stream if line.strip()]
    sizes = {rel.strip(): int(size) for rel, size in size_lines}

    files = []
    for rid, (start, stop) in sorted(regions.items()):
        prefix = f"./data/region={rid}/"
        in_md5 = [rel for rel in listed if rel.startswith(prefix)]
        in_sizes = [
            rel.strip() for rel, _ in size_lines if rel.strip().startswith(prefix)
        ]
        if not in_md5:
            raise PipelineValueError(f"No files listed in {path_md5} for region {rid}")
        if len(set(in_md5)) != len(in_md5) or sorted(in_md5) != sorted(in_sizes):
            raise PipelineValueError(
                f"{path_md5} and {path_sizes} do not list the same files of region "
                f"{rid} (once each); damaged inventory?"
            )
        for rel in sorted(in_md5):
            path = os.path.normpath(os.path.join(table_dir, rel))
            if not os.path.isfile(path):
                raise PipelineValueError(f"Gaia file missing: '{path}'")
            if os.path.getsize(path) != sizes[rel]:
                raise PipelineValueError(
                    f"Gaia file '{path}' has {os.path.getsize(path)} bytes, "
                    f"{path_sizes} lists {sizes[rel]}; incomplete copy?"
                )
            files.append((start, stop, path))
    return files


def _open_parquet(path: str, columns: tuple[str, ...]) -> "pq.ParquetFile":
    """Open a Gaia Parquet file; raise PipelineValueError on a missing column or a
    ``source_id``, ``ra`` or ``dec`` that is not int64 / float64."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Archive types of the identifying columns (IDs exceed 2**53; positions need
    # float64)
    types = {"source_id": pa.int64(), "ra": pa.float64(), "dec": pa.float64()}
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    missing = set(columns) - set(schema.names)
    if missing:
        raise PipelineValueError(
            f"Gaia file '{path}' lacks columns: {', '.join(sorted(missing))}"
        )
    wrong = [
        f"{name} is {schema.field(name).type}"
        for name, kind in types.items()
        if name in columns and schema.field(name).type != kind
    ]
    if wrong:
        raise PipelineValueError(f"Gaia file '{path}': {', '.join(wrong)}")
    return parquet


def _to_astropy(data: "pa.Table") -> Table:
    """Arrow table -> astropy Table with units.

    Null floats (and ``ipd_frac_multi_peak``, read as float) become NaN, a null
    ``unreliable_astrometry`` becomes True (null counts as unreliable). Nulls in the
    identifying columns raise PipelineValueError.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    table = Table()
    for name in data.column_names:
        column = data.column(name)
        if name in ("source_id", "astrometric_params", "astrometry_origin"):
            if column.null_count:
                raise PipelineValueError(f"{column.null_count} null '{name}' in Gaia")
            if name == "astrometry_origin":
                values = np.array(column.to_pylist(), dtype=str)
            else:
                values = column.to_numpy()
        elif name == "unreliable_astrometry":
            values = pc.fill_null(column, True).to_numpy()
        else:
            if name == "ipd_frac_multi_peak":
                column = pc.cast(column, pa.float64())
            values = pc.fill_null(column, float("nan")).to_numpy()
        table[name] = values
        if name in _UNITS:
            table[name].unit = _UNITS[name]
    return table


def is_masked(column) -> bool:
    """True if ``column`` holds masked values (MaskedColumn, numpy masked array or
    astropy ``Masked`` quantity)."""
    return bool(np.any(getattr(column, "mask", False)))


def _check_unmasked(table: Table) -> None:
    """Raise PipelineValueError if a column holds masked values (e.g. a table read
    back from Parquet with nulls): missing values must be NaN, which the checks see."""
    masked = [name for name in table.colnames if is_masked(table[name])]
    if masked:
        raise PipelineValueError(
            f"Masked values in Gaia columns {', '.join(masked)}; use NaN for nulls"
        )


def gaia_cards(ruwe_max: float | None) -> list[tuple[str, str | float | bool, str]]:
    """Header cards of the Gaia reference: release and cut.

    Written to the master astrometry and to every SCAMP ``.ahead``; a master or
    ``.ahead`` without the same values is not reused (:func:`check_gaia_cards`).
    A threshold that is switched off (None) is written as the string ``NONE``.
    """

    def threshold(value: float | None) -> str | float:
        return "NONE" if value is None else value

    return [
        ("GAIAREL", GAIA_RELEASE, "Gaia data release"),
        ("GAIARUWE", threshold(ruwe_max), "Gaia references: ruwe below"),
        ("GAIAIPD", threshold(IPD_MAX), "Gaia references: ipd_frac_multi_peak below"),
        # Fixed: NSS rows are dropped; rejects swap-made masters/.ahead of test runs
        ("GAIANSS", False, "Gaia NSS rows swapped (False: dropped)"),
    ]


def check_gaia_cards(
    header, ruwe_max: float | None, name: str, hint: str = "Delete it to rebuild it."
) -> None:
    """Raise PipelineValueError unless ``header`` carries :func:`gaia_cards`;
    ``hint`` (what to do) ends the message."""
    wrong = [
        f"{key} = {header.get(key, 'missing')!r} (needs {value!r})"
        for key, value, _ in gaia_cards(ruwe_max)
        if key not in header or header[key] != value
    ]
    if wrong:
        raise PipelineValueError(
            f"{name} was not made with this Gaia reference: {', '.join(wrong)}. {hint}"
        )


def check_resampled_gaia(
    path: str,
    ruwe_max: float | None,
    n_headers: int | None = None,
    hint: str = "Delete it and its weight to rebuild them.",
) -> None:
    """Raise PipelineValueError unless every detector header of the resampled
    pawprint ``path`` carries :func:`gaia_cards` (SWarp copies them from the
    ``.ahead``) and, if given, the pawprint has ``n_headers`` detectors."""
    with fits.open(path) as hdul:
        headers = [hdu.header for hdu in hdul[1:]]
    if n_headers not in (None, len(headers)):
        raise PipelineValueError(
            f"Resampled pawprint '{path}' has {len(headers)} detectors, expected "
            f"{n_headers}. {hint}"
        )
    for header in headers:
        check_gaia_cards(header, ruwe_max, f"Resampled pawprint '{path}'", hint)


def load_gaia_cone(root: str, skycoord: SkyCoord, radius: float) -> Table:
    """All GaiaSource rows within ``radius`` degrees of ``skycoord``.

    Files are selected by the level-12 HEALPix pixels of the cone padded by 0.1 deg
    (a few rows lie outside their region); rows are selected by their exact
    separation. Files are streamed in batches, never read whole.

    Returns the 20 columns of ``_GAIA_COLUMNS`` with units; nulls as in
    :func:`_to_astropy`. Raises PipelineValueError on a missing column, duplicate
    ``source_id``, unknown ``astrometry_origin`` or an empty cone.
    """
    import pyarrow as pa
    from astropy_healpix import HEALPix

    log = logging.getLogger(__name__)
    table_dir = os.path.join(root, "GaiaSource")

    center = skycoord.icrs
    ra0, dec0 = center.ra.deg, center.dec.deg
    hp = HEALPix(nside=2**_HEALPIX_LEVEL, order="nested")
    pixels = hp.cone_search_lonlat(center.ra, center.dec, (radius + _PAD_DEG) * u.deg)
    files = _files_for_pixels(table_dir, pixels)
    log.info(
        f"Reading Gaia cone (ra {ra0:.4f}, dec {dec0:.4f}, radius {radius:.3f} deg) "
        f"from {len(files)} GaiaSource files"
    )

    sin2_half = np.sin(np.deg2rad(radius) / 2) ** 2
    batches = []
    for _, _, path in files:
        parquet = _open_parquet(path, _GAIA_COLUMNS)
        for batch in parquet.iter_batches(
            batch_size=_BATCH_SIZE, columns=list(_GAIA_COLUMNS)
        ):
            if batch.column("ra").null_count or batch.column("dec").null_count:
                raise PipelineValueError(f"Null ra/dec in Gaia file '{path}'")
            ra = batch.column("ra").to_numpy()
            dec = batch.column("dec").to_numpy()

            # Declination band first, then the exact separation (haversine)
            keep = np.abs(dec - dec0) <= radius
            dec_r, ra_r = np.deg2rad(dec[keep]), np.deg2rad(ra[keep])
            hav = (
                np.sin((dec_r - np.deg2rad(dec0)) / 2) ** 2
                + np.cos(dec_r)
                * np.cos(np.deg2rad(dec0))
                * np.sin((ra_r - np.deg2rad(ra0)) / 2) ** 2
            )
            keep[keep] = hav <= sin2_half
            if keep.any():
                batches.append(batch.filter(pa.array(keep)))

    if not batches:
        raise PipelineValueError(
            f"No Gaia sources within {radius:.3f} deg of ({ra0:.4f}, {dec0:.4f})"
        )
    table = _to_astropy(pa.Table.from_batches(batches))

    if np.unique(table["source_id"]).size != len(table):
        raise PipelineValueError("Duplicate source_id in the Gaia cone")
    origins = set(np.unique(table["astrometry_origin"]))
    unknown = {o for o in origins - _ORIGINS if not o.startswith("nss_")}
    if unknown:
        raise PipelineValueError(
            f"Unknown Gaia astrometry_origin: {', '.join(sorted(unknown))}"
        )

    log.info(f"Read {len(table)} Gaia sources")
    return table


def select_gaia_references(
    table: Table, ruwe_max: float | None, ipd_max: float | None
) -> tuple[Table, dict[str, int]]:
    """Astrometric reference stars of a Gaia DR4 table.

    A row is kept if ``astrometry_origin`` is ``all_source_astrometry``,
    ``astrometric_params`` is 95 (5-parameter), ``unreliable_astrometry`` is False,
    astrometry and correlations are finite with positive errors and ``|corr| <= 1``,
    G magnitude, flux and flux error are finite with positive flux and flux error,
    ``ruwe`` and ``ipd_frac_multi_peak`` are finite, ``ruwe < ruwe_max`` and
    ``ipd_frac_multi_peak < ipd_max``. ``None`` switches a threshold off, not the
    finite check.

    Returns the kept rows and the number of rows by first failing reason (plus
    ``kept``). Raises PipelineValueError on masked values, if no row survives or if
    ``ref_epoch`` of the kept rows is not finite and unique.
    """
    log = logging.getLogger(__name__)
    _check_unmasked(table)

    def column(name: str) -> np.ndarray:
        return np.asarray(table[name])

    with np.errstate(invalid="ignore"):
        astrometry_ok = np.ones(len(table), dtype=bool)
        for name in _ASTROMETRY_COLUMNS:
            astrometry_ok &= np.isfinite(column(name))
        for name in ("ra_error", "dec_error", "pmra_error", "pmdec_error"):
            astrometry_ok &= column(name) > 0
        for name in ("ra_pmra_corr", "dec_pmdec_corr"):
            astrometry_ok &= np.abs(column(name)) <= 1
        g_ok = np.isfinite(column("phot_g_mean_mag"))
        for name in ("phot_g_mean_flux", "phot_g_mean_flux_error"):
            g_ok &= np.isfinite(column(name)) & (column(name) > 0)
        ruwe_ok = np.isfinite(column("ruwe"))
        if ruwe_max is not None:
            ruwe_ok &= column("ruwe") < ruwe_max
        ipd_ok = np.isfinite(column("ipd_frac_multi_peak"))
        if ipd_max is not None:
            ipd_ok &= column("ipd_frac_multi_peak") < ipd_max

    # Reasons in order; each row is counted under its first failing reason
    failures = {
        # str also for byte strings (a table read back from FITS)
        "origin": np.asarray(table["astrometry_origin"], dtype=str)
        != _ORIGIN_SINGLE_STAR,
        "astrometric_params": column("astrometric_params") != _ASTROMETRIC_PARAMS_5P,
        "unreliable_astrometry": column("unreliable_astrometry").astype(bool),
        "astrometry": ~astrometry_ok,
        "g_flux": ~g_ok,
        "ruwe": ~ruwe_ok,
        "ipd": ~ipd_ok,
    }
    keep = np.ones(len(table), dtype=bool)
    counts = {}
    for reason, fail in failures.items():
        counts[reason] = int(np.sum(keep & fail))
        keep &= ~fail
    counts["kept"] = int(np.sum(keep))
    log.info(
        f"Gaia reference cut (ruwe < {ruwe_max}, ipd < {ipd_max}): "
        + ", ".join(f"{k} {v}" for k, v in counts.items())
    )

    if counts["kept"] == 0:
        raise PipelineValueError(
            f"No Gaia reference stars left after the cut: {counts}"
        )
    selected = table[keep]
    epochs = np.unique(np.asarray(selected["ref_epoch"]))
    if epochs.size != 1 or not np.isfinite(epochs[0]):
        raise PipelineValueError(
            f"Gaia reference stars do not share one finite ref_epoch: {epochs[:5]}"
        )
    return selected, counts

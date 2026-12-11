"""Gaia DR4 astrometric reference stars from the ESA bulk Parquet tables.

The ``GaiaSource/`` table is read either from a local ``full_tables`` directory
(``root``) or directly over HTTPS from the official ESA Gaia DR4 CDN
(``GAIA_CDN_URL``, using HTTP byte-range requests so only the overlapping HEALPix
regions and needed columns are transferred). Both paths share the ESA layout
``data/region=<id>/sector_*/*.parquet`` plus ``_MD5SUM.txt`` and
``_data_file_sizes.txt``. A region id is one base-pixel character (0-9, A, B) followed
by nested base-4 digits; it covers a range of HEALPix level-12 (nested) pixels, the
pixel encoded in ``source_id >> 35``.
"""

import datetime
import email.utils
import io
import logging
import os
import time
from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table

from vircampype.pipeline.errors import PipelineError, PipelineValueError

# pyarrow and astropy-healpix are imported where the Parquet tables are read, so that
# everything else (calibration, the cards and guards) runs without them
if TYPE_CHECKING:
    import pyarrow as pa
    import pyarrow.parquet as pq

__all__ = [
    "GAIA_CDN_URL",
    "GAIA_RELEASE",
    "IPD_MAX",
    "check_gaia_cards",
    "check_resampled_gaia",
    "download_gaia_cone",
    "gaia_cards",
    "is_masked",
    "load_gaia_cone",
    "select_gaia_references",
]

# Gaia data release of the reference catalog (written to GAIAREL; DR3/DR4 guards)
GAIA_RELEASE = "DR4"

# Official ESA Gaia DR4 bulk Parquet CDN root (contains GaiaSource/)
GAIA_CDN_URL = "https://cdn.gea.esac.esa.int/Gaia/gdr4"

# HTTP retry settings for remote CDN reads
_HTTP_TIMEOUT = (15, 60)  # (connect, read) seconds
_HTTP_MAX_ATTEMPTS = 4
_HTTP_RETRY_STATUSES = {429, 500, 502, 503, 504}
_HTTP_BACKOFF_BASE = 1.0
_HTTP_MAX_RETRY_WAIT = 30.0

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


def _parse_region_ranges(
    region_names: list[str], source: str
) -> dict[str, tuple[int, int]]:
    """Level-12 pixel range ``[start, stop)`` of every ``region=<id>`` name.

    Raises PipelineValueError for an unparsable region name or if the regions do not
    tile the ``12 * 4**12`` pixels of the sky exactly (e.g. an incomplete copy).
    """
    ranges = {}
    for name in region_names:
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
            raise PipelineValueError(f"Cannot parse Gaia region '{name}' in {source}")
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
                f"Gaia regions in {source} do not tile the sky (gap or overlap at "
                f"level-12 pixel {edge}); incomplete copy?"
            )
        edge = stop
    if edge != _NPIX:
        raise PipelineValueError(
            f"Gaia regions in {source} do not tile the sky (they end at level-12 "
            f"pixel {edge} of {_NPIX}); incomplete copy?"
        )
    return ranges


def _region_ranges(table_dir: str) -> dict[str, tuple[int, int]]:
    """Level-12 pixel range ``[start, stop)`` of every ``region=<id>`` folder."""
    path_data = os.path.join(table_dir, "data")
    if not os.path.isdir(path_data):
        raise PipelineValueError(f"Gaia data folder not found: '{path_data}'")
    return _parse_region_ranges(os.listdir(path_data), path_data)


def _parse_inventory(
    md5_text: str,
    sizes_text: str,
    source_md5: str,
    source_sizes: str,
    regions: dict[str, tuple[int, int]],
) -> list[tuple[int, int, str, int]]:
    """Parse ``_MD5SUM.txt`` and ``_data_file_sizes.txt`` for the selected regions.

    Returns ``(start, stop, rel_path, expected_size)`` per file. Raises
    PipelineValueError if either inventory is malformed, misses a region, lists a
    file twice, disagrees with the other inventory, or contains a path outside the
    region folder.
    """
    listed = []
    for line in md5_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise PipelineValueError(f"Malformed line in {source_md5}: {line!r}")
        listed.append(parts[1].strip())

    size_entries = []
    for line in sizes_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.rsplit(maxsplit=1)
        if len(parts) != 2:
            raise PipelineValueError(f"Malformed line in {source_sizes}: {line!r}")
        rel = parts[0].strip()
        try:
            size = int(parts[1])
        except ValueError as exc:
            raise PipelineValueError(
                f"Non-integer size in {source_sizes}: {line!r}"
            ) from exc
        if size < 0:
            raise PipelineValueError(f"Negative size in {source_sizes}: {line!r}")
        size_entries.append((rel, size))
    sizes = dict(size_entries)

    files = []
    for rid, (start, stop) in sorted(regions.items()):
        prefix = f"./data/region={rid}/"
        in_md5 = [rel for rel in listed if rel.startswith(prefix)]
        in_sizes = [rel for rel, _ in size_entries if rel.startswith(prefix)]
        if not in_md5:
            raise PipelineValueError(
                f"No files listed in {source_md5} for region {rid}"
            )
        if len(set(in_md5)) != len(in_md5) or sorted(in_md5) != sorted(in_sizes):
            raise PipelineValueError(
                f"{source_md5} and {source_sizes} do not list the same files of "
                f"region {rid} (once each); damaged inventory?"
            )
        for rel in sorted(in_md5):
            if ".." in rel.split("/"):
                raise PipelineValueError(
                    f"Unsafe relative path in {source_md5}: {rel!r}"
                )
            files.append((start, stop, rel, sizes[rel]))
    return files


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
        md5_text = stream.read()
    with open(path_sizes) as stream:
        sizes_text = stream.read()

    entries = _parse_inventory(md5_text, sizes_text, path_md5, path_sizes, regions)
    files = []
    for start, stop, rel, expected_size in entries:
        path = os.path.normpath(os.path.join(table_dir, rel))
        if not os.path.isfile(path):
            raise PipelineValueError(f"Gaia file missing: '{path}'")
        actual_size = os.path.getsize(path)
        if actual_size != expected_size:
            raise PipelineValueError(
                f"Gaia file '{path}' has {actual_size} bytes, "
                f"{path_sizes} lists {expected_size}; incomplete copy?"
            )
        files.append((start, stop, path))
    return files


def _retry_delay(attempt: int, retry_after: str | None = None, url: str = "") -> float:
    """Seconds to wait before retry ``attempt`` (0-based).

    Parses both numeric delta-seconds and HTTP-date ``Retry-After`` values (RFC
    9110 §10.2.3). Raises PipelineError if the server requests a wait longer than
    ``_HTTP_MAX_RETRY_WAIT``.
    """
    if retry_after is not None:
        raw = retry_after.strip()
        delay: float | None = None
        try:
            parsed_num = float(raw)
            if np.isfinite(parsed_num) and parsed_num >= 0:
                delay = parsed_num
        except ValueError:
            try:
                dt = email.utils.parsedate_to_datetime(raw)
            except (TypeError, ValueError):
                dt = None
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=datetime.UTC)
                delay = max(
                    0.0, (dt - datetime.datetime.now(datetime.UTC)).total_seconds()
                )
        if delay is not None:
            if delay > _HTTP_MAX_RETRY_WAIT:
                raise PipelineError(
                    f"Server requested Retry-After={delay:.0f}s for '{url}', "
                    f"exceeding {_HTTP_MAX_RETRY_WAIT:.0f}s limit"
                )
            return delay
    return _HTTP_BACKOFF_BASE * (2**attempt)


def _http_get(
    session,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    stream: bool = False,
    timeout: tuple[float, float] = _HTTP_TIMEOUT,
    max_attempts: int = _HTTP_MAX_ATTEMPTS,
):
    """GET ``url`` with retries on transient network and HTTP errors."""
    import requests

    last_error: Exception | None = None
    for attempt in range(max_attempts):
        try:
            resp = session.get(url, headers=headers, stream=stream, timeout=timeout)
        except requests.RequestException as exc:
            last_error = exc
            if attempt + 1 < max_attempts:
                time.sleep(_retry_delay(attempt, url=url))
                continue
            raise PipelineError(
                f"Failed to fetch Gaia file '{url}' after {max_attempts} attempts: "
                f"{exc}"
            ) from exc

        if resp.status_code in _HTTP_RETRY_STATUSES:
            retry_after = resp.headers.get("Retry-After")
            status = resp.status_code
            resp.close()
            if attempt + 1 < max_attempts:
                time.sleep(_retry_delay(attempt, retry_after, url=url))
                continue
            raise PipelineError(
                f"Failed to fetch Gaia file '{url}' after {max_attempts} attempts "
                f"(HTTP {status})"
            )

        if resp.status_code >= 400:
            status = resp.status_code
            resp.close()
            raise PipelineError(f"Failed to fetch Gaia file '{url}' (HTTP {status})")

        return resp

    raise PipelineError(f"Failed to fetch Gaia file '{url}': {last_error}")


def _parse_content_range(header: str | None) -> tuple[int, int, int | None] | None:
    """Parse an HTTP ``Content-Range: bytes start-end/total`` header."""
    if not header:
        return None
    parts = header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bytes" or "/" not in parts[1]:
        return None
    span, total_str = parts[1].split("/", 1)
    if "-" not in span:
        return None
    try:
        start_s, end_s = span.split("-", 1)
        start, end = int(start_s), int(end_s)
        total = None if total_str.strip() == "*" else int(total_str)
    except ValueError:
        return None
    return start, end, total


class _HTTPRangeFile(io.RawIOBase):
    """Read-only seekable file backed by HTTP ``Range`` requests.

    Used with ``pyarrow.parquet.ParquetFile(..., pre_buffer=False)`` and
    ``iter_batches(..., use_threads=False)`` so only the Parquet footer and the
    needed column chunks are transferred, on a single thread.
    """

    def __init__(
        self,
        session,
        url: str,
        size: int,
        timeout: tuple[float, float] = _HTTP_TIMEOUT,
        max_attempts: int = _HTTP_MAX_ATTEMPTS,
    ):
        self._session = session
        self._url = url
        self._size = size
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self._pos + offset
        elif whence == io.SEEK_END:
            pos = self._size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if pos < 0:
            raise ValueError(f"Negative seek position: {pos}")
        self._pos = pos
        return pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        import requests

        expected = end - start + 1
        # Ask for raw bytes so byte offsets match the uncompressed Parquet file
        req_headers = {
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
        }
        last_error: str | None = None
        for attempt in range(self._max_attempts):
            try:
                resp = self._session.get(
                    self._url,
                    headers=req_headers,
                    stream=True,
                    timeout=self._timeout,
                )
            except requests.RequestException as exc:
                last_error = str(exc)
                if attempt + 1 < self._max_attempts:
                    time.sleep(_retry_delay(attempt, url=self._url))
                    continue
                raise PipelineError(
                    f"Failed to fetch Gaia file '{self._url}' after "
                    f"{self._max_attempts} attempts: {exc}"
                ) from exc

            try:
                if resp.status_code in _HTTP_RETRY_STATUSES:
                    retry_after = resp.headers.get("Retry-After")
                    status = resp.status_code
                    last_error = f"HTTP {status}"
                    if attempt + 1 < self._max_attempts:
                        delay = _retry_delay(attempt, retry_after, url=self._url)
                        resp.close()
                        time.sleep(delay)
                        continue
                    raise PipelineError(
                        f"Failed to fetch Gaia file '{self._url}' after "
                        f"{self._max_attempts} attempts (HTTP {status})"
                    )
                if resp.status_code >= 400:
                    raise PipelineError(
                        f"Failed to fetch Gaia file '{self._url}' "
                        f"(HTTP {resp.status_code})"
                    )
                if resp.status_code != 206:
                    raise PipelineError(
                        f"Server did not honor byte-range request for '{self._url}' "
                        f"(HTTP {resp.status_code})"
                    )
                encoding = (resp.headers.get("Content-Encoding") or "").strip().lower()
                if encoding and encoding != "identity":
                    raise PipelineError(
                        f"Server returned encoded byte-range response for "
                        f"'{self._url}' (Content-Encoding: {encoding!r})"
                    )
                parsed = _parse_content_range(resp.headers.get("Content-Range"))
                if parsed is None:
                    raise PipelineError(
                        f"Invalid Content-Range header for '{self._url}': "
                        f"{resp.headers.get('Content-Range')!r}"
                    )
                r_start, r_end, r_total = parsed
                if r_total is None:
                    raise PipelineError(
                        f"Content-Range for '{self._url}' omits total file size: "
                        f"{resp.headers.get('Content-Range')!r}"
                    )
                if r_total != self._size:
                    raise PipelineValueError(
                        f"Remote Gaia file '{self._url}' has {r_total} bytes, "
                        f"inventory lists {self._size}"
                    )
                if r_start != start or r_end != end:
                    raise PipelineError(
                        f"Unexpected Content-Range for '{self._url}': got "
                        f"{r_start}-{r_end}, requested {start}-{end}"
                    )
                # Read at most expected + 1 bytes so a misbehaving server cannot
                # stream the whole file into memory
                chunks = []
                got = 0
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    chunks.append(chunk)
                    got += len(chunk)
                    if got > expected:
                        raise PipelineError(
                            f"Response for '{self._url}' exceeded requested "
                            f"{expected} bytes"
                        )
                data = b"".join(chunks)
            except requests.RequestException as exc:
                last_error = str(exc)
                if attempt + 1 < self._max_attempts:
                    time.sleep(_retry_delay(attempt, url=self._url))
                    continue
                raise PipelineError(
                    f"Failed while reading '{self._url}' bytes {start}-{end}: {exc}"
                ) from exc
            finally:
                resp.close()

            if len(data) == expected:
                return data
            last_error = f"got {len(data)} of {expected} bytes"
            if attempt + 1 < self._max_attempts:
                time.sleep(_retry_delay(attempt, url=self._url))
                continue
            raise PipelineError(
                f"Truncated read from '{self._url}' bytes {start}-{end}: {last_error}"
            )

        raise PipelineError(
            f"Failed to read '{self._url}' bytes {start}-{end}: {last_error}"
        )

    def read(self, size: int | None = -1) -> bytes:
        if self._pos >= self._size or size == 0:
            return b""
        if size is None or size < 0:
            n = self._size - self._pos
        else:
            n = min(size, self._size - self._pos)
        data = self._fetch_range(self._pos, self._pos + n - 1)
        self._pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def _files_for_pixels_remote(
    base_url: str, pixels: np.ndarray, session
) -> list[tuple[int, int, str, int]]:
    """Remote Parquet file URLs and sizes for the regions holding ``pixels``.

    Fetches ``_MD5SUM.txt`` and ``_data_file_sizes.txt`` from
    ``<base_url>/GaiaSource/``, verifies that the listed regions tile the sky, and
    returns ``(start, stop, url, expected_size)`` per overlapping file.
    """
    table_url = f"{base_url.rstrip('/')}/GaiaSource"
    url_md5 = f"{table_url}/_MD5SUM.txt"
    url_sizes = f"{table_url}/_data_file_sizes.txt"

    resp_md5 = _http_get(session, url_md5)
    try:
        md5_text = resp_md5.text
    finally:
        resp_md5.close()

    resp_sizes = _http_get(session, url_sizes)
    try:
        sizes_text = resp_sizes.text
    finally:
        resp_sizes.close()

    # Extract region=<id> directory names from the size inventory and validate tiling
    region_names = set()
    for line in sizes_text.splitlines():
        line = line.strip()
        if not line:
            continue
        rel = line.rsplit(maxsplit=1)[0].strip()
        if rel.startswith("./data/"):
            rest = rel.removeprefix("./data/")
            first = rest.split("/", 1)[0]
            if first.startswith("region="):
                region_names.add(first)

    ranges = _parse_region_ranges(sorted(region_names), url_sizes)
    pixels = np.unique(np.asarray(pixels, dtype=np.int64))
    regions = {
        rid: (start, stop)
        for rid, (start, stop) in ranges.items()
        if np.searchsorted(pixels, start) < np.searchsorted(pixels, stop)
    }
    entries = _parse_inventory(md5_text, sizes_text, url_md5, url_sizes, regions)
    return [
        (start, stop, f"{table_url}/{rel.removeprefix('./')}", expected_size)
        for start, stop, rel, expected_size in entries
    ]


def _matching_row_groups(
    parquet: "pq.ParquetFile", ra0: float, dec0: float, radius: float
) -> list[int]:
    """Row-group indices whose ``ra``/``dec`` Parquet statistics can overlap the cone.

    Row groups lacking finite min/max statistics or containing nulls are always kept
    so the row-level validation still inspects them.
    """
    md = parquet.metadata
    if md.num_row_groups == 0:
        return []

    rg0 = md.row_group(0)
    col_idx = {rg0.column(j).path_in_schema: j for j in range(rg0.num_columns)}
    dec_idx = col_idx.get("dec")
    ra_idx = col_idx.get("ra")

    # Exact spherical RA half-width (with a small margin), away from the poles
    dra: float | None = None
    if abs(dec0) + radius < 89.0:
        ratio = np.sin(np.deg2rad(radius)) / np.cos(np.deg2rad(abs(dec0) + radius))
        if ratio < 1.0:
            candidate = float(np.rad2deg(np.arcsin(ratio))) + 0.01
            if candidate < 180.0:
                dra = candidate

    keep = []
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        # Retain any row group whose ra or dec lacks usable, null-free finite
        # statistics so the row-level Null ra/dec check always sees it
        if dec_idx is None or ra_idx is None:
            keep.append(i)
            continue
        st_dec = rg.column(dec_idx).statistics
        st_ra = rg.column(ra_idx).statistics
        if any(
            st is None
            or not st.has_min_max
            or st.null_count != 0
            or not (np.isfinite(st.min) and np.isfinite(st.max))
            for st in (st_dec, st_ra)
        ):
            keep.append(i)
            continue
        # Same subtraction as the row filter (np.abs(dec - dec0) <= radius)
        if dec0 - st_dec.max > radius or st_dec.min - dec0 > radius:
            continue
        if dra is not None and 0.0 <= st_ra.min <= st_ra.max <= 360.0:
            ra_lo, ra_hi = ra0 - dra, ra0 + dra
            overlaps = any(
                st_ra.min <= ra_hi + shift and st_ra.max >= ra_lo + shift
                for shift in (-360.0, 0.0, 360.0)
            )
            if not overlaps:
                continue
        keep.append(i)
    return keep


def _open_parquet(
    source, label: str, columns: tuple[str, ...], *, pre_buffer: bool = True
) -> "pq.ParquetFile":
    """Open a Gaia Parquet file; raise PipelineValueError on a missing column or a
    ``source_id``, ``ra`` or ``dec`` that is not int64 / float64."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Archive types of the identifying columns (IDs exceed 2**53; positions need
    # float64)
    types = {"source_id": pa.int64(), "ra": pa.float64(), "dec": pa.float64()}
    parquet = pq.ParquetFile(source, pre_buffer=pre_buffer)
    schema = parquet.schema_arrow
    missing = set(columns) - set(schema.names)
    if missing:
        raise PipelineValueError(
            f"Gaia file '{label}' lacks columns: {', '.join(sorted(missing))}"
        )
    wrong = [
        f"{name} is {schema.field(name).type}"
        for name, kind in types.items()
        if name in columns and schema.field(name).type != kind
    ]
    if wrong:
        raise PipelineValueError(f"Gaia file '{label}': {', '.join(wrong)}")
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


def load_gaia_cone(
    root: str | None,
    skycoord: SkyCoord,
    radius: float,
    *,
    base_url: str = GAIA_CDN_URL,
) -> Table:
    """All GaiaSource rows within ``radius`` degrees of ``skycoord``.

    If ``root`` is given, reads from the local ``<root>/GaiaSource/`` bulk tables;
    if ``root`` is ``None``, streams the needed columns over HTTPS from the ESA
    Gaia DR4 CDN (``base_url``) using HTTP byte-range requests.

    Files are selected by the level-12 HEALPix pixels of the cone padded by 0.1 deg
    (a few rows lie outside their region); row groups outside the cone's RA/Dec
    bounds are skipped and rows are selected by their exact separation. Files are
    streamed in batches, never read whole.

    Returns the 20 columns of ``_GAIA_COLUMNS`` with units; nulls as in
    :func:`_to_astropy`. Raises PipelineValueError on a missing column, duplicate
    ``source_id``, unknown ``astrometry_origin`` or an empty cone.
    """
    import pyarrow as pa
    from astropy_healpix import HEALPix

    log = logging.getLogger(__name__)
    center = skycoord.icrs
    ra0, dec0 = center.ra.deg, center.dec.deg
    hp = HEALPix(nside=2**_HEALPIX_LEVEL, order="nested")
    pixels = hp.cone_search_lonlat(center.ra, center.dec, (radius + _PAD_DEG) * u.deg)

    sin2_half = np.sin(np.deg2rad(radius) / 2) ** 2
    batches = []

    def read_batches(parquet: "pq.ParquetFile", label: str, *, use_threads: bool):
        row_groups = _matching_row_groups(parquet, ra0, dec0, radius)
        if not row_groups:
            return
        for batch in parquet.iter_batches(
            batch_size=_BATCH_SIZE,
            row_groups=row_groups,
            columns=list(_GAIA_COLUMNS),
            use_threads=use_threads,
        ):
            if batch.column("ra").null_count or batch.column("dec").null_count:
                raise PipelineValueError(f"Null ra/dec in Gaia file '{label}'")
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

    if root is not None:
        table_dir = os.path.join(root, "GaiaSource")
        files = _files_for_pixels(table_dir, pixels)
        log.info(
            f"Reading Gaia {GAIA_RELEASE} cone (ra {ra0:.4f}, dec {dec0:.4f}, "
            f"radius {radius:.3f} deg) from {len(files)} local GaiaSource files"
        )
        for _, _, path in files:
            parquet = _open_parquet(path, path, _GAIA_COLUMNS)
            read_batches(parquet, path, use_threads=True)
    else:
        import requests

        with requests.Session() as session:
            remote_files = _files_for_pixels_remote(base_url, pixels, session)
            log.info(
                f"Fetching Gaia {GAIA_RELEASE} cone (ra {ra0:.4f}, dec {dec0:.4f}, "
                f"radius {radius:.3f} deg) from {len(remote_files)} ESA CDN "
                f"GaiaSource files ({base_url})"
            )
            for _, _, url, size in remote_files:
                with _HTTPRangeFile(session, url, size) as handle:
                    parquet = _open_parquet(
                        handle, url, _GAIA_COLUMNS, pre_buffer=False
                    )
                    read_batches(parquet, url, use_threads=False)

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


def download_gaia_cone(
    skycoord: SkyCoord, radius: float, *, base_url: str = GAIA_CDN_URL
) -> Table:
    """Fetch Gaia DR4 ``GaiaSource`` rows within ``radius`` degrees of ``skycoord``
    directly from the ESA CDN (shortcut for ``load_gaia_cone(None, ...)``)."""
    return load_gaia_cone(None, skycoord, radius, base_url=base_url)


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

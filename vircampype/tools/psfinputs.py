"""Inputs of the tile PSF photometry (4.0): the tile, its weight, saturation map and
'full' catalog, and the exposures (resampled pawprints) the PSF models are built from.

Every extension must lie on the tile grid at an integer pixel offset, carry its
own SATURATE and GAIN, and have the band of the tile. Anything missing or inconsistent
raises, naming the file.
"""

import contextlib
import os
import uuid
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales

from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools.satmap import saturation_map_path
from vircampype.tools.wcstools import integer_wcs_offset

__all__ = [
    "BANDS",
    "CLIP_RESET",
    "ClipLog",
    "PsfInputs",
    "DetectorHdu",
    "catalog_positions",
    "named_errors",
    "pixel_scale",
    "positive_card",
    "psf_inputs",
    "read_band",
    "read_clip_log",
    "read_headers",
    "read_pixels",
    "replacing",
    "same_grid",
    "detector_hdus",
]

BANDS = ("J", "H", "Ks")

# Catalog columns every later step relies on (others are checked where they are used)
CATALOG_COLUMNS = ("NUMBER", "XWIN_IMAGE", "YWIN_IMAGE", "IMAFLAGS_ISO")

# A tile that is there with its weight and its clip log is not made again
CLIP_RESET = "delete the clip log and reset the run from 'tile'"


@dataclass(frozen=True)
class DetectorHdu:
    """One detector of one exposure, placed on the tile grid."""

    path: str
    hdu: int
    path_weight: str
    path_satmap: str | None  # None: read from the kept file, which has none
    exposure: int  # 1, 2, ... in the order of the files given
    detector: int  # number of the extension
    x0: int  # 0-based tile column of pixel (1, 1)
    y0: int  # 0-based tile row of pixel (1, 1)
    shape: tuple[int, int]  # (rows, columns)
    saturate: float
    gain: float


@dataclass(frozen=True)
class PsfInputs:
    """Everything the PSF photometry of one tile reads, checked for consistency."""

    band: str
    path_tile: str
    path_weight: str
    path_satmap: str
    path_catalog: str
    shape: tuple[int, int]  # (rows, columns)
    saturate: float
    gain: float
    n_sources: int
    detectors: tuple[DetectorHdu, ...]  # by exposure and detector, in any order given

    def __post_init__(self):
        # sums over the exposures depend on their order in the last digit
        detectors = tuple(
            sorted(self.detectors, key=lambda s: (s.exposure, s.detector))
        )
        object.__setattr__(self, "detectors", detectors)


@dataclass(frozen=True)
class ClipLog:
    """Pixels that SWarp rejected in the coadd of the tile."""

    path: str
    # by exposure and detector, fields x and y: tile pixels, 1-based. Where SWarp rejects
    # both of two inputs, x is one too large
    pixels: dict[tuple[int, int], np.ndarray]

    def reject(self, weight: np.ndarray, s: DetectorHdu, x0: int, y0: int) -> None:
        """Set the weight of a detector, or a part of it, to 0 where the coadd rejected it.
        The first pixel of ``weight`` is at column x0 and row y0 of the tile, 0-based."""
        pixels = self.pixels[s.exposure, s.detector]
        row, column = pixels["y"] - 1 - y0, pixels["x"] - 1 - x0
        on = (row >= 0) & (row < weight.shape[0])
        on &= (column >= 0) & (column < weight.shape[1])
        weight[row[on], column[on]] = 0


@contextlib.contextmanager
def named_errors(where: str) -> Iterator[None]:
    """A missing file, HDU, card or column, or a value that cannot be used, is a pipeline
    error that names ``where`` (file, HDU)."""
    try:
        yield
    except FileNotFoundError as e:
        raise PipelineFileNotFoundError(f"{where}: {e}") from e
    except (LookupError, OSError, TypeError, ValueError) as e:
        raise PipelineValueError(f"{where}: {e.args[0] if e.args else e}") from e
    except Exception as e:
        # damaged compressed pixels: astropy has no public name for this error
        if "compress" not in type(e).__module__:
            raise
        raise PipelineValueError(f"{where}: {e}") from e


@contextlib.contextmanager
def replacing(path: str) -> Iterator[str]:
    """Temporary name next to ``path`` to write to, not that of another run. The file is moved to ``path`` if all
    went well, else removed; an older ``path`` stays then."""
    folder, name = os.path.split(path)
    tmp = os.path.join(folder, f"tmp_{uuid.uuid4().hex}_{name}")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)


def read_pixels(path: str, hdu: int = 0, part: Any = np.s_[:]) -> np.ndarray:
    """(Part of) an image, as a copy."""
    with named_errors(f"{path}[{hdu}]"), fits.open(path, memmap=True) as f:
        return np.array(f[hdu].data[part])


def catalog_positions(catalog: fits.FITS_rec) -> np.ndarray:
    """x, y (2, n) of the sources of a tile catalog, 0-based."""
    xy = [np.asarray(catalog[k], float) - 1 for k in ("XWIN_IMAGE", "YWIN_IMAGE")]
    if bad := int((~np.isfinite(xy).all(axis=0)).sum()):
        raise PipelineValueError(f"{bad} sources without a position")
    return np.array(xy)


def read_clip_log(path: str, inputs: PsfInputs) -> ClipLog:
    """Clip log of the coadd of the tile. Its input numbers count the detectors of all
    exposures from 0, in the order of ``inputs``, that of the input list of the coadd."""
    if not os.path.isfile(path):
        raise PipelineFileNotFoundError(
            f"{path}: no clip log of the tile: reset the run from 'tile'"
        )
    columns = [("input", "i4"), ("x", "i4"), ("y", "i4"), ("sigma", "f4")]
    with warnings.catch_warnings():
        # a coadd without a rejected pixel
        warnings.filterwarnings("ignore", ".*input contained no data", UserWarning)
        try:
            lines = np.loadtxt(path, dtype=columns, ndmin=1)
        except (OSError, ValueError, OverflowError) as e:
            raise PipelineValueError(
                f"{path}: damaged or not readable: {e}: {CLIP_RESET}"
            ) from e
    lines = lines[np.argsort(lines["input"], kind="stable")]
    number, n = lines["input"], len(inputs.detectors)
    if len(other := number[(number < 0) | (number >= n)]):
        raise PipelineValueError(
            f"{path}: names input {other[0]}, the exposures of the tile are the inputs 0 to "
            f"{n - 1}: {CLIP_RESET}"
        )
    parts = np.split(lines, np.searchsorted(number, np.arange(1, n)))
    keys = [(s.exposure, s.detector) for s in inputs.detectors]
    return ClipLog(path, dict(zip(keys, parts, strict=True)))


def read_headers(path: str) -> list[fits.Header]:
    """Headers of all HDUs."""
    with named_errors(path), fits.open(path, memmap=True) as f:
        return [h.header for h in f]


def read_band(header: fits.Header, name: str) -> str:
    """Band from FILTER and/or HIERARCH ESO INS FILT1 NAME (J, H or Ks)."""
    keys = ("FILTER", "HIERARCH ESO INS FILT1 NAME")
    values = {str(header[k]).strip() for k in keys if header.get(k)}
    lookup = {b.upper(): b for b in BANDS}
    bands = {lookup.get(v.upper()) for v in values}
    if len(bands) != 1 or None in bands:
        raise PipelineValueError(f"{name}: no unique J/H/Ks band in {sorted(values)}")
    return bands.pop()


def pixel_scale(header: fits.Header) -> float:
    """Mean pixel scale (arcsec / px) from the WCS."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(header)
    return float(np.mean(proj_plane_pixel_scales(wcs))) * 3600


def positive_card(header: fits.Header, key: str, name: str) -> float:
    """Value of a card that must be a finite positive number."""
    try:
        value = float(header[key])
    except (KeyError, TypeError, ValueError):
        raise PipelineValueError(f"{name}: {key} missing or not a number") from None
    if not (np.isfinite(value) and value > 0):
        raise PipelineValueError(f"{name}: {key} = {value} is not positive")
    return value


def _require(path: str) -> str:
    if not os.path.isfile(path):
        raise PipelineFileNotFoundError(f"PSF photometry input not found: {path}")
    return path


def _offset(reference: fits.Header, header: fits.Header, name: str) -> tuple[int, int]:
    """integer_wcs_offset with the file named in the error."""
    with named_errors(name):
        return integer_wcs_offset(reference, header)


def _shape(header: fits.Header, name: str) -> tuple[int, int]:
    """(rows, columns) of an image."""
    with named_errors(name):
        return header["NAXIS2"], header["NAXIS1"]


def same_grid(reference: fits.Header, header: fits.Header, name: str) -> None:
    """Same shape and WCS as the reference (offset 0)."""
    shape = _shape(header, name)
    if shape != (reference["NAXIS2"], reference["NAXIS1"]):
        raise PipelineValueError(f"{name}: shape {shape} differs from its image")
    if _offset(reference, header, name) != (0, 0):
        raise PipelineValueError(f"{name}: not on the grid of its image")


def _exposure_headers(path: str) -> list[fits.Header]:
    """Headers of an exposure or one of its maps, which must have detector extensions."""
    headers = read_headers(path)
    if len(headers) < 2:
        raise PipelineValueError(f"{os.path.basename(path)}: no detector extensions")
    return headers


def detector_hdus(
    paths_exposures: Sequence[str],
    tile_header: fits.Header,
    band: str,
    paths_satmaps: Sequence[str],
) -> tuple[DetectorHdu, ...]:
    """
    All detector extensions of the exposures (extension k = detector k) with their
    weights (``.weight.fits`` next to them) and saturation maps, placed on the tile grid.
    Exposure k is file k.
    """
    if len(paths_satmaps) != len(paths_exposures):
        raise PipelineValueError(
            f"{len(paths_satmaps)} saturation maps for {len(paths_exposures)} exposures"
        )
    if len(set(paths_exposures)) != len(paths_exposures):
        raise PipelineValueError("an exposure is given twice")
    out = []
    for number, (path, path_satmap) in enumerate(
        zip(paths_exposures, paths_satmaps), start=1
    ):
        name = os.path.basename(path)
        path_weight = _require(path.removesuffix(".fits") + ".weight.fits")
        _require(path_satmap)
        primary, *headers = _exposure_headers(_require(path))
        if read_band(primary, name) != band:
            raise PipelineValueError(f"{name}: band differs from the tile ({band})")
        shapes = [_shape(h, f"{name}[{k}]") for k, h in enumerate(headers, start=1)]
        for path_other, kind in ((path_weight, "weight"), (path_satmap, "satmap")):
            others = _exposure_headers(path_other)[1:]
            if len(others) != len(headers):
                raise PipelineValueError(f"{name}: {kind} has another layout")
            for idx, (header, other) in enumerate(zip(headers, others), start=1):
                same_grid(header, other, f"{name} {kind}[{idx}]")
        for idx, header in enumerate(headers, start=1):
            label = f"{name}[{idx}]"
            x0, y0 = _offset(tile_header, header, label)
            out.append(
                DetectorHdu(
                    path=path,
                    hdu=idx,
                    path_weight=path_weight,
                    path_satmap=path_satmap,
                    exposure=number,
                    detector=idx,
                    x0=x0,
                    y0=y0,
                    shape=shapes[idx - 1],
                    saturate=positive_card(header, "SATURATE", label),
                    gain=positive_card(header, "GAIN", label),
                )
            )
    return tuple(out)


def psf_inputs(
    path_tile: str,
    paths_exposures: Sequence[str] = (),
    paths_satmaps: Sequence[str] = (),
    detectors: tuple[DetectorHdu, ...] | None = None,
) -> PsfInputs:
    """
    Collect and check the inputs of one tile: ``<tile>.fits`` with ``.weight.fits``,
    ``.satmap.fits`` and ``.full.fits.tab`` next to it, and the exposures with their
    saturation maps (see ``detector_hdus``). The catalog is the one before the calibration,
    which sets bad values (e.g. a negative ellipticity) to NaN. ``detectors`` replaces the
    files of the exposures by an explicit list (that of the kept file).
    """
    name = os.path.basename(path_tile)
    header = read_headers(_require(path_tile))[0]
    band, shape = read_band(header, name), _shape(header, name)
    path_weight = _require(path_tile.removesuffix(".fits") + ".weight.fits")
    same_grid(header, read_headers(path_weight)[0], f"{name} weight")
    path_satmap = _require(saturation_map_path(path_tile))
    same_grid(header, read_headers(path_satmap)[0], f"{name} satmap")
    path_catalog = _require(path_tile.removesuffix(".fits") + ".full.fits.tab")
    with named_errors(path_catalog):
        h = fits.getheader(path_catalog, 2)
        columns = {h[f"TTYPE{i}"] for i in range(1, h["TFIELDS"] + 1)}
        n_sources = int(h["NAXIS2"])
    missing = [c for c in CATALOG_COLUMNS if c not in columns]
    if missing:
        raise PipelineValueError(f"{os.path.basename(path_catalog)}: no {missing}")
    if detectors is not None and paths_exposures:
        raise PipelineValueError("Give either files of exposures or a list, not both")
    if detectors is None:
        detectors = detector_hdus(paths_exposures, header, band, paths_satmaps)
    if not detectors:
        raise PipelineValueError(f"{name}: no exposures")
    return PsfInputs(
        band=band,
        path_tile=path_tile,
        path_weight=path_weight,
        path_satmap=path_satmap,
        path_catalog=path_catalog,
        shape=shape,
        saturate=positive_card(header, "SATURATE", name),
        gain=positive_card(header, "GAIN", name),
        n_sources=n_sources,
        detectors=detectors,
    )

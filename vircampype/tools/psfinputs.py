"""Inputs of the tile PSF photometry (4.0): the tile, its weight, saturation map and
'full' catalog, and the exposures (resampled pawprints) the PSF models are built from.
One with several exposures in it, a stack, is used in the same way.

Every extension must lie on the tile grid at an integer pixel offset, carry its
own SATURATE and GAIN, and have the band of the tile. Anything missing or inconsistent
raises, naming the file.
"""

import contextlib
import os
import uuid
import warnings
from collections.abc import Iterator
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
    "PsfInputs",
    "StackHdu",
    "catalog_positions",
    "named_errors",
    "pixel_scale",
    "positive_card",
    "psf_inputs",
    "read_band",
    "read_headers",
    "read_pixels",
    "replacing",
    "same_grid",
    "stack_hdus",
]

BANDS = ("J", "H", "Ks")

# Catalog columns every later step relies on (others are checked where they are used)
CATALOG_COLUMNS = ("NUMBER", "XWIN_IMAGE", "YWIN_IMAGE", "IMAFLAGS_ISO")


@dataclass(frozen=True)
class StackHdu:
    """One detector of one exposure, placed on the tile grid."""

    path: str
    hdu: int
    path_weight: str
    path_satmap: str | None  # None: read from the kept file, which has none
    exposure: int  # 1, 2, ... in the order of the files given
    detector: int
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
    stacks: tuple[StackHdu, ...]  # by exposure and detector, in whatever order given

    def __post_init__(self):
        # sums over the exposures depend on their order in the last digit
        stacks = tuple(sorted(self.stacks, key=lambda s: (s.exposure, s.detector)))
        object.__setattr__(self, "stacks", stacks)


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


def _stack_headers(path: str) -> list[fits.Header]:
    """Headers of an exposure or one of its maps, which must have detector extensions."""
    headers = read_headers(path)
    if len(headers) < 2:
        raise PipelineValueError(f"{os.path.basename(path)}: no detector extensions")
    return headers


def stack_hdus(
    paths_stacks: list[str],
    tile_header: fits.Header,
    band: str,
    paths_satmaps: list[str] | None = None,
) -> tuple[StackHdu, ...]:
    """
    All detector extensions of the exposures (extension k = detector k) with their
    weights (``.weight.fits``) and saturation maps (``paths_satmaps``, default
    ``.satmap.fits`` next to them), placed on the tile grid. Exposure k is file k.
    """
    if paths_satmaps is None:
        paths_satmaps = [saturation_map_path(p) for p in paths_stacks]
    if len(paths_satmaps) != len(paths_stacks):
        raise PipelineValueError(
            f"{len(paths_satmaps)} saturation maps for {len(paths_stacks)} exposures"
        )
    if len(set(paths_stacks)) != len(paths_stacks):
        raise PipelineValueError("an exposure is given twice")
    out = []
    for number, (path, path_satmap) in enumerate(
        zip(paths_stacks, paths_satmaps), start=1
    ):
        name = os.path.basename(path)
        path_weight = _require(path.removesuffix(".fits") + ".weight.fits")
        _require(path_satmap)
        primary, *headers = _stack_headers(_require(path))
        if read_band(primary, name) != band:
            raise PipelineValueError(f"{name}: band differs from the tile ({band})")
        shapes = [_shape(h, f"{name}[{k}]") for k, h in enumerate(headers, start=1)]
        for path_other, kind in ((path_weight, "weight"), (path_satmap, "satmap")):
            others = _stack_headers(path_other)[1:]
            if len(others) != len(headers):
                raise PipelineValueError(f"{name}: {kind} has another layout")
            for idx, (header, other) in enumerate(zip(headers, others), start=1):
                same_grid(header, other, f"{name} {kind}[{idx}]")
        for idx, header in enumerate(headers, start=1):
            label = f"{name}[{idx}]"
            x0, y0 = _offset(tile_header, header, label)
            out.append(
                StackHdu(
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
    paths_stacks: list[str],
    stacks: tuple[StackHdu, ...] | None = None,
    paths_satmaps: list[str] | None = None,
) -> PsfInputs:
    """
    Collect and check the inputs of one tile: ``<tile>.fits`` with ``.weight.fits``,
    ``.satmap.fits`` and ``.full.fits.tab`` next to it, and the exposures with their
    saturation maps (see ``stack_hdus``). The catalog is
    the one before the calibration, which sets bad values (e.g. a negative ellipticity)
    to NaN. ``stacks`` replaces the files by an explicit list (those of the kept
    file).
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
    if stacks is not None and paths_stacks:
        raise PipelineValueError("Give either files of exposures or a list, not both")
    if stacks is None:
        stacks = stack_hdus(paths_stacks, header, band, paths_satmaps)
    if not stacks:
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
        stacks=stacks,
    )

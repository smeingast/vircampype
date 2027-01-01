"""PSF of the tile PSF photometry (4.0), mixed from the exposures, and the file that
keeps its inputs.

A tile is a mean of exposures with different seeing, so its PSF jumps where their
detectors begin and end. Here every source gets the PSF at its own position: the PSFEx
models of the detectors that cover it, mixed by their weights there.

A model is the PSFEx stamp inside 5 px, the wing law of its exposure outside 7 px and a
cosine blend between them, with unit flux inside r <= 6 px, times the flux scale of its
detector (``psfwing``). From 149 to 199 px the wing goes to zero with a cosine: a step at the
edge of a stamp would be found as sources, and a model that falls earlier leaves more light
of spikes to be found.

``<tile>.psfmix.fits`` keeps everything needed of the exposures, so that a tile can be
fitted again after they are gone:

    PRIMARY           TILE, BAND, NHDU, SHA_IMG, SHA_WHT (pixels of the tile and its weight),
                      MIXVERS (version of this layout), EXP<eee> (file name of exposure e)
    SCALE, I_<eee>    flux scales and wing laws, see ``psfwing.measure_wings``
    TILE_LAW          wing law of the tile
    PSF_<eee>_<dd>    PSFEx model of detector d of exposure e
    WEIGHT_<eee>_<dd> its weight on the pixels of the exposure, with its WCS

The coadd rejects pixels of single exposures. They have weight 0 here, from the clip log of
SWarp, so the weights of the exposures add up to that of the tile. ``write_mix`` tests it
on the whole tile, ``psffit.window_psf`` in every window of the fit.

Weights are integers in steps of 1/LEVELS of the median weight of the detector (Rice), so
they are off by at most 0.25 % of it, weights below half a step by up to one step. A
weight above 0 stays above 0. Every HDU has a checksum.
"""

import hashlib
import io
import os
import warnings
from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from scipy.ndimage import distance_transform_edt, spline_filter, spline_filter1d

from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools.psfinputs import (
    DetectorHdu,
    PsfInputs,
    named_errors,
    positive_card,
    read_band,
    read_pixels,
    replacing,
)
from vircampype.tools.psfmodel import psf_model_at
from vircampype.tools.psfwing import R_TOTAL, RNORM, Wing, load_wings
from vircampype.tools.wcstools import integer_wcs_offset

__all__ = ["MixedPSF", "PsfMix", "check_mix", "mix_id", "read_mix", "write_mix"]

MIX_VERSION = 1  # layout and meaning of the file; those of stacks have no MIXVERS
# Share of the tile pixels where the sum of the exposure weights and the tile weight may be
# over 1 % apart. Measured on three tiles: 2e-6, without the clip log 8.5e-3
SUM_OFF_MAX = 5e-4
# A tile that is there with its weight and its log is not made again
CLIP_RESET = "delete the clip log and reset the run from 'tile'"
LEVELS = 200
WCS_CARDS = [f"{k}{i}" for k in ("CTYPE", "CUNIT", "CRVAL", "CRPIX") for i in (1, 2)]
WCS_CARDS += ["CD1_1", "CD1_2", "CD2_1", "CD2_2"]

SAMPLING = 0.5  # px per step of the model grid
GRID_HALF = 404  # half size of the model grid (steps): 399 px stamps at any shift
STAMP_MAX = 399  # largest stamp (px)
STAMP_DEFAULT = 149
BLEND = (5.0, 7.0)  # PSFEx model inside, wing outside, cosine between (px)
TAPER = (149.0, 199.0)  # the wing goes to zero with a cosine (px); 199 = STAMP_MAX // 2
CORE = 24  # half size of the PSFEx plane (steps)
HALF_SMALL = 30  # half size of the grid of the core stamps (steps)
STAMP_CORE = 25  # px; the core ends at 7 px
CHUNK = 1000  # sources rendered at once
DETECTION_STEP = 64  # px between the positions averaged for the detection PSF
TAPS = np.arange(-2, 3)  # grid points of the spline around a pixel


# ---------------------------------------------------------------- the kept file


@dataclass(frozen=True)
class PsfMix:
    """Content of a kept file, placed on the tile grid."""

    path: str
    detectors: tuple[DetectorHdu, ...]  # path and HDU: of the weight in this file
    models: tuple[tuple[fits.Header, np.ndarray], ...]  # header and PSFEx planes
    wings: dict[int, Wing]  # by exposure
    tile_law: Wing
    scale: dict[tuple[int, int], float]  # by exposure and detector
    wing_radius: float  # px, the law of the tile is measured to here


def _tile_name(path_tile: str) -> str:
    return os.path.basename(path_tile).removesuffix(".fits")


def _pixel_hash(path: str) -> str:
    """SHA-256 of shape, type and pixels of the first image of a file, whatever its
    header says."""
    digest = hashlib.sha256()
    image = (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)
    with named_errors(path), fits.open(path, memmap=True) as hdul:
        images = [h for h in hdul if isinstance(h, image) and h.header["NAXIS"] == 2]
        if not images:
            raise PipelineValueError("no image")
        data = images[0].data
        dtype = data.dtype.newbyteorder("<")
        digest.update(f"{data.shape} {dtype.str}".encode())
        for k in range(0, len(data), 1000):
            digest.update(data[k : k + 1000].astype(dtype).tobytes())
    return digest.hexdigest()


def _check_version(header: fits.Header) -> None:
    if header.get("MIXVERS") != MIX_VERSION:
        raise PipelineValueError(
            "is of an older version: reset the run from 'tile' (this needs the resampled "
            "exposures)"
        )


def _read_clip_log(path: str, n_inputs: int) -> list[np.ndarray]:
    """
    Pixels that SWarp rejected in the coadd of the tile, for each of its ``n_inputs`` inputs
    (the detectors of all exposures, in the order of the input list): x and y on the tile,
    1-based. Where SWarp rejects both of two inputs, x is one too large.
    """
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
        except ValueError as e:
            raise PipelineValueError(f"{path}: damaged: {e}: {CLIP_RESET}") from e
    lines = lines[np.argsort(lines["input"], kind="stable")]
    other = lines["input"][(lines["input"] < 0) | (lines["input"] >= n_inputs)]
    if len(other):
        raise PipelineValueError(
            f"{path}: names input {other[0]}, the exposures of the tile are the inputs 0 to "
            f"{n_inputs - 1}: {CLIP_RESET}"
        )
    return np.split(lines, np.searchsorted(lines["input"], np.arange(1, n_inputs)))


def _reject(weight: np.ndarray, x0: int, y0: int, lines: np.ndarray) -> None:
    """Set the weight of a detector to 0 where the coadd rejected it (its lines of the clip
    log). Its first pixel is at column x0 and row y0 of the tile, 0-based."""
    row, column = lines["y"] - 1 - y0, lines["x"] - 1 - x0
    on = (row >= 0) & (row < weight.shape[0])
    on &= (column >= 0) & (column < weight.shape[1])
    weight[row[on], column[on]] = 0


def _check_sum(total: np.ndarray, path_weight: str, path_cliplog: str) -> None:
    """Stops if the sum of the exposure weights is not the weight of the tile: then the clip
    log is not complete or not that of these exposures in this order. ``total`` is changed
    (a tile takes 1 GB)."""
    tile = read_pixels(path_weight)
    on = tile > 0
    np.divide(total, tile, out=total, where=on)
    ratio = total[on]
    del tile, on
    off = float(((ratio < 0.99) | (ratio > 1.01)).mean())
    median = float(np.median(ratio, overwrite_input=True))
    if not (abs(median - 1) <= 0.01 and off <= SUM_OFF_MAX):
        raise PipelineValueError(
            f"{path_cliplog}: without the pixels of this clip log the weights of the "
            f"exposures do not add up to {path_weight}: median ratio {median:.4f}, "
            f"{off:.3%} of the pixels more than 1 % off (limit {SUM_OFF_MAX:.2%}): "
            f"{CLIP_RESET}"
        )


def _pack_weight(weight: np.ndarray, where: str) -> fits.CompImageHDU:
    on = np.isfinite(weight) & (weight > 0)
    if not on.any():
        raise PipelineValueError(f"{where}: no weight above 0")
    median, top = float(np.median(weight[on])), float(weight[on].max())
    step, most = median / LEVELS, np.iinfo("i2").max
    levels = np.maximum(np.rint(weight[on].astype("f8") / step), 1)
    if levels.max() > most:
        raise PipelineValueError(
            f"{where}: largest weight {top:.6g} is {top / median:.1f} times the median "
            f"{median:.6g}, more than 16-bit integers hold in steps of 1/{LEVELS} of it"
        )
    data = np.zeros(weight.shape, "i2")
    data[on] = levels
    hdu = fits.CompImageHDU(data, compression_type="RICE_1")
    hdu.header["BSCALE"], hdu.header["BZERO"] = step, 0.0
    return hdu


def _compressed(hdu: fits.CompImageHDU) -> fits.BinTableHDU:
    """The table that is in a file for a compressed image. It takes a tenth of the memory
    of the image; a tile has several hundred."""
    file = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(file)
    file.seek(0)
    return fits.open(file, disable_image_compression=True)[1]


def _read_model(hdu: fits.BinTableHDU, where: str) -> tuple[fits.Header, np.ndarray]:
    with named_errors(where):
        if hdu.header["PSF_SAMP"] != SAMPLING:
            raise PipelineValueError(f"PSF_SAMP is not {SAMPLING}")
        planes = np.array(hdu.data["PSF_MASK"][0], dtype=float)
        if planes.shape[1:] != (2 * CORE + 1,) * 2:
            raise PipelineValueError(f"planes of shape {planes.shape}")
        if not np.isfinite(planes).all():
            raise PipelineValueError("PSF model not finite")
        for card in ("POLSCAL1", "POLSCAL2"):
            positive_card(hdu.header, card, "PSF model")
        # stops if a card of the polynomial is missing or the planes are not its terms
        if not np.isfinite(psf_model_at(hdu.header, planes, 1.0, 1.0)).all():
            raise PipelineValueError("PSF model not finite at the first pixel")
    return hdu.header.copy(), planes


def write_mix(
    path: str,
    inputs: PsfInputs,
    folder_models: str,
    wings: list[fits.BinTableHDU],
    path_cliplog: str,
) -> None:
    """
    Write the kept file of a tile; an existing one is replaced once the new one is
    complete and verified.

    Stops if the weights, without the pixels of the clip log, do not add up to the weight of
    the tile (SUM_OFF_MAX).

    Parameters
    ----------
    path : str
        Output file.
    inputs : PsfInputs
        Tile and exposures.
    folder_models : str
        Folder with ``<name>.psf`` of every exposure ``<name>.fits``, one model per
        detector.
    wings : list[astropy.io.fits.BinTableHDU]
        Tables of ``psfwing.measure_wings``.
    path_cliplog : str
        Clip log of the coadd of the tile, made from the same exposures in the same order.
    """
    clipped = _read_clip_log(path_cliplog, len(inputs.detectors))
    models, weights, total = [], [], np.zeros(inputs.shape, "f4")
    for s, lines in zip(inputs.detectors, clipped, strict=True):
        key = f"{s.exposure:03d}_{s.detector:02d}"
        name = os.path.basename(s.path).removesuffix(".fits") + ".psf"
        path_model = os.path.join(folder_models, name)
        if not os.path.isfile(path_model):
            raise PipelineFileNotFoundError(
                f"{path_model}: no PSF model for {s.path}: reset the run from "
                f"'psf_models_resampled'"
            )
        with named_errors(path_model), fits.open(path_model) as f:
            if len(f) - 1 != sum(o.path == s.path for o in inputs.detectors):
                raise PipelineValueError(
                    f"{len(f) - 1} models, other than its exposure"
                )
            _read_model(f[s.hdu], f"HDU {s.hdu}")
            models.append(f[s.hdu].copy())
        models[-1].name = f"PSF_{key}"
        weight = read_pixels(s.path_weight, s.hdu)
        _reject(weight, s.x0, s.y0, lines)
        hdu = _pack_weight(weight, f"{s.path_weight}[{s.hdu}]")
        # as it is in the file
        ya, yb = max(s.y0, 0), min(s.y0 + s.shape[0], inputs.shape[0])
        xa, xb = max(s.x0, 0), min(s.x0 + s.shape[1], inputs.shape[1])
        part = np.s_[ya - s.y0 : yb - s.y0, xa - s.x0 : xb - s.x0]
        total[ya:yb, xa:xb] += hdu.data[part] * np.float32(hdu.header["BSCALE"])
        with named_errors(f"{s.path}[{s.hdu}]"):
            header = fits.getheader(s.path, s.hdu)
            for card in (*WCS_CARDS, "SATURATE", "GAIN"):
                hdu.header[card] = header[card]
        hdu.header["EXPOSURE"], hdu.header["DETECTOR"] = s.exposure, s.detector
        hdu.name = f"WEIGHT_{key}"
        weights.append(_compressed(hdu))
    _check_sum(total, inputs.path_weight, path_cliplog)
    del total
    hdul = fits.HDUList([fits.PrimaryHDU(), *(h.copy() for h in wings)])
    hdul += [*models, *weights]
    h = hdul[0].header
    h["TILE"], h["BAND"] = _tile_name(inputs.path_tile), inputs.band
    h["NHDU"], h["MIXVERS"] = len(hdul), MIX_VERSION
    h.update(
        {f"EXP{s.exposure:03d}": os.path.basename(s.path) for s in inputs.detectors}
    )
    h["SHA_IMG"] = _pixel_hash(inputs.path_tile)
    h["SHA_WHT"] = _pixel_hash(inputs.path_weight)
    with replacing(path) as tmp:
        hdul.writeto(tmp, checksum=True)
        verify_mix(tmp, h["TILE"])
        read_mix(tmp, inputs.path_tile)  # everything there and usable


def verify_mix(path: str, tile: str) -> None:
    """Stops if the file is not of ``tile``, of an older version, not the one that was
    written (reads all of it), or without a table or weight that is needed."""
    if not os.path.isfile(path):
        raise PipelineFileNotFoundError(f"{path}: no PSF mix file")
    try:
        header = fits.getheader(path, 0)
    except Exception as e:
        raise PipelineValueError(f"{path}: damaged PSF mix file: {e}") from e
    if (of := header.get("TILE")) != tile:
        raise PipelineValueError(f"{path}: of tile {of}, not {tile}")
    with named_errors(path):
        _check_version(header)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a wrong checksum is only a warning
            with fits.open(path, checksum=True, disable_image_compression=True) as f:
                n, expected = len(f), f[0].header["NHDU"]
                cards = ("CHECKSUM", "DATASUM")  # astropy tests only those it finds
                bare = [h.name for h in f if any(c not in h.header for c in cards)]
    except Exception as e:
        raise PipelineValueError(f"{path}: damaged PSF mix file: {e}") from e
    if n != expected:
        raise PipelineValueError(
            f"{path}: damaged PSF mix file: {n} of {expected} HDUs"
        )
    if bare:
        raise PipelineValueError(
            f"{path}: no CHECKSUM or DATASUM in {len(bare)} HDUs: {', '.join(bare[:5])}"
        )
    with fits.open(path, disable_image_compression=True) as f:
        # astropy finds an HDU by its name in any case
        names, scale = [h.name.upper() for h in f], load_wings(f, path)[1]
    keys = [f"{k}_{e:03d}_{d:02d}" for e, d in scale for k in ("PSF", "WEIGHT")]
    if bad := [k for k in keys if names.count(k) != 1]:
        raise PipelineValueError(f"{path}: needs one HDU {', '.join(bad[:5])}")


def check_mix(path: str, path_tile: str, path_weight: str) -> None:
    """Stops if the kept file is missing or damaged, of another tile, or was made with
    other pixels of the tile or its weight (header changes do not matter)."""
    verify_mix(path, _tile_name(path_tile))
    with named_errors(path):
        header = fits.getheader(path, 0)
    for card, other in (("SHA_IMG", path_tile), ("SHA_WHT", path_weight)):
        if header.get(card) != _pixel_hash(other):
            raise PipelineValueError(f"{path}: made with other pixels than {other}")


def mix_id(path: str) -> str:
    """Identity of the content of a kept file: SHA-256 of the cards and the data sums of
    its HDUs, without the time stamps, so a file written twice has the same. Stops if it
    is of an older version."""
    digest = hashlib.sha256()
    with named_errors(path), fits.open(path, disable_image_compression=True) as f:
        _check_version(f[0].header)
        for h in f:
            cards = [(c.keyword, c.value) for c in h.header.cards]
            digest.update(repr([c for c in cards if c[0] != "CHECKSUM"]).encode())
    return digest.hexdigest()


def read_mix(path: str, path_tile: str) -> PsfMix:
    """Detectors, PSF models and wing laws for the grid of a tile. The pixels of
    the file and of the tile are not tested here: ``check_mix`` must have run before
    (once per step, it reads everything)."""
    tile = _tile_name(path_tile)
    with named_errors(path_tile):
        header = fits.getheader(path_tile, 0)
    detectors, models = [], []
    with named_errors(path), fits.open(path) as f:
        card, wanted = f[0].header, (tile, read_band(header, tile))
        _check_version(card)
        if (card["TILE"], card["BAND"]) != wanted:
            raise PipelineValueError(f"of {card['TILE']} {card['BAND']}, not {wanted}")
        for k, hdu in enumerate(f):
            if not hdu.name.startswith("WEIGHT_"):
                continue
            h = hdu.header
            with named_errors(hdu.name):
                x0, y0 = integer_wcs_offset(header, h)
                detector = DetectorHdu(
                    path=path,
                    hdu=k,
                    path_weight=path,
                    path_satmap=None,
                    exposure=h["EXPOSURE"],
                    detector=h["DETECTOR"],
                    x0=x0,
                    y0=y0,
                    shape=hdu.shape,
                    saturate=h["SATURATE"],
                    gain=h["GAIN"],
                )
                model = f[hdu.name.replace("WEIGHT_", "PSF_")]
            detectors.append(detector)
            models.append(_read_model(model, model.name))
        wings, scale, tile_law = load_wings(f, "wing laws")
        radius = positive_card(f["SCALE"].header, "PSFWINGR", "SCALE")
    keys = [(s.exposure, s.detector) for s in detectors]
    if not keys or len(set(keys)) != len(keys):
        raise PipelineValueError(f"{path}: needs one weight per detector")
    if set(scale) != set(keys):
        raise PipelineValueError(f"{path}: flux scales of other detectors")
    if radius < R_TOTAL:
        raise PipelineValueError(
            f"{path}: wing law measured only out to {radius:g} px, not {R_TOTAL:g}"
        )
    return PsfMix(path, tuple(detectors), tuple(models), wings, tile_law, scale, radius)


_OPEN: dict[tuple, fits.HDUList] = {}  # the kept file in use, see _open_weights


def _close_weights() -> None:
    while _OPEN:
        _OPEN.popitem()[1].close()


def _open_weights(path: str) -> fits.HDUList:
    """Kept open: going through the headers of all detectors takes longer than reading.
    A file that was replaced meanwhile is opened again."""
    st = os.stat(path)
    key = (path, st.st_ino, st.st_mtime_ns, st.st_size)
    if key not in _OPEN:
        _close_weights()
        # not memory-mapped: the weights are scaled integers, astropy 8 refuses those
        _OPEN[key] = fits.open(path, memmap=False)
    return _OPEN[key]


def _read_weight(s: DetectorHdu, x0: int, y0: int, size: int) -> np.ndarray | None:
    """Weight of a detector on a tile window, None if it does not reach it."""
    xa, ya = max(s.x0, x0), max(s.y0, y0)
    xb, yb = min(s.x0 + s.shape[1], x0 + size), min(s.y0 + s.shape[0], y0 + size)
    if xa >= xb or ya >= yb:
        return None
    out = np.zeros((size, size), dtype="f4")
    part = np.s_[ya - s.y0 : yb - s.y0, xa - s.x0 : xb - s.x0]
    with named_errors(f"{s.path_weight}[{s.hdu}]"):
        data = _open_weights(s.path_weight)[s.hdu].section[part]
    out[ya - y0 : yb - y0, xa - x0 : xb - x0] = data
    out[~(np.isfinite(out) & (out > 0))] = 0
    return out if out.any() else None


# --------------------------------------------------------------------- the PSF
# Convention of crowdsource: x is the first axis of image and stamps, y the second


def _arguments(x, y, stampsz: int | None) -> tuple[np.ndarray, np.ndarray, int]:
    """Positions of one shape and the stamp size, checked."""
    size = STAMP_DEFAULT if stampsz is None else int(stampsz)
    if size % 2 == 0 or not 1 <= size <= STAMP_MAX:
        raise PipelineValueError(f"PSF stamp size {size} (odd, <= {STAMP_MAX})")
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise PipelineValueError("PSF: source position not finite")
    return x, y, size


def _b3(t: np.ndarray) -> np.ndarray:
    """Cubic B-spline."""
    a = np.abs(t)
    return np.where(
        a < 1, 2 / 3 - a**2 + a**3 / 2, np.where(a < 2, (2 - a) ** 3 / 6, 0)
    )


def _db3(t: np.ndarray) -> np.ndarray:
    """Derivative of the cubic B-spline."""
    a = np.abs(t)
    return np.sign(t) * np.where(
        a < 1, -2 * a + 1.5 * a**2, np.where(a < 2, -((2 - a) ** 2) / 2, 0)
    )


def _falling(r: np.ndarray, radii: tuple[float, float]) -> np.ndarray:
    """Cosine from 1 inside the first radius to 0 outside the second."""
    t = np.clip((r - radii[0]) / (radii[1] - radii[0]), 0, 1)
    return 0.5 * (1 + np.cos(np.pi * t))


class GridPSF:
    """Constant PSF: cubic spline of a 0.5 px grid, evaluated at the pixel centers. Same
    call as the PSF classes of crowdsource; the derivatives are those of the spline with
    respect to the source position."""

    def __init__(self, grid: np.ndarray):
        if grid.shape != (2 * GRID_HALF + 1,) * 2:
            raise PipelineValueError(f"PSF grid of shape {grid.shape}")
        self._coef = spline_filter(np.asarray(grid, dtype=float), order=3)
        self._cache: dict[int, np.ndarray] = {}

    def _planes(self, stampsz: int) -> np.ndarray:
        """Spline coefficients around every stamp pixel: (5, 5, stampsz, stampsz)."""
        if stampsz not in self._cache:
            idx = GRID_HALF + 2 * (np.arange(stampsz) - stampsz // 2)
            k = idx[None, :] + TAPS[:, None]
            planes = self._coef[k[:, None, :, None], k[None, :, None, :]]
            self._cache[stampsz] = planes.astype("f4")
        return self._cache[stampsz]

    def __call__(self, x, y, stampsz: int | None = None, deriv: bool = False):
        x, y, size = _arguments(x, y, stampsz)
        shape = x.shape
        sx, sy = (np.atleast_1d(q - np.round(q)) for q in (x, y))
        n = len(sx)
        # grid index of stamp pixel i for a shift s: center + 2 i - 2 s
        tx, ty = (-2 * s[:, None] - TAPS for s in (sx, sy))
        wx, wy = _b3(tx).astype("f4"), _b3(ty).astype("f4")
        terms = [(wx, wy)]
        if deriv:
            terms += [
                (-2 * _db3(tx).astype("f4"), wy),
                (wx, -2 * _db3(ty).astype("f4")),
            ]
        planes = self._planes(size)
        out = [np.empty((n, size, size), dtype="f4") for _ in terms]
        step = max(1, 20_000_000 // (5 * size * size))
        flat = planes.reshape(5, -1)
        for a in range(0, n, step):
            sl = slice(a, a + step)
            for res, (u, v) in zip(out, terms):
                part = (u[sl] @ flat).reshape(-1, 5, size * size)
                res[sl] = np.einsum("nj,njp->np", v[sl], part).reshape(-1, size, size)
        out = [r.reshape(shape + (size, size)) for r in out]
        return tuple(out) if deriv else out[0]


class _Renderer:
    """Model grids and core stamps from one PSFEx stamp per source, for one wing law.

    The four half-pixel phases (even/odd rows and columns) of a grid must hold the same
    flux, or the flux of a stamp depends on the sub-pixel position. PSFEx stamps violate
    this by a few per mille, so the core of each phase is scaled to their mean."""

    def __init__(self, wing: Wing, where: str):
        self.where = where  # named in errors
        g = GRID_HALF
        ax = np.arange(-g, g + 1) * SAMPLING
        r = np.hypot(ax[:, None], ax[None, :])
        w = _falling(r, BLEND)
        # grid of the wing alone
        self.outer = wing(np.maximum(r, 0.5)) * (1 - w) * _falling(r, TAPER)
        par = np.arange(-g, g + 1) % 2
        phase = 2 * par[:, None] + par[None, :]
        self.wing_sum = np.array([self.outer[phase == p].sum() for p in range(4)])
        inner = (par[:, None] == 0) & (par[None, :] == 0) & (r <= RNORM)
        self.wing_inner = self.outer[inner].sum()
        c = slice(g - CORE, g + CORE + 1)
        self.w = w[c, c].ravel()
        self.phase = phase[c, c].ravel()
        self.onehot = np.eye(4)[self.phase]
        self.inner = inner[c, c].ravel()
        n = 2 * HALF_SMALL + 1
        self.filter = spline_filter1d(np.eye(n), order=3, axis=0)

    def cores(self, planes: np.ndarray) -> np.ndarray:
        """Normalized grids without the wing (n, 49, 49) of PSFEx stamps."""
        c = planes.reshape(len(planes), -1) * self.w
        sums = c @ self.onehot
        if not (np.isfinite(sums).all() and (sums > 0).all()):
            raise PipelineValueError(f"{self.where}: PSF model with a sum not positive")
        total = (sums + self.wing_sum).mean(1, keepdims=True)
        c *= ((total - self.wing_sum) / sums)[:, self.phase]
        inside = c[:, self.inner].sum(1, keepdims=True)
        if not (np.isfinite(inside).all() and (inside > 0).all()):
            raise PipelineValueError(f"{self.where}: PSF model without flux in 6 px")
        return (c * (1 - self.wing_inner) / inside).reshape(planes.shape)

    def stamps(
        self, core: np.ndarray, x: np.ndarray, y: np.ndarray, size: int, deriv: bool
    ) -> list[np.ndarray]:
        """Core stamps at the sub-pixel positions of the sources, and derivatives."""
        k = HALF_SMALL - CORE
        f = self.filter[:, k:-k]
        coef = np.einsum("ij,njk,lk->nil", f, core, f, optimize=True)
        idx = HALF_SMALL + 2 * (np.arange(size) - size // 2)
        tx, ty = (-2 * (q - np.round(q))[:, None] - TAPS for q in (x, y))
        terms = [(_b3(tx), _b3(ty))]
        if deriv:
            terms += [(-2 * _db3(tx), _b3(ty)), (_b3(tx), -2 * _db3(ty))]
        out = []
        for u, v in terms:
            tmp = sum(
                u[:, j, None, None] * coef[:, idx + t] for j, t in enumerate(TAPS)
            )
            st = sum(
                v[:, j, None, None] * tmp[:, :, idx + t] for j, t in enumerate(TAPS)
            )
            out.append(st)
        return out


class MixedPSF:
    """
    PSF of a square tile window with the interface of crowdsource: called with positions
    in the window, x along its first axis (tile rows).

    Parameters
    ----------
    mix : PsfMix
        Content of the kept file.
    x0, y0 : int
        0-based tile column and row of the first window pixel.
    size : int
        Side of the window (px).
    where : str
        Name of tile and window for errors.
    """

    def __init__(self, mix: PsfMix, x0: int, y0: int, size: int, where: str):
        self.x0, self.y0, self.size = x0, y0, size
        self.parts = []
        for s, m in zip(mix.detectors, mix.models, strict=True):
            w = _read_weight(s, x0, y0, size)
            if w is not None:
                self.parts.append((s, m, w))
        if not self.parts:
            raise PipelineValueError(f"{where}: no exposure at tile window {x0}, {y0}")
        exposures = sorted({s.exposure for s, *_ in self.parts})
        self.ren = {
            e: _Renderer(mix.wings[e], f"{where}, exposure {e}") for e in exposures
        }
        self.wing = {e: GridPSF(r.outer) for e, r in self.ren.items()}
        self.scale = mix.scale
        self.total = np.sum([w for *_, w in self.parts], axis=0)
        # a pixel without data takes the mixture of the nearest pixel that has some
        self.nearest = distance_transform_edt(
            self.total == 0, return_distances=False, return_indices=True
        )
        g = np.arange(DETECTION_STEP // 2, size, DETECTION_STEP)
        r, c = (a.ravel() for a in np.meshgrid(g, g, indexing="ij"))
        use = self.total[r, c] > 0
        if use.any():
            r, c = r[use], c[use]
        else:  # a thin strip of data: the PSF at the nearest pixels that have data
            r, c = self.nearest[0][r, c], self.nearest[1][r, c]
        core, share = self.mixture(r, c)
        grid = np.sum([v.mean() * self.ren[e].outer for e, v in share.items()], axis=0)
        sl = slice(GRID_HALF - CORE, GRID_HALF + CORE + 1)
        grid[sl, sl] += core.mean(0)
        # crowdsource finds peaks with one PSF per image
        self.detection = GridPSF(grid)

    def _pixel(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        i, j = (np.clip(np.rint(q).astype(int), 0, self.size - 1) for q in (x, y))
        return i, j

    def fallback(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distance (px) to the pixel whose mixture is used, 0 = the source's own."""
        i, j = self._pixel(x, y)
        return np.hypot(self.nearest[0][i, j] - i, self.nearest[1][i, j] - j)

    def mixture(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """Mixed core grids at the positions and, per exposure, the factor of its wing."""
        i, j = self._pixel(x, y)
        i, j = self.nearest[0][i, j], self.nearest[1][i, j]
        core = np.zeros((len(x), 2 * CORE + 1, 2 * CORE + 1))
        share = {e: np.zeros(len(x)) for e in self.ren}
        for s, (h, planes), w in self.parts:
            k = np.flatnonzero(w[i, j] > 0)
            if len(k) == 0:
                continue
            col, row = y[k] + self.x0 - s.x0 + 1, x[k] + self.y0 - s.y0 + 1  # 1-based
            p = psf_model_at(h, planes, col, row)
            f = (
                w[i[k], j[k]]
                / self.total[i[k], j[k]]
                * self.scale[s.exposure, s.detector]
            )
            core[k] += f[:, None, None] * self.ren[s.exposure].cores(p)
            share[s.exposure][k] += f
        return core, share

    def __call__(self, x, y, stampsz: int | None = None, deriv: bool = False):
        x, y, size = _arguments(x, y, stampsz)
        a, b = x.ravel(), y.ravel()
        out = [np.zeros((len(a), size, size), "f4") for _ in range(3 if deriv else 1)]
        n = min(size, STAMP_CORE)
        sl = slice(size // 2 - n // 2, size // 2 + n // 2 + 1)
        some = next(iter(self.ren.values()))  # the spline is the same for all
        for k in range(0, max(len(a), 1), CHUNK):
            m = slice(k, k + CHUNK)
            core, share = self.mixture(a[m], b[m])
            for e, f in share.items():
                q = np.flatnonzero(f > 0)
                if len(q) == 0:
                    continue
                st = self.wing[e](a[m][q], b[m][q], stampsz=size, deriv=deriv)
                for s, v in zip(out, st if deriv else (st,), strict=True):
                    s[k + q] += f[q, None, None].astype("f4") * v
            for s, v in zip(out, some.stamps(core, a[m], b[m], n, deriv), strict=True):
                s[m, sl, sl] += v.astype("f4")
        out = [s.reshape(x.shape + (size, size)) for s in out]
        return tuple(out) if deriv else out[0]

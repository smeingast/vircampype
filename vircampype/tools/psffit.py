"""Fit of a whole tile with crowdsource (PSF photometry, 4.0).

The tile is fitted in windows of 1324 x 1324 px. The core of a window is one cell of a
1024 px grid, the margin around it 150 px; at the edge of the tile the window is moved
inwards. Only sources, model and sky of the core are kept.

Two passes over the blocks: the noise width of every block, whose median over the tile is
the factor K_SIGMA between the noise of the detection images (``tools/detection.py``) and
the one that makes the significance image of crowdsource have width 1 on blank sky; then
the fits. All passes, also the forced fits (``psfrows``), run in one pool of processes.

Pixel coordinates are 0-based, x = NAXIS1 = second numpy axis. crowdsource calls the first
numpy axis x; this is turned around only where it is called and where its table is read.
"""

import contextlib
import io
import logging
import os
import time
import traceback
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.stats import gaussian_fwhm_to_sigma, gaussian_sigma_to_fwhm
from astropy.table import Table, vstack
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage
from scipy.spatial import cKDTree

from vircampype.external.crowdsource import crowdsource_base as cb
from vircampype.pipeline.errors import PipelineError, PipelineValueError
from vircampype.tools.detection import detection_arrays, model_cutout, read_background
from vircampype.tools.psfinputs import (
    PsfInputs,
    named_errors,
    pixel_scale,
    positive_card,
    read_pixels,
    replacing,
)
from vircampype.tools.psfmix import PsfMix, StackPSF, check_mix, read_mix
from vircampype.tools.psfwing import RNORM, saturated_groups

log = logging.getLogger(__name__)

__all__ = [
    "SHAPES",
    "SIZE",
    "SUPPORT_MIN",
    "Block",
    "TileFit",
    "keep_output",
    "make_blocks",
    "read_window",
    "source_shapes",
    "window_psf",
]

CORE = 1024  # px
MARGIN = 150  # px
SIZE = CORE + 2 * MARGIN  # window (px)

THRESHOLD = 5.0  # detection, sigma
MAX_STARS = 40000  # per window
MAX_ITER = 10  # passes of crowdsource, one more for the final numbers
SHARP_FACTOR = 0.35  # psfvalsharpcutfac of fit_im, applied to all pixels
STAMP_FAINT, STAMP_BRIGHT, STAMP_SAT = 19, 59, 299  # px
PEAK_BRIGHT = 100.0  # significance of the peak pixel above which a star is bright
DEBLEND_RADIUS = 12.0  # px around saturated pixels where peaks are not split
BLIST_RADIUS = 5.0  # px, the rule of crowdsource itself in get_sizes
SUPPORT_MIN = 0.8  # share of the PSF on usable pixels of a VALID source
SHAPES = ("FWHM", "ELLIPTICITY")  # px, 1 - b/a; see source_shapes
SHAPE_WEIGHT = 1.5  # sigma of the weight of the moments / sigma of the tile PSF
SHAPE_RANGE = 0.3, 30.0  # px, sigmas of a source that its stamp can measure
SIGMA_BAD = 1e29  # noise of pixels without data is above this
WEIGHT_OFF_MAX = 0.1  # share of pixels with stack and tile weight more than 1 % apart
MATCH_RADIUS = 0.3  # arcsec; two rows closer than this are the same source
MIN_BLANK = 5000  # blank pixels needed to measure a noise width
MAD_FACTOR = 1.0 / 0.6744897501960817  # MAD of a normal distribution to its sigma


@dataclass(frozen=True)
class Block:
    """Window (x0, y0) and core [cx0, cx1) x [cy0, cy1) in tile pixels."""

    number: int  # 100 * row + column
    x0: int
    y0: int
    cx0: int
    cx1: int
    cy0: int
    cy1: int

    @property
    def core(self) -> tuple[slice, slice]:
        """Core in window pixels."""
        return (
            slice(self.cy0 - self.y0, self.cy1 - self.y0),
            slice(self.cx0 - self.x0, self.cx1 - self.x0),
        )

    @property
    def on_tile(self) -> tuple[slice, slice]:
        """Core in tile pixels."""
        return slice(self.cy0, self.cy1), slice(self.cx0, self.cx1)

    def in_core(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Tile positions whose pixel belongs to the core (half open)."""
        ok = (x >= self.cx0 - 0.5) & (x < self.cx1 - 0.5)
        return ok & (y >= self.cy0 - 0.5) & (y < self.cy1 - 0.5)


def make_blocks(shape: tuple[int, int]) -> list[Block]:
    ny, nx = shape
    if min(ny, nx) < SIZE:
        raise PipelineValueError(f"Tile of {shape} px is smaller than one window")
    out = []
    for r, cy in enumerate(range(0, ny, CORE)):
        for c, cx in enumerate(range(0, nx, CORE)):
            x0 = min(max(0, cx - MARGIN), nx - SIZE)
            y0 = min(max(0, cy - MARGIN), ny - SIZE)
            ends = min(cx + CORE, nx), min(cy + CORE, ny)
            out.append(Block(100 * r + c, x0, y0, cx, ends[0], cy, ends[1]))
    return out


# ------------------------------------------------------------------ one window


@dataclass(frozen=True)
class _Tile:
    """What every worker needs to know about the tile."""

    name: str
    path_tile: str
    path_weight: str
    path_satmap: str
    path_background: str
    path_mix: str
    shape: tuple[int, int]
    saturate: float
    sigfac: float  # noise = sigfac / sqrt(weight), from the background product
    fwhm: float  # px
    catalog: np.ndarray  # x, y of the full catalog (2, n)
    flux_max: np.ndarray  # its FLUX_MAX
    satstars: np.ndarray  # x, y of the saturated stars (2, n)


@dataclass
class Window:
    """Pixels, sources and masks of one window."""

    where: str  # tile and block, for errors
    image: np.ndarray
    background: np.ndarray
    sigma: np.ndarray
    weight: np.ndarray
    good: np.ndarray  # pixels that enter the fit
    sat: np.ndarray  # saturated pixels, not grown
    satgrown: np.ndarray  # saturated pixels that get weight 0
    catalog: np.ndarray  # x, y in the window (2, n)
    flux_max: np.ndarray
    satstars: np.ndarray  # x, y in the window (2, n)

    def isig(self, k_sigma: float = 1.0) -> np.ndarray:
        """1 / noise as crowdsource wants it, 0 on masked pixels."""
        w = np.zeros(self.image.shape, dtype="f4")
        w[self.good] = 1 / self.sigma[self.good]
        return (w / k_sigma).astype("f4")


_TILE: list[_Tile] = []  # of this worker process
_MIX: list[PsfMix] = []


def _load(tile: _Tile) -> None:
    _TILE[:], _MIX[:] = [tile], [read_mix(tile.path_mix, tile.path_tile)]


def _init_worker(tile: _Tile) -> None:
    warnings.simplefilter("ignore")
    _load(tile)


def _masks(
    image: np.ndarray,
    weight: np.ndarray,
    satmap: np.ndarray,
    sigma: np.ndarray,
    saturate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(good, saturated, saturated and grown by one pixel). Only the saturation map says
    what is saturated: SATURATE of a tile is the lowest of its inputs, and good stars
    have pixels above it."""
    box = np.ones((3, 3), bool)
    finite = np.isfinite(image)
    sat = satmap > 0
    grown = ndimage.binary_dilation(sat, box)
    # The map of the brightest stars is a ring: the pixels inside read low or negative and
    # are not marked. Close the ring. It can have gaps in the map, so pixels above
    # SATURATE count as ring here. Where a ring encloses such a hole, all its pixels are
    # masked; nowhere else does SATURATE mask anything.
    ring = grown | (finite & (image > saturate))
    holes = ndimage.binary_fill_holes(ring) & ~ring
    rings, _ = ndimage.label(ring, box)
    around = np.unique(rings[ndimage.binary_dilation(holes, box) & ring])
    core = holes | (np.isin(rings, around) & ~grown)
    grown |= core
    sat |= core
    usable = finite & np.isfinite(sigma) & (sigma < SIGMA_BAD) & (weight > 0)
    return usable & ~grown, sat, grown


def read_window(b: Block) -> Window:
    """Window of a block, in a worker."""
    tile = _TILE[0]
    where = f"{tile.path_tile}, block {b.number:04d}"
    sl = np.s_[b.y0 : b.y0 + SIZE, b.x0 : b.x0 + SIZE]
    paths = (tile.path_tile, tile.path_weight, tile.path_satmap)
    image, weight, satmap = (read_pixels(p, 0, sl).astype("f4") for p in paths)
    m, q = model_cutout(tile.path_background, image.shape, b.x0, b.y0, tile.shape)
    if not np.isfinite(m).all():
        raise PipelineValueError(f"{where}: background not finite")
    sigma = detection_arrays(image, weight, m, q, tile.sigfac)[1].astype("f4")
    if not np.isfinite(sigma[np.isfinite(image) & (weight > 0)]).all():
        raise PipelineValueError(f"{where}: noise not finite")
    good, sat, grown = _masks(image, weight, satmap, sigma, tile.saturate)
    if (sigma[good] <= 0).any():
        raise PipelineValueError(f"{where}: noise <= 0 on good pixels")

    def inside(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = xy[0] - b.x0, xy[1] - b.y0
        ok = (x > -0.499) & (x < SIZE - 0.501) & (y > -0.499) & (y < SIZE - 0.501)
        return np.array([x[ok], y[ok]]), ok

    catalog, ok = inside(tile.catalog)
    return Window(
        where=where,
        image=np.where(np.isfinite(image), image, 0).astype("f4"),
        background=m,
        sigma=sigma,
        weight=weight,
        good=good,
        sat=sat,
        satgrown=grown,
        catalog=catalog,
        flux_max=tile.flux_max[ok],
        satstars=inside(tile.satstars)[0],
    )


def window_psf(b: Block, win: Window) -> StackPSF:
    """PSF of a window; stops if it is not normalized or if the weights of the stacks do
    not add up to the weight of the tile, i.e. the stacks are not those of the tile."""
    psf = StackPSF(_MIX[0], b.x0, b.y0, SIZE, win.where)
    stamp = psf(SIZE // 2, SIZE // 2, stampsz=STAMP_BRIGHT)
    g = np.arange(STAMP_BRIGHT) - STAMP_BRIGHT // 2
    total = float(stamp[g[:, None] ** 2 + g[None, :] ** 2 <= RNORM**2].sum())
    if not abs(total - 1) < 0.05:
        raise PipelineValueError(f"{win.where}: flux of the PSF in 6 px is {total}")
    ratio = psf.total[win.good] / win.weight[win.good]
    median, off = float(np.median(ratio)), float((np.abs(ratio - 1) > 0.01).mean())
    if not (abs(median - 1) <= 0.01 and off <= WEIGHT_OFF_MAX):
        raise PipelineValueError(
            f"{win.where}: stack weights do not add up to the tile weight: median ratio "
            f"{median:.4f}, {off:.1%} of the pixels more than 1 % off"
        )
    return psf


# ----------------------------------------------------------------- noise width


def _blank_sky(win: Window, fwhm: float) -> np.ndarray:
    """Pixels away from the sources of the full catalog (2.5 FWHM + 4 px per magnitude
    above a 20 sigma peak, at most 60 px) and 60 px from saturated pixels."""
    (x, y), shape = win.catalog, win.image.shape
    ix = np.clip(np.rint(x).astype(int), 0, shape[1] - 1)
    iy = np.clip(np.rint(y).astype(int), 0, shape[0] - 1)
    snr = np.maximum(win.flux_max / win.sigma[iy, ix], 1e-6)
    r = np.minimum(2.5 * fwhm + np.maximum(0, 10 * np.log10(snr / 20)), 60)
    mask = ~win.good
    if win.sat.any():
        mask |= ndimage.distance_transform_edt(~win.sat) <= 60
    for a, b, c in zip(x, y, r):
        k = int(np.ceil(c)) + 1
        ya, yb = max(0, int(b) - k), min(shape[0], int(b) + k + 1)
        xa, xb = max(0, int(a) - k), min(shape[1], int(a) + k + 1)
        gy, gx = np.ogrid[ya:yb, xa:xb]
        mask[ya:yb, xa:xb] |= (gx - a) ** 2 + (gy - b) ** 2 <= c * c
    mask[:30] = mask[-30:] = True  # the kernel (59 px) runs off the window
    mask[:, :30] = mask[:, -30:] = True
    return ~mask


def noise_width(b: Block) -> tuple[bool, float | None]:
    """(core has good pixels, robust width of the significance image of the first pass on
    blank sky; None if there is too little of it or no width). The width is that of the half without
    stars, about the median, so that an offset of the sky does not count as noise."""
    win = read_window(b)
    if not win.good[b.core].any():
        return False, None
    psf = window_psf(b, win)
    blank = _blank_sky(win, _TILE[0].fwhm)
    if blank.sum() < MIN_BLANK:
        return True, None
    diff = win.image - win.background
    stamp = psf.detection(SIZE // 2, SIZE // 2, deriv=False, stampsz=59)
    v = cb.significance_image(
        [diff], [np.zeros_like(diff)], [win.isig()], [stamp], sz=59
    )
    v = v[0][blank]
    med = float(np.median(v))
    low = v[v < med]
    width = float(np.median(med - low) * MAD_FACTOR) if len(low) else np.nan
    return True, width if np.isfinite(width) and width > 0 else None


# ------------------------------------------------------------------------- fit


@dataclass
class _HookLog:
    """What the replaced crowdsource functions record during one fit."""

    masked_peaks: int = 0  # dropped after the first pass
    not_sharp: int = 0
    sizes: np.ndarray | None = None


@contextlib.contextmanager
def crowdsource_hooks(
    peak: np.ndarray, large: np.ndarray, blist: list | None
) -> Iterator[_HookLog]:
    """
    Replace three functions of crowdsource_base during one fit. They are put back in any
    case, but the change acts on the whole process: never use it in threads.

    Parameters
    ----------
    peak : ndarray
        Significance of every pixel of image - background; sets the stamp size.
    large : ndarray
        Pixels where a source gets the largest stamp.
    blist : list, optional
        Positions of the saturated stars as for ``fit_im``.
    """
    log_hooks = _HookLog()
    names = ("get_sizes", "peakfind", "psfvalsharpcut")
    orig = {n: getattr(cb, n) for n in names}

    def get_sizes(x, y, imbs, weight=None, blist=blist, **_):
        i, j = np.round(x).astype("i4"), np.round(y).astype("i4")
        sz = np.full(len(x), STAMP_FAINT, dtype="i4")
        sz[peak[i, j] > PEAK_BRIGHT] = STAMP_BRIGHT
        sz[large[i, j]] = STAMP_SAT
        if blist is not None and len(x):
            for xb, yb in zip(blist[0], blist[1]):
                d2 = (x - xb) ** 2 + (y - yb) ** 2
                k = np.argmin(d2)
                if d2[k] < BLIST_RADIUS**2:
                    sz[k] = STAMP_SAT
        log_hooks.sizes = sz
        return sz

    def peakfind(ims, models, isigs, dq, psfs, **kw):
        # upstream raises zero weights to 1e-15, so its own "no peaks on masked pixels
        # after the first pass" never acts. It also takes one PSF per image
        psfs = [p.detection for p in psfs]
        x, y, sigim, modim = orig["peakfind"](ims, models, isigs, dq, psfs, **kw)
        if not kw["keepsat"]:
            keep = isigs[0][x, y] > 0
            log_hooks.masked_peaks += int((~keep).sum())
            x, y = x[keep], y[keep]
        return x, y, sigim, modim

    def psfvalsharpcut(x, y, sigim, isig, psf, **kw):
        # same clipping: its test for saturated peaks needs 0 on masked pixels
        isig = np.where(isig < 1e-10, 0, isig)
        ok = orig["psfvalsharpcut"](x, y, sigim, isig, psf, **kw)
        log_hooks.not_sharp += int((~ok).sum())
        return ok

    try:
        cb.get_sizes = get_sizes
        cb.peakfind = peakfind
        cb.psfvalsharpcut = psfvalsharpcut
        yield log_hooks
    finally:
        for n, f in orig.items():
            setattr(cb, n, f)


def _fit_errors(
    x: np.ndarray, y: np.ndarray, sizes: np.ndarray, w: np.ndarray, psf: StackPSF
) -> tuple[np.ndarray, np.ndarray]:
    """(flux error from the fit stamp, share of the PSF in 19 x 19 px on good pixels) of
    sources at x, y in the axes of crowdsource."""
    pad = max(STAMP_SAT, int(sizes.max(initial=0))) // 2 + 1
    wp = np.pad(w, pad)
    dflux, support = np.full(len(x), np.inf), np.zeros(len(x))
    i, j = np.round(x).astype(int) + pad, np.round(y).astype(int) + pad
    for sz in np.unique(sizes):
        idx = np.flatnonzero(sizes == sz)
        h = sz // 2
        for part in np.array_split(idx, len(idx) // 500 + 1):
            p = np.asarray(psf(x[part], y[part], stampsz=int(sz)), dtype=float)
            ws = np.array(
                [
                    wp[a - h : a + h + 1, b - h : b + h + 1]
                    for a, b in zip(i[part], j[part])
                ]
            )
            s2 = np.sum((p * ws) ** 2, axis=(1, 2))
            dflux[part] = np.where(s2 > 0, 1 / np.sqrt(np.where(s2 > 0, s2, 1)), np.inf)
            c = slice(h - 9, h + 10)
            pc, wc = p[:, c, c], ws[:, c, c]
            support[part] = np.sum(pc * (wc > 0), axis=(1, 2)) / np.sum(pc, axis=(1, 2))
    return dflux, support


def source_shapes(
    stamps: np.ndarray, own: np.ndarray, good: np.ndarray, dy, dx, fwhm: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Size and ellipticity of sources from second moments with a Gaussian weight.

    The weight is a circular Gaussian at the position of the source, SHAPE_WEIGHT times as
    wide as the PSF of the tile. Its effect is taken out again: C^-1 = M^-1 - W^-1, with
    the moments M, the covariance W of the weight and C of the source; this is exact for a
    Gaussian.

    Parameters
    ----------
    stamps : ndarray
        Image without sky and all other sources (n, size, size).
    own : ndarray
        Flux times PSF of the source, used where a pixel is not good.
    good : ndarray
        Usable pixels.
    dy, dx : ndarray
        Position minus central pixel (px).
    fwhm : float
        FWHM of the tile (px).

    Returns
    -------
    tuple[ndarray, ndarray]
        FWHM (px) of the Gaussian with the area of the source and 1 - b/a; both NaN where
        the moments give no ellipse within SHAPE_RANGE.
    """
    grid = np.arange(stamps.shape[1]) - stamps.shape[1] // 2
    y = grid[:, None] - np.asarray(dy)[:, None, None]
    x = grid - np.asarray(dx)[:, None, None]
    w = (SHAPE_WEIGHT * fwhm * gaussian_fwhm_to_sigma) ** 2
    low, high = SHAPE_RANGE
    with np.errstate(all="ignore"):
        p = np.where(good, stamps, own) * np.exp(-0.5 * (y**2 + x**2) / w)
        total = p.sum((1, 2))
        my, mx, yy, xx, xy = (
            (p * q).sum((1, 2)) / total for q in (y, x, y * y, x * x, x * y)
        )
        yy, xx, xy = yy - my**2, xx - mx**2, xy - mx * my
        det = yy * xx - xy**2
        # inverse of C, then the squared semi-axes
        iyy, ixx, ixy = xx / det - 1 / w, yy / det - 1 / w, -xy / det
        idet = iyy * ixx - ixy**2
        mean = (iyy + ixx) / (2 * idet)
        half = np.hypot((iyy - ixx) / 2, ixy) / idet
        a2, b2 = mean + half, mean - half
        ok = (total > 0) & (det > 0) & (idet > 0) & (iyy > 0)
        ok &= (b2 > low**2) & (a2 < high**2)  # False for NaN
        size = (a2 * b2) ** 0.25 * gaussian_sigma_to_fwhm
        return np.where(ok, size, np.nan), np.where(ok, 1 - np.sqrt(b2 / a2), np.nan)


def _fitted_shapes(
    residual: np.ndarray, good: np.ndarray, x, y, flux, psf: StackPSF
) -> tuple[np.ndarray, np.ndarray]:
    """``source_shapes`` of fitted sources: the source is put back on the residual image
    of the window."""
    half = STAMP_FAINT // 2
    residual, good = np.pad(residual, half), np.pad(good, half)
    out = np.full((2, len(x)), np.nan)
    for part in np.array_split(np.arange(len(x)), len(x) // 2000 + 1):
        i, j = np.round(y[part]).astype(int), np.round(x[part]).astype(int)
        own = np.asarray(psf(y[part], x[part], stampsz=STAMP_FAINT), dtype=float)
        own *= flux[part, None, None]
        r, g = (
            np.array(
                [q[a : a + STAMP_FAINT, c : c + STAMP_FAINT] for a, c in zip(i, j)]
            ).reshape(own.shape)
            for q in (residual, good)
        )
        dy, dx = y[part] - i, x[part] - j
        out[:, part] = source_shapes(r + own, own, g, dy, dx, _TILE[0].fwhm)
    return out[0], out[1]


def _catalog(
    b: Block, win: Window, stars: np.ndarray, sizes: np.ndarray, w, psf: StackPSF
) -> Table:
    """Table of the sources of a window. x and y of crowdsource are swapped here."""
    cx, cy = stars["x"], stars["y"]
    dflux, support = _fit_errors(cx, cy, sizes, w, psf)
    ok = np.isfinite(dflux)
    flux = np.where(ok, stars["flux"].astype(float), np.nan)
    if not np.isfinite(flux[ok]).all():
        raise PipelineValueError(f"{win.where}: flux of a source not finite")
    t = Table({"X_TILE": cy + b.x0, "Y_TILE": cx + b.y0})
    t["BLOCK"] = np.full(len(t), b.number, dtype="i4")
    i = np.clip(np.rint(cx).astype(int), 0, SIZE - 1)
    j = np.clip(np.rint(cy).astype(int), 0, SIZE - 1)
    with np.errstate(invalid="ignore"):
        t["VALID"] = ok & (flux > 0) & (w[i, j] > 0) & (support >= SUPPORT_MIN)
    t["FLUX"], t["DFLUX"] = flux, dflux
    t["SNR"] = np.where(ok, flux / dflux, 0.0)
    for name, of in (("DX", "dy"), ("DY", "dx")):
        t[name] = stars[of]
    for name in ("rchi2", "fracflux", "spread_model", "dspread_model", "passno"):
        t[name.upper()] = stars[name]
    t["STAMPSZ"], t["SUPPORT"] = sizes, support
    # distance (px) to the pixel whose stack mixture was used, 0 = the source's own
    t["PSF_FALLBACK"] = psf.fallback(cx, cy).astype("f4")
    return t


@contextlib.contextmanager
def keep_output() -> Iterator[None]:
    """What crowdsource prints is thrown away, or goes with an error to the main process,
    which logs it."""
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            yield
    except Exception as e:
        e.crowdsource_output = output.getvalue()
        raise


@keep_output()
def fit_window(
    b: Block, win: Window, psf: StackPSF, k_sigma: float
) -> tuple[Table, np.ndarray, np.ndarray, dict[str, int]]:
    """(sources, model, sky, numbers for the log) of a whole window."""
    w = win.isig(k_sigma)
    dq = np.zeros(win.image.shape, dtype="u4")
    if win.sat.any():
        near = ndimage.distance_transform_edt(~win.sat) <= DEBLEND_RADIUS
        dq[near] = cb.nodeblend_maskbit
    dq |= np.uint32(cb.sharp_maskbit)
    blist = None
    if win.satstars.shape[1]:  # rows, columns, magnitudes (not used by crowdsource)
        blist = [win.satstars[1], win.satstars[0], np.zeros(win.satstars.shape[1])]
    # stars on or next to a masked saturated pixel or a good pixel above SATURATE
    box = np.ones((3, 3), bool)
    high = win.good & (win.image > _TILE[0].saturate)
    large = ndimage.binary_dilation(win.satgrown, box)
    large |= ndimage.binary_dilation(high, box)
    peak = (win.image - win.background) * w
    with crowdsource_hooks(peak, large, blist) as hooks:
        res = cb.fit_im(
            win.image.copy(),
            psf,
            weights=w.copy(),
            dq=dq,
            psfderiv=True,
            nskyx=0,
            nskyy=0,
            refit_psf=False,
            blist=blist,
            maxstars=MAX_STARS,
            maxiter=MAX_ITER,
            threshold=THRESHOLD,
            psfvalsharpcutfac=SHARP_FACTOR,
        )
    stars = res["stars"]
    if len(stars) >= MAX_STARS:  # crowdsource stops looking for more
        raise PipelineError(f"{win.where}: {MAX_STARS} sources or more")
    sizes = np.zeros(0, "i4") if hooks.sizes is None else hooks.sizes  # no peak at all
    if len(sizes) != len(stars):
        raise PipelineError(f"{win.where}: stamp sizes do not belong to the sources")
    sky = np.asarray(res["sky"][0], dtype="f4")
    model = np.asarray(res["model"][0] - res["sky"][0], dtype="f4")
    if not (np.isfinite(model).all() and np.isfinite(sky).all()):
        raise PipelineValueError(f"{win.where}: model or sky not finite")
    numbers = {
        "iterations": len(res["iter_history"]) + 1,
        "at_limit": int(len(res["iter_history"]) >= MAX_ITER),
        "not_sharp": hooks.not_sharp,
        "masked_peaks": hooks.masked_peaks,
    }
    return _catalog(b, win, stars, sizes, w, psf), model, sky, numbers


def _fit_block(
    b: Block, k_sigma: float
) -> tuple[Table, np.ndarray, np.ndarray, dict[str, int]]:
    """The fit of a window, cut to the core of its block."""
    win = read_window(b)
    psf = window_psf(b, win)
    cat, model, sky, numbers = fit_window(b, win, psf, k_sigma)
    cat = cat[b.in_core(cat["X_TILE"], cat["Y_TILE"])]
    x, y, flux = (np.asarray(cat[c], float) for c in ("X_TILE", "Y_TILE", "FLUX"))
    residual = win.image - sky - model
    shapes = _fitted_shapes(residual, win.good, x - b.x0, y - b.y0, flux, psf)
    for name, v in zip(SHAPES, shapes, strict=True):
        cat[name] = v
    return cat, model[b.core].copy(), sky[b.core].copy(), numbers


# ------------------------------------------------------------------ whole tile


def _double_rows(cat: Table, radius: float) -> np.ndarray:
    """Rows of a source that two blocks fitted, on their common edge. The rows of two
    blocks are paired one to one, the closest first, up to ``radius`` (px): two rows of
    one block are two sources. Of a pair the VALID row stays, then the one of the block
    with the lower number."""
    xy = np.column_stack([cat["X_TILE"], cat["Y_TILE"]])
    if len(xy) == 0:
        return np.zeros(0, bool)
    valid, block = np.asarray(cat["VALID"], bool), np.asarray(cat["BLOCK"])
    near = cKDTree(xy).query_pairs(radius, output_type="ndarray")
    near = near[block[near[:, 0]] != block[near[:, 1]]]
    distance = np.hypot(*(xy[near[:, 0]] - xy[near[:, 1]]).T)
    taken, pairs = set(), []  # row and the block it has a partner in
    for a, b in near[np.lexsort((near[:, 1], near[:, 0], distance))]:
        if taken.isdisjoint(ends := {(a, block[b]), (b, block[a])}):
            taken |= ends
            pairs.append((a, b))
    pairs = np.array(pairs, dtype=int).reshape(-1, 2)
    double = np.zeros(len(xy), bool)
    # best rows first, so that a row that goes does not take others with it
    rank = np.empty(len(xy), int)
    rank[np.lexsort((block, ~valid))] = np.arange(len(xy))
    pairs = np.take_along_axis(pairs, np.argsort(rank[pairs], axis=1), axis=1)
    for a, b in pairs[np.lexsort((rank[pairs[:, 1]], rank[pairs[:, 0]]))]:
        if not double[a]:
            double[b] = True
    return double


@contextlib.contextmanager
def _one_blas_thread() -> Iterator[None]:
    """One BLAS thread in every process started meanwhile (read when numpy is loaded)."""
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    before = {n: os.environ.get(n) for n in names}
    os.environ.update(dict.fromkeys(names, "1"))
    try:
        yield
    finally:
        for n, value in before.items():
            if value is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = value


class TileFit:
    """
    Fit of one tile. Use as context manager: the worker processes live inside it.

    Parameters
    ----------
    inputs : PsfInputs
        Tile, weight, saturation map and full catalog.
    path_background : str
        Detection background of the tile.
    mix : PsfMix
        Everything of the stacks (``read_mix``); the kept file is checked here.
    n_workers : int
        Number of processes. Each takes 2-5 GB, most in globular clusters.
    """

    def __init__(
        self, inputs: PsfInputs, path_background: str, mix: PsfMix, n_workers: int
    ):
        if inputs.path_satmap is None:
            raise PipelineValueError(f"{inputs.path_tile}: no saturation map given")
        check_mix(mix.path, inputs.path_tile, inputs.path_weight)
        if mix.wing_radius < STAMP_SAT / 2:
            log.warning(
                f"{mix.path}: PSF wings measured out to {mix.wing_radius:g} px, "
                f"extrapolated beyond in the stamps of bright stars"
            )
        background = read_background(path_background, parent_shape=inputs.shape)[0]
        with named_errors(inputs.path_catalog), fits.open(inputs.path_catalog) as f:
            cat = f[2].data
            xy = [np.asarray(cat[k], float) - 1 for k in ("XWIN_IMAGE", "YWIN_IMAGE")]
            flux_max = np.asarray(cat["FLUX_MAX"], "f4")
        satstars = saturated_groups(read_pixels(inputs.path_satmap))[:2]
        self.tile = _Tile(
            name=os.path.basename(inputs.path_tile).removesuffix(".fits"),
            path_tile=inputs.path_tile,
            path_weight=inputs.path_weight,
            path_satmap=inputs.path_satmap,
            path_background=path_background,
            path_mix=mix.path,
            shape=inputs.shape,
            saturate=inputs.saturate,
            sigfac=background["SIGFAC"],
            fwhm=positive_card(background, "FWHMPIX", path_background),
            catalog=np.array(xy),
            flux_max=flux_max,
            satstars=np.array(satstars),
        )
        with named_errors(inputs.path_tile):
            scale = pixel_scale(fits.getheader(inputs.path_tile, 0))
        self.match_px = MATCH_RADIUS / scale
        self.blocks = make_blocks(inputs.shape)
        self.n_workers = n_workers
        self._stack = contextlib.ExitStack()
        self._pool: ProcessPoolExecutor | None = None

    def __enter__(self) -> "TileFit":
        with contextlib.ExitStack() as stack:
            stack.enter_context(_one_blas_thread())
            self._pool = ProcessPoolExecutor(
                self.n_workers,
                get_context("spawn"),
                initializer=_init_worker,
                initargs=(self.tile,),
            )
            stack.callback(self._pool.shutdown, cancel_futures=True)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *args) -> None:
        self._stack.__exit__(*args)
        self._pool = None

    def run(
        self, func: Callable, jobs: dict[int, tuple], what: str
    ) -> Iterator[tuple[int, Any]]:
        """Yields (block number, func(*job)) in the order the jobs finish. All jobs run to
        the end, then an error names those that failed."""
        failed, start = {}, time.monotonic()
        try:
            futures = {self._pool.submit(func, *job): n for n, job in jobs.items()}
            for f in as_completed(futures):
                n = futures.pop(f)
                try:
                    result = f.result()
                except BrokenProcessPool:
                    raise
                except Exception as e:  # noqa: BLE001  collected and raised below
                    failed[n] = f"{type(e).__name__}: {e}"
                    text = "".join(traceback.format_exception(e))
                    log.error(f"{what}, block {n:04d}:\n{text}")
                    output = getattr(e, "crowdsource_output", "")
                    log.debug(f"{what}, block {n:04d}, crowdsource:\n{output}")
                    continue
                yield n, result
        except BrokenProcessPool as e:
            raise PipelineError(
                f"{self.tile.name}, {what}: a worker process died (memory?)"
            ) from e
        if failed:
            names = ", ".join(f"{n:04d}" for n in sorted(failed))
            raise PipelineError(
                f"{self.tile.name}, {what}: {len(failed)} blocks failed: {names}; first: "
                f"{failed[min(failed)]}"
            )
        log.info(f"{what}: {len(jobs)} blocks in {time.monotonic() - start:.0f} s")

    def noise(self) -> tuple[float, list[Block]]:
        """(K_SIGMA, blocks with good pixels in the core)."""
        jobs = {b.number: (b,) for b in self.blocks}
        res = dict(self.run(noise_width, jobs, "PSF noise width"))
        widths = [k for _, k in res.values() if k is not None]
        if len(widths) < len(self.blocks) / 2:
            raise PipelineValueError(
                f"{self.tile.name}: noise width measured in only {len(widths)} of "
                f"{len(self.blocks)} blocks"
            )
        k_sigma = float(np.median(widths))
        low, high = np.percentile(widths, [5, 95])
        log.info(
            f"PSF noise scale {k_sigma:.4f}, 5-95 %: {low:.3f} to {high:.3f} in "
            f"{len(widths)} blocks"
        )
        return k_sigma, [b for b in self.blocks if res[b.number][0]]

    def fit(self, k_sigma: float, blocks: list[Block], path_images: str) -> Table:
        """
        Fit the blocks and put them together.

        Parameters
        ----------
        k_sigma : float
            Noise scale, see ``noise``.
        blocks : list[Block]
            Blocks with good pixels.
        path_images : str
            Output: model (primary HDU) and sky (extension SKY) of the tile.

        Returns
        -------
        Table
            All sources in the order of the blocks. A source that two blocks fitted on
            their common edge has one row.
        """
        by_number = {b.number: b for b in blocks}
        model, sky = (np.zeros(self.tile.shape, dtype="f4") for _ in range(2))
        cats, numbers = {}, {}
        jobs = {n: (b, k_sigma) for n, b in by_number.items()}
        for n, res in self.run(_fit_block, jobs, "PSF fit"):
            sl = by_number[n].on_tile
            cats[n], model[sl], sky[sl], numbers[n] = res
        if sorted(cats) != sorted(by_number):
            raise PipelineError(f"{self.tile.name}: not every block came back once")
        cat = vstack([cats[n] for n in sorted(cats)], metadata_conflicts="silent")
        double = _double_rows(cat, self.match_px)
        cat = cat[~double]
        with named_errors(self.tile.path_tile), warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(fits.getheader(self.tile.path_tile, 0))
        cat["RA"], cat["DEC"] = wcs.all_pix2world(cat["X_TILE"], cat["Y_TILE"], 0)
        self._check(cat)
        hdus = [fits.PrimaryHDU(model), fits.ImageHDU(sky, name="SKY")]
        with replacing(path_images) as tmp:
            fits.HDUList(hdus).writeto(tmp)
        valid = np.asarray(cat["VALID"])
        away = np.asarray(cat["PSF_FALLBACK"])[valid]
        total = {k: sum(q[k] for q in numbers.values()) for k in numbers[min(numbers)]}
        most = max(q["iterations"] for q in numbers.values())
        log.info(
            f"PSF fit of {self.tile.name}: {len(cat)} sources, {valid.sum()} valid, "
            f"{len(blocks)} of {len(self.blocks)} blocks, {double.sum()} double rows at "
            f"their edges removed, at most {most} iterations, {total['at_limit']} "
            f"blocks at the limit, "
            f"{total['not_sharp']} peaks not sharp, {total['masked_peaks']} on masked "
            f"pixels; {(away > 0).sum()} valid sources with the PSF of another pixel, up "
            f"to {away.max(initial=0):.1f} px away"
        )
        return cat

    def _check(self, cat: Table) -> None:
        """A VALID source has a usable error, shift and position."""
        valid = np.asarray(cat["VALID"])
        for c in ("DFLUX", "DX", "DY", "RA", "DEC"):
            bad = valid & ~np.isfinite(np.asarray(cat[c], float))
            if c == "DFLUX":
                bad |= valid & ~(np.asarray(cat[c]) > 0)
            if bad.any():
                raise PipelineValueError(
                    f"{self.tile.path_tile}: {bad.sum()} valid sources with a bad {c}"
                )

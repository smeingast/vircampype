"""Fit of a whole tile with crowdsource (PSF photometry, 4.0).

The tile is fitted in windows of 1424 x 1424 px. The core of a window is one cell of a
1024 px grid, the margin around it 200 px, half the largest stamp of the PSF; at the edge
of the tile the window is moved inwards. Only sources, model and sky of the core are kept.

Two passes over the blocks: the noise width of every block, whose median over the tile is
the factor K_SIGMA between the noise of the detection images (``tools/detection.py``) and
the one that makes the significance image of crowdsource have width 1 on blank sky; then
the fits. Both run in one pool of processes. K_SIGMA sets the threshold of the detection.
The errors are for the noise that is left after the fit, measured in every block.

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
from vircampype.fits.tables.sextractor import _sample_statistics_grid
from vircampype.pipeline.errors import PipelineError, PipelineValueError
from vircampype.tools.detection import detection_arrays, model_cutout, read_background
from vircampype.tools.psfinputs import (
    PsfInputs,
    catalog_positions,
    named_errors,
    pixel_scale,
    positive_card,
    read_pixels,
    replacing,
    same_grid,
)
from vircampype.tools.psfmix import (
    STAMP_MAX,
    TAPER,
    PsfMix,
    StackPSF,
    check_mix,
    read_mix,
)
from vircampype.tools.psfwing import RNORM, saturated_records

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
MARGIN = STAMP_MAX // 2 + 1  # px; every star whose model reaches the core is fitted
SIZE = CORE + 2 * MARGIN  # window (px)

THRESHOLD = 5.0  # detection, sigma
# Estimate of the peak memory of a process: a base, a term per source and one per pixel of
# the stamps. Not below any measured peak: windows with 1,000 to 45,200 sources with small
# stamps took 1.0 GB + 0.13 MB per source, up to 0.5 GB more; 2,600 sources and 18 stamps
# of 399 px 2.3 GB; 32,000 and 146 7.0 GB; 919 stamps of 399 px 11.0 GB
BYTES_BASE, BYTES_SOURCE, BYTES_PIXEL = 1.8e9, 0.11e6, 68
MAX_BYTES = 13e9
MAX_ITER = 10  # passes of crowdsource, one more for the final numbers
SHARP_FACTOR = 0.35  # psfvalsharpcutfac of fit_im, applied to all pixels
STAMP_FAINT, STAMP_BRIGHT, STAMP_SAT = 19, 59, STAMP_MAX  # px
SAT_MOVE = 3.0  # px, a saturated star stays this close to the center of its pixels
PEAK_BRIGHT = 100.0  # significance of the peak pixel above which a star is bright
DEBLEND_RADIUS = 12.0  # px around the masks of saturated stars, peaks are not split
SKY_RADIUS = 60  # px around them that are no blank sky; the larger of the two zones
STAMP_PIXELS = 1_000_000  # of the stamps whose errors are computed together
DET_MIN = 1e-6  # of the position matrix over the product of its diagonal: else singular
SUPPORT_MIN = 0.8  # share of the PSF on usable pixels of a VALID source
SHAPES = ("FWHM", "ELLIPTICITY")  # px, 1 - b/a; see source_shapes
SHAPE_WEIGHT = 1.5  # sigma of the weight of the moments / sigma of the tile PSF
SHAPE_RANGE = 0.3, 30.0  # px, sigmas of a source that its stamp can measure
SIGMA_BAD = 1e29  # noise of pixels without data is above this
WEIGHT_OFF_MAX = 0.1  # share of pixels with stack and tile weight more than 1 % apart
MATCH_RADIUS = 0.3  # arcsec; two rows closer than this are the same source
MIN_BLANK = 5000  # blank pixels needed to measure a noise width
NOISE_RADIUS = 1.5  # FWHM around a source where its fit takes noise out of the residual
MAD_FACTOR = 1.0 / 0.6744897501960817  # MAD of a normal distribution to its sigma


@dataclass(frozen=True)
class Block:
    """Window (x0, y0) and core [cx0, cx1) x [cy0, cy1) in tile pixels."""

    number: int  # 100 * row + column, see make_blocks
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
        raise PipelineValueError(f"{nx} x {ny} px, needs {SIZE} px or more in x and y")
    out, columns = [], range(0, nx, CORE)
    step = max(100, len(columns))  # keeps the numbers unique on wide tiles
    for r, cy in enumerate(range(0, ny, CORE)):
        for c, cx in enumerate(columns):
            x0 = min(max(0, cx - MARGIN), nx - SIZE)
            y0 = min(max(0, cy - MARGIN), ny - SIZE)
            ends = min(cx + CORE, nx), min(cy + CORE, ny)
            out.append(Block(step * r + c, x0, y0, cx, ends[0], cy, ends[1]))
    return out


# ------------------------------------------------------------------ one window


@dataclass(frozen=True)
class _Tile:
    """What every worker needs to know about the tile."""

    name: str
    path_tile: str
    path_weight: str
    path_background: str
    path_mix: str
    shape: tuple[int, int]
    sigfac: float  # noise = sigfac / sqrt(weight), from the background product
    fwhm: float  # px
    catalog: np.ndarray  # x, y of the full catalog (2, n)
    flux_max: np.ndarray  # its FLUX_MAX
    records: np.ndarray  # x, y of the saturated stars (2, n), see saturated_records
    pixels: np.ndarray  # row, column of all their pixels (2, n)


@dataclass
class Window:
    """Pixels, sources and masks of one window."""

    where: str  # tile and block, for errors
    image: np.ndarray
    background: np.ndarray
    sigma: np.ndarray
    weight: np.ndarray
    good: np.ndarray  # pixels that enter the fit
    to_sat: np.ndarray  # px to the masks of saturated stars, see _to_saturated
    catalog: np.ndarray  # x, y in the window (2, n)
    flux_max: np.ndarray
    satstars: np.ndarray  # numbers of the saturated stars with their center here
    start: np.ndarray  # x, y of these in the window (2, n)

    @property
    def sat(self) -> np.ndarray:
        """Pixels of saturated stars."""
        return self.to_sat == 0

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


def _to_saturated(b: Block, pixels: np.ndarray) -> np.ndarray:
    """Distance (px) of the pixels of a window to the masks of the saturated stars, 0 on
    them. A mask is the pixels of a star (row, column on the tile), grown by one pixel.
    Right up to SKY_RADIUS, also next to a star outside the window."""
    edge = SKY_RADIUS + 1
    size = SIZE + 2 * edge
    rows, columns = pixels - np.array([[b.y0 - edge], [b.x0 - edge]])
    here = (rows >= 0) & (rows < size) & (columns >= 0) & (columns < size)
    if not here.any():
        return np.full((SIZE, SIZE), np.inf, "f4")
    free = np.ones((size, size), bool)
    free[rows[here], columns[here]] = False
    free = ndimage.binary_erosion(free, np.ones((3, 3)), border_value=1)
    away = ndimage.distance_transform_edt(free)
    return away[edge:-edge, edge:-edge].astype("f4")


def read_window(b: Block) -> Window:
    """Window of a block, in a worker."""
    tile = _TILE[0]
    where = f"{tile.path_tile}, block {b.number:04d}"
    sl = np.s_[b.y0 : b.y0 + SIZE, b.x0 : b.x0 + SIZE]
    paths = (tile.path_tile, tile.path_weight)
    image, weight = (read_pixels(p, 0, sl).astype("f4") for p in paths)
    m, q = model_cutout(tile.path_background, image.shape, b.x0, b.y0, tile.shape)
    if not np.isfinite(m).all():
        raise PipelineValueError(f"{where}: background not finite")
    sigma = detection_arrays(image, weight, m, q, tile.sigfac)[1].astype("f4")
    if not np.isfinite(sigma[np.isfinite(image) & (weight > 0)]).all():
        raise PipelineValueError(f"{where}: noise not finite")
    to_sat = _to_saturated(b, tile.pixels)
    good = np.isfinite(image) & np.isfinite(sigma) & (sigma < SIGMA_BAD)
    good &= (weight > 0) & (to_sat > 0)
    if (sigma[good] <= 0).any():
        raise PipelineValueError(f"{where}: noise <= 0 on good pixels")

    def inside(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = xy[0] - b.x0, xy[1] - b.y0
        ok = (x > -0.499) & (x < SIZE - 0.501) & (y > -0.499) & (y < SIZE - 0.501)
        return np.array([x[ok], y[ok]]), ok

    catalog, ok = inside(tile.catalog)
    start, on = inside(tile.records)
    return Window(
        where=where,
        image=np.where(np.isfinite(image), image, 0).astype("f4"),
        background=m,
        sigma=sigma,
        weight=weight,
        good=good,
        to_sat=to_sat,
        catalog=catalog,
        flux_max=tile.flux_max[ok],
        satstars=np.flatnonzero(on),
        start=start,
    )


def window_psf(b: Block, win: Window) -> StackPSF:
    """PSF of a window; stops if it is not normalized or if the weights of the stacks do
    not add up to the weight of the tile, i.e. the stacks are not those of the tile."""
    psf = StackPSF(_MIX[0], b.x0, b.y0, SIZE, win.where)
    center = psf.nearest[:, SIZE // 2, SIZE // 2]  # or the nearest pixel with a stack
    stamp = psf(*center, stampsz=STAMP_BRIGHT)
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
    above a 20 sigma peak, at most 60 px) and from saturated stars."""
    (x, y), shape = win.catalog, win.image.shape
    ix = np.clip(np.rint(x).astype(int), 0, shape[1] - 1)
    iy = np.clip(np.rint(y).astype(int), 0, shape[0] - 1)
    snr = np.maximum(win.flux_max / win.sigma[iy, ix], 1e-6)
    r = np.minimum(2.5 * fwhm + np.maximum(0, 10 * np.log10(snr / 20)), 60)
    mask = ~win.good | (win.to_sat <= SKY_RADIUS)
    for a, b, c in zip(x, y, r):
        k = int(np.ceil(c)) + 1
        ya, yb = max(0, int(b) - k), min(shape[0], int(b) + k + 1)
        xa, xb = max(0, int(a) - k), min(shape[1], int(a) + k + 1)
        gy, gx = np.ogrid[ya:yb, xa:xb]
        mask[ya:yb, xa:xb] |= (gx - a) ** 2 + (gy - b) ** 2 <= c * c
    return _inside(~mask)


def _inside(blank: np.ndarray) -> np.ndarray:
    """Without the edge, where the kernel (59 px) of the significance runs off the window."""
    out = np.zeros_like(blank)
    out[30:-30, 30:-30] = blank[30:-30, 30:-30]
    return out


def _significance(image: np.ndarray, w: np.ndarray, psf: StackPSF) -> np.ndarray:
    """Flux over its error of a star at every pixel, for the PSF of the window."""
    stamp = psf.detection(SIZE // 2, SIZE // 2, deriv=False, stampsz=59)
    return cb.significance_image([image], [np.zeros_like(image)], [w], [stamp], sz=59)[
        0
    ]


def _lower_width(v: np.ndarray) -> float | None:
    """Robust width of the half below the median, which stars do not reach: an offset of
    the sky does not count as noise. None from fewer than MIN_BLANK values or without a
    width."""
    if len(v) < MIN_BLANK:
        return None
    med = float(np.median(v))
    low = v[v < med]
    width = float(np.median(med - low) * MAD_FACTOR) if len(low) else np.nan
    return width if np.isfinite(width) and width > 0 else None


def noise_width(b: Block) -> tuple[bool, float | None]:
    """(core has good pixels, ``_lower_width`` of the significance image of the first pass
    on blank sky)."""
    win = read_window(b)
    if not win.good[b.core].any():
        return False, None
    psf = window_psf(b, win)
    blank = _blank_sky(win, _TILE[0].fwhm)
    if blank.sum() < MIN_BLANK:
        return True, None
    diff = win.image - win.background
    return True, _lower_width(_significance(diff, win.isig(), psf)[blank])


def _residual_width(
    win: Window,
    residual: np.ndarray,
    w: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    psf: StackPSF,
    core: tuple[slice, slice],
) -> float | None:
    """``_lower_width`` of the significance image of the residual of the fit in the core
    of the window, away from all fitted sources (x, y in the window) and from saturated
    stars: the noise of the block in units of the one the fit was made with."""
    blank = np.zeros(win.image.shape, bool)
    blank[core] = _inside(win.good & (win.to_sat > SKY_RADIUS))[core]
    if len(x):
        sources = np.ones(win.image.shape, bool)
        i, j = (np.clip(np.rint(q).astype(int), 0, SIZE - 1) for q in (y, x))
        sources[i, j] = False
        blank &= ndimage.distance_transform_edt(sources) > NOISE_RADIUS * _TILE[0].fwhm
    if blank.sum() < MIN_BLANK:
        return None
    return _lower_width(_significance(residual, w, psf)[blank])


# ------------------------------------------------------------------------- fit


@contextlib.contextmanager
def stamp_sizes(peak: np.ndarray) -> Iterator[list[np.ndarray]]:
    """
    Replace ``get_sizes`` of crowdsource_base during one fit; yields a list that holds the
    sizes of the last call. crowdsource calls it before it allocates stamps and matrix, so
    a window that needs too much memory for them stops here. The function is put back in
    any case, but the change acts on the whole process: never use it in threads.

    Parameters
    ----------
    peak : ndarray
        Significance of every pixel of image - background; sets the stamp size.
    """
    last: list[np.ndarray] = []
    orig = cb.get_sizes

    def get_sizes(x, y, imbs, listed: np.ndarray, **_):
        i, j = np.round(x).astype("i4"), np.round(y).astype("i4")
        sz = np.full(len(x), STAMP_FAINT, dtype="i4")
        sz[peak[i, j] > PEAK_BRIGHT] = STAMP_BRIGHT
        sz[listed] = STAMP_SAT
        need = BYTES_BASE + BYTES_SOURCE * len(sz)
        need += BYTES_PIXEL * float((sz.astype("i8") ** 2).sum())
        if need > MAX_BYTES:
            raise PipelineError(
                f"{len(sz)} sources, {listed.sum()} of them saturated stars with stamps of "
                f"{STAMP_SAT} px, need about {need / 1e9:.1f} GB, more than "
                f"{MAX_BYTES / 1e9:g}"
            )
        last[:] = [sz]
        return sz

    try:
        cb.get_sizes = get_sizes
        yield last
    finally:
        cb.get_sizes = orig


def _fit_errors(
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    sizes: np.ndarray,
    w: np.ndarray,
    psf: StackPSF,
) -> dict[str, np.ndarray]:
    """
    Errors of sources from the pixels of their fit stamps, for the noise 1 / w.

    The position errors are those of a fit of flux and position together: the inverse of
    H = sum w^2 g g^T, with the derivatives g of flux x PSF by flux, x and y. They are
    infinite where the pixels do not fix the position.

    Parameters
    ----------
    x, y : ndarray
        Positions in the window, in the axes of crowdsource.
    flux : ndarray
        Fluxes.
    sizes : ndarray
        Sizes of the stamps (px).
    w : ndarray
        1 / noise of the window, 0 on masked pixels.
    psf : StackPSF
        PSF of the window.

    Returns
    -------
    dict[str, ndarray]
        ``dflux`` (at a fixed position; a free one adds less than 1 % for a star on good
        pixels, more beside masked ones), ``dx``, ``dy``
        (px), ``corr`` (correlation of the errors in x and y) and ``support``, the share
        of the PSF in 19 x 19 px on good pixels.
    """
    pad = max(STAMP_SAT, int(sizes.max(initial=0))) // 2 + 1
    wp = np.pad(w, pad)
    out = {k: np.full(len(x), np.inf) for k in ("dflux", "dx", "dy")}
    out |= {k: np.zeros(len(x)) for k in ("corr", "support")}
    i, j = np.round(x).astype(int) + pad, np.round(y).astype(int) + pad
    for sz in np.unique(sizes):
        idx = np.flatnonzero(sizes == sz)
        h = sz // 2
        most = max(1, min(500, STAMP_PIXELS // int(sz) ** 2))  # sources at once
        for part in np.array_split(idx, -(-len(idx) // most)):
            ws = np.array(
                [
                    wp[a - h : a + h + 1, b - h : b + h + 1]
                    for a, b in zip(i[part], j[part])
                ]
            )
            g = np.array(psf(x[part], y[part], stampsz=int(sz), deriv=True))
            c = slice(h - 9, h + 10)
            p, good = g[0][:, c, c].astype(float), ws[:, c, c] > 0
            out["support"][part] = (p * good).sum((1, 2)) / p.sum((1, 2))
            # H for flux 1: with flux f the rows and columns of x and y are times f
            g = (g * ws).reshape(3, len(part), -1).astype(float)
            hff, hfx, hfy, hxx, hyy, hxy = (
                np.einsum("np,np->n", g[a], g[b])
                for a, b in ((0, 0), (0, 1), (0, 2), (1, 1), (2, 2), (1, 2))
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                # Schur complement: the errors of x and y with the flux left free
                hxx, hyy = hxx - hfx**2 / hff, hyy - hfy**2 / hff
                hxy = hxy - hfx * hfy / hff
                det = hxx * hyy - hxy**2
                ok = (hff > 0) & (hxx > 0) & (det > DET_MIN * hxx * hyy)
                ok &= np.isfinite(flux[part]) & (flux[part] != 0)
                f2 = det * flux[part] ** 2
                new = {
                    "dflux": np.where(hff > 0, 1 / np.sqrt(hff), np.inf),
                    "dx": np.where(ok, np.sqrt(hyy / f2), np.inf),
                    "dy": np.where(ok, np.sqrt(hxx / f2), np.inf),
                    "corr": np.where(ok, -hxy / np.sqrt(hxx * hyy), 0),
                }
            for k, v in new.items():
                out[k][part] = v
    return out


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
    errors = _fit_errors(cx, cy, stars["flux"].astype(float), sizes, w, psf)
    dflux, support = errors["dflux"], errors["support"]
    ok = np.isfinite(dflux)
    flux = np.where(ok, stars["flux"].astype(float), np.nan)
    if not np.isfinite(flux[ok]).all():
        raise PipelineValueError(f"{win.where}: flux of a source not finite")
    t = Table({"X_TILE": cy + b.x0, "Y_TILE": cx + b.y0})
    t["BLOCK"] = np.full(len(t), b.number, dtype="i4")
    # number of the saturated star, -1 for all other sources
    t["SATSTAR"] = np.append(win.satstars, -1)[stars["listed"]].astype("i4")
    i = np.clip(np.rint(cx).astype(int), 0, SIZE - 1)
    j = np.clip(np.rint(cy).astype(int), 0, SIZE - 1)
    with np.errstate(invalid="ignore"):
        t["VALID"] = ok & (flux > 0) & (w[i, j] > 0) & (support >= SUPPORT_MIN)
        t["VALID"] &= t["SATSTAR"] < 0
    t["FLUX"], t["DFLUX"] = flux, dflux
    t["SNR"] = np.where(ok, flux / dflux, 0.0)
    t["DX"], t["DY"], t["XYCORR"] = errors["dy"], errors["dx"], errors["corr"]
    for name in ("rchi2", "fracflux", "spread_model", "dspread_model"):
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
    dq[win.to_sat <= DEBLEND_RADIUS] = cb.nodeblend_maskbit
    dq |= np.uint32(cb.sharp_maskbit)
    blist = None
    if len(win.satstars):  # rows, columns
        blist = [win.start[1], win.start[0]]
    peak = (win.image - win.background) * w
    with stamp_sizes(peak) as last:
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
            maxstars=np.inf,  # see stamp_sizes
            maxmove=SAT_MOVE,
            maxiter=MAX_ITER,
            threshold=THRESHOLD,
            psfvalsharpcutfac=SHARP_FACTOR,
        )
    stars, sizes = res["stars"], last[0]
    if len(sizes) != len(stars):
        raise PipelineError(f"{win.where}: stamp sizes do not belong to the sources")
    sky = np.asarray(res["sky"][0], dtype="f4")
    model = np.asarray(res["model"][0] - res["sky"][0], dtype="f4")
    if not (np.isfinite(model).all() and np.isfinite(sky).all()):
        raise PipelineValueError(f"{win.where}: model or sky not finite")
    numbers = {
        "iterations": res["passes"],
        "at_limit": int(not res["iter_history"][-1]["converged"]),
    }
    return _catalog(b, win, stars, sizes, w, psf), model, sky, numbers


def _fit_block(
    b: Block, k_sigma: float
) -> tuple[Table, np.ndarray, np.ndarray, dict[str, Any]]:
    """The fit of a window, cut to the core of its block. A saturated star belongs to the
    block of the center of its pixels, wherever the fit puts it: the fits of two blocks
    can move it across their common edge."""
    win = read_window(b)
    psf = window_psf(b, win)
    cat, model, sky, numbers = fit_window(b, win, psf, k_sigma)
    residual = win.image - sky - model
    xy, star = np.array([cat["X_TILE"], cat["Y_TILE"]]), np.asarray(cat["SATSTAR"])
    numbers["noise"] = _residual_width(
        win, residual, win.isig(k_sigma), xy[0] - b.x0, xy[1] - b.y0, psf, b.core
    )
    xy[:, star >= 0] = _TILE[0].records[:, star[star >= 0]]
    cat = cat[b.in_core(*xy)]
    x, y, flux = (np.asarray(cat[c], float) for c in ("X_TILE", "Y_TILE", "FLUX"))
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


def _epochs(path_tile: str, ra, dec) -> tuple[np.ndarray, np.ndarray]:
    """MJD and EXPTIME from the statistics images of the tile; NaN and 0 without any."""
    base, images = path_tile.removesuffix(".fits"), []
    for kind in ("mjd.eff", "exptime", "nimg"):
        path = f"{base}.{kind}.fits"
        with named_errors(path):
            images.append(fits.getdata(path, header=True))
        same_grid(images[0][1], images[-1][1], path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        x, y = WCS(images[0][1]).all_world2pix(ra, dec, 0)
    mjd, exptime = _sample_statistics_grid(x, y, *(data for data, _ in images))[:2]
    return mjd, exptime.astype("f4")


def _noise_at(
    blocks: list[Block], noise: dict[int, float | None], x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Noise at positions of the tile, linear between the centers of the blocks (constant
    beyond the outermost), so that the errors have no steps at the edges of the blocks.

    Parameters
    ----------
    blocks : list[Block]
        All blocks of the tile.
    noise : dict[int, float | None]
        Noise of the fitted blocks by number, see ``_residual_width``. A block without a
        value takes that of the nearest block with one; 1 if no block has one.
    x, y : ndarray
        Positions (px).
    """
    rows, columns = (
        sorted({getattr(b, k) for b in blocks}) for k in ("cy0", "cx0")
    )  # starts of the cores
    grid = np.full((len(rows), len(columns)), np.nan)
    cy, cx = np.empty(len(rows)), np.empty(len(columns))
    for b in blocks:
        i, j = rows.index(b.cy0), columns.index(b.cx0)
        grid[i, j] = np.nan if noise.get(b.number) is None else noise[b.number]
        cy[i], cx[j] = (b.cy0 + b.cy1 - 1) / 2, (b.cx0 + b.cx1 - 1) / 2
    if (missing := np.isnan(grid)).all():
        grid[:] = 1.0
    else:
        nearest = ndimage.distance_transform_edt(
            missing, return_distances=False, return_indices=True
        )
        grid = grid[tuple(nearest)]
    at = [np.interp(q, c, np.arange(len(c))) for q, c in ((y, cy), (x, cx))]
    return ndimage.map_coordinates(grid, at, order=1, mode="nearest")


class TileFit:
    """
    Fit of one tile. Use as context manager: the worker processes live inside it. An
    error that leaves it stops them at once.

    Parameters
    ----------
    inputs : PsfInputs
        Tile, weight, saturation map and full catalog.
    path_background : str
        Detection background of the tile.
    mix : PsfMix
        Everything of the stacks (``read_mix``); the kept file is checked here.
    n_workers : int
        Number of processes. Each takes 1 to 1.8 GB + 0.13 MB per source of a window,
        and about 11 MB more per saturated star.
    """

    def __init__(
        self,
        inputs: PsfInputs,
        path_background: str,
        mix: PsfMix,
        n_workers: int,
    ):
        check_mix(mix.path, inputs.path_tile, inputs.path_weight)
        if (last := mix.tile_law.r[-1]) < TAPER[1]:
            log.warning(
                f"{mix.path}: PSF wings measured out to {last:.0f} px, extrapolated to "
                f"{TAPER[1]:g} px in the stamps of saturated stars"
            )
        background = read_background(path_background, parent_shape=inputs.shape)[0]
        with named_errors(inputs.path_catalog), fits.open(inputs.path_catalog) as f:
            cat = f[2].data
            xy = catalog_positions(cat)
            flux_max = np.asarray(cat["FLUX_MAX"], "f4")
        _epochs(inputs.path_tile, [], [])  # read after the fit: stop here if not usable
        with named_errors(inputs.path_tile):
            scale = pixel_scale(fits.getheader(inputs.path_tile, 0))
            self.blocks = make_blocks(inputs.shape)
        maps = (read_pixels(p) for p in (inputs.path_satmap, inputs.path_tile))
        records, pixels = saturated_records(*maps, inputs.saturate)
        self.tile = _Tile(
            name=os.path.basename(inputs.path_tile).removesuffix(".fits"),
            path_tile=inputs.path_tile,
            path_weight=inputs.path_weight,
            path_background=path_background,
            path_mix=mix.path,
            shape=inputs.shape,
            sigfac=background["SIGFAC"],
            fwhm=positive_card(background, "FWHMPIX", path_background),
            catalog=xy,
            flux_max=flux_max,
            records=np.array([records["x"], records["y"]]),
            pixels=pixels[:2],
        )
        self.match_px = MATCH_RADIUS / scale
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

    def __exit__(self, kind, *args) -> None:
        try:
            if kind is not None:
                self._kill_workers()
        except Exception:  # the error of the fit is the one to report
            log.exception("The processes of the PSF fit could not be stopped")
        finally:
            try:
                self._stack.__exit__(kind, *args)
            finally:
                self._pool = None

    def _kill_workers(self) -> None:
        """Stop the processes at once: the blocks they still fit take minutes. They write
        no files. The executor itself can do this only since Python 3.14.

        Not covered: a process killed from outside while it sends its result (the pool
        waits for the rest), and Ctrl-C while the pool starts its processes (one can be
        left)."""
        for p in list(self._pool._processes.values()):
            p.kill()
        # the last writer: a result that was cut off ends here, else the pool waits for
        # the rest of it forever
        self._pool._result_queue._writer.close()

    def run(
        self, func: Callable, jobs: dict[int, tuple], what: str
    ) -> Iterator[tuple[int, Any]]:
        """Yields (block number, func(*job)) in the order the jobs finish. The first job that
        fails stops the run, the error names its block."""
        start, futures = time.monotonic(), {}
        try:
            for n, job in jobs.items():
                futures[self._pool.submit(func, *job)] = n
            for f in as_completed(futures):
                n = futures.pop(f)
                try:
                    result = f.result()
                except BrokenProcessPool:
                    raise
                except Exception as e:
                    text = "".join(traceback.format_exception(e))
                    log.error(f"{what}, block {n:04d}:\n{text}")
                    output = getattr(e, "crowdsource_output", "")
                    log.debug(f"{what}, block {n:04d}, crowdsource:\n{output}")
                    raise PipelineError(
                        f"{self.tile.name}, {what}: block {n:04d} failed: "
                        f"{type(e).__name__}: {e}"
                    ) from e
                yield n, result
        except BrokenProcessPool as e:
            raise PipelineError(
                f"{self.tile.name}, {what}: a worker process died (memory?)"
            ) from e
        finally:
            for f in futures:
                f.cancel()
        log.info(f"{what}: {len(jobs)} blocks in {time.monotonic() - start:.0f} s")

    def noise(self) -> tuple[float, list[Block]]:
        """(K_SIGMA, blocks with good pixels in the core)."""
        jobs = {b.number: (b,) for b in self.blocks}
        res = dict(self.run(noise_width, jobs, "PSF noise width"))
        blocks = [b for b in self.blocks if res[b.number][0]]
        widths = [k for _, k in res.values() if k is not None]
        if not widths or len(widths) < len(blocks) / 2:
            raise PipelineValueError(
                f"{self.tile.name}: noise width measured in only {len(widths)} of "
                f"{len(blocks)} blocks with data"
            )
        k_sigma = float(np.median(widths))
        low, high = np.percentile(widths, [5, 95])
        log.info(
            f"PSF noise scale {k_sigma:.4f}, 5-95 %: {low:.3f} to {high:.3f} in "
            f"{len(widths)} blocks"
        )
        return k_sigma, blocks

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
            their common edge has one row. VALID needs also MJD and EXPTIME, i.e.
            coverage by the statistics images of the tile.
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
        self._scale_errors(cat, {n: q["noise"] for n, q in numbers.items()})
        with named_errors(self.tile.path_tile), warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(fits.getheader(self.tile.path_tile, 0))
        cat["RA"], cat["DEC"] = wcs.all_pix2world(cat["X_TILE"], cat["Y_TILE"], 0)
        cat["MJD"], cat["EXPTIME"] = _epochs(self.tile.path_tile, cat["RA"], cat["DEC"])
        covered = np.ones(len(cat), bool)
        for c in ("MJD", "EXPTIME"):
            covered &= np.isfinite(cat[c]) & (cat[c] > 0)
        cat["VALID"] &= covered
        # a saturated star has only the row of its own block
        double, star = np.zeros(len(cat), bool), np.asarray(cat["SATSTAR"])
        double[star < 0] = _double_rows(cat[star < 0], self.match_px)
        lost = np.setdiff1d(np.arange(self.tile.records.shape[1]), star)
        cat = cat[~double]
        self._check(cat)
        hdus = [fits.PrimaryHDU(model), fits.ImageHDU(sky, name="SKY")]
        with replacing(path_images) as tmp:
            fits.HDUList(hdus).writeto(tmp)
        valid = np.asarray(cat["VALID"])
        away = np.asarray(cat["PSF_FALLBACK"])[valid]
        at_limit = sum(q["at_limit"] for q in numbers.values())
        most = max(q["iterations"] for q in numbers.values())
        log.info(
            f"PSF fit of {self.tile.name}: {len(cat)} sources, {valid.sum()} valid, "
            f"{len(blocks)} of {len(self.blocks)} blocks, {double.sum()} double rows at "
            f"their edges removed, {(~covered[~double]).sum()} rows without coverage, "
            f"at most {most} iterations, {at_limit} "
            f"blocks at the limit; {(away > 0).sum()} valid sources with the PSF of "
            f"another pixel, up to {away.max(initial=0):.1f} px away"
        )
        where = ", ".join(
            f"({x:.0f}, {y:.0f})" for x, y in self.tile.records[:, lost[:20]].T
        )
        where += ", ..." if len(lost) > 20 else ""
        log.info(
            f"{(star >= 0).sum()} saturated stars; {len(lost)} without a row, because their "
            f"flux is not positive, the fit puts them on a brighter one or their block has "
            f"no good pixels: {where or 'none'}"
        )
        return cat

    def _scale_errors(self, cat: Table, noise: dict[int, float | None]) -> None:
        """All errors are for the noise that the fit leaves, block by block; the fit and
        the threshold of the detection keep the one scale K_SIGMA of the tile."""
        scale = _noise_at(self.blocks, noise, cat["X_TILE"], cat["Y_TILE"])
        for c in ("DFLUX", "DX", "DY", "DSPREAD_MODEL"):
            cat[c] = cat[c] * scale
        cat["SNR"] = cat["SNR"] / scale
        cat["RCHI2"] = cat["RCHI2"] / scale**2
        known = [v for v in noise.values() if v is not None]
        low, middle, high = np.percentile(known or [1.0], [5, 50, 95])
        log.info(
            f"PSF noise of the residual over the scale of the tile: median {middle:.3f}, "
            f"5-95 %: {low:.3f} to {high:.3f} in {len(known)} blocks, taken for "
            f"{len(noise) - len(known)} without enough blank sky"
        )

    def _check(self, cat: Table) -> None:
        """Every source has a position, a VALID one also a usable error and shift."""
        valid = np.asarray(cat["VALID"])
        for c in ("DFLUX", "DX", "DY", "XYCORR", "RA", "DEC"):
            bad = (valid | (c in ("RA", "DEC"))) & ~np.isfinite(
                np.asarray(cat[c], float)
            )
            if c == "DFLUX":
                bad |= valid & ~(np.asarray(cat[c]) > 0)
            if c == "XYCORR":
                bad |= valid & ~(np.abs(np.asarray(cat[c])) < 1)
            if bad.any():
                raise PipelineValueError(
                    f"{self.tile.path_tile}: {bad.sum()} sources with a bad {c}"
                )

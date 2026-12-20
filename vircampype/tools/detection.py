"""Dual-image detection of the tile (algorithm v3.2).

SExtractor detects the tile sources on D = I - M with the noise map
sigma_det = sigma_W * q_det, and measures them on the tile I exactly as before
(MAP_WEIGHT, BACK_TYPE AUTO). M is a full background (sky and nebula) built from the
tile with compact sources masked, q_det a local noise factor of D. Both live on coarse
grids in ``<tile>.background.fits`` (``build_background``); D and the RMS map follow
from that file, the tile and its weight alone (``write_detection_images``), by
bilinear interpolation between bin centres with clamped edges.

Notation: I tile, W weight, S saturation map; good = finite W > 0 and finite I;
sigma_W = SEXMWSCL / sqrt(W) on good pixels, ``BIG`` elsewhere. Steps:

- A1 DoG of I, normalized for masked pixels (sigma FWHM / 2.355 and 4x that).
- A2 robust noise k of DoG / sigma_W (lower half of a pixel sample).
- A3 mask: DoG > 3 k sigma_W grown by 1.5 FWHM; saturation map grown by 15 px;
  disks around stars brighter than 20 sigma_W (radius 3 px + 4 px per magnitude,
  15 px at most); invalid pixels.
- A4 median of the unmasked I in 8 px bins (>= 50 %), 3x3 NaN-median on the grid.
- A5 independent coarse sky: clipped mode of the valid, unsaturated I per 64 px mesh,
  3x3 NaN-median, 256 px level with nearest fill for the holes.
- A6 M on the 8 px grid: A4, holes filled from A5 (never zero).
- A7 q per 64 px mesh: lower-half scale of D / sigma_W (>= 50 % usable pixels),
  3x3 NaN-median, meshes without q from the nearest mesh with q (1 if there is
  none), q_det = max(1, q - 2 sigma_emp).
- A8 D = I - M on good pixels, 0 elsewhere (header of the tile).
- A9 sigma_det = sigma_W * q_det on good pixels, ``BIG`` elsewhere (SExtractor flags
  sources touching ``BIG`` with FLAGS_WEIGHT; only invalid pixels may carry it).

Images are processed in strips of ``STRIP`` rows; the grids are the only full-tile
arrays.
"""

import contextlib
import logging
import math
import os
import time
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage

from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError

__all__ = [
    "ALGORITHM",
    "build_background",
    "detection_arrays",
    "detection_d",
    "detection_images",
    "dual_options",
    "model_cutout",
    "read_background",
    "write_detection_images",
]

ALGORITHM = "v3.2"
BIN = 8  # background grid (px)
MESH = 64  # coarse sky and noise-factor grid (px)
STRIP = 1024  # rows per strip (a multiple of MESH)
NSIG_MASK = 3.0  # source mask threshold (DoG sigma)
DIL_FWHM = 1.5  # source mask growth (FWHM)
SAT_GROW = 15  # saturation map growth (px)
MARGIN_SEED = 10.0  # star seeds: DoG peaks above this (DoG sigma)
MARGIN_PEAK = 20.0  # stars brighter than this (sigma_W) get a margin disk
MARGIN_R0 = 3  # disk radius at MARGIN_PEAK (px)
MARGIN_PX_PER_MAG = 4  # disk growth per magnitude (px)
MARGIN_CAP = 15  # largest disk radius (px)
PEAK_RATIO = 34 / 15  # star peak / DoG peak of a Gaussian with sigma s1 (exact)
Q_SAT_GROW = 10  # saturation map growth for the noise factor (taxicab, px)
Q_NSIG = 2.0  # q_det = max(1, q - Q_NSIG sigma_emp)
MIN_FRAC = 0.5  # least valid fraction of a bin or mesh
Z_HALF = 0.6744897501960817  # median of |N(0, 1)|
BIG = 1e30  # RMS of invalid pixels (SExtractor's BIG)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _positive(value, what: str) -> float:
    """value as a finite positive float; raises otherwise."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise PipelineValueError(f"Detection background: invalid {what} ({value!r})")
    if not (math.isfinite(value) and value > 0):
        raise PipelineValueError(
            f"Detection background: non-positive or non-finite {what} ({value})"
        )
    return value


def _remove(path: str) -> None:
    """Remove a file if it exists (other errors raise)."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _strips(ny: int, overlap: int):
    """(core start, core end, padded start, padded end) rows of each strip."""
    for y0 in range(0, ny, STRIP):
        y1 = min(ny, y0 + STRIP)
        yield y0, y1, max(0, y0 - overlap), min(ny, y1 + overlap)


def _sigma_w(weight: np.ndarray, image: np.ndarray, sigfac: float):
    """(sigma_W, good): sigfac / sqrt(W) on good pixels, BIG elsewhere (float32)."""
    weight = np.asarray(weight, dtype=np.float32)
    good = np.isfinite(weight) & (weight > 0) & np.isfinite(image)
    s = np.full(weight.shape, BIG, dtype=np.float32)
    s[good] = np.float32(sigfac) / np.sqrt(weight[good])
    return s, good


def grow(mask: np.ndarray, r: int) -> np.ndarray:
    """mask dilated by the disk x^2 + y^2 <= r^2 (an empty mask stays empty)."""
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    return ndimage.distance_transform_edt(~mask) <= r


def _grow_taxicab(mask: np.ndarray, r: int) -> np.ndarray:
    """mask dilated by r steps of the 4-neighbour cross (an empty mask stays empty)."""
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    return ndimage.distance_transform_cdt(~mask, metric="taxicab") <= r


def _disk(r: int) -> np.ndarray:
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= r * r


def _norm_dog(image: np.ndarray, good: np.ndarray, s1: float, s2: float):
    """Difference of Gaussians with normalized (mask-aware) convolution; 0 off good."""
    g = good.astype(np.float32)
    i0 = np.where(good, image, 0).astype(np.float32)
    out = []
    for sg in (s1, s2):
        num = ndimage.gaussian_filter(i0, sg)
        den = ndimage.gaussian_filter(g, sg)
        out.append(num / np.maximum(den, 1e-6))
    return np.where(good, out[0] - out[1], 0)


def _nanmedian(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _binned_median(arr: np.ndarray, mask: np.ndarray, b: int) -> np.ndarray:
    """NaN-median of arr where ~mask in b x b bins (edges padded with NaN); NaN for
    bins with fewer than MIN_FRAC * b^2 values."""
    ny, nx = arr.shape
    py, px = (-ny) % b, (-nx) % b
    a = np.pad(np.where(mask, np.nan, arr), ((0, py), (0, px)), constant_values=np.nan)
    a = a.reshape(a.shape[0] // b, b, a.shape[1] // b, b).transpose(0, 2, 1, 3)
    a = a.reshape(a.shape[0], a.shape[1], b * b)
    n = np.isfinite(a).sum(axis=2)
    med = _nanmedian(a, axis=2)
    med[n < MIN_FRAC * b * b] = np.nan
    return med


def _nanmedian3x3(g: np.ndarray, keep_nan: bool) -> np.ndarray:
    """3x3 NaN-median of a grid (NaN border); keep_nan: NaN cells stay NaN."""
    p = np.pad(g, 1, constant_values=np.nan)
    stack = np.stack(
        [
            p[1 + dy : 1 + dy + g.shape[0], 1 + dx : 1 + dx + g.shape[1]]
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ]
    )
    out = _nanmedian(stack, axis=0)
    if keep_nan:
        out[~np.isfinite(g)] = np.nan
    return out


def upsample_grid(g: np.ndarray, b: int, y0: int, y1: int, x0: int, x1: int):
    """Bilinear interpolation of a bin-centre grid (bin size b) onto the pixels
    [y0:y1, x0:x1]; edges clamped (float32)."""
    gy, gx = g.shape
    yc = np.clip((np.arange(y0, y1) + 0.5) / b - 0.5, 0, gy - 1)
    xc = np.clip((np.arange(x0, x1) + 0.5) / b - 0.5, 0, gx - 1)
    ya, xa = np.floor(yc).astype(int), np.floor(xc).astype(int)
    yb, xb = np.minimum(ya + 1, gy - 1), np.minimum(xa + 1, gx - 1)
    fy = (yc - ya)[:, None].astype(np.float32)
    fx = (xc - xa)[None, :].astype(np.float32)
    g = g.astype(np.float32)
    top = g[ya][:, xa] * (1 - fx) + g[ya][:, xb] * fx
    bot = g[yb][:, xa] * (1 - fx) + g[yb][:, xb] * fx
    return top * (1 - fy) + bot * fy


def _fill_from(fine: np.ndarray, coarse: np.ndarray, f: int) -> np.ndarray:
    """NaN cells of a grid from a grid f times coarser (bilinear)."""
    if not np.isnan(fine).any():
        return fine
    up = upsample_grid(coarse, f, 0, fine.shape[0], 0, fine.shape[1])
    return np.where(np.isfinite(fine), fine, up)


def _fill_nearest(g: np.ndarray) -> np.ndarray:
    """NaN cells from the nearest finite cell (as SExtractor's background filter)."""
    bad = ~np.isfinite(g)
    if not bad.any():
        return g
    idx = ndimage.distance_transform_edt(
        bad, return_distances=False, return_indices=True
    )
    return g[tuple(idx)]


def clipped_mode(v: np.ndarray) -> float:
    """SExtractor's mesh estimator: 3 sigma clipping around the median (reselected
    from all values each time) until sigma converges; 2.5 med - 1.5 mean if
    |mean - med| < 0.3 sigma, else the median. NaN for no values."""
    lo, hi = -np.inf, np.inf
    sig_prev = np.inf
    for _ in range(100):
        w = v[(v >= lo) & (v <= hi)]
        if w.size == 0:
            return np.nan
        med, mea, sig = np.median(w), w.mean(), w.std()
        if sig < 1e-12 or abs(sig / sig_prev - 1) < 1e-4:
            break
        sig_prev = sig
        lo, hi = med - 3 * sig, med + 3 * sig
    if sig > 0 and abs(mea - med) / sig < 0.3:
        return 2.5 * med - 1.5 * mea
    return med


def _mesh_modes(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """clipped_mode of arr where ~mask per MESH block (>= MIN_FRAC of the block)."""
    ny, nx = arr.shape
    out = np.full(((ny - 1) // MESH + 1, (nx - 1) // MESH + 1), np.nan)
    for j in range(out.shape[0]):
        for i in range(out.shape[1]):
            sl = np.s_[j * MESH : (j + 1) * MESH, i * MESH : (i + 1) * MESH]
            ok = ~mask[sl]
            if ok.sum() >= MIN_FRAC * ok.size:
                out[j, i] = clipped_mode(arr[sl][ok])
    return out


def _mesh_noise(z: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """q per MESH block: the lower-half scale of z over usable pixels (upper tail
    clipped 3x), NaN with fewer than MIN_FRAC usable pixels or if undefined."""
    ny, nx = z.shape
    shape = ((ny - 1) // MESH + 1, (nx - 1) // MESH + 1)
    q = np.full(shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for j in range(shape[0]):
            for i in range(shape[1]):
                sl = np.s_[j * MESH : (j + 1) * MESH, i * MESH : (i + 1) * MESH]
                uu = usable[sl]
                if uu.sum() < MIN_FRAC * uu.size:
                    continue
                v = z[sl][uu]
                m = np.median(v)
                sc = np.median(m - v[v < m]) / Z_HALF
                for _ in range(3):
                    v2 = v[v < m + 3 * sc]
                    m = np.median(v2)
                    sc = np.median(m - v2[v2 < m]) / Z_HALF
                if not (np.isfinite(sc) and sc > 0) or v2.size < MIN_FRAC * uu.size:
                    continue
                q[j, i] = sc
    return q


def _noise_factor(q: np.ndarray) -> tuple[np.ndarray, float]:
    """(q_det, sigma_emp) from the mesh q grid: 3x3 NaN-median of the meshes with q;
    sigma_emp = 1.4826 x median lower-half deviation of these (0 if there is no lower
    half); meshes without q from the nearest mesh with q;
    q_det = max(1, q - Q_NSIG sigma_emp); 1 everywhere if no mesh has q."""
    qs = _nanmedian3x3(q, keep_nan=True)
    finite = qs[np.isfinite(qs)]
    if finite.size == 0:
        return np.ones(q.shape), 0.0
    m_q = np.median(finite)
    lower = finite[finite < m_q]
    sig_emp = float(1.4826 * np.median(m_q - lower)) if lower.size else 0.0
    return np.maximum(1.0, _fill_nearest(qs) - Q_NSIG * sig_emp), sig_emp


def _dog_noise_factor(data, W, sigfac, s1, s2, overlap) -> float:
    """Robust scale of DoG / sigma_W (lower half) from every 7th good pixel of
    about six strips."""
    ny = data.shape[0]
    vals = []
    for y0, y1, ya, yb in list(_strips(ny, overlap))[:: max(1, (ny // STRIP) // 6)]:
        img = np.asarray(data[ya:yb], dtype=np.float32)
        sw, good = _sigma_w(np.asarray(W[ya:yb]), img, sigfac)
        d = _norm_dog(img, good, s1, s2)
        c = slice(y0 - ya, y1 - ya)
        z = (d[c] / sw[c])[good[c]]
        vals.append(z[::7])
    z = np.concatenate(vals)
    if z.size == 0:
        return np.nan
    m = np.median(z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.median(m - z[z < m]) / Z_HALF)


def _add_margin(src, d, ksw, sw, ok, r_dil, disks) -> int:
    """OR disks around bright compact DoG peaks into src (in place); returns their
    number. Peaks: DoG > MARGIN_SEED k sigma_W, local maximum (7x7), on ok pixels;
    star peak = DoG peak * PEAK_RATIO; stars above MARGIN_PEAK sigma_W get
    R = MARGIN_R0 + MARGIN_PX_PER_MAG per magnitude brighter (at most MARGIN_CAP),
    only where R > r_dil."""
    with np.errstate(all="ignore"):
        z = np.where(ok, d / ksw, 0)
    pk = (z > MARGIN_SEED) & (d == ndimage.maximum_filter(d, size=7))
    ys, xs = np.nonzero(pk)
    if not ys.size:
        return 0
    peak = d[ys, xs].astype(np.float64) * PEAK_RATIO / sw[ys, xs]
    keep = peak > MARGIN_PEAK
    ys, xs, peak = ys[keep], xs[keep], peak[keep]
    radii = np.minimum(
        MARGIN_CAP,
        np.rint(MARGIN_R0 + MARGIN_PX_PER_MAG * 2.5 * np.log10(peak / MARGIN_PEAK)),
    ).astype(int)
    ny, nx = src.shape
    n = 0
    for y, x, r in zip(ys, xs, radii):
        if r <= r_dil:
            continue
        dk = disks[int(r)]
        y0, y1, x0, x1 = y - r, y + r + 1, x - r, x + r + 1
        sy0, sx0 = max(0, -y0), max(0, -x0)
        sy1, sx1 = dk.shape[0] - max(0, y1 - ny), dk.shape[1] - max(0, x1 - nx)
        src[max(0, y0) : min(ny, y1), max(0, x0) : min(nx, x1)] |= dk[sy0:sy1, sx0:sx1]
        n += 1
    return n


def _grid_header(header: fits.Header, b: int, extname: str) -> fits.Header:
    """Tile WCS rescaled to a grid of b x b px bins (bin centres), with EXTNAME and
    GRIDSIZE."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        w = WCS(header)
    g = w.deepcopy()
    g.wcs.crpix = (np.array(w.wcs.crpix) - (b + 1) / 2) / b + 1
    if w.wcs.has_cd():
        g.wcs.cd = np.array(w.wcs.cd) * b
    else:
        g.wcs.cdelt = np.array(w.wcs.cdelt) * b
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        hdr = g.to_header()
    hdr["EXTNAME"] = extname
    hdr["GRIDSIZE"] = (b, "Tile pixels per grid cell")
    return hdr


# --------------------------------------------------------------------------- #
# Background product
# --------------------------------------------------------------------------- #
def build_background(
    path_image: str,
    path_weight: str,
    path_satmap: str,
    path_out: str,
    fwhm_px: float,
    sigfac: float,
) -> None:
    """Build the detection background M and noise factor q_det of a tile (A0-A7).

    Parameters
    ----------
    path_image, path_weight, path_satmap : str
        Tile image, weight and saturation map (primary HDUs, same shape).
    path_out : str
        Output ``<tile>.background.fits`` (written via ``<path_out>.part``).
    fwhm_px : float
        Median FWHM_IMAGE of the clean sources of the tile 'fwhm' catalog.
    sigfac : float
        SEXMWSCL of the same catalog (sigma_W = sigfac / sqrt(W)).
    """
    log = logging.getLogger(__name__)
    fwhm_px = _positive(fwhm_px, f"FWHM (px) of {path_image}")
    sigfac = _positive(sigfac, f"SEXMWSCL of {path_image}")
    tstart = time.time()
    with (
        fits.open(path_image, memmap=True) as fi,
        fits.open(path_weight, memmap=True) as fw,
        fits.open(path_satmap, memmap=True) as fs,
    ):
        data, W, S = fi[0].data, fw[0].data, fs[0].data
        header = fi[0].header.copy()
        if data is None or data.ndim != 2:
            raise PipelineValueError(f"{path_image}: no 2D image in the primary")
        for path, arr in ((path_weight, W), (path_satmap, S)):
            if arr is None or arr.shape != data.shape:
                raise PipelineValueError(
                    f"{path} does not match the shape {data.shape} of {path_image}"
                )
        ny, nx = data.shape
        s1 = fwhm_px / 2.355
        s2 = 4 * s1
        r_dil = max(1, round(DIL_FWHM * fwhm_px))
        # Every core pixel sees its DoG, peak test, margin disks (whose seeds see the
        # grown saturation map) as on the whole tile
        overlap = max(30, math.ceil(4 * s2) + max(18, r_dil))

        # A2
        k = _dog_noise_factor(data, W, sigfac, s1, s2, overlap)
        k = _positive(k, f"DoG noise factor of {path_image}")

        # A3-A5 per strip; grids of the core rows
        disks = {r: _disk(r) for r in range(1, MARGIN_CAP + 1)}
        fine_rows, c64_rows = [], []
        n_masked = n_margin = 0
        for y0, y1, ya, yb in _strips(ny, overlap):
            img = np.asarray(data[ya:yb], dtype=np.float32)
            sw, good = _sigma_w(np.asarray(W[ya:yb]), img, sigfac)
            d = _norm_dog(img, good, s1, s2)
            ksw = k * sw
            src = grow((d / ksw > NSIG_MASK) & good, r_dil)
            sat = grow(np.asarray(S[ya:yb]) > 0, SAT_GROW)
            n_margin += _add_margin(src, d, ksw, sw, good & ~sat, r_dil, disks)
            c = slice(y0 - ya, y1 - ya)
            mask = (src | sat | ~good)[c]
            n_masked += int(mask.sum())
            fine_rows.append(_binned_median(img[c], mask, BIN))
            c64_rows.append(_mesh_modes(img[c], (sat | ~good)[c]))
            del img, sw, good, d, ksw, src, sat, mask

        # A4: fine level; A5: coarse sky; A6: model
        lvl = _nanmedian3x3(np.vstack(fine_rows), keep_nan=True)
        c64 = _nanmedian3x3(np.vstack(c64_rows), keep_nan=True)
        c256 = _nanmedian3x3(_binned_median(c64, ~np.isfinite(c64), 4), keep_nan=True)
        if not np.isfinite(c256).any():
            raise PipelineValueError(
                f"No valid background mesh in {path_image}: cannot build the "
                "detection background"
            )
        c64 = _fill_from(c64, _fill_nearest(c256), 4)
        m8 = _fill_from(lvl, c64, MESH // BIN)
        if not np.isfinite(m8).all():
            raise PipelineValueError(
                f"Detection background of {path_image} is not finite everywhere"
            )

        # A7: noise factor of D = I - M
        nmy, nmx = (ny - 1) // MESH + 1, (nx - 1) // MESH + 1
        q = np.full((nmy, nmx), np.nan)
        for y0, y1, ya, yb in _strips(ny, Q_SAT_GROW):
            img = np.asarray(data[y0:y1], dtype=np.float32)
            sw, good = _sigma_w(W[y0:y1], img, sigfac)
            m = upsample_grid(m8, BIN, y0, y1, 0, nx)
            with np.errstate(all="ignore"):
                z = np.where(good, (img - m) / sw, np.nan)
            good &= np.isfinite(z)
            # only the grown saturation map needs the strip overlap
            sat = _grow_taxicab(np.asarray(S[ya:yb]) > 0, Q_SAT_GROW)
            usable = good & ~sat[y0 - ya : y1 - ya]
            jy = slice(y0 // MESH, (y1 - 1) // MESH + 1)
            q[jy] = _mesh_noise(z, usable)
            del img, sw, good, m, z, sat, usable

    qdet, sig_emp = _noise_factor(q)

    # Product
    mask_frac = n_masked / (ny * nx)
    p0 = fits.PrimaryHDU()
    h = p0.header
    h["TILE"] = (os.path.basename(path_image), "Tile image")
    h["TILENX"] = (nx, "Tile NAXIS1")
    h["TILENY"] = (ny, "Tile NAXIS2")
    h["DETALGO"] = (ALGORITHM, "Detection background algorithm")
    h["SIGFAC"] = (sigfac, "sigma_W = SIGFAC / sqrt(weight) (SEXMWSCL)")
    h["FWHMPIX"] = (fwhm_px, "Median FWHM (px) of the fwhm catalog")
    h["DOGK"] = (k, "Noise of DoG / sigma_W")
    h["SIGEMP"] = (sig_emp, "Scatter of the noise factor q")
    h["QNSIG"] = (Q_NSIG, "q_det = max(1, q - QNSIG * SIGEMP)")
    h["MASKFRAC"] = (round(mask_frac, 6), "Masked pixel fraction of the model")
    hb = _grid_header(header, BIN, "BACKGROUND")
    hb["BUNIT"] = "adu"
    hb["COMMENT"] = "Background M (sky and nebula), bilinear onto tile pixels"
    hq = _grid_header(header, MESH, "NOISEFAC")
    hq["COMMENT"] = "Detection noise factor q_det; sigma_det = sigma_W * q_det"
    path_part = f"{path_out}.part"
    try:
        fits.HDUList(
            [
                p0,
                fits.ImageHDU(m8.astype(np.float32), header=hb),
                fits.ImageHDU(qdet.astype(np.float32), header=hq),
            ]
        ).writeto(path_part, overwrite=True)
        os.replace(path_part, path_out)
    finally:
        _remove(path_part)
    log.info(
        f"Detection background {path_out} ({ALGORITHM}): FWHM {fwhm_px:.3f} px, "
        f"SEXMWSCL {sigfac:.6f}, DoG k {k:.4f}, {n_margin} margin disks, masked "
        f"{mask_frac:.3f}, sigma_emp {sig_emp:.4f}, q_det > 1 on "
        f"{np.mean(qdet > 1):.3f} of the meshes ({time.time() - tstart:.0f} s)"
    )


def read_background(
    path_background: str, parent_shape: tuple[int, int] | None = None
) -> tuple[fits.Header, np.ndarray, np.ndarray]:
    """(primary header, M on the BIN grid, q_det on the MESH grid) of a background
    product; checks algorithm, grid sizes and shapes, and the parent tile shape
    (ny, nx) if given."""
    if not os.path.isfile(path_background):
        raise PipelineFileNotFoundError(
            f"Detection background not found: {path_background}"
        )
    try:
        with fits.open(path_background) as hdul:
            h0 = hdul[0].header.copy()
            hb, m8 = hdul["BACKGROUND"].header, hdul["BACKGROUND"].data
            hq, qdet = hdul["NOISEFAC"].header, hdul["NOISEFAC"].data
            m8 = None if m8 is None else m8.astype(np.float32)
            qdet = None if qdet is None else qdet.astype(np.float32)
            sizes = hb.get("GRIDSIZE"), hq.get("GRIDSIZE")
    except (KeyError, OSError) as e:  # missing extension, not a FITS file
        raise PipelineValueError(
            f"Invalid detection background {path_background}: {e}"
        ) from e
    problem = None
    if h0.get("DETALGO") != ALGORITHM:
        problem = f"algorithm {h0.get('DETALGO')!r}, expected {ALGORITHM!r}"
    elif sizes != (BIN, MESH):
        problem = f"grid sizes {sizes}, expected {(BIN, MESH)}"
    elif not all(
        type(h0.get(key)) is int and h0[key] > 0 for key in ("TILENX", "TILENY")
    ):
        problem = "no valid TILENX/TILENY"
    elif m8 is None or qdet is None:
        problem = "empty grid"
    else:
        ny, nx = h0["TILENY"], h0["TILENX"]
        expect = ((-(-ny // BIN), -(-nx // BIN)), (-(-ny // MESH), -(-nx // MESH)))
        if (m8.shape, qdet.shape) != expect:
            problem = f"grid shapes {m8.shape}, {qdet.shape}, expected {expect}"
        elif parent_shape is not None and tuple(parent_shape) != (ny, nx):
            problem = f"made for a {ny} x {nx} tile, the tile is {tuple(parent_shape)}"
        elif not (np.isfinite(m8).all() and np.isfinite(qdet).all()):
            problem = "non-finite grid values"
        elif not (qdet > 0).all():
            problem = "non-positive noise factor"
    if problem is not None:
        raise PipelineValueError(
            f"Invalid detection background {path_background}: {problem}"
        )
    _positive(h0.get("SIGFAC"), f"SIGFAC of {path_background}")
    return h0, m8, qdet


def model_cutout(
    path_background: str,
    shape: tuple[int, int],
    x0: int = 0,
    y0: int = 0,
    parent_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(M, q_det) on the tile pixels [y0:y0+ny, x0:x0+nx] (float32); the same
    interpolation as for the whole tile, so a cutout equals that window exactly."""
    h0, m8, qdet = read_background(path_background, parent_shape=parent_shape)
    ny, nx = shape
    if not (
        ny > 0
        and nx > 0
        and 0 <= x0
        and 0 <= y0
        and x0 + nx <= h0["TILENX"]
        and y0 + ny <= h0["TILENY"]
    ):
        raise PipelineValueError(
            f"Cutout {ny} x {nx} at ({x0}, {y0}) outside the {h0['TILENY']} x "
            f"{h0['TILENX']} tile of {path_background}"
        )
    return (
        upsample_grid(m8, BIN, y0, y0 + ny, x0, x0 + nx),
        upsample_grid(qdet, MESH, y0, y0 + ny, x0, x0 + nx),
    )


# --------------------------------------------------------------------------- #
# Detection images
# --------------------------------------------------------------------------- #
def detection_arrays(
    image: np.ndarray, weight: np.ndarray, m: np.ndarray, q: np.ndarray, sigfac: float
) -> tuple[np.ndarray, np.ndarray]:
    """(D, RMS), float32: D = I - M and RMS = sigma_W * q on good pixels; D = 0 and
    RMS = BIG on pixels with non-finite or non-positive W or non-finite I only."""
    image = np.asarray(image, dtype=np.float32)
    rms, good = _sigma_w(np.asarray(weight), image, sigfac)
    rms[good] *= q[good]
    d = np.where(good, image - m, 0).astype(np.float32)
    return d, rms


def detection_d(
    image: np.ndarray, weight_good: np.ndarray, m: np.ndarray
) -> np.ndarray:
    """D of detection_arrays alone, for many images on one frozen weight
    (weight_good = isfinite(W) & (W > 0) of the float32 weight); bitwise equal."""
    image = np.asarray(image, dtype=np.float32)
    good = weight_good & np.isfinite(image)
    return np.where(good, image - m, 0).astype(np.float32)


_STRUCTURAL = {
    "SIMPLE",
    "XTENSION",
    "BITPIX",
    "NAXIS",
    "NAXIS1",
    "NAXIS2",
    "EXTEND",
    "PCOUNT",
    "GCOUNT",
    "BSCALE",
    "BZERO",
    "BLANK",
    "CHECKSUM",
    "DATASUM",
    "EXTNAME",
    "EXTVER",
}


def _image_header(nx: int, ny: int, header: fits.Header | None = None) -> fits.Header:
    """Primary float32 header of an ny x nx image with the cards of header."""
    out = fits.Header()
    out["SIMPLE"] = True
    out["BITPIX"] = -32
    out["NAXIS"] = 2
    out["NAXIS1"] = nx
    out["NAXIS2"] = ny
    if header is not None:
        for card in header.cards:
            if card.keyword not in _STRUCTURAL:
                out.append(card)
    return out


def write_detection_images(
    path_image: str,
    path_weight: str,
    path_background: str,
    path_det: str,
    path_rms: str,
    hdu: int = 0,
) -> None:
    """Write D (with the header of the image: WCS, GAIN/GAINREF, SATURATE) and the
    detection RMS map of an image from its background product, strip by strip.
    Existing outputs are replaced; after an error neither output is left."""
    log = logging.getLogger(__name__)
    tstart = time.time()
    with (
        fits.open(path_image, memmap=True) as fi,
        fits.open(path_weight, memmap=True) as fw,
    ):
        data, W = fi[hdu].data, fw[hdu].data
        if data is None or data.ndim != 2 or W is None or W.shape != data.shape:
            raise PipelineValueError(
                f"{path_image} and {path_weight} [HDU {hdu}] are not matching 2D images"
            )
        ny, nx = data.shape
        h0, m8, qdet = read_background(path_background, parent_shape=(ny, nx))
        sigfac = float(h0["SIGFAC"])
        # StreamingHDU appends to an existing file
        for path in (path_det, path_rms):
            _remove(path)
        try:
            with contextlib.ExitStack() as stack:
                header_det = _image_header(nx, ny, fi[hdu].header)
                out_det = stack.enter_context(fits.StreamingHDU(path_det, header_det))
                out_rms = stack.enter_context(
                    fits.StreamingHDU(path_rms, _image_header(nx, ny))
                )
                for y0 in range(0, ny, STRIP):
                    y1 = min(ny, y0 + STRIP)
                    d, rms = detection_arrays(
                        data[y0:y1],
                        W[y0:y1],
                        upsample_grid(m8, BIN, y0, y1, 0, nx),
                        upsample_grid(qdet, MESH, y0, y1, 0, nx),
                        sigfac,
                    )
                    out_det.write(d)
                    out_rms.write(rms)
        except BaseException:
            for path in (path_det, path_rms):
                _remove(path)
            raise
    log.info(
        f"Detection images {path_det}, {path_rms} written in "
        f"{time.time() - tstart:.0f} s"
    )


@contextlib.contextmanager
def detection_images(
    path_image: str,
    path_weight: str,
    path_background: str,
    path_det: str,
    path_rms: str,
    hdu: int = 0,
):
    """Context with the detection images written (``write_detection_images``);
    both files are removed on exit, also after an error."""
    try:
        write_detection_images(
            path_image, path_weight, path_background, path_det, path_rms, hdu=hdu
        )
        yield
    finally:
        for path in (path_det, path_rms):
            _remove(path)


def dual_options(path_rms: str, path_weight: str) -> str:
    """SExtractor options of a dual-image run (detection image first): detection on D
    with the RMS map and a zero background, measurement with the weight map and the
    automatic background (append last: later options win)."""
    return (
        f"-WEIGHT_TYPE MAP_RMS,MAP_WEIGHT -WEIGHT_IMAGE {path_rms},{path_weight} "
        "-RESCALE_WEIGHTS N,Y -BACK_TYPE MANUAL,AUTO -BACK_VALUE 0.0,0.0 "
        "-INTERP_TYPE ALL,ALL -INTERP_MAXXLAG 16,16 -INTERP_MAXYLAG 16,16"
    )

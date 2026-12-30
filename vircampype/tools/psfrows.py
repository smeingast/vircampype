"""Zero point, SExtractor sources and forced rows of the tile PSF photometry (4.0).

- Zero point of the PSF fluxes against 2MASS: list, cleaning, magnitude limits and
  estimator are those of the pipeline; the errors only make the weights.
- Every valid source of ``<tile>.sources.fits`` (SX) gets a row of the PSF catalog: the
  fitted row at its position, else a free valid one within one FWHM (link).
- For those still without a row the flux of a PSF at the fixed SX position is measured on
  the residual image (tile - sky - model), with PSF, masks and noise of the fit.

Pixel coordinates are 0-based, x = NAXIS1, as in ``psffit``.
"""

import logging
import warnings
from dataclasses import dataclass

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clip
from astropy.table import Table, vstack
from astropy.wcs import WCS, FITSFixedWarning
from scipy.spatial import cKDTree

from vircampype.external.crowdsource import crowdsource_base as cb
from vircampype.pipeline.errors import PipelineError, PipelineValueError
from vircampype.tools.photometry import get_zeropoint
from vircampype.tools.psffit import (
    _TILE,
    SHAPES,
    SIZE,
    SUPPORT_MIN,
    Block,
    TileFit,
    keep_output,
    read_window,
    source_shapes,
    window_psf,
)
from vircampype.tools.psfinputs import BANDS, named_errors, pixel_scale

log = logging.getLogger(__name__)

__all__ = [
    "Reference",
    "assign_sources",
    "forced_rows",
    "magnitude",
    "match_window",
    "read_reference",
    "read_sx",
    "zero_point",
]

FLUX_SCALE = 1.135  # true over formal error of the PSF fluxes
ZP_WEIGHT_FLOOR = 0.0095  # mag; of the estimator, not the published error floor
ISO_RADIUS = 3.0  # arcsec
ISO_SHARE = 0.01  # flux of all other rows in ISO_RADIUS / flux of the star
ZP_SUPPORT = 0.9999  # no masked pixel in the central 19 x 19 px
MIN_CALIBRATORS = 100
MATCH_ARCSEC, CLIP_SIGMA, CLIP_ITER = 1.0, 2.5, 5  # fixed inside get_zeropoint
BOOT_BLOCK, BOOT_DRAWS, BOOT_SEED = 1000, 200, 3  # px, number, seed

POSITION_ERRORS = ("RAERR", "DECERR", "RADECCORR", "ERRMAJ", "ERRMIN", "ERRPA")
WCS_PX = 0.01  # largest offset between the SX list and the full catalog
MAG_NONE = 90  # SExtractor writes 99 for a magnitude it could not measure
STAMP = 19  # px, of a forced fit, as for faint sources in the fit
STATISTICS = ("RCHI2", "FRACFLUX", "SPREAD_MODEL", "DSPREAD_MODEL")  # of crowdsource


# ------------------------------------------------------------------ zero point


@dataclass(frozen=True)
class Reference:
    """Cleaned 2MASS stars of a tile and the magnitude limits of its zero points."""

    limits: tuple[float, float]
    sky: SkyCoord
    mag: np.ndarray
    err: np.ndarray


def read_reference(master, band: str, path_ctab: str) -> Reference:
    """
    Stars that the zero points of the tile were made with.

    Parameters
    ----------
    master : MasterPhotometry2Mass
        2MASS master of the tile.
    band : str
        J, H or Ks.
    path_ctab : str
        Calibrated full catalog of the tile, for its limits.
    """
    if band not in BANDS:
        raise PipelineValueError(f"{path_ctab}: band {band} is not one of {BANDS}")
    catalog = master.setup.phot_reference_catalog
    if catalog != "2MASS":
        raise PipelineValueError(f"PSF zero point: reference is {catalog}, not 2MASS")
    limits = tuple(float(v) for v in master.mag_lim(band))
    with named_errors(path_ctab):
        h = fits.getheader(path_ctab, 2)
        cards = tuple(float(h[f"HIERARCH PYPE REFMAG {k}"]) for k in ("LO", "HI"))
    # mag_lim falls back to the setup without a word if its file in temp is gone
    if max(abs(a - b) for a, b in zip(limits, cards)) > 0.0051:  # cards: 2 decimals
        raise PipelineValueError(
            f"{path_ctab}: made with 2MASS limits {cards}, but now they are {limits} "
            f"(setup and {master.path_mag_lo_auto})"
        )
    with named_errors(master.paths_full[0]):
        table = master.file2table(file_index=0)[0]
        table = table[master.get_purge_index(passband=band)]
        column = master.translate_passband(band)
        ra, dec, mag, err = (
            np.ma.filled(np.ma.asarray(table[c], float), np.nan)
            for c in (master.key_ra, master.key_dec, column, f"e_{column}")
        )
    ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag)
    sky = SkyCoord(ra[ok], dec[ok], unit="deg")
    return Reference(limits, sky, mag[ok], err[ok])


def match_window(
    use: np.ndarray, ra: np.ndarray, dec: np.ndarray, ref: Reference
) -> tuple[np.ndarray, np.ndarray]:
    """Rows of ``use`` (mask) with a 2MASS star of the calibration window, and the index of
    that star; the matching of get_zeropoint, which does not say what it used."""
    k = np.flatnonzero(use)
    window = np.flatnonzero((ref.mag >= ref.limits[0]) & (ref.mag <= ref.limits[1]))
    if len(k) == 0 or len(window) == 0:
        return k[:0], window[:0]
    sky = SkyCoord(ra[k], dec[k], unit="deg")
    i, d, _ = sky.match_to_catalog_sky(ref.sky[window])
    near = d.arcsec < MATCH_ARCSEC
    return k[near], window[i[near]]


def _neighbor_share(
    x: np.ndarray, y: np.ndarray, flux: np.ndarray, radius: float
) -> np.ndarray:
    """Flux of all other rows within ``radius`` (px) in units of the row's own flux, NaN
    for rows without a positive flux or a finite position."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(flux) & (flux > 0)
    ok = np.flatnonzero(ok)
    pairs = cKDTree(np.column_stack([x, y])[ok]).query_pairs(
        radius, output_type="ndarray"
    )
    a, b = pairs[:, 0], pairs[:, 1]
    total = np.bincount(a, flux[ok][b], len(ok)) + np.bincount(b, flux[ok][a], len(ok))
    out = np.full(len(flux), np.nan)
    out[ok] = total / flux[ok]
    return out


def _clipped_mean(diff: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray]:
    """Weighted mean as in get_zeropoint and the mask of the stars that enter it. NaN if
    no star with a weight is left."""
    kept = ~sigma_clip(diff, sigma=CLIP_SIGMA, maxiters=CLIP_ITER).mask & (w > 0)
    if not kept.any():
        return np.nan, kept
    return float(np.average(diff[kept], weights=w[kept])), kept


def _block_error(
    x: np.ndarray, y: np.ndarray, diff: np.ndarray, w: np.ndarray
) -> float:
    """Bootstrap error of the zero point: whole BOOT_BLOCK px blocks are drawn. NaN if a
    draw has no star with a weight left."""
    rng = np.random.default_rng(BOOT_SEED)
    block = (x // BOOT_BLOCK).astype(int) * 1000 + (y // BOOT_BLOCK).astype(int)
    groups = [np.flatnonzero(block == u) for u in np.unique(block)]
    draws = []
    for _ in range(BOOT_DRAWS):
        k = np.concatenate(
            [groups[j] for j in rng.integers(len(groups), size=len(groups))]
        )
        draws.append(_clipped_mean(diff[k], w[k])[0])
    return float(np.std(draws))


def zero_point(
    name: str, cat: Table, header: fits.Header, ref: Reference
) -> tuple[tuple[float, float, int], np.ndarray, np.ndarray]:
    """
    Zero point of the PSF fluxes from isolated valid stars.

    Parameters
    ----------
    name : str
        Tile, for errors.
    cat : Table
        Fitted sources (``TileFit.fit``).
    header : fits.Header
        Of the tile image.
    ref : Reference
        See ``read_reference``.

    Returns
    -------
    tuple[float, float, int]
        Zero point, bootstrap error, number of stars that enter the mean.
    ndarray
        Neighbor share of every row of ``cat``, see ``_neighbor_share``.
    ndarray
        Mask of the rows of ``cat`` that enter the mean.
    """
    x, y, ra, dec, flux, dflux = (
        np.asarray(cat[c], float)
        for c in ("X_TILE", "Y_TILE", "RA", "DEC", "FLUX", "DFLUX")
    )
    use = np.asarray(cat["VALID"], bool) & (np.asarray(cat["SUPPORT"]) > ZP_SUPPORT)
    use &= np.isfinite(ra) & np.isfinite(dec)
    share = _neighbor_share(x, y, flux, ISO_RADIUS / pixel_scale(header))
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = np.where(flux > 0, -2.5 * np.log10(flux), np.nan)
        err = np.hypot(FLUX_SCALE * 2.5 / np.log(10) * dflux / flux, ZP_WEIGHT_FLOOR)
        use &= share < ISO_SHARE
    use &= np.isfinite(mag) & np.isfinite(err)
    window = (ref.mag >= ref.limits[0]) & (ref.mag <= ref.limits[1])

    k, i = match_window(use, ra, dec, ref)
    n = [int(use.sum()), int(window.sum()), len(k), 0]
    if len(k):
        diff = ref.mag[i] - mag[k]
        with np.errstate(divide="ignore"):
            w = 1 / (ref.err[i] ** 2 + err[k] ** 2)
        w[~np.isfinite(w)] = 0
        if (w > 0).any():
            mean, kept = _clipped_mean(diff, w)
            n[3] = int(kept.sum())
    numbers = (
        f"{n[0]} isolated valid stars, {n[1]} 2MASS stars at {ref.limits[0]}-"
        f"{ref.limits[1]} mag, {n[2]} matched, {n[3]} after clipping"
    )
    if n[3] < MIN_CALIBRATORS:
        raise PipelineValueError(
            f"{name}: zero point needs {MIN_CALIBRATORS} stars: {numbers}"
        )
    zp = float(
        get_zeropoint(
            skycoord1=SkyCoord(ra[use], dec[use], unit="deg"),
            mag1=mag[use],
            magerr1=err[use],
            skycoord2=ref.sky,
            mag2=ref.mag,
            magerr2=ref.err,
            mag_limits_ref=ref.limits,
            method="weighted",
        )[0]
    )
    if not abs(zp - mean) <= 1e-6:  # also stops NaN
        raise PipelineError(
            f"{name}: get_zeropoint gives {zp}, the same stars here {mean}"
        )
    error = _block_error(x[k], y[k], diff, w)
    if not np.isfinite(error):
        raise PipelineValueError(
            f"{name}: no error of the zero point, a draw is without stars: {numbers}"
        )
    log.info(f"PSF zero point of {name}: {zp:.4f} +- {error:.4f} mag, {numbers}")
    calibrator = np.zeros(len(cat), bool)
    calibrator[k[kept]] = True
    return (zp, error, n[3]), share, calibrator


def magnitude(flux: np.ndarray, zp: float) -> np.ndarray:
    """Magnitudes, NaN where the flux is not positive."""
    flux = np.asarray(flux, float)
    out = np.full(len(flux), np.nan)
    ok = np.isfinite(flux) & (flux > 0)
    out[ok] = zp - 2.5 * np.log10(flux[ok])
    return out


# ------------------------------------------------------- sources of SExtractor


def _wcs(header: fits.Header) -> WCS:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header)


def read_sx(path_sources: str, path_ctab: str, header: fits.Header) -> Table:
    """
    All rows of the source list of a tile.

    Parameters
    ----------
    path_sources, path_ctab : str
        ``<tile>.sources.fits`` and the calibrated full catalog it was made from.
    header : fits.Header
        Of the tile image.

    Returns
    -------
    Table
        SX_ID, position (RA, DEC, X, Y) and its errors (POSITION_ERRORS), SX_VALID (not
        contaminated, with a magnitude), MAG_TOTAL (Kron, NaN if none).
    """
    columns = (*POSITION_ERRORS, "MAG", "CFLG", "ID")
    with named_errors(path_sources):
        d = fits.getdata(path_sources, 1)
        ra, dec, *errors, mag, cflg, ids = (
            d[c] for c in ("RA_ICRS", "DEC_ICRS", *columns)
        )
    with named_errors(path_ctab):
        g = fits.getdata(path_ctab, 2)
        full = np.column_stack([g["XWIN_IMAGE"] - 1, g["YWIN_IMAGE"] - 1])
        total = np.asarray(g["MAG_AUTO_CAL"], float)
    t = Table({"SX_ID": np.char.strip(np.asarray(ids, "U20"))})
    if len(np.unique(t["SX_ID"])) != len(t):
        raise PipelineValueError(f"{path_sources}: identifiers are not unique")
    t["RA"], t["DEC"] = np.asarray(ra, float), np.asarray(dec, float)
    t["X"], t["Y"] = _wcs(header).all_world2pix(t["RA"], t["DEC"], 0)
    for c, v in zip(columns, errors):
        t[c] = np.asarray(v, float)
    t["SX_VALID"] = ~np.asarray(cflg, bool) & np.isfinite(np.asarray(mag, float))
    if not t["SX_VALID"].any():
        raise PipelineValueError(f"{path_sources}: no valid source")
    if not (np.isfinite(t["X"]).all() and np.isfinite(t["Y"]).all()):
        raise PipelineValueError(f"{path_sources}: positions not finite")
    if len(full) == 0 or not np.isfinite(full).all():
        raise PipelineValueError(f"{path_ctab}: no sources, or positions not finite")
    dist, i = cKDTree(full).query(np.column_stack([t["X"], t["Y"]]))
    if dist.max() > WCS_PX or len(np.unique(i)) != len(t):
        raise PipelineValueError(
            f"{path_ctab}: rows do not belong to {path_sources} (up to {dist.max():.3f} "
            f"px apart)"
        )
    t["MAG_TOTAL"] = np.where(np.abs(total[i]) < MAG_NONE, total[i], np.nan)
    return t


def _match(
    a: np.ndarray, b: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mutual nearest neighbors within ``radius``; indices into a and b."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    d, ib = cKDTree(b).query(a)
    ia = cKDTree(a).query(b)[1]
    ok = (d <= radius) & (ia[ib] == np.arange(len(a)))
    return np.flatnonzero(ok), ib[ok]


def assign_sources(sx: Table, cat: Table, fwhm: float, radius: float) -> np.ndarray:
    """
    Give every valid SX source a row of the PSF catalog, one to one.

    First the mutual nearest neighbors within ``radius``: the valid SX sources before the
    others, for both the valid rows before the others. A valid SX source left over takes
    a valid row closer than ``fwhm`` that no SX source has, the closest pairs first, then
    the brighter row, then the SX identifier.

    Parameters
    ----------
    sx : Table
        See ``read_sx``.
    cat : Table
        Fitted sources. Gets the columns SX_ROW (row of ``sx``, -1 = none) and SX_MATCH
        (0 = none, 1 = same source, 2 = link).
    fwhm : float
        Of the tile (px).
    radius : float
        Match radius (px), ``TileFit.match_px``.

    Returns
    -------
    ndarray
        Rows of ``sx``: the valid sources without a row, for ``forced_rows``.
    """
    p = np.column_stack([sx["X"], sx["Y"]])
    c = np.column_stack([cat["X_TILE"], cat["Y_TILE"]])
    sx_valid, valid = np.asarray(sx["SX_VALID"], bool), np.asarray(cat["VALID"], bool)
    row, owner = np.full(len(sx), -1), np.full(len(cat), -1)
    for good in (sx_valid, ~sx_valid):
        for of in (valid, ~valid):
            left, free = (
                np.flatnonzero(good & (row < 0)),
                np.flatnonzero(of & (owner < 0)),
            )
            i, j = _match(p[left], c[free], radius)
            row[left[i]], owner[free[j]] = free[j], left[i]
    kind = np.where(owner >= 0, 1, 0).astype("i2")

    left, free = (
        np.flatnonzero(sx_valid & (row < 0)),
        np.flatnonzero(valid & (owner < 0)),
    )
    if len(left) and len(free):
        hits = cKDTree(c[free]).query_ball_point(p[left], fwhm)
        i = np.repeat(left, [len(h) for h in hits])
        j = free[np.array([k for h in hits for k in h], dtype=int)]
        dist, flux = np.hypot(*(c[j] - p[i]).T), np.asarray(cat["FLUX"], float)[j]
        for k in np.lexsort((np.asarray(sx["SX_ID"])[i], -flux, dist)):
            if row[i[k]] < 0 and owner[j[k]] < 0:
                row[i[k]], owner[j[k]], kind[j[k]] = j[k], i[k], 2
    cat["SX_ROW"], cat["SX_MATCH"] = owner, kind
    return np.flatnonzero(sx_valid & (row < 0))


# ----------------------------------------------------------------- forced rows


def _forced_table(x: np.ndarray, y: np.ndarray, block: int, **values) -> Table:
    """Forced rows; without ``values`` rows of positions where nothing can be measured."""
    n = len(x)
    empty = np.full(n, np.nan)
    columns = {"VALID": np.zeros(n, bool), "FLUX": empty, "DFLUX": empty, "SNR": empty}
    columns |= {"SUPPORT": np.zeros(n)} | dict.fromkeys((*STATISTICS, *SHAPES), empty)
    t = Table({"X_TILE": x, "Y_TILE": y, "BLOCK": np.full(n, block, dtype="i4")})
    for name, v in (columns | values).items():
        t[name] = v
    return t


@keep_output()
def _forced_block(
    b: Block, x: np.ndarray, y: np.ndarray, k_sigma: float, path_images: str
) -> Table:
    """Flux of a PSF at fixed tile positions in the core of a block, in a worker."""
    win = read_window(b)
    if not win.good.any():
        return _forced_table(x, y, b.number)
    psf, w = window_psf(b, win), win.isig(k_sigma)
    sl = np.s_[b.y0 : b.y0 + SIZE, b.x0 : b.x0 + SIZE]
    with named_errors(path_images), fits.open(path_images, memmap=True) as f:
        model, sky = (np.asarray(h.section[sl], "f4") for h in f[:2])
    residual, half = win.image - sky - model, STAMP // 2
    yw, xw = y - b.y0, x - b.x0
    i, j = np.round(yw).astype(int), np.round(xw).astype(int)
    p = np.asarray(psf(yw, xw, stampsz=STAMP), dtype=float)

    def stamps(image: np.ndarray) -> np.ndarray:
        padded = np.pad(image, half)
        cut = [padded[a : a + STAMP, c : c + STAMP] for a, c in zip(i, j)]
        return np.array(cut, dtype=float)

    def total(*factors: np.ndarray) -> np.ndarray:
        return np.prod(factors, axis=0).sum(axis=(1, 2))

    r, ws = stamps(residual), stamps(w)
    v = ws**2
    pp, pr = total(v, p, p), total(v, p, r)
    with np.errstate(divide="ignore", invalid="ignore"):
        flux, dflux = pr / pp, 1 / np.sqrt(pp)
    bad = ~np.isfinite(flux) | ~np.isfinite(dflux)  # no good pixel under the PSF
    # numbers of the source as crowdsource makes them at the end of a fit; the light of
    # the source is still in the residual, its neighbors are not
    fitted = np.where(bad, 0, flux)
    star = fitted[:, None, None] * p
    stats = cb.compute_stats(
        yw - i, xw - j, (r, stamps(win.image - sky), star, ws, star), fitted
    )
    stats = {
        c: np.where(bad, np.nan, np.asarray(stats[f"{c.lower()}_b0"], float))
        for c in STATISTICS
    }
    shapes = source_shapes(r, star, v > 0, yw - i, xw - j, _TILE[0].fwhm)
    flux[bad] = dflux[bad] = np.nan
    support = total(p, v > 0) / p.sum(axis=(1, 2))
    return _forced_table(
        x,
        y,
        b.number,
        VALID=(flux > 0) & (w[i, j] > 0) & (support >= SUPPORT_MIN),
        FLUX=flux,
        DFLUX=dflux,
        SNR=flux / dflux,
        SUPPORT=support,
        **stats,
        **dict(zip(SHAPES, shapes, strict=True)),
    )


def forced_rows(
    fit: TileFit, x: np.ndarray, y: np.ndarray, k_sigma: float, path_images: str
) -> Table:
    """
    PSF flux at fixed positions on tile - sky - model.

    Parameters
    ----------
    fit : TileFit
        The fit of the tile, with its processes running.
    x, y : ndarray
        Tile positions (px).
    k_sigma : float
        Noise scale of the fit.
    path_images : str
        Model and sky written by ``TileFit.fit``.

    Returns
    -------
    Table
        X_TILE, Y_TILE, BLOCK, VALID, FLUX, DFLUX, SNR, SUPPORT, STATISTICS and
        SHAPES, one row per position in the order given; fluxes and statistics are NaN
        where no good pixel is under the PSF.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    with named_errors(path_images), fits.open(path_images) as f:
        shapes = [f[0].shape, f["SKY"].shape]
        if shapes != [fit.tile.shape] * 2:
            raise PipelineValueError(f"images of {shapes}, not {fit.tile.shape}")
    if len(x) == 0:
        return _forced_table(x, y, 0)
    rows = {b.number: np.flatnonzero(b.in_core(x, y)) for b in fit.blocks}
    if sum(len(k) for k in rows.values()) != len(x):
        raise PipelineValueError(f"{fit.tile.path_tile}: forced positions off the tile")
    jobs = {
        b.number: (b, x[rows[b.number]], y[rows[b.number]], k_sigma, path_images)
        for b in fit.blocks
        if len(rows[b.number])
    }
    done = dict(fit.run(_forced_block, jobs, "PSF forced rows"))
    numbers = sorted(done)
    out = vstack([done[n] for n in numbers], metadata_conflicts="silent")
    return out[np.argsort(np.concatenate([rows[n] for n in numbers]))]

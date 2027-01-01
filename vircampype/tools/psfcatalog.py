"""Catalog of the tile PSF photometry (4.0): ``<tile>.psf.sources.fits``.

All rows of the fit in the layout of an ESO source list, with

- the error model. The formal errors are for the noise around the source (``psffit``).
  MAGERR is the formal error times FLUX_SCALE, measured in H and used for all bands, and
  the photometric error floor. The position error is the covariance of the fit in x and
  y, turned to the sky with the CD matrix, times the square of a scale, and an
  astrometric floor; scale and floor are measured on every tile against Gaia, see
  ``calibrate_positions``;
- HALO, how bright the halo of the brightest star nearby is, see ``halo_level``;
- QFLG, the only flag, see ``quality_flag``.
"""

import logging
import os
import shutil
from dataclasses import dataclass

import numpy as np
from astropy.coordinates import SkyCoord, angular_separation
from astropy.io import fits
from astropy.table import QTable, Table
from astropy.time import Time

from vircampype.external.crowdsource import CSCOMMIT
from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.miscellaneous import skycoord2visionsid
from vircampype.tools.photometry import check_error_floor
from vircampype.tools.productmeta import set_cards
from vircampype.tools.psffit import SHAPES
from vircampype.tools.psfinputs import (
    PsfInputs,
    named_errors,
    pixel_scale,
    positive_card,
    read_band,
    replacing,
)
from vircampype.tools.psfmix import mix_id
from vircampype.tools.psfrows import (
    FLUX_SCALE,
    ISO_SHARE,
    MIN_CALIBRATORS,
    ZP_SUPPORT,
    Reference,
    _wcs,
    magnitude,
)
from vircampype.tools.psfwing import R_NEAR, Wing
from vircampype.tools.sdpcheck import verify_checksums
from vircampype.tools.tabletools import (
    SOURCE_COLUMNS,
    estimate_astrms_floor,
    quality_grade,
    write_source_list,
)
from vircampype.tools.wcstools import gaia_refscatter

log = logging.getLogger(__name__)

__all__ = [
    "PSF_COLUMNS",
    "PositionErrors",
    "build_catalog",
    "calibrate_positions",
    "check_catalog",
    "check_inputs",
    "halo_level",
    "limiting_magnitude",
    "magnitude_errors",
    "photometric_floor",
    "quality_flag",
    "refresh_catalog",
    "write_catalog",
]

ERROR_MODEL = 5  # version, raised with every change of the errors or their scales
# Position errors against Gaia, see calibrate_positions. The defaults, for a tile with too
# few stars, are the medians of four tiles in H and Ks with a seeing of 0.6 to 1.05 arcsec.
POS_SCALE, POS_FLOOR = 1.03, (3.5, 4.4, 0.0)  # mas in RA cos(Dec), Dec; correlation
FLOOR_SIGMA = 2.0  # mas, largest formal error of the stars of the floor
FLOOR_STARS, SCALE_STARS = 30, 200
SCALE_FLOORS = 2.0  # smallest formal error of the stars of the scale, in floors
POS_ITER = 20
SCALE_LIMITS = 0.5, 2.0  # a scale outside is not believed
CORR_MAX = 0.95  # of the floor, as for the SX list
# mag, of MAGERR. H: scatter of bright isolated stars in two tiles of the same field,
# 14.0 +- 0.2 mmag. J, Ks: not measured, the floor of the SX list
PHOT_FLOOR = {"J": 0.01, "H": 0.014, "Ks": 0.01}
MAG_SNR = 2.5 / np.log(10)
FLAGS = "ABCDEHX"  # QFLG
HALO_MAX = 1.0  # QFLG H from here: the halo is as bright as the noise of the sky
SPREAD_MAX = 0.01  # QFLG E above; 20 times the scatter of stars
LIMIT_SNR = 5, 20  # of the stars of the limiting magnitude
IMAGE_CARDS = ("PHOTSYS", "PSF_FWHM", "ELLIPTIC")  # of the tile, copied to the table
STATISTICS = ("RCHI2", "FRACFLUX", "SPREAD_MODEL", "DSPREAD_MODEL")  # of crowdsource

PHOTIERR_COMMENT = "Internal photometric error (mag)"

_AS_SX = {c[0]: c for c in SOURCE_COLUMNS}


def _like_sx(name: str, comment: str | None = None) -> tuple:
    c = _AS_SX[name]
    return c if comment is None else (*c[:4], comment, c[5])


# (name, tform, unit, ucd, comment, disp) as SOURCE_COLUMNS
PSF_COLUMNS = (
    _like_sx("ID"),
    _like_sx("RA_ICRS"),
    _like_sx("DEC_ICRS"),
    _like_sx("RAERR"),
    _like_sx("DECERR"),
    _like_sx("RADECCORR"),
    _like_sx("ERRMAJ"),
    _like_sx("ERRMIN"),
    _like_sx("ERRPA"),
    _like_sx("MAG", "PSF magnitude (Vega)"),
    _like_sx("MAGERR", "Repeat error of MAG, with the error floor PHOTIERR"),
    ("SNR", "E", "", "stat.snr", "Flux over its error, without error floor", "F10.2"),
    _like_sx("QFLG", "X unusable, H halo of a star, E extended, else A-D by MAGERR"),
    (
        "HALO",
        "E",
        "",
        "phot.flux.sb;arith.ratio",
        "Largest halo of a bright star here over the noise of a sky pixel",
        "E10.3",
    ),
    ("SX_ID", "20A", "", "meta.id.cross", "ID in the SExtractor source list", None),
    (
        "SX_MATCH",
        "I",
        "",
        "meta.code",
        "SX_ID: 0 none, 1 same position (0.3 arcsec), 2 near (within FWHM)",
        "I3",
    ),
    ("SX_SEP", "E", "arcsec", "pos.angDistance", "Distance to the SX position", "F6.3"),
    (
        "SX_MAGTOT",
        "E",
        "mag",
        "phot.mag;em.IR.{band}",
        "SExtractor total magnitude (Kron, Vega), for extended sources",
        "F8.4",
    ),
    (
        "SUPPORT",
        "E",
        "",
        "stat.value",
        "Share of the PSF (19 x 19 px) on usable pixels",
        "F6.3",
    ),
    (
        "FRACFLUX",
        "E",
        "",
        "phot.flux;arith.ratio",
        "Flux of the source over all light under the PSF, not 0-1 in noise",
        "F7.4",
    ),
    (
        "RCHI2",
        "E",
        "",
        "stat.fit.chi2",
        "PSF-weighted mean of (residual / noise)^2",
        "F9.3",
    ),
    (
        "SPREAD_MODEL",
        "E",
        "",
        "src.morph.param",
        "Star/galaxy measure: 0 = star, > 0 = extended",
        "F8.5",
    ),
    (
        "SPREADERR",
        "E",
        "",
        "stat.error;src.morph.param",
        "Error of SPREAD_MODEL",
        "F8.5",
    ),
    _like_sx("FWHM", "Gaussian-equivalent FWHM of the component, neighbors subtracted"),
    _like_sx(
        "ELLIPTICITY", "1 - b/a of the component from moments, neighbors subtracted"
    ),
    _like_sx("MJD"),
    _like_sx("EXPTIME"),
    _like_sx("SURVEY"),
)


# ---------------------------------------------------------------------- inputs


def check_inputs(path_tile: str, reference: Reference, law: Wing) -> None:
    """Stops before the fit for what would stop ``zero_point``, ``build_catalog`` or
    ``write_catalog`` after it, as far as it does not depend on the fitted rows: cards of
    the tile, the number of 2MASS stars with an error, and the inputs of HALO."""
    name, header = os.path.basename(path_tile), fits.getheader(path_tile)
    if missing := [c for c in IMAGE_CARDS if c not in header]:
        raise PipelineValueError(f"{path_tile}: no card {', '.join(missing)}")
    low, high = reference.limits
    good = np.isfinite(reference.err) & (reference.err > 0)
    n = int((good & (reference.mag >= low) & (reference.mag <= high)).sum())
    if n < MIN_CALIBRATORS:
        raise PipelineValueError(
            f"{name}: zero point needs {MIN_CALIBRATORS} stars, 2MASS has {n} with an "
            f"error at {low}-{high} mag"
        )
    halo_level(name, Table({"X_TILE": [], "Y_TILE": []}), header, reference, 0.0, law)


# ---------------------------------------------------------------------- errors


def photometric_floor(floor: float | None, band: str) -> float:
    """Photometric error floor (mag): that of the setup, or without one that of the
    band."""
    if floor is None:
        return PHOT_FLOOR[band]
    check_error_floor(floor, "psf_photometric_error_floor")
    return floor


def magnitude_errors(snr: np.ndarray, floor: float) -> np.ndarray:
    """
    MAGERR as the catalog has it (float32, QFLG is its grade), NaN without a positive
    S/N.

    Parameters
    ----------
    snr : ndarray
        The column SNR as published (float32): a refresh with another floor starts from
        the file and must give the same.
    floor : float
        Photometric error floor (mag).
    """
    snr = np.asarray(snr, dtype=float)
    check_error_floor(floor, "psf_photometric_error_floor")
    err = np.full(len(snr), np.nan)
    ok = np.isfinite(snr) & (snr > 0)
    err[ok] = np.hypot(MAG_SNR / snr[ok], floor)
    return err.astype("f4")


@dataclass(frozen=True)
class PositionErrors:
    """Scale of the formal position errors of a tile and the astrometric floor."""

    scale: float
    floor: tuple[float, float, float]  # RA cos(Dec), Dec (mas), correlation
    n_scale: int  # stars of the scale, 0: POS_SCALE
    n_floor: int  # stars of the floor, 0: POS_FLOOR


def _covariance(dx, dy, corr, cd: np.ndarray) -> np.ndarray:
    """
    Covariance of the positions on the sky, C = J P J^T, P that of x and y.

    Parameters
    ----------
    dx, dy, corr : ndarray
        Errors (px) in x and y, not finite: none; their correlation.
    cd : ndarray
        CD matrix (deg / px).

    Returns
    -------
    ndarray
        Var(RA cos Dec), Var(Dec), Cov (mas^2), shape (3, n).
    """
    (j11, j12), (j21, j22) = np.asarray(cd, float) * 3.6e6  # mas / px
    dx, dy, corr = (np.asarray(v, float) for v in (dx, dy, corr))
    ok = np.isfinite(dx) & np.isfinite(dy)
    dx, dy = np.where(ok, dx, np.nan), np.where(ok, dy, np.nan)
    xx, yy, xy = dx**2, dy**2, corr * dx * dy
    return np.array(
        [
            j11**2 * xx + j12**2 * yy + 2 * j11 * j12 * xy,
            j21**2 * xx + j22**2 * yy + 2 * j21 * j22 * xy,
            j11 * j21 * xx + j12 * j22 * yy + (j11 * j22 + j12 * j21) * xy,
        ]
    )


def _with_floor(cov: np.ndarray, scale: float, floor) -> np.ndarray:
    a1, a2, r = floor
    return scale**2 * cov + np.array([a1**2, a2**2, r * a1 * a2])[:, None]


def calibrate_positions(
    name: str,
    rows: Table,
    header: fits.Header,
    share: np.ndarray,
    gaia: tuple[SkyCoord, np.ndarray, np.ndarray],
) -> PositionErrors:
    """
    Scale and floor of the position errors of a tile, from PSF minus Gaia positions of
    isolated valid stars.

    The floor is what the scatter of the bright stars has in excess of their errors and
    those of Gaia, as for the SX list (``estimate_astrms_floor``). The scale makes the
    robust width of (difference / error) of the faint stars 1. Each needs the other, so
    both are repeated until they stay. Without enough stars for one of them it keeps its
    default; if the result does not settle or is not plausible, both do.

    The errors of Gaia are those of the master at its epoch plus the proper-motion error
    over the time to the epoch of the row. The covariance of the two is not known here:
    exact for a master at the epoch of Gaia, and good for rows within about a year of
    the epoch of a moved master.

    Parameters
    ----------
    name : str
        Tile, for the log.
    rows : Table
        ``TileFit.fit``.
    header : fits.Header
        Of the tile image.
    share : ndarray
        Neighbor share of the rows, see ``zero_point``.
    gaia : tuple[SkyCoord, ndarray, ndarray]
        ``psfqc.read_gaia``.
    """
    cov = _covariance(
        *(rows[c] for c in ("DX", "DY", "XYCORR")), _wcs(header).pixel_scale_matrix
    )
    use = np.asarray(rows["VALID"], bool) & (np.asarray(rows["SUPPORT"]) > ZP_SUPPORT)
    use &= (share < ISO_SHARE) & np.isfinite(cov).all(axis=0)
    ra, dec, mjd = (np.asarray(rows[c], float) for c in ("RA", "DEC", "MJD"))
    match = gaia_refscatter(ra, dec, mjd, ~use, np.zeros(len(ra)), gaia[0])
    row, star = match["rows"], match["reference"]
    # Gaia moved from the epoch of its position errors to that of the source
    years = (Time(mjd[row], format="mjd") - gaia[0].obstime).to_value("yr")
    var = gaia[1][:, star] ** 2 + (gaia[2][:, star] * years) ** 2
    diff, cov = np.array([match["dx"], match["dy"]]), cov[:, row]
    known = np.isfinite(var).all(axis=0)
    diff, var, cov = diff[:, known], var[:, known], cov[:, known]
    formal = np.sqrt(cov[:2].max(axis=0))  # of the worse axis

    # The stars of each are fixed, so that the repeats cannot jump between two answers
    bright = POS_SCALE * formal < FLOOR_SIGMA
    faint = POS_SCALE * formal > SCALE_FLOORS * max(POS_FLOOR[:2])
    n_floor = int(bright.sum()) if bright.sum() >= FLOOR_STARS else 0
    n_scale = int(faint.sum()) if faint.sum() >= SCALE_STARS else 0
    # a common shift is no error of the single star (the floor takes it out itself)
    shifted = diff[:, faint]
    if n_scale:
        shifted = shifted - np.median(shifted, axis=1, keepdims=True)
    scale, floor, same = POS_SCALE, POS_FLOOR, False
    for _ in range(POS_ITER):
        before = scale, *floor
        if n_floor:
            a1, a2, r, n_floor = estimate_astrms_floor(
                *diff[:, bright], *(scale**2 * cov[:, bright]), *var[:, bright]
            )
            floor = a1, a2, float(np.clip(r, -CORR_MAX, CORR_MAX))
        if n_scale:
            total = _with_floor(cov[:, faint], scale, floor)[:2] + var[:, faint]
            scale *= 1.4826 * float(np.median(np.abs(shifted / np.sqrt(total))))
        same = np.allclose((scale, *floor), before, rtol=1e-4, atol=1e-4)
        if same:
            break
    low, high = SCALE_LIMITS
    enough = n_floor == 0 or n_floor >= FLOOR_STARS  # after the clipping
    if not (same and enough and low <= scale <= high and min(floor[:2]) > 0):
        log.warning(
            f"PSF positions of {name} against Gaia: no usable scale and floor of the "
            f"errors (scale {scale:.3g}, floor {floor[0]:.3g} and {floor[1]:.3g} mas "
            f"from {n_scale} and {n_floor} stars), the defaults are taken"
        )
        scale, floor, n_scale, n_floor = POS_SCALE, POS_FLOOR, 0, 0
    a1, a2, r = floor
    log.info(
        f"PSF positions of {name} against Gaia, {diff.shape[1]} isolated stars: scale of "
        f"the errors {scale:.3f} ({f'{n_scale} stars' if n_scale else 'default'}), floor "
        f"{a1:.2f} and {a2:.2f} mas, correlation {r:.2f} "
        f"({f'{n_floor} stars' if n_floor else 'default'})"
    )
    return PositionErrors(scale, floor, n_scale, n_floor)


def _position_errors(cov: np.ndarray) -> dict[str, np.ndarray]:
    """The columns of a covariance; the ellipse as in ``detections_to_sources``."""
    ra, dec, both = cov
    disc = np.sqrt((dec - ra) ** 2 + 4 * both**2)
    angle = np.degrees(0.5 * np.arctan2(2 * both, dec - ra))
    return {
        "RAERR": np.sqrt(ra),
        "DECERR": np.sqrt(dec),
        "RADECCORR": both / np.sqrt(ra * dec),
        "ERRMAJ": np.sqrt((ra + dec + disc) / 2),
        "ERRMIN": np.sqrt(np.maximum(0.0, (ra + dec - disc) / 2)),
        "ERRPA": np.where(angle < 0, angle + 180, angle),
    }


# ----------------------------------------------------------------------- flag


def halo_level(
    name: str,
    rows: Table,
    header: fits.Header,
    reference: Reference,
    zp: float,
    law: Wing,
) -> np.ndarray:
    """
    HALO: the largest surface brightness of a bright star at every position, in units of
    the noise of a sky pixel (BACKSIG): 10^(-0.4 (m - zp)) S(r) / BACKSIG.

    Parameters
    ----------
    name : str
        Tile, for errors.
    rows : Table
        Positions X_TILE, Y_TILE (px).
    header : fits.Header
        Of the tile image.
    reference : Reference
        Its bright stars: all of 2MASS brighter than the limit of the calibration.
    zp : float
        Zero point of the PSF fluxes.
    law : Wing
        S, the wing law of the tile (``PsfMix.tile_law``), taken constant inside R_NEAR.
    """
    if not np.isfinite(zp):
        raise PipelineValueError(f"{name}: zero point {zp}")
    x, y = (np.asarray(rows[c], float) for c in ("X_TILE", "Y_TILE"))
    sky, noise = reference.bright_sky, positive_card(header, "BACKSIG", name)
    xs, ys = _wcs(header).all_world2pix(sky.ra.deg, sky.dec.deg, 0)
    lost = ~(np.isfinite(xs) & np.isfinite(ys))
    if lost.any():
        raise PipelineValueError(
            f"{name}: {lost.sum()} bright 2MASS stars without a position on the grid of "
            f"the tile"
        )
    flux, level = 10 ** (-0.4 * (reference.bright_mag - zp)), np.zeros(len(x))
    # beyond its table (r >= last) the law is one power law, and the star with the smallest
    # r^2 flux^(2 / slope) is the brightest: no logarithms for these many pairs
    last, outer = law.r[-1], np.full(len(x), np.inf)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        weight = flux ** (2 / law.slope)
    for a, b, f, w in zip(xs, ys, flux, weight, strict=True):
        r2 = (x - a) ** 2 + (y - b) ** 2
        # a flat slope can bring r^2 w out of the range of a float: the law for all rows
        safe = 1e-200 < w < 1e200
        near = np.flatnonzero(r2 < max(last, R_NEAR) ** 2) if safe else slice(None)
        r = np.maximum(np.sqrt(r2[near]), R_NEAR)
        level[near] = np.maximum(level[near], f * law(r))
        if safe:
            r2[near] = np.inf
            np.minimum(outer, r2 * w, out=outer)
    level = np.maximum(level, law.s[-1] * (np.sqrt(outer) / last) ** law.slope) / noise
    with np.errstate(over="ignore"):
        stored = level.astype("f4")  # as in the catalog
    if bad := (~np.isfinite(stored)).sum():
        raise PipelineValueError(f"{name}: HALO of {bad} rows not finite")
    return level


def quality_flag(
    magerr: np.ndarray, usable: np.ndarray, halo: np.ndarray, spread: np.ndarray
) -> np.ndarray:
    """QFLG, the first that applies: X not usable, H in the halo of a bright star, E
    extended, A to D the grades of the SX list by MAGERR."""
    flag = quality_grade(magerr, ~usable)
    flag[usable & (spread > SPREAD_MAX)] = "E"
    flag[usable & (halo >= HALO_MAX)] = "H"
    return flag


# --------------------------------------------------------------------- catalog


def build_catalog(
    rows: Table,
    sx: Table,
    inputs: PsfInputs,
    positions: PositionErrors,
    reference: Reference,
    law: Wing,
    zp: float,
    floor: float,
    survey: str,
) -> QTable:
    """
    The published columns, one row for every row of the fit in the same order.

    Parameters
    ----------
    rows : Table
        ``TileFit.fit`` after ``assign_sources``.
    sx : Table
        ``read_sx``.
    inputs : PsfInputs
        Of the tile.
    positions : PositionErrors
        ``calibrate_positions``.
    reference, law
        See ``halo_level``.
    zp : float
        Zero point of the PSF fluxes.
    floor : float
        Photometric error floor (mag).
    survey : str
        Name of the survey.

    Returns
    -------
    QTable
        Table with the columns of PSF_COLUMNS.
    """
    name = os.path.basename(inputs.path_tile)
    ra, dec = (np.asarray(rows[c], float) for c in ("RA", "DEC"))
    if not (np.isfinite(ra).all() and np.isfinite(dec).all()):
        raise PipelineValueError(f"{name}: rows without a position")

    out = QTable()
    out["ID"] = skycoord2visionsid(SkyCoord(ra, dec, unit="deg"))
    if len(np.unique(out["ID"])) != len(out):
        ids, n = np.unique(out["ID"], return_counts=True)
        raise PipelineValueError(
            f"{name}: {(n > 1).sum()} IDs not unique, e.g. {ids[n > 1][:5].tolist()}"
        )
    out["RA_ICRS"], out["DEC_ICRS"] = ra, dec

    out["MJD"], out["EXPTIME"] = rows["MJD"], rows["EXPTIME"]
    usable = np.asarray(rows["VALID"], bool)

    header = fits.getheader(inputs.path_tile)
    cd = _wcs(header).pixel_scale_matrix
    cov = _covariance(*(rows[c] for c in ("DX", "DY", "XYCORR")), cd)
    cov = _with_floor(cov, positions.scale, positions.floor)
    definite = (cov[0] > 0) & (cov[1] > 0) & (cov[0] * cov[1] > cov[2] ** 2)
    if (usable & ~definite).any():
        raise PipelineValueError(
            f"{name}: {(usable & ~definite).sum()} usable rows without a legal position "
            f"error"
        )
    for c, v in _position_errors(np.where(definite, cov, np.nan)).items():
        out[c] = v.astype("f4")

    flux, dflux = (np.asarray(rows[c], float) for c in ("FLUX", "DFLUX"))
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(
            np.isfinite(dflux) & (dflux > 0), flux / (FLUX_SCALE * dflux), np.nan
        )
    out["MAG"] = magnitude(flux, zp).astype("f4")
    snr = snr.astype("f4")
    err = magnitude_errors(snr, floor)
    out["MAGERR"], out["SNR"] = err, snr
    for c in ("MAG", "MAGERR"):
        if (usable & ~np.isfinite(out[c])).any():
            raise PipelineValueError(f"{name}: usable rows without {c}")

    row = np.asarray(rows["SX_ROW"])
    has = row >= 0
    of = sx[row[has]]
    out["SX_ID"] = np.zeros(len(out), dtype=np.asarray(sx["SX_ID"]).dtype)
    out["SX_ID"][has] = of["SX_ID"]
    out["SX_MATCH"] = np.asarray(rows["SX_MATCH"], "i2")
    here, there = (ra[has], dec[has]), (np.asarray(of[c]) for c in ("RA", "DEC"))
    sep = angular_separation(*(np.radians(v) for v in (*here, *there)))
    for c in ("SX_SEP", "SX_MAGTOT"):
        out[c] = np.full(len(out), np.nan, "f4")
    out["SX_SEP"][has] = np.degrees(sep) * 3600
    out["SX_MAGTOT"][has] = of["MAG_TOTAL"]
    out["SUPPORT"] = np.asarray(rows["SUPPORT"], "f4")
    measured = out["SUPPORT"] > 0  # else crowdsource writes 0
    for c in STATISTICS:
        v = np.where(measured, np.asarray(rows[c], float), np.nan)
        out["SPREADERR" if c == "DSPREAD_MODEL" else c] = v.astype("f4")
    for c, unit in zip(SHAPES, (pixel_scale(header), 1), strict=True):  # arcsec / px
        v = np.where(usable, np.asarray(rows[c], float) * unit, np.nan)
        out[c] = v.astype("f4")
    out["SURVEY"] = np.full(len(out), survey, dtype="U10")

    halo = halo_level(name, rows, header, reference, zp, law)
    out["HALO"] = halo.astype("f4")
    out["QFLG"] = quality_flag(err, usable, out["HALO"], out["SPREAD_MODEL"])
    letters = {k: int((out["QFLG"] == k).sum()) for k in FLAGS}
    log.info(
        f"PSF catalog of {name}: {len(out)} rows, QFLG {letters}, "
        f"{(~definite).sum()} without a position error"
    )
    n = [int((out["SX_MATCH"] == k).sum()) for k in range(3)]
    linked = np.isin(np.arange(len(sx)), row)
    log.info(
        f"PSF catalog of {name}: {n[1]} rows are also SX sources, {n[2]} linked to a near "
        f"one, {n[0]} not in SX; {(np.asarray(sx['SX_VALID']) & ~linked).sum()} valid SX "
        f"sources without a row"
    )
    return out[[c[0] for c in PSF_COLUMNS]]


def limiting_magnitude(name: str, catalog: Table, share: np.ndarray) -> float:
    """
    Magnitude (Vega) at which an isolated star has S/N 5, over the tile as a whole.

    Near the limit the noise is that of the sky, S/N is proportional to the flux, and
    every star with S/N s tells it: MAG + 2.5 log10(s / 5). This is the median of the
    isolated stars with S/N 5 to 20. The magnitude where the median S/N of the stars in
    the catalog falls to 5 would be too faint: near the limit only those with a noise
    below the average are found. Without error floor, so a refresh does not change it.

    Parameters
    ----------
    name : str
        Tile, for errors.
    catalog : Table
        ``build_catalog``.
    share : ndarray
        Neighbor share of the rows, see ``zero_point``.
    """
    mag, snr = (np.asarray(catalog[c], float) for c in ("MAG", "SNR"))
    use = np.isin(np.asarray(catalog["QFLG"]), list("ABCD")) & (share < ISO_SHARE)
    use &= np.asarray(catalog["SUPPORT"]) > ZP_SUPPORT
    use &= (snr >= LIMIT_SNR[0]) & (snr < LIMIT_SNR[1])
    if not use.any():
        low, high = LIMIT_SNR
        raise PipelineValueError(f"{name}: no isolated star with S/N {low} to {high}")
    return float(np.median(mag[use] + 2.5 * np.log10(snr[use] / 5)))


def write_catalog(
    path: str,
    catalog: QTable,
    inputs: PsfInputs,
    floor: float,
    limits: tuple[float, float],
    zero_point: tuple[float, float, int],
    k_sigma: float,
    mix_id: str,
    wing_radius: float,
    positions: PositionErrors,
    mag5: float,
) -> None:
    """
    Write the catalog under a temporary name and move it into place.

    Parameters
    ----------
    path : str
        Output, replaced if there.
    catalog : QTable
        ``build_catalog``.
    inputs : PsfInputs
        Of the tile.
    floor : float
        Photometric error floor (mag).
    limits : tuple[float, float]
        2MASS magnitudes of the zero point (``Reference.limits``).
    zero_point : tuple[float, float, int]
        Zero point of the PSF fluxes, its error, number of stars.
    k_sigma : float
        Noise of the detection over that of the weight map.
    mix_id : str
        Identity of the kept file.
    wing_radius : float
        Radius (px) out to which its wing law of the tile is measured.
    positions : PositionErrors
        ``calibrate_positions``.
    mag5 : float
        ``limiting_magnitude``.
    """
    zp, zp_err, n = zero_point
    source = "GAIA" if positions.n_floor else "DEFAULT"
    cards = [
        ("REFMAGLO", limits[0], "2MASS bright limit of PSFZP (mag)"),
        ("REFMAGHI", limits[1], "2MASS faint limit of PSFZP (mag)"),
        ("PSFZP", zp, "Zero point of the PSF fluxes (Vega mag)"),
        ("PSFZPERR", zp_err, "Uncertainty of PSFZP (mag)"),
        ("PSFNZP", n, "Number of stars of PSFZP"),
        ("PSFMAG5", mag5, "S/N 5 of an isolated star in PSF fit (Vega mag)"),
        ("PSFERRV", ERROR_MODEL, "Version of the error model"),
        ("PSFFSCAL", FLUX_SCALE, "Scale of the formal flux errors"),
        ("PSFKSIG", k_sigma, "Detection noise over noise of the weight map"),
        ("PSFMIXID", mix_id, ""),
        ("PSFWINGR", wing_radius, "PSF wings measured to this radius (px)"),
        ("CSCOMMIT", CSCOMMIT, "crowdsource version"),
        ("PSFPSCAL", positions.scale, "Scale of the formal position errors"),
        ("PSFNPSCL", positions.n_scale, "Gaia stars of PSFPSCAL, 0: default value"),
        ("ASTRFLRA", positions.floor[0], "Astrometric floor in RA cos(Dec) (mas)"),
        ("ASTRFLDE", positions.floor[1], "Astrometric floor in Dec (mas)"),
        ("ASTRFLCO", positions.floor[2], "Correlation of the astrometric floor"),
        ("ASTRFLN", positions.n_floor, "Gaia stars of the floor, 0: default value"),
        ("ASTRFSRC", source, "Origin of the astrometric error floor"),
    ]
    with replacing(path) as tmp:
        write_source_list(
            catalog,
            tmp,
            os.path.basename(inputs.path_tile),
            fits.getheader(inputs.path_tile),
            inputs.band,
            [("PHOTIERR", float(floor), PHOTIERR_COMMENT)],
            cards,
            columns=PSF_COLUMNS,
            image_cards=IMAGE_CARDS,
        )
    log.info(f"Written: {path}")


def check_catalog(path: str, path_tile: str, path_mix: str, path_qc: str) -> None:
    """
    Stops if a catalog that the status calls finished is missing or damaged, is not a PSF
    catalog of this version (e.g. the SExtractor source list under its name), or is of
    another tile or another kept file, and the same for the file of its plots
    (``psfqc.write_residuals``): then the fit has to be made again.
    """
    tile, mix = os.path.basename(path_tile), mix_id(path_mix)
    with named_errors(path):
        with fits.open(path) as hdul:
            primary, table = (hdu.header for hdu in hdul[:2])
            columns = getattr(hdul[1], "columns", None)
        names = tuple(columns.names) if columns else ()
        found = names, primary.get("PROV1"), table.get("PSFERRV"), table.get("PSFMIXID")
        expected = tuple(c[0] for c in PSF_COLUMNS), tile, ERROR_MODEL, mix
        what = "columns", "tile (PROV1)", "error model (PSFERRV)", "PSF mix (PSFMIXID)"
        bad = [f"other {w}" for w, a, b in zip(what, found, expected) if a != b]
        if not bad and (problems := verify_checksums(path)):
            raise PipelineValueError("; ".join(problems))
    qc = os.path.basename(path_qc)
    if not os.path.isfile(path_qc):
        bad.append(f"no {qc}")
    else:
        with named_errors(path_qc), fits.open(path_qc) as hdul:
            header = hdul[0].header
            n = hdul["ROWS"].header["NAXIS2"] if "ROWS" in hdul else None
        found = header.get("PROV1"), header.get("PSFMIXID"), n
        expected = tile, mix, table["NAXIS2"]
        what = "tile (PROV1)", "PSF mix (PSFMIXID)", "number of rows"
        bad += [
            f"{qc} of another {w}" for w, a, b in zip(what, found, expected) if a != b
        ]
    if bad:
        raise PipelineValueError(
            f"{path}: not the PSF catalog of this tile and fit ({', '.join(bad)}): reset "
            f"the run from 'psf_photometry_tile'"
        )


def refresh_catalog(path: str, floor: float | None) -> None:
    """
    Bring the error model of a finished catalog up to date for another photometric error
    floor: PHOTIERR, MAGERR and the grades of QFLG. All else stays. All comes from the
    columns of the file, so that a repeated refresh gives the same.

    Only the two columns and the card are written, into a copy of the file, so that no
    card or other column can change, whatever the version of astropy. Another floor and
    back gives the same data, cards and values. CHECKSUM and DATASUM are removed;
    ``finalize_files`` writes new ones, and a new DATE.

    Parameters
    ----------
    path : str
        Catalog, replaced under the same name.
    floor : float | None
        Photometric error floor (mag), None: that of the band, see ``photometric_floor``.
    """
    with replacing(path) as tmp, named_errors(path):
        with fits.open(path, memmap=False) as hdul:
            if problems := verify_checksums(path):
                raise PipelineValueError("; ".join(problems))
            data, start = hdul[1].data, hdul.fileinfo(1)["datLoc"]
            if other := set(data["QFLG"]) - set(FLAGS):
                raise PipelineValueError(f"QFLG {sorted(other)}, not one of {FLAGS}")
            usable = data["QFLG"] != "X"
            if (version := hdul[1].header.get("PSFERRV")) != ERROR_MODEL:
                raise PipelineValueError(
                    f"error model {version} (PSFERRV), this version has {ERROR_MODEL}: "
                    f"build the catalog again"
                )
            floor = photometric_floor(floor, read_band(hdul[0].header, path))
            err = magnitude_errors(data["SNR"], floor)
            if bad := (usable & ~np.isfinite(err)).sum():
                raise PipelineValueError(f"{bad} usable rows without a positive SNR")
            flag = quality_flag(err, usable, data["HALO"], data["SPREAD_MODEL"])
            dtype, n = data.dtype, len(data)
            # the bytes of the file, as write_catalog makes them: no scaled columns
            stored = dtype.itemsize == hdul[1].header["NAXIS1"]
            if not (stored and dtype["MAGERR"] == ">f4" and dtype["QFLG"] == "S1"):
                raise PipelineValueError("MAGERR, QFLG or the rows not as written")
        shutil.copyfile(path, tmp)
        table = np.memmap(tmp, dtype, mode="r+", offset=start, shape=n)
        table["MAGERR"], table["QFLG"] = err, flag
        table.flush()
        del table
        set_cards(tmp, [("PHOTIERR", float(floor), PHOTIERR_COMMENT)])
    log.info(f"Refreshed: {path}, floor {floor:g} mag")

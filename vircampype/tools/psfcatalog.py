"""Catalog of the tile PSF photometry (4.0): ``<tile>.psf.sources.fits``.

All rows of the fit in the layout of an ESO source list, with

- the error model. The formal errors are for the noise around the source (``psffit``).
  MAGERR is the formal error times FLUX_SCALE and the photometric error floor. The
  position error is the formal error in x and y times POS_SCALE, turned to the sky with
  the CD matrix, and the astrometric floor (against Gaia) of the nearest SX row. Both
  scales were measured in H and are used for all bands;
- HALO, how bright the halo of the brightest star nearby is, see ``halo_level``;
- QFLG, the only flag, see ``quality_flag``.
"""

import logging
import os

import numpy as np
from astropy.coordinates import SkyCoord, angular_separation
from astropy.io import fits
from astropy.table import QTable, Table
from scipy.spatial import cKDTree

from vircampype.external.crowdsource import CSCOMMIT
from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.miscellaneous import skycoord2visionsid
from vircampype.tools.photometry import check_error_floor
from vircampype.tools.psffit import SHAPES
from vircampype.tools.psfinputs import (
    PsfInputs,
    named_errors,
    pixel_scale,
    positive_card,
    replacing,
)
from vircampype.tools.psfrows import FLUX_SCALE, Reference, _wcs, magnitude
from vircampype.tools.psfwing import R_NEAR, Wing
from vircampype.tools.tabletools import SOURCE_COLUMNS, quality_grade, write_source_list

log = logging.getLogger(__name__)

__all__ = [
    "PSF_COLUMNS",
    "build_catalog",
    "halo_level",
    "magnitude_errors",
    "quality_flag",
    "write_catalog",
]

ERROR_MODEL = 2  # version, raised with every change of the errors or their scales
POS_SCALE = 0.785  # true over formal error of the PSF positions
FLOOR_ARCMIN = 10.0  # farthest SX row with an astrometric floor: one cell of its map
NO_GRADIENT = 1e10  # px; crowdsource writes 1e20 as error of such a position
MAG_SNR = 2.5 / np.log(10)
FLAGS = "ABCDEHX"  # QFLG
HALO_MAX = 1.0  # QFLG H from here: the halo is as bright as the noise of the sky
SPREAD_MAX = 0.01  # QFLG E above; 20 times the scatter of stars
STATISTICS = ("RCHI2", "FRACFLUX", "SPREAD_MODEL", "DSPREAD_MODEL")  # of crowdsource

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


def _unit_vectors(ra, dec) -> np.ndarray:
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.column_stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )


# ---------------------------------------------------------------------- errors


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
    check_error_floor(floor)
    err = np.full(len(snr), np.nan)
    ok = np.isfinite(snr) & (snr > 0)
    err[ok] = np.hypot(MAG_SNR / snr[ok], floor)
    return err.astype("f4")


def read_statistics(path_ctab: str) -> tuple[fits.FITS_rec, fits.FITS_rec, str]:
    """Rows of the full catalog, of its statistics table, and the origin of the
    astrometric floor. The two must belong together."""
    path = f"{path_ctab}.stats"
    with named_errors(path_ctab):
        cat, h_cat = fits.getdata(path_ctab, 2, header=True)
        image = fits.getdata(path_ctab, 1)
    with named_errors(path):
        stats, h_stats = fits.getdata(path, 2, header=True)
        same = np.array_equal(fits.getdata(path, 1), image)
        cards = [
            {c.keyword: c.value for c in h.cards if c.keyword.startswith("PYPE ")}
            for h in (h_cat, h_stats)
        ]
        source = str(cards[1].pop("PYPE ASTRMS SRC", "missing")).strip()
    if not same or cards[0] != cards[1] or len(cat) != len(stats):
        raise PipelineValueError(f"{path}: not made from {path_ctab}")
    if source not in ("GAIA", "SCAMP"):
        raise PipelineValueError(
            f"{path}: origin of the astrometric floor (HIERARCH PYPE ASTRMS SRC) is "
            f"{source}; build the statistics tables again"
        )
    return cat, stats, source


def _astrometric_floor(cat, stats, ra, dec, path: str) -> np.ndarray:
    """ASTRMS1, ASTRMS2 (mas), ASTRMS_CORR of the nearest SX row that has a floor, for
    every position; shape (3, n)."""
    with named_errors(path):
        values = [np.asarray(stats[c], float) for c in ("ASTRMS1", "ASTRMS2")]
        values = np.array([*values, np.asarray(stats["ASTRMS_CORR"], float)])
        xyz = _unit_vectors(cat["ALPHAWIN_SKY"], cat["DELTAWIN_SKY"])
    ok = np.isfinite(values[:2]).all(axis=0) & np.isfinite(xyz).all(axis=1)
    if not ok.any():
        raise PipelineValueError(f"{path}: no astrometric floor")
    chord, i = cKDTree(xyz[ok]).query(_unit_vectors(ra, dec))
    far = np.degrees(2 * np.arcsin(chord.max() / 2)) * 60
    if not far <= FLOOR_ARCMIN:
        raise PipelineValueError(
            f"{path}: nearest source with an astrometric floor up to {far:.1f} arcmin "
            f"away"
        )
    a1, a2, r = out = values[:, ok][:, i]
    if not ((a1 > 0) & (a2 > 0) & (np.abs(r) <= 1)).all():  # also stops NaN
        raise PipelineValueError(f"{path}: astrometric floor or correlation not legal")
    return out


def _covariance(dx, dy, cd: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """
    Covariance of the positions on the sky, C = J diag(dx^2, dy^2) J^T + F.

    Parameters
    ----------
    dx, dy : ndarray
        Formal errors (px) in x and y. NaN, < 0 or > NO_GRADIENT: none.
    cd : ndarray
        CD matrix (deg / px).
    floor : ndarray
        See ``_astrometric_floor``.

    Returns
    -------
    ndarray
        Var(RA cos Dec), Var(Dec), Cov (mas^2), shape (3, n).
    """
    (j11, j12), (j21, j22) = np.asarray(cd, float) * 3.6e6  # mas / px
    var = []
    for d in (dx, dy):
        d = np.asarray(d, float)
        var.append(np.where((d >= 0) & (d < NO_GRADIENT), POS_SCALE * d, np.nan) ** 2)
    a1, a2, r = floor
    return np.array(
        [
            j11**2 * var[0] + j12**2 * var[1] + a1**2,
            j21**2 * var[0] + j22**2 * var[1] + a2**2,
            j11 * j21 * var[0] + j12 * j22 * var[1] + r * a1 * a2,
        ]
    )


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
    statistics: tuple[fits.FITS_rec, fits.FITS_rec, str],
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
    statistics : tuple[fits.FITS_rec, fits.FITS_rec, str]
        ``read_statistics`` of the calibrated full catalog.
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
    path_ctab = inputs.path_tile.removesuffix(".fits") + ".full.fits.ctab"
    cat, stats, source = statistics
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
    limits = _astrometric_floor(cat, stats, ra, dec, f"{path_ctab}.stats")
    cd = _wcs(header).pixel_scale_matrix
    cov = _covariance(rows["DX"], rows["DY"], cd, limits)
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
        f"{(~definite).sum()} without a position error, astrometric floor from {source}"
    )
    n = [int((out["SX_MATCH"] == k).sum()) for k in range(3)]
    linked = np.isin(np.arange(len(sx)), row)
    log.info(
        f"PSF catalog of {name}: {n[1]} rows are also SX sources, {n[2]} linked to a near "
        f"one, {n[0]} not in SX; {(np.asarray(sx['SX_VALID']) & ~linked).sum()} valid SX "
        f"sources without a row"
    )
    return out[[c[0] for c in PSF_COLUMNS]]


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
    floor_source: str,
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
        Noise scale of the fit.
    mix_id : str
        Identity of the kept file.
    wing_radius : float
        Radius (px) out to which its wing law of the tile is measured.
    floor_source : str
        Origin of the astrometric floor, see ``read_statistics``.
    """
    zp, zp_err, n = zero_point
    cards = [
        ("REFMAGLO", limits[0], "2MASS bright limit of PSFZP (mag)"),
        ("REFMAGHI", limits[1], "2MASS faint limit of PSFZP (mag)"),
        ("PSFZP", zp, "Zero point of the PSF fluxes (Vega mag)"),
        ("PSFZPERR", zp_err, "Uncertainty of PSFZP (mag)"),
        ("PSFNZP", n, "Number of stars of PSFZP"),
        ("PSFERRV", ERROR_MODEL, "Version of the error model"),
        ("PSFFSCAL", FLUX_SCALE, "Scale of the formal flux errors"),
        ("PSFPSCAL", POS_SCALE, "Scale of the formal position errors"),
        ("PSFKSIG", k_sigma, "Noise of the detection in units of the weight map"),
        ("PSFMIXID", mix_id, ""),
        ("PSFWINGR", wing_radius, "PSF wings measured to this radius (px)"),
        ("CSCOMMIT", CSCOMMIT, "crowdsource version"),
        ("ASTRFSRC", floor_source, "Origin of the astrometric error floor"),
    ]
    with replacing(path) as tmp:
        write_source_list(
            catalog,
            tmp,
            os.path.basename(inputs.path_tile),
            fits.getheader(inputs.path_tile),
            inputs.band,
            [("PHOTIERR", float(floor), "Internal photometric error (mag)")],
            cards,
            columns=PSF_COLUMNS,
            image_cards=("PHOTSYS", "PSF_FWHM", "ELLIPTIC"),
        )
    log.info(f"Written: {path}")


def refresh_catalog(path: str, floor: float) -> None:
    """
    Bring the error model of a finished catalog up to date for another photometric error
    floor: PHOTIERR, MAGERR and the grades of QFLG. All else stays. All comes from the
    columns of the file, so that a repeated refresh gives the same. A file with checksums
    gets new ones.

    Parameters
    ----------
    path : str
        Catalog, replaced under the same name.
    floor : float
        Photometric error floor (mag).
    """
    with (
        replacing(path) as tmp,
        named_errors(path),
        fits.open(path, memmap=False) as hdul,
    ):
        sealed = any(k in h.header for h in hdul for k in ("CHECKSUM", "DATASUM"))
        data = hdul[1].data
        if other := set(data["QFLG"]) - set(FLAGS):
            raise PipelineValueError(f"QFLG {sorted(other)}, not one of {FLAGS}")
        usable = data["QFLG"] != "X"
        err = magnitude_errors(data["SNR"], floor)
        if bad := (usable & ~np.isfinite(err)).sum():
            raise PipelineValueError(f"{bad} usable rows without a positive SNR")
        hdul[0].header["PHOTIERR"], data["MAGERR"] = float(floor), err
        data["QFLG"] = quality_flag(err, usable, data["HALO"], data["SPREAD_MODEL"])
        hdul.writeto(tmp, checksum=sealed)
    log.info(f"Refreshed: {path}, floor {floor:g} mag")

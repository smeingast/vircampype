"""Catalog of the tile PSF photometry (4.0): ``<tile>.psf.sources.fits``.

All rows of the fit (ORIGIN 0) and the forced rows at SX positions (ORIGIN 1) in the
layout of an ESO source list, with the error model:

- MAGERR is the formal error times FLUX_SCALE and the photometric error floor.
- The position error is the formal error in x and y times POS_SCALE, turned to the sky
  with the CD matrix, and the astrometric floor (against Gaia) of the nearest SX row.

Both scales were measured in H and are used for all bands.
"""

import logging
import os

import numpy as np
from astropy.coordinates import SkyCoord, angular_separation
from astropy.io import fits
from astropy.table import QTable, Table, vstack
from scipy.spatial import cKDTree

from vircampype.external.crowdsource import CSCOMMIT
from vircampype.fits.tables.sextractor import _sample_statistics_grid
from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.miscellaneous import skycoord2visionsid
from vircampype.tools.psffit import SHAPES
from vircampype.tools.psfinputs import PsfInputs, named_errors, pixel_scale, replacing
from vircampype.tools.psfrows import FLUX_SCALE, STATISTICS, _wcs, magnitude
from vircampype.tools.tabletools import SOURCE_COLUMNS, write_source_list

log = logging.getLogger(__name__)

__all__ = [
    "PSF_COLUMNS",
    "build_catalog",
    "join_rows",
    "magnitude_errors",
    "write_catalog",
]

POS_SCALE = 0.785  # true over formal error of the PSF positions
GOOD_SNR = 6.0  # with the error floor
FLOOR_ARCMIN = 10.0  # farthest SX row with an astrometric floor: one cell of its map
NO_GRADIENT = 1e10  # px; crowdsource writes 1e20 as error of such a position
EFLG_EXCESS = 0.5  # background above the median, in SEXBKDEV
EFLG_RADIUS = 20.0  # arcsec, distance to a saturated pixel
MAG_SNR = 2.5 / np.log(10)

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
    _like_sx(
        "MAGERR", "Repeat error; true error 1.2-1.45 larger at H < 16 (measured in H)"
    ),
    ("SNR", "E", "", "stat.snr", "Flux over its error, without error floor", "F10.2"),
    ("VALID", "L", "", "meta.code", "Usable measurement", None),
    ("GOOD", "L", "", "meta.code.qual", "ORIGIN 0, VALID, S/N >= 6 with floor", None),
    (
        "EFLG",
        "L",
        "",
        "meta.code",
        "Bright background or saturated pixel within 20 arcsec",
        None,
    ),
    (
        "ORIGIN",
        "I",
        "",
        "meta.code",
        "0 = found by the PSF fit, 1 = PSF flux at the SX position",
        "I3",
    ),
    ("SX_ID", "20A", "", "meta.id.cross", "ID in the SExtractor source list", None),
    (
        "SX_MATCH",
        "I",
        "",
        "meta.code",
        "SX_ID: 0 none, 1 same source, 2 nearest within a FWHM, 3 ORIGIN 1",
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
        "Share of the light under the PSF that is of this source",
        "F7.4",
    ),
    ("RCHI2", "E", "", "stat.fit.chi2", "Reduced chi2, weighted with the PSF", "F9.3"),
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


# ------------------------------------------------------------------------ rows


def join_rows(fitted: Table, forced: Table | None, sx: Table, added) -> Table:
    """
    Fitted rows followed by the forced ones.

    Parameters
    ----------
    fitted : Table
        ``TileFit.fit`` after ``assign_sources``.
    forced : Table | None
        ``forced_rows`` for ``added``; None if there are none.
    sx : Table
        ``read_sx``.
    added : ndarray
        Rows of ``sx`` that ``forced`` belongs to.

    Returns
    -------
    Table
        All columns of the fit, empty (NaN) in forced rows where they have none, with
        ORIGIN, SX_ROW and SX_MATCH.
    """
    if (0 if forced is None else len(forced)) != len(added):
        raise PipelineValueError(f"{len(added)} sources without a forced row each")
    out = fitted.copy()
    out["ORIGIN"] = np.zeros(len(out), dtype="i2")
    if len(added):
        new = forced.copy()
        for c in ("RA", "DEC"):
            new[c] = np.asarray(sx[c])[added]
        new["ORIGIN"], new["SX_ROW"] = np.int16(1), np.asarray(added)
        new["SX_MATCH"] = np.int16(3)
        out = vstack([out, new], metadata_conflicts="silent")
        for c in out.colnames:
            if np.ma.is_masked(out[c]) and out[c].dtype.kind == "f":
                out[c] = out[c].filled(np.nan)
    row = np.asarray(out["SX_ROW"])
    n = np.bincount(row[row >= 0], minlength=len(sx))
    valid = np.asarray(sx["SX_VALID"], bool)
    if (n > 1).any() or (n[valid] != 1).any():
        raise PipelineValueError(
            f"{(n[valid] == 0).sum()} valid SX sources without a row, {(n > 1).sum()} "
            f"with more than one"
        )
    return out


def _unit_vectors(ra, dec) -> np.ndarray:
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.column_stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )


# ---------------------------------------------------------------------- errors


def magnitude_errors(snr: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """
    MAGERR and whether the S/N with the floor reaches GOOD_SNR.

    Parameters
    ----------
    snr : ndarray
        The column SNR as published (float32): a refresh with another floor starts from
        the file and must give the same.
    floor : float
        Photometric error floor (mag).
    """
    snr = np.asarray(snr, dtype=float)
    err = np.full(len(snr), np.nan)
    ok = np.isfinite(snr) & (snr > 0)
    err[ok] = np.hypot(MAG_SNR / snr[ok], floor)
    return err, ok & (np.nan_to_num(err, nan=np.inf) <= MAG_SNR / GOOD_SNR)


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


# ---------------------------------------------------------------- surroundings


def _surroundings(
    cat, rows: Table, path_ctab: str, path_satmap: str, scale: float
) -> np.ndarray:
    """EFLG: the background at the nearest SX source is EFLG_EXCESS x SEXBKDEV above the
    median of the tile, or a saturated pixel is within EFLG_RADIUS. ``scale`` is the
    pixel scale (arcsec / px)."""
    with named_errors(path_ctab):
        cards = fits.getdata(path_ctab, 1)["Field Header Card"][0]
        header = fits.Header.fromstring("".join(str(c).ljust(80) for c in cards))
        sigma = float(header["SEXBKDEV"])
        background = np.asarray(cat["BACKGROUND"], float)
        xyz = _unit_vectors(cat["ALPHAWIN_SKY"], cat["DELTAWIN_SKY"])
    if not (np.isfinite(sigma) and sigma > 0):
        raise PipelineValueError(f"{path_ctab}: SEXBKDEV = {sigma}")
    ok = np.isfinite(background) & np.isfinite(xyz).all(axis=1)
    if not ok.any():
        raise PipelineValueError(f"{path_ctab}: no source with a background")
    excess = (background[ok] - np.median(background[ok])) / sigma
    i = cKDTree(xyz[ok]).query(_unit_vectors(rows["RA"], rows["DEC"]))[1]
    out = excess[i] > EFLG_EXCESS
    with named_errors(path_satmap):
        satmap = fits.getdata(path_satmap)
        y, x = np.nonzero(np.isfinite(satmap) & (satmap != 0))
    if len(x):
        tree = cKDTree(np.column_stack([x, y]).astype(float))
        out |= tree.query(np.column_stack([rows["X_TILE"], rows["Y_TILE"]]))[0] <= (
            EFLG_RADIUS / scale
        )
    return out


# --------------------------------------------------------------------- catalog


def _epochs(inputs: PsfInputs, ra, dec) -> tuple[np.ndarray, np.ndarray]:
    """MJD and EXPTIME from the statistics images of the tile."""
    base, images = inputs.path_tile.removesuffix(".fits"), []
    for kind in ("mjd.eff", "exptime", "nimg"):
        with named_errors(f"{base}.{kind}.fits"):
            data, header = fits.getdata(f"{base}.{kind}.fits", header=True)
        images.append(data)
        if data.shape != images[0].shape:
            raise PipelineValueError(f"{base}.{kind}.fits: another grid")
    x, y = _wcs(header).all_world2pix(ra, dec, 0)
    return _sample_statistics_grid(x, y, *images)[:2]


def build_catalog(
    rows: Table,
    sx: Table,
    inputs: PsfInputs,
    statistics: tuple[fits.FITS_rec, fits.FITS_rec, str],
    zp: float,
    floor: float,
    survey: str,
) -> QTable:
    """
    The published columns.

    Parameters
    ----------
    rows : Table
        ``join_rows``.
    sx : Table
        ``read_sx``.
    inputs : PsfInputs
        Of the tile. Reads the statistics images and the saturation map.
    statistics : tuple[fits.FITS_rec, fits.FITS_rec, str]
        ``read_statistics`` of the calibrated full catalog.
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
    valid, forced = np.asarray(rows["VALID"], bool), np.asarray(rows["ORIGIN"]) == 1

    out = QTable()
    out["ID"] = skycoord2visionsid(SkyCoord(ra, dec, unit="deg"))
    if len(np.unique(out["ID"])) != len(out):
        ids, n = np.unique(out["ID"], return_counts=True)
        raise PipelineValueError(
            f"{name}: {(n > 1).sum()} IDs not unique, e.g. {ids[n > 1][:5].tolist()}"
        )
    out["RA_ICRS"], out["DEC_ICRS"] = ra, dec

    # position errors; a forced row has the position of its SX source and its errors
    header = fits.getheader(inputs.path_tile)
    cd = _wcs(header).pixel_scale_matrix
    limits = _astrometric_floor(cat, stats, ra, dec, f"{path_ctab}.stats")
    cov = _covariance(rows["DX"], rows["DY"], cd, limits)
    row = np.asarray(rows["SX_ROW"])
    e1, e2, r = (np.asarray(sx[c])[row] for c in ("RAERR", "DECERR", "RADECCORR"))
    cov = np.where(forced, np.array([e1**2, e2**2, r * e1 * e2]), cov)
    definite = (cov[0] > 0) & (cov[1] > 0) & (cov[0] * cov[1] > cov[2] ** 2)
    if (valid & ~definite).any():
        raise PipelineValueError(
            f"{name}: {(valid & ~definite).sum()} valid rows without a legal position "
            f"error"
        )
    for c, v in _position_errors(np.where(definite, cov, np.nan)).items():
        out[c] = np.where(forced, np.asarray(sx[c])[row], v).astype("f4")

    flux, dflux = (np.asarray(rows[c], float) for c in ("FLUX", "DFLUX"))
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(
            np.isfinite(dflux) & (dflux > 0), flux / (FLUX_SCALE * dflux), np.nan
        )
    out["MAG"] = magnitude(flux, zp).astype("f4")
    snr = snr.astype("f4")
    err, reached = magnitude_errors(snr, floor)
    out["MAGERR"], out["SNR"] = err.astype("f4"), snr
    out["VALID"], out["GOOD"] = valid, valid & ~forced & reached
    for c in ("MAG", "MAGERR"):
        if (valid & ~np.isfinite(out[c])).any():
            raise PipelineValueError(f"{name}: valid rows without {c}")
    out["EFLG"] = _surroundings(
        cat, rows, path_ctab, inputs.path_satmap, pixel_scale(header)
    )

    has = row >= 0
    out["ORIGIN"] = np.asarray(rows["ORIGIN"], "i2")
    out["SX_ID"] = np.where(has, np.asarray(sx["SX_ID"])[row], "")
    out["SX_MATCH"] = np.asarray(rows["SX_MATCH"], "i2")
    there = (np.radians(np.asarray(sx[c])[row]) for c in ("RA", "DEC"))
    sep = angular_separation(np.radians(ra), np.radians(dec), *there)
    out["SX_SEP"] = np.where(has, np.degrees(sep) * 3600, np.nan).astype("f4")
    total = np.asarray(sx["MAG_TOTAL"])[row]
    out["SX_MAGTOT"] = np.where(has, total, np.nan).astype("f4")
    out["SUPPORT"] = np.asarray(rows["SUPPORT"], "f4")
    measured = out["SUPPORT"] > 0  # else crowdsource writes 0
    for c in STATISTICS:
        v = np.where(measured, np.asarray(rows[c], float), np.nan)
        out["SPREADERR" if c == "DSPREAD_MODEL" else c] = v.astype("f4")
    for c, unit in zip(SHAPES, (pixel_scale(header), 1), strict=True):  # arcsec / px
        v = np.where(valid, np.asarray(rows[c], float) * unit, np.nan)
        out[c] = v.astype("f4")
    out["MJD"], exptime = _epochs(inputs, ra, dec)
    out["EXPTIME"] = exptime.astype("f4")
    out["SURVEY"] = np.full(len(out), survey, dtype="U10")
    log.info(
        f"PSF catalog of {name}: {len(out)} rows, {valid.sum()} valid, "
        f"{out['GOOD'].sum()} good, {forced.sum()} at SX positions, "
        f"{out['EFLG'].sum()} in difficult surroundings, {(~definite).sum()} without a "
        f"position error, astrometric floor from {source}"
    )
    n = [int((out["SX_MATCH"] == k).sum()) for k in range(4)]
    log.info(
        f"PSF catalog of {name}: {n[1]} rows are also SX sources, {n[2]} linked to the "
        f"nearest one, {n[3]} added for SX sources without a row, {n[0]} not in SX; "
        f"{np.isnan(out['MAG']).sum()} rows without a magnitude"
    )
    return out[[c[0] for c in PSF_COLUMNS]]


def write_catalog(
    path: str,
    catalog: QTable,
    inputs: PsfInputs,
    floor: float,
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
    path_ctab = inputs.path_tile.removesuffix(".fits") + ".full.fits.ctab"
    with named_errors(path_ctab):
        bright = float(fits.getheader(path_ctab, 2)["HIERARCH PYPE REFMAG LO"])
    zp, zp_err, n = zero_point
    cards = [
        ("REFMAGLO", round(bright, 3), "2MASS bright limit of the calibration (mag)"),
        ("PSFZP", zp, "Zero point of the PSF fluxes (Vega mag)"),
        ("PSFZPERR", zp_err, "Uncertainty of PSFZP (mag)"),
        ("PSFNZP", n, "Number of stars of PSFZP"),
        ("PSFKSIG", k_sigma, "Noise of the tile in units of its weight map"),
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
            [("PHOTIERR", round(float(floor), 4), "Internal photometric error (mag)")],
            cards,
            columns=PSF_COLUMNS,
        )
    log.info(f"Written: {path}")


def refresh_catalog(path: str, path_tile: str, floor: float) -> None:
    """
    Bring the error model of a finished catalog up to date for another photometric error
    floor: PHOTIERR, PHOTZPER (as in the tile header), MAGERR and GOOD. All else stays.
    MAGERR and GOOD come from the column SNR, so that a repeated refresh gives the same.

    Parameters
    ----------
    path : str
        Catalog, replaced under the same name.
    path_tile : str
        Tile image, with its new photometric cards.
    floor : float
        Photometric error floor (mag).
    """
    with named_errors(path_tile):
        header = fits.getheader(path_tile)
        photzper = header["PHOTZPER"], header.comments["PHOTZPER"]
    with (
        replacing(path) as tmp,
        named_errors(path),
        fits.open(path, memmap=False) as hdul,
    ):
        hdul[0].header["PHOTIERR"] = round(float(floor), 4)
        hdul[1].header["PHOTZPER"] = photzper
        data = hdul[1].data
        err, reached = magnitude_errors(data["SNR"], floor)
        data["MAGERR"] = err.astype("f4")
        data["GOOD"] = data["VALID"] & (data["ORIGIN"] == 0) & reached
        n = int(data["GOOD"].sum())
        hdul.writeto(tmp)
    log.info(f"Refreshed: {path}, floor {floor:g} mag, {n} good rows")

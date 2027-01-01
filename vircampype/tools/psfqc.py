"""QC plots of the tile PSF photometry (4.0).

- ``<tile>.psf.phot.1D.pdf``: difference to 2MASS, as the phot.1D plot of SExtractor (SX).
- ``<tile>.psf.compare.pdf``: difference to the SX magnitudes and the image without sky and
  sources.
- ``<tile>.psf.residuals.pdf``: median star, and what the fit leaves of it.
- ``<tile>.psf.phot.2D.pdf``: differences to 2MASS and SX over the tile.
- ``<tile>.psf.detections.pdf``: number counts of the clean rows with and without SX.
- ``<tile>.psf.neighbors.pdf``: rows around bright stars, photometry with close neighbors.
- ``<tile>.psf.morphology.pdf``: SPREAD_MODEL and the flux that extended sources lose.
- ``<tile>.psf.astrom.pdf``: positions and their errors against Gaia, and those of SX.
- ``<tile>.psf.quality.pdf``: RCHI2 and FRACFLUX against the magnitude.

The figures have short labels only; README.md says what they show. A panel whose sample is
too small says so. The clean sample of the plots is QFLG A, B or C, see ``_clean``.

All plots are made from files on disk, so they can be made again without a fit. Positions
and links of the rows come from the catalog (``fitted_rows``). What is not in a product is
kept in ``<tile>.psf.qc.fits`` (``write_residuals``): what needs the model and sky of the
fit, as the numbers that are drawn and without pixels of single stars, and the neighbor
share and the calibrators of the zero point by row.
"""

import logging
import os
from dataclasses import dataclass

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import QTable, Table
from astropy.time import Time
from scipy.spatial import cKDTree

from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools.plottools import draw_phot_reference
from vircampype.tools.psfinputs import PsfInputs, named_errors, replacing
from vircampype.tools.psfrows import (
    ISO_SHARE,
    MATCH_ARCSEC,
    ZP_SUPPORT,
    Reference,
    _wcs,
    match_window,
)
from vircampype.tools.tabletools import quality_grade
from vircampype.tools.wcstools import binned_median_sigma, gaia_refscatter

log = logging.getLogger(__name__)

__all__ = [
    "Residuals",
    "binned_residual",
    "fitted_rows",
    "plot_astrometry",
    "plot_compare",
    "plot_detections",
    "plot_morphology",
    "plot_neighbors",
    "plot_phot2d",
    "plot_quality",
    "plot_reference",
    "plot_residuals",
    "read_catalog",
    "read_gaia",
    "read_residuals",
    "read_sources",
    "write_residuals",
]

# Columns of the PSF catalog that the plots use
CATALOG_COLUMNS = ("RA_ICRS", "DEC_ICRS", "RAERR", "DECERR", "MAG", "MAGERR", "SNR")
CATALOG_COLUMNS += ("QFLG", "SX_ID", "SX_MATCH", "SX_MAGTOT", "SUPPORT", "FRACFLUX")
CATALOG_COLUMNS += ("RCHI2", "SPREAD_MODEL", "SPREADERR", "MJD")

BIN = 32  # px of the tile per pixel of the residual image
MIN_SHARE = 0.25  # of the pixels of a bin that must be usable
SCALE_PERCENTILE = 98  # of the absolute residual: end of the color scale
CLS_STAR = 0.5

MIN_SOURCES = 20  # of a panel, a curve, or a bin of a curve
STAR_MAX, STAR_SEED = 2000, 1  # stars of the residual stamps, seed of their draw
STAR_HALF = 12  # px, half size of the stamps
STAR_LIMIT = 0.5  # % of the peak: smallest end of the color scale of the residual
MAP_STARS, MAP_MIN = 40, 10  # stars per bin of a map: mean, smallest number drawn
MAP_BIN = 500  # px, smallest bin of a map
MAP_LIMIT = 50  # mmag, end of the color scale
MAP_SNR = 20  # of the stars compared with SX
MAG_BIN = 0.25  # mag
COUNT_BIN = 250  # px of the map of rows without an SX source
BRIGHT_MAX = 5000  # stars with counted neighbors
RING_FWHM, INNER_FWHM, OUTER_FWHM = 0.5, 10, 15  # ring width, reference ring
RING_MIN = 50  # rows in the reference ring
RING_SATURATED = 0.01  # share of the pixels around a star that may be saturated
SHARE_EDGES = np.arange(-3, 1.01, 0.25)  # log10
EXTENDED_SNR = 20
GAIA_BIN = 0.5  # mag
RCHI2 = (0.1, 1e4)  # axis
SPREAD, LOSS = (-0.02, 0.04), (-0.5, 2.5)  # axes: SPREAD_MODEL, mag

INK, GREY = "0.15", "0.55"
BLUE, ORANGE = "#257de0", "#f47230"
DIVERGING = ("#104281", "#2a78d6", "#efefef", "#e34948", "#8c1c1c")


def _save(fig, path: str, dpi: int) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    log.info(f"Written: {path}")


def _ticks(ax) -> None:
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(5))
        axis.set_minor_locator(AutoMinorLocator())


def _diverging():
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("residual", DIVERGING)
    cmap.set_bad("0.75")
    return cmap


def _corner(ax, text: str, x: float, y: float) -> None:
    """Text in the corner of a panel that is nearest to ``x``, ``y`` (0 to 1); for a panel
    full of data above it (``y`` > 1)."""
    ha = "left" if x < 0.5 else "right"
    va = "top" if 0.5 < y <= 1 else "bottom"
    ax.text(x, y, text, ha=ha, va=va, fontsize=9, transform=ax.transAxes)


def _too_few(ax, n: int) -> None:
    text = f"too few sources ({n})"
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)


def _note_if_empty(ax, n: int) -> None:
    """The note for a panel of which no bin has enough of its ``n`` sources. To be called
    before lines are added that do not depend on the data."""
    if not any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
        _too_few(ax, n)


def _has_flag(catalog: Table, flags: str) -> np.ndarray:
    """Rows whose QFLG is one of ``flags``; a table read from a file has bytes."""
    return np.isin(np.asarray(catalog["QFLG"]).astype(str), list(flags))


def _usable(catalog: Table) -> np.ndarray:
    """Rows with a measurement."""
    return ~_has_flag(catalog, "X")


def _clean(catalog: Table) -> np.ndarray:
    """Point sources of S/N 5 or more that are not in the halo of a bright star."""
    return _has_flag(catalog, "ABC")


def _match_reference(
    catalog: Table, ref: Reference
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Usable rows with a 2MASS star, its magnitude, and 2MASS minus PSF magnitude."""
    use = np.flatnonzero(_usable(catalog))
    if len(use) == 0:
        return use, np.zeros(0), np.zeros(0)
    sky = SkyCoord(catalog["RA_ICRS"][use], catalog["DEC_ICRS"][use], unit="deg")
    i, d, _ = sky.match_to_catalog_sky(ref.sky)
    near = d.arcsec < MATCH_ARCSEC
    x = ref.mag[i[near]]
    return use[near], x, x - np.asarray(catalog["MAG"], float)[use[near]]


def read_sources(path: str) -> Table:
    """ID, RA, DEC, MAG, CLS, and CLEAN (not contaminated) of the SX source list."""
    with named_errors(path):
        d = fits.getdata(path, 1)
        t = Table({"ID": np.char.strip(np.asarray(d["ID"], "U20"))})
        for c, name in (
            ("RA", "RA_ICRS"),
            ("DEC", "DEC_ICRS"),
            ("MAG",) * 2,
            ("CLS",) * 2,
        ):
            t[c] = np.asarray(d[name], float)
        t["CLEAN"] = ~np.asarray(d["CFLG"], bool)
    if len(t) == 0:
        raise PipelineValueError(f"{path}: no sources")
    return t


def read_catalog(path: str) -> Table:
    """The columns of the PSF catalog that the plots use."""
    with named_errors(path):
        d = fits.getdata(path, 1)
        columns = {c: np.asarray(d[c]) for c in CATALOG_COLUMNS}
        return Table(
            {c: v.astype(v.dtype.newbyteorder("=")) for c, v in columns.items()}
        )


def fitted_rows(
    path: str, catalog: Table, sources: Table, header: fits.Header
) -> Table:
    """
    The rows of ``TileFit.fit`` as far as the plots use them (position on the tile and row
    of the linked SX source), from the catalog in the same order.

    Parameters
    ----------
    path : str
        PSF catalog, for errors.
    catalog : Table
        ``read_catalog``.
    sources : Table
        ``read_sources`` of the list that the catalog is linked to.
    header : fits.Header
        Of the tile image.
    """
    ra, dec = (np.asarray(catalog[c], float) for c in ("RA_ICRS", "DEC_ICRS"))
    t = Table()
    t["X_TILE"], t["Y_TILE"] = _wcs(header).all_world2pix(ra, dec, 0)
    linked = np.flatnonzero(np.asarray(catalog["SX_MATCH"]) > 0)
    ids, wanted = np.asarray(sources["ID"]), np.asarray(catalog["SX_ID"])[linked]
    order = np.argsort(ids)
    row = order[np.searchsorted(ids, wanted, sorter=order) % len(ids)]
    if not (ids[row] == wanted).all():
        raise PipelineValueError(
            f"{path}: SX_ID of sources that are not in the SX list"
        )
    t["SX_ROW"] = -1
    t["SX_ROW"][linked] = row
    return t


def _groups(group: np.ndarray, values: np.ndarray, n: int) -> list[np.ndarray]:
    """The finite ``values`` of each of the groups 0 to n - 1."""
    ok = np.isfinite(values) & (group >= 0) & (group < n)
    group, values = group[ok].astype(int), values[ok]
    ends = np.cumsum(np.bincount(group, minlength=n))[:-1]
    return np.split(values[np.argsort(group, kind="stable")], ends)


def _percentiles(group: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """Percentiles 16, 50 and 84 of the groups 0 to n - 1, shape (3, n), NaN for groups
    of less than MIN_SOURCES."""
    out = np.full((3, n), np.nan)
    for k, v in enumerate(_groups(group, values, n)):
        if len(v) >= MIN_SOURCES:
            out[:, k] = np.percentile(v, [16, 50, 84])
    return out


def _magnitude_edges(*mags: np.ndarray) -> np.ndarray:
    """Edges of bins of MAG_BIN that hold all but the last 0.1 % on both sides."""
    mag = np.concatenate(mags)
    mag = mag[np.isfinite(mag)]
    lo, hi = np.percentile(mag, [0.1, 99.9]) if len(mag) else (10, 20)
    return np.arange(np.floor(lo / MAG_BIN), np.floor(hi / MAG_BIN) + 1.5) * MAG_BIN


def _density(
    fig, ax, edges: np.ndarray, mag: np.ndarray, y: np.ndarray, cells: np.ndarray
) -> None:
    """Number of rows in cells of 0.1 mag between the first and last of ``edges``,
    and ``cells`` (edges) in y."""
    from matplotlib.colors import LogNorm

    x = np.arange(edges[0], edges[-1] + 0.05, 0.1)
    ax.set_xlim(x[0], x[-1])
    count = np.histogram2d(mag, y, bins=[x, cells])[0]
    if not count.any():  # nothing in the range of the axes
        _too_few(ax, 0)
        return
    count = np.where(count > 0, count, np.nan).T
    drawn = ax.pcolormesh(
        x, cells, count, norm=LogNorm(), cmap="viridis", rasterized=True
    )
    fig.colorbar(drawn, ax=ax, label="Sources per bin")


def _isolated(catalog: Table, share: np.ndarray) -> np.ndarray:
    """Rows without a masked pixel and without a neighbor, as for the zero point."""
    return (np.asarray(catalog["SUPPORT"]) > ZP_SUPPORT) & (share < ISO_SHARE)


def _stamps(
    images: list[tuple[str, int | str]],
    shape: tuple[int, int],
    x: np.ndarray,
    y: np.ndarray,
    half: int,
) -> np.ndarray:
    """Cuts of 2 half + 1 px around the pixels of ``x``, ``y`` in images (path, HDU) of
    the tile, shape (images, positions, size, size). The positions must be more than
    ``half`` px from the edge."""
    i, j, size = np.rint(y).astype(int), np.rint(x).astype(int), 2 * half + 1
    out = np.empty((len(images), len(x), size, size), "f4")
    step = 1024  # rows read at once
    for cut, (path, hdu) in zip(out, images):
        with named_errors(path), fits.open(path) as f:
            for lo in np.unique(i // step) * step:
                low = max(lo - half, 0)
                part = f[hdu].section[low : min(lo + step + half, shape[0]), :]
                for k in np.flatnonzero(i // step * step == lo):
                    a, b = i[k] - half - low, j[k] - half
                    cut[k] = part[a : a + size, b : b + size]
    return out


def _inside(
    x: np.ndarray, y: np.ndarray, shape: tuple[int, int], half: float
) -> np.ndarray:
    """Positions farther than ``half`` px from the edges of the tile."""
    ok = (x > half + 1) & (x < shape[1] - half - 2)
    return ok & (y > half + 1) & (y < shape[0] - half - 2)


def plot_reference(
    path: str, catalog: Table, ref: Reference, band: str, dpi: int
) -> None:
    """
    2MASS minus PSF magnitude of the usable rows, against the 2MASS magnitude.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : Table
        ``read_catalog``.
    ref : Reference
        ``read_reference``.
    band : str
        J, H or Ks.
    dpi : int
        Resolution of the points.
    """
    import matplotlib.pyplot as plt

    _, x, y = _match_reference(catalog, ref)
    fig, ax = plt.subplots(figsize=(8, 5))
    draw_phot_reference(ax, x, y, (10, 18), (-1, 1), ref.limits)
    ax.set_xlabel(f"2MASS {band} (mag)")
    ax.set_ylabel(rf"$\Delta${band} (2MASS $-$ PSF, mag)")
    _ticks(ax)
    _save(fig, path, dpi)


@dataclass(frozen=True)
class Residuals:
    """What the plots need and the catalog does not have. First the two results of
    ``zero_point`` by row of the catalog, then what the fit leaves in the image; star,
    rest and profiles are NaN for less than MIN_SOURCES stars."""

    share: np.ndarray  # neighbor share
    calibrators: np.ndarray  # mask of the stars of the zero point
    tile: np.ndarray  # ``binned_residual``, ADU
    n_stars: int
    star: np.ndarray  # median stamp without the sky, flux fraction per pixel
    rest: np.ndarray  # median stamp without sky and model, % of the peak of the star
    profiles: np.ndarray  # of both, same %; percentiles 16, 50, 84 in rings of 1 px


def binned_residual(inputs: PsfInputs, path_images: str) -> np.ndarray:
    """Mean of tile - sky - model in bins of BIN x BIN px, without pixels that have no
    data or are saturated; NaN where too few are left. Incomplete bins at the upper edges
    are left out."""
    ny, nx = (n // BIN for n in inputs.shape)
    out = np.full((ny, nx), np.nan)
    paths = (inputs.path_tile, inputs.path_weight, inputs.path_satmap, path_images)
    with (
        named_errors(path_images),
        fits.open(paths[0]) as tile,
        fits.open(paths[1]) as weight,
        fits.open(paths[2]) as satmap,
        fits.open(paths[3]) as images,
    ):
        hdus = (tile[0], weight[0], satmap[0], images[0], images["SKY"])
        step = 32  # rows of bins read at once
        for k in range(0, ny, step):
            sl = np.s_[k * BIN : min(k + step, ny) * BIN, : nx * BIN]
            image, w, sat, model, sky = (h.section[sl] for h in hdus)
            residual = image.astype("f4") - sky - model
            good = np.isfinite(residual) & (w > 0) & ~(sat > 0)
            residual[~good] = 0
            shape = (-1, BIN, nx, BIN)
            n = good.reshape(shape).sum(axis=(1, 3))
            total = residual.reshape(shape).sum(axis=(1, 3), dtype=float)
            enough = n >= MIN_SHARE * BIN**2
            out[k : k + step][enough] = total[enough] / n[enough]
    return out


def plot_compare(
    path: str,
    catalog: Table,
    fitted: Table,
    sources: Table,
    ref: Reference,
    inputs: PsfInputs,
    residuals: Residuals,
    dpi: int,
) -> None:
    """
    Left: PSF minus SX magnitude against the SX magnitude for the stars in both catalogs.
    Right: what the fit left in the image.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : Table
        ``read_catalog``.
    fitted : Table
        ``fitted_rows``.
    sources : Table
        ``read_sources``.
    ref : Reference
        ``read_reference``; its magnitude limits are drawn.
    inputs : PsfInputs
        Of the tile.
    residuals : Residuals
        ``read_residuals``.
    dpi : int
        Resolution of points and image.
    """
    import matplotlib.pyplot as plt

    mag = np.asarray(sources["MAG"])
    star = np.asarray(sources["CLEAN"] & (sources["CLS"] > CLS_STAR))
    use = _usable(catalog) & (np.asarray(catalog["SX_MATCH"]) == 1)
    row = np.asarray(fitted["SX_ROW"])[use]
    x, y = mag[row], np.asarray(catalog["MAG"], float)[use] - mag[row]
    x, y = x[star[row]], y[star[row]]

    fig, (left, right) = plt.subplots(
        ncols=2, figsize=(15, 6), gridspec_kw={"width_ratios": (1.2, 1), "wspace": 0.18}
    )
    # without the density curve on the right: its width is made for 2MASS
    draw_phot_reference(left, x, y, (11, 21), (-0.3, 0.3), ref.limits).remove()
    for points in left.collections:  # ten times as many stars as in 2MASS
        points.autoscale()
    left.set_xlabel(f"SExtractor {inputs.band} (mag)")
    left.set_ylabel(rf"$\Delta${inputs.band} (PSF $-$ SExtractor, mag)")
    left.set_title(f"{len(x)} stars found by both")
    _ticks(left)

    residual = residuals.tile
    found = np.abs(residual[np.isfinite(residual)])
    limit = float(np.percentile(found, SCALE_PERCENTILE)) if len(found) else 1.0
    ny, nx = residual.shape
    image = right.imshow(
        residual,
        origin="lower",
        extent=(0, nx * BIN, 0, ny * BIN),
        cmap=_diverging(),
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )
    fig.colorbar(image, ax=right, extend="both", label="Mean residual (ADU per pixel)")
    right.set_xlabel("X (px)")
    right.set_ylabel("Y (px)")
    right.set_title(f"Tile without sky and sources, {BIN} x {BIN} px bins")
    _ticks(right)
    name = os.path.basename(inputs.path_tile).removesuffix(".fits")
    fig.suptitle(name, y=0.96)
    _save(fig, path, dpi)


def _profiles(stamps: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Mean of the pixels of every stamp in rings of 1 px around the star, which is
    ``dx``, ``dy`` px off the center; NaN without a pixel."""
    k = np.arange(-STAR_HALF, STAR_HALF + 1)
    r = np.hypot(
        k[None, None, :] - dx[:, None, None], k[None, :, None] - dy[:, None, None]
    )
    n = len(stamps)
    ring = np.minimum(r.astype(int), STAR_HALF)  # the last one is left out
    ring += np.arange(n)[:, None, None] * (STAR_HALF + 1)
    length = n * (STAR_HALF + 1)
    count = np.bincount(ring.ravel(), minlength=length)
    total = np.bincount(ring.ravel(), stamps.ravel(), length)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total / count).reshape(n, -1)[:, :-1]


def write_residuals(
    path: str,
    catalog: QTable,
    fitted: Table,
    share: np.ndarray,
    calibrators: np.ndarray,
    ref: Reference,
    inputs: PsfInputs,
    path_images: str,
    mix_id: str,
) -> None:
    """
    Measure ``Residuals`` and write them, one image per array and the two arrays by row as
    a table. The stars are isolated point sources in the calibration window; the error
    floor has no part in their choice. PROV1 and PSFMIXID are those of the catalog.

    Parameters
    ----------
    path : str
        Output, replaced if there.
    catalog : QTable
        ``build_catalog``.
    fitted : Table
        ``TileFit.fit``.
    share, calibrators : ndarray
        Neighbor share of the rows of ``fitted`` and mask of those in the zero point,
        from ``zero_point``.
    ref : Reference
        ``read_reference``; its magnitude limits are used.
    inputs : PsfInputs
        Of the tile.
    path_images : str
        Model and sky written by ``TileFit.fit``.
    mix_id : str
        ``psfmix.mix_id`` of the kept file.
    """
    x, y, flux = (np.asarray(fitted[c], float) for c in ("X_TILE", "Y_TILE", "FLUX"))
    mag = np.asarray(catalog["MAG"], float)
    use = _has_flag(catalog, "ABCD") & _isolated(catalog, share)
    use &= (mag >= ref.limits[0]) & (mag <= ref.limits[1])
    use = np.flatnonzero(use & _inside(x, y, inputs.shape, STAR_HALF))
    if len(use) > STAR_MAX:
        rng = np.random.default_rng(STAR_SEED)
        use = np.sort(rng.choice(use, STAR_MAX, replace=False))
    paths = (inputs.path_tile, inputs.path_weight, inputs.path_satmap, path_images)
    images = [*((p, 0) for p in paths), (path_images, "SKY")]
    image, weight, sat, model, sky = _stamps(
        images, inputs.shape, x[use], y[use], STAR_HALF
    )
    good = (np.isfinite(image) & (weight > 0) & ~(sat > 0)).all(axis=(1, 2))
    use, scale = use[good], flux[use[good]][:, None, None]
    size = 2 * STAR_HALF + 1
    star, rest = (np.full((size, size), np.nan) for _ in range(2))
    profiles = np.full((2, 3, STAR_HALF), np.nan)
    if len(use) >= MIN_SOURCES:
        observed = (image - sky)[good] / scale
        residual = (image - sky - model)[good] / scale
        star, rest = np.median(observed, axis=0), np.median(residual, axis=0)
        peak = star.max()
        rest = 100 * rest / peak
        dx, dy = (v[use] - np.rint(v[use]) for v in (x, y))
        for k, stamps in enumerate((observed, residual)):
            profile = 100 * _profiles(stamps, dx, dy) / peak
            profiles[k] = np.nanpercentile(profile, [16, 50, 84], axis=0)
    hdus = [fits.PrimaryHDU(binned_residual(inputs, path_images).astype("f4"))]
    hdus[0].header["NSTARS"] = len(use), "Stars of the other images"
    hdus[0].header["PROV1"] = os.path.basename(inputs.path_tile), "Originating file"
    hdus[0].header["PSFMIXID"] = mix_id, "ID of the PSF mix"
    arrays = {"STAR": star, "REST": rest, "PROFILES": profiles}
    hdus += [fits.ImageHDU(a.astype("f4"), name=n) for n, a in arrays.items()]
    rows = Table({"SHARE": share, "CALIBRATOR": calibrators})  # as the fit had them
    hdus.append(fits.BinTableHDU(rows, name="ROWS"))
    with replacing(path) as tmp:
        fits.HDUList(hdus).writeto(tmp)
    log.info(f"Written: {path}")


def read_residuals(path: str, n_rows: int) -> Residuals:
    """The file of ``write_residuals``; it must have the ``n_rows`` rows of the catalog."""
    with named_errors(path), fits.open(path, memmap=False) as f:
        rows = f["ROWS"].data
        if len(rows) != n_rows:
            raise PipelineValueError(
                f"{len(rows)} rows, the catalog has {n_rows}: not of the same fit"
            )
        by_row = rows["SHARE"].astype(float), rows["CALIBRATOR"].astype(bool)
        names = (0, "STAR", "REST", "PROFILES")
        tile, *others = (f[n].data.astype("f4") for n in names)
        return Residuals(*by_row, tile, f[0].header["NSTARS"], *others)


def plot_residuals(path: str, residuals: Residuals, dpi: int) -> None:
    """
    Does the tile PSF describe the stars? Median stamp and radial profile of isolated
    stars in the calibration window, before and after the model is subtracted.

    Parameters
    ----------
    path : str
        Output (PDF).
    residuals : Residuals
        ``read_residuals``.
    dpi : int
        Resolution of the images.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    star, rest, n = residuals.star, residuals.rest, residuals.n_stars
    fig = plt.figure(figsize=(16, 5), layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)  # labels of the color scales
    grid = fig.add_gridspec(2, 3)
    left, middle = (fig.add_subplot(grid[:, k]) for k in range(2))
    top = fig.add_subplot(grid[0, 2])
    low = fig.add_subplot(grid[1, 2], sharex=top)
    if n < MIN_SOURCES:
        for ax in (left, middle, top, low):
            _too_few(ax, n)
        _save(fig, path, dpi)
        return
    peak, limit = star.max(), max(STAR_LIMIT, np.abs(rest).max())
    edge = STAR_HALF + 0.5
    kw = {"origin": "lower", "extent": (-edge, edge, -edge, edge)}
    drawn = left.imshow(
        np.maximum(star, 1e-4 * peak),
        norm=LogNorm(1e-4 * peak, peak),
        cmap="magma",
        **kw,
    )
    fig.colorbar(drawn, ax=left, label="Flux fraction per pixel", shrink=0.8)
    drawn = middle.imshow(rest, cmap=_diverging(), vmin=-limit, vmax=limit, **kw)
    fig.colorbar(drawn, ax=middle, label="Residual (% of peak)", shrink=0.8)
    for ax in (left, middle):
        ax.set_xlabel("X (px)")
        ax.set_ylabel("Y (px)")
        _ticks(ax)

    radius = np.arange(STAR_HALF) + 0.5
    for ax, (lo, mid, hi) in zip((top, low), residuals.profiles, strict=True):
        ax.fill_between(radius, lo, hi, color=BLUE, alpha=0.25, lw=0)
        ax.plot(radius, mid, color=BLUE, lw=1.5, marker="o", ms=3)
    top.set_yscale("log")
    top.set_ylim(1e-2, 200)
    top.set_ylabel("Star (% of peak)")
    top.tick_params(labelbottom=False)
    _corner(top, f"{n} stars", 0.97, 0.94)
    low.axhline(0, color=INK, lw=0.8, zorder=0)
    low.set_xlim(0, STAR_HALF)
    low.set_xlabel("Radius (px)")
    low.set_ylabel("Residual (% of peak)")
    _ticks(low)
    _save(fig, path, dpi)


def _map_bin(n: int, shape: tuple[int, int]) -> int:
    """Size (px) of square bins with MAP_STARS of ``n`` stars on average."""
    return max(int(np.ceil(np.sqrt(MAP_STARS * shape[0] * shape[1] / n))), MAP_BIN)


def _median_map(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, shape: tuple[int, int], size: int
) -> np.ndarray:
    """Medians in equal bins of at most ``size`` px that divide the tile evenly, NaN with
    less than MAP_MIN stars."""
    ny, nx = (-(-n // size) for n in shape)
    i, j = (
        np.clip((v + 0.5) * n // side, 0, n - 1)
        for v, n, side in ((y, ny, shape[0]), (x, nx, shape[1]))
    )
    group = i * nx + j
    image = np.full(ny * nx, np.nan)
    for k, v in enumerate(_groups(group, z, ny * nx)):
        if len(v) >= MAP_MIN:
            image[k] = np.median(v)
    return image.reshape(ny, nx)


def plot_phot2d(
    path: str,
    catalog: Table,
    fitted: Table,
    share: np.ndarray,
    sources: Table,
    ref: Reference,
    inputs: PsfInputs,
    dpi: int,
) -> None:
    """
    Is the PSF photometry flat over the tile? Left: 2MASS minus PSF magnitude, rows of
    ``plot_reference`` in the calibration window. Right: PSF minus SX magnitude, isolated
    stars of ``plot_compare`` with S/N of MAP_SNR or more. Same bins in both.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : Table
        ``read_catalog``.
    fitted : Table
        ``fitted_rows``.
    share : ndarray
        Neighbor share of the rows of ``fitted`` from ``zero_point``.
    sources : Table
        ``read_sources``.
    ref : Reference
        ``read_reference``.
    inputs : PsfInputs
        Of the tile.
    dpi : int
        Resolution of the images.
    """
    import matplotlib.pyplot as plt

    row, mag, diff = _match_reference(catalog, ref)
    window = (mag >= ref.limits[0]) & (mag <= ref.limits[1])
    use = _usable(catalog) & (np.asarray(catalog["SX_MATCH"]) == 1)
    use &= _isolated(catalog, share) & (np.asarray(catalog["SNR"]) >= MAP_SNR)
    use = np.flatnonzero(use)
    of = sources[np.asarray(fitted["SX_ROW"])[use]]
    star = np.asarray(of["CLEAN"] & (of["CLS"] > CLS_STAR))
    sx = (np.asarray(catalog["MAG"], float)[use] - np.asarray(of["MAG"]))[star]
    x, y = (np.asarray(fitted[c], float) for c in ("X_TILE", "Y_TILE"))

    fig, axes = plt.subplots(ncols=2, figsize=(15, 6.5), layout="constrained")
    ny, nx = inputs.shape
    panels = [
        (what, rows[np.isfinite(z)], 1000 * z[np.isfinite(z)])
        for what, rows, z in (
            ("2MASS $-$ PSF (mmag)", row[window], diff[window]),
            ("PSF $-$ SExtractor (mmag)", use[star], sx),
        )
    ]
    number = [len(z) for *_, z in panels if len(z) >= MIN_SOURCES]
    size = _map_bin(min(number), inputs.shape) if number else 0
    for ax, (what, rows, z) in zip(axes, panels):
        ax.set_xlim(0, nx)
        ax.set_ylim(0, ny)
        ax.set_aspect("equal")
        ax.set_xlabel("X (px)")
        ax.set_ylabel("Y (px)")
        _ticks(ax)
        image = np.array([np.nan])
        if len(z) >= MIN_SOURCES:
            image = _median_map(x[rows], y[rows], z, inputs.shape, size)
        if not np.isfinite(image).any():
            _too_few(ax, len(z))
            continue
        drawn = ax.imshow(
            image,
            origin="lower",
            extent=(0, nx, 0, ny),
            cmap=_diverging(),
            vmin=-MAP_LIMIT,
            vmax=MAP_LIMIT,
            interpolation="nearest",
        )
        fig.colorbar(drawn, ax=ax, extend="both", label=what, shrink=0.9)
        _corner(ax, f"{len(z)} stars, scatter {np.nanstd(image):.0f} mmag", 0, 1.01)
    _save(fig, path, dpi)


def plot_detections(
    path: str,
    catalog: Table,
    fitted: Table,
    sources: Table,
    inputs: PsfInputs,
    dpi: int,
) -> None:
    """
    What is in the catalog? Number counts of the clean rows, the share of them without
    an SX source, and where these are.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : Table
        ``read_catalog``.
    fitted : Table
        ``fitted_rows``.
    sources : Table
        ``read_sources``.
    inputs : PsfInputs
        Of the tile.
    dpi : int
        Resolution of the images.
    """
    import matplotlib.pyplot as plt

    mag, good = np.asarray(catalog["MAG"], float), _clean(catalog)
    match = np.asarray(catalog["SX_MATCH"])
    sx = np.asarray(sources["MAG"])[np.asarray(sources["CLEAN"])]
    sx = sx[np.isfinite(sx)]
    alone = good & (match == 0)
    kinds = [
        ("SExtractor", sx, {"color": GREY, "lw": 4, "alpha": 0.6}),
        ("PSF, in SExtractor", mag[good & (match > 0)], {"color": BLUE}),
        ("PSF only", mag[alone], {"color": ORANGE}),
    ]
    edges = _magnitude_edges(sx, mag[good])

    fig = plt.figure(figsize=(15, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(2, 1), width_ratios=(1.1, 1))
    top = fig.add_subplot(grid[0, 0])
    low = fig.add_subplot(grid[1, 0], sharex=top)
    right = fig.add_subplot(grid[:, 1])
    for name, values, style in kinds:
        count = np.histogram(values, edges)[0]
        # no line where there is nothing: 0 has no place on a log axis
        count = np.where(count > 0, count, np.nan)
        top.stairs(count, edges, label=name, **{"lw": 1.5} | style)
    top.set_yscale("log")
    top.set_ylim(0.7, 3 * max(top.get_ylim()[1], 10))  # room for the legend
    top.set_ylabel(f"Sources per {MAG_BIN} mag")
    top.legend(loc="upper left", fontsize=9)
    if max(len(values) for _, values, _ in kinds) < MIN_SOURCES:
        _too_few(top, int(good.sum()))
    top.tick_params(labelbottom=False)
    count = np.histogram(mag[good], edges)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        part = 100 * np.histogram(mag[alone], edges)[0] / count
    if (count >= MIN_SOURCES).any():
        low.stairs(np.where(count >= MIN_SOURCES, part, np.nan), edges, color=ORANGE)
        low.set_ylim(0, None)
    else:
        _too_few(low, int(good.sum()))
    low.set_xlabel(f"{inputs.band} (mag)")
    low.set_ylabel("PSF only (%)")

    ny, nx = inputs.shape
    right.set_aspect("equal")
    right.set_xlabel("X (px)")
    right.set_ylabel("Y (px)")
    if alone.sum() < MIN_SOURCES:
        _too_few(right, int(alone.sum()))
    else:
        bins = [np.arange(0, n + COUNT_BIN, COUNT_BIN) - 0.5 for n in (ny, nx)]
        yx = np.column_stack([fitted["Y_TILE"], fitted["X_TILE"]])
        every, found = (np.histogram2d(*yx[k].T, bins=bins)[0] for k in (good, alone))
        cmap = plt.get_cmap("magma").with_extremes(bad="0.75")
        drawn = right.imshow(
            np.where(every > 0, found, np.nan),
            origin="lower",
            extent=(0, bins[1][-1], 0, bins[0][-1]),
            cmap=cmap,
            vmin=0,
            vmax=max(1, np.percentile(found[every > 0], 99)),
            interpolation="nearest",
        )
        label = "PSF-only sources per bin"
        fig.colorbar(drawn, ax=right, extend="max", label=label, shrink=0.9)
    right.set_xlim(0, nx)
    right.set_ylim(0, ny)
    _ticks(right)
    _save(fig, path, dpi)


def _ring_density(
    xy: np.ndarray, mag: np.ndarray, stars: np.ndarray, fwhm: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows fainter than each of ``stars`` in rings of RING_FWHM around it: number, area
    of the rings (FWHM^2, one star), edges (FWHM)."""
    edges = np.arange(0, OUTER_FWHM + RING_FWHM / 2, RING_FWHM)
    r = np.zeros(0)
    if len(stars):
        hits = cKDTree(xy).query_ball_point(xy[stars], OUTER_FWHM * fwhm)
        i = np.repeat(stars, [len(h) for h in hits])
        j = np.concatenate(hits).astype(int)
        i, j = (k[mag[j] > mag[i]] for k in (i, j))
        r = np.hypot(*(xy[j] - xy[i]).T) / fwhm
    return np.histogram(r, edges)[0], np.pi * np.diff(edges**2), edges


def plot_neighbors(
    path: str,
    catalog: Table,
    fitted: Table,
    share: np.ndarray,
    calibrators: np.ndarray,
    ref: Reference,
    inputs: PsfInputs,
    fwhm: float,
    dpi: int,
) -> None:
    """
    How much do bright stars and close neighbors disturb the catalog? Left: density of the
    fainter clean rows around bright unsaturated stars, relative to that at INNER_FWHM to
    OUTER_FWHM; the FRACFLUX of these rows is low by construction and not used. Right: 2MASS minus PSF magnitude
    against the neighbor share.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : Table
        ``read_catalog``.
    fitted : Table
        ``fitted_rows``.
    share, calibrators : ndarray
        Neighbor share of the rows of ``fitted`` and mask of those in the zero point,
        from ``zero_point``.
    ref : Reference
        ``read_reference``.
    inputs : PsfInputs
        Of the tile.
    fwhm : float
        Of the tile (px).
    dpi : int
        Resolution of the points.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, (left, right) = plt.subplots(ncols=2, figsize=(15, 6), layout="constrained")

    # left: all from the clean rows
    good = np.flatnonzero(_clean(catalog))
    xy = np.column_stack([fitted["X_TILE"], fitted["Y_TILE"]])[good]
    mag = np.asarray(catalog["MAG"], float)[good]
    half = int(np.ceil(OUTER_FWHM * fwhm))
    stars = (mag >= ref.limits[0]) & (mag <= ref.limits[1])
    stars &= np.asarray(catalog["SUPPORT"])[good] > ZP_SUPPORT
    stars = np.flatnonzero(stars & _inside(*xy.T, inputs.shape, half))
    stars = stars[np.argsort(mag[stars], kind="stable")][:BRIGHT_MAX]
    images = [(p, 0) for p in (inputs.path_weight, inputs.path_satmap)]
    weight, sat = _stamps(images, inputs.shape, *xy[stars].T, half)
    covered = (weight > 0).all(axis=(1, 2))
    stars = stars[covered & ((sat > 0).mean(axis=(1, 2)) <= RING_SATURATED)]
    count, area, edges = _ring_density(xy, mag, stars, fwhm)
    outer = edges[:-1] >= INNER_FWHM
    n = count[outer].sum()
    if len(stars) < MIN_SOURCES or n < RING_MIN:
        _too_few(left, min(len(stars), n))
    else:
        r = (edges[1:] + edges[:-1]) / 2
        scale = area * n / area[outer].sum()
        y, dy = count / scale, np.sqrt(count) / scale
        left.fill_between(r, y - dy, y + dy, color=BLUE, alpha=0.25, lw=0)
        left.plot(r, y, color=BLUE, marker="o", ms=3, lw=1.5)
        _corner(left, f"{len(stars)} bright stars", 0.97, 0.03)
    left.axhline(1, color=INK, lw=0.8, zorder=0)
    left.set_xlim(0, OUTER_FWHM)
    left.set_ylim(0, None)
    left.set_xlabel("Distance to bright star (FWHM)")
    left.set_ylabel("Relative source density")
    _ticks(left)
    left.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))  # a tick at 1

    # right: the stars of the zero point and those that it leaves out for a neighbor
    ra, dec = (np.asarray(catalog[c], float) for c in ("RA_ICRS", "DEC_ICRS"))
    use = _usable(catalog) & np.isfinite(share)
    row, i = match_window(use, ra, dec, ref)
    y = ref.mag[i] - np.asarray(catalog["MAG"], float)[row]
    kept = calibrators[row]
    with np.errstate(divide="ignore"):
        x = np.log10(share[row])
    zero = SHARE_EDGES[0] - 0.5  # place of the stars without a neighbor
    x = np.where(share[row] > 0, x, zero)
    if len(row) < MIN_SOURCES:
        _too_few(right, len(row))
    else:
        rng = np.random.default_rng(0)
        spread = np.where(x == zero, rng.uniform(-0.12, 0.12, len(x)), 0)
        for of, color, name in (
            (~kept, GREY, "Other stars"),
            (kept, BLUE, "Calibration stars"),
        ):
            right.scatter(
                (x + spread)[of],
                y[of],
                s=4,
                lw=0,
                color=color,
                alpha=0.5,
                rasterized=True,
                label=name,
            )
        # bin 0 holds the stars without a neighbor
        group = np.where(x == zero, 0, np.digitize(x, SHARE_EDGES))
        group[(x != zero) & (x < SHARE_EDGES[0])] = -1
        centers = np.r_[zero, (SHARE_EDGES[1:] + SHARE_EDGES[:-1]) / 2]
        lo, mid, hi = _percentiles(group, y, len(centers))
        right.errorbar(
            centers,
            mid,
            (mid - lo, hi - mid),
            color=INK,
            marker="o",
            ms=5,
            lw=1.2,
            ls="none",
            label="Median",
        )
        t = np.linspace(SHARE_EDGES[0], SHARE_EDGES[-1], 200)
        right.plot(
            t,
            -2.5 * np.log10(1 + 10**t),
            color=ORANGE,
            lw=1.2,
            label="Blended in 2MASS",
        )
    limit = {"color": "crimson", "ls": "--", "lw": 1.2, "label": "Isolation limit"}
    right.axvline(np.log10(ISO_SHARE), **limit)
    right.axhline(0, color=INK, lw=0.8, zorder=0)
    if len(row) >= MIN_SOURCES:
        handles = dict(zip(*right.get_legend_handles_labels()[::-1]))
        names = ("Calibration stars", "Other stars", "Median", "Blended in 2MASS")
        names += ("Isolation limit",)
        right.legend(
            [handles[k] for k in names],
            names,
            loc="lower left",
            bbox_to_anchor=(0.085, 0),  # beside the stars without a neighbor
            fontsize=9,
            markerscale=1.5,
        )
    ticks = np.arange(SHARE_EDGES[0], SHARE_EDGES[-1] + 1)
    right.set_xticks([zero, *ticks], ["0", *(f"$10^{{{int(t)}}}$" for t in ticks)])
    right.set_xlim(zero - 0.25, SHARE_EDGES[-1])
    right.set_ylim(-1, 0.5)
    right.set_xlabel("Neighbor flux / star flux")
    right.set_ylabel("2MASS $-$ PSF (mag)")
    _save(fig, path, dpi)


def plot_morphology(
    path: str,
    catalog: Table,
    fitted: Table,
    sources: Table,
    inputs: PsfInputs,
    dpi: int,
) -> None:
    """
    Which sources are not point-like, and what flux do they lose? Left: SPREAD_MODEL
    against the magnitude, of the rows that are clean or would be if they were not extended
    (QFLG E). Right: PSF minus total SX magnitude against
    SPREAD_MODEL, for stars and other sources by the SX class.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : Table
        ``read_catalog``.
    fitted : Table
        ``fitted_rows``.
    sources : Table
        ``read_sources``.
    inputs : PsfInputs
        Of the tile.
    dpi : int
        Resolution of the images.
    """
    import matplotlib.pyplot as plt

    mag, spread, error, total = (
        np.asarray(catalog[c], float)
        for c in ("MAG", "SPREAD_MODEL", "SPREADERR", "SX_MAGTOT")
    )
    # the grade by MAGERR also of the extended rows
    grade = quality_grade(catalog["MAGERR"], _has_flag(catalog, "XH"))
    good = np.isin(grade, ["A", "B", "C"]) & np.isfinite(spread)

    fig, (left, right) = plt.subplots(ncols=2, figsize=(15, 6), layout="constrained")
    if good.sum() < MIN_SOURCES:
        _too_few(left, int(good.sum()))
    else:
        edges = _magnitude_edges(mag[good])
        _density(fig, left, edges, mag[good], spread[good], np.linspace(*SPREAD, 121))
        group = np.digitize(mag[good], edges) - 1
        n = len(edges) - 1
        limit = 3 * _percentiles(group, error[good], n)[1]
        centers = (edges[1:] + edges[:-1]) / 2
        left.plot(centers, limit, color="crimson", lw=1.5, label="$\\pm$3 SPREADERR")
        left.plot(centers, -limit, color="crimson", lw=1.5)
        left.axhline(0, color=INK, lw=0.8)
        left.legend(loc="upper left", fontsize=9)
    left.set_ylim(*SPREAD)
    left.set_xlabel(f"{inputs.band} (mag)")
    left.set_ylabel("SPREAD_MODEL")

    use = good & (np.asarray(catalog["SX_MATCH"]) == 1) & np.isfinite(total)
    use = np.flatnonzero(use & (np.asarray(catalog["SNR"]) >= EXTENDED_SNR))
    sources = sources[np.asarray(fitted["SX_ROW"])[use]]
    clean = np.asarray(sources["CLEAN"])
    use, star = use[clean], np.asarray(sources["CLS"])[clean] > CLS_STAR
    edges = np.linspace(*SPREAD, 61)
    centers = (edges[1:] + edges[:-1]) / 2
    kinds = (
        (star, BLUE, "SExtractor stars"),
        (~star, ORANGE, "Other sources"),
    )
    for of, color, name in kinds:
        k = use[of]
        group = np.digitize(spread[k], edges) - 1
        lo, mid, hi = _percentiles(group, mag[k] - total[k], len(centers))
        right.fill_between(centers, lo, hi, color=color, alpha=0.25, lw=0)
        right.plot(centers, mid, color=color, marker="o", ms=3, lw=1.5, label=name)
    _note_if_empty(right, len(use))
    right.axhline(0, color=INK, lw=0.8, zorder=0)
    right.axvline(0, color=INK, lw=0.8, zorder=0)
    right.legend(loc="upper left", fontsize=9)
    right.set_xlim(*SPREAD)
    right.set_ylim(*LOSS)
    right.set_xlabel("SPREAD_MODEL")
    right.set_ylabel("PSF $-$ SExtractor total (mag)")
    _ticks(right)
    _save(fig, path, dpi)


def read_gaia(master) -> tuple[SkyCoord, np.ndarray, np.ndarray]:
    """Stars of the master astrometry (``get_master_astrometry``) with their proper
    motions, and per axis (RA cos(Dec), Dec) the errors of position (mas) and proper motion
    (mas / yr), shape (2, n). The position errors are those at the epoch of the master
    (``obstime`` of the stars): of the run, or of Gaia without ``warp_gaia``."""
    if not master.paths_full:
        raise PipelineFileNotFoundError(
            f"No master astrometry (MASTER-ASTROMETRY) in "
            f"{master.setup.folders['master_object']}"
        )
    with named_errors(master.paths_full[0]):
        stars = master.skycoord[0][0]
        errors, errors_pm = (
            np.array([np.asarray(master.get_columns(c)[0][0], float) for c in names])
            for names in (("ra_error", "dec_error"), ("pmra_error", "pmdec_error"))
        )
    return stars, errors * 3.6e6, errors_pm  # positions from deg


def plot_astrometry(
    path: str,
    catalog: Table,
    fitted: Table,
    sources: Table,
    gaia: tuple[SkyCoord, np.ndarray, np.ndarray],
    inputs: PsfInputs,
    dpi: int,
) -> None:
    """
    Are the PSF positions and their errors right against Gaia? Left: median and robust
    scatter (1.4826 MAD) of PSF minus Gaia position of the clean rows, with the scatter of
    the SX positions of the same sources. Right: robust width of the difference in units
    of its error. Matches as the astrometry QC of the SX list (``gaia_refscatter``).

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : Table
        ``read_catalog``.
    fitted : Table
        ``fitted_rows``.
    sources : Table
        ``read_sources``.
    gaia : tuple[SkyCoord, ndarray, ndarray]
        ``read_gaia``.
    inputs : PsfInputs
        Of the tile.
    dpi : int
        Resolution of the figure.
    """
    import matplotlib.pyplot as plt

    ra, dec, mjd, magerr = (
        np.asarray(catalog[c], float) for c in ("RA_ICRS", "DEC_ICRS", "MJD", "MAGERR")
    )
    match = gaia_refscatter(ra, dec, mjd, ~_clean(catalog), magerr, reference=gaia[0])
    row = match["rows"]
    mag = np.asarray(catalog["MAG"], float)[row]
    diff = np.array([match["dx"], match["dy"]])  # PSF - Gaia
    errors = np.array([np.asarray(catalog[c], float)[row] for c in ("RAERR", "DECERR")])
    # Gaia moved from the epoch of its position errors to that of the source
    years = (Time(mjd[row], format="mjd") - gaia[0].obstime).to_value("yr")
    errors_gaia, errors_pm = (e[:, match["reference"]] for e in gaia[1:])
    pull = diff / np.sqrt(errors**2 + errors_gaia**2 + (errors_pm * years) ** 2)

    # the same sources in the SX list
    both = np.flatnonzero(np.asarray(catalog["SX_MATCH"])[row] == 1)
    sx = sources[np.asarray(fitted["SX_ROW"])[row[both]]]
    clean = np.asarray(sx["CLEAN"], bool)
    both, sx = both[clean], sx[clean]
    there = SkyCoord(sx["RA"], sx["DEC"], unit="deg")
    here = SkyCoord(ra[row[both]], dec[row[both]], unit="deg")
    shift = [v.to_value("mas") for v in there.spherical_offsets_to(here)]
    diff_sx = diff[:, both] - shift

    fig = plt.figure(figsize=(15, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    top = fig.add_subplot(grid[0, 0])
    low = fig.add_subplot(grid[1, 0], sharex=top)
    right = fig.add_subplot(grid[:, 1])
    if len(row) < MIN_SOURCES:
        for ax in (top, low, right):
            _too_few(ax, len(row))
        _save(fig, path, dpi)
        return
    lo, hi = np.floor(mag.min() / GAIA_BIN), np.floor(mag.max() / GAIA_BIN)
    edges = np.arange(lo, hi + 1.5) * GAIA_BIN
    axes = zip(("RA", "Dec"), (BLUE, ORANGE), diff, diff_sx, pull)
    for name, color, all_rows, of_sx, in_errors in axes:
        kw = {"color": color, "marker": "o", "ms": 4, "lw": 1.8}
        x, median, _ = binned_median_sigma(mag, all_rows, edges, MIN_SOURCES)
        top.plot(x, median, label=name, **kw)
        width = binned_median_sigma(mag[both], all_rows[both], edges, MIN_SOURCES)[2]
        low.plot(x, width, label=f"PSF, {name}", **kw)
        width = binned_median_sigma(mag[both], of_sx, edges, MIN_SOURCES)[2]
        low.plot(x, width, color=color, lw=1, ls="--", label=f"SExtractor, {name}")
        width = binned_median_sigma(mag, in_errors, edges, MIN_SOURCES)[2]
        right.plot(x, width, label=name, **kw)
    for ax, n in ((top, len(row)), (low, len(both)), (right, len(row))):
        _note_if_empty(ax, n)
    top.axhline(0, color=INK, lw=0.8, zorder=0)
    top.set_ylabel("PSF $-$ Gaia (mas)")
    top.tick_params(labelbottom=False)
    top.legend(fontsize=9)
    low.set_ylabel("Scatter (mas)")
    low.set_ylim(0, None)
    low.legend(fontsize=9, loc="upper left")
    right.axhline(1, color=INK, lw=0.8, zorder=0)
    right.set_ylim(0, max(2, right.get_ylim()[1]))
    right.set_ylabel("Scatter / error")
    _corner(right, f"{len(row)} stars", 0.97, 0.03)
    right.legend(fontsize=9)
    for ax in (low, right):
        ax.set_xlabel(f"{inputs.band} (mag)")
    for ax in (top, low, right):
        _ticks(ax)
    top.tick_params(labelbottom=False)
    _save(fig, path, dpi)


def plot_quality(
    path: str, catalog: Table, ref: Reference, inputs: PsfInputs, dpi: int
) -> None:
    """
    Where does the fit go wrong? RCHI2 (left) and FRACFLUX (right) of the clean rows
    against the magnitude.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : Table
        ``read_catalog``.
    ref : Reference
        ``read_reference``; its bright limit is drawn.
    inputs : PsfInputs
        Of the tile.
    dpi : int
        Resolution of the images.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patheffects import withStroke

    good = _clean(catalog)
    mag, chi2, fracflux = (
        np.asarray(catalog[c], float)[good] for c in ("MAG", "RCHI2", "FRACFLUX")
    )
    in_sx = np.asarray(catalog["SX_MATCH"])[good] > 0
    fig, (left, right) = plt.subplots(ncols=2, figsize=(15, 6), layout="constrained")
    edges = _magnitude_edges(mag)  # and from 1 mag above the limit of the calibration
    first = min(edges[0], np.floor((ref.limits[0] - 1) / MAG_BIN) * MAG_BIN)
    edges = np.arange(first, edges[-1] + MAG_BIN / 2, MAG_BIN)
    limit = {"color": "crimson", "ls": "--", "lw": 1.8}
    limit["label"] = "Bright calibration limit"
    if len(mag) < MIN_SOURCES:
        for ax in (left, right):
            _too_few(ax, len(mag))
    else:
        cells = np.geomspace(*RCHI2, 121)
        _density(fig, left, edges, mag, chi2, cells)
        x, median, _ = binned_median_sigma(mag, chi2, edges, MIN_SOURCES)
        kw = {"lw": 2, "path_effects": [withStroke(linewidth=4, foreground=INK)]}
        left.plot(x, median, color=ORANGE, label="Median", **kw)
        _density(fig, right, edges, mag, fracflux, np.linspace(0, 1.05, 106))
        for of, color, label in (
            (in_sx, ORANGE, "Median, in SExtractor"),
            (~in_sx, "white", "Median, PSF only"),
        ):
            x, median, _ = binned_median_sigma(
                mag[of], fracflux[of], edges, MIN_SOURCES
            )
            right.plot(x, median, color=color, label=label, **kw)
        for ax, loc in ((left, "upper right"), (right, "lower left")):
            ax.axvline(ref.limits[0], **limit)
            ax.legend(loc=loc, fontsize=9, framealpha=1)
    left.set_yscale("log")
    left.set_ylim(*RCHI2)
    left.axhline(1, color=INK, lw=0.8)
    right.set_ylim(0, 1.05)
    left.set_ylabel("RCHI2")
    right.set_ylabel("FRACFLUX")
    for ax in (left, right):
        ax.set_xlabel(f"{inputs.band} (mag)")
    _save(fig, path, dpi)

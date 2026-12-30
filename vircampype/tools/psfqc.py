"""QC plots of the tile PSF photometry (4.0).

- ``<tile>.psf.phot.1D.pdf``: difference to 2MASS, as the phot.1D plot of SExtractor (SX).
- ``<tile>.psf.compare.pdf``: difference to the SX magnitudes and the image without sky and
  sources.
- ``<tile>.psf.residuals.pdf``: median star, and what the fit leaves of it.
- ``<tile>.psf.phot.2D.pdf``: differences to 2MASS and SX over the tile.
- ``<tile>.psf.detections.pdf``: number counts of the kinds of rows.
- ``<tile>.psf.neighbors.pdf``: rows around bright stars, photometry with close neighbors.
- ``<tile>.psf.morphology.pdf``: SPREAD_MODEL and the flux that extended sources lose.
- ``<tile>.psf.astrom.pdf``: positions and their errors against Gaia, and those of SX.
- ``<tile>.psf.quality.pdf``: RCHI2 and FRACFLUX against the magnitude.

A panel whose sample is too small says so. The rows of ``TileFit.fit`` come first in the
catalog and in the same order.
"""

import logging
import os

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import QTable, Table
from astropy.time import Time
from scipy.spatial import cKDTree

from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools.plottools import draw_phot_reference
from vircampype.tools.psfinputs import PsfInputs, named_errors
from vircampype.tools.psfrows import (
    ISO_RADIUS,
    ISO_SHARE,
    MATCH_ARCSEC,
    ZP_SUPPORT,
    Reference,
    match_window,
)
from vircampype.tools.wcstools import binned_median_sigma, gaia_refscatter

log = logging.getLogger(__name__)

__all__ = [
    "binned_residual",
    "plot_astrometry",
    "plot_compare",
    "plot_detections",
    "plot_morphology",
    "plot_neighbors",
    "plot_phot2d",
    "plot_quality",
    "plot_reference",
    "plot_residuals",
    "read_gaia",
    "read_sources",
]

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
RING_MIN = 50  # rows of a curve in the reference ring
RING_SATURATED = 0.01  # share of the pixels around a star that may be saturated
FRACFLUX_EDGES = (-np.inf, 0.5, 0.9, np.inf)
SHARE_EDGES = np.arange(-3, 1.01, 0.25)  # log10
EXTENDED_SNR = 20
GAIA_BIN = 0.5  # mag
RCHI2 = (0.1, 1e4)  # axis
SPREAD, LOSS = (-0.02, 0.04), (-0.5, 2.5)  # axes: SPREAD_MODEL, mag

INK, GREY = "0.15", "0.55"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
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


def _title(fig, inputs: PsfInputs, question: str) -> None:
    name = os.path.basename(inputs.path_tile).removesuffix(".fits")
    fig.suptitle(f"{name}: {question}")


def _too_few(ax, n: int) -> None:
    text = f"too few sources ({n})"
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)


def _note_if_empty(ax, n: int) -> None:
    """The note for a panel of which no bin has enough of its ``n`` sources. To be called
    before lines are added that do not depend on the data."""
    if not any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
        _too_few(ax, n)


def _match_reference(
    catalog: QTable, ref: Reference
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Valid rows of the fit (ORIGIN 0) with a 2MASS star, its magnitude, and 2MASS minus
    PSF magnitude."""
    use = np.flatnonzero(catalog["VALID"] & (catalog["ORIGIN"] == 0))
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
    """Number of GOOD rows in cells of 0.1 mag between the first and last of ``edges``,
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
    fig.colorbar(drawn, ax=ax, label="GOOD rows per cell")


def _isolated(catalog: QTable, share: np.ndarray) -> np.ndarray:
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
    path: str, catalog: QTable, ref: Reference, band: str, dpi: int
) -> None:
    """
    2MASS minus PSF magnitude of the valid rows of the fit (ORIGIN 0), against the 2MASS
    magnitude.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : QTable
        ``build_catalog``.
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
    catalog: QTable,
    path_sources: str,
    ref: Reference,
    inputs: PsfInputs,
    path_images: str,
    dpi: int,
) -> None:
    """
    Left: PSF minus SX magnitude against the SX magnitude for the stars in both catalogs.
    Right: what the fit left in the image.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : QTable
        ``build_catalog``.
    path_sources : str
        SX source list of the tile.
    ref : Reference
        ``read_reference``; its magnitude limits are drawn.
    inputs : PsfInputs
        Of the tile.
    path_images : str
        Model and sky written by ``TileFit.fit``.
    dpi : int
        Resolution of points and image.
    """
    import matplotlib.pyplot as plt

    sources = read_sources(path_sources)
    ids, mag = np.asarray(sources["ID"]), np.asarray(sources["MAG"])
    star = np.asarray(sources["CLEAN"] & (sources["CLS"] > CLS_STAR))
    use = np.asarray(catalog["VALID"]) & (np.asarray(catalog["SX_MATCH"]) == 1)
    order = np.argsort(ids)
    row = order[np.searchsorted(ids, catalog["SX_ID"][use], sorter=order) % len(ids)]
    if not (ids[row] == catalog["SX_ID"][use]).all():
        raise PipelineValueError(f"{path_sources}: without sources of the PSF catalog")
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

    residual = binned_residual(inputs, path_images)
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


def plot_residuals(
    path: str,
    catalog: QTable,
    fitted: Table,
    share: np.ndarray,
    ref: Reference,
    inputs: PsfInputs,
    path_images: str,
    dpi: int,
) -> None:
    """
    Does the tile PSF describe the stars? Median stamp and radial profile of isolated
    stars in the calibration window, before and after the model is subtracted.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : QTable
        ``build_catalog``.
    fitted : Table
        ``TileFit.fit``.
    share : ndarray
        Neighbor share of the rows of ``fitted`` from ``zero_point``.
    ref : Reference
        ``read_reference``; its magnitude limits are used.
    inputs : PsfInputs
        Of the tile.
    path_images : str
        Model and sky written by ``TileFit.fit``.
    dpi : int
        Resolution of the images.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    catalog = catalog[: len(fitted)]
    x, y, flux = (np.asarray(fitted[c], float) for c in ("X_TILE", "Y_TILE", "FLUX"))
    mag = np.asarray(catalog["MAG"], float)
    use = np.asarray(catalog["GOOD"]) & _isolated(catalog, share)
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
    observed = (image - sky)[good] / scale
    residual = (image - sky - model)[good] / scale

    fig = plt.figure(figsize=(16, 5), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    left, middle = (fig.add_subplot(grid[:, k]) for k in range(2))
    top = fig.add_subplot(grid[0, 2])
    low = fig.add_subplot(grid[1, 2], sharex=top)
    _title(fig, inputs, "does the tile PSF describe the stars?")
    if len(use) < MIN_SOURCES:
        for ax in (left, middle, top, low):
            _too_few(ax, len(use))
        _save(fig, path, dpi)
        return
    star, rest = np.median(observed, axis=0), np.median(residual, axis=0)
    peak = star.max()
    rest = 100 * rest / peak
    limit = max(STAR_LIMIT, np.abs(rest).max())
    edge = STAR_HALF + 0.5
    kw = {"origin": "lower", "extent": (-edge, edge, -edge, edge)}
    drawn = left.imshow(
        np.maximum(star, 1e-4 * peak),
        norm=LogNorm(1e-4 * peak, peak),
        cmap="magma",
        **kw,
    )
    fig.colorbar(drawn, ax=left, label="Share of the flux per pixel", shrink=0.8)
    drawn = middle.imshow(rest, cmap=_diverging(), vmin=-limit, vmax=limit, **kw)
    fig.colorbar(drawn, ax=middle, label="Residual (% of the peak)", shrink=0.8)
    left.set_title("Median star, sky subtracted")
    middle.set_title("The same after all sources are subtracted")
    for ax in (left, middle):
        ax.set_xlabel("X (px)")
        ax.set_ylabel("Y (px)")
        _ticks(ax)

    dx, dy = (v[use] - np.rint(v[use]) for v in (x, y))
    radius = np.arange(STAR_HALF) + 0.5
    for ax, stamps in ((top, observed), (low, residual)):
        profile = 100 * _profiles(stamps, dx, dy) / peak
        lo, mid, hi = np.nanpercentile(profile, [16, 50, 84], axis=0)
        ax.fill_between(radius, lo, hi, color=BLUE, alpha=0.25, lw=0)
        ax.plot(radius, mid, color=BLUE, lw=1.5, marker="o", ms=3)
    top.set_yscale("log")
    top.set_ylim(1e-2, 200)
    top.set_ylabel("Star (% of peak)")
    top.tick_params(labelbottom=False)
    top.set_title("Radial profile: median and 16-84 % of the stars")
    low.axhline(0, color=INK, lw=0.8, zorder=0)
    low.set_xlim(0, STAR_HALF)
    low.set_xlabel("Radius (px)")
    low.set_ylabel("Residual (% of peak)")
    _ticks(low)
    fig.supxlabel(
        f"{len(use)} isolated, unsaturated stars of {ref.limits[0]:.1f}-"
        f"{ref.limits[1]:.1f} mag (PSF, {inputs.band}), each divided by its PSF flux. "
        f"Stamps are cut at whole pixels, not recentered; the profile uses the fitted "
        f"positions.",
        fontsize=9,
    )
    _save(fig, path, dpi)


def _median_map(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, int, float]:
    """Medians in square bins with MAP_STARS stars on average, the bin size (px), and the
    rms error of the medians from the values in their bins. Bins below MAP_MIN are NaN."""
    size = int(np.ceil(np.sqrt(MAP_STARS * shape[0] * shape[1] / len(z))))
    size = max(size, MAP_BIN)
    ny, nx = (-(-n // size) for n in shape)
    group = (y + 0.5) // size * nx + (x + 0.5) // size
    image, errors = np.full(ny * nx, np.nan), []
    for k, v in enumerate(_groups(group, z, ny * nx)):
        if len(v) >= MAP_MIN:
            # 1 sigma of the rank of the median, for any distribution
            step = 50 / np.sqrt(len(v))
            lo, image[k], hi = np.percentile(v, [50 - step, 50, 50 + step])
            errors.append((hi - lo) / 2)
    error = float(np.sqrt(np.mean(np.square(errors)))) if errors else np.nan
    return image.reshape(ny, nx), size, error


def plot_phot2d(
    path: str,
    catalog: QTable,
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
    stars of ``plot_compare`` with S/N of MAP_SNR or more.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : QTable
        ``build_catalog``.
    fitted : Table
        ``TileFit.fit`` after ``assign_sources``.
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

    catalog = catalog[: len(fitted)]
    row, mag, diff = _match_reference(catalog, ref)
    window = (mag >= ref.limits[0]) & (mag <= ref.limits[1])
    use = np.asarray(catalog["VALID"]) & (np.asarray(catalog["SX_MATCH"]) == 1)
    use &= _isolated(catalog, share) & (np.asarray(catalog["SNR"]) >= MAP_SNR)
    use = np.flatnonzero(use)
    of = sources[np.asarray(fitted["SX_ROW"])[use]]
    star = np.asarray(of["CLEAN"] & (of["CLS"] > CLS_STAR))
    sx = (np.asarray(catalog["MAG"], float)[use] - np.asarray(of["MAG"]))[star]
    x, y = (np.asarray(fitted[c], float) for c in ("X_TILE", "Y_TILE"))

    fig, axes = plt.subplots(ncols=2, figsize=(15, 6.5), layout="constrained")
    _title(fig, inputs, "is the PSF photometry flat over the tile?")
    ny, nx = inputs.shape
    panels = (
        (f"2MASS $-$ PSF, {inputs.band}", row[window], diff[window]),
        (f"PSF $-$ SExtractor, {inputs.band}", use[star], sx),
    )
    for ax, (what, rows, z) in zip(axes, panels):
        rows, z = rows[np.isfinite(z)], 1000 * z[np.isfinite(z)]
        ax.set_xlim(0, nx)
        ax.set_ylim(0, ny)
        ax.set_aspect("equal")
        ax.set_xlabel("X (px)")
        ax.set_ylabel("Y (px)")
        _ticks(ax)
        image = np.array([np.nan])
        if len(z) >= MIN_SOURCES:
            image, size, error = _median_map(x[rows], y[rows], z, inputs.shape)
        if not np.isfinite(image).any():
            ax.set_title(what)
            _too_few(ax, len(z))
            continue
        drawn = ax.imshow(
            image,
            origin="lower",
            extent=(0, image.shape[1] * size, 0, image.shape[0] * size),
            cmap=_diverging(),
            vmin=-MAP_LIMIT,
            vmax=MAP_LIMIT,
            interpolation="nearest",
        )
        ax.set_xlim(0, nx)
        ax.set_ylim(0, ny)
        fig.colorbar(drawn, ax=ax, extend="both", label="Median (mmag)", shrink=0.9)
        ax.set_title(
            f"{what}: {len(z)} stars, {size} px bins\nmedian {np.median(z):.0f} mmag, "
            f"rms of the bins {np.nanstd(image):.0f} mmag ({error:.0f} expected from "
            f"the scatter)",
            fontsize=10,
        )
    fig.supxlabel(
        f"Left: all stars of {ref.limits[0]:.1f}-{ref.limits[1]:.1f} mag, also those "
        f"with neighbors, whose light can be in the 2MASS magnitude. Right: isolated "
        f"stars with S/N $\\geq$ {MAP_SNR}.",
        fontsize=9,
    )
    _save(fig, path, dpi)


def plot_detections(
    path: str,
    catalog: QTable,
    fitted: Table,
    sources: Table,
    inputs: PsfInputs,
    dpi: int,
) -> None:
    """
    What is in the catalog? Number counts of the kinds of rows, the share of the GOOD rows
    without an SX source, and where these are.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : QTable
        ``build_catalog``.
    fitted : Table
        ``TileFit.fit``.
    sources : Table
        ``read_sources``.
    inputs : PsfInputs
        Of the tile.
    dpi : int
        Resolution of the images.
    """
    import matplotlib.pyplot as plt

    mag, good = np.asarray(catalog["MAG"], float), np.asarray(catalog["GOOD"])
    match = np.asarray(catalog["SX_MATCH"])
    forced = np.asarray(catalog["ORIGIN"]) == 1
    sx = np.asarray(sources["MAG"])[np.asarray(sources["CLEAN"])]
    sx = sx[np.isfinite(sx)]
    alone = good & (match == 0)
    kinds = [
        ("SExtractor list, valid", sx, {"color": GREY, "lw": 4, "alpha": 0.6}),
        ("GOOD, also in SX", mag[good & (match == 1)], {"color": BLUE}),
        ("GOOD, not in SX", mag[alone], {"color": ORANGE}),
        (
            "GOOD, linked to the nearest SX source",
            mag[good & (match == 2)],
            {"color": VIOLET, "ls": "--"},
        ),
        (
            "Forced at an SX position, VALID",
            mag[forced & np.asarray(catalog["VALID"])],
            {"color": AQUA, "ls": "-.", "lw": 2},
        ),
    ]
    edges = _magnitude_edges(sx, mag[good])

    fig = plt.figure(figsize=(15, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(2, 1), width_ratios=(1.1, 1))
    top = fig.add_subplot(grid[0, 0])
    low = fig.add_subplot(grid[1, 0], sharex=top)
    right = fig.add_subplot(grid[:, 1])
    _title(fig, inputs, "what is in the PSF catalog?")
    for name, values, style in kinds:
        if name == kinds[3][0] and len(values) == 0:
            continue
        count = np.histogram(values, edges)[0]
        # no line where there is nothing: 0 has no place on a log axis
        count = np.where(count > 0, count, np.nan)
        style = {"lw": 1.5, "label": f"{name} ({len(values)})"} | style
        top.stairs(count, edges, **style)
    top.set_yscale("log")
    top.set_ylim(0.7, 30 * max(top.get_ylim()[1], 10))  # room for the legend
    top.set_ylabel(f"Rows per {MAG_BIN} mag")
    lost = int((forced & ~np.isfinite(mag)).sum())
    top.legend(
        loc="upper left",
        fontsize=9,
        title=f"{lost} forced rows have no magnitude",
        title_fontsize=9,
        alignment="left",
    )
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
    low.set_xlabel(f"{inputs.band} (mag; PSF, for the SExtractor list its own)")
    low.set_ylabel("GOOD rows not in SX (%)")

    ny, nx = inputs.shape
    right.set_title(f"{alone.sum()} GOOD rows not in SX, {COUNT_BIN} px bins")
    right.set_aspect("equal")
    right.set_xlabel("X (px)")
    right.set_ylabel("Y (px)")
    if alone.sum() < MIN_SOURCES:
        _too_few(right, int(alone.sum()))
    else:
        bins = [np.arange(0, n + COUNT_BIN, COUNT_BIN) - 0.5 for n in (ny, nx)]
        yx = np.column_stack([fitted["Y_TILE"], fitted["X_TILE"]])
        n = len(fitted)
        every, found = (
            np.histogram2d(*yx[k[:n]].T, bins=bins)[0] for k in (good, alone)
        )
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
        fig.colorbar(drawn, ax=right, extend="max", label="Rows per bin", shrink=0.9)
    right.set_xlim(0, nx)
    right.set_ylim(0, ny)
    _ticks(right)
    _save(fig, path, dpi)


def _ring_density(
    xy: np.ndarray, mag: np.ndarray, kind: np.ndarray, stars: np.ndarray, fwhm: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows fainter than each of ``stars`` in rings of RING_FWHM around it: number for
    the kinds 0 to 2 (3, n), area of the rings (FWHM^2, one star), edges (FWHM)."""
    edges = np.arange(0, OUTER_FWHM + RING_FWHM / 2, RING_FWHM)
    counts = np.zeros((len(FRACFLUX_EDGES) - 1, len(edges) - 1), int)
    if len(stars):
        hits = cKDTree(xy).query_ball_point(xy[stars], OUTER_FWHM * fwhm)
        i = np.repeat(stars, [len(h) for h in hits])
        j = np.concatenate(hits).astype(int)
        i, j = (k[mag[j] > mag[i]] for k in (i, j))
        r = np.hypot(*(xy[j] - xy[i]).T) / fwhm
        for k, count in enumerate(counts):
            count[:] = np.histogram(r[kind[j] == k], edges)[0]
    return counts, np.pi * np.diff(edges**2), edges


def plot_neighbors(
    path: str,
    catalog: QTable,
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
    fainter GOOD rows around bright unsaturated stars. Right: 2MASS minus PSF magnitude
    against the neighbor share.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : QTable
        ``build_catalog``.
    fitted : Table
        ``TileFit.fit``.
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

    fig, (left, right) = plt.subplots(ncols=2, figsize=(15, 6), layout="constrained")
    _title(fig, inputs, "how much do bright stars and close neighbors disturb?")

    # left: all from the GOOD rows
    catalog = catalog[: len(fitted)]
    good = np.flatnonzero(catalog["GOOD"])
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
    fracflux = np.asarray(catalog["FRACFLUX"], float)[good]
    kind = np.digitize(fracflux, FRACFLUX_EDGES[1:-1])
    kind[~np.isfinite(fracflux)] = -1
    counts, area, edges = _ring_density(xy, mag, kind, stars, fwhm)
    outer = edges[:-1] >= INNER_FWHM
    names = ("FRACFLUX < 0.5", "FRACFLUX 0.5-0.9", r"FRACFLUX $\geq$ 0.9")
    if len(stars) < MIN_SOURCES:
        _too_few(left, len(stars))
    else:
        r = (edges[1:] + edges[:-1]) / 2
        # a faint row near a bright star has a low FRACFLUX even if it is real: only the
        # sum of the classes says whether there are too many or too few rows
        names, counts = (*names, "all"), [*counts, counts.sum(axis=0)]
        for name, count, color in zip(names, counts, (ORANGE, AQUA, BLUE, INK)):
            n = count[outer].sum()
            if n < RING_MIN:
                left.plot([], [], " ", label=f"{name}: too few rows ({n})")
                continue
            scale = area * n / area[outer].sum()
            y, dy = count / scale, np.sqrt(count) / scale
            left.fill_between(r, y - dy, y + dy, color=color, alpha=0.25, lw=0)
            label = f"{name} ({count.sum()} rows)"
            left.plot(r, y, color=color, marker="o", ms=3, lw=1.5, label=label)
        _note_if_empty(left, sum(count.sum() for count in counts[:3]))
        left.legend(loc="upper right", fontsize=9)
    left.axhline(1, color=INK, lw=0.8, zorder=0)
    left.set_xlim(0, OUTER_FWHM)
    left.set_ylim(0, None)
    left.set_xlabel(f"Distance to the bright star (FWHM of the tile, {fwhm:.2f} px)")
    left.set_ylabel(f"Density of fainter GOOD rows / density at {INNER_FWHM}+ FWHM")
    faintest = f" to {mag[stars].max():.1f}" if len(stars) else ""
    left.set_title(
        f"Rows around {len(stars)} unsaturated stars, {ref.limits[0]:.1f}{faintest} mag"
    )
    _ticks(left)

    # right: the stars of the zero point and those that it leaves out for a neighbor
    ra, dec = (np.asarray(catalog[c], float) for c in ("RA_ICRS", "DEC_ICRS"))
    use = np.asarray(catalog["VALID"]) & np.isfinite(share)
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
            (~kept, GREY, "not in the zero point"),
            (kept, BLUE, "calibrators of the zero point"),
        ):
            right.scatter(
                (x + spread)[of],
                y[of],
                s=4,
                lw=0,
                color=color,
                alpha=0.5,
                rasterized=True,
                label=f"{of.sum()} {name}",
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
            label="median, 16-84 %",
        )
        t = np.linspace(SHARE_EDGES[0], SHARE_EDGES[-1], 200)
        right.plot(
            t,
            -2.5 * np.log10(1 + 10**t),
            color=ORANGE,
            lw=1.2,
            label="if 2MASS contains all the light of the neighbors",
        )
        right.legend(loc="lower left", fontsize=9, markerscale=1.5)
    right.axhline(0, color=INK, lw=0.8, zorder=0)
    right.axvline(np.log10(ISO_SHARE), color="crimson", ls="--", lw=0.8)
    ticks = np.arange(SHARE_EDGES[0], SHARE_EDGES[-1] + 1)
    right.set_xticks([zero, *ticks], ["0", *(f"$10^{{{int(t)}}}$" for t in ticks)])
    right.set_xlim(zero - 0.25, SHARE_EDGES[-1])
    right.set_ylim(-1, 0.5)
    right.set_xlabel(
        f"Flux of the neighbors within {ISO_RADIUS:g} arcsec / flux of the star"
    )
    right.set_ylabel(rf"$\Delta${inputs.band} (2MASS $-$ PSF, mag)")
    right.set_title(
        f"{len(row)} stars, 2MASS {inputs.band} {ref.limits[0]:.1f}-"
        f"{ref.limits[1]:.1f} mag; dashed: isolation cut of the zero point"
    )
    _save(fig, path, dpi)


def plot_morphology(
    path: str,
    catalog: QTable,
    fitted: Table,
    sources: Table,
    inputs: PsfInputs,
    dpi: int,
) -> None:
    """
    Which sources are not point-like, and what flux do they lose? Left: SPREAD_MODEL of
    the GOOD rows against the magnitude. Right: PSF minus total SX magnitude against
    SPREAD_MODEL, for stars and other sources by the SX class.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : QTable
        ``build_catalog``.
    fitted : Table
        ``TileFit.fit`` after ``assign_sources``.
    sources : Table
        ``read_sources``.
    inputs : PsfInputs
        Of the tile.
    dpi : int
        Resolution of the images.
    """
    import matplotlib.pyplot as plt

    catalog = catalog[: len(fitted)]
    mag, spread, error, total = (
        np.asarray(catalog[c], float)
        for c in ("MAG", "SPREAD_MODEL", "SPREADERR", "SX_MAGTOT")
    )
    good = np.asarray(catalog["GOOD"]) & np.isfinite(spread)

    fig, (left, right) = plt.subplots(ncols=2, figsize=(15, 6), layout="constrained")
    _title(fig, inputs, "which sources are extended, and what flux do they lose?")
    if good.sum() < MIN_SOURCES:
        _too_few(left, int(good.sum()))
    else:
        edges = _magnitude_edges(mag[good])
        _density(fig, left, edges, mag[good], spread[good], np.linspace(*SPREAD, 121))
        group = np.digitize(mag[good], edges) - 1
        n = len(edges) - 1
        limit = 3 * _percentiles(group, error[good], n)[1]
        centers = (edges[1:] + edges[:-1]) / 2
        left.plot(centers, limit, color="crimson", lw=1.5, label="$\\pm$ 3 SPREADERR")
        left.plot(centers, -limit, color="crimson", lw=1.5)
        left.axhline(0, color=INK, lw=0.8)
        left.legend(loc="upper left", fontsize=9)
        above = 100 * np.mean(spread[good] > 3 * error[good])
        left.set_title(
            f"{good.sum()} GOOD rows, {above:.1f} % more than 3 SPREADERR above 0"
        )
    left.set_ylim(*SPREAD)
    left.set_xlabel(f"{inputs.band} (PSF, mag)")
    left.set_ylabel("SPREAD_MODEL")

    use = good & (np.asarray(catalog["SX_MATCH"]) == 1) & np.isfinite(total)
    use = np.flatnonzero(use & (np.asarray(catalog["SNR"]) >= EXTENDED_SNR))
    sources = sources[np.asarray(fitted["SX_ROW"])[use]]
    clean = np.asarray(sources["CLEAN"])
    use, star = use[clean], np.asarray(sources["CLS"])[clean] > CLS_STAR
    edges = np.linspace(*SPREAD, 61)
    centers = (edges[1:] + edges[:-1]) / 2
    kinds = (
        (star, BLUE, f"stars (SX class > {CLS_STAR})"),
        (~star, ORANGE, "other sources"),
    )
    for of, color, name in kinds:
        k = use[of]
        group = np.digitize(spread[k], edges) - 1
        lo, mid, hi = _percentiles(group, mag[k] - total[k], len(centers))
        right.fill_between(centers, lo, hi, color=color, alpha=0.25, lw=0)
        label = f"{len(k)} {name}"
        right.plot(centers, mid, color=color, marker="o", ms=3, lw=1.5, label=label)
    _note_if_empty(right, len(use))
    right.axhline(0, color=INK, lw=0.8, zorder=0)
    right.axvline(0, color=INK, lw=0.8, zorder=0)
    right.legend(loc="upper left", fontsize=9)
    right.set_title(f"S/N $\\geq$ {EXTENDED_SNR}, also in SX: median and 16-84 %")
    right.set_xlim(*SPREAD)
    right.set_ylim(*LOSS)
    right.set_xlabel("SPREAD_MODEL")
    right.set_ylabel("PSF $-$ total SExtractor magnitude (SX_MAGTOT)")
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
    catalog: QTable,
    fitted: Table,
    sources: Table,
    gaia: tuple[SkyCoord, np.ndarray, np.ndarray],
    inputs: PsfInputs,
    dpi: int,
) -> None:
    """
    Are the PSF positions and their errors right against Gaia? Left: median and robust
    scatter (1.4826 MAD) of PSF minus Gaia position of the GOOD rows, with the scatter of
    the SX positions of the same sources. Right: robust width of the difference in units
    of its error. Matches as the astrometry QC of the SX list (``gaia_refscatter``).

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : QTable
        ``build_catalog``.
    fitted : Table
        ``TileFit.fit`` after ``assign_sources``.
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

    catalog = catalog[: len(fitted)]
    ra, dec, mjd, magerr = (
        np.asarray(catalog[c], float) for c in ("RA_ICRS", "DEC_ICRS", "MJD", "MAGERR")
    )
    match = gaia_refscatter(
        ra, dec, mjd, ~np.asarray(catalog["GOOD"]), magerr, reference=gaia[0]
    )
    row = match["rows"]
    mag = np.asarray(catalog["MAG"], float)[row]
    diff = np.array([match["dx"], match["dy"]])  # PSF - Gaia
    errors = np.array([np.asarray(catalog[c], float)[row] for c in ("RAERR", "DECERR")])
    # Gaia moved from the epoch of its position errors to that of the source
    years = (Time(mjd[row], format="mjd") - gaia[0].obstime).to_value("yr")
    errors_gaia, errors_pm = (e[:, match["reference"]] for e in gaia[1:])
    pull = diff / np.sqrt(errors**2 + errors_gaia**2 + (errors_pm * years) ** 2)

    # the same sources in the SX list
    sx = sources[np.asarray(fitted["SX_ROW"])[row]]
    both = (np.asarray(catalog["SX_MATCH"])[row] == 1) & np.asarray(sx["CLEAN"])
    there = SkyCoord(sx["RA"][both], sx["DEC"][both], unit="deg")
    here = SkyCoord(ra[row[both]], dec[row[both]], unit="deg")
    shift = [v.to_value("mas") for v in there.spherical_offsets_to(here)]
    diff_sx = diff[:, both] - shift

    fig = plt.figure(figsize=(15, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    top = fig.add_subplot(grid[0, 0])
    low = fig.add_subplot(grid[1, 0], sharex=top)
    right = fig.add_subplot(grid[:, 1])
    _title(fig, inputs, "are the PSF positions and their errors right against Gaia?")
    if len(row) < MIN_SOURCES:
        for ax in (top, low, right):
            _too_few(ax, len(row))
        _save(fig, path, dpi)
        return
    lo, hi = np.floor(mag.min() / GAIA_BIN), np.floor(mag.max() / GAIA_BIN)
    edges = np.arange(lo, hi + 1.5) * GAIA_BIN
    axes = zip(("RA cos(Dec)", "Dec"), (BLUE, ORANGE), diff, diff_sx, pull)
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
    for ax, n in ((top, len(row)), (low, both.sum()), (right, len(row))):
        _note_if_empty(ax, n)
    where = (
        f"{len(row)} GOOD rows with a Gaia star, {mag.min():.1f}-{mag.max():.1f} mag"
    )
    top.set_title(where)
    top.axhline(0, color=INK, lw=0.8, zorder=0)
    top.set_ylabel("Median PSF $-$ Gaia (mas)")
    top.tick_params(labelbottom=False)
    top.legend(fontsize=9)
    low.set_ylabel("1.4826 MAD of catalog $-$ Gaia (mas)")
    low.set_ylim(0, None)
    low.legend(
        fontsize=9, title=f"the {both.sum()} also in the SX list", loc="upper left"
    )
    right.axhline(1, color=INK, lw=0.8, zorder=0)
    right.set_ylim(0, max(2, right.get_ylim()[1]))
    right.set_ylabel(
        r"1.4826 MAD of (PSF $-$ Gaia) / $\sqrt{\sigma^2 + \sigma_{Gaia}^2}$"
    )
    right.set_title("Difference in units of its error: 1 if the errors are right")
    right.legend(fontsize=9)
    for ax in (low, right):
        ax.set_xlabel(f"{inputs.band} (PSF, mag)")
    for ax in (top, low, right):
        _ticks(ax)
    top.tick_params(labelbottom=False)
    _save(fig, path, dpi)


def plot_quality(
    path: str, catalog: QTable, ref: Reference, inputs: PsfInputs, dpi: int
) -> None:
    """
    Where does the fit go wrong? RCHI2 (left) and FRACFLUX (right) of the GOOD rows
    against the magnitude.

    Parameters
    ----------
    path : str
        Output (PDF).
    catalog : QTable
        ``build_catalog``.
    ref : Reference
        ``read_reference``; its bright limit is drawn.
    inputs : PsfInputs
        Of the tile.
    dpi : int
        Resolution of the images.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patheffects import withStroke

    good = np.asarray(catalog["GOOD"])
    mag, chi2, fracflux = (
        np.asarray(catalog[c], float)[good] for c in ("MAG", "RCHI2", "FRACFLUX")
    )
    in_sx = np.asarray(catalog["SX_MATCH"])[good] > 0
    fig, (left, right) = plt.subplots(ncols=2, figsize=(15, 6), layout="constrained")
    _title(fig, inputs, "where does the fit go wrong?")
    edges = _magnitude_edges(mag)  # and from 1 mag above the limit of the calibration
    first = min(edges[0], np.floor((ref.limits[0] - 1) / MAG_BIN) * MAG_BIN)
    edges = np.arange(first, edges[-1] + MAG_BIN / 2, MAG_BIN)
    n = f"{len(mag)} GOOD rows"
    limit = {"color": "crimson", "ls": "--", "lw": 1.8}
    limit["label"] = f"bright limit of the calibration ({ref.limits[0]:.2f} mag)"
    if len(mag) < MIN_SOURCES:
        for ax in (left, right):
            _too_few(ax, len(mag))
    else:
        cells = np.geomspace(*RCHI2, 121)
        _density(fig, left, edges, mag, chi2, cells)
        x, median, _ = binned_median_sigma(mag, chi2, edges, MIN_SOURCES)
        kw = {"lw": 2, "path_effects": [withStroke(linewidth=4, foreground=INK)]}
        left.plot(x, median, color=ORANGE, label="median", **kw)
        _density(fig, right, edges, mag, fracflux, np.linspace(0, 1.05, 106))
        for of, color, name in ((in_sx, ORANGE, "with"), (~in_sx, "white", "without")):
            x, median, _ = binned_median_sigma(
                mag[of], fracflux[of], edges, MIN_SOURCES
            )
            label = f"median of the {of.sum()} rows {name} an SX source"
            right.plot(x, median, color=color, label=label, **kw)
        for ax in (left, right):
            ax.axvline(ref.limits[0], **limit)
            ax.legend(loc="lower left", fontsize=9)
    left.set_yscale("log")
    left.set_ylim(*RCHI2)
    left.axhline(1, color=INK, lw=0.8)
    right.set_ylim(0, 1.05)
    left.set_ylabel("RCHI2")
    right.set_ylabel("FRACFLUX (share of the light that is of this source)")
    for ax in (left, right):
        ax.set_title(n)
        ax.set_xlabel(f"{inputs.band} (PSF, mag)")
    _save(fig, path, dpi)

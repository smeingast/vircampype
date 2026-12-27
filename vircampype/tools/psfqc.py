"""QC plots of the tile PSF photometry (4.0).

- ``<tile>.psf.phot.1D.pdf``: difference to 2MASS, as the phot.1D plot of SExtractor (SX).
- ``<tile>.psf.compare.pdf``: difference to the SX magnitudes and the image without sky and
  sources.
"""

import logging
import os

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import QTable

from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.plottools import draw_phot_reference
from vircampype.tools.psfinputs import PsfInputs, named_errors
from vircampype.tools.psfrows import MATCH_ARCSEC, Reference

log = logging.getLogger(__name__)

__all__ = ["binned_residual", "plot_compare", "plot_reference"]

BIN = 32  # px of the tile per pixel of the residual image
MIN_SHARE = 0.25  # of the pixels of a bin that must be usable
SCALE_PERCENTILE = 98  # of the absolute residual: end of the color scale
CLS_STAR = 0.5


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

    use = catalog["VALID"] & (catalog["ORIGIN"] == 0)
    sky = SkyCoord(catalog["RA_ICRS"][use], catalog["DEC_ICRS"][use], unit="deg")
    i, d, _ = sky.match_to_catalog_sky(ref.sky)
    near = d.arcsec < MATCH_ARCSEC
    x = ref.mag[i[near]]
    y = x - np.asarray(catalog["MAG"], float)[use][near]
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
    from matplotlib.colors import LinearSegmentedColormap

    with named_errors(path_sources):
        d = fits.getdata(path_sources, 1)
        ids = np.char.strip(np.asarray(d["ID"], "U20"))
        mag, cls = np.asarray(d["MAG"], float), np.asarray(d["CLS"], float)
        star = ~np.asarray(d["CFLG"], bool) & (cls > CLS_STAR)
    if len(ids) == 0:
        raise PipelineValueError(f"{path_sources}: no sources")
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
    cmap = LinearSegmentedColormap.from_list(
        "residual", ["#104281", "#2a78d6", "#efefef", "#e34948", "#8c1c1c"]
    )
    cmap.set_bad("0.75")
    ny, nx = residual.shape
    image = right.imshow(
        residual,
        origin="lower",
        extent=(0, nx * BIN, 0, ny * BIN),
        cmap=cmap,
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

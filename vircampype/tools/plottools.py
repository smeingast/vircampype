import warnings

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, MultipleLocator
from sklearn.neighbors import KernelDensity

from vircampype.tools.wcstools import binned_median_sigma

__all__ = [
    "plot_value_detector",
    "get_plotgrid",
    "point_density",
    "draw_phot_reference",
    "astr_half_range",
    "draw_astr_refscatter",
    "draw_astr_pixerror1d",
]

# Reference photometry QC: fixed scales, so that frames of different products and
# versions can be compared (and blinked). Magma without its pale end, so that the
# dense core stays visible on white; a Gaussian KDE of bandwidth 0.1 mag cannot peak
# above 1 / (0.1 sqrt(2 pi)) = 3.99.
PHOT_DENSITY_CMAP = ListedColormap(
    matplotlib.colormaps["magma"](np.linspace(0, 0.85, 256))
)
PHOT_DENSITY_VMAX = 1.5  # log10 stars per cell (real tiles reach 1.1 to 1.3)
PHOT_KDE_BANDWIDTH = 0.1
PHOT_KDE_PEAK = 4.0

# Astrometric residual scatter QC (SCAMP ASTR_REFERROR2D look): fixed frame, pale red
# log density under black dots, grey (all) and red (high S/N) marginals
ASTR_SCATTER_CMAP = LinearSegmentedColormap.from_list(
    "astr_scatter", ["#fbe4e4", "#e89393", "#b22a2a"]
)
ASTR_SCATTER_GREY = "0.45"
ASTR_SCATTER_RED = "#d62728"


def plot_value_detector(
    values,
    path,
    errors=None,
    ylabel=None,
    yrange=None,
    axis_size=5,
    hlines=None,
    dpi=300,
):
    """
    Generates a plot to display a single statistical value (e.g. dark current or gain)
    for each detector.

    Parameters
    ----------
    values : list, np.ndarray
        Values for each detector.
    path : str
        Path of output plot.
    errors : list, np.ndarray
        Errors associated with each value
    ylabel : optional, str
        Label for Y axis.
    yrange : optional, tuple
        Limits for Y axis.
    axis_size : optional, int
        Axis size. Default is 5.
    hlines : optional, iterable, list
        Optionally specify values where horizontal lines should be drawn.

    """

    # Import matplotlib after launch
    import matplotlib.pyplot as plt

    # Get y axis range
    if yrange is None:
        if errors is not None:
            yrange = (
                np.min(np.array(values) - np.array(errors)) - 0.1 * np.std(values),
                np.max(np.array(values) + np.array(errors)) + 0.1 * np.std(values),
            )
        else:
            yrange = [np.min(values) - np.std(values), np.max(values) + np.std(values)]

    # Create figure
    fig, ax = plt.subplots(
        nrows=1, ncols=1, **{"figsize": [axis_size, axis_size * 0.6]}
    )

    # Draw vertical dashed lines for each detector
    ax.vlines(
        np.arange(len(values)) + 1,
        ymin=yrange[0],
        ymax=yrange[1],
        linestyles="dashed",
        lw=0.5,
        colors="grey",
        zorder=0,
        alpha=0.8,
    )

    # Draw horizontal lines if requested
    if hlines is not None:
        for h in hlines:
            ax.axhline(h, linestyle="solid", lw=0.5, c="grey", zorder=0, alpha=0.8)

    # Draw data
    if errors is not None:
        ax.errorbar(
            np.arange(len(values)) + 1,
            values,
            yerr=errors,
            fmt="none",
            ecolor="#08519c",
            capsize=3,
            zorder=1,
            lw=1.0,
        )

    ax.scatter(
        np.arange(len(values)) + 1,
        values,
        facecolor="white",
        edgecolor="#08519c",
        lw=1.0,
        s=25,
        marker="o",
        zorder=2,
        rasterized=True,
    )

    # Adjust axes
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Detector ID")

    # Set range
    ax.set_xlim(0, len(values) + 1)
    ax.set_ylim(*yrange)

    # Set ticks
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.set_xticks(np.arange(len(values)) + 1)

    # Save plot
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="tight_layout : falling back to Agg renderer"
        )
        fig.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close("all")


def get_plotgrid(layout, xsize=4, ysize=4):
    """
    Generates a matplotlib grid for the focal plane array

    Parameters
    ----------
    layout : iterable
        Layout of detectors. e.g. for Vircam [4, 4].
    xsize : float, int, optional
        X size of subplots in cm (default is 4)
    ysize : float, int, optional
        Y size of subplots in cm (default is 4)

    Returns
    -------
    tuple
        Tuple containing (Figure object, grid object, and focal plane layout)

    """

    # Import matplotlib after launch
    import matplotlib.pyplot as plt

    # Create figure
    fig, axes = plt.subplots(
        ncols=layout[0],
        nrows=layout[1],
        **{"figsize": (layout[0] * xsize, layout[1] * ysize)},
        gridspec_kw={
            "hspace": 0.1,
            "wspace": 0.1,
            "left": 0.1,
            "right": 0.9,
            "bottom": 0.1,
            "top": 0.9,
        },
    )

    # Rearrange axes order
    if np.prod(layout) > 1:
        axes_new = axes.copy()
        axes_new[3] = axes[0]
        axes_new[2] = axes[1]
        axes_new[1] = axes[2]
        axes_new[0] = axes[3]
        axes = axes_new

        # Flip
        axes = np.fliplr(axes)

    # Return figure, grid, and focal plane array layout
    return fig, axes


def point_density(
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    nx: int = 320,
    ny: int = 240,
) -> np.ndarray:
    """Number of points in the 2D histogram cell of each point (all inside the limits)."""
    counts, xedges, yedges = np.histogram2d(x, y, bins=(nx, ny), range=(xlim, ylim))
    ix = np.clip(np.searchsorted(xedges, x, side="right") - 1, 0, nx - 1)
    iy = np.clip(np.searchsorted(yedges, y, side="right") - 1, 0, ny - 1)
    return counts[ix, iy]


def _mad_mmag(values: np.ndarray) -> float:
    """Normalized median absolute deviation in mmag."""
    return 1482.6 * float(np.median(np.abs(values - np.median(values))))


def draw_phot_reference(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    mag_range: tuple[float, float],
    fontsize: float = 9,
):
    """
    Draw one panel of the reference photometry QC: reference magnitude against the
    difference to the reference, with all scales fixed.

    Points are colored by the log of their local density, densest last. On top: the
    running median (solid) and 16/84 percentiles (dashed) in 0.5 mag bins with at
    least 20 stars, the reference range (dashed crimson), a Gaussian KDE of the
    differences in the reference range on the right, and a box with N, median and
    MAD (mmag) of the reference range and two bright bins. The axes limits are set
    here; the KDE uses a twin axis, which is returned.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    x, y : np.ndarray
        Reference magnitude and difference (reference minus catalog). Masked and
        non-finite values are ignored.
    xlim, ylim : tuple[float, float]
        Axes limits.
    mag_range : tuple[float, float]
        Reference range (mag).
    fontsize : float, optional
        Font size of the box.

    Returns
    -------
    matplotlib.axes.Axes
        The twin axis of the KDE.
    """
    x = np.ma.filled(np.ma.asarray(x, dtype=float), np.nan)
    y = np.ma.filled(np.ma.asarray(y, dtype=float), np.nan)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]

    ax.axhline(0, zorder=1, c="black", alpha=0.5)

    # Points inside the axes, by density
    inside = (x >= xlim[0]) & (x <= xlim[1]) & (y >= ylim[0]) & (y <= ylim[1])
    if inside.any():
        xi, yi = x[inside], y[inside]
        density = point_density(xi, yi, xlim, ylim)
        order = np.argsort(density)
        ax.scatter(
            xi[order],
            yi[order],
            c=np.log10(density[order]),
            s=4,
            lw=0,
            cmap=PHOT_DENSITY_CMAP,
            vmin=0,
            vmax=PHOT_DENSITY_VMAX,
            zorder=0,
            rasterized=True,
        )

    # Running median and percentiles
    centers, percentiles = [], []
    edges = np.arange(xlim[0], xlim[1] + 0.25, 0.5)
    for lo, hi in zip(edges[:-1], edges[1:]):
        values = y[(x >= lo) & (x < hi)]
        if len(values) >= 20:
            centers.append(0.5 * (lo + hi))
            percentiles.append(np.percentile(values, [16, 50, 84]))
    if centers:
        p16, p50, p84 = np.array(percentiles).T
        ax.plot(centers, p50, ls="-", c="cyan", lw=0.9)
        ax.plot(centers, p16, ls="--", c="cyan", lw=0.9)
        ax.plot(centers, p84, ls="--", c="cyan", lw=0.9)

    # Reference range
    for mag in mag_range:
        ax.axvline(mag, c="crimson", ls="--", lw=0.8)
    in_range = (x >= mag_range[0]) & (x <= mag_range[1])

    # KDE on a fixed scale, in the right part of the panel
    ax_kde = ax.twiny()
    ax_kde.set_xlim(-6 * PHOT_KDE_PEAK, 1.05 * PHOT_KDE_PEAK)
    sample = y[in_range]
    if len(sample) >= 2 and np.ptp(sample) > 0:
        grid = np.arange(ylim[0], ylim[1] + 0.005, 0.01)
        kde = KernelDensity(kernel="gaussian", bandwidth=PHOT_KDE_BANDWIDTH)
        density_kde = np.exp(
            kde.fit(sample.reshape(-1, 1)).score_samples(grid.reshape(-1, 1))
        )
        ax_kde.plot(density_kde, grid, lw=1, c="black", alpha=0.8)
    ax_kde.axis("off")

    # Fixed text box: a few mmag cannot be seen on these axes
    rows = [f"{'bin':>9}{'N':>7}{'med':>7}{'MAD':>7}"]
    for lo, hi, sel in (
        (*mag_range, in_range),
        (13.0, 14.0, (x >= 13) & (x < 14)),
        (14.0, 15.0, (x >= 14) & (x < 15)),
    ):
        n = int(sel.sum())
        med = 1000 * float(np.median(y[sel])) if n else np.nan
        mad = _mad_mmag(y[sel]) if n else np.nan
        rows.append(f"{lo:4.1f}-{hi:4.1f}{n:7d}{med:7.0f}{mad:7.0f}")
    ax.text(
        0.025,
        0.965,
        "\n".join(rows),
        transform=ax.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=fontsize,
        bbox=dict(
            facecolor="white", edgecolor="0.7", alpha=0.9, boxstyle="round,pad=0.3"
        ),
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax_kde.set_ylim(*ylim)
    return ax_kde


def astr_half_range(dx: np.ndarray, dy: np.ndarray) -> float:
    """
    Half range (mas) shared by the astrometric residual plots: the 95th percentile of
    max(|dx|, |dy|) over all matches, rounded up to 5 mas, at least 5 mas.
    """
    r = np.maximum(np.abs(np.asarray(dx, float)), np.abs(np.asarray(dy, float)))
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return 5.0
    return max(5.0, 5.0 * float(np.ceil(np.percentile(r, 95) / 5.0)))


def draw_astr_refscatter(
    ax,
    result: dict,
    half_range: float | None = None,
    min_sources: int = 10,
    fontsize: float = 14,
) -> list[str]:
    """
    Draw the catalog-minus-Gaia offsets of ``gaia_refscatter`` on a square frame of
    +-``half_range`` mas. By default the frame follows the data
    (``astr_half_range``).

    Layers: a 200 x 200 log density (pale red), the offsets as small black dots,
    dashed zero lines, and the marginal distributions (400 bins smoothed with a
    Gaussian of 2 bins, each normalized to its own peak, at most 22 % of the frame) drawn inward from the bottom (RA) and
    left (Dec) axes: grey for all matches, red for the high-S/N sample if it has at
    least ``min_sources`` stars. A box gives N, median and scaled MAD per axis of
    each sample (statistics of all matches, inside and outside the frame) and the
    number outside the frame.

    Returns
    -------
    list[str]
        Rows of the statistics box (the high-S/N row only with ``min_sources``).
    """
    from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker

    dx, dy, hisnr = result["dx"], result["dy"], result["hisnr"]
    if half_range is None:
        half_range = astr_half_range(dx, dy)
    lim = (-half_range, half_range)
    inside = (np.abs(dx) <= half_range) & (np.abs(dy) <= half_range)

    # Density (empty bins white) and points
    counts, _, _ = np.histogram2d(dx[inside], dy[inside], bins=200, range=(lim, lim))
    if counts.max() > 0:
        ax.imshow(
            np.ma.masked_equal(counts.T, 0),
            origin="lower",
            extent=(*lim, *lim),
            cmap=ASTR_SCATTER_CMAP,
            norm=LogNorm(vmin=1, vmax=max(counts.max(), 2)),
            interpolation="nearest",
            zorder=0,
            rasterized=True,
        )
    ax.scatter(
        dx[inside],
        dy[inside],
        s=2,
        c="black",
        alpha=0.35,
        lw=0,
        zorder=1,
        rasterized=True,
    )
    ax.axhline(0, c="0.5", ls="--", lw=0.6, zorder=2)
    ax.axvline(0, c="0.5", ls="--", lw=0.6, zorder=2)

    # Marginals, inward from the bottom and left axes
    edges = np.linspace(*lim, 401)
    centers = 0.5 * (edges[1:] + edges[:-1])
    height = 0.22 * 2 * half_range
    samples = [(np.ones(len(dx), dtype=bool), ASTR_SCATTER_GREY)]
    if hisnr.sum() >= min_sources:
        samples.append((hisnr, ASTR_SCATTER_RED))
    for sel, color in samples:
        # 400 bins across the frame, smoothed with a Gaussian of 2 bins sigma
        kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
        kernel /= kernel.sum()
        hx = np.convolve(np.histogram(dx[sel], bins=edges)[0], kernel, mode="same")
        hy = np.convolve(np.histogram(dy[sel], bins=edges)[0], kernel, mode="same")
        if hx.max() > 0:
            ax.plot(
                centers, -half_range + height * hx / hx.max(), c=color, lw=1.2, zorder=3
            )
        if hy.max() > 0:
            ax.plot(
                -half_range + height * hy / hy.max(), centers, c=color, lw=1.2, zorder=3
            )

    # Statistics box
    stat_rows = [(f"{'':<9}{'N':>8}{'median (mas)':>16}{'sigma (mas)':>15}", "black")]
    labels = [("all", "All", ASTR_SCATTER_GREY)]
    if hisnr.sum() >= min_sources:
        labels.append(("hisnr", "High S/N", ASTR_SCATTER_RED))
    for key, label, color in labels:
        n, mx, my, sx, sy = result["stats"][key]
        median, sigma = f"({mx:+.1f}, {my:+.1f})", f"({sx:.1f}, {sy:.1f})"
        stat_rows.append((f"{label:<9}{n:>8,d}{median:>16}{sigma:>15}", color))
    n_out = int((~inside).sum())
    frac = 100 * n_out / len(dx) if len(dx) else 0.0
    stat_rows.append((f"Outside frame: {n_out:,d} ({frac:.1f}%)", "black"))
    stat_rows.append(("(x, y) = (RA cos Dec, Dec); sigma = 1.4826 MAD", "black"))
    if len(labels) > 1:
        stat_rows.append(("High S/N: 0 < MAGERR < 0.0217 mag", "black"))
    box = AnchoredOffsetbox(
        loc="upper right",
        child=VPacker(
            children=[
                TextArea(
                    text,
                    textprops=dict(color=color, family="monospace", fontsize=fontsize),
                )
                for text, color in stat_rows
            ],
            align="left",
            pad=0,
            sep=2,
        ),
        pad=0.4,
        borderpad=0.6,
        frameon=True,
    )
    box.patch.set(facecolor="white", edgecolor="0.7", alpha=0.85)
    box.patch.set_boxstyle("round,pad=0.3")
    box.set_zorder(4)
    ax.add_artist(box)

    # Axes
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=6, symmetric=True))
        axis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.tick_params(which="major", length=8, labelsize=fontsize)
    ax.tick_params(which="minor", length=4)
    ax.set_xlabel(r"$\Delta\alpha\cos\delta$ (mas)", fontsize=fontsize)
    ax.set_ylabel(r"$\Delta\delta$ (mas)", fontsize=fontsize)
    return [text for text, _ in stat_rows]


def draw_astr_pixerror1d(
    axes,
    result: dict,
    x: np.ndarray,
    y: np.ndarray,
    naxis: tuple[int, int],
    detector: bool = False,
    half_range: float | None = None,
    nbins: int = 32,
    min_sources: int = 20,
    fontsize: float = 14,
) -> dict:
    """
    Draw the catalog-minus-Gaia offsets of ``gaia_refscatter`` against pixel position
    (SCAMP ASTR_PIXERROR1D look) on a 2 x 2 grid: rows RA cos Dec and Dec offsets,
    columns X and Y (FITS pixels, 1-based). All panels share the residual range of
    ``draw_astr_refscatter`` (``astr_half_range``).

    Layers per panel: a 200 x 150 log density (pale red), the offsets as faint black
    dots, a dashed zero line, and in ``nbins`` equal bins across the axis the median
    (black) with a grey band of +-1.4826 MAD of all matches and the median of the
    high-S/N matches (red). Bins with fewer than ``min_sources`` stars of a sample are
    left empty (the line breaks). Statistics use all matches, inside and outside
    the frame.

    Parameters
    ----------
    axes : array-like
        2 x 2 axes.
    result : dict
        ``gaia_refscatter`` result.
    x, y : np.ndarray
        Pixel position of each accepted match (``result["rows"]``).
    naxis : tuple[int, int]
        Image size (NAXIS1, NAXIS2); the X and Y axes span 0.5 to NAXIS + 0.5.
    detector : bool, optional
        Label the axes "Stack X/Y" (stacks: pooled positions of the stack extensions).

    Returns
    -------
    dict
        Per panel key (component, axis) with component in ``dx``/``dy`` and axis in
        ``x``/``y``: bin centers, all-match median, sigma and high-S/N median.
    """
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    axes = np.asarray(axes)
    hisnr = result["hisnr"]
    if half_range is None:
        half_range = astr_half_range(result["dx"], result["dy"])
    lim = (-half_range, half_range)
    halo = [patheffects.withStroke(linewidth=4.5, foreground="white")]
    word = "Stack" if detector else "Image"
    binned = {}
    for row, (comp, label) in enumerate(
        (("dx", r"$\Delta\alpha\cos\delta$ (mas)"), ("dy", r"$\Delta\delta$ (mas)"))
    ):
        res = np.asarray(result[comp], dtype=float)
        for col, (axis, pos, size) in enumerate(
            (("x", x, naxis[0]), ("y", y, naxis[1]))
        ):
            ax = axes[row, col]
            pos = np.asarray(pos, dtype=float)
            plim = (0.5, size + 0.5)

            # Density (empty cells white) and points
            counts, _, _ = np.histogram2d(pos, res, bins=(200, 150), range=(plim, lim))
            if counts.max() > 0:
                ax.imshow(
                    np.ma.masked_equal(counts.T, 0),
                    origin="lower",
                    extent=(*plim, *lim),
                    aspect="auto",
                    cmap=ASTR_SCATTER_CMAP,
                    norm=LogNorm(vmin=1, vmax=max(counts.max(), 2)),
                    interpolation="nearest",
                    zorder=0,
                    rasterized=True,
                )
            inside = np.abs(res) <= half_range
            ax.scatter(
                pos[inside],
                res[inside],
                s=1,
                c="black",
                alpha=0.2,
                lw=0,
                zorder=1,
                rasterized=True,
            )
            ax.axhline(0, c="0.3", ls="--", lw=0.8, zorder=2)

            # Binned median, scatter band and high-S/N median
            edges = np.linspace(*plim, nbins + 1)
            centers, med, sig = binned_median_sigma(pos, res, edges, min_sources)
            med_hi = binned_median_sigma(pos[hisnr], res[hisnr], edges, min_sources)[1]
            binned[(comp, axis)] = (centers, med, sig, med_hi)
            ok = np.isfinite(med)
            ax.fill_between(
                centers,
                med - sig,
                med + sig,
                where=ok,
                color=ASTR_SCATTER_GREY,
                alpha=0.3,
                lw=0,
                zorder=3,
            )
            for edge in (med - sig, med + sig):
                ax.plot(
                    centers,
                    edge,
                    c="0.25",
                    lw=1.0,
                    zorder=3,
                    path_effects=[
                        patheffects.withStroke(linewidth=3, foreground="white")
                    ],
                )
            # Black under a thinner red, so both stay visible where they coincide
            ax.plot(
                centers,
                med,
                c="black",
                lw=3.0,
                marker="o",
                ms=3,
                zorder=4,
                path_effects=halo,
            )
            ax.plot(
                centers, med_hi, c=ASTR_SCATTER_RED, lw=1.4, marker="o", ms=2, zorder=5
            )

            # Axes
            ax.set_xlim(*plim)
            ax.set_ylim(*lim)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6, symmetric=True))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            for a in (ax.xaxis, ax.yaxis):
                a.set_minor_locator(AutoMinorLocator())
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.tick_params(which="major", length=8, labelsize=fontsize)
            ax.tick_params(which="minor", length=4)
            if row == 1:
                ax.set_xlabel(f"{word} {axis.upper()} (pixel)", fontsize=fontsize)
            else:
                ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_ylabel(label, fontsize=fontsize)
            else:
                ax.tick_params(labelleft=False)

    # One legend for the figure, above the panels
    n_all, n_hi = len(hisnr), int(np.sum(hisnr))
    handles = [
        Line2D([], [], c="black", lw=3.0, label=f"Median, all (N={n_all:,d})"),
        Patch(
            facecolor=(0.45, 0.45, 0.45, 0.3),
            edgecolor="0.25",
            label="Median +- 1.4826 MAD, all",
        ),
        Line2D(
            [], [], c=ASTR_SCATTER_RED, lw=1.4, label=f"Median, high S/N (N={n_hi:,d})"
        ),
    ]
    axes[0, 0].figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=3,
        frameon=False,
        fontsize=fontsize,
    )
    return binned

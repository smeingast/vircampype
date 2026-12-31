"""Radial wing laws of the PSF for the tile PSF photometry (4.0).

The PSFEx models of the stack detectors end at 12 px and are used to 7 px. The light
farther out comes from a radial law S(r) = surface brightness per pixel / flux inside
r <= 6 px, measured from the azimuthal medians (neighbors masked) around

- unsaturated stars (peak 0.2-0.75 SATURATE), whose flux inside 6 px is measured: they
  fix the absolute scale;
- isolated saturated stars, brighter than 11.5 mag in 2MASS;
- the same brighter than 7.5 mag out to 415 px, which reach the outer halo.

The 2MASS magnitudes are those of the band of the tile.

Every star has a flux F and a constant sky c, fitted to the current law; the law is the
median of (profile - c) / F over the stars that are bright enough in a ring; repeated
until stable. The azimuthal median leaves out diffraction spikes.

A model with unit flux inside 6 px loses the light it has farther out, and that share
depends on the seeing. So every stack gets its own law, measured on the stack pasted on
the tile grid with the catalog and the saturated stars of the tile, and every detector a
scale g that gives all of them the same flux inside R_TOTAL:

    g = (1 + W_tile) / (1 + W_stack + dev)

W is the flux in 6-30 px in units of the flux inside 6 px, dev the difference between the
detector and its stack in the light at 6.5-12 px (median of the unsaturated stars).
Beyond R_TOTAL the halo does not depend on the seeing: law of the tile / g. A star that
sees the mean PSF of the tile keeps the flux unit (r <= 6 px).

Pixel coordinates are 0-based.
"""

import logging
import warnings
from dataclasses import dataclass, replace

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from vircampype.fits.tables.sources import MasterPhotometry2Mass
from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.psfinputs import (
    BANDS,
    PsfInputs,
    StackHdu,
    named_errors,
    read_pixels,
)

log = logging.getLogger(__name__)

__all__ = [
    "RNORM",
    "Wing",
    "load_wings",
    "measure_wings",
    "saturated_stars",
]

RNORM = 6.0  # radius of the unit flux (px)
# fmt: off
EDGES = np.array(  # rings (px)
    [0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 12, 13.5, 15, 17, 19, 21.5,
     24, 27, 30, 34, 38, 43, 48, 54, 60, 67, 75, 85, 95, 107, 120, 135, 150, 170, 190,
     215, 240, 270, 300, 330, 370, 415],
    dtype=float,
)
# fmt: on
RADII = np.sqrt((EDGES[1:] ** 2 + EDGES[:-1] ** 2) / 2)  # median radius of a ring
HALF_NEAR, HALF_FAR = 160, 415  # half size of the star cutouts (px)
R_NEAR = 3.5  # inner end of the tables (px)
R_FAR = 290.0  # outer end of the tile table; power law beyond (S there is 1e-8)
MIN_SIGNAL = 2.0  # a star counts in a ring above this expected surface brightness (adu)
N_UNSAT = 600  # unsaturated stars used at most
R_TOTAL = 30.0  # px; the laws of the stacks agree there
R_LIGHT = (6.4, 11.9)  # median radii of the rings used for single detectors (px)
MIN_STARS = 15  # per detector, else dev = 0
R_2MASS = 9.0  # 2MASS star of a saturated star, pieces of its core (px)
# Saturated pixels farther from their 2MASS star are not that star (px). Measured: stars
# that moved are up to 23 px away; persistence, bad columns and stars that 2MASS does not
# have come from 47 px on, ghosts of the brightest star from 26 px on
R_OWNER = 30.0
R_CATALOG = 1.5  # source of the tile catalog on such pixels (px), or no star


@dataclass(frozen=True)
class _Field:
    """One image on the tile grid with the catalog and saturated stars of the tile."""

    image: np.ndarray
    weight: np.ndarray
    satmap: np.ndarray
    saturate: float
    x: np.ndarray  # catalog
    y: np.ndarray
    flux_max: np.ndarray
    flags: np.ndarray
    ellipticity: np.ndarray
    sat: Table  # see saturated_stars


class Wing:
    """Smooth radial law: monotone cubic interpolation of log S in log r through the
    table, power law beyond its ends (``slope``: the outer one)."""

    def __init__(self, r: np.ndarray, s: np.ndarray):
        self.r, self.s = np.asarray(r, dtype=float), np.asarray(s, dtype=float)
        if not (self.r.ndim == 1 and self.r.shape == self.s.shape and len(self.r) >= 5):
            raise PipelineValueError("wing law: needs 5 or more pairs of values")
        for v in (self.r, self.s):
            if not (np.isfinite(v).all() and (v > 0).all()):
                raise PipelineValueError("wing law: needs finite positive values")
        if not (np.diff(self.r) > 0).all():
            raise PipelineValueError("wing law: radii do not increase")
        self._f = PchipInterpolator(np.log(self.r), np.log(self.s))
        lr, ls = np.log(self.r), np.log(self.s)
        self._low = (ls[1] - ls[0]) / (lr[1] - lr[0])
        self.slope = (ls[-1] - ls[-3]) / (lr[-1] - lr[-3])
        if not (np.isfinite(self.slope) and self.slope < 0):
            raise PipelineValueError(
                f"wing law: outer slope {self.slope:.3g}, must be negative"
            )

    def __call__(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        x = np.log(np.clip(r, self.r[0], self.r[-1]))
        low = self._low * np.log(np.clip(r, 0.5, self.r[0]) / self.r[0])
        high = self.slope * np.log(np.maximum(r, self.r[-1]) / self.r[-1])
        return np.exp(self._f(x) + low + high)

    def flux(self, a: float, b: float) -> float:
        """Flux between the radii a and b (px)."""
        r = np.arange(a, b, 0.02) + 0.01
        return float((2 * np.pi * r * self(r) * 0.02).sum())


def _center(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Center of a group of pixels: holes filled, then the mean of the pixels at least
    half as deep inside the group as the deepest one. An arm along a spike or a ghost is
    thinner than the core and does not count."""
    x0, y0 = x.min(), y.min()
    group = np.zeros((y.max() - y0 + 1, x.max() - x0 + 1), bool)
    group[y - y0, x - x0] = True
    depth = np.pad(ndimage.binary_fill_holes(group), 1)
    depth = ndimage.distance_transform_edt(depth)[1:-1, 1:-1]
    rows, columns = np.nonzero(depth >= depth.max() / 2)
    return float(columns.mean() + x0), float(rows.mean() + y0)


def saturated_stars(
    satmap: np.ndarray,
    header: fits.Header,
    path_2mass: str,
    column: str,
    xy: np.ndarray,
) -> Table:
    """
    Saturated stars, from the connected groups of saturated pixels.

    A group belongs to the 2MASS star that gives it the most light, with a halo that falls
    as r^-3: the pieces of a broken ring, and ghosts, go to their star. The center is that
    of the pixels: of the group nearest to the 2MASS star and all others of the star
    within 9 px of it. It is not the 2MASS position, stars can have moved by more than
    20 px since then.

    A group more than 30 px from its 2MASS star is a star of its own if a source of the
    tile catalog is on it: 2MASS misses stars in the light of a very bright one. All
    others are persistence, bad columns or ghosts and give no source. If a star has
    several groups and there is a source on each of them, they are close stars that 2MASS
    sees as one, and stay separate; the pieces of a ring do not all have a source.

    Parameters
    ----------
    satmap : ndarray
        Saturation map of the tile, above 0 where a pixel is saturated.
    header : astropy.io.fits.Header
        Header of the tile with its WCS.
    path_2mass : str
        2MASS master of the tile.
    column : str
        Magnitude in the band of the tile.
    xy : ndarray
        Positions x, y of the tile catalog (2, n).

    Returns
    -------
    Table
        Center x, y, number npix of the saturated pixels it was measured on, and MAG, the
        2MASS magnitude (NaN if the 2MASS star is more than 9 px from the center or is
        more than one star).
    """
    with named_errors(path_2mass):
        ref = fits.getdata(path_2mass, 1)
        ra, dec, mag = (ref[c] for c in ("RAJ2000", "DEJ2000", column))
        mag = np.asarray(mag, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        rx, ry = WCS(header).all_world2pix(ra, dec, 0)
    ok = np.isfinite(rx) & np.isfinite(ry) & np.isfinite(mag)
    rx, ry, mag = rx[ok], ry[ok], mag[ok]
    sat = satmap > 0
    if sat.any() and not len(mag):
        raise PipelineValueError(f"{path_2mass}: no star with a {column}")
    groups, n = ndimage.label(sat, structure=np.ones((3, 3)))
    ys, xs = np.nonzero(sat)
    of = groups[ys, xs] - 1
    npix = np.bincount(of, minlength=n)
    gx, gy = (np.bincount(of, q, minlength=n) / npix for q in (xs, ys))
    flux, star = 10 ** (-0.4 * mag), np.zeros(n, int)
    for k in range(n):
        r2 = np.maximum((rx - gx[k]) ** 2 + (ry - gy[k]) ** 2, 1)
        star[k] = np.argmax(flux * r2**-1.5)
    distance = np.full(n, np.inf)
    np.minimum.at(distance, of, np.hypot(xs - rx[star[of]], ys - ry[star[of]]))
    far = distance > R_OWNER
    pixel = cKDTree(np.c_[xs, ys]).query(xy.T, distance_upper_bound=R_CATALOG)[1]
    in_catalog = np.isin(np.arange(n), of[pixel[pixel < len(of)]])
    # a far group is its own star, without a magnitude, or none
    star[far] = len(mag) + np.flatnonzero(far)
    # every piece of a star has a source: more than one star
    pieces = np.bincount(star, minlength=len(mag) + n)
    sources = np.bincount(star[in_catalog], minlength=len(mag) + n)
    pair = ((pieces > 1) & (pieces == sources))[star]
    star[pair] = len(mag) + np.flatnonzero(pair)
    rx, ry, mag = np.r_[rx, gx], np.r_[ry, gy], np.r_[mag, np.full(n, np.nan)]
    use = (in_catalog | ~far)[of]
    xs, ys, of = xs[use], ys[use], of[use]
    rows, owner = [], star[of]
    order = np.argsort(owner, kind="stable")
    for q in (
        np.split(order, np.flatnonzero(np.diff(owner[order])) + 1) if len(of) else []
    ):
        x, y, s = xs[q], ys[q], owner[q[0]]
        first = of[q] == of[q][np.argmin((x - rx[s]) ** 2 + (y - ry[s]) ** 2)]
        near = cKDTree(np.c_[x, y][first]).query(np.c_[x, y])[0] <= R_2MASS
        cx, cy = _center(x[near], y[near])
        same = np.hypot(cx - rx[s], cy - ry[s]) <= R_2MASS
        rows.append((cx, cy, near.sum(), mag[s] if same else np.nan))
    names, dtype = ("x", "y", "npix", "MAG"), (float, float, int, float)
    return Table(rows=rows or None, names=names, dtype=dtype)


def _read_field(inputs: PsfInputs, path_2mass: str) -> _Field:
    if inputs.band not in BANDS:
        raise PipelineValueError(
            f"{inputs.path_tile}: band {inputs.band} is not one of {BANDS}"
        )
    column = MasterPhotometry2Mass.translate_passband(inputs.band)
    satmap = read_pixels(inputs.path_satmap)
    with named_errors(inputs.path_catalog), fits.open(inputs.path_catalog) as f:
        cat = f[2].data
        x, y = (np.asarray(cat[k], float) - 1 for k in ("XWIN_IMAGE", "YWIN_IMAGE"))
        flux_max, flags, ellipticity = (
            np.array(cat[k]) for k in ("FLUX_MAX", "FLAGS", "ELLIPTICITY")
        )
    with named_errors(inputs.path_tile):
        header = fits.getheader(inputs.path_tile)
    return _Field(
        image=read_pixels(inputs.path_tile).astype("f4"),
        weight=read_pixels(inputs.path_weight).astype("f4"),
        satmap=satmap,
        saturate=inputs.saturate,
        x=x,
        y=y,
        flux_max=flux_max,
        flags=flags,
        ellipticity=ellipticity,
        sat=saturated_stars(satmap, header, path_2mass, column, np.array([x, y])),
    )


def _profile(
    t: _Field,
    tree: cKDTree,
    xx: float,
    yy: float,
    half: int,
    r_self: float,
    max_bad: float,
) -> tuple[np.ndarray, float, int] | None:
    """Profile on RADII around a star, sum of the image in r <= 6 and the pixels there;
    None if the cutout leaves the tile or its coverage."""
    c, r = int(round(xx)), int(round(yy))
    ny, nx = t.image.shape
    if c < half or r < half or c >= nx - half or r >= ny - half:
        return None
    sl = np.s_[r - half : r + half + 1, c - half : c + half + 1]
    covered = t.weight[sl] > 0
    if (~covered).mean() > max_bad:
        return None
    a = t.image[sl]
    gy, gx = np.mgrid[-half : half + 1, -half : half + 1]
    rr = np.hypot(gx - (xx - c), gy - (yy - r))
    ok = covered & (t.satmap[sl] == 0) & (a < 0.8 * t.saturate)
    # mask the neighbors, brighter ones with a larger radius
    for i in tree.query_ball_point((xx, yy), 1.42 * half + 45):
        if np.hypot(t.x[i] - xx, t.y[i] - yy) < r_self:
            continue
        rad = 6 + max(0.0, 10 * np.log10(max(t.flux_max[i], 1e-3) / 100))
        rad = min(rad, 45)
        k = int(rad) + 1
        px, py = int(round(t.x[i])) - c + half, int(round(t.y[i])) - r + half
        ya, yb = max(0, py - k), min(2 * half + 1, py + k + 1)
        xa, xb = max(0, px - k), min(2 * half + 1, px + k + 1)
        if ya < yb and xa < xb:
            oy, ox = np.ogrid[ya:yb, xa:xb]
            ok[ya:yb, xa:xb] &= (ox - px) ** 2 + (oy - py) ** 2 > rad**2
    ring = np.digitize(rr, EDGES) - 1
    out = np.full(len(RADII), np.nan)
    order = np.argsort(ring[ok], kind="stable")
    parts = np.split(
        a[ok][order], np.searchsorted(ring[ok][order], np.arange(1, len(RADII)))
    )
    for j, v in enumerate(parts):
        if j == len(RADII) - 1:
            v = a[ok & (ring == j)]
        if len(v) >= max(5, 0.15 * np.pi * (EDGES[j + 1] ** 2 - EDGES[j] ** 2)):
            out[j] = np.median(v)
    out[EDGES[1:] > half + 1] = np.nan
    inner = rr <= RNORM
    return out, float(a[inner].sum()), int(inner.sum())


def _measure_profiles(t: _Field) -> dict[str, np.ndarray]:
    """Stars of the three samples (0 = unsaturated, 1 = brighter than 11.5 mag, 2 = brighter
    than 7.5 mag, far) with their profiles, as arrays over the stars."""
    sx, sy, mag = (np.asarray(t.sat[k], dtype=float) for k in ("x", "y", "MAG"))
    fmax = np.asarray(t.flux_max, dtype=float)
    tree = cKDTree(np.c_[t.x, t.y])
    rows: list[tuple] = []

    def isolated(xx: float, yy: float, faint: float, radius: float, own: float) -> bool:
        d = np.hypot(sx - xx, sy - yy)
        return not ((d < radius) & (d > own) & (mag < faint)).any()

    good = np.isin(t.flags, [0, 2]) & (fmax > 0.2 * t.saturate)
    good &= (fmax < 0.75 * t.saturate) & (t.ellipticity < 0.15)
    index = np.flatnonzero(good)
    np.random.default_rng(1).shuffle(index)
    n = 0
    for i in index:
        near = [
            j
            for j in tree.query_ball_point((t.x[i], t.y[i]), 14)
            if j != i and fmax[j] > 0.02 * fmax[i]
        ]
        if near or not isolated(t.x[i], t.y[i], 10.5, 250, 0):
            continue
        p = _profile(t, tree, t.x[i], t.y[i], HALF_NEAR, 5, 0.02)
        if p is not None:
            rows.append((0, t.x[i], t.y[i], np.nan, 0, *p))
            n += 1
        if n == N_UNSAT:
            break
    for xx, yy, m, npix in zip(sx, sy, mag, np.asarray(t.sat["npix"], dtype=float)):
        if not m < 11.5:
            continue
        own = 14 + np.sqrt(npix)
        if isolated(xx, yy, m + 2, 260, 5):
            p = _profile(t, tree, xx, yy, HALF_NEAR, own, 0.02)
            if p is not None:
                rows.append((1, xx, yy, m, npix, *p))
        if m < 7.5 and isolated(xx, yy, m + 1.5, 420, 5):
            p = _profile(t, tree, xx, yy, HALF_FAR, own, 0.3)
            if p is not None:
                rows.append((2, xx, yy, m, npix, *p))
    if not {0, 1} <= {r[0] for r in rows}:
        raise PipelineValueError("wing law: no unsaturated or no saturated star usable")
    keys = ("sample", "x", "y", "mag", "npix", "profile", "f6", "n6")
    return {k: np.array([r[i] for r in rows]) for i, k in enumerate(keys)}


def _fit_stars(
    s: np.ndarray, d: dict[str, np.ndarray], usable: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Flux F (inside r <= 6 px) and sky c of every star for the law ``s``."""
    prof = d["profile"]
    n = len(prof)
    flux, sky = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        ok = usable[i] & np.isfinite(prof[i]) & np.isfinite(s)
        if d["sample"][i] == 0:  # flux measured, only the sky is free
            ring = ok & (RADII > 13)
            if ring.sum() < 5:
                continue
            c = 0.0
            for _ in range(5):
                f = d["f6"][i] - d["n6"][i] * c
                c = float(np.median(prof[i][ring] - f * s[ring]))
            flux[i], sky[i] = f, c
            continue
        ring = ok & (RADII > 9)
        if ring.sum() < 8:
            continue
        # errors: 5 % of the star's own profile and 0.3 adu of sky structure
        f = 10 ** (-0.4 * (d["mag"][i] - 25))
        for _ in range(5):
            w = 1 / np.hypot(0.05 * f * s[ring], 0.3)
            a = np.c_[s[ring] * w, w]
            f, c = np.linalg.lstsq(a, prof[i][ring] * w, rcond=None)[0]
        flux[i], sky[i] = f, c
    return flux, sky


def _stack_law(d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The law on RADII (NaN where it is not measured), and flux and sky of the stars."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        return _iterate_law(d)


def _iterate_law(
    d: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prof, sample, mag = d["profile"], d["sample"], d["mag"]
    # rings that a saturated star can be used in: outside its masked core
    usable = np.where(
        sample[:, None] > 0, RADII[None, :] > 5 + np.sqrt(d["npix"])[:, None], True
    )
    # start: the brightest stars scaled by their 2MASS magnitude
    far = sample == 2
    f0 = 10 ** (-0.4 * (mag[far] - 25.0))[:, None]
    p0 = prof[far] - np.nanmedian(prof[far][:, RADII > 330], axis=1)[:, None]
    s = np.nanmedian(np.where(usable[far], p0 / f0, np.nan), axis=0)
    near = sample == 1
    f0 = 10 ** (-0.4 * (mag[near] - 25.0))[:, None]
    ring = (RADII > 110) & (RADII < 150)
    p0 = prof[near] - np.nanmedian(prof[near][:, ring], axis=1)[:, None]
    inner = np.nanmedian(p0 / f0, axis=0)
    s = np.where((RADII < 12) | ~np.isfinite(s), inner, s)
    for _ in range(12):
        flux, sky = _fit_stars(s, d, usable)
        signal = flux[:, None] * s[None, :] > MIN_SIGNAL
        z = np.where(signal & usable, (prof - sky[:, None]) / flux[:, None], np.nan)
        count = np.isfinite(z).sum(0)
        new = np.where(
            count >= 5, np.nanmedian(np.where(count >= 5, z, 0), axis=0), np.nan
        )
        # one scale for all: the unsaturated stars alone set S at 7-13 px
        ring = (RADII > 7) & (RADII < 13)
        unsat = np.nanmedian(z[sample == 0], axis=0)
        new *= np.nanmedian(unsat[ring] / new[ring])
        done = np.nanmax(np.abs(new / s - 1)[(RADII > 5) & (RADII < 200)]) < 1e-3
        s = new
        if done:
            break
    return s, flux, sky


def _reached(s: np.ndarray) -> float:
    """Radius (px) out to which a law on RADII is measured without a gap."""
    bad = (RADII > R_NEAR) & ~(np.isfinite(s) & (s > 0))
    return float(EDGES[np.argmax(bad)] if bad.any() else EDGES[-1])


def _tile_law(t: _Field) -> tuple[Wing, float]:
    """The law of the tile and the radius out to which it is measured. It must reach
    R_TOTAL: the scales of all detectors come from the flux inside."""
    s, _, _ = _stack_law(_measure_profiles(t))
    radius = _reached(s)
    if radius < R_TOTAL:
        raise PipelineValueError(
            f"wing law measured only out to {radius:g} px, not {R_TOTAL:g}"
        )
    ok = (RADII > R_NEAR) & (RADII < min(radius, R_FAR))
    return Wing(RADII[ok], s[ok]), radius


def _paste(
    stacks: list[StackHdu], shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Image and weight of the detectors of one stack on the tile grid, and the pixels
    that are good there: covered, finite, not saturated in any exposure of the stack."""
    image, weight = np.zeros(shape, "f4"), np.zeros(shape, "f4")
    good = np.zeros(shape, bool)
    for s in stacks:
        ya, yb = max(s.y0, 0), min(s.y0 + s.shape[0], shape[0])
        xa, xb = max(s.x0, 0), min(s.x0 + s.shape[1], shape[1])
        part = np.s_[ya - s.y0 : yb - s.y0, xa - s.x0 : xb - s.x0]
        paths = (s.path, s.path_weight, s.path_satmap)
        i, w, n = (read_pixels(path, s.hdu, part) for path in paths)
        ok = np.isfinite(i) & np.isfinite(w) & (w > 0)
        image[ya:yb, xa:xb][ok], weight[ya:yb, xa:xb][ok] = i[ok], w[ok]
        good[ya:yb, xa:xb][ok] = ((n == 0) & (i < s.saturate))[ok]
    return image, weight, good


def _drop_bad_stars(
    d: dict[str, np.ndarray], good: np.ndarray
) -> dict[str, np.ndarray]:
    """Without the unsaturated stars that have a pixel inside r <= 6 px that is not good
    in the stack, or no positive flux there above the sky at 19-30 px: their flux sets
    the law."""
    k = np.arange(-7, 8)
    sky = (EDGES[:-1] >= 19) & (EDGES[1:] <= 30)
    keep = np.ones(len(d["x"]), bool)
    for i in np.flatnonzero(d["sample"] == 0):
        c, r = round(d["x"][i]), round(d["y"][i])
        rr = np.hypot(k[:, None] + r - d["y"][i], k[None, :] + c - d["x"][i])
        inside = good[r - 7 : r + 8, c - 7 : c + 8][rr <= RNORM + 0.71]
        level = np.nanmedian(d["profile"][i, sky])
        keep[i] = inside.all() and d["f6"][i] - d["n6"][i] * level > 0
    return {q: v[keep] for q, v in d.items()}


def _detector_light(
    d: dict[str, np.ndarray], flux: np.ndarray, sky: np.ndarray, stacks: list[StackHdu]
) -> list[tuple[int, float, float]]:
    """(stars, dev, error of dev) per detector from the unsaturated stars of a stack."""
    area = np.pi * (EDGES[1:] ** 2 - EDGES[:-1] ** 2)
    ring = (RADII > R_LIGHT[0]) & (RADII < R_LIGHT[1])
    sb = d["profile"] - sky[:, None]
    light = (area * sb)[:, ring].sum(1) / flux
    use = (d["sample"] == 0) & np.isfinite(light)
    mean, out = np.median(light[use]), []
    for s in stacks:
        m = use & (d["x"] >= s.x0) & (d["x"] < s.x0 + s.shape[1])
        m &= (d["y"] >= s.y0) & (d["y"] < s.y0 + s.shape[0])
        n, dev, err = int(m.sum()), 0.0, 0.0
        if n >= MIN_STARS:
            dev = float(np.median(light[m]) - mean)
            err = float(1.86 * np.median(np.abs(light[m] - mean - dev)) / np.sqrt(n))
        out.append((n, dev, err))
    return out


def measure_wings(inputs: PsfInputs, path_2mass: str) -> list[fits.BinTableHDU]:
    """
    Measure the wing laws of the stacks of a tile and the flux scales of its detectors.

    Parameters
    ----------
    inputs : PsfInputs
        Tile and stacks, with saturation maps.
    path_2mass : str
        2MASS master of the tile (columns RAJ2000, DEJ2000 and the magnitude in the
        band of the tile, in extension 1).

    Returns
    -------
    list[astropy.io.fits.BinTableHDU]
        SCALE, one row per detector with its scale G, TILE_LAW, the law (R, S) of the
        tile, and ``I_<offset>``, that of every stack; see ``load_wings``. The card
        PSFWINGR of SCALE is the radius (px) out to which the law of the tile is
        measured; it is extrapolated beyond.
    """
    if not inputs.stacks:
        raise PipelineValueError(f"{inputs.path_tile}: no stacks")
    if None in (s.path_satmap for s in inputs.stacks):
        raise PipelineValueError(f"{inputs.path_tile}: no saturation maps given")
    field = _read_field(inputs, path_2mass)
    with named_errors(inputs.path_tile):
        tile_law, radius = _tile_law(field)
    log.info(f"{inputs.path_tile}: wing law measured out to {radius:g} px")
    w_tile = tile_law.flux(RNORM, R_TOTAL)
    rows, laws = [], []
    for offset in sorted({s.offset for s in inputs.stacks}):
        own = [s for s in inputs.stacks if s.offset == offset]
        image, weight, good = _paste(own, inputs.shape)
        with named_errors(own[0].path):
            found = _measure_profiles(replace(field, image=image, weight=weight))
        d = _drop_bad_stars(found, good)
        n_unsat = int((d["sample"] == 0).sum())
        if n_unsat == 0:
            raise PipelineValueError(
                f"{own[0].path}: wing law: no unsaturated star with good pixels"
            )
        s, flux, sky = _stack_law(d)
        ok = (RADII > R_NEAR) & (RADII < R_TOTAL + 5)
        if not (np.isfinite(s[ok]).all() and (s[ok] > 0).all()):
            raise PipelineValueError(
                f"{own[0].path}: wing law measured only out to {_reached(s):g} px, not "
                f"{R_TOTAL + 5:g}"
            )
        with named_errors(own[0].path):
            w_stack = Wing(RADII[ok], s[ok]).flux(RNORM, R_TOTAL)
        g = (1 + w_tile) / (1 + w_stack)
        near = (RADII > R_NEAR) & (RADII < R_TOTAL)
        far = tile_law.r > R_TOTAL
        table = Table(
            {
                "R": np.r_[RADII[near], tile_law.r[far]],
                "S": np.r_[s[near], tile_law.s[far] / g],
            }
        )
        laws.append(fits.BinTableHDU(table, name=f"I_{offset}"))
        for one, (n, dev, err) in zip(own, _detector_light(d, flux, sky, own)):
            scale = (1 + w_tile) / (1 + w_stack + dev)
            rows.append((offset, one.detector, scale, w_stack, n, dev, err))
        dropped = len(found["x"]) - len(d["x"])
        log.info(
            f"Wing law of stack {offset}: {n_unsat} unsaturated stars, {dropped} dropped, "
            f"flux in 6-30 px {w_stack:.4f} (tile {w_tile:.4f})"
        )
    few = sum(r[4] < MIN_STARS for r in rows)
    log.info(
        f"{few} of {len(rows)} detectors have fewer than {MIN_STARS} unsaturated stars "
        f"and get the flux scale of their stack"
    )
    names = ("OFFSET", "DETECTOR", "G", "W_STACK", "NSTARS", "DEV", "DEV_ERR")
    scales = fits.BinTableHDU(Table(rows=rows, names=names), name="SCALE")
    scales.header["W_TILE"], scales.header["R_TOTAL"] = w_tile, R_TOTAL
    scales.header["PSFWINGR"] = radius
    of_tile = Table({"R": tile_law.r, "S": tile_law.s})
    return [scales, fits.BinTableHDU(of_tile, name="TILE_LAW"), *laws]


def load_wings(
    hdul: fits.HDUList | list[fits.BinTableHDU], where: str
) -> tuple[dict[int, Wing], dict[tuple[int, int], float], Wing]:
    """({offset: law}, {(offset, detector): scale}, law of the tile) from the tables of
    ``measure_wings``; ``where`` is the file named in errors."""
    tables = [h for h in hdul if h.name in ("SCALE", "TILE_LAW") or h.name[:2] == "I_"]
    for name in ("SCALE", "TILE_LAW"):
        if (n := [h.name for h in tables].count(name)) != 1:
            raise PipelineValueError(
                f"{where}: needs one table {name}, has {n}; make the file again with the "
                f"stacks"
            )
    wings, scale = {}, {}
    for h in tables:
        with named_errors(f"{where}[{h.name}]"):
            if h.name == "TILE_LAW":
                tile_law = Wing(np.array(h.data["R"]), np.array(h.data["S"]))
                continue
            if h.name != "SCALE":
                offset = int(h.name.removeprefix("I_"))
                if offset in wings:
                    raise PipelineValueError(f"second wing law of stack {offset}")
                wings[offset] = Wing(np.array(h.data["R"]), np.array(h.data["S"]))
                continue
            for a, b, g in zip(h.data["OFFSET"], h.data["DETECTOR"], h.data["G"]):
                if (int(a), int(b)) in scale or not (np.isfinite(g) and g > 0):
                    raise PipelineValueError(f"stack {a}, detector {b}: twice or bad G")
                scale[int(a), int(b)] = float(g)
    if set(wings) != {offset for offset, _ in scale}:
        raise PipelineValueError(
            f"{where}: wing laws of stacks {sorted(wings)}, scales of other stacks"
        )
    return wings, scale, tile_law

"""Radial wing laws of the PSF for the tile PSF photometry (4.0).

The PSFEx models of the detectors end at 12 px and are used to 7 px. The light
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
depends on the seeing. So every exposure gets its own law, measured on the exposure
pasted on the tile grid with the catalog and the saturated stars of the tile, and every
detector a scale g that gives all of them the same flux inside R_TOTAL:

    g = (1 + W_tile) / (1 + W_exposure + dev)

W is the flux in 6-30 px in units of the flux inside 6 px, dev the difference between the
detector and its exposure in the light at 6.5-12 px (median of the unsaturated stars).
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
    ClipLog,
    DetectorHdu,
    PsfInputs,
    catalog_positions,
    named_errors,
    read_pixels,
)

log = logging.getLogger(__name__)

__all__ = [
    "RNORM",
    "Wing",
    "load_wings",
    "measure_wings",
    "saturated_records",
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
R_TOTAL = 30.0  # px; the laws of the exposures agree there
R_LIGHT = (6.4, 11.9)  # median radii of the rings used for single detectors (px)
MIN_STARS = 15  # per detector, else dev = 0
# Pixels above this x SATURATE are a part of a saturated star if they touch a saturated
# one. Measured on four tiles (H and Ks, three levels of the map) against 3,618 stars: 4
# regions with two stars, 8 stars with two regions; about the same from 0.3 to 0.7
SAT_LEVEL = 0.5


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
    sat: Table  # saturated_records with MAG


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


def _center(region: np.ndarray) -> tuple[float, float]:
    """Row and column of the center of a region without holes: the mean of the pixels at
    least half as deep inside it as the deepest one. An arm along a spike is thinner than
    the core and does not count."""
    depth = ndimage.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
    rows, columns = np.nonzero(depth >= depth.max() / 2)
    return float(rows.mean()), float(columns.mean())


def saturated_records(
    satmap: np.ndarray, image: np.ndarray, saturate: float
) -> tuple[Table, np.ndarray]:
    """
    Saturated stars of a tile: the regions of touching pixels that are marked in the
    saturation map or brighter than SAT_LEVEL x SATURATE and have a marked pixel, with
    holes filled. The ring of a bright star is often marked only in part, and the pixels
    inside it read low.

    Parameters
    ----------
    satmap : ndarray
        Saturation map of the tile, above 0 where a pixel is saturated.
    image : ndarray
        The tile.
    saturate : float
        SATURATE of the tile.

    Returns
    -------
    tuple[Table, ndarray]
        One row per region, its number is the ID of the star: center x, y and number NPIX
        of the pixels. Then the pixels of all regions: row, column, number (3, n).
    """
    box = np.ones((3, 3), bool)
    marked = satmap > 0
    image = np.asarray(image, "f4")  # the same stars whatever the caller has read
    bright = np.isfinite(image) & (image > SAT_LEVEL * saturate)
    groups, _ = ndimage.label(marked | bright, box)
    slices, filled = ndimage.find_objects(groups), np.zeros(marked.shape, bool)
    for k in np.unique(groups[marked]):
        sl = slices[k - 1]
        filled[sl] |= ndimage.binary_fill_holes(groups[sl] == k)
    # again: a region can lie in the hole of another one; same array to save memory
    regions, n = groups, ndimage.label(filled, box, output=groups)
    centers = np.empty((n, 2))
    for k, sl in enumerate(ndimage.find_objects(regions)):
        centers[k] = np.add(_center(regions[sl] == k + 1), [s.start for s in sl])
    pixels = np.array(np.nonzero(regions), "i4")
    pixels = np.vstack([pixels, regions[tuple(pixels)] - 1]).astype("i4")
    records = Table({"x": centers[:, 1], "y": centers[:, 0]})
    records["NPIX"] = np.bincount(pixels[2], minlength=n)
    return records, pixels


def _add_magnitudes(
    records: Table,
    pixels: np.ndarray,
    header: fits.Header,
    path_2mass: str,
    column: str,
) -> None:
    """MAG: ``column`` of the brightest 2MASS star of the tile on the pixels of a record
    or next to them, else NaN."""
    with named_errors(path_2mass):
        ref = fits.getdata(path_2mass, 1)
        ra, dec, mag = (
            np.asarray(ref[c], float) for c in ("RAJ2000", "DEJ2000", column)
        )
        if not (np.isfinite(ra) & np.isfinite(dec)).all():
            raise ValueError("star without a position")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        x, y = WCS(header).all_world2pix(ra, dec, 0)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(mag)  # NaN far from the tile
    x, y, mag = np.rint(x[ok]), np.rint(y[ok]), mag[ok]
    ok = (x >= 0) & (x < header["NAXIS1"]) & (y >= 0) & (y < header["NAXIS2"])
    x, y, mag = x[ok], y[ok], mag[ok]
    best = np.full(len(records), np.inf)
    if len(best):
        # pixels at most 1 from that of the star in x and y
        near = cKDTree(np.c_[x, y]).query_ball_point(pixels[1::-1].T, 1, p=np.inf)
        for k, stars in zip(pixels[2], near):
            if stars:
                best[k] = mag[stars].min(initial=best[k])
    records["MAG"] = np.where(np.isfinite(best), best, np.nan)


def _read_field(inputs: PsfInputs, path_2mass: str) -> _Field:
    if inputs.band not in BANDS:
        raise PipelineValueError(
            f"{inputs.path_tile}: band {inputs.band} is not one of {BANDS}"
        )
    column = MasterPhotometry2Mass.translate_passband(inputs.band)
    satmap = read_pixels(inputs.path_satmap)
    with named_errors(inputs.path_catalog), fits.open(inputs.path_catalog) as f:
        cat = f[2].data
        x, y = catalog_positions(cat)
        flux_max, flags, ellipticity = (
            np.array(cat[k]) for k in ("FLUX_MAX", "FLAGS", "ELLIPTICITY")
        )
    with named_errors(inputs.path_tile):
        header = fits.getheader(inputs.path_tile)
    image = read_pixels(inputs.path_tile).astype("f4")
    records, pixels = saturated_records(satmap, image, inputs.saturate)
    _add_magnitudes(records, pixels, header, path_2mass, column)
    return _Field(
        image=image,
        weight=read_pixels(inputs.path_weight).astype("f4"),
        satmap=satmap,
        saturate=inputs.saturate,
        x=x,
        y=y,
        flux_max=flux_max,
        flags=flags,
        ellipticity=ellipticity,
        sat=records,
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

    def isolated(
        xx: float, yy: float, faint: float, radius: float, own: int | None = None
    ) -> bool:
        """No saturated star brighter than ``faint``, or of unknown magnitude, near;
        ``own`` is the number of the star itself if it is saturated."""
        near = (np.hypot(sx - xx, sy - yy) < radius) & ~(mag >= faint)
        if own is not None:
            near[own] = False
        return not near.any()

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
        if near or not isolated(t.x[i], t.y[i], 10.5, 250):
            continue
        p = _profile(t, tree, t.x[i], t.y[i], HALF_NEAR, 5, 0.02)
        if p is not None:
            rows.append((0, t.x[i], t.y[i], np.nan, 0, *p))
            n += 1
        if n == N_UNSAT:
            break
    npixels = np.asarray(t.sat["NPIX"], dtype=float)
    for k, (xx, yy, m, npix) in enumerate(zip(sx, sy, mag, npixels)):
        if not m < 11.5:
            continue
        own = 14 + np.sqrt(npix)
        if isolated(xx, yy, m + 2, 260, k):
            p = _profile(t, tree, xx, yy, HALF_NEAR, own, 0.02)
            if p is not None:
                rows.append((1, xx, yy, m, npix, *p))
        if m < 7.5 and isolated(xx, yy, m + 1.5, 420, k):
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


def _wing_law(d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    s, _, _ = _wing_law(_measure_profiles(t))
    radius = _reached(s)
    if radius < R_TOTAL:
        raise PipelineValueError(
            f"wing law measured only out to {radius:g} px, not {R_TOTAL:g}"
        )
    ok = (RADII > R_NEAR) & (RADII < min(radius, R_FAR))
    return Wing(RADII[ok], s[ok]), radius


def _paste(
    detectors: list[DetectorHdu], shape: tuple[int, int], clip_log: ClipLog
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Image and weight of the detectors of one exposure on the tile grid, without the
    pixels that the coadd rejected, and the pixels that are good there: covered, finite,
    not saturated."""
    image, weight = np.zeros(shape, "f4"), np.zeros(shape, "f4")
    good = np.zeros(shape, bool)
    for s in detectors:
        ya, yb = max(s.y0, 0), min(s.y0 + s.shape[0], shape[0])
        xa, xb = max(s.x0, 0), min(s.x0 + s.shape[1], shape[1])
        if ya >= yb or xa >= xb:  # outside of the tile
            continue
        part = np.s_[ya - s.y0 : yb - s.y0, xa - s.x0 : xb - s.x0]
        paths = (s.path, s.path_weight, s.path_satmap)
        i, w, n = (read_pixels(path, s.hdu, part) for path in paths)
        clip_log.reject(w, s, xa, ya)
        ok = np.isfinite(i) & np.isfinite(w) & (w > 0)
        image[ya:yb, xa:xb][ok], weight[ya:yb, xa:xb][ok] = i[ok], w[ok]
        good[ya:yb, xa:xb][ok] = ((n == 0) & (i < s.saturate))[ok]
    return image, weight, good


def _drop_bad_stars(
    d: dict[str, np.ndarray], good: np.ndarray
) -> dict[str, np.ndarray]:
    """Without the unsaturated stars that have a pixel inside r <= 6 px that is not good
    in the exposure, or no positive flux there above the sky at 19-30 px: their flux
    sets the law."""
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
    d: dict[str, np.ndarray],
    flux: np.ndarray,
    sky: np.ndarray,
    detectors: list[DetectorHdu],
) -> list[tuple[int, float, float]]:
    """(stars, dev, error of dev) per detector, unsaturated stars of an exposure."""
    area = np.pi * (EDGES[1:] ** 2 - EDGES[:-1] ** 2)
    ring = (RADII > R_LIGHT[0]) & (RADII < R_LIGHT[1])
    sb = d["profile"] - sky[:, None]
    light = (area * sb)[:, ring].sum(1) / flux
    use = (d["sample"] == 0) & np.isfinite(light)
    mean, out = np.median(light[use]), []
    for s in detectors:
        m = use & (d["x"] >= s.x0) & (d["x"] < s.x0 + s.shape[1])
        m &= (d["y"] >= s.y0) & (d["y"] < s.y0 + s.shape[0])
        n, dev, err = int(m.sum()), 0.0, 0.0
        if n >= MIN_STARS:
            dev = float(np.median(light[m]) - mean)
            err = float(1.86 * np.median(np.abs(light[m] - mean - dev)) / np.sqrt(n))
        out.append((n, dev, err))
    return out


def measure_wings(
    inputs: PsfInputs, path_2mass: str, clip_log: ClipLog
) -> list[fits.BinTableHDU]:
    """
    Measure the wing laws of the exposures of a tile and the flux scales of their
    detectors.

    Parameters
    ----------
    inputs : PsfInputs
        Tile and exposures, with saturation maps.
    path_2mass : str
        2MASS master of the tile (columns RAJ2000, DEJ2000 and the magnitude in the
        band of the tile, in extension 1).
    clip_log : ClipLog
        Pixels that the coadd of the tile rejected; they are not used.

    Returns
    -------
    list[astropy.io.fits.BinTableHDU]
        SCALE, one row per detector with its scale G, TILE_LAW, the law (R, S) of the
        tile, and ``I_<eee>``, that of every exposure; see ``load_wings``. The card
        PSFWINGR of SCALE is the radius (px) out to which the law of the tile is
        measured; it is extrapolated beyond.
    """
    if not inputs.detectors:
        raise PipelineValueError(f"{inputs.path_tile}: no exposures")
    if None in (s.path_satmap for s in inputs.detectors):
        raise PipelineValueError(f"{inputs.path_tile}: no saturation maps given")
    field = _read_field(inputs, path_2mass)
    with named_errors(inputs.path_tile):
        tile_law, radius = _tile_law(field)
    log.info(f"{inputs.path_tile}: wing law measured out to {radius:g} px")
    w_tile = tile_law.flux(RNORM, R_TOTAL)
    rows, laws = [], []
    for number in sorted({s.exposure for s in inputs.detectors}):
        own = [s for s in inputs.detectors if s.exposure == number]
        image, weight, good = _paste(own, inputs.shape, clip_log)
        with named_errors(own[0].path):
            found = _measure_profiles(replace(field, image=image, weight=weight))
        d = _drop_bad_stars(found, good)
        del image, weight, good  # 2 GB for a tile, before the next exposure is read
        n_unsat = int((d["sample"] == 0).sum())
        if n_unsat == 0:
            raise PipelineValueError(
                f"{own[0].path}: wing law: no unsaturated star with good pixels"
            )
        s, flux, sky = _wing_law(d)
        ok = (RADII > R_NEAR) & (RADII < R_TOTAL + 5)
        if not (np.isfinite(s[ok]).all() and (s[ok] > 0).all()):
            raise PipelineValueError(
                f"{own[0].path}: wing law measured only out to {_reached(s):g} px, not "
                f"{R_TOTAL + 5:g}"
            )
        with named_errors(own[0].path):
            w_exp = Wing(RADII[ok], s[ok]).flux(RNORM, R_TOTAL)
        g = (1 + w_tile) / (1 + w_exp)
        near = (RADII > R_NEAR) & (RADII < R_TOTAL)
        far = tile_law.r > R_TOTAL
        table = Table(
            {
                "R": np.r_[RADII[near], tile_law.r[far]],
                "S": np.r_[s[near], tile_law.s[far] / g],
            }
        )
        laws.append(fits.BinTableHDU(table, name=f"I_{number:03d}"))
        for one, (n, dev, err) in zip(own, _detector_light(d, flux, sky, own)):
            scale = (1 + w_tile) / (1 + w_exp + dev)
            rows.append((number, one.detector, scale, w_exp, n, dev, err))
        dropped = len(found["x"]) - len(d["x"])
        log.info(
            f"Wing law of exposure {number}: {n_unsat} unsaturated stars, "
            f"{dropped} dropped, flux in 6-30 px {w_exp:.4f} (tile {w_tile:.4f})"
        )
    few = sum(r[4] < MIN_STARS for r in rows)
    log.info(
        f"{few} of {len(rows)} detectors have fewer than {MIN_STARS} unsaturated stars "
        f"and get the flux scale of their exposure"
    )
    names = ("EXPOSURE", "DETECTOR", "G", "W_EXP", "NSTARS", "DEV", "DEV_ERR")
    scales = fits.BinTableHDU(Table(rows=rows, names=names), name="SCALE")
    scales.header["W_TILE"], scales.header["R_TOTAL"] = w_tile, R_TOTAL
    scales.header["PSFWINGR"] = radius
    of_tile = Table({"R": tile_law.r, "S": tile_law.s})
    return [scales, fits.BinTableHDU(of_tile, name="TILE_LAW"), *laws]


def load_wings(
    hdul: fits.HDUList | list[fits.BinTableHDU], where: str
) -> tuple[dict[int, Wing], dict[tuple[int, int], float], Wing]:
    """({exposure: law}, {(exposure, detector): scale}, law of the tile) from the tables
    of ``measure_wings``; ``where`` is the file named in errors."""
    tables = [h for h in hdul if h.name in ("SCALE", "TILE_LAW") or h.name[:2] == "I_"]
    for name in ("SCALE", "TILE_LAW"):
        if (n := [h.name for h in tables].count(name)) != 1:
            raise PipelineValueError(
                f"{where}: needs one table {name}, has {n}; make the file again with the "
                f"exposures"
            )
    wings, scale = {}, {}
    for h in tables:
        with named_errors(f"{where}[{h.name}]"):
            if h.name == "TILE_LAW":
                tile_law = Wing(np.array(h.data["R"]), np.array(h.data["S"]))
                continue
            if h.name != "SCALE":
                number = int(h.name.removeprefix("I_"))
                if number in wings:
                    raise PipelineValueError(f"second wing law of exposure {number}")
                wings[number] = Wing(np.array(h.data["R"]), np.array(h.data["S"]))
                continue
            for a, b, g in zip(h.data["EXPOSURE"], h.data["DETECTOR"], h.data["G"]):
                if (int(a), int(b)) in scale or not (np.isfinite(g) and g > 0):
                    raise PipelineValueError(
                        f"exposure {a}, detector {b}: twice or bad G"
                    )
                scale[int(a), int(b)] = float(g)
    if set(wings) != {number for number, _ in scale}:
        raise PipelineValueError(
            f"{where}: wing laws of exposures {sorted(wings)}, scales of others"
        )
    return wings, scale, tile_law

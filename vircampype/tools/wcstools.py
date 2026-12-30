import logging
import math
import warnings

import numpy as np
from astropy import wcs
from astropy.coordinates import ICRS, AltAz, EarthLocation, Galactic, SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clip
from astropy.time import Time
from astropy.wcs.utils import fit_wcs_from_points, wcs_to_celestial_frame

from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.mathtools import *

log = logging.getLogger(__name__)

__all__ = [
    "header_reset_wcs",
    "header2wcs",
    "skycoord2header",
    "statistics_grid",
    "integer_wcs_offset",
    "astrometric_residual_rms",
    "median_sigma_mad",
    "binned_median_sigma",
    "gaia_refscatter",
    "pixelscale_from_header",
    "rotationangle_from_header",
    "get_airmass_from_header",
    "find_optimal_rotation",
]


def integer_wcs_offset(
    reference: fits.Header, candidate: fits.Header
) -> tuple[int, int]:
    """
    Offset of a candidate grid in a reference grid, if both share the same WCS and
    differ only by an integer number of pixels.

    Parameters
    ----------
    reference : astropy.io.fits.Header
        Header of the reference grid.
    candidate : astropy.io.fits.Header
        Header of the candidate grid.

    Returns
    -------
    tuple[int, int]
        0-based column and row of the candidate's pixel (1, 1) in the reference grid.

    Raises
    ------
    PipelineValueError
        If projection, units, CRVAL or CD differ, or the CRPIX offset is not integral.

    """
    required = ["CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2"]
    required += ["CD1_1", "CD1_2", "CD2_1", "CD2_2"]
    for key in required:
        if key not in reference or key not in candidate:
            raise PipelineValueError(f"{key} missing in reference or candidate header")
    for key in ["CTYPE1", "CTYPE2"]:
        if str(reference[key]) != str(candidate[key]):
            raise PipelineValueError(
                f"{key} differs: {reference[key]} {candidate[key]}"
            )
    for key in ["CUNIT1", "CUNIT2"]:
        if str(reference.get(key, "deg")) != str(candidate.get(key, "deg")):
            raise PipelineValueError(f"{key} differs")
    for key in ["CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"]:
        if not math.isclose(reference[key], candidate[key], rel_tol=1e-12, abs_tol=0.0):
            raise PipelineValueError(
                f"{key} differs: {reference[key]} {candidate[key]}"
            )
    offsets = []
    for key in ["CRPIX1", "CRPIX2"]:
        d = reference[key] - candidate[key]
        if abs(d - round(d)) > 1e-6:
            raise PipelineValueError(f"{key} offset is not an integer: {d}")
        offsets.append(round(d))
    return offsets[0], offsets[1]


def header_reset_wcs(header: fits.Header) -> fits.Header:
    """
    Given that VIRCAMs distrotion model which is saved in the fits header is very
    difficult to deal with, this function resets the WCS keywords to a more manageable
    and simple projection where each extension is represented on its own.

    Parameters
    ----------
    header : astropy.io.fits.Header
        astropy header instance to be cleaned.

    Returns
    -------
    astropy.io.fits.Header
        Cleaned header instance.

    """

    # If we have 0 axes, we return the original header
    if header["NAXIS"] == 0:
        return header

    # Make a copy of the input header to not overwrite anything
    mheader = header.copy()

    # Get wcs instance
    owcs = wcs.WCS(header=header)

    # Calculate parameters
    crpix1, crpix2 = mheader["NAXIS1"] / 2, mheader["NAXIS2"] / 2

    try:
        # If we have pixel coordinates
        if header["CTYPE1"] == "PIXEL":
            crval1, crval2, ctype1, ctype2 = crpix1, crpix2, "PIXEL", "PIXEL"
            cd11, cd12 = mheader["CD1_1"], mheader["CD1_2"]
            cd21, cd22 = mheader["CD2_1"], mheader["CD2_2"]

        # Otherwise fit WCS from footprint
        else:
            ccval1, ccval2 = owcs.calc_footprint().T
            cc_skycoord = SkyCoord(
                ccval1, ccval2, unit="deg", frame=wcs_to_celestial_frame(owcs)
            )
            mwcs = fit_wcs_from_points(
                xy=(
                    np.array([0, 0, mheader["NAXIS1"] - 1, mheader["NAXIS1"] - 1]),
                    np.array([0, mheader["NAXIS2"] - 1, mheader["NAXIS2"] - 1, 0]),
                ),
                world_coords=cc_skycoord,
            )

            # Can't use the wcs.to_header() method because it mixes PC and CD keywords
            crval1, crval2 = mwcs.wcs.crval
            crpix1, crpix2 = mwcs.wcs.crpix
            ctype1, ctype2 = mwcs.wcs.ctype
            (cd11, cd12), (cd21, cd22) = mwcs.wcs.cd

        # Update header
        for key, val in zip(
            [
                "CRPIX1",
                "CRPIX2",
                "CRVAL1",
                "CRVAL2",
                "CTYPE1",
                "CTYPE2",
                "CD1_1",
                "CD1_2",
                "CD2_1",
                "CD2_2",
            ],
            [
                crpix1,
                crpix2,
                float(crval1),
                float(crval2),
                ctype1,
                ctype2,
                cd11,
                cd12,
                cd21,
                cd22,
            ],
        ):
            mheader[key] = val

    except KeyError:
        return header

    # Try to delete the polynomial distortion keys for VIRCAM default projection
    if "ZPN" in header["CTYPE1"]:
        for kw in ["PV2_1", "PV2_2", "PV2_3", "PV2_4", "PV2_5"]:
            try:
                mheader.remove(kw)
            except KeyError:
                pass

    return mheader


def header2wcs(header: fits.Header) -> wcs.WCS:
    """
    Creates a World Coordinate System (WCS) instance from a FITS header.

    Parameters
    ----------
    header : Header
        The FITS header from which to create the WCS.

    Returns
    -------
    wcs.WCS
        The WCS instance created from the header.
    """
    return wcs.WCS(header=header)


def skycoord2header(
    skycoord,
    proj_code="TAN",
    cdelt=1 / 3600,
    rotation=0.0,
    enlarge=0,
    silent=True,
    round_crval=False,
    **kwargs,
):
    """
    Create an astropy Header instance from a given dataset (longitude/latitude).
    The world coordinate system can be chosen between galactic and equatorial;  all
    WCS projections are supported. Very useful for creating a quick WCS to plot data.

    Parameters
    ----------
    skycoord : SkyCoord
        SkyCoord instance containg the coordinates.
    proj_code : str, optional
        Projection code. (e.g. 'TAN', 'AIT', 'CAR', etc). Default is 'TAN'
    cdelt : int, float, optional
        Pixel size of generated header in degrees.
    rotation : float, optional
        Rotation of frame in radian.
    enlarge : float, optional
        Optional enlargement factor in arcmin. Default is 0.
    silent : bool, optional
        If False, print some messages when applicable.
    round_crval : bool, optional
        If set, rounds the CRVAL values to 2 digits
    kwargs
        Additional projection parameters (e.g. pv2_1=-30)

    Returns
    -------
    astropy.fits.Header
        Astropy fits header instance.

    """

    # Define projection
    skycoord_centroid = centroid_sphere(skycoord)

    # If round is set
    if round_crval:
        skycoord_centroid = skycoord_centroid.__class__(
            np.round(skycoord_centroid.spherical.lon.degree, 2),
            np.round(skycoord_centroid.spherical.lat.degree, 2),
            frame=skycoord_centroid.frame,
            unit="degree",
        )

    # Determine if allsky should be forced
    sep = skycoord.separation(skycoord_centroid)
    allsky = True if np.max(sep.degree) > 100 else False

    # Issue warning (recoverable anomaly that changes the projection)
    if allsky:
        max_sep = float(np.max(sep.degree))
        log.warning(
            f"Using all-sky projection: max separation {max_sep:.1f} deg exceeds 100"
        )

    # Override projection with allsky data
    if allsky:
        if proj_code not in ["AIT", "MOL", "CAR"]:
            proj_code = "AIT"

    # Projection code
    if isinstance(skycoord.frame, ICRS):
        ctype1 = f"RA{proj_code:->6}"
        ctype2 = f"DEC{proj_code:->5}"
    elif isinstance(skycoord.frame, Galactic):
        ctype1 = f"GLON{proj_code:->4}"
        ctype2 = f"GLAT{proj_code:->4}"
    else:
        raise ValueError(f"Frame {skycoord.frame.name} not supported")

    # Set CDELT in each axis (negative for longitude/x)
    cdelt1, cdelt2 = -cdelt, cdelt

    # Compute CD matrix
    cd11, cd12 = cdelt1 * np.cos(rotation), -cdelt2 * np.sin(rotation)
    cd21, cd22 = cdelt1 * np.sin(rotation), cdelt2 * np.cos(rotation)

    # Create cards for header
    cards = []
    keywords = [
        "NAXIS",
        "CTYPE1",
        "CTYPE2",
        "CRVAL1",
        "CRVAL2",
        "CUNIT1",
        "CUNIT2",
        "CD1_1",
        "CD1_2",
        "CD2_1",
        "CD2_2",
        "RADESYS",
    ]
    values = [
        2,
        ctype1,
        ctype2,
        skycoord_centroid.spherical.lon.deg,
        skycoord_centroid.spherical.lat.deg,
        "deg",
        "deg",
        cd11,
        cd12,
        cd21,
        cd22,
        "ICRS",
    ]
    for key, val in zip(keywords, values):
        cards.append(fits.Card(keyword=key, value=val))

    # Add additional cards
    for key, val in kwargs.items():
        cards.append(fits.Card(keyword=key, value=val))

    # Construct header from cards
    header = fits.Header(cards=cards)

    # Determine extent of data for this projection
    x, y = wcs.WCS(header).wcs_world2pix(
        skycoord.spherical.lon, skycoord.spherical.lat, 1
    )

    # Apply enlargement
    naxis1 = (np.ceil((x.max()) - np.floor(x.min())) + enlarge / 60 / cdelt).astype(int)
    naxis2 = (np.ceil((y.max()) - np.floor(y.min())) + enlarge / 60 / cdelt).astype(int)

    # Calculate pixel shift relative to centroid
    # (caused by anisotropic distribution of sources)
    xdelta = (x.min() + x.max()) / 2
    ydelta = (y.min() + y.max()) / 2

    # Add size to header
    # (CRPIXa are rounded to 0.5, this should not shift the image off the frame)
    header["NAXIS1"], header["NAXIS2"] = naxis1, naxis2
    header["CRPIX1"] = ceil_value(naxis1 / 2 - xdelta, 0.5)
    header["CRPIX2"] = ceil_value(naxis2 / 2 - ydelta, 0.5)

    # Return Header
    return header


def statistics_grid(
    header: fits.Header, binning: int
) -> tuple[fits.Header, tuple[int, int, int, int]]:
    """
    Coarse statistics grid of a resampled image: blocks of ``binning`` x ``binning``
    pixels on a lattice shared by all images on the same projection.

    Each axis is padded by ``s`` pixels before and ``e`` after the data, with
    ``floor(CRPIX) + s`` a multiple of ``binning``. The coarse grids of images on one
    projection (one CD, CRPIX with a common phase of 0 or 0.5) then differ by exact
    integer shifts, as the
    statistics coadd (SWarp ``RESAMPLE=N``, ``statscoadd``) assumes. Block edges
    map onto pixel edges: ``CRPIX' = (CRPIX + s - 0.5) / binning + 0.5``.

    Parameters
    ----------
    header : fits.Header
        Image header with NAXISi, CRPIXi on integers or half-integers and a CD
        matrix.
    binning : int
        Block size in pixels; a power of two, so that the coarse CRPIX are exact
        binary fractions (no rounding in the integer placement).

    Returns
    -------
    tuple[fits.Header, tuple[int, int, int, int]]
        The header with the coarse NAXIS, CD and CRPIX, and the padding
        ``(s1, e1, s2, e2)`` in image pixels.

    Raises
    ------
    ValueError
        If ``binning`` is not a power of two or a CRPIX is not a multiple of 0.5.
    """
    if binning < 1 or binning & (binning - 1):
        raise ValueError(f"Statistics binning {binning} is not a power of two")
    header_out = header.copy()
    pads = []
    for axis in (1, 2):
        crpix, naxis = header[f"CRPIX{axis}"], header[f"NAXIS{axis}"]
        # Projections put CRPIX on integers or half-integers; all images of one
        # projection share that phase. Snapped exactly: no rounding in the placement
        snapped = round(2 * crpix) / 2
        if abs(crpix - snapped) > 1e-6:
            raise ValueError(
                f"CRPIX{axis} = {crpix} is not a multiple of 0.5; the statistics "
                "grids of the images would not align"
            )
        crpix = snapped
        start = -math.floor(crpix) % binning
        size = -(-(naxis + start) // binning) * binning
        pads += [start, size - naxis - start]
        header_out[f"NAXIS{axis}"] = size // binning
        header_out[f"CRPIX{axis}"] = (crpix + start - 0.5) / binning + 0.5
    for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
        header_out[key] = header[key] * binning
    return header_out, tuple(pads)


def astrometric_residual_rms(
    skycoord: SkyCoord,
    reference: SkyCoord,
    mask: np.ndarray,
    max_sep: float = 0.5,
    min_sources: int = 10,
    epochs: np.ndarray | None = None,
) -> tuple[float, float] | None:
    """
    Random astrometric error per axis of a catalog against a reference (CRDER1/2).

    Parameters
    ----------
    skycoord : SkyCoord
        Catalog coordinates (all rows).
    reference : SkyCoord
        Reference coordinates at the epoch of the catalog.
    mask : np.ndarray
        Boolean mask of the clean bright point sources in ``skycoord``.
    max_sep : float, optional
        Maximum match separation in arcsec.
    min_sources : int, optional
        Minimum number of matches required.
    epochs : np.ndarray | None, optional
        MJD of each catalog row (multi-epoch coadds: each source's MJDEFF). Then
        ``reference`` carries proper motions and each matched reference star is
        propagated to the epoch of its source; rows without a finite epoch drop out.

    Returns
    -------
    tuple[float, float] | None
        3-sigma-clipped RMS of the matched on-sky offsets (RA * cos(Dec), Dec) in
        degrees, the unit of CRDERi. None if fewer than ``min_sources`` sources match
        within ``max_sep`` arcsec.

    """
    # Compare plain ICRS positions: an epoch-propagated reference carries an obstime,
    # which spherical_offsets_to rejects against catalog coordinates without one
    mask = np.asarray(mask, dtype=bool)
    if epochs is not None:
        epochs = np.asarray(epochs, dtype=float)
        mask = mask & np.isfinite(epochs)
    sc = skycoord[mask]
    if len(sc) == 0:
        return None
    sc = SkyCoord(ra=sc.ra, dec=sc.dec, frame="icrs")
    reference_epoch = reference
    if epochs is not None:
        # Match at the median epoch; stars moving more than max_sep between it and
        # their own epoch do not match and drop out (rare; do not widen max_sep)
        epochs = epochs[mask]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            reference = reference.apply_space_motion(
                new_obstime=Time(np.median(epochs), format="mjd")
            )
    reference = SkyCoord(ra=reference.ra, dec=reference.dec, frame="icrs")
    idx, sep, _ = sc.match_to_catalog_sky(reference)
    ok = sep.arcsec <= max_sep
    if np.sum(ok) < min_sources:
        return None
    matched = reference[idx[ok]]
    if epochs is not None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            matched = reference_epoch[idx[ok]].apply_space_motion(
                new_obstime=Time(epochs[ok], format="mjd")
            )
        matched = SkyCoord(ra=matched.ra, dec=matched.dec, frame="icrs")
    offsets = sc[ok].spherical_offsets_to(matched)
    rms = []
    for values in offsets:
        x = sigma_clip(values.deg, sigma=3, maxiters=5, masked=False)
        x = x[np.isfinite(x)]
        rms.append(float(np.std(x)))  # random part: scatter about the mean offset
    return rms[0], rms[1]


def median_sigma_mad(values: np.ndarray) -> tuple[float, float]:
    """Median and scaled MAD (1.4826 * MAD) of ``values``; NaN for an empty array."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.nan, np.nan
    median = float(np.median(values))
    return median, 1.4826 * float(np.median(np.abs(values - median)))


def binned_median_sigma(
    x: np.ndarray, values: np.ndarray, edges: np.ndarray, min_sources: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Median and scaled MAD of ``values`` in bins of ``x`` (``median_sigma_mad``).

    Bins with fewer than ``min_sources`` values are NaN. Values with non-finite ``x``
    or ``x`` outside the edges are ignored; the last bin includes its upper edge.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Bin centers, medians and sigmas.
    """
    x, values, edges = (np.asarray(a, dtype=float) for a in (x, values, edges))
    nbins = len(edges) - 1
    idx = np.searchsorted(edges, x, side="right") - 1
    idx[x == edges[-1]] = nbins - 1
    median, sigma = np.full(nbins, np.nan), np.full(nbins, np.nan)
    for i in range(nbins):
        v = values[idx == i]
        if len(v) >= min_sources:
            median[i], sigma[i] = median_sigma_mad(v)
    return 0.5 * (edges[1:] + edges[:-1]), median, sigma


def gaia_refscatter(
    ra: np.ndarray,
    dec: np.ndarray,
    mjd: np.ndarray,
    cflg: np.ndarray,
    magerr: np.ndarray,
    reference: SkyCoord,
    max_sep: float = 0.5,
    magerr_max: float = 0.021714,
) -> dict:
    """
    Catalog-minus-Gaia offsets of the usable sources of a source list (mas).

    Usable sources have finite coordinates, a finite positive MJD and CFLG False.
    Reference rows without finite coordinates or proper motions are dropped. The
    reference is matched at the median MJD of the usable sources within ``max_sep``,
    each matched reference star is propagated to the MJD of its source and the match
    rechecked against ``max_sep``; a reference star matched more than once keeps its
    closest source.

    Parameters
    ----------
    ra, dec : np.ndarray
        Source coordinates (deg, ICRS).
    mjd : np.ndarray
        Epoch of each source (MJD).
    cflg : np.ndarray
        Unusable-measurement flag of each source.
    magerr : np.ndarray
        Magnitude error of each source (mag); high S/N: 0 < MAGERR < ``magerr_max``
        (S/N > 50).
    reference : SkyCoord
        Reference catalog with proper motions and its obstime (Gaia master).
    max_sep : float, optional
        Match radius (arcsec).
    magerr_max : float, optional
        Upper MAGERR limit of the high-S/N sample.

    Returns
    -------
    dict
        ``rows`` (index of each accepted source in the input), ``reference`` (index
        of its reference star in the input), ``dx`` and ``dy`` (offsets in RA * cos(Dec) and Dec, mas), ``hisnr`` (high-S/N mask), and
        ``stats``: per sample (``all``, ``hisnr``) the tuple (N, median dx, median dy,
        sigma dx, sigma dy) with sigma the scaled MAD (mas).
    """

    def _float(x):
        return np.ma.filled(np.ma.asarray(x, dtype=float), np.nan)

    ra, dec, mjd, magerr = _float(ra), _float(dec), _float(mjd), _float(magerr)
    cflg = np.ma.filled(np.ma.asarray(cflg, dtype=bool), True)
    rows = np.flatnonzero(
        np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mjd) & (mjd > 0) & ~cflg
    )
    usable = np.flatnonzero(
        np.isfinite(reference.ra.deg)
        & np.isfinite(reference.dec.deg)
        & np.isfinite(reference.pm_ra_cosdec.value)
        & np.isfinite(reference.pm_dec.value)
    )
    reference = reference[usable]
    if len(reference) == 0:
        rows = rows[:0]

    dx = dy = np.array([], dtype=float)
    idx = np.array([], dtype=int)
    if len(rows) > 0:
        # Match at the median epoch
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            ref_median = reference.apply_space_motion(
                new_obstime=Time(np.median(mjd[rows]), format="mjd")
            )
        ref_median = SkyCoord(ra=ref_median.ra, dec=ref_median.dec, frame="icrs")
        sc = SkyCoord(ra=ra[rows], dec=dec[rows], unit="deg", frame="icrs")
        idx, sep, _ = sc.match_to_catalog_sky(ref_median)
        ok = sep.arcsec <= max_sep
        rows, idx = rows[ok], idx[ok]

    if len(rows) > 0:
        # Matched reference stars at the epoch of their sources
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            matched = reference[idx].apply_space_motion(
                new_obstime=Time(mjd[rows], format="mjd")
            )
        matched = SkyCoord(ra=matched.ra, dec=matched.dec, frame="icrs")
        sc = SkyCoord(ra=ra[rows], dec=dec[rows], unit="deg", frame="icrs")
        sep = matched.separation(sc).arcsec
        # One-to-one: the closest source of each reference star
        order = np.flatnonzero(sep <= max_sep)
        order = order[np.argsort(sep[order], kind="stable")]
        _, first = np.unique(idx[order], return_index=True)
        keep = np.sort(order[first])
        rows, idx = rows[keep], idx[keep]
        dra, ddec = matched[keep].spherical_offsets_to(sc[keep])
        dx, dy = dra.to_value("mas"), ddec.to_value("mas")

    hisnr = (magerr[rows] > 0) & (magerr[rows] < magerr_max)
    stats = {}
    for key, sel in (("all", np.ones(len(rows), dtype=bool)), ("hisnr", hisnr)):
        mx, sx = median_sigma_mad(dx[sel])
        my, sy = median_sigma_mad(dy[sel])
        stats[key] = (int(sel.sum()), mx, my, sx, sy)
    return dict(
        rows=rows, reference=usable[idx], dx=dx, dy=dy, hisnr=hisnr, stats=stats
    )


def pixelscale_from_header(header: fits.Header) -> float:
    """
    Calculates pixel scale from a FITS header's CD (coordinate description) matrix,
    assuming the units of the x and y coordinates are in degrees.

    Parameters
    ----------
    header : Header
        The FITS header from which the pixel scale is to be calculated.

    Returns
    -------
    float
        The calculated pixel scale.

    Raises
    ------
    AssertionError
        If the CUNIT1 or CUNIT2 of the CD matrix are not in degrees.
    """
    assert header["CUNIT1"] == "deg" and header["CUNIT2"] == "deg"
    determinant = header["CD1_1"] * header["CD2_2"] - header["CD1_2"] * header["CD2_1"]
    return np.sqrt(abs(determinant))


def rotationangle_from_header(header: fits.Header, degrees: bool = True) -> float:
    """
    Calculates rotation angle from a FITS header's CD (coordinate description) matrix,
    assuming the units of the x and y coordinates are in degrees.

    Parameters
    ----------
    header : Header
        The FITS header from which the rotation angle is to be calculated.
    degrees : bool, optional
        Whether to return the rotation angle in degrees (default is True).
        If False, rotation angle is returned in radians.

    Returns
    -------
    float
        The calculated rotation angle.

    Raises
    ------
    AssertionError
        If the CUNIT1 or CUNIT2 of the CD matrix are not in degrees.
    """
    assert header["CUNIT1"] == "deg" and header["CUNIT2"] == "deg"
    angle = np.arctan2(header["CD2_1"], header["CD1_1"])

    if degrees:
        return np.rad2deg(angle)
    else:
        return angle


def get_airmass_from_header(
    header: fits.Header, time: Time, location: str = "Paranal"
) -> float:
    """
    Retrieves the airmass from a FITS header using time and location information.

    Parameters
    ----------
    header : Header
        The FITS header from which spatial information will be extracted.
    time : Time
        The time at which the airmass is measured.
    location : str, optional
        The location at which the airmass is measured (default is "Paranal").

    Returns
    -------
    float
        The airmass value.
    """

    # Get center position
    sc = wcs.WCS(header).all_pix2world(header["NAXIS1"] / 2, header["NAXIS2"] / 2, 1)
    sc = SkyCoord(*sc, frame="icrs", unit="deg")

    # Return airmass
    return sc.transform_to(
        AltAz(obstime=time, location=EarthLocation.of_site(location))
    ).secz.value


def _canonicalize_rotation(
    skycoord,
    rot_deg: float,
    *,
    proj_code="ZEA",
    enlarge=0.5,
    cdelt=(1 / 3) / 3600,
) -> float:
    """
    Canonicalize rotation so that:
    1) NAXIS2 > NAXIS1 (long axis is Y)           [HARD]
    2) CD2_2 > 0      (North up)                  [HARD]
    3) CD1_1 < 0      (East left)                 [SOFT preference]

    Returns a rotation angle in [0, 360).
    """

    def make_hdr(rdeg: float):
        return skycoord2header(
            skycoord=skycoord,
            proj_code=proj_code,
            rotation=np.deg2rad(rdeg),
            enlarge=enlarge,
            cdelt=cdelt,
        )

    r = float(rot_deg) % 360.0
    hdr = make_hdr(r)

    def ensure_long_axis_y(_r, _hdr):
        if _hdr["NAXIS1"] > _hdr["NAXIS2"]:
            _r = (_r + 90.0) % 360.0
            _hdr = make_hdr(_r)
        return _r, _hdr

    def ensure_north_up(_r, _hdr):
        if _hdr.get("CD2_2", 1.0) < 0:
            _r = (_r + 180.0) % 360.0
            _hdr = make_hdr(_r)
        return _r, _hdr

    # HARD (1)
    r, hdr = ensure_long_axis_y(r, hdr)

    # HARD (2)
    r, hdr = ensure_north_up(r, hdr)

    # SOFT (3): only apply +180 if it keeps CD2_2 > 0
    if hdr.get("CD1_1", -1.0) > 0:
        r_try = (r + 180.0) % 360.0
        hdr_try = make_hdr(r_try)

        # Re-apply HARD (1)/(2), then check CD1_1 < 0 still holds.
        r_try, hdr_try = ensure_long_axis_y(r_try, hdr_try)
        r_try, hdr_try = ensure_north_up(r_try, hdr_try)

        if hdr_try.get("CD1_1", 0.0) < 0:
            r, hdr = r_try, hdr_try

    # Re-ensure HARD (1) and (2) at the end (cheap + protects against rounding effects)
    r, hdr = ensure_long_axis_y(r, hdr)
    r, hdr = ensure_north_up(r, hdr)

    # Final hard checks
    if hdr["NAXIS2"] < hdr["NAXIS1"]:
        raise ValueError(
            f"Canonical rotation failed: NAXIS2 ({hdr['NAXIS2']}) < NAXIS1 ({hdr['NAXIS1']})"
        )
    if hdr.get("CD2_2", 0.0) < 0:
        raise ValueError(f"Canonical rotation failed: CD2_2 ({hdr.get('CD2_2')}) < 0")

    return float(r)


def find_optimal_rotation(skycoord: SkyCoord) -> float:
    """
    Find the optimal rotation angle that minimizes the area of the header projection.

    This function iteratively searches for the rotation angle (in degrees) that yields
    the smallest area in the projected header. The search is performed in three stages,
    progressively narrowing the step size and the search range around the minimum found
    in the previous stage. The tested angles always remain within the [0, 360) interval.

    Parameters
    ----------
    skycoord : SkyCoord
        The sky coordinates (e.g., corners of a field) to be projected.

    Returns
    -------
    float
        The optimal rotation angle in degrees (within [0, 360)),
        with a precision of 0.01 degree.

    """
    # Define the step sizes for each iteration
    step_sizes = [1.0, 0.1, 0.01]  # degrees
    search_range = (0, 360)  # initial full range in degrees

    min_rot = None

    for step in step_sizes:
        if min_rot is None:
            # First iteration: full range
            rot_start, rot_end = search_range
        else:
            # Narrow range around previous minimum, always wrap to [0, 360)
            rot_start = (min_rot - 2 * step) % 360
            rot_end = (min_rot + 2 * step) % 360

        # Handle wrap-around in the search range
        if rot_start < rot_end:
            rotation_test = np.arange(rot_start, rot_end, step)
        else:
            # If the range wraps around 360 -> 0, concatenate two ranges
            rotation_test = np.concatenate(
                (np.arange(rot_start, 360, step), np.arange(0, rot_end, step))
            )

        # Make sure all angles are within [0, 360)
        rotation_test = rotation_test % 360

        area = []
        for rot in rotation_test:
            hdr = skycoord2header(
                skycoord=skycoord,
                proj_code="ZEA",
                rotation=np.deg2rad(rot),
                enlarge=0.5,
                cdelt=(1 / 3) / 3600,
            )
            area.append(hdr["NAXIS1"] * hdr["NAXIS2"])
        min_idx = np.argmin(area)
        min_rot = float(rotation_test[min_idx])

    # Enforce your canonical conventions
    min_rot = _canonicalize_rotation(skycoord, min_rot)

    # min_rot now holds the optimal rotation to the nearest 0.01 degree, in [0, 360)
    return min_rot

"""Verification of a photometry refresh (``Pipeline.refresh_photometry``).

Compares every refreshed product of a run with its copy from before the refresh
(the same relative path under a reference object folder) and lists all deviations
from what the refresh may change:

- Images, weights and exposure maps: identical pixel data (DATASUM) and identical
  headers except PHOTZPER, the software cards and the sealing cards. PHOTZPER must
  equal ``matched_aperture_zp`` of the calibrated catalog.
- Source lists: identical rows and columns except MAGERR and QFLG. MAGERR must be the
  old one with the old floor (PHOTIERR) replaced by the new one in quadrature, and
  QFLG the grade of the new MAGERR. PHOTIERR must equal the setup's floor.
- PSF catalog: identical rows and columns except MAGERR and QFLG. MAGERR must be that of
  SNR and PHOTIERR, QFLG its grade, but X, H and E stay. PHOTIERR must equal
  ``psf_photometric_error_floor`` (or the default of the band). DATE and checksums must
  be there.
- PROCSOFT/PROCCOMM of every science product name the running version, and all
  checksums verify.
"""

import logging
import os

import numpy as np
from astropy.io import fits

import vircampype
from vircampype.tools import sdpcheck
from vircampype.tools.photometry import matched_aperture_zp
from vircampype.tools.productmeta import Product, expected_products, vircampype_commit
from vircampype.tools.psfcatalog import magnitude_errors, photometric_floor
from vircampype.tools.psfinputs import read_band
from vircampype.tools.tabletools import QFLG_MAGERR_LIMITS, quality_grade

log = logging.getLogger(__name__)

# Cards the refresh rewrites (sealing, software, error model)
_SEALING = {"CHECKSUM", "DATASUM", "DATE"}
_SOFTWARE = {"PROCSOFT", "PROCCOMM", "ORIGSOFT", "ORIGCOMM"}
_IMAGE = _SEALING | _SOFTWARE | {"PHOTZPER"}
_SOURCES_PRIMARY = _SEALING | _SOFTWARE | {"PHOTIERR"}
_SOURCES_TABLE = _SEALING | {"PHOTZPER"}
_CHANGED_COLUMNS = ("MAGERR", "QFLG")
# float32 MAGERR: relative tolerance of the predicted value
_MAGERR_RTOL = 1e-5


def _cards(header: fits.Header) -> list[tuple[str, object]]:
    """Non-blank cards (commentary cards in order) as (keyword, value)."""
    return [(c.keyword, c.value) for c in header.cards if not c.is_blank]


def _compare_headers(old, new, allowed, where) -> list[str]:
    a = [c for c in _cards(old) if c[0] not in allowed]
    b = [c for c in _cards(new) if c[0] not in allowed]
    if a == b:
        return []
    keys = {k for k, _ in a} ^ {k for k, _ in b}
    keys |= {k for (k, v) in a if k in new and k not in keys and new[k] != v}
    return [f"{where}: header changed ({', '.join(sorted(keys)) or 'card order'})"]


def _equal(a, b) -> bool:
    if a.dtype.kind == "f":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def _compare_sources(old_hdul, new_hdul, floor_old, floor_new, where) -> list[str]:
    problems = []
    for index, (old, new) in enumerate(zip(old_hdul[1:], new_hdul[1:]), 1):
        label = f"{where}[{index}]"
        problems += _compare_headers(old.header, new.header, _SOURCES_TABLE, label)
        a, b = old.data, new.data
        problems += _compare_columns(a, b, label)
        if len(a) != len(b) or a.dtype.names != b.dtype.names:
            continue
        magerr_old = a["MAGERR"].astype(float)
        magerr_new = b["MAGERR"].astype(float)
        predicted = np.sqrt(
            np.maximum(magerr_old**2 - floor_old**2, 0.0) + floor_new**2
        )
        bad = ~np.isclose(magerr_new, predicted, rtol=_MAGERR_RTOL, equal_nan=True)
        if bad.any():
            problems.append(
                f"{label}: {bad.sum()} MAGERR values differ from the prediction"
            )
        qflg = np.char.strip(b["QFLG"].astype(str))
        # QFLG is graded on the float64 MAGERR, the column holds float32
        edge = np.zeros(len(b), dtype=bool)
        for _, limit in QFLG_MAGERR_LIMITS:
            edge |= np.abs(magerr_new - limit) < 1e-6
        bad = (qflg != quality_grade(magerr_new, b["CFLG"])) & ~edge
        if bad.any():
            problems.append(f"{label}: {bad.sum()} QFLG values not the MAGERR grade")
        changed = np.char.strip(a["QFLG"].astype(str)) != qflg
        log.info(f"{label}: {changed.sum()} of {len(b)} QFLG changed")
    return problems


def _compare_columns(a: fits.FITS_rec, b: fits.FITS_rec, label: str) -> list[str]:
    """Columns that the refresh leaves alone, or the rows or names if those differ."""
    if len(a) != len(b) or a.dtype.names != b.dtype.names:
        return [f"{label}: rows/columns changed ({len(a)} -> {len(b)} rows)"]
    return [
        f"{label}: column {name} changed"
        for name in a.dtype.names
        if name not in _CHANGED_COLUMNS and not _equal(a[name], b[name])
    ]


def _compare_psf(old_hdul, new_hdul, floor: float | None, where: str) -> list[str]:
    """PSF catalog; ``floor`` as in the setup, None: default of the band."""
    primary, label = new_hdul[0].header, f"{where}[1]"
    floor = photometric_floor(floor, read_band(primary, where))
    problems = _compare_headers(old_hdul[0].header, primary, _SOURCES_PRIMARY, where)
    if primary.get("PHOTIERR") != floor:
        problems.append(
            f"{where}: PHOTIERR {primary.get('PHOTIERR')}, expected {floor}"
        )
    sealed = all({"CHECKSUM", "DATASUM"} <= set(h.header) for h in new_hdul)
    if not (sealed and "DATE" in primary):
        problems.append(f"{where}: not sealed (DATE, CHECKSUM, DATASUM)")
    old, new = old_hdul[1], new_hdul[1]
    problems += _compare_headers(old.header, new.header, _SEALING, label)
    a, b = old.data, new.data
    problems += _compare_columns(a, b, label)
    if len(a) != len(b) or a.dtype.names != b.dtype.names:
        return problems
    # as the refresh computes them: the same numbers, so no tolerance
    predicted = magnitude_errors(b["SNR"], floor)
    bad = ~((b["MAGERR"] == predicted) | (np.isnan(b["MAGERR"]) & np.isnan(predicted)))
    if bad.any():
        problems.append(f"{label}: {bad.sum()} MAGERR values do not follow from SNR")
    before, after = (np.asarray(t["QFLG"]) for t in (a, b))
    kept = np.isin(before, ("X", "H", "E"))
    grade = quality_grade(predicted, np.zeros(len(b), bool))
    bad = after != np.where(kept, before, grade)
    if bad.any():
        problems.append(f"{label}: {bad.sum()} QFLG values not as expected")
    log.info(f"{label}: {(before != after).sum()} of {len(b)} QFLG changed")
    return problems


def _photzper_problems(pipeline) -> list[str]:
    """PHOTZPER of every image data HDU = matched_aperture_zp of its catalog HDU."""
    setup, families = pipeline.setup, []
    if setup.build_pawprints:
        families.append((pipeline.sources_resampled_cal, pipeline.pawprints))
    if setup.build_stacks:
        families.append((pipeline.sources_stacks_cal, pipeline.stacks))
    if setup.build_tile:
        families.append((pipeline.sources_tile_cal, pipeline.tile))
    problems = []
    for catalogs, images in families:
        for idx, path in enumerate(catalogs.paths_full):
            path_image = images.paths_full[idx]
            hdus = zip(images.iter_data_hdu[idx], catalogs.iter_data_hdu[idx])
            for hdu_img, hdu_cat in hdus:
                _, photzper = matched_aperture_zp(fits.getheader(path, hdu_cat), setup)
                value = fits.getheader(path_image, hdu_img).get("PHOTZPER")
                if value != round(photzper, 4):
                    problems.append(
                        f"{path_image} [HDU {hdu_img}]: PHOTZPER {value}, "
                        f"expected {round(photzper, 4)}"
                    )
    return problems


def check_refresh(pipeline, reference: str) -> list[str]:
    """
    Compare the refreshed products of a run with their copies before the refresh.

    Parameters
    ----------
    pipeline : Pipeline
        Pipeline of the refreshed run.
    reference : str
        Object folder (``path_pype/<name>``) of the run before the refresh.

    Returns
    -------
    list[str]
        Deviations; empty when the refresh changed only what it may change.
    """
    setup = pipeline.setup
    problems = compare_products(
        expected_products(pipeline),
        root=setup.folders["object"],
        reference=reference,
        floor=setup.photometric_error_floor,
        psf_floor=setup.psf_photometric_error_floor,
    )
    return problems + _photzper_problems(pipeline)


def compare_products(
    products: list[Product],
    root: str,
    reference: str,
    floor: float,
    psf_floor: float | None = None,
) -> list[str]:
    """
    Compare refreshed products with their copies before the refresh.

    Parameters
    ----------
    products : list[Product]
        (path, PRODCATG, ASSONi) of the refreshed products, as for
        ``finalize_files``. Without PRODCATG: the PSF catalog.
    root : str
        Folder the product paths are relative to.
    reference : str
        Folder holding the copies before the refresh at the same relative paths.
    floor : float
        The new photometric error floor (PHOTIERR) of the source lists.
    psf_floor : float | None, optional
        That of the PSF catalog, None: the default of the band.

    Returns
    -------
    list[str]
        Deviations from what the refresh may change.
    """
    procsoft = f"vircampype v{vircampype.__version__}"
    proccomm = vircampype_commit()
    floor_new = round(float(floor), 4)
    problems = []
    for path, prodcatg, _ in products:
        where = os.path.relpath(path, root)
        path_old = os.path.join(reference, where)
        if not os.path.isfile(path_old):
            problems.append(f"{where}: no reference copy at {path_old}")
            continue
        if not os.path.isfile(path):
            problems.append(f"{where}: missing")
            continue
        problems += sdpcheck.verify_checksums(path)
        # Compressed images: compare the stored tables (their cards and DATASUM)
        kw = {"memmap": True, "disable_image_compression": True}
        with fits.open(path_old, **kw) as old, fits.open(path, **kw) as new:
            if len(old) != len(new):
                problems.append(f"{where}: {len(old)} -> {len(new)} HDUs")
                continue
            primary = new[0].header
            if prodcatg is None or prodcatg.startswith("SCIENCE."):
                software = (primary.get("PROCSOFT"), primary.get("PROCCOMM"))
                if software != (procsoft, proccomm):
                    problems.append(f"{where}: PROCSOFT/PROCCOMM {software}")
            if prodcatg is None:
                problems += _compare_psf(old, new, psf_floor, where)
                continue
            if prodcatg == "SCIENCE.SRCTBL":
                floor_old = old[0].header.get("PHOTIERR")
                if primary.get("PHOTIERR") != floor_new:
                    problems.append(
                        f"{where}: PHOTIERR {primary.get('PHOTIERR')}, "
                        f"expected {floor_new}"
                    )
                problems += _compare_headers(
                    old[0].header, primary, _SOURCES_PRIMARY, where
                )
                if floor_old is None:
                    problems.append(f"{where}: reference has no PHOTIERR")
                    continue
                problems += _compare_sources(old, new, floor_old, floor_new, where)
                continue
            for index, (a, b) in enumerate(zip(old, new)):
                label = f"{where}[{index}]"
                datasum = (a.header.get("DATASUM"), b.header.get("DATASUM"))
                if None in datasum or datasum[0] != datasum[1]:
                    problems.append(f"{label}: DATASUM {datasum[0]} -> {datasum[1]}")
                problems += _compare_headers(a.header, b.header, _IMAGE, label)
    # as the finalizer: the rules of an ESO batch are not for files without PRODCATG
    batch = [path for path, prodcatg, _ in products if prodcatg is not None]
    problems += sdpcheck.check_batch(batch)
    return problems

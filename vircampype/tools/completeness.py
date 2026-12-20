"""Completeness testing utilities for tile-level QC.

This module provides functions that orchestrate external tools (SExtractor,
PSFEx, SkyMaker) on sub-tiles to estimate source-detection completeness.
"""

import logging
import os
import pickle
import time
import warnings

import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

from vircampype.pipeline.errors import (
    PipelineError,
    PipelineFileNotFoundError,
    PipelineValueError,
)
from vircampype.tools.astromatic import PSFExSetup, SextractorSetup, SkymakerSetup
from vircampype.tools.detection import (
    detection_arrays,
    detection_d,
    dual_options,
    model_cutout,
    read_background,
)
from vircampype.tools.messaging import message_calibration, print_message
from vircampype.tools.productmeta import Card, set_cards
from vircampype.tools.systemtools import (
    remove_file,
    run_command_shell,
    run_commands_shell_parallel,
    yml2config,
)

log = logging.getLogger(__name__)

__all__ = [
    "build_completeness_image",
    "build_psf_models",
    "load_completeness_results",
    "measure_completeness",
    "plot_completeness_curves",
    "plot_completeness_map",
    "plot_completeness_tile",
    "qc_completeness_tile",
    "run_completeness",
    "save_completeness_results",
]


# --------------------------------------------------------------------------- #
# Fitting functions
# --------------------------------------------------------------------------- #
def _logistic(x, l, k, x0, offset, slope=0.0):
    """Logistic (sigmoid) completeness model with optional linear slope.

    The slope term captures the gradual decline at the bright end due to
    crowding and blending before the main sigmoid drop.
    """
    return np.clip(
        -l / (1 + np.exp(-k * (x - x0))) + offset - slope * (x - x0), 0.0, 100.0
    )


def _fleming95(x, amp, alpha, v_lim):
    """Fleming et al. (1995) completeness model."""
    return amp * (1 - (alpha * (x - v_lim)) / np.sqrt(1 + alpha**2 * (x - v_lim) ** 2))


# --------------------------------------------------------------------------- #
# PSFEx model conversion
# --------------------------------------------------------------------------- #
def _psfex_to_fits(psf_model_path: str) -> str:
    """Extract the central (constant-term) PSF from a PSFEx model file.

    SkyMaker expects a simple 2D FITS image at native pixel scale, but
    PSFEx stores a polynomial-varying PSF as a 3D cube that is typically
    oversampled (PSF_SAMP < 1).  The first slice is the zeroth-order
    component (i.e. the spatially-constant PSF).  We resample it to
    native pixel scale so that SkyMaker (with PSF_OVERSAMP=1) renders
    stars at the correct width.

    Returns the path to the 2D FITS snapshot (written next to the model).
    """
    out_path = psf_model_path + ".fits"
    with fits.open(psf_model_path) as hdul:
        psf_samp = hdul[1].header["PSF_SAMP"]
        psf_cube = hdul[1].data["PSF_MASK"][0]
        psf_2d = psf_cube[0]  # zeroth-order component

    # Resample from oversampled grid to native pixel scale
    # (point-sample the model at the native pixel centres with the exact 1/samp
    # scale; scipy's zoom maps the grid by (N_in-1)/(N_out-1) and narrows the PSF)
    if psf_samp < 1.0:
        c_in = psf_2d.shape[0] // 2  # PSFEx model origin
        half = int(np.floor(c_in * psf_samp))
        coords = c_in + (np.arange(2 * half + 1) - half) / psf_samp
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        psf_2d = map_coordinates(psf_2d, [yy, xx], order=3, mode="constant")

    psf_2d = psf_2d / psf_2d.sum()  # normalise
    fits.writeto(out_path, psf_2d.astype(np.float32), overwrite=True)
    return out_path


# --------------------------------------------------------------------------- #
# Star list generation
# --------------------------------------------------------------------------- #
def _valid_positions(
    image_shape: tuple[int, int], valid_mask: np.ndarray, border: int = 30
) -> np.ndarray:
    """Row-major flat indices of the valid pixels at least border px inside."""
    ny, nx = image_shape
    bordered_mask = np.zeros_like(valid_mask)
    bordered_mask[border : ny - border, border : nx - border] = valid_mask[
        border : ny - border, border : nx - border
    ]
    return np.flatnonzero(bordered_mask)


def _draw_stars(
    image_shape: tuple[int, int],
    n_stars: int,
    mag_range: tuple[float, float],
    border: int = 30,
    positions: np.ndarray | None = None,
    seed: int | list[int] | None = None,
) -> np.ndarray:
    """Random stars (x, y, mag; 1-based pixels) as in :func:`_generate_star_list`;
    positions (from :func:`_valid_positions`) must not be empty."""
    ny, nx = image_shape
    rng = np.random.default_rng(seed)

    if positions is not None:
        # Draw random valid pixel positions with sub-pixel offsets (1-based FITS)
        indices = rng.integers(0, len(positions), size=n_stars)
        valid_y, valid_x = np.divmod(positions[indices], nx)
        x = valid_x + 1.0 + rng.uniform(-0.5, 0.5, size=n_stars)
        y = valid_y + 1.0 + rng.uniform(-0.5, 0.5, size=n_stars)
    else:
        x = rng.uniform(border + 0.5, nx - border + 0.5, size=n_stars)
        y = rng.uniform(border + 0.5, ny - border + 0.5, size=n_stars)

    mag = rng.uniform(mag_range[0], mag_range[1], size=n_stars)

    return np.column_stack([x, y, mag])


def _write_star_list(out_path: str, stars: np.ndarray) -> None:
    """Write stars as a SkyMaker list (class 100 = star)."""
    with open(out_path, "w") as f:
        for sx, sy, sm in stars:
            f.write(f"100 {sx:.3f} {sy:.3f} {sm:.4f}\n")


def _generate_star_list(
    out_path: str,
    image_shape: tuple[int, int],
    n_stars: int,
    mag_range: tuple[float, float],
    border: int = 30,
    valid_mask: np.ndarray | None = None,
    seed: int | list[int] | None = None,
) -> np.ndarray:
    """
    Write a SkyMaker-format star list with random pixel positions and
    uniformly distributed magnitudes.

    Parameters
    ----------
    out_path : str
        Path to write the list file.
    image_shape : tuple[int, int]
        (ny, nx) shape of the target image.
    n_stars : int
        Number of artificial stars to generate.
    mag_range : tuple[float, float]
        (bright, faint) magnitude limits.
    border : int
        Pixel border to avoid placing stars at image edges.
    valid_mask : np.ndarray or None
        Boolean mask (True = valid pixel). Stars are only placed where
        the mask is True. If None, the full image area is used.
    seed : int, list[int] or None
        Seed for the random number generator. If None, the draw is not
        reproducible.

    Returns
    -------
    np.ndarray
        Array of shape (n_stars, 3) with columns (x, y, mag) in 1-based
        pixel coordinates; empty (and no file written) if the mask has no
        valid pixel inside the border.

    """
    positions = None
    if valid_mask is not None:
        positions = _valid_positions(image_shape, valid_mask, border)
        if len(positions) == 0:
            return np.empty((0, 3))
    stars = _draw_stars(image_shape, n_stars, mag_range, border, positions, seed)
    _write_star_list(out_path, stars)
    return stars


# --------------------------------------------------------------------------- #
# PSF model building
# --------------------------------------------------------------------------- #
def build_psf_models(
    tile_infos: list[dict],
    setup,
    psf_dir: str,
    sex_preset: str = "psfex",
    psfex_preset: str = "completeness",
    detect_thresh: float = 20.0,
    analysis_thresh: float = 20.0,
) -> list[dict]:
    """
    Build PSF models for a list of sub-tiles via SExtractor + PSFEx.

    For each sub-tile the function:
    1. Runs SExtractor with the ``psfex`` preset (high detection threshold to
       select only bright, unsaturated stars) producing a FITS_LDAC catalog.
    2. Runs PSFEx on that catalog to produce a ``.psf`` model file.

    All sub-tiles are processed in parallel.

    Parameters
    ----------
    tile_infos : list[dict]
        List of tile dicts as returned by
        :func:`~vircampype.tools.fitstools.tile_fits`.
        Each dict must have ``"image"`` and optionally ``"weight"`` keys.
    setup
        Pipeline Setup instance.
    psf_dir : str
        Output directory for SExtractor catalogs and PSFEx models.
    sex_preset : str
        SExtractor preset name for PSF-star extraction.
    psfex_preset : str
        PSFEx preset name.
    detect_thresh : float
        SExtractor detection threshold (high value selects only bright stars).
    analysis_thresh : float
        SExtractor analysis threshold.

    Returns
    -------
    list[dict]
        Input *tile_infos* list with ``"sex_catalog"`` and ``"psf_model"``
        keys added.  ``"psf_model"`` is ``None`` if PSFEx failed.

    """
    sxs = SextractorSetup(setup=setup)
    psfex = PSFExSetup(setup=setup)

    # --- Step 1: SExtractor --------------------------------------------------
    sex_config = yml2config(
        path_yml=sxs.path_yml(preset=sex_preset),
        skip=[
            "catalog_name",
            "weight_image",
            "weight_type",
            "detect_thresh",
            "analysis_thresh",
        ],
        filter_name=sxs.default_filter,
        parameters_name=sxs.path_param(preset=sex_preset),
        back_size=setup.sex_back_size,
        back_filtersize=setup.sex_back_filtersize,
    )

    n_tiles = len(tile_infos)

    sex_cmds = []
    for tile in tile_infos:
        image_path: str = tile["image"]
        cat_name = os.path.basename(image_path).replace(".fits", ".psfex.cat")
        cat_path = os.path.join(psf_dir, cat_name)
        tile["sex_catalog"] = cat_path

        newest_src_mtime = os.path.getmtime(image_path)
        if tile.get("weight") is not None and os.path.isfile(tile["weight"]):
            newest_src_mtime = max(newest_src_mtime, os.path.getmtime(tile["weight"]))
        if (
            os.path.isfile(cat_path)
            and not setup.overwrite
            and os.path.getmtime(cat_path) >= newest_src_mtime
        ):
            continue
        remove_file(cat_path)  # a failed rebuild must not leave the old catalog

        if tile.get("weight") is not None:
            weight_arg = f"-WEIGHT_TYPE MAP_WEIGHT -WEIGHT_IMAGE {tile['weight']}"
        else:
            weight_arg = "-WEIGHT_TYPE NONE"

        cmd = (
            f"{sxs.bin} -c {sxs.default_config} {image_path} "
            f"-STARNNW_NAME {sxs.default_nnw} "
            f"-CATALOG_NAME {cat_path} "
            f"-DETECT_THRESH {detect_thresh} "
            f"-ANALYSIS_THRESH {analysis_thresh} "
            f"{weight_arg} {sex_config}"
        )
        sex_cmds.append(cmd)

    if sex_cmds:
        print_message(
            message=f"Running SExtractor on {len(sex_cmds)}/{n_tiles} sub-tiles",
            kind="okblue",
            end="\n",
        )
        run_commands_shell_parallel(
            cmds=sex_cmds,
            silent=True,
            n_jobs=setup.n_jobs_sex,
            label="PSF source detection",
        )
    else:
        print_message(
            message=f"SExtractor catalogs already exist for all {n_tiles} sub-tiles",
            kind="warning",
            end="\n",
        )

    # --- Step 2: PSFEx ------------------------------------------------------
    psfex_config = yml2config(
        path_yml=psfex.path_yml(preset=psfex_preset),
        skip=["psf_dir", "psf_suffix"],
    )

    psfex_cmds = []
    psf_paths = []
    for tile in tile_infos:
        cat_path = tile["sex_catalog"]
        psf_path = os.path.splitext(cat_path)[0] + ".psf"
        psf_paths.append(psf_path)

        if (
            os.path.isfile(psf_path)
            and os.path.isfile(cat_path)
            and not setup.overwrite
            and os.path.getmtime(psf_path) >= os.path.getmtime(cat_path)
        ):
            continue
        remove_file(psf_path)  # a failed rebuild must not leave the old model

        cmd = (
            f"{psfex.bin} -c {psfex.default_config} {cat_path} "
            f"-PSF_DIR {os.path.dirname(cat_path)} "
            f"-PSF_SUFFIX .psf "
            f"{psfex_config}"
        )
        psfex_cmds.append(cmd)

    if psfex_cmds:
        print_message(
            message=f"Running PSFEx on {len(psfex_cmds)}/{n_tiles} sub-tiles",
            kind="okblue",
            end="\n",
        )
        # Full parallelism: these PSFEx runs are single-threaded and lightweight,
        # unlike full-frame SExtractor where n_jobs_sex is a memory knob.
        run_commands_shell_parallel(
            cmds=psfex_cmds, silent=True, n_jobs=setup.n_jobs, label="PSF modeling"
        )

    n_valid = sum(1 for p in psf_paths if os.path.isfile(p))
    print_message(
        message=f"PSF models available for {n_valid}/{n_tiles} sub-tiles",
        kind="warning",
        end="\n",
    )

    for tile, psf_path in zip(tile_infos, psf_paths):
        tile["psf_model"] = psf_path if os.path.isfile(psf_path) else None

    return tile_infos


# --------------------------------------------------------------------------- #
# Core completeness measurement
# --------------------------------------------------------------------------- #
def _fit_completeness(
    mag_center: np.ndarray,
    comp_mean: np.ndarray,
    mag_range: tuple[float, float],
) -> tuple[np.ndarray | None, float, float]:
    """Fit a logistic curve and return (fit_params, comp90, comp50)."""
    fit_params = None
    comp90 = np.nan
    comp50 = np.nan
    try:
        clean = np.isfinite(mag_center) & np.isfinite(comp_mean)
        if np.sum(clean) > 4:
            mid = (mag_range[0] + mag_range[1]) / 2
            popt, _ = curve_fit(
                _logistic,
                mag_center[clean],
                comp_mean[clean],
                p0=[100, 8, mid, 100, 1.0],
                bounds=([0, 0, mag_range[0], 0, 0], [100, 50, mag_range[1], 100, 20]),
                maxfev=10000,
            )
            fit_params = popt
            x_fine = np.arange(mag_range[0], mag_range[1], 0.01)
            y_fine = _logistic(x_fine, *popt)
            comp90 = (
                x_fine[np.argmin(np.abs(y_fine - 90))]
                if y_fine.min() <= 90 <= y_fine.max()
                else np.nan
            )
            comp50 = (
                x_fine[np.argmin(np.abs(y_fine - 50))]
                if y_fine.min() <= 50 <= y_fine.max()
                else np.nan
            )
    except (RuntimeError, ValueError) as e:
        logging.getLogger(__name__).debug(f"Completeness logistic fit failed: {e}")
    return fit_params, comp90, comp50


# Keys of the 'full' preset the completeness runs set themselves (on the command
# line or as their own outputs); every other setting comes from 'full'
_COMPLETENESS_SEX_SKIP = [
    "catalog_name",
    "weight_image",
    "weight_type",
    "gain_key",
    "satur_key",
    "starnnw_name",
    "phot_apertures",
]


def completeness_sextractor_config(setup) -> str:
    """SExtractor options of the completeness detection runs.

    Detection, deblending, cleaning, background and memory settings are those of
    the 'full' preset (the tile source catalog), with the same command-line
    filter and background mesh; only the outputs differ.
    """
    sxs = SextractorSetup(setup=setup)
    return yml2config(
        path_yml=sxs.path_yml(preset="full"),
        skip=_COMPLETENESS_SEX_SKIP,
        filter_name=sxs.default_filter,
        parameters_name=sxs.path_param(preset="completeness"),
        back_size=setup.sex_back_size,
        back_filtersize=setup.sex_back_filtersize,
        verbose_type="QUIET",
    )


def completeness_skymaker_config(setup) -> str:
    """SkyMaker options of the completeness injections (the 'completeness' preset
    without the per-run image, PSF, size, ZP and magnitude-limit options)."""
    skm = SkymakerSetup(setup=setup)
    return yml2config(
        path_yml=skm.path_yml(preset="completeness"),
        skip=["image_name", "psf_name", "image_size", "mag_zeropoint", "mag_limits"],
    )


def measure_completeness(
    tile_info: dict,
    setup,
    iterations: int = 20,
    mag_range: tuple[float, float] = (17.0, 22.5),
    mag_bin: float = 0.25,
    n_stars: int = 200,
    zp: float | None = None,
    background_path: str | None = None,
    status: dict | None = None,
) -> list[dict] | None:
    """
    Measure source-detection completeness for a single sub-tile.

    For each iteration, artificial stars are injected into the real image via
    SkyMaker and recovered with SExtractor.  The recovery fraction is binned
    by magnitude and by spatial sub-region, averaged over iterations, and
    fitted with a logistic curve.

    Detection is dual-image as for the tile catalog: on D = image - M with the
    RMS map sigma_W * q_det, M and q_det cut from the tile's detection background
    (``background_path``) at the sub-tile origin (TIL_X0, TIL_Y0) and frozen (the
    injected stars enter D and the image alike). Unlike the tile catalog, these
    runs use the SWarp GAIN (not GAINREF) and no WIN window cap; both affect only
    measurements, not the detection.

    The tile is subdivided into a grid of sub-regions whose size is set by
    ``setup.completeness_resolution_arcmin``.  Each sub-region produces its
    own completeness curve.  The star lists are deterministic per sub-tile
    and iteration, so COMP50/COMP90 are reproducible between runs.

    Parameters
    ----------
    tile_info : dict
        Sub-tile dict with keys ``"image"``, ``"weight"`` (required),
        ``"psf_model"``, ``"grid_index"``.
    setup
        Pipeline Setup instance.
    iterations : int
        Number of injection/recovery iterations.
    mag_range : tuple[float, float]
        (bright, faint) magnitude limits for artificial stars.
    mag_bin : float
        Magnitude bin width.
    n_stars : int
        Number of artificial stars per iteration.
    background_path : str
        Detection background of the tile (``<tile>.background.fits``).
    status : dict or None
        If given, ``status["degraded"]`` is set to True when a SExtractor
        catalog could not be read (the result is then not checkpointed).

    Returns
    -------
    list[dict] or None
        List of result dicts (one per spatial sub-region), each with keys:

        - ``mag_center``: bin centres
        - ``completeness``: mean recovery fraction (%)
        - ``completeness_err``: std across iterations (%)
        - ``comp90``: magnitude at 90 % completeness (from fit)
        - ``comp50``: magnitude at 50 % completeness (from fit)
        - ``fit_params``: logistic fit parameters
        - ``grid_index``: (i, j) in the global fine grid

        Returns ``None`` if the sub-tile has no valid PSF model.

    """
    if tile_info.get("psf_model") is None:
        return None

    image_path = tile_info["image"]
    weight_path = tile_info.get("weight")
    if weight_path is None:
        raise PipelineValueError(f"Completeness: no weight for {image_path}")
    if background_path is None:
        raise PipelineValueError("Completeness: no detection background given")
    psf_path = _psfex_to_fits(tile_info["psf_model"])

    # Read the real image and its weight
    with fits.open(image_path) as hdul:
        real_data = hdul[0].data.astype(np.float32)
        header = hdul[0].header
    with fits.open(weight_path) as whdul:
        weight_data = whdul[0].data.astype(np.float32)
    image_shape = real_data.shape

    # Valid pixels as for the detection images (finite positive weight, finite data)
    valid_mask = np.isfinite(weight_data) & (weight_data > 0) & np.isfinite(real_data)

    # Skip tiles with too few valid pixels
    valid_fraction = valid_mask.sum() / valid_mask.size
    if valid_fraction < 0.5:
        return None

    # Frozen detection background and noise factor of the tile at this sub-tile
    model, qfac = model_cutout(
        background_path, image_shape, x0=header["TIL_X0"], y0=header["TIL_Y0"]
    )
    sigfac = float(fits.getval(background_path, "SIGFAC", 0))

    # Star lists of all iterations (seeded per sub-tile and iteration), drawn
    # from the valid positions computed once
    grid_i, grid_j = tile_info.get("grid_index", (0, 0))
    positions = _valid_positions(image_shape, valid_mask)
    star_lists = [
        _draw_stars(
            image_shape,
            n_stars,
            mag_range,
            positions=positions,
            seed=[grid_i, grid_j, iteration],
        )
        if len(positions) > 0
        else None
        for iteration in range(iterations)
    ]
    del positions, valid_mask
    weight_good = np.isfinite(weight_data) & (weight_data > 0)

    # Zero point for the injected stars (the tile catalogue ZP, see
    # qc_completeness_tile)
    if zp is None:
        zp = setup.target_zp

    # Setup tool wrappers
    sxs = SextractorSetup(setup=setup)
    skm = SkymakerSetup(setup=setup)

    # SExtractor config for detection
    sex_config = completeness_sextractor_config(setup)

    # SkyMaker config
    sky_config = completeness_skymaker_config(setup)

    # Convert match radius from arcsec to pixels
    match_radius_pix = setup.completeness_match_radius / setup.coadd_pixel_scale

    ny, nx = image_shape

    # Determine spatial sub-grid within this tile
    n_sub_x = max(
        1,
        int(
            round(
                setup.completeness_tile_size_arcmin
                / setup.completeness_resolution_arcmin
            )
        ),
    )
    n_sub_y = n_sub_x
    # Pixel boundaries for sub-regions
    sub_edges_x = np.linspace(0, nx, n_sub_x + 1)
    sub_edges_y = np.linspace(0, ny, n_sub_y + 1)

    # Magnitude bins
    mag_edges = np.arange(mag_range[0], mag_range[1] + mag_bin, mag_bin)
    mag_center = (mag_edges[:-1] + mag_edges[1:]) / 2
    n_mag = len(mag_center)

    # Temp paths
    base = os.path.splitext(image_path)[0]
    starlist_path = base + ".starlist.txt"
    sky_image_path = base + ".sky.fits"
    combined_path = base + ".combined.fits"
    det_cat_path = base + ".det.cat"
    det_image_path = base + ".det.fits"
    det_rms_path = base + ".det.rms.fits"

    # Catalog of real sources in the original (uninjected) image, used below to
    # reject false matches (detections that pre-existed near injected positions).
    orig_cat_path = base + ".orig.cat"
    temp_paths = (
        orig_cat_path,
        starlist_path,
        sky_image_path,
        base + ".sky.list",  # SkyMaker's output list
        combined_path,
        det_cat_path,
        det_image_path,
        det_rms_path,
    )
    for tmp_path in temp_paths:
        remove_file(tmp_path)

    def sextractor_cmd(path_image: str, path_catalog: str) -> str:
        """Dual-image detection on the D of path_image, measurement on it."""
        return (
            f"{sxs.bin} -c {sxs.default_config} {det_image_path},{path_image} "
            f"-STARNNW_NAME {sxs.default_nnw} "
            f"-CATALOG_NAME {path_catalog} "
            f"-GAIN_KEY {setup.keywords.gain} "
            f"-SATUR_KEY {setup.keywords.saturate} "
            f"{sex_config} {dual_options(det_rms_path, weight_path)}"
        )

    def write_detection_image(data: np.ndarray) -> None:
        d = detection_d(data, weight_good, model)
        fits.writeto(det_image_path, d, header=header, overwrite=True)

    try:
        # RMS and D of the original image; the RMS stays frozen for all iterations
        d, rms = detection_arrays(real_data, weight_data, model, qfac, sigfac)
        fits.writeto(det_rms_path, rms, overwrite=True)
        fits.writeto(det_image_path, d, header=header, overwrite=True)
        del d, rms, qfac, weight_data
        run_command_shell(
            cmd=sextractor_cmd(image_path, orig_cat_path),
            silent=True,
            raise_on_error=True,
        )

        try:
            with fits.open(orig_cat_path) as cat_hdul:
                orig_data = cat_hdul[2].data
            orig_coords = np.column_stack(
                [
                    np.asarray(orig_data["XWIN_IMAGE"], dtype=float),
                    np.asarray(orig_data["YWIN_IMAGE"], dtype=float),
                ]
            )
            orig_coords = orig_coords[np.all(np.isfinite(orig_coords), axis=1)]
            orig_tree = cKDTree(orig_coords) if len(orig_coords) > 0 else None
        except (OSError, IndexError, KeyError) as e:
            logging.getLogger(__name__).warning(
                f"Completeness: could not read original-image catalog ({e}); "
                f"false-match filtering disabled for this sub-tile"
            )
            orig_tree = None
            if status is not None:
                status["degraded"] = True

        # all_completeness[si][sj] is a list of per-iteration completeness arrays
        all_completeness = [[[] for _ in range(n_sub_y)] for _ in range(n_sub_x)]

        for iteration in range(iterations):
            # Remove per-iteration temp outputs so a tool failure cannot reuse stale files
            for tmp_path in (
                sky_image_path,
                combined_path,
                det_cat_path,
                det_image_path,
            ):
                remove_file(tmp_path)

            # 1. Write the star list of this iteration
            stars = star_lists[iteration]
            if stars is None:
                continue
            _write_star_list(starlist_path, stars)

            # 2. Run SkyMaker
            sky_cmd = (
                f"{skm.bin} {starlist_path} -c {skm.default_config} "
                f"-IMAGE_NAME {sky_image_path} "
                f"-IMAGE_SIZE {nx},{ny} "
                f"-PSF_TYPE FILE -PSF_NAME {psf_path} "
                f"-MAG_ZEROPOINT {zp:.4f} "
                f"-MAG_LIMITS {mag_range[0]},{mag_range[1]} "
                f"{sky_config}"
            )
            _, stderr = run_command_shell(cmd=sky_cmd, silent=True, raise_on_error=True)

            if not os.path.isfile(sky_image_path):
                raise RuntimeError(
                    f"SkyMaker failed to create {sky_image_path}: {stderr}"
                )

            # 3. Inject: add artificial stars to real image
            with fits.open(sky_image_path) as sky_hdul:
                sky_data = sky_hdul[0].data.astype(np.float32)

            combined = real_data + sky_data
            fits.writeto(combined_path, combined, header=header, overwrite=True)

            # 4. Run SExtractor on the combined image (detection on its D)
            write_detection_image(combined)
            run_command_shell(
                cmd=sextractor_cmd(combined_path, det_cat_path),
                silent=True,
                raise_on_error=True,
            )

            # 5. Match detections to input list
            try:
                with fits.open(det_cat_path) as cat_hdul:
                    det_data = cat_hdul[2].data
                det_x = det_data["XWIN_IMAGE"]
                det_y = det_data["YWIN_IMAGE"]
            except (OSError, IndexError, KeyError) as e:
                logging.getLogger(__name__).warning(
                    f"Completeness: could not read detection catalog ({e}); "
                    f"recording 0% recovery for this iteration"
                )
                if status is not None:
                    status["degraded"] = True
                for si in range(n_sub_x):
                    for sj in range(n_sub_y):
                        all_completeness[si][sj].append(np.zeros(n_mag))
                continue

            # Build KD-tree for fast spatial matching (filter non-finite coordinates)
            det_coords = np.column_stack(
                [np.asarray(det_x, dtype=float), np.asarray(det_y, dtype=float)]
            )
            det_coords = det_coords[np.all(np.isfinite(det_coords), axis=1)]
            if len(det_coords) == 0:
                matched = np.zeros(len(stars), dtype=bool)
                indices = np.zeros(len(stars), dtype=int)
                distances = np.full(len(stars), np.inf)
            else:
                tree = cKDTree(det_coords)
                input_coords = stars[:, :2]
                distances, indices = tree.query(input_coords)
                matched = distances < match_radius_pix

            # Exclude false matches: if the matched detection is closer to an
            # original (pre-existing) source than to the injected position, it
            # is not a true recovery.
            if orig_tree is not None and matched.any():
                matched_det_coords = det_coords[indices[matched]]
                orig_dist, _ = orig_tree.query(matched_det_coords)
                false_match = orig_dist < distances[matched]
                matched_idx = np.where(matched)[0]
                matched[matched_idx[false_match]] = False

            input_mag = stars[:, 2]

            # 6. Assign each star to a spatial sub-region and bin recovery
            # Star positions are 1-based (FITS convention), convert to 0-based
            star_x = stars[:, 0] - 1.0
            star_y = stars[:, 1] - 1.0
            star_si = np.clip(
                np.searchsorted(sub_edges_x, star_x, side="right") - 1, 0, n_sub_x - 1
            )
            star_sj = np.clip(
                np.searchsorted(sub_edges_y, star_y, side="right") - 1, 0, n_sub_y - 1
            )

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                for si in range(n_sub_x):
                    for sj in range(n_sub_y):
                        mask = (star_si == si) & (star_sj == sj)
                        sub_mag = input_mag[mask]
                        sub_matched_mag = input_mag[mask & matched]
                        hist_input, _ = np.histogram(sub_mag, bins=mag_edges)
                        hist_matched, _ = np.histogram(sub_matched_mag, bins=mag_edges)
                        comp = np.where(
                            hist_input > 0, 100.0 * hist_matched / hist_input, np.nan
                        )
                        all_completeness[si][sj].append(comp)
    finally:
        for tmp_path in temp_paths:
            remove_file(tmp_path)

    # Compute the coarse tile grid_index offset for this tile
    tile_i0, tile_j0 = grid_i, grid_j

    # Build results for each sub-region
    sub_results = []
    for si in range(n_sub_x):
        for sj in range(n_sub_y):
            if not all_completeness[si][sj]:
                continue
            comp_array = np.array(all_completeness[si][sj])
            # Skip sub-tiles where most magnitude bins lack sources
            n_valid = np.sum(np.any(np.isfinite(comp_array), axis=0))
            if n_valid < len(mag_center) // 2:
                continue
            comp_mean = np.nanmean(comp_array, axis=0)
            comp_err = np.nanstd(comp_array, axis=0)
            fit_params, comp90, comp50 = _fit_completeness(
                mag_center, comp_mean, mag_range
            )
            # Map to global fine grid
            fine_i = tile_i0 * n_sub_x + si
            fine_j = tile_j0 * n_sub_y + sj
            sub_results.append(
                {
                    "mag_center": mag_center,
                    "completeness": comp_mean,
                    "completeness_err": comp_err,
                    "comp90": comp90,
                    "comp50": comp50,
                    "fit_params": fit_params,
                    "grid_index": (fine_i, fine_j),
                }
            )

    return sub_results if sub_results else None


# --------------------------------------------------------------------------- #
# Per-sub-tile checkpoints (resume an interrupted completeness run)
# --------------------------------------------------------------------------- #
_CHECKPOINT_SUFFIX = ".comp.pkl"


def _measure_indexed(idx: int, tile_info: dict, **kwargs) -> tuple:
    """(idx, measure_completeness result, degraded) for ordered assembly."""
    status = {"degraded": False}
    res = measure_completeness(tile_info=tile_info, status=status, **kwargs)
    return idx, res, status["degraded"]


def _checkpoint_path(tile_info: dict, psf_dir: str) -> str:
    stem = os.path.splitext(os.path.basename(tile_info["image"]))[0]
    return os.path.join(psf_dir, stem + _CHECKPOINT_SUFFIX)


def _file_id(path: str) -> tuple:
    st = os.stat(path)
    return os.path.abspath(path), st.st_mtime_ns, st.st_size


def _checkpoint_key(tile_info: dict, setup, kwargs: dict) -> dict:
    """Everything a sub-tile result depends on: inputs, settings, tool options."""
    import vircampype

    sxs = SextractorSetup(setup=setup)
    skm = SkymakerSetup(setup=setup)
    zp = kwargs["zp"]
    return {
        "version": vircampype.__version__,
        "grid_index": tuple(tile_info.get("grid_index", (0, 0))),
        "image": _file_id(tile_info["image"]),
        "weight": _file_id(tile_info["weight"]),
        "psf_model": _file_id(tile_info["psf_model"]),
        "background": _file_id(kwargs["background_path"]),
        "zp": float(setup.target_zp if zp is None else zp),
        "iterations": int(kwargs["iterations"]),
        "mag_range": tuple(float(v) for v in kwargs["mag_range"]),
        "mag_bin": float(kwargs["mag_bin"]),
        "n_stars": int(kwargs["n_stars"]),
        "match_radius": float(setup.completeness_match_radius),
        "pixel_scale": float(setup.coadd_pixel_scale),
        "tile_size": float(setup.completeness_tile_size_arcmin),
        "resolution": float(setup.completeness_resolution_arcmin),
        "sex": (
            sxs.bin,
            sxs.default_config,
            sxs.default_nnw,
            setup.keywords.gain,
            setup.keywords.saturate,
            completeness_sextractor_config(setup),
        ),
        "sky": (skm.bin, skm.default_config, completeness_skymaker_config(setup)),
    }


def _load_checkpoint(path: str, key: dict) -> tuple[bool, list[dict] | None]:
    """(True, result) if path holds a result for exactly this key; a stale or
    unreadable checkpoint is deleted."""
    if not os.path.isfile(path):
        return False, None
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if data["key"] == key:
            return True, data["result"]
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        IndexError,
    ):
        pass
    remove_file(path)
    return False, None


def _write_checkpoint(path: str, key: dict, result: list[dict] | None) -> None:
    """Write a checkpoint atomically (lossless pickle)."""
    path_part = f"{path}.{os.getpid()}.part"
    try:
        with open(path_part, "wb") as f:
            pickle.dump({"key": key, "result": result}, f, pickle.HIGHEST_PROTOCOL)
        os.replace(path_part, path)
    finally:
        if os.path.exists(path_part):
            os.remove(path_part)


def remove_checkpoints(psf_dir: str) -> None:
    """Delete all completeness checkpoints in psf_dir."""
    if os.path.isdir(psf_dir):
        for name in os.listdir(psf_dir):
            if name.endswith(_CHECKPOINT_SUFFIX):
                remove_file(os.path.join(psf_dir, name))


# --------------------------------------------------------------------------- #
# Top-level completeness runner
# --------------------------------------------------------------------------- #
def run_completeness(
    image_path: str,
    weight_path: str | None,
    setup,
    tiles_dir: str,
    psf_dir: str,
    zp: float | None = None,
    image_hdu: int | str = 0,
    weight_hdu: int | str = 0,
    background_path: str | None = None,
) -> list[dict]:
    """
    Run the full completeness analysis on a tile image.

    Tiles the image into sub-tiles, builds PSF models, and measures
    completeness for each sub-tile.

    Parameters
    ----------
    image_path : str
        Path to the tile FITS image.
    weight_path : str or None
        Path to the tile weight image.
    setup
        Pipeline Setup instance.
    tiles_dir : str
        Output directory for sub-tile images and weights.
    psf_dir : str
        Output directory for PSF catalogs and models.
    image_hdu : int or str
        Index or EXTNAME of the image HDU (default: the primary).
    weight_hdu : int or str
        Index or EXTNAME of the weight HDU (default: the primary).
    background_path : str
        Detection background of the tile (``<tile>.background.fits``); the
        sub-tile detection images are cut from it.

    Returns
    -------
    list[dict]
        List of completeness result dicts (one per sub-tile that has a valid
        PSF model).  See :func:`measure_completeness` for the dict format.

    """
    from vircampype.tools.fitstools import tile_fits

    if weight_path is None or background_path is None:
        raise PipelineValueError(
            "Completeness needs the tile weight and detection background"
        )
    # The detection background must belong to this tile (sub-tiles are cut from both)
    with fits.open(image_path, memmap=True) as hdul:
        tile_shape = hdul[image_hdu].data.shape
    read_background(background_path, parent_shape=tile_shape)

    # 1. Tile the image
    tile_infos, n_tiles_written = tile_fits(
        image_path=image_path,
        out_dir=tiles_dir,
        tile_size_arcmin=setup.completeness_tile_size_arcmin,
        pixel_scale_arcsec=setup.coadd_pixel_scale,
        weight_path=weight_path,
        prefix="comp_tile",
        overwrite=setup.overwrite,
        image_hdu=image_hdu,
        weight_hdu=weight_hdu,
    )

    n_sub = len(tile_infos)
    if n_tiles_written == 0:
        print_message(
            message=f"Sub-tiles already exist for all {n_sub} tiles",
            kind="warning",
            end="\n",
        )
    else:
        print_message(
            message=f"Tiled into {n_sub} sub-tiles ({n_tiles_written} newly created)",
            kind="okblue",
            end="\n",
        )

    # 2. Build PSF models
    tile_infos = build_psf_models(tile_infos=tile_infos, setup=setup, psf_dir=psf_dir)

    # 3. Measure completeness per sub-tile
    valid_tiles = [t for t in tile_infos if t.get("psf_model") is not None]
    n_valid = len(valid_tiles)

    kwargs = dict(
        setup=setup,
        zp=zp,
        background_path=background_path,
        iterations=setup.completeness_iterations,
        mag_range=(setup.completeness_mag_lo, setup.completeness_mag_hi),
        mag_bin=setup.completeness_mag_bin,
        n_stars=max(
            10,
            int(
                setup.completeness_star_density * setup.completeness_tile_size_arcmin**2
            ),
        ),
    )

    # Results of an interrupted earlier run (exact, see _checkpoint_key)
    if setup.overwrite:
        remove_checkpoints(psf_dir)
    ckpt_paths = [_checkpoint_path(t, psf_dir) for t in valid_tiles]
    ckpt_keys = [_checkpoint_key(t, setup, kwargs) for t in valid_tiles]
    slots: list[list[dict] | None] = [None] * n_valid
    pending = []
    for idx in range(n_valid):
        found, res = (
            (False, None)
            if setup.overwrite
            else _load_checkpoint(ckpt_paths[idx], ckpt_keys[idx])
        )
        if found:
            slots[idx] = res
        else:
            pending.append(idx)
    n_pending = len(pending)
    if n_pending < n_valid:
        print_message(
            message=f"{n_valid - n_pending}/{n_valid} sub-tiles restored from "
            "checkpoints",
            kind="warning",
            end="\n",
        )

    n_jobs = min(n_pending, setup.n_jobs)
    print_message(
        message=f"Measuring completeness on {n_pending} sub-tiles "
        f"({setup.completeness_iterations} iterations each, {n_jobs} parallel)",
        kind="okblue",
        end="\n",
    )

    def store(idx: int, res: list[dict] | None, degraded: bool) -> None:
        """Keep the result in its input slot; checkpoint it unless degraded."""
        slots[idx] = res
        if not degraded:
            _write_checkpoint(ckpt_paths[idx], ckpt_keys[idx], res)

    tstart = time.time()
    if n_jobs > 1:
        from joblib import Parallel, delayed

        # Consume completions as a generator so progress (bar + DEBUG trace)
        # is reported from the main process: loky worker records never reach
        # the file log, and joblib's verbose output would bypass logging.
        # Results go to their input slot, so the output order is the input
        # order however the workers finish.
        result_gen = Parallel(
            n_jobs=n_jobs, prefer="processes", return_as="generator_unordered"
        )(delayed(_measure_indexed)(idx, valid_tiles[idx], **kwargs) for idx in pending)
        # Create the bar at 0/N right away: the first sub-tile result can take
        # many minutes, and the task would otherwise only appear when it lands.
        message_calibration(
            n_current=0, n_total=n_pending, name="completeness sub-tiles"
        )
        for count, (idx, res, degraded) in enumerate(result_gen, 1):
            message_calibration(
                n_current=count,
                n_total=n_pending,
                name="completeness sub-tiles",
            )
            store(idx, res, degraded)
    else:
        for count, idx in enumerate(pending, 1):
            message_calibration(
                n_current=count,
                n_total=n_pending,
                name=os.path.basename(valid_tiles[idx]["image"]),
            )
            store(*_measure_indexed(idx, valid_tiles[idx], **kwargs))

    # Flatten in input order: each tile returns a list of sub-region dicts
    results = []
    for r in slots:
        if r is not None:
            results.extend(r)

    elapsed = time.time() - tstart
    print_message(
        message=f"\n-> {len(results)} sub-regions done in {elapsed:.1f}s",
        kind="okblue",
        end="\n",
    )

    return results


# --------------------------------------------------------------------------- #
# QC Plotting
# --------------------------------------------------------------------------- #
def plot_completeness_curves(
    results: list[dict],
    out_path: str,
    mag_range: tuple[float, float] = (17.0, 22.5),
    dpi: int = 300,
) -> None:
    """
    Plot completeness curves for all sub-tiles in a single PDF.

    Each sub-tile gets one subplot showing data points with error bars,
    the logistic fit, and a horizontal line at 90%.

    Parameters
    ----------
    results : list[dict]
        Output of :func:`run_completeness`.
    out_path : str
        Output PDF path.
    mag_range : tuple[float, float]
        Magnitude range for the x-axis.

    """
    import matplotlib.pyplot as plt

    if not results:
        return

    # Determine grid dimensions from grid_index
    indices = [r["grid_index"] for r in results if r.get("grid_index") is not None]
    if not indices:
        return

    ncols = max(i for i, _ in indices) + 1
    nrows = max(j for _, j in indices) + 1

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4 * ncols, 3.5 * nrows),
        squeeze=False,
    )

    # Build lookup from grid_index to result
    result_map = {}
    for res in results:
        gi = res.get("grid_index")
        if gi is not None:
            result_map[gi] = res

    for j in range(nrows):
        for i in range(ncols):
            # Flip y so row 0 is at the bottom
            ax = axes[nrows - 1 - j, i]
            res = result_map.get((i, j))

            if res is None:
                ax.set_visible(False)
                continue

            mag = res["mag_center"]
            comp = res["completeness"]
            err = res["completeness_err"]

            ax.errorbar(
                mag,
                comp,
                yerr=err,
                fmt="o",
                ms=3,
                color="#08519c",
                ecolor="#6baed6",
                capsize=2,
                lw=0.8,
                zorder=2,
            )

            # Plot fit curve
            if res["fit_params"] is not None:
                x_fine = np.linspace(mag_range[0], mag_range[1], 200)
                y_fine = _logistic(x_fine, *res["fit_params"])
                ax.plot(x_fine, y_fine, "-", color="#e34a33", lw=1.2, zorder=3)

            # Reference lines at 0%, 90%, and 100%
            ax.axhline(0, ls="-", color="lightgrey", lw=0.5, zorder=1)
            ax.axhline(90, ls="--", color="grey", lw=0.7, zorder=1)
            ax.axhline(100, ls="-", color="lightgrey", lw=0.5, zorder=1)
            if np.isfinite(res["comp90"]):
                ax.axvline(res["comp90"], ls=":", color="#e34a33", lw=0.7, zorder=1)

            ax.set_title(f"tile ({i},{j})  90%={res['comp90']:.2f}", fontsize=8)
            ax.set_xlim(mag_range)
            ax.set_ylim(-5, 110)
            ax.set_xlabel("Magnitude", fontsize=7)
            ax.set_ylabel("Completeness [%]", fontsize=7)
            ax.tick_params(labelsize=6)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def plot_completeness_tile(
    results: list[dict],
    out_path: str,
    mag_range: tuple[float, float] = (17.0, 22.5),
    dpi: int = 300,
) -> None:
    """
    Plot the average completeness curve across all sub-tiles.

    Parameters
    ----------
    results : list[dict]
        Output of :func:`run_completeness`.
    out_path : str
        Output PDF path.
    mag_range : tuple[float, float]
        Magnitude range for the x-axis.

    """
    import matplotlib.pyplot as plt
    from scipy.optimize import curve_fit

    if not results:
        return

    # Stack completeness arrays and compute mean across sub-tiles
    mag_center = results[0]["mag_center"]
    comp_stack = np.array([r["completeness"] for r in results])

    # Require at least 3 sub-tiles with data per magnitude bin for error bars
    n_valid = np.sum(np.isfinite(comp_stack), axis=0)
    comp_mean = np.nanmean(comp_stack, axis=0)
    # Asymmetric error bars from 16th/84th percentiles
    pct_lo = np.nanpercentile(comp_stack, 16, axis=0)
    pct_hi = np.nanpercentile(comp_stack, 84, axis=0)
    comp_err = np.array([comp_mean - pct_lo, pct_hi - comp_mean])
    # Suppress error bars for bins with too few sub-tiles and clamp negatives
    comp_err[:, n_valid < 3] = 0.0
    np.clip(comp_err, 0.0, None, out=comp_err)

    # Fit logistic to the tile-average curve
    fit_params = None
    comp90 = np.nan
    comp50 = np.nan
    try:
        clean = np.isfinite(mag_center) & np.isfinite(comp_mean)
        if np.sum(clean) > 4:
            mid = (mag_range[0] + mag_range[1]) / 2
            popt, _ = curve_fit(
                _logistic,
                mag_center[clean],
                comp_mean[clean],
                p0=[100, 8, mid, 100, 1.0],
                bounds=([0, 0, mag_range[0], 0, 0], [100, 50, mag_range[1], 100, 20]),
                maxfev=10000,
            )
            fit_params = popt
            x_fine = np.arange(mag_range[0], mag_range[1], 0.01)
            y_fine = _logistic(x_fine, *popt)
            comp90 = (
                x_fine[np.argmin(np.abs(y_fine - 90))]
                if y_fine.min() <= 90 <= y_fine.max()
                else np.nan
            )
            comp50 = (
                x_fine[np.argmin(np.abs(y_fine - 50))]
                if y_fine.min() <= 50 <= y_fine.max()
                else np.nan
            )
    except (RuntimeError, ValueError):
        pass

    # Plot
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.errorbar(
        mag_center,
        comp_mean,
        yerr=comp_err,
        fmt="o",
        ms=4,
        color="#08519c",
        ecolor="#6baed6",
        capsize=2,
        lw=0.8,
        zorder=2,
        label="Mean across sub-tiles",
    )

    if fit_params is not None:
        x_fine = np.linspace(mag_range[0], mag_range[1], 200)
        y_fine = _logistic(x_fine, *fit_params)
        ax.plot(
            x_fine, y_fine, "-", color="#e34a33", lw=1.5, zorder=3, label="Logistic fit"
        )

    ax.axhline(0, ls="-", color="lightgrey", lw=0.5, zorder=1)
    ax.axhline(50, ls="--", color="grey", lw=0.7, zorder=1)
    ax.axhline(90, ls="--", color="grey", lw=0.7, zorder=1)
    ax.axhline(100, ls="-", color="lightgrey", lw=0.5, zorder=1)
    if np.isfinite(comp90):
        ax.axvline(comp90, ls=":", color="#e34a33", lw=0.7, zorder=1)
        ax.text(
            comp90 + 0.1,
            85,
            f"90%: {comp90:.2f}",
            fontsize=9,
            color="#e34a33",
        )
    if np.isfinite(comp50):
        ax.axvline(comp50, ls=":", color="#e34a33", lw=0.7, zorder=1)
        ax.text(
            comp50 + 0.1,
            45,
            f"50%: {comp50:.2f}",
            fontsize=9,
            color="#e34a33",
        )

    ax.set_xlim(mag_range)
    ax.set_ylim(-5, 110)
    ax.set_xlabel("Magnitude")
    ax.set_ylabel("Completeness [%]")
    ax.set_title(f"Tile completeness ({len(results)} sub-tiles)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def plot_completeness_map(
    results: list[dict],
    out_path: str,
    dpi: int = 300,
) -> None:
    """
    Plot a 2D map of 90%-completeness magnitude across sub-tiles.

    Parameters
    ----------
    results : list[dict]
        Output of :func:`run_completeness`.
    out_path : str
        Output PDF path.

    """
    import matplotlib.pyplot as plt

    if not results:
        return

    # Determine grid dimensions from grid_index
    indices = [r["grid_index"] for r in results if r.get("grid_index") is not None]
    if not indices:
        return

    ncols = max(i for i, _ in indices) + 1
    nrows = max(j for _, j in indices) + 1

    # Grid axes: (nrows=j, ncols=i) matching image convention
    grid = np.full((nrows, ncols), np.nan)
    for res in results:
        gi = res.get("grid_index")
        if gi is not None:
            grid[gi[1], gi[0]] = res["comp90"]

    fig, ax = plt.subplots(figsize=(max(4, ncols * 1.5), max(3, nrows * 1.5)))

    im = ax.imshow(
        grid,
        origin="lower",
        cmap="YlGnBu",
        aspect="equal",
        interpolation="nearest",
        rasterized=True,
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("90% completeness [mag]", fontsize=9)

    # Annotate cells
    for j in range(nrows):
        for i in range(ncols):
            val = grid[j, i]
            if np.isfinite(val):
                ax.text(
                    i,
                    j,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                )

    ax.set_xlabel("Tile column (i)")
    ax.set_ylabel("Tile row (j)")
    ax.set_title("90% Completeness Magnitude")
    ax.set_xticks(range(ncols))
    ax.set_yticks(range(nrows))

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def build_completeness_image(
    results: list[dict],
    tile_header: fits.Header,
    tile_shape: tuple[int, int],
    out_path: str,
    resize_factor: float = 0.25,
    weight_path: str | None = None,
    weight_hdu: int | str = 0,
    grid_shape: tuple[int, int] | None = None,
) -> None:
    """
    Write a FITS completeness image at a reduced resolution.

    The output image has the same sky footprint as the parent tile, scaled
    by *resize_factor* (matching the statistics images).  Each pixel is
    assigned the comp90 value of the sub-tile it falls in.  Pixels where
    the weight map is zero are set to NaN.

    Parameters
    ----------
    results : list[dict]
        Output of :func:`run_completeness`.
    tile_header : `~astropy.io.fits.Header`
        Header of the parent tile image (must contain a valid WCS).
    tile_shape : tuple[int, int]
        ``(ny, nx)`` pixel shape of the parent tile.
    out_path : str
        Output FITS file path.
    resize_factor : float
        Output size relative to the parent tile (default 0.25).
    weight_path : str or None
        Path to the weight image.  Zero-weight pixels are masked as NaN.
    weight_hdu : int or str
        Index or EXTNAME of the weight HDU in *weight_path*.
    grid_shape : tuple[int, int] or None
        Full ``(nrows, ncols)`` fine sub-tile grid shape so missing edge
        sub-tiles remain NaN instead of shrinking the mapped grid.

    """
    if not results:
        return

    indices = [r["grid_index"] for r in results if r.get("grid_index") is not None]
    if not indices:
        return

    max_i = max(i for i, _ in indices)
    max_j = max(j for _, j in indices)
    if grid_shape is not None:
        nrows, ncols = grid_shape
        if nrows <= max_j or ncols <= max_i:
            raise ValueError(
                f"grid_shape {grid_shape} is smaller than result grid indices "
                f"(max row={max_j}, max col={max_i})"
            )
    else:
        ncols = max_i + 1
        nrows = max_j + 1

    ny_parent, nx_parent = tile_shape
    ny_out = max(1, int(round(ny_parent * resize_factor)))
    nx_out = max(1, int(round(nx_parent * resize_factor)))
    scale = 1.0 / resize_factor

    # Build comp90 lookup grid (y=j, x=i)
    comp_grid = np.full((nrows, ncols), np.nan, dtype=np.float32)
    for res in results:
        gi = res.get("grid_index")
        if gi is not None:
            comp_grid[gi[1], gi[0]] = res["comp90"]

    # Map each output pixel to its sub-tile index
    # Output pixel (ox, oy) corresponds to parent pixel (ox*scale, oy*scale)
    oy = np.arange(ny_out)
    ox = np.arange(nx_out)
    parent_y = (oy + 0.5) * scale
    parent_x = (ox + 0.5) * scale

    # Sub-tile index for each parent pixel
    tile_j = np.clip((parent_y * nrows / ny_parent).astype(int), 0, nrows - 1)
    tile_i = np.clip((parent_x * ncols / nx_parent).astype(int), 0, ncols - 1)

    # Build output image via indexing
    image = comp_grid[tile_j[:, np.newaxis], tile_i[np.newaxis, :]]

    # Mask zero-weight pixels using the exact WCS pixel footprint (scale = 1 / resize_factor)
    if weight_path is not None:
        with fits.open(weight_path, memmap=True) as whdul:
            weight_full = whdul[weight_hdu].data
            ny_w, nx_w = weight_full.shape
            has_weight = np.zeros((ny_out, nx_out), dtype=bool)
            if ny_out <= ny_w and nx_out <= nx_w:
                scale_y = scale * (ny_w / ny_parent)
                scale_x = scale * (nx_w / nx_parent)
                y_starts = np.clip(
                    np.floor(np.arange(ny_out) * scale_y).astype(int), 0, ny_w - 1
                )
                y_ends = np.clip(
                    np.ceil((np.arange(ny_out) + 1) * scale_y).astype(int),
                    y_starts + 1,
                    ny_w,
                )
                x_starts = np.clip(
                    np.floor(np.arange(nx_out) * scale_x).astype(int), 0, nx_w - 1
                )
                x_ends = np.clip(
                    np.ceil((np.arange(nx_out) + 1) * scale_x).astype(int),
                    x_starts + 1,
                    nx_w,
                )
                for oy0 in range(0, ny_out, 256):
                    oy1 = min(ny_out, oy0 + 256)
                    strip_y0 = int(y_starts[oy0])
                    strip_y1 = int(y_ends[oy1 - 1])
                    strip = weight_full[strip_y0:strip_y1, :] > 0
                    for oy in range(oy0, oy1):
                        row_any = np.any(
                            strip[y_starts[oy] - strip_y0 : y_ends[oy] - strip_y0, :],
                            axis=0,
                        )
                        cs = np.concatenate(([0], np.cumsum(row_any, dtype=np.int64)))
                        has_weight[oy] = (cs[x_ends] - cs[x_starts]) > 0
            else:
                py = np.clip((parent_y * ny_w / ny_parent).astype(int), 0, ny_w - 1)
                px = np.clip((parent_x * nx_w / nx_parent).astype(int), 0, nx_w - 1)
                for oy0 in range(0, ny_out, 256):
                    oy1 = min(ny_out, oy0 + 256)
                    has_weight[oy0:oy1] = weight_full[py[oy0:oy1], :][:, px] > 0
            image[~has_weight] = np.nan

    # Build WCS header scaled by resize_factor
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = nx_out
    hdr["NAXIS2"] = ny_out
    hdr["BITPIX"] = -32

    if "CRPIX1" in tile_header:
        hdr["CRPIX1"] = (tile_header["CRPIX1"] - 0.5) * resize_factor + 0.5
    if "CRPIX2" in tile_header:
        hdr["CRPIX2"] = (tile_header["CRPIX2"] - 0.5) * resize_factor + 0.5
    if "CRVAL1" in tile_header:
        hdr["CRVAL1"] = tile_header["CRVAL1"]
    if "CRVAL2" in tile_header:
        hdr["CRVAL2"] = tile_header["CRVAL2"]
    if "CTYPE1" in tile_header:
        hdr["CTYPE1"] = tile_header["CTYPE1"]
    if "CTYPE2" in tile_header:
        hdr["CTYPE2"] = tile_header["CTYPE2"]

    for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
        if key in tile_header:
            hdr[key] = tile_header[key] * scale

    if "CD1_1" not in tile_header:
        if "CDELT1" in tile_header:
            hdr["CDELT1"] = tile_header["CDELT1"] * scale
        if "CDELT2" in tile_header:
            hdr["CDELT2"] = tile_header["CDELT2"] * scale

    hdr["BUNIT"] = ("mag", "90% completeness magnitude")

    fits.writeto(out_path, image.astype(np.float32), header=hdr, overwrite=True)


# --------------------------------------------------------------------------- #
# Results I/O
# --------------------------------------------------------------------------- #
def save_completeness_results(
    results: list[dict],
    out_path: str,
    mag_range: tuple[float, float] = (15.0, 22.5),
) -> None:
    """
    Save completeness results to a FITS file with two binary table HDUs.

    HDU 1 (TILE_SUMMARY): sigma-clipped mean curve across all sub-tiles with
    percentiles and logistic fit parameters.

    HDU 2 (SUBTILES): one row per sub-tile with per-bin completeness arrays
    and fit parameters.

    Parameters
    ----------
    results : list[dict]
        Output of :func:`run_completeness`.
    out_path : str
        Output FITS file path.
    mag_range : tuple[float, float]
        Magnitude range used for fitting.

    """
    if not results:
        return

    mag_center = results[0]["mag_center"]
    n_bins = len(mag_center)

    # --- Subtiles table ---
    n_sub = len(results)
    grid_i = np.zeros(n_sub, dtype=np.int32)
    grid_j = np.zeros(n_sub, dtype=np.int32)
    comp_arr = np.full((n_sub, n_bins), np.nan, dtype=np.float32)
    comp_err_arr = np.full((n_sub, n_bins), np.nan, dtype=np.float32)
    comp90_arr = np.full(n_sub, np.nan, dtype=np.float32)
    comp50_arr = np.full(n_sub, np.nan, dtype=np.float32)
    fit_l = np.full(n_sub, np.nan, dtype=np.float32)
    fit_k = np.full(n_sub, np.nan, dtype=np.float32)
    fit_x0 = np.full(n_sub, np.nan, dtype=np.float32)
    fit_offset = np.full(n_sub, np.nan, dtype=np.float32)
    fit_slope = np.full(n_sub, np.nan, dtype=np.float32)

    for idx, r in enumerate(results):
        gi = r.get("grid_index")
        if gi is not None:
            grid_i[idx], grid_j[idx] = gi
        comp_arr[idx] = r["completeness"]
        comp_err_arr[idx] = r["completeness_err"]
        comp90_arr[idx] = r["comp90"]
        comp50_arr[idx] = r["comp50"]
        if r["fit_params"] is not None:
            fit_l[idx] = r["fit_params"][0]
            fit_k[idx] = r["fit_params"][1]
            fit_x0[idx] = r["fit_params"][2]
            fit_offset[idx] = r["fit_params"][3]
            fit_slope[idx] = r["fit_params"][4]

    subtile_cols = [
        fits.Column(name="grid_i", format="J", array=grid_i),
        fits.Column(name="grid_j", format="J", array=grid_j),
        fits.Column(
            name="mag_center",
            format=f"{n_bins}E",
            array=np.broadcast_to(
                np.asarray(mag_center, dtype=np.float32), (n_sub, n_bins)
            ).copy(),
        ),
        fits.Column(name="completeness", format=f"{n_bins}E", array=comp_arr),
        fits.Column(name="completeness_err", format=f"{n_bins}E", array=comp_err_arr),
        fits.Column(name="comp90", format="E", array=comp90_arr),
        fits.Column(name="comp50", format="E", array=comp50_arr),
        fits.Column(name="fit_l", format="E", array=fit_l),
        fits.Column(name="fit_k", format="E", array=fit_k),
        fits.Column(name="fit_x0", format="E", array=fit_x0),
        fits.Column(name="fit_offset", format="E", array=fit_offset),
        fits.Column(name="fit_slope", format="E", array=fit_slope),
    ]
    subtile_hdu = fits.BinTableHDU.from_columns(subtile_cols, name="SUBTILES")

    # --- Tile summary ---
    comp_stack = np.array([r["completeness"] for r in results])

    comp_mean = np.nanmean(comp_stack, axis=0)
    pct_lo = np.nanpercentile(comp_stack, 16, axis=0)
    pct_hi = np.nanpercentile(comp_stack, 84, axis=0)

    # Fit logistic to tile-average curve
    tile_fit = np.full(5, np.nan, dtype=np.float32)
    tile_comp90 = np.nan
    tile_comp50 = np.nan
    try:
        clean = np.isfinite(mag_center) & np.isfinite(comp_mean)
        if np.sum(clean) > 4:
            mid = (mag_range[0] + mag_range[1]) / 2
            popt, _ = curve_fit(
                _logistic,
                mag_center[clean],
                comp_mean[clean],
                p0=[100, 8, mid, 100, 1.0],
                bounds=([0, 0, mag_range[0], 0, 0], [100, 50, mag_range[1], 100, 20]),
                maxfev=10000,
            )
            tile_fit = popt.astype(np.float32)
            x_fine = np.arange(mag_range[0], mag_range[1], 0.01)
            y_fine = _logistic(x_fine, *popt)
            tile_comp90 = (
                x_fine[np.argmin(np.abs(y_fine - 90))]
                if y_fine.min() <= 90 <= y_fine.max()
                else np.nan
            )
            tile_comp50 = (
                x_fine[np.argmin(np.abs(y_fine - 50))]
                if y_fine.min() <= 50 <= y_fine.max()
                else np.nan
            )
    except (RuntimeError, ValueError):
        pass

    tile_cols = [
        fits.Column(
            name="mag_center",
            format=f"{n_bins}E",
            array=mag_center.reshape(1, -1).astype(np.float32),
        ),
        fits.Column(
            name="comp_mean",
            format=f"{n_bins}E",
            array=comp_mean.reshape(1, -1).astype(np.float32),
        ),
        fits.Column(
            name="comp_pct16",
            format=f"{n_bins}E",
            array=pct_lo.reshape(1, -1).astype(np.float32),
        ),
        fits.Column(
            name="comp_pct84",
            format=f"{n_bins}E",
            array=pct_hi.reshape(1, -1).astype(np.float32),
        ),
        fits.Column(
            name="comp90", format="E", array=np.array([tile_comp90], dtype=np.float32)
        ),
        fits.Column(
            name="comp50", format="E", array=np.array([tile_comp50], dtype=np.float32)
        ),
        fits.Column(
            name="fit_l", format="E", array=np.array([tile_fit[0]], dtype=np.float32)
        ),
        fits.Column(
            name="fit_k", format="E", array=np.array([tile_fit[1]], dtype=np.float32)
        ),
        fits.Column(
            name="fit_x0", format="E", array=np.array([tile_fit[2]], dtype=np.float32)
        ),
        fits.Column(
            name="fit_offset",
            format="E",
            array=np.array([tile_fit[3]], dtype=np.float32),
        ),
        fits.Column(
            name="fit_slope",
            format="E",
            array=np.array([tile_fit[4]], dtype=np.float32),
        ),
    ]
    tile_hdu = fits.BinTableHDU.from_columns(tile_cols, name="TILE_SUMMARY")

    # Write atomically so an interrupted run never leaves a corrupt results file
    hdul = fits.HDUList([fits.PrimaryHDU(), tile_hdu, subtile_hdu])
    path_part = f"{out_path}.{os.getpid()}.part"
    try:
        hdul.writeto(path_part, overwrite=True)
        os.replace(path_part, out_path)
    finally:
        if os.path.exists(path_part):
            os.remove(path_part)


def load_completeness_results(path: str) -> tuple[list[dict], dict]:
    """
    Load completeness results from a FITS file written by
    :func:`save_completeness_results`.

    Parameters
    ----------
    path : str
        Path to the FITS file.

    Returns
    -------
    results : list[dict]
        Per-sub-tile results in the same format as :func:`measure_completeness`.
    tile_summary : dict
        Tile-averaged summary with keys ``mag_center``, ``comp_mean``,
        ``comp_pct16``, ``comp_pct84``, ``comp90``, ``comp50``, ``fit_params``.

    """
    with fits.open(path) as hdul:
        # Tile summary
        tile = hdul["TILE_SUMMARY"].data
        tile_fit = np.array(
            [
                tile["fit_l"][0],
                tile["fit_k"][0],
                tile["fit_x0"][0],
                tile["fit_offset"][0],
                tile["fit_slope"][0],
            ]
        )
        tile_summary = {
            "mag_center": np.array(tile["mag_center"][0]),
            "comp_mean": np.array(tile["comp_mean"][0]),
            "comp_pct16": np.array(tile["comp_pct16"][0]),
            "comp_pct84": np.array(tile["comp_pct84"][0]),
            "comp90": float(tile["comp90"][0]),
            "comp50": float(tile["comp50"][0]),
            "fit_params": tile_fit if np.isfinite(tile_fit).all() else None,
        }

        # Subtiles
        sub = hdul["SUBTILES"].data
        results = []
        for row in sub:
            fp = np.array(
                [
                    row["fit_l"],
                    row["fit_k"],
                    row["fit_x0"],
                    row["fit_offset"],
                    row["fit_slope"],
                ]
            )
            results.append(
                {
                    "mag_center": np.array(row["mag_center"]),
                    "completeness": np.array(row["completeness"]),
                    "completeness_err": np.array(row["completeness_err"]),
                    "comp90": float(row["comp90"]),
                    "comp50": float(row["comp50"]),
                    "fit_params": fp if np.isfinite(fp).all() else None,
                    "grid_index": (int(row["grid_i"]), int(row["grid_j"])),
                }
            )

    return results, tile_summary


def completeness_cards(results: list[dict]) -> list[Card]:
    """Median, min and max of comp90 and comp50 as eight-character cards.

    A group (90% or 50%) without any finite value yields no cards.
    """
    cards = []
    for level in (90, 50):
        values = [r[f"comp{level}"] for r in results if np.isfinite(r[f"comp{level}"])]
        if not values:
            continue
        for suffix, func, label in (
            ("MD", np.median, "Median"),
            ("MN", np.min, "Min"),
            ("MX", np.max, "Max"),
        ):
            cards.append(
                (
                    f"COMP{level}{suffix}",
                    round(float(func(values)), 3),
                    f"{label} {level}% completeness (mag)",
                )
            )
    return cards


def qc_completeness_tile(image_path: str, setup) -> None:
    """Run completeness analysis on a tile and generate all QC products.

    Parameters
    ----------
    image_path : str
        Path to the tile FITS image.
    setup
        Pipeline Setup instance.

    """

    from vircampype.tools.messaging import check_file_exists, print_header

    print_header(
        header="TILE QC COMPLETENESS",
        silent=setup.silent,
        left=None,
        right=None,
    )

    tstart = time.time()

    qc_dir = setup.folders["qc_completeness"]
    results_path = os.path.join(qc_dir, "completeness_results.fits")
    weight_path = image_path.removesuffix(".fits") + ".weight.fits"
    background_path = setup.path_coadd_background
    if not os.path.isfile(background_path):
        raise PipelineFileNotFoundError(
            f"Completeness: detection background {background_path} not found "
            "(photometry_tile writes it)"
        )

    # Skip only if results exist AND are at least as new as the tile, its weight
    # map and its detection background (so a rebuilt tile or catalog never silently
    # inherits obsolete COMP* cards).
    newest_input_mtime = max(
        os.path.getmtime(image_path), os.path.getmtime(background_path)
    )
    if os.path.isfile(weight_path):
        newest_input_mtime = max(newest_input_mtime, os.path.getmtime(weight_path))
    if (
        os.path.isfile(results_path)
        and not setup.overwrite
        and os.path.getmtime(results_path) >= newest_input_mtime
    ):
        check_file_exists(file_path=results_path, silent=setup.silent)
        # Ensure COMP* cards are present on the tile header (e.g. from an
        # interrupted prior run before card stamping)
        loaded_results, _ = load_completeness_results(results_path)
        cards = completeness_cards(loaded_results)
        if cards:
            hdr_tile = fits.getheader(image_path, 0)
            if any(key not in hdr_tile for key, _, _ in cards):
                set_cards(image_path, cards, hdu=0)
        print_message(
            message=f"\n-> Elapsed time: {time.time() - tstart:.2f}s",
            kind="okblue",
            end="\n",
        )
        return
    # A rerun without results must not leave the old QC products
    for name in ("completeness_results.fits", "completeness.fits"):
        remove_file(os.path.join(qc_dir, name))
    for name in ("curves", "map", "tile"):
        remove_file(os.path.join(qc_dir, f"completeness_{name}.pdf"))
    # ... nor the old COMP cards on the image (a level may come out unmeasurable)
    comp_keys = tuple(f"COMP{lvl}{s}" for lvl in (90, 50) for s in ("MD", "MN", "MX"))
    if any(key in fits.getheader(image_path, 0) for key in comp_keys):
        set_cards(image_path, [], hdu=0, remove=comp_keys)

    # Zero point for the injected (unit-sum PSF) stars: the Phase 3 PHOTZP of
    # the tile, written by the photometry step.
    zp = fits.getheader(image_path, 0).get("PHOTZP")
    if zp is None:
        logging.getLogger(__name__).warning(
            f"Completeness: no PHOTZP in {image_path}; "
            f"using target_zp = {setup.target_zp}"
        )
        zp = setup.target_zp

    results = run_completeness(
        image_path=image_path,
        weight_path=weight_path,
        setup=setup,
        tiles_dir=setup.folders["temp_completeness_tiles"],
        psf_dir=setup.folders["temp_completeness_psf"],
        zp=zp,
        background_path=background_path,
    )

    if results:
        print_message(
            message="Generating QC plots and completeness image",
            kind="okblue",
            end="\n",
        )
        plot_completeness_curves(
            results=results,
            out_path=os.path.join(qc_dir, "completeness_curves.pdf"),
            mag_range=(setup.completeness_mag_lo, setup.completeness_mag_hi),
            dpi=setup.qc_plot_dpi,
        )
        plot_completeness_map(
            results=results,
            out_path=os.path.join(qc_dir, "completeness_map.pdf"),
            dpi=setup.qc_plot_dpi,
        )
        plot_completeness_tile(
            results=results,
            out_path=os.path.join(qc_dir, "completeness_tile.pdf"),
            mag_range=(setup.completeness_mag_lo, setup.completeness_mag_hi),
            dpi=setup.qc_plot_dpi,
        )

        # Write completeness FITS image with full fine sub-tile grid dimensions
        with fits.open(image_path) as hdul:
            tile_header = hdul[0].header
            tile_shape = (hdul[0].data.shape[0], hdul[0].data.shape[1])
        tile_size_pix = int(
            round(setup.completeness_tile_size_arcmin * 60.0 / setup.coadd_pixel_scale)
        )
        nx_tiles = max(1, int(round(tile_shape[1] / tile_size_pix)))
        ny_tiles = max(1, int(round(tile_shape[0] / tile_size_pix)))
        n_sub = max(
            1,
            int(
                round(
                    setup.completeness_tile_size_arcmin
                    / setup.completeness_resolution_arcmin
                )
            ),
        )
        build_completeness_image(
            results=results,
            tile_header=tile_header,
            tile_shape=tile_shape,
            out_path=os.path.join(qc_dir, "completeness.fits"),
            resize_factor=setup.image_statistics_resize_factor,
            weight_path=weight_path,
            grid_shape=(ny_tiles * n_sub, nx_tiles * n_sub),
        )

        # Write completeness summary cards to the tile header BEFORE publishing
        # results_path, so the skip check above only triggers once cards exist
        comp90_values = [r["comp90"] for r in results if np.isfinite(r["comp90"])]
        comp50_values = [r["comp50"] for r in results if np.isfinite(r["comp50"])]

        set_cards(image_path, completeness_cards(results), hdu=0)

        # Save results table atomically last
        save_completeness_results(
            results=results,
            out_path=results_path,
            mag_range=(setup.completeness_mag_lo, setup.completeness_mag_hi),
        )
        # Checkpoints only serve an interrupted run
        remove_checkpoints(setup.folders["temp_completeness_psf"])

        comp90_med, comp90_min, comp90_max = (
            f(comp90_values) if comp90_values else np.nan
            for f in (np.median, np.min, np.max)
        )
        comp50_med, comp50_min, comp50_max = (
            f(comp50_values) if comp50_values else np.nan
            for f in (np.median, np.min, np.max)
        )

        if comp90_values:
            msg90 = (
                f"Completeness 90%: median={comp90_med:.2f} "
                f"min={comp90_min:.2f} max={comp90_max:.2f} mag"
            )
            log.info(f"{msg90} ({len(comp90_values)} sub-tiles)")
            print_message(message=msg90, kind="okblue", end="\n")
        if comp50_values:
            msg50 = (
                f"Completeness 50%: median={comp50_med:.2f} "
                f"min={comp50_min:.2f} max={comp50_max:.2f} mag"
            )
            log.info(f"{msg50} ({len(comp50_values)} sub-tiles)")
            print_message(message=msg50, kind="okblue", end="\n")

        # Machine-readable QC record (greppable across the survey).
        if comp50_values or comp90_values:
            comp50 = comp50_med if comp50_values else float("nan")
            comp90 = comp90_med if comp90_values else float("nan")
            log.info(
                f"qc completeness comp50_med_mag={comp50:.3f} "
                f"comp90_med_mag={comp90:.3f}"
            )
        else:
            log.warning("Completeness: no finite comp50/comp90 values measured")
    else:
        raise PipelineError(
            "Completeness analysis produced no results (no valid sub-tiles); "
            "no QC products written",
            logger=log,
        )

    print_message(
        message=f"\n-> Elapsed time: {time.time() - tstart:.2f}s",
        kind="okblue",
        end="\n",
    )

import logging
import os
from dataclasses import InitVar, asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import yaml
from astropy.io import fits
from joblib import cpu_count
from regions import Regions

from vircampype.miscellaneous.projection import Projection
from vircampype.miscellaneous.sourcemasks import SourceMasks
from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.gaiatools import GAIA_RELEASE
from vircampype.tools.photometry import check_error_floor
from vircampype.tools.systemtools import make_folder, read_yml

log = logging.getLogger(__name__)


@dataclass
class Setup:
    """Pipeline configuration dataclass loaded from a YAML file.

    Holds ~150 parameters controlling paths, processing flags, instrument
    settings, calibration thresholds, and external tool options.  On
    initialisation the output folder tree is created automatically.
    """

    # Pipeline setup
    name: str = None  # Name of the pipeline setup / target field
    path_data: str = None  # Path to directory containing raw FITS files
    pattern_data: str = "*.fits"  # Glob pattern for raw data file selection
    path_pype: str = None  # Root output directory for pipeline products
    path_master_common: str = None  # Path to shared master calibration files
    path_master_object: str | None = None  # Path to object-specific calibrations
    n_jobs: int = -2  # Parallel jobs: 0=all cores, -1=all-1, -2=all-2, >0=exact
    n_jobs_basic: int = 2  # Parallel jobs for basic processing steps
    n_jobs_sex: int = 5  # Parallel jobs for SExtractor runs
    n_jobs_psf: int = 5  # Parallel PSF fits, 1-2 GB each, up to 13 GB in crowded fields
    n_jobs_scamp: int | None = None  # Parallel jobs for SCAMP (None = n_jobs)
    n_jobs_swarp: int | None = None  # Parallel jobs for SWarp (None = n_jobs)
    max_scamp_running: int = 2  # SCAMP processes allowed at once on this machine
    silent: bool = False  # Suppress terminal progress messages
    overwrite: bool = False  # Overwrite existing output files
    qc_plots: bool = True  # Generate quality control plots
    qc_plot_dpi: int = 300  # DPI for rasterized elements in QC plots
    log_level: str = "info"  # Logging verbosity (debug, info, warning, error)
    console_log_level: str | None = (
        None  # Console verbosity (None -> derived from silent)
    )
    # Preserve the 3.x constructor slots without recording unused settings.
    no_color: InitVar[bool | None] = None
    force_terminal: InitVar[bool | None] = None
    file_log: bool = True  # Write the per-run file log (off in containers using stdout)
    log_retention: int | None = (
        None  # Keep at most N pipeline_*.log files (None -> all)
    )
    subprocess_strict: InitVar[bool | None] = None

    # What to process
    build_pawprints: bool = False  # Single-exposure pawprint products (MEFIMAGE + weight per exposure, with their photometry)
    build_stacks: bool = False  # Build stacked images per offset position
    build_tile: bool = True  # Build the final coadded tile
    # PSF photometry of the tile (4.0, in development; needs build_tile). Runs in
    # n_jobs_psf processes. With build_stacks the PSF is made anew from the stacks,
    # without it <tile>.psfmix.fits of an earlier run is used
    build_psf_photometry: bool = False
    classification_n_seeing: int = 32  # Number of SEEING_FWHM grid points
    classification_seeing_step_warn: float = 0.05  # Warn if step exceeds this (arcsec)
    archive: bool = False  # Archive processed data

    # Archiving
    fpack_quantization_factor: int = (
        16  # Fpack quantization factor (lower = less lossy)
    )

    # Optional processing steps
    destripe: bool = True  # Remove horizontal stripe pattern from images
    interpolate_nan: bool = True  # Interpolate over NaN pixels
    interpolate_max_bad_neighbors: int = (
        3  # Max bad neighbors before skipping interpolation
    )
    destripe_bad_row_fraction: float = (
        0.5  # Row is bad if masked pixel fraction exceeds this
    )
    destripe_bad_plane_fraction: float = (
        1 / 3
    )  # Plane is bad if bad-row fraction exceeds this
    vectorized_mmm: bool = (
        True  # Vectorised MMM for destriping rows and background mesh tiles
        # (tools/mmmtools.py); results equal to float32 rounding, 2-3x faster
        # per plane. False uses the original per-slice port.
    )
    interpolate_nan_kernel_sigma: float = (
        1.0  # Gaussian kernel sigma (px) for NaN interpolation
    )

    # Projection
    projection: str | Projection | None = (
        None  # Coadd projection (header file path or Projection)
    )

    # Saturation levels
    set_saturation_levels: str = (
        "default"  # Saturation level preset ('default' or 'sv')
    )
    saturation_override: dict[int, int | float] | None = (
        None  # Per-detector levels (ADU) replacing the preset, e.g. {10: 22000}
    )

    # Astrometry
    warp_gaia: bool = True  # Propagate Gaia proper motions to observation epoch
    external_headers: bool = False  # Use external astrometric headers
    scamp_mode: Literal["fix_focalplane", "loose"] = (
        "loose"  # SCAMP astrometric calibration mode
    )
    gaia_ruwe_max: float | None = 1.4  # Max Gaia RUWE of reference stars; None: no cut
    local_gaia_catalog: str | None = (
        None  # Optional local Gaia DR4 full_tables directory (only GaiaSource/ is
        # read); None fetches online from the ESA DR4 CDN
    )
    scamp_cache_dir: str | None = (
        None  # Cache for SCAMP .ahead files (gaia_dr4/<name>/)
    )
    local_cache_dir: str | None = (
        None  # Base for disposable temp + caches; None -> system temp dir.
        # Safe to delete between runs (re-derived); not guarded on resume.
    )

    # Astrometric position-error floor (self-calibrated)
    # The ASTRMS1/2/CORR columns in the .stats table are an excess-variance floor
    # measured on the coadded tile vs epoch-warped Gaia (build_statistics_tables);
    # where Gaia is too sparse it falls back to the flat SCAMP ASTRMSH header
    # scalar. The flat SCAMP floor over-estimates true position errors ~2-2.5x;
    # this self-measures them (~3-4 mas/axis) instead.
    astrms_self_build_map: bool = (
        True  # Build a smooth spatial floor map (False = scalar per-tile floor)
    )
    astrms_self_match_radius: float = 0.5  # Gaia crossmatch keep radius (arcsec)
    astrms_self_min_snr: int | float = (
        20  # Min SNR_WIN for the bright floor-dominated sample
    )
    astrms_self_max_centroid_sigma: float = (
        2.0  # Max per-source centroid sigma for the floor-dominated sample (mas)
    )
    astrms_self_max_ellipticity: float = (
        0.2  # Max ellipticity for the clean floor sample
    )
    astrms_self_isolation_arcsec: float = (
        5.0  # Min neighbor distance for the isolated floor sample (arcsec)
    )
    astrms_self_min_n_global: int = 30  # Min clean Gaia matches field-wide before measuring (else flat-SCAMP fallback)
    astrms_self_sigma_clip: float = (
        3.0  # Sigma threshold for the clipped-mean floor estimators
    )
    astrms_self_shrink_n: int = 50  # Sample size for shrinking a thin global measurement toward the flat-SCAMP value
    # Spatial floor map (fixed-size cells + edge-preserving 3x3 median). The floor
    # is discontinuous at detector/tile edges (a mosaic is a patchwork of
    # independently SCAMP-solved tiles), so a fixed angular cell (~one detector) +
    # a nonlinear median preserves those steps where a smooth surface blurs them.
    astrms_self_cell_arcmin: float = (
        10.0  # Map cell size (arcmin; ~one VIRCAM detector)
    )
    astrms_self_cell_min_n: int = (
        50  # Min clean stars per cell to measure its floor (else the cell is filled)
    )
    astrms_self_cell_min_neff: int = 50  # Min stars in a 3x3 window to trust a below-global or above-SCAMP cell floor
    astrms_self_max_sources: int = 50_000_000  # Hard cap on per-product source count for the (single-pass, in-memory) self-cal floor; raise on big-RAM machines or chunk

    # Photometry
    phot_reference_catalog: Literal["2MASS"] = "2MASS"  # Photometric reference catalog
    local_2mass_catalog: str | None = (
        None  # Path to local 2MASS FITS catalog (skip download)
    )
    reference_mag_lo: int | float = None  # Bright magnitude cut for reference stars
    reference_mag_hi: int | float = None  # Faint magnitude cut for reference stars
    reference_mag_lo_auto: bool = (
        True  # Brighten the bright cut from the data (never fainter)
    )
    target_zp: float = 25.0  # Target photometric zero point (mag)
    illumination_correction_mode: Literal["variable", "constant"] = (
        "variable"  # Illumination correction mode
    )
    phot_interp_kernel_k: int = (
        10  # Number of nearest neighbors for photometric interpolation
    )
    photometric_error_floor: float = 0.01  # Minimum photometric error (mag)
    # The same for the PSF photometry of the tile; None: the value of the band in
    # tools/psfcatalog.py (PHOT_FLOOR)
    psf_photometric_error_floor: float | None = None
    # Correlated-noise inflation of the published aperture-magnitude errors (public
    # catalog only): MAGERR = sqrt(kappa(D)^2 * MAGERR_APER^2 + floor^2) with
    # kappa(D)^2 = noise_scale^2 * kappa_resamp(D)^2 + beta * pi min(D, dmax)^2 / 4, where
    # kappa_resamp is the SWarp-kernel noise correlation (resampling_kernel,
    # coadd/native pixel scale). False reproduces the uninflated errors exactly.
    # Defaults calibrated on VISIONS H repeats (doc/correlated-noise-magerr.md).
    photometric_error_correlated_noise: bool = True
    photometric_error_noise_scale: float = 1.0  # Per-pixel noise calibration c
    photometric_error_background_beta: float = (
        0.0084  # Coherent-background variance per px^2 (units of pixel variance)
    )
    photometric_error_background_dmax: float | None = (
        8.0  # Aperture diameter (px) beyond which the beta term is held constant
    )
    native_pixel_scale: float = (
        0.337  # Native detector pixel scale (arcsec) entering the resampling ratio
    )
    catalog_download_radius_factor: float = (
        1.1  # Enlargement factor for catalog download radius
    )
    ic_background_mesh_size: int = (
        128  # Background mesh size for illumination correction
    )

    # Master calibration lookup
    master_max_lag_bpm: int | float = 14  # Max time lag (days) for BPM lookup
    master_max_lag_dark: int | float = 14  # Max time lag (days) for dark lookup
    master_max_lag_twilight_flat: int | float = (
        14  # Max time lag (days) for twilight flat lookup
    )
    master_max_lag_sky: int | float = 60  # Max time lag (days) for sky flat lookup
    master_max_lag_gain: int | float = 14  # Max time lag (days) for gain lookup
    master_max_lag_weight: int | float = 14  # Max time lag (days) for weight lookup
    master_max_lag_linearity: int | float = (
        21  # Max time lag (days) for linearity lookup
    )

    # Bad pixel masks
    bpm_max_lag: int | float = 1  # Max time lag (days) between BPM input frames
    bpm_rel_threshold: int | float = 0.04  # Relative threshold for bad pixel detection
    bpm_frac: int | float = 0.2  # Fraction of frames a pixel must be bad to be flagged
    bpm_n_min: int = 3  # Min number of BPM frames per group
    bpm_noise_mask: bool = True  # Also flag noisy pixels from DARK,LINEARITY pairs
    bpm_noise_threshold: int | float = (
        5  # Flag pixels with pair noise > threshold x readout-channel median
    )

    # Darks
    dark_max_lag: int | float = 1  # Max time lag (days) between dark input frames
    dark_mask_min: bool = True  # Mask minimum value outliers in darks
    dark_mask_max: bool = True  # Mask maximum value outliers in darks
    dark_metric: Literal["mean", "median", "clipped_mean", "clipped_median"] = (
        "mean"  # Combination metric for darks
    )
    dark_n_min: int = 3  # Min number of dark frames per group
    dark_nan_plane_threshold: float = (
        0.9  # Discard dark plane if valid pixel fraction below this
    )

    # Gain
    gain_max_lag: int | float = 1  # Max time lag (days) between gain input frames

    # Linearity
    linearity_max_lag: int | float = (
        1  # Max time lag (days) between linearity input frames
    )
    linearity_reference_adu: int | float = (
        10000  # Reference flux level (ADU) for non-linearity characterization
    )
    linearity_fit_fraction: float = (
        0.85  # Fraction of detector saturation level up to which the fit uses data
    )

    # Flats
    flat_type: Literal["sky", "twilight"] = "twilight"  # Type of flat field frames
    flat_max_lag: int | float = 1  # Max time lag (days) between flat input frames
    flat_mask_min: bool = True  # Mask minimum value outliers in flats
    flat_mask_max: bool = True  # Mask maximum value outliers in flats
    flat_rel_lo: int | float = 0.3  # Low relative threshold for flat rejection
    flat_rel_hi: int | float = 1.7  # High relative threshold for flat rejection
    flat_sigma_level: int | float = 3  # Sigma-clipping level for flat combination
    flat_sigma_iter: int = 1  # Number of sigma-clipping iterations for flats
    flat_metric: Literal[
        "weighted", "mean", "median", "clipped_mean", "clipped_median"
    ] = "weighted"  # Combination metric for flats
    flat_n_min: int = 3  # Min number of flat frames per group
    flat_min_flux: int | float = (
        500  # Min flux (ADU) per plane; lower planes are discarded
    )

    # Weights
    weight_mask_abs_min: int | float = 0.3  # Absolute min flat value for weight masking
    weight_mask_abs_max: int | float = 1.7  # Absolute max flat value for weight masking
    weight_mask_rel_min: int | float = 0.5  # Relative min flat value for weight masking
    weight_mask_rel_max: int | float = 1.5  # Relative max flat value for weight masking
    build_individual_weights_maximask: bool = (
        False  # Use MaxiMask for individual weight images
    )
    weight_bg_rms_factor: float = (
        1.5  # Factor above median bg RMS to zero detector weight
    )
    weight_background_mesh_size: int = (
        256  # Background mesh size for weight image RMS estimation
    )

    # Source masks
    mask_2mass_sources: bool = True  # Mask bright 2MASS sources in sky frames
    mask_2mass_sources_bright: int | float = (
        1.0  # Bright magnitude limit for 2MASS source masking
    )
    mask_2mass_sources_faint: int | float = (
        10.0  # Faint magnitude limit for 2MASS source masking
    )
    mask_bright_galaxies: bool = True  # Mask bright galaxies from external catalog
    additional_source_masks: str | SourceMasks | None = (
        None  # Path to additional DS9 region masks
    )
    source_masks_n_min: int = 5  # Min frames required to build source masks
    source_mask_closing: bool = True  # Apply morphological closing to source masks
    source_masks_closing_size: int = 5  # Kernel size for mask morphological closing
    source_masks_closing_iter: int = 2  # Number of morphological closing iterations
    source_masks_destripe: bool = True  # Destripe images before source mask detection
    source_mask_outlier_sigma: int | float = (
        10  # Sigma threshold for extreme outlier masking
    )
    min_valid_pixel_fraction: float = (
        0.2  # Min fraction of finite pixels before raising error
    )
    # Source detection for the masks
    mask_sources_thresh: int | float = (
        3  # Compact-source threshold (sigma, 1 px smoothed)
    )
    mask_extended_thresh: int | float = (
        3  # Extended-emission threshold (sigma, 8x8 bins)
    )
    source_mask_max_fraction: float = (
        0.75  # Above this masked fraction a plane keeps only its compact mask
    )

    # Sky
    sky_n_min: int = 5  # Min number of frames for sky construction
    sky_mix_science: bool = True  # Include science frames in sky building
    sky_window: int | float = 180  # Time window (minutes) for sky frame selection
    sky_mask_min: bool = True  # Mask minimum value outliers in sky frames
    sky_mask_max: bool = True  # Mask maximum value outliers in sky frames
    sky_rel_lo: int | float = 0.3  # Low relative threshold for sky rejection
    sky_rel_hi: int | float = 1.7  # High relative threshold for sky rejection
    sky_sigma_level: int | float = 3  # Sigma-clipping level for sky combination
    sky_sigma_iter: int = 1  # Number of sigma-clipping iterations for sky
    sky_combine_metric: Literal[
        "weighted", "mean", "median", "clipped_mean", "clipped_median"
    ] = "weighted"  # Combination metric for sky frames
    sky_static_sigma: int | float = (
        3  # Sigma threshold for masking in static sky building
    )
    # Background model
    subtract_background: bool = True  # Subtract 2D background model before resampling
    background_mesh_size: int = 64  # Background mesh size for 2D model estimation
    background_mesh_filtersize: int = 3  # Background mesh filter size for smoothing

    # Statistics images
    image_statistics_resize_factor: int | float = (
        0.25  # Statistics images: 1 / block size, a power of two (statistics_grid)
    )
    statistics_coadd: Literal["numpy", "swarp"] = (
        "numpy"  # Tile statistics coadd: numpy (same output as SWarp, fast) or SWarp
    )
    statistics_coadd_mem_max: int = (
        2048  # RAM budget (MB) of the numpy statistics coadd
    )

    # Sextractor
    sex_back_size: int = 64  # SExtractor background mesh size
    sex_back_filtersize: int = 3  # SExtractor background filter size
    sex_fwhm_detect_thresh: int | float = (
        50  # Detection threshold (sigma) for FWHM preset
    )
    sex_winpos_cap: bool = (
        False  # Cap WIN windows at the local stellar size (SExtractor WINPOS_SIGMAP)
    )
    sex_detection_image_path: str | None = (
        None  # Path to external SExtractor detection image
    )

    # Swarp
    resampling_kernel: Literal[
        "nearest", "bilinear", "lanczos2", "lanczos3", "lanczos4"
    ] = "lanczos3"  # SWarp resampling interpolation kernel
    coadd_pixel_scale: float = (
        1 / 3
    )  # Default pixel scale (arcsec) for auto-built coadd headers
    swarp_mem_max: int = 12288  # Max usable RAM for SWarp (MB)
    swarp_combine_bufsize: int = 12288  # RAM for SWarp co-addition buffer (MB)
    swarp_vmem_max: int = 524288  # Max virtual memory (disk swap) for SWarp (MB)
    swarp_post_sleep: int = 5  # Seconds to wait after SWarp for filesystem sync
    n_offset_positions: int = 6  # Expected number of offset positions for stacks

    # Completeness
    build_completeness: bool = False  # Enable tile completeness analysis
    completeness_tile_size_arcmin: float = 20.0  # Sub-tile size for completeness
    completeness_resolution_arcmin: float = 10.0  # Spatial resolution for results
    completeness_iterations: int = 25  # Number of injection iterations per sub-tile
    completeness_mag_lo: float = 15.0  # Bright end of magnitude range
    completeness_mag_hi: float = 23.5  # Faint end of magnitude range
    completeness_mag_bin: float = 0.25  # Magnitude bin width
    completeness_star_density: float = 3.0  # Artificial stars per arcmin² per iteration
    completeness_match_radius: float = 1.0  # Match radius in arcsec

    # Binary names
    bin_sex: str = "sex"  # SExtractor binary name
    bin_scamp: str = "scamp"  # SCAMP binary name
    bin_swarp: str = "swarp"  # SWarp binary name
    bin_psfex: str = "psfex"  # PSFEx binary name
    bin_skymaker: str = "sky"  # SkyMaker binary name
    bin_stilts: str = "stilts"  # STILTS binary name

    # Notifications
    pushover_user_key: str | None = None  # Pushover user key
    pushover_api_token: str | None = None  # Pushover API token

    # Miscellaneous
    survey_name: str = "VISIONS"  # Survey name: SURVEY column of the source list and the setup record (not a product header card)
    reference: str = "2023A&A...673A..59M"  # REFERENC: VISIONS II, pipeline paper
    fix_vircam_headers: bool = True  # Apply VIRCAM-specific header corrections

    # Folders
    folders: dict[str, str] | None = None  # Pipeline folder tree (auto-generated)

    def __post_init__(self, no_color, force_terminal, subprocess_strict):
        # Direct Setup(...) callers bypass the YAML/dict loader.
        for key, value in (
            ("no_color", no_color),
            ("force_terminal", force_terminal),
            ("subprocess_strict", subprocess_strict),
        ):
            if value is not None:
                log.warning(
                    f"Deprecated setup parameter ignored: {self._deprecated_keys[key]}"
                )

        # Simple setup check
        if (
            not isinstance(self.name, str)
            or not self.name
            or self.name != self.name.strip()
            or "/" in self.name
            or "\\" in self.name
            or self.name in (".", "..")
        ):
            raise PipelineValueError(
                f"Pipeline setup needs a valid single-component name (got {self.name!r})"
            )
        if self.path_data is None or not os.path.exists(self.path_data):
            raise PipelineValueError("Please provide valid path to data")
        if self.path_pype is None:
            raise PipelineValueError("Please provide valid path for pipeline output")
        if not self.path_pype.endswith("/"):
            self.path_pype += "/"
        if self.path_master_common is None:
            raise PipelineValueError(
                "Please provide path_master_common in the pipeline setup"
            )
        # Ensure trailing slashes on master paths
        if not self.path_master_common.endswith("/"):
            self.path_master_common += "/"
        if self.path_master_object is not None and not self.path_master_object.endswith(
            "/"
        ):
            self.path_master_object += "/"
        physical_cores = cpu_count(only_physical_cores=True)
        if self.n_jobs == 0:
            self.n_jobs = physical_cores
        elif self.n_jobs < 0:
            self.n_jobs = max(1, physical_cores + self.n_jobs)
        elif self.n_jobs > physical_cores:
            self.n_jobs = physical_cores
        for attr in (
            "n_jobs_basic",
            "n_jobs_sex",
            "n_jobs_psf",
            "n_jobs_scamp",
            "n_jobs_swarp",
        ):
            val = getattr(self, attr)
            if val is None and attr != "n_jobs_psf":  # its number limits the memory
                setattr(self, attr, self.n_jobs)
            else:
                if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                    raise PipelineValueError(
                        f"{attr} must be a positive integer (got {val!r})"
                    )
                setattr(self, attr, min(val, self.n_jobs))
        if (
            not isinstance(self.max_scamp_running, int)
            or isinstance(self.max_scamp_running, bool)
            or self.max_scamp_running < 1
        ):
            raise PipelineValueError(
                "max_scamp_running must be a positive integer "
                f"(got {self.max_scamp_running!r})"
            )

        check_error_floor(self.photometric_error_floor)
        if self.psf_photometric_error_floor is not None:
            check_error_floor(
                self.psf_photometric_error_floor, "psf_photometric_error_floor"
            )

        # PSF photometry fits the tile
        if self.build_psf_photometry and not self.build_tile:
            raise PipelineValueError("build_psf_photometry needs build_tile")

        # Validate saturation overrides (detector number 1-16 -> positive ADU)
        if self.saturation_override is not None:
            for det, level in self.saturation_override.items():
                if not (isinstance(det, int) and 1 <= det <= 16):
                    raise PipelineValueError(
                        f"saturation_override: invalid detector {det!r} (1-16)"
                    )
                if not (isinstance(level, (int, float)) and level > 0):
                    raise PipelineValueError(
                        f"saturation_override: invalid level {level!r} for detector {det}"
                    )

        # Validate local catalog paths
        if self.local_gaia_catalog is not None:
            if not os.path.isdir(
                os.path.join(self.local_gaia_catalog, "GaiaSource", "data")
            ):
                raise PipelineValueError(
                    f"local_gaia_catalog must be the Gaia {GAIA_RELEASE} full_tables "
                    f"directory with GaiaSource/data: '{self.local_gaia_catalog}'"
                )
        if self.local_2mass_catalog is not None:
            if not os.path.isfile(self.local_2mass_catalog):
                raise PipelineValueError(
                    f"Local 2MASS catalog not found: '{self.local_2mass_catalog}'"
                )

        # Set up SCAMP cache directory, one namespace per Gaia release
        if self.scamp_cache_dir is not None:
            self.scamp_cache_dir = os.path.join(
                self.scamp_cache_dir, f"gaia_{GAIA_RELEASE.lower()}", self.name, ""
            )
            os.makedirs(self.scamp_cache_dir, exist_ok=True)

        # Set up local cache directory for intermediate/temporary files
        if self.local_cache_dir is not None:
            self.local_cache_dir = os.path.join(self.local_cache_dir, self.name, "")
            os.makedirs(self.local_cache_dir, exist_ok=True)

        # Set keywords
        self.keywords = HeaderKeywords()

        # Folders
        if self.folders is None:
            self.folders = {}
        self.__add_folder_tree()
        self.__create_folder_tree()

        # Specific file paths
        self.path_coadd = f"{self.folders['tile']}{self.name}.fits"
        self.path_coadd_header = self.path_coadd.replace(".fits", ".ahead")
        self.path_coadd_weight = self.path_coadd.replace(".fits", ".weight.fits")
        # Pixels that SWarp rejected in the coadd of the tile, by input exposure and
        # detector: a run file, it is deleted together with the resampled exposures
        self.path_coadd_cliplog = f"{self.folders['resampled']}{self.name}.clip.log"
        # Detection background of the tile (durable) and the temporary detection
        # image and RMS map of its dual-image SExtractor runs (tools/detection.py)
        self.path_coadd_background = self.path_coadd.replace(
            ".fits", ".background.fits"
        )
        _det_base = f"{self.local_cache_dir or self.folders['temp']}{self.name}"
        self.path_coadd_det = f"{_det_base}.det.fits"
        self.path_coadd_det_rms = f"{_det_base}.det.rms.fits"
        self.path_coadd_expmap = self.path_coadd.replace(".fits", ".expmap.fits")
        self.path_coadd_sources = self.path_coadd.replace(".fits", ".sources.fits")
        # PSF photometry: the PSF of the tile with all that is needed of the stacks, the
        # catalog and the data of its QC plots (all durable), temporary model and sky image
        self.path_coadd_psfmix = self.path_coadd.replace(".fits", ".psfmix.fits")
        self.path_coadd_psf_sources = self.path_coadd.replace(
            ".fits", ".psf.sources.fits"
        )
        self.path_coadd_psf_qc = self.path_coadd.replace(".fits", ".psf.qc.fits")
        self.path_coadd_psf_images = f"{_det_base}.psf.images.fits"

        # Other
        self.__set_projection()
        self.__set_additional_source_masks()
        self.__check_flat_type()

    # Fixed properties that users can't change
    @property
    def set_airmass(self) -> bool:
        """Whether to compute and store airmass in output headers."""
        return True

    @property
    def fpa_layout(self) -> list[int]:
        """VIRCAM focal-plane array layout as [rows, columns]."""
        return [4, 4]

    # Mutable defaults that can be changed
    @property
    def __default_saturation_levels(self) -> list[float]:
        """Saturation levels for each detector."""
        return [
            33000.0,
            32000.0,
            33000.0,
            32000.0,
            24000.0,
            24000.0,
            35000.0,
            33000.0,
            35000.0,
            35000.0,
            37000.0,
            34000.0,
            33000.0,
            35000.0,
            34000.0,
            34000.0,
        ]

    @property
    def __sv_saturation_levels(self) -> list[float]:
        """Saturation levels for each detector."""
        return [
            30000.0,
            32000.0,
            33000.0,
            32000.0,
            24000.0,
            30000.0,
            32000.0,
            33000.0,
            35000.0,
            32000.0,
            35000.0,
            32000.0,
            33000.0,
            34000.0,
            33000.0,
            35000.0,
        ]

    @property
    def saturation_levels(self) -> list[int | float]:
        """Returns the saturation level for each detector (preset + overrides)."""
        if self.set_saturation_levels == "default":
            levels = list(self.__default_saturation_levels)
        elif self.set_saturation_levels == "sv":
            levels = list(self.__sv_saturation_levels)
        else:
            raise PipelineValueError(
                "Saturation levels not set correctly. Only 'default' or 'sv' allowed."
            )
        for det, level in (self.saturation_override or {}).items():
            levels[det - 1] = float(level)
        return levels

    @property
    def image_statistics_combine_type(self) -> dict:
        """SWarp combination types for each statistics image mode."""
        return {
            "nimg": "SUM",
            "exptime": "SUM",
            "mjd.int": "WEIGHTED",
            "mjd.frac": "WEIGHTED",
        }

    @property
    def apertures(self) -> list[float]:
        """Fixed aperture diameters (pixels) for photometric extraction."""
        return [
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            12.0,
            14.0,
            16.0,
            18.0,
            21.0,
            24.0,
            27.0,
            30.0,
        ]

    def __check_flat_type(self):
        if not isinstance(self.flat_type, str):
            raise PipelineValueError("Flat type must be either 'sky' or 'twilight'")
        normalized = self.flat_type.strip().lower()
        if normalized not in ("sky", "twilight"):
            raise PipelineValueError("Flat type must be either 'sky' or 'twilight'")
        self.flat_type = normalized

    def __set_projection(self):
        # If the attribute is already a Projection instance, do nothing
        if isinstance(self.projection, Projection):
            return
        # If it's None, also do nothing
        if self.projection is None:
            return
        # If specified as a string, assume it is a header text file path
        elif isinstance(self.projection, (str, Path)):
            # Convert to Path object
            if isinstance(self.projection, str):
                path_projection = Path(self.projection)
            else:
                path_projection = self.projection

            # Get filename
            name_projection = path_projection.name

            # Check if file exists
            if not path_projection.exists():
                raise PipelineValueError(
                    f"Projection header file '{self.projection}' not found"
                )

            # Load header from text file
            hdr = fits.Header.fromtextfile(path_projection)

            # Try to get name from header, otherwise set to empty string
            try:
                name = hdr["NAME"]
            except KeyError:
                name = name_projection

            # Set projection
            self.projection = Projection(header=hdr, name=name)

        else:
            raise PipelineValueError(
                "Projection must be provided as string or Projection instance"
            )

    def __set_additional_source_masks(self):
        # If given as a dict manually, do nothing
        if isinstance(self.additional_source_masks, dict):
            return

        # If given as a source mask instance also do nothing
        if isinstance(self.additional_source_masks, SourceMasks):
            return

        # If None, do nothing
        if self.additional_source_masks is None:
            return

        # If specified as string, try to load supported predefined masks
        if isinstance(self.additional_source_masks, (str, Path)):
            # Convert to Path object
            if isinstance(self.additional_source_masks, str):
                path_masks = Path(self.additional_source_masks)
            else:
                path_masks = self.additional_source_masks

            # Check if file exists
            if not path_masks.exists():
                raise PipelineValueError(f"Source mask file '{path_masks}' not found")

            # Get filename
            name_masks = path_masks.name

            # Read and set masks
            regions = Regions.read(path_masks, format="ds9")
            self.additional_source_masks = SourceMasks(regions=regions, name=name_masks)

        # Otherwise raise error
        else:
            raise ValueError("Provide valid source masks")

    @classmethod
    def load_pipeline_setup(cls, setup, **kwargs):
        """
        Load a setup instance.

        Parameters
        ----------
        setup : str, dict, Setup
            Either a string pointing to the location of a pipeline YML,
            or a dict, or a Setup instance.

        Returns
        -------
        Setup
            Setup instance.

        """

        # If given as string, load YML (kwargs override YAML values)
        if isinstance(setup, str):
            params = {**read_yml(path_yml=setup), **kwargs}
            cls._reject_obsolete_keys(params)
            cls._drop_deprecated_keys(params)
            return cls(**params)

        # If given as Setup instance, just return it again
        if isinstance(setup, cls):
            return setup

        elif isinstance(setup, dict):
            params = {**setup, **kwargs}
            cls._reject_obsolete_keys(params)
            cls._drop_deprecated_keys(params)
            return cls(**params)

        # If something else was provided
        else:
            raise ValueError("Please provide a pipeline setup")

    # Setup keys that were removed; loading a config that still sets one of
    # these fails loud (with guidance) instead of an opaque dataclass TypeError.
    _obsolete_keys: ClassVar[dict[str, str]] = {
        "path_scratch": (
            "'path_scratch' was removed: the pipeline no longer routes durable "
            "intermediates to a separate scratch disk. Drop it from your setup; "
            "use 'local_cache_dir' to keep disposable temp/caches off network "
            "storage."
        ),
        "astrms_self_kernel_sigma_arcmin": (
            "'astrms_self_kernel_sigma_arcmin' was removed: the astrometric floor "
            "map no longer smooths with a Gaussian kernel. Drop it; the map now "
            "uses fixed-size cells ('astrms_self_cell_arcmin') + a 3x3 median."
        ),
        "astrms_self_min_n_cell": (
            "'astrms_self_min_n_cell' was removed: the astrometric floor map no "
            "longer uses per-source kernel neighbours. Drop it; the per-cell "
            "minimum is now 'astrms_self_cell_min_n'."
        ),
    }

    # Setup keys that are still accepted but ignored (with a warning)
    _deprecated_keys: ClassVar[dict[str, str]] = {
        "no_color": (
            "'no_color' was removed: the console never used this setting. Drop it."
        ),
        "force_terminal": (
            "'force_terminal' was removed: terminal detection is automatic. Drop it."
        ),
        "subprocess_strict": (
            "'subprocess_strict' was removed: it never controlled external tool "
            "error handling. Drop it."
        ),
        "build_phase3": (
            "'build_phase3' was removed: every product the standard recipes write "
            "is Phase 3 compliant since v3.0. Drop it."
        ),
        "compress_phase3": (
            "'compress_phase3' was removed: delivered products are never "
            "compressed. Drop it."
        ),
        "build_tile_only": (
            "'build_tile_only' was removed: every tile gets the full product chain "
            "(photometry, QC, statistics, classification, source list). Drop it."
        ),
        "build_public_catalog": (
            "'build_public_catalog' was removed: the source list "
            "<name>.sources.fits is built for every tile. Drop it."
        ),
        "source_classification": (
            "'source_classification' was removed: star/galaxy classification always "
            "runs for the tile (requires the multi-seeing SExtractor fork). Drop it."
        ),
        "calibrate_pawprints": (
            "'calibrate_pawprints' was removed: the pawprint photometry runs as part "
            "of the single-exposure pawprint products (build_pawprints). Drop it."
        ),
        "source_mask_method": (
            "'source_mask_method' was removed: NoiseChisel (Gnuastro) was "
            "replaced by the internal source mask in v3.0. Drop it."
        ),
        "noisechisel_qthresh": (
            "'noisechisel_qthresh' was removed: NoiseChisel (Gnuastro) was "
            "replaced by the internal source mask in v3.0. Drop it."
        ),
        "noisechisel_erode": (
            "'noisechisel_erode' was removed: NoiseChisel (Gnuastro) was "
            "replaced by the internal source mask in v3.0. Drop it."
        ),
        "noisechisel_detgrowquant": (
            "'noisechisel_detgrowquant' was removed: NoiseChisel (Gnuastro) was "
            "replaced by the internal source mask in v3.0. Drop it."
        ),
        "noisechisel_tilesize": (
            "'noisechisel_tilesize' was removed: NoiseChisel (Gnuastro) was "
            "replaced by the internal source mask in v3.0. Drop it."
        ),
        "noisechisel_meanmedqdiff": (
            "'noisechisel_meanmedqdiff' was removed: NoiseChisel (Gnuastro) was "
            "replaced by the internal source mask in v3.0. Drop it."
        ),
        "bin_noisechisel": (
            "'bin_noisechisel' was removed: NoiseChisel (Gnuastro) was "
            "replaced by the internal source mask in v3.0. Drop it."
        ),
        "mask_sources_min_area": (
            "'mask_sources_min_area' was removed: the v3.0 source mask has no such "
            "option (fixed at 5 px). Drop it."
        ),
        "mask_sources_max_area": (
            "'mask_sources_max_area' was removed: the v3.0 source mask has no such "
            "option (no upper limit). Drop it."
        ),
        "mask_bright_sources": (
            "'mask_bright_sources' was removed: the v3.0 source mask has no such "
            "option (bright sources always get a halo disk). Drop it."
        ),
        "mask_sources_dilate": (
            "'mask_sources_dilate' was removed: the v3.0 source mask has no such "
            "option (compact sources always grow by 2 px). Drop it."
        ),
        "mmm_max_pixels": (
            "'mmm_max_pixels' was removed: the background statistics of the tile "
            "always use all pixels, in 256 px meshes. Drop it."
        ),
    }

    @classmethod
    def _drop_deprecated_keys(cls, params: dict) -> None:
        for key, hint in cls._deprecated_keys.items():
            if key not in params:
                continue
            if key == "build_phase3" and params[key]:
                raise PipelineValueError(
                    "'build_phase3: true' is not supported: the separate Phase 3 "
                    "path was removed in v3.0; the standard products are compliant"
                )
            log.warning(f"Deprecated setup parameter ignored: {hint}")
            del params[key]

    @classmethod
    def _reject_obsolete_keys(cls, params: dict) -> None:
        """Raise a clear error if a loaded setup still sets a removed key."""
        for key, hint in cls._obsolete_keys.items():
            if key in params:
                raise PipelineValueError(f"Obsolete setup parameter {hint}")

    def __add_folder_tree(self):
        """Adds pipeline folder tree to setup."""
        self.folders["pype"] = self.path_pype
        self.folders["raw"] = self.path_data
        self.folders["object"] = f"{self.path_pype}{self.name}/"
        self.folders["master_common"] = self.path_master_common
        self.folders["master_object"] = (
            self.path_master_object or f"{self.folders['object']}calibration/"
        )
        self.folders["temp"] = f"{self.folders['object']}temp/"
        self.folders["processed_basic"] = f"{self.folders['object']}processing/basic/"
        self.folders["processed_final"] = f"{self.folders['object']}processing/final/"
        self.folders["resampled"] = f"{self.folders['object']}processing/resampled/"
        self.folders["illumcorr"] = f"{self.folders['object']}processing/illumcorr/"
        self.folders["qc"] = f"{self.folders['object']}qc/"
        self.folders["qc_bpm"] = f"{self.folders['qc']}bpm/"
        self.folders["qc_dark"] = f"{self.folders['qc']}dark/"
        self.folders["qc_gain"] = f"{self.folders['qc']}gain/"
        self.folders["qc_linearity"] = f"{self.folders['qc']}linearity/"
        self.folders["qc_flat"] = f"{self.folders['qc']}flat/"
        self.folders["qc_sky"] = f"{self.folders['qc']}sky/"
        self.folders["qc_astrometry"] = f"{self.folders['qc']}astrometry/"
        self.folders["qc_photometry"] = f"{self.folders['qc']}photometry/"
        self.folders["qc_illumcorr"] = f"{self.folders['qc']}illumcorr/"
        self.folders["qc_completeness"] = f"{self.folders['qc']}completeness/"
        self.folders["qc_psf"] = f"{self.folders['qc']}psf/"
        # Transient completeness sub-tiles are disposable temp: local cache base
        # if configured, else path_pype/temp. Both bases carry a trailing slash.
        _completeness_temp = self.local_cache_dir or self.folders["temp"]
        self.folders["temp_completeness_tiles"] = (
            f"{_completeness_temp}completeness/tiles/"
        )
        self.folders["temp_completeness_psf"] = f"{_completeness_temp}completeness/psf/"
        self.folders["statistics"] = f"{self.folders['object']}processing/statistics/"
        self.folders["psf"] = f"{self.folders['object']}processing/psf/"
        self.folders["stacks"] = f"{self.folders['object']}products/stacks/"
        self.folders["pawprints"] = f"{self.folders['object']}products/pawprints/"
        self.folders["tile"] = f"{self.folders['object']}products/tile/"

    def __create_folder_tree(self):
        """Creates the folder tree for the pipeline"""

        # Common paths
        folders_common = [
            self.folders["pype"],
            self.folders["master_common"],
            self.folders["temp"],
        ]

        # calibration-specific paths
        folders_cal = [
            self.folders["qc_bpm"],
            self.folders["qc_dark"],
            self.folders["qc_gain"],
            self.folders["qc_linearity"],
            self.folders["qc_flat"],
        ]

        # Object-specific paths
        folders_object = [
            self.folders["master_object"],
            self.folders["illumcorr"],
            self.folders["qc"],
            self.folders["qc_sky"],
            self.folders["processed_basic"],
            self.folders["processed_final"],
            self.folders["qc_astrometry"],
            self.folders["resampled"],
            self.folders["statistics"],
            self.folders["tile"],
            self.folders["qc_photometry"],
            self.folders["qc_illumcorr"],
            self.folders["qc_completeness"],
            self.folders["qc_psf"],
            self.folders["temp_completeness_tiles"],
            self.folders["temp_completeness_psf"],
        ]

        # Create folder for stacks if set
        if self.build_stacks:
            folders_object += [self.folders["stacks"]]
            if self.build_psf_photometry:
                folders_object += [self.folders["psf"]]
        if self.build_pawprints:
            folders_object += [self.folders["pawprints"]]

        # Generate common paths
        for path in folders_common:
            make_folder(path)

        # Create common calibration path only if we run a calibration unit
        if "calibration" in self.name.lower():
            for path in folders_cal:
                make_folder(path=path)

        # Otherwise make object paths
        else:
            for path in folders_object:
                make_folder(path=path)

    @property
    def to_dict(self) -> dict[str, Any]:
        """Return a serialisable dictionary of the setup parameters."""
        # Get complete dict
        dd = asdict(self)

        # Replace projection and source masks with their names
        if isinstance(dd["projection"], Projection):
            dd["projection"] = dd["projection"].name
        if isinstance(dd["additional_source_masks"], SourceMasks):
            dd["additional_source_masks"] = dd["additional_source_masks"].name

        # Keep input-data provenance paths as their BASENAME: headers record
        # which reference catalog / projection / detection image was used,
        # without leaking the machine-local directory layout.
        for key in (
            "local_gaia_catalog",
            "local_2mass_catalog",
            "projection",
            "sex_detection_image_path",
        ):
            val = dd.get(key)
            if isinstance(val, str) and os.path.isabs(val):
                dd[key] = os.path.basename(val.rstrip("/"))

        # Drop machine-local *location* roots entirely (output/scratch/cache/
        # master dirs are worker-box specific and carry no provenance value).
        # Credentials are dropped too: they are never written to headers or files.
        for key in (
            "pushover_user_key",
            "pushover_api_token",
            "path_data",
            "path_pype",
            "local_cache_dir",
            "scamp_cache_dir",
            "path_master_common",
            "path_master_object",
            "folders",
        ):
            del dd[key]

        # Backstop: drop any remaining absolute-path value, so a path-location
        # field added later cannot silently start leaking into headers.
        # Provenance paths above are basenamed first, so they survive this filter.
        dd = {
            key: val
            for key, val in dd.items()
            if not (isinstance(val, str) and os.path.isabs(val))
        }

        # Return
        return dd

    @property
    def record(self) -> str:
        """The setup record of a run (YAML of ``to_dict``, no machine-local paths)."""
        return yaml.safe_dump(self.to_dict, sort_keys=False)

    def write_sidecar(self) -> str:
        """Write the setup record of a run (replaces the former PYPE SETUP header cards)."""
        path = f"{self.folders['qc']}{self.name}.setup.yml"
        with open(path, "w") as stream:
            stream.write(self.record)
        return path

    def add_setup_to_header(self, header: fits.Header) -> None:
        """
        Adds setup information to a FITS header.

        Parameters
        ----------
        header : fits.Header
            The FITS header to which the setup information will be added.
        """
        for key, val in self.to_dict.items():
            if isinstance(val, tuple):
                val = str(val)
            elif isinstance(val, dict):
                val = ",".join(f"{k}:{v:g}" for k, v in val.items())
            elif isinstance(val, Projection):
                val = val.name
            elif isinstance(val, SourceMasks):
                val = val.name

            # Iteratively clip the value if it is too long
            key_upper = key.upper()
            if isinstance(val, str):
                while len(val) > 0:
                    try:
                        header.set(
                            keyword=f"HIERARCH PYPE SETUP {key_upper}",
                            value=val,
                            comment="",
                        )
                        # Loop over cards and verify
                        for card in header.cards:
                            card.verify("silentfix")
                        break
                    except ValueError as e:
                        if "too long" in str(e):
                            val = val[1:]
                        else:
                            raise
                else:
                    raise ValueError(
                        f"Value for key '{key_upper}' is too long and cannot be shortened further."
                    )
            else:
                header.set(
                    keyword=f"HIERARCH PYPE SETUP {key_upper}", value=val, comment=""
                )


class HeaderKeywords:
    """Mapping of logical header field names to ESO/VIRCAM FITS keywords."""

    def __init__(
        self,
        obj="OBJECT",
        filter_name="HIERARCH ESO INS FILT1 NAME",
        dpr_type="HIERARCH ESO DPR TYPE",
        dpr_category="HIERARCH ESO DPR CATG",
        dit="HIERARCH ESO DET DIT",
        ndit="HIERARCH ESO DET NDIT",
        date_mjd="MJD-OBS",
        date_ut="DATE-OBS",
        gain="GAIN",
        rdnoise="RDNOISE",
        saturate="SATURATE",
        airmass="AIRMASS",
    ):
        self.object = obj
        self.filter_name = filter_name
        self.type = dpr_type
        self.category = dpr_category
        self.dit = dit
        self.ndit = ndit
        self.date_mjd = date_mjd
        self.date_ut = date_ut
        self.gain = gain
        self.rdnoise = rdnoise
        self.saturate = saturate
        self.airmass = airmass

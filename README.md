<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/icon/vircampype-icon-dark.png">
    <img src="assets/icon/vircampype-icon-light.png" alt="vircampype icon" width="160">
  </picture>
</p>

<h1 align="center">vircampype</h1>

`vircampype` is a Python data reduction pipeline for infrared imaging data obtained with the [VIRCAM](https://www.eso.org/sci/facilities/paranal/instruments/vircam.html) instrument on ESO's VISTA telescope. It was originally developed for the [VISIONS public survey](http://visions.univie.ac.at) and covers the full reduction chain from raw calibration frames through science-ready co-added images and photometric source catalogs.

An overview of the survey is given in [Meingast et al. 2023a](https://arxiv.org/abs/2303.08831). The algorithms and data processing steps implemented in this pipeline are described in [Meingast et al. 2023b](https://arxiv.org/abs/2303.08840).

---

## Features

- **Calibration pipeline**: bad pixel masks, per-channel linearity correction, dark subtraction, flat-fielding, gain tables
- **Science pipeline**: sky subtraction, source masking (stars, halos and extended emission), destriping, background subtraction, NaN interpolation
- **Astrometry**: SCAMP-based astrometric calibration against Gaia DR4, with proper motion propagation and optional header caching
- **Photometry**: 2MASS-based photometric calibration with an illumination correction that takes its spatial shape from `MAG_AUTO` and its level from aperture-corrected magnitudes
- **Local reference catalogs**: optional local Gaia DR4 and 2MASS catalogs to avoid online queries
- **Coaddition**: SWarp-based resampling, stacking, and tile construction; optional single-exposure pawprint products
- **Catalog building**: source catalogs and a Phase 3 source list (`<product>.sources.fits`, one table per detector for stacks and pawprints) for every tile, stack and pawprint product, with full RA/Dec position-error covariance (including the SCAMP cross-axis correlation)
- **Tile source detection**: SExtractor dual-image mode. Sources are detected on the tile minus the pipeline's own background model, which follows extended emission and masks compact sources (with a mask radius that grows with brightness), together with a matching noise map. All measurements are made on the original tile. The model is kept as `<tile>.background.fits`
- **Completeness testing**: artificial star injection/recovery via SkyMaker and PSFEx to measure detection completeness as a function of magnitude, with the same detection and the stored tile background
- **QC plots**: astrometric and photometric quality control diagnostic plots, including the residuals of every tile and stack source list against Gaia (a SCAMP-style residual scatter and the residuals as a function of pixel position)
- **Parallel processing**: parallel execution via joblib (threads or processes depending on the operation)
- **Checkpoint system**: interrupted runs resume from the last completed step
- **Cluster batch processing**: run many configs on several machines via SSH + Docker using a shared NAS (`vircampype-cluster`) (see [`cluster/README.md`](cluster/README.md))

---

## Requirements

### Python
Python 3.13 or later is required. Python dependencies are declared in `pyproject.toml` and include numpy, scipy, astropy, astropy-healpix, pyarrow, scikit-learn, scikit-image, matplotlib, astroquery, pyyaml, joblib, regions, rich, and pillow.

### External tools
The following tools must be installed and available in `PATH`:

| Tool | Purpose |
|---|---|
| [SExtractor](https://github.com/smeingast/sextractor/tree/feature/multi-seeing-class-star) | Source extraction (requires the vircampype fork: multi-seeing CLASS_STAR, `WINPOS_SIGMAP` window cap) |
| [SCAMP](https://github.com/astromatic/scamp) | Astrometric calibration |
| [SWarp](https://github.com/astromatic/swarp) | Image resampling and coaddition |
| [PSFEx](https://github.com/astromatic/psfex) | PSF modelling (completeness testing, PSF photometry of the tile) |
| [SkyMaker](https://github.com/astromatic/skymaker) | Artificial image generation (completeness testing) |

**Important:** This pipeline requires a [modified SExtractor build](https://github.com/smeingast/sextractor/tree/feature/multi-seeing-class-star) that supports multi-seeing CLASS_STAR output. The upstream astromatic SExtractor will **not** work (classification runs for every source list). The pipeline verifies this at every start and will raise an error if the installed binary lacks multi-seeing support. The same fork (commit `92c4243`, pinned in the Dockerfile) adds the `WINPOS_SIGMAP` parameter used by `sex_winpos_cap` (with that option on, the pipeline checks for it at startup as well) and fixes the missing factor 2 in the pixel-to-world transform of second moments (upstream PR astromatic/sextractor#101), which biased AWIN/BWIN/THETAWIN_WORLD and thus ELLIPTICITY on rotated tiles. The Docker image includes the correct build, and SCAMP, SWarp, PSFEx and SkyMaker are pinned to commits there as well. Products record the version (`SEXVERS`, `SCAMPVER`, `SWARPVER`, `PSFEXVER`) and the sha256 of each tool binary (`SEXSHA`, `SCAMPSHA`, `SWARPSHA`, `PSFEXSHA`).

### Gaia DR4
Science runs fetch Gaia DR4 `GaiaSource` directly over HTTPS from the [ESA bulk archive](https://cdn.gea.esac.esa.int/Gaia/gdr4/) using HTTP byte-range requests. The loader reads the table inventories, the Parquet metadata of candidate HEALPix regions, and the 20 required columns from row groups whose bounds can overlap the field. No API key, account, or local catalog download is needed, and the Docker image works out of the box with network access.

If you prefer offline runs and already have a local copy of the ESA DR4 bulk tables, set `local_gaia_catalog` to the directory that holds `GaiaSource/` (`data/region=<id>/sector_*/*.parquet`, `_MD5SUM.txt`, and `_data_file_sizes.txt`; the other DR4 tables are not needed). Both the online and local paths verify that the HEALPix regions tile the sky, compare filenames across `_MD5SUM.txt` and `_data_file_sizes.txt`, and verify file sizes against `_data_file_sizes.txt` for the selected regions (MD5 digests are not recomputed).

---

## Installation

### From source
```bash
git clone https://github.com/smeingast/vircampype.git
cd vircampype
pip install -e .          # development install (includes all dependencies)
# or
pip install .             # regular install
```

### Docker
A pre-built Docker image is available on [Docker Hub](https://hub.docker.com/r/smeingast/vircampype) and includes all external tools (SExtractor, SCAMP, SWarp, GNU Astro). This is the recommended way to run the pipeline without manually installing dependencies.

```bash
docker pull smeingast/vircampype
```

To build the image locally:
```bash
docker build -t vircampype .
```

---

## Quick Start

### 1. Sort raw files
Before running the pipeline, raw FITS files need to be sorted into calibration and science sub-folders:

```bash
python vircampype/pipeline/worker.py --sort /path/to/raw/files/*.fits
```

### 2. Create a setup file
The pipeline is configured via a YAML file. A minimal science setup looks like this:

```yaml
name: my_field
path_data: /path/to/sorted/science/data
path_pype: /path/to/pipeline/output
path_master_common: /path/to/pipeline/output/master/

n_jobs: -2
overwrite: false
qc_plots: true

build_tile: true
build_stacks: false
```

A separate setup file is needed for calibration data (the pipeline detects calibration runs when `name` contains `calibration`):

```yaml
name: calibration_2024
path_data: /path/to/sorted/calibration/data
path_pype: /path/to/pipeline/output
path_master_common: /path/to/pipeline/output/master/
```

### 3. Run the pipeline
```bash
# Run calibration
python vircampype/pipeline/worker.py --setup /path/to/calibration_setup.yml

# Run science reduction
python vircampype/pipeline/worker.py --setup /path/to/science_setup.yml

# Reset progress (re-run from the start)
python vircampype/pipeline/worker.py --reset progress --setup /path/to/setup.yml

# Clear cached header databases for this setup
python vircampype/pipeline/worker.py --reset cache --setup /path/to/setup.yml

# Remove all generated output folders
python vircampype/pipeline/worker.py --reset all --setup /path/to/setup.yml

# Validate setup paths without processing
python vircampype/pipeline/worker.py --dry-run --setup /path/to/setup.yml

# Refresh the photometric error model of a finished run in place
python vircampype/pipeline/worker.py --refresh-photometry --setup /path/to/setup.yml

# Compare the refreshed products with a copy of the object folder made before the refresh
python vircampype/pipeline/worker.py --check-refresh /path/to/copy/<name> --setup /path/to/setup.yml
```

The pipeline status records the major.minor version that wrote it. A run started with another minor version (e.g. 3.3 when running 3.5) does not resume and does not accept `--reset progress`; start it fresh with `--reset all`.

`--refresh-photometry` updates a finished run after a change of `photometric_error_floor` or `psf_photometric_error_floor` without reprocessing. It recomputes the photometric header cards from the existing calibrated catalogs (only `PHOTZPER` may change), builds the source lists (`PHOTIERR`, `MAGERR`, `QFLG`), the zero-point and Gaia QC plots, those of the PSF catalog and the QC summary again, and seals the products again. The PSF catalog gets its new `PHOTIERR`, `MAGERR` and `QFLG` without a new fit. `PROCSOFT`/`PROCCOMM` then name the version that ran the refresh, and the original values are kept in `ORIGSOFT`/`ORIGCOMM`. No pixel data are written. The intermediate catalogs must still be present, so pawprint products cannot be refreshed after `archive`. `--check-refresh` compares the result with the copy and exits with 1 on any deviation. In the PSF catalog `MAGERR` must follow from `SNR` and the new floor and `QFLG` from `MAGERR`, where X, H and E stay, and all else must be as before.

### 4. Cluster batch processing (optional)

To process many configs on several machines (SSH + Docker + a shared NAS):

```bash
vircampype-cluster check  cluster.yml    # test every node first
vircampype-cluster start  cluster.yml    # queue the configs and start the workers
vircampype-cluster status cluster.yml    # monitor progress
```

Worker machines only need Docker and SSH. See [`cluster/README.md`](cluster/README.md) for full setup instructions.

---

## Pipeline Overview

### Calibration (`process_calibration`)
Processes a set of raw calibration frames and produces master calibration files:

1. **Master bad pixel mask** — unstable pixels from lamp flat frames, plus pixels with excess noise in pairs of linearity darks
2. **Master linearity** — per-channel non-linearity correction table from lamp flats (16 readout channels per detector), fitted on robust per-channel levels up to a fraction of the saturation level, with one 5-sigma outlier-rejection pass (sequences must have NDIT = 1)
3. **Master dark** — min/max-rejected mean of dark frames
4. **Master gain table** — per-detector gain and read noise from robust (MAD-based) per-channel variances
5. **Master twilight flat** — normalised twilight flat fields
6. **Master weight map** — per-detector global weight images

### Science (`process_science`)
Processes raw science frames through to final co-added products:

1. **Basic raw processing** — linearity correction, dark subtraction, flat-fielding
2. **Source masking** — builds per-exposure source masks: per detector plane, compact sources (1 px smoothed, > 3 sigma, halo disks for bright stars) plus extended emission (8x8 block medians minus a fitted plane, > 3 sigma), with BPM pixels excluded; 2MASS stars, bright galaxies and region masks are added
3. **Master sky** — constructs sky frames from a sliding window of exposures
4. **Final raw processing** — sky subtraction, destriping, background subtraction, NaN interpolation
5. **Astrometry (SCAMP)** — astrometric calibration against Gaia DR4 (see [Gaia DR4 reference stars](#gaia-dr4-reference-stars))
6. **Photometry (2MASS)** — photometric zero-point calibration, with a data-driven bright limit for the reference stars
7. **Illumination correction** — variable or constant illumination correction map. The spatial shape is fitted to `MAG_AUTO`; one shift per illumination correction group (normally one exposure; `PYPE IC LEVEL`) sets the map to the level of the aperture-corrected magnitudes (6 px aperture plus one 6 to 24 px aperture correction per exposure, `PYPE IC APCOR`)
8. **Resampling (SWarp)** — resamples exposures to a common grid; with `build_psf_photometry` PSFEx then makes a PSF model of every detector of every resampled exposure
9. **Pawprints** — optional single-exposure products from the resampled pawprints (`build_pawprints`): one MEF with 16 detector extensions per raw exposure plus its weight map, `products/pawprints/<name>_NN.pawprint.fits`
10. **Stacks / Tile** — co-adds resampled images into per-offset stacks and a final tile `<name>.fits` with its weight `<name>.weight.fits` and exact exposure map `<name>.expmap.fits`. All coadds are clipped means (SWarp `CLIPPED`, `CLIP_SIGMA` 3, `CLIP_AMPFRAC` 2.5): star flux is kept where exposures with different seeing overlap; where only two exposures overlap, outliers are not removed (see the image-count map and `NIMG`)
    - **Background keywords** — `BACKMODE`, `BACKSIG` and `BACKSKEW` in every pawprint, stack and tile are medians over meshes of 256 × 256 pixels. Each mesh is clipped at ± 3 sigma around its median, as in SExtractor and SWarp. The background of a mesh is 2.5 × median − 1.5 × mean, or the median in crowded meshes; its sigma is the standard deviation of the remaining pixels; its skew is (mean − median) / sigma. A mesh is used if at least 50% of its area has finite pixels with weight > 0
    - **Limiting magnitude** — `ABMAGLIM` is calculated from `BACKSIG`. It is the depth set by the background noise and does not include crowding: in crowded fields the real detection limit is brighter (see Completeness)
11. **Statistics images** — per-pixel exposure time, image count, astrometric RMS, RA/Dec astrometric correlation, and MJD maps
    - **Saturation maps** — per pawprint, a 0/1 map of pixels at or above 0.80 × their own `SATURATE` (weight > 0; a saturated pixel can read lower than `SATURATE` in the correlated double read); pawprint maps made with another level are rebuilt; per stack and tile (`<name>.satmap.fits`, uint8), the number of input exposures saturated at each pixel. The `full` SExtractor catalogs read them as `FLAG_IMAGE` (`FLAG_TYPE MAX` → `IMAFLAGS_ISO`), and a source saturated in at least one input exposure gets CFLG reason 4 (replacing the 2MASS bright-limit magnitude cut). Hollow cores of the brightest stars (correlated double sampling: the core is already saturated at the first read and falls below the level inside a saturated ring) are filled where the ring is closed
12. **Source catalogs** — SExtractor source extraction on pawprints (optional), stacks and tile (optionally with the WIN window cap, `sex_winpos_cap`). The tile is detected in dual-image mode on the tile minus its own background model (`<tile>.background.fits`: the model on an 8 px grid and the detection noise factor on a 64 px grid) and measured on the tile; the class-star run uses the same detection
13. **QC plots** — astrometric and photometric diagnostic plots
14. **QC summary table** — aggregates the Phase 3 header values of pawprints, stacks and tile (`photzp`, `photzper`, `photzp_scatter` (std of the per-detector PHOTZP of a stack or pawprint), `psf_fwhm`, `ellipticity`, `abmaglim`, `abmagsat`, `comp90`, `comp50`) into `qc/qc_summary.ecsv`. `PHOTZPER` is the formal zero-point uncertainty (median per-aperture zero-point error and zero-point scatter over the apertures, added in quadrature); `photometric_error_floor` does not enter it and is applied only to the source-list `MAGERR` (recorded as `PHOTIERR`)
15. **Completeness** — artificial star injection/recovery to measure detection completeness per sub-tile (optional, via `build_completeness`). Each finished sub-tile is checkpointed in the completeness `psf/` temp folder, so an interrupted run resumes with the remaining sub-tiles (identical results); the checkpoints are removed once the results are written. After a crash, make sure no worker processes of the old run are left before restarting
16. **Source lists** — `<product>.sources.fits` (ESO SCIENCE.SRCTBL) for the tile, every stack and every pawprint product (optional tiers), from the catalog, statistics and classification of each; one table per data array (1 for the tile, 16 for stacks and pawprints). For the tile and the stacks, the source list is compared with Gaia in two QC plots in `qc/astrometry/`: `<name>.sources.fits_astr_refscatter.pdf` (catalog minus Gaia offsets) and `<name>.sources.fits_astr_pixerror1d.pdf` (the offsets as a function of pixel X and Y)
17. **PSF photometry** — `<name>.psf.sources.fits`, a second catalog of the tile from fits of the point spread function (optional, via `build_psf_photometry`; see [PSF photometry of the tile](#psf-photometry-of-the-tile))
18. **Finalization** — Phase 3 check (`sdpcheck`), then PRODCATG, associations and checksums on every product (tile, stacks and pawprints with their weights, exposure map and source lists). The PSF catalog is sealed with them, without PRODCATG (see [PSF photometry of the tile](#psf-photometry-of-the-tile))

---

## Key Configuration Parameters

All parameters below are set in the YAML setup file. Default values are used when a parameter is omitted.

For 3.4, remove `no_color`, `force_terminal` and `subprocess_strict` from new setups.
These options never affected console output or subprocess failures. The YAML and dictionary
loaders warn and ignore them for compatibility with existing configurations.

| Parameter | Default | Description |
|---|---|---|
| `name` | — | Pipeline run name (required) |
| `path_data` | — | Path to input FITS files (required) |
| `path_pype` | — | Path for pipeline output (required) |
| `path_master_common` | — | Path to shared master calibration files (required) |
| `path_master_object` | `null` | Path to object-specific calibration files (default: `<path_pype>/<name>/calibration/`) |
| `n_jobs` | `-2` | Parallel workers: `0` = all physical cores, `-1` = all minus 1, `-2` = all minus 2, `>0` = exact count (capped at physical cores) |
| `overwrite` | `false` | Overwrite existing output files |
| `qc_plots` | `true` | Generate QC diagnostic plots |
| `build_stacks` | `false` | Build per-offset stacks (ESO SCIENCE.MEFIMAGE) with their weights, statistics, classification and source lists |
| `build_pawprints` | `false` | Build one single-exposure pawprint product per raw exposure (`products/pawprints/<name>_NN.pawprint.fits`, ESO SCIENCE.MEFIMAGE, with its weight map and source list) from the resampled pawprints. The pawprint catalogs, their photometric calibration (formerly `calibrate_pawprints`, now deprecated), statistics and classification run if and only if this is set. Enabling it on an existing run: reset the status from `pawprints` (`PipelineStatus.reset_from("pawprints")`), which also rebuilds the QC summary and re-runs the finalizer |
| `build_tile` | `true` | Build the final co-added tile with its exposure map, catalogs, classification and source list |
| `build_psf_photometry` | `false` | PSF photometry of the tile in addition to the SExtractor source list, which it does not change; needs `build_tile` (see [PSF photometry of the tile](#psf-photometry-of-the-tile)) |
| `psf_photometric_error_floor` | `null` | Floor (mag) of `MAGERR` in the PSF catalog; without a value that of the band: 0.014 in H (measured), 0.01 in J and Ks (not measured) |
| `n_jobs_psf` | `5` | Parallel processes of the PSF photometry (at most `n_jobs`); choose fewer in crowded fields, where each can take up to 13 GB |
| `reference` | `2023A&A...673A..59M` | Publication written to the REFERENC keyword (ADS bibcode or `doi:...`); default: the vircampype pipeline paper (VISIONS II) |
| `build_completeness` | `false` | Run completeness analysis on tile |
| `bpm_noise_mask` | `true` | Add pixels with excess temporal noise (from pairs of linearity darks) to the master bad pixel mask |
| `bpm_noise_threshold` | `5` | Noise threshold for the bad pixel mask, in units of the readout-channel median noise |
| `linearity_fit_fraction` | `0.85` | Fit the per-channel linearity only on levels below this fraction of the detector saturation level |
| `saturation_override` | `null` | Per-detector saturation levels in ADU that replace the preset (`set_saturation_levels`), e.g. `{10: 22000, 12: 20000}`. Used by the linearity fit cap, twilight masks, gain and the science `SATURATE` keyword (capped below the linearity turnover at short DIT) |
| `destripe` | `true` | Apply destriping correction |
| `vectorized_mmm` | `true` | Estimate the per-row (destriping) and per-mesh-tile (background model) sky with the vectorised MMM implementation (`tools/mmmtools.py`) instead of the original per-slice port; same results to float32 rounding, 2–3× faster per plane. `false` uses the original port |
| `subtract_background` | `true` | Subtract 2D background model |
| `flat_type` | `twilight` | Flat field type: `twilight` or `sky` |
| `scamp_mode` | `loose` | SCAMP mode: `loose` or `fix_focalplane` |
| `astrms_self_build_map` | `true` | The bright-star astrometric position-error floor is self-measured on the co-added tile vs epoch-warped Gaia (replacing the over-estimated flat SCAMP `ASTRMSH` floor, ~2–2.5× too large at the bright end); sparse/cloud fields fall back to the SCAMP floor automatically. This knob toggles the spatial floor map — an edge-preserving fixed-size-cell (`astrms_self_cell_arcmin`, ~one detector) grid smoothed by a 3×3 median, which keeps the per-detector/per-tile floor steps a smooth surface would blur (`false` = a single scalar floor per tile). Advanced `astrms_self_*` knobs tune the clean sample, cell map, and fallback |
| `illumination_correction_mode` | `variable` | IC mode: `variable` or `constant` |
| `mask_sources_thresh` | `3` | Source-mask threshold (sigma) for compact sources on the 1 px smoothed plane |
| `mask_extended_thresh` | `3` | Source-mask threshold (sigma) for extended emission on 8x8 block medians |
| `source_mask_max_fraction` | `0.75` | If a plane is more masked than this, it keeps only its compact-source mask (crowded fields) |
| `resampling_kernel` | `lanczos3` | SWarp resampling kernel |
| `statistics_coadd` | `numpy` | Tile statistics maps (nimg, exptime, MJD): `numpy` builds them without SWarp, bit-identical to SWarp 2.41.6 and with bounded RAM (`statistics_coadd_mem_max`, MB, default 2048); inputs it cannot reproduce fall back to SWarp. `swarp` always uses SWarp |
| `photometric_error_correlated_noise` | `true` | Inflate the source-list aperture-magnitude errors for correlated noise: `MAGERR = sqrt(kappa(D)^2 MAGERR_APER^2 + floor^2)`, `kappa(D)^2 = c^2 kappa_resamp(D)^2 + beta pi min(D, dmax)^2/4`, with `kappa_resamp` the noise correlation of the SWarp kernel (computed from `resampling_kernel` and the coadd/`native_pixel_scale` ratio). `false` reproduces the uninflated errors exactly |
| `photometric_error_noise_scale` | `1.0` | Per-pixel noise calibration `c` of the inflation (empirical, from repeat measurements) |
| `photometric_error_background_beta` | `0.0084` | Coherent-background term `beta` of the inflation (calibrated on H-band repeat observations) |
| `photometric_error_background_dmax` | `8.0` | Aperture diameter (px) beyond which the `beta` term is held constant (largest calibrated aperture) |
| `native_pixel_scale` | `0.337` | Native detector pixel scale (arcsec) used for the resampling ratio |
| `local_gaia_catalog` | `null` | Optional local Gaia DR4 `full_tables` directory (only `GaiaSource/` is read). Default `null` fetches Gaia DR4 online from the ESA CDN; a single-file Gaia FITS catalog (v3.1 and older) is rejected |
| `gaia_ruwe_max` | `1.4` | Gaia reference stars need `ruwe` below this value (`null` disables the cut; see [Gaia DR4 reference stars](#gaia-dr4-reference-stars)) |
| `local_2mass_catalog` | `null` | Path to local 2MASS FITS catalog (skip Vizier download) |
| `reference_mag_lo` / `reference_mag_hi` | `null` | Bright and faint 2MASS magnitude limits for the reference stars (band defaults if unset) |
| `reference_mag_lo_auto` | `true` | Move the bright limit brighter where the data show no saturation or non-linearity: the offset to 2MASS of point sources in the first calibrated products is checked in 0.25 mag bins and the limit stops 0.25 mag before a 20 mmag departure (at most 2.25 mag brighter, never fainter than `reference_mag_lo`). Used for the zero points, the source list (`REFMAGLO`; `FLAGS & 4`, the saturation bit, stays in `SFLG` but does not make `CFLG`/`QFLG` X), `MAGSAT` and QC (the illumination correction runs earlier and keeps the setup limit); stored in `temp/reference_mag_lo.json` and the catalogue headers (`PYPE REFMAG LO`) |
| `scamp_cache_dir` | `null` | Directory for caching SCAMP `.ahead` header files (in `<scamp_cache_dir>/gaia_dr4/<name>/`) |
| `local_cache_dir` | `null` | Local directory for disposable temp (header cache, SWarp swap, tile detection images, completeness sub-tiles). Default `null` uses the system temp dir for caches/swap and `path_pype/<name>/temp` for completeness |
| `sex_winpos_cap` | `false` | Cap SExtractor's windowed-centroid (WIN) window at the local stellar size in the tile catalogue (requires the fork's `WINPOS_SIGMAP`). SExtractor's window has `sigma = 2 FLUX_RADIUS / 2.35`, so extended sources get wide windows that pick up epoch-dependent PSF asymmetry and a spurious proper motion (CrA galaxies: +0.6 mas/yr); with the cap each window is `min(own, local stellar sigma)`, which removes the galaxy PM while stars move by ≤ 0.6 mas. Products: `WINVAR` (stellar window sigma², arcsec², 0 = unknown) in the detector HDUs of the per-pawprint statistics weights (written at tile level from the SCAMP catalogue and `.ahead`; mosaics read it through their statistics symlinks), `<tile>.winsig.fits` (sigma map, arcsec) and `<tile>.winsig.map.fits` (the SExtractor map, pixels) next to the coadd, and `WINPSMAP` in the tile catalogue header; the tile's class-star run uses the same map, so its WIN positions match the full catalogue. Enabling it on an existing reduction: reset the `photometry_tile` status and remove the tile `full` catalogue and everything derived from it (a catalogue made with the other setting raises); tiles need `WINVAR` before their mosaics |
| `classification_n_seeing` | `32` | Number of SEEING_FWHM grid points for classification |
| `classification_seeing_step_warn` | `0.05` | Warn if classification FWHM step exceeds this value (arcsec) |
| `mask_bright_galaxies` | `true` | Mask bright galaxies from de Vaucouleurs (1991) |
| `pushover_user_key` | `null` | Pushover user key for pipeline completion/failure notifications |
| `pushover_api_token` | `null` | Pushover API token for pipeline completion/failure notifications |

### Gaia DR4 reference stars
`MASTER-ASTROMETRY.fits.tab` is built from the GaiaSource rows within the field radius. The reference stars are the rows with `astrometry_origin = all_source_astrometry`, `astrometric_params = 95` (5-parameter solution), `unreliable_astrometry` false (null counts as unreliable), finite astrometry, errors and position-proper-motion correlations, a valid G flux, `ruwe < gaia_ruwe_max` and `ipd_frac_multi_peak < 5`. Rows whose final solution is a non-single-star (NSS) model often have no proper motion; they fail the `astrometry_origin` cut and are dropped (about 0.1-0.5% of the references). The cuts were tested on five VIRCAM tiles (epochs 2011-2021, 0.1-1.3 million references) with SCAMP residuals of hold-out stars, which were left out of the reference catalog. Replacing the NSS rows by their single-star solution from AllSourceAstrometry gave the same residuals as dropping them, so they are dropped. Without the `ipd` cut the residuals were larger in all four tiles tested; `ipd < 2` was not better than `ipd < 5`. `ruwe` limits from 1.2 to no cut gave no consistent improvement on the hold-out stars, so the default stays at 1.4. On the hold-out stars DR4 matched DR3, and its residuals against the reference stars were smaller.

The epoch is the Gaia `ref_epoch` (2017.5, a Julian year), taken from the data; the selected stars must share one epoch. With `warp_gaia` the positions are moved to the mean epoch of the exposures, and the position errors include the proper-motion errors and their correlation: `var = s_pos^2 + 2 rho s_pos s_pm dt + (s_pm dt)^2` per axis. The master's `EPOCH` card is a decimal year (UTC), like the image headers; the `obsdate` column is the same instant as a Julian year, which is what SCAMP reads.

The master astrometry carries `GAIAREL` (`DR4`), `GAIAEP` (Gaia epoch), `GAIARUWE`, `GAIAIPD`, and `GAIANSS` (`F`: NSS rows dropped). A threshold switched off with `null` is written as `NONE`. Every SCAMP `.ahead` header carries `GAIAREL`, `GAIARUWE`, `GAIAIPD`, and `GAIANSS`, and SWarp copies those four cards into every detector header of the resampled pawprints. Tile, stack, pawprint, and source-list primaries carry `ASTREF = 'GAIA-DR4'`.

At the start of a science run, before any status flag skips a step, the pipeline checks the existing master astrometry, `.ahead` files (processed and illumination-corrected), and resampled pawprints. It stops if any file was made with another Gaia release or cut, if an `.ahead` file is incomplete, or if the master directories hold more than one master astrometry. Cached and `external_headers` `.ahead` files go through the same check. Before resampling, a finished `astrometry` or `illumcorr` step must still have all of its `.ahead` files, and SWarp refuses to run without a complete `.ahead` or to reuse a resampled pawprint without its weight, expected detector count, and Gaia cards. After resampling, all resampled pawprints must be present with their weights, matching detector counts, and Gaia cards; `.ahead` files are no longer required, so mosaics can run from linked pawprints. Archiving writes a marker before cleanup (and removes science pawprints before their weights), so an interrupted archive can resume while any restored pawprint is still checked. Because v3.1.0 has no such guards, do not share `path_master_object` or `scamp_cache_dir` between v3.1 and v3.2 runs.

---

## Output Structure

The pipeline creates the following folder structure under `path_pype`:

```
path_pype/
└── <name>/                         # Per-target output folder
    ├── calibration/                # Object-specific masters (sky, source masks; configurable via path_master_object)
    ├── processing/
    │   ├── basic/                  # Basic-calibrated pawprint images
    │   ├── final/                  # Final-calibrated pawprint images
    │   ├── illumcorr/              # Illumination correction maps
    │   ├── psf/                    # PSFEx models of the resampled exposures and their PSF stars (with build_psf_photometry)
    │   ├── resampled/              # Resampled pawprint images, clip log of the tile (<name>.clip.log)
    │   └── statistics/             # Statistics images (exptime, nimg, astrms, astrms_corr, mjd; WINVAR headers with sex_winpos_cap)
    ├── products/
    │   ├── pawprints/              # Single-exposure pawprint products and source lists (optional)
    │   ├── stacks/                 # Per-offset stacks, weights, source lists and catalogs
    │   └── tile/                   # Final co-added tile, its weight, exposure map, background model, source list and catalogs
    ├── qc/                         # Quality control plots
    │   ├── astrometry/
    │   ├── photometry/             # Photometry QC; with build_psf_photometry also:
    │   │   ├── <name>.psf.residuals.pdf   # Median star and what the PSF fit leaves of it
    │   │   ├── <name>.psf.phot.2D.pdf     # PSF magnitudes against 2MASS and SExtractor over the tile
    │   │   ├── <name>.psf.detections.pdf  # Number counts of the rows of the PSF catalog
    │   │   ├── <name>.psf.neighbors.pdf   # Effect of bright stars and close neighbors
    │   │   ├── <name>.psf.morphology.pdf  # Extended sources
    │   │   ├── <name>.psf.astrom.pdf      # PSF positions and their errors against Gaia
    │   │   └── <name>.psf.quality.pdf     # RCHI2 and FRACFLUX of the fit
    │   ├── sky/
    │   ├── illumcorr/
    │   ├── psf/                    # PSF diagnostic plots, PSFEx checkplots, with build_psf_photometry <name>.psf.models.png
    │   └── completeness/           # Completeness QC plots and FITS image
    └── temp/                       # Temporary files and pipeline status
        └── completeness/           # Completeness sub-tiles, PSF models, checkpoints
            ├── tiles/
            └── psf/
```

With `local_cache_dir` set, the disposable temporaries (header cache, SWarp
swap, and the completeness sub-tiles/PSF models) are routed to
`<local_cache_dir>/<name>/...`, keeping that churn off network storage. Without
it, caches and swap fall back to the system temp dir and the completeness
temporaries stay under `path_pype/<name>/temp`. These files are re-derived as
needed and are safe to delete between runs.

---

## Source list flags

Every source list (`<product>.sources.fits`) carries three flag columns:

- `SFLG`: SExtractor `FLAGS` unchanged. Bits 1 (neighbours), 2 (deblended) and 4 (saturated
  pixel) are informational; bits 8-128 (truncated, corrupted data, memory overflow) are fatal (`CFLG_REASON` 1).
  For the most precise photometry/astrometry use `SFLG == 0` (or `SFLG & 1 == 0` if deblended sources are fine).
- `CFLG` (bool) is True if any `CFLG_REASON` bit is set; `CFLG_REASON` (sum of bits):

  | bit | meaning |
  |---|---|
  | 1 | fatal SExtractor flag (`SFLG` bits 8-128: truncated, corrupted aperture/isophotal data, memory overflow) |
  | 2 | failed measurement: `FLUX_AUTO` not >= 0.01, `SNR_WIN` not > 0, or no source classification (`CLS` not finite) |
  | 4 | saturated in at least one input exposure (saturation map, `IMAFLAGS_ISO` > 0) |
  | 8 | zero-weight pixels in the footprint (`FLAGS_WEIGHT` > 0) |
  | 16 | sharp: more concentrated than point sources of the same magnitude (3 px minus 4 px aperture-matched magnitude below the point-source median by more than 0.10 mag and 3 sigma, in 0.5 mag windows stepped by 0.25 mag) |
  | 32 | nebula: local background / 3 px aperture flux > 0.02, growth from 3 to 4 px >= 0.2 mag and `CLS` < 0.5 |

  Detections without coverage on the statistics images (no exposure time or epoch) and rows with undefined
  position errors or magnitudes are not in the source list. An undefined `FWHM` is written as NaN.

- `QFLG`: A/B/C/D for `MAGERR` < 0.10857 / 0.15510 / 0.21714 / otherwise (S/N 10/7/5, as 2MASS) when `CFLG` is
  False; X when `CFLG` is True.

In the vicinity of bright stars, the classification (`CLS`) and the photometry of faint sources are less reliable
(the stellar halo distorts their shapes and backgrounds); they are not flagged.

## PSF photometry of the tile

With `build_psf_photometry: true` the tile gets a second source list, made by fitting the PSF to all sources at the same
time ([crowdsource](https://github.com/schlafly/crowdsource), a fixed version with a few small changes is part of the
package). The products of SExtractor (SX) stay as they are. The fit runs in `n_jobs_psf` processes. Each takes 1-2 GB,
and more in crowded fields: 7 GB for a window (1424 x 1424 px) with 32,000 sources and 146 of the largest stamps, those
of saturated stars. The memory of a window is estimated from its sources and their stamps before the fit. An estimate
above 13 GB, for example for 90,000 sources or 1,100 saturated stars, stops the run with an error that names the block.
A tile must have 1424 px or more in x and in y.

| File | Content |
|---|---|
| `products/tile/<name>.psf.sources.fits` | the catalog, in the layout of an ESO source list |
| `products/tile/<name>.psf.qc.fits` | what the QC plots need of the model and sky of the fit: map of the tile without sky and fitted sources in bins of 32 px, median image and radial profiles of stars. The full images are deleted after the fit. And for every row of the catalog the flux share of its neighbors and if it is a star of the zero point |
| `products/tile/<name>.psfmix.fits` | the PSF of the tile: PSF models, weights and positions of all detectors of the exposures, and the measured PSF wings of the exposures and the tile. The cards `EXP001`, `EXP002`, ... name the exposures. 0.4 to 1 GB per tile. Keep it: the catalog can then be made again without the exposures |
| `qc/psf/<name>.psf.models.png` | FWHM, ellipticity and number of accepted stars of the PSF model of every detector and exposure |
| `qc/photometry/<name>.psf.phot.1D.pdf` | difference to 2MASS, as for SX |
| `qc/photometry/<name>.psf.compare.pdf` | difference to the SX magnitudes, and the tile without sky and fitted sources |
| `qc/photometry/<name>.psf.residuals.pdf` | median image and radial profile of up to 2000 isolated stars in the magnitude range of the calibration, before and after the fit is subtracted. The band spans the 16th to 84th percentile |
| `qc/photometry/<name>.psf.phot.2D.pdf` | median magnitude differences over the tile, in bins of the same size: 2MASS minus PSF for all stars in the magnitude range of the calibration (also those with neighbors), and PSF minus SExtractor for isolated stars with S/N of 20 or more. The scatter is the standard deviation of the bins |
| `qc/photometry/<name>.psf.detections.pdf` | number counts of the clean sources that SExtractor has or has not found, and of the valid SExtractor sources. Below and right: share and position of the clean sources that only the PSF fit found |
| `qc/photometry/<name>.psf.neighbors.pdf` | left: density of fainter clean sources around up to 5000 bright unsaturated stars, relative to the density at 10-15 FWHM; the band is the Poisson error. Right: 2MASS minus PSF magnitude against the flux of the neighbors within 3 arcsec; the error bars span the 16th to 84th percentile, and the curve is the difference if 2MASS contains all of that flux. The calibration stars are those of the zero point, all left of the isolation limit |
| `qc/photometry/<name>.psf.morphology.pdf` | left: `SPREAD_MODEL` of the clean and the extended (`QFLG` E) sources with S/N of 5 or more, with plus and minus three times the median `SPREADERR` of the magnitude bin; extended sources lie above the upper line. Right: the flux that sources with S/N of 20 or more lose against the total SExtractor magnitude (`SX_MAGTOT`), for stars (SExtractor class above 0.5) and others; the band spans the 16th to 84th percentile |
| `qc/photometry/<name>.psf.astrom.pdf` | median and robust scatter (1.4826 MAD) of PSF minus Gaia position for the clean sources, and the scatter of the SExtractor positions of the same sources; RA offsets are on the sky. Right: scatter in units of the errors of PSF and Gaia, 1 if the errors are right |
| `qc/photometry/<name>.psf.quality.pdf` | `RCHI2` and `FRACFLUX` (share of the light that is of this source) of the clean sources with their medians, and the bright limit of the calibration |

Clean sources are those with `QFLG` A, B or C. The other plots use all rows with a measurement (`QFLG` not X); the stars of `residuals` are those with `QFLG` A to D, so that they do not change with the error floor.

**PSF of the tile.** At every place of the tile the PSF is the mean of the PSF models of the exposures that are there, with
their weights in the coadd. It is made from the exposures and not from stacks of them, because a pixel of a stack can have
fewer exposures than the pixels next to it and then another PSF, which one smooth model per detector of a stack does not
follow. Stacks are not needed (`build_stacks` can be off). The coadd rejects outlying pixels of single exposures. SWarp lists
them in the clip log, `processing/resampled/<name>.clip.log`, and their weight in the PSF is 0. Without these pixels the
weights of the exposures must add up to the weight of the tile. The step `psf_mix_tile` checks it on the whole tile: at most
0.05 % of the pixels may be off by more than 1 %. If more are, the clip log is not complete or is that of other exposures,
and the run stops: delete the clip log and reset the run from `tile`, which makes the tile and its log again. The fit checks
the weights once more in every window.

The step `psf_models_resampled` makes the PSF models, and `psf_mix_tile` makes the `psfmix` file, both from the resampled
exposures. In an archived run these are gone, and its `psfmix` file is checked and used; it must belong to the tile. If only
some of them are gone, the run stops. A finished tile without clip log whose `psfmix` file is still to be made, or a `psfmix`
file of another version, stops the run at its start: reset it from `tile`.

`archive` deletes the resampled exposures with their clip log and their PSF models (`processing/psf`); the `psfmix` file
holds the models. It keeps uncompressed all that is needed to make the catalog and its plots
again from that file: the three FITS files above, the tile with its weight, its detection background, saturation map and
maps of epoch, exposure time and number of exposures (`.mjd.eff`, `.exptime`, `.nimg`), and the source list.

The steps `psf_photometry_tile` (fit and catalog) and `qc_psf_photometry_tile` (plots) have their own status flags. The
inputs of the catalog are read and checked before the fit, and the plots are made from files, so a plot that fails can be
made again without a fit. A resumed run stops at its start if a finished catalog or the file of its plots is missing,
if the catalog is damaged (checksums) or has other columns, or if one of them is of another tile, PSF (`PSFMIXID`) or
version of the error model (`PSFERRV`).

**PSF models.** PSFEx makes one model per detector and exposure from unsaturated stars; at least 50 are needed. In sharp
images (FWHM up to 2.3 px) PSFEx leaves rings around the core. The median difference between the bright stars and the model
is then added to the model, if there are 200 stars with S/N of 50 or more, and 30 of them at each of the four half-pixel
positions of the star centers. The card `PSFCORR` in the PSFEx file says if a model is corrected; the log gives the reason if
not. The paths of a run must have only letters, digits and `@%+:._~-`, no spaces: SExtractor and PSFEx cannot read others.

**Rows.** The catalog has one row for every source that the PSF fit found. A source that only SX found has no row; it is
in the SX list. The two lists are not mixed: the columns `SX_ID`, `SX_MATCH` and `SX_SEP` only say which SX source belongs
to a row.

| Column | Meaning |
|---|---|
| `MAG`, `MAGERR` | PSF magnitude (Vega, own zero point `PSFZP`) and its error, see below |
| `SNR` | flux over its error, without the error floor |
| `QFLG` | the quality flag, one letter, see below |
| `HALO` | brightness of the halo of a bright star at this position, in units of the noise of a sky pixel, see below |
| `SX_ID`, `SX_MATCH`, `SX_SEP` | the SX source of the row, how it was found (0 none; 1 the same source: the two are the nearest neighbors of each other within 0.3 arcsec, valid SX sources and valid rows are matched first; 2 a valid SX source without such a row, linked to the nearest free row within the FWHM) and its distance |
| `SX_MAGTOT` | total magnitude of SX (Kron); use it for galaxies, whose PSF magnitude is too faint |
| `SUPPORT` | share of the PSF (19 x 19 px) on good pixels |
| `FRACFLUX` | flux of the source over all light under the PSF; small in blends. Noise can bring it below 0 or above 1 |
| `RCHI2` | mean of (residual / noise)^2, weighted with the PSF. It is not a reduced chi2: the noise includes the correlation of neighboring pixels, so faint stars have about 0.6, and bright stars well above 1 |
| `SPREAD_MODEL`, `SPREADERR` | star/galaxy measure (0 for a star, above 0 for extended sources) and its error |
| `FWHM`, `ELLIPTICITY` | size (arcsec) and 1 - b/a of the source after the other fitted sources are subtracted, see below; empty if `QFLG` is X or the moments give no usable size |

**Quality flag.** `QFLG` is the only flag of the catalog. The first letter that applies is written:

| `QFLG` | Meaning |
|---|---|
| X | no usable measurement: a saturated star, no positive flux, a masked center, less than 80 % of the PSF on good pixels, or no epoch or exposure time |
| H | in the halo of a bright star: `HALO` is 1 or more |
| E | extended, or not like the PSF: `SPREAD_MODEL` is above 0.01. These are galaxies, but also knots of nebulae and pieces of spikes |
| A, B, C, D | `MAGERR` below 0.10857, 0.15510, 0.21714, or above (S/N 10, 7, 5), as in the SX list |

- Point sources with good photometry: `QFLG` A, B or C.
- All measurements: `QFLG` not X. Many rows with H or E are real sources. `HALO`, `SPREAD_MODEL`, `SNR`, `MAGERR` and
  `SX_MATCH` are there for other cuts, for example H rows that have an SX source.
- A row in a halo that is also extended shows H. A row does not need an SX source to be A, B or C.

`HALO` is the largest value of `10^(-0.4 (m - PSFZP)) S(r) / BACKSIG` over all 2MASS stars brighter than the card
`REFMAGLO`. m is the 2MASS magnitude, r the distance to the star, S the measured wings of the PSF of the tile (constant
inside 3.5 px), and `BACKSIG` the noise of a sky pixel in the header of the tile. Such a star itself is H too, if it is
not X.

**Cards.** The catalog has the cards of its own photometry: zero point (`PSFZP`, `PSFZPERR`, `PSFNZP`), the 2MASS magnitudes
used for it (`REFMAGLO`, `REFMAGHI`), the limiting magnitude (`PSFMAG5`), and the error model with its version (`PSFERRV`), the scale of the flux
errors (`PSFFSCAL`), the photometric floor (`PHOTIERR`), the scale of the position errors (`PSFPSCAL`) with its number
of Gaia stars (`PSFNPSCL`), and the astrometric floor in RA and Dec (`ASTRFLRA`, `ASTRFLDE`, in mas) with its correlation
(`ASTRFLCO`), number of Gaia stars (`ASTRFLN`) and origin (`ASTRFSRC`: `GAIA`, or `DEFAULT` for too few stars).
`PSFMAG5` is the Vega magnitude at which an isolated star has S/N 5: the median of
`MAG + 2.5 log10(SNR / 5)` of the isolated stars with S/N of 5 to 20. Deep parts of a tile have more such stars, so it
is some 0.01 mag fainter than the average over the area. It is not the completeness limit, and not the
`ABMAGLIM` (AB, SExtractor) of the tile.
The cards `PHOTZP`, `PHOTZPER`, `ABMAGLIM` and `ABMAGSAT` of the tile belong to the SExtractor photometry and are not in
this catalog. An ESO source list (`PRODCATG` SCIENCE.SRCTBL) must have them, with the values of the image, so this
catalog has no `PRODCATG`. All else is as for the products: `DATE`, `PROCSOFT`, `PROCCOMM` and checksums.

**Sizes.** `FWHM` and `ELLIPTICITY` come from second moments on 19 x 19 px, after sky and the other fitted sources
are subtracted. The weight W is a circular Gaussian 1.5 times as wide as the PSF of the tile; it is taken out of the moments
M with C^-1 = M^-1 - W^-1, and `FWHM` is 2.355 sqrt(a b), with the axes a and b of C. The following numbers were
measured on an H tile with a seeing of 0.74 arcsec. Because of the wings of the PSF, stars read about 13 % above the
card `PSF_FWHM`. Noise raises `ELLIPTICITY`: for artificial stars with a true 0.03, injected into the tile after the fit
at positions without sources, the median is 0.13 at `SNR` 18 and 0.24 at `SNR` 9. A galaxy that the fit has split into
pieces reads near the width of the PSF; the size of the whole galaxy is in the SX list. No row is left out for low S/N;
use `SNR` to cut.

Rows with `QFLG` X are published too; do not use their magnitudes. The SX list (bit 4 of `CFLG_REASON`) says which stars
are saturated.

**Saturated stars.** A saturated star is a region of touching pixels that are saturated in the map or brighter than half
of `SATURATE` of the tile, with at least one saturated pixel and with holes filled. So a ring that is saturated only in
part is one star, together with its core that reads low. The region is masked, with a border of one pixel. The fit puts
one source at the center of the region (arms along spikes do not count), lets it move by at most 3 px, and fits it to
the light around the mask. Its row always has `QFLG` X. Neither 2MASS nor the SX list is used for this. The rule has
limits: two saturated stars whose regions touch are one source, of two that the fit puts on the same place only the one
with more flux has a row, a ghost that touches the region of a very bright star moves its center, and other saturated
pixels (persistence, bad columns, ghosts) get a source too if there is light around them. The model follows the measured
wings of the PSF out to 149 px and goes smoothly to zero at 199 px. Spikes and ghosts are not in it. A tile whose wings
do not fall outwards stops the run with an error.

**Errors.** The noise behind all errors is measured on what the fit leaves: in every block of 1024 x 1024 px, away from the
fitted sources, and linear between the centers of the blocks. So it follows the noise in crowded fields and nebulae, where
it differs from that of the rest of the tile (the threshold of the detection has one scale for the whole tile,
`PSFKSIG`). `SNR` is the flux over its error; the error is multiplied by `PSFFSCAL`, a factor from repeated observations.
`MAGERR` is `sqrt((1.0857 / SNR)^2 + floor^2)` with `psf_photometric_error_floor`; `--refresh-photometry` updates
it together with `QFLG`, from the columns of the file. Another floor and back gives the same data, cards and values; only
`DATE`, the checksums and, with another version of vircampype, the software cards are new. It is a repeat error: it describes the scatter between observations of the same field. Factor and
floor (0.014 mag) were measured in H, on isolated stars in two tiles of the same field. The scatter of such stars agrees with
`MAGERR` to 3 % from 12 to 19 mag. Two limits: at the edge of a tile, where few exposures overlap, the scatter of bright stars
is larger, and for J and Ks there were no repeated tiles. They use the factor of H, and as floor the 0.01 mag of the
SX list, which is not measured for the PSF magnitudes and may be too small. The position errors
come from the covariance of flux, x and y of the source, with the derivatives of its PSF. They are then multiplied by a
scale, and a floor is added in quadrature. Scale and floor are measured on every tile with isolated stars against Gaia,
whose own errors, with those of the proper motions, are taken out: the floor on bright stars, the scale on faint ones. A
tile with fewer than 30 stars for the floor or 200 for the scale gets a default value; its number of stars is then 0 in
the cards. If the result is not plausible, both are the defaults, and the log has a warning. Neighbors do not enter any of these errors, so the errors of blended sources
are too small.

**Reliability.** Rows without an SX source (`SX_MATCH` 0) are less certain, and most false rows lie next to bright stars
or in nebulae. The letters H and E take most of them out. Test against a deeper tile or another band, for rows with S/N of
6 or more: 2.5 % of the rows of a wide H tile were not found again, and 0.6 % of those that are neither H nor E. On a deep
Ks tile these numbers are 3.2 % and 1.3 %. H and E also mark 5 to 6 % of the rows that were found again. The flag does not
find false companions next to unsaturated stars of 11 to 13 mag on deep tiles (they have a small `FRACFLUX`), sources in
the cores of nebulae, and ghosts of the brightest stars far from the star. Sources that are not clearly stars are too
faint in `MAG`, by up to 0.7 mag. Use `SX_MAGTOT` for them.

**Range.** A star at the seeing of the tile saturates at the magnitude in the card `ABMAGSAT` of the tile (AB; minus 1.39
for H in Vega), in H at about 12.5. Some brighter stars do not saturate; they have a flux, but `QFLG` H if they are
brighter than `REFMAGLO` (about 12 mag). The zero point uses stars fainter than that; brighter magnitudes are
extrapolated, their scatter was tested up to H = 11.5. It needs at least 100 stars without a neighbor, spread over at
least 10 blocks of 1000 x 1000 px; with fewer the run stops and names the tile.

## Logging

Each run writes a verbose, timestamped log to `path_pype/<name>/temp/pipeline_<timestamp>.log` at DEBUG level, including captured external-tool output, so a run is reconstructable from the file alone. The console stays minimal: a live progress bar on a terminal plus real warnings and errors (no progress codes are written when output is redirected). Set `log_retention: <N>` to keep only the newest N per-run logs, or `file_log: false` to skip the per-run file and rely on stdout (for example in a container that redirects to a node log).

---

## Testing

```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## Issues

If you encounter a bug or unexpected behaviour, please [open an issue](https://github.com/smeingast/vircampype/issues) on GitHub. Include the pipeline log file (found in `path_pype/temp/`) and a description of the setup if possible.

---

## Citation

If you use `vircampype` in your research, please cite:

- Meingast et al. 2023a — [VISIONS survey overview](https://arxiv.org/abs/2303.08831)
- Meingast et al. 2023b — [Pipeline description](https://arxiv.org/abs/2303.08840)

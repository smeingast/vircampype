import contextlib
import gc
import glob
import logging
import os
import shlex
import shutil
import tempfile
import time
import warnings

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning
from joblib import Parallel, delayed
from scipy.ndimage import binary_closing
from skimage.draw import disk
from skimage.morphology import footprint_rectangle

from vircampype.data.cube import ImageCube
from vircampype.fits.images.common import FitsImages, MasterImages
from vircampype.miscellaneous.sourcemasks import SourceMasks
from vircampype.pipeline.errors import *
from vircampype.tools import gaiatools
from vircampype.tools.astromatic import SextractorSetup, SwarpSetup, check_ahead_gaia
from vircampype.tools.fitstools import *
from vircampype.tools.imagetools import always_masked_fraction, background_statistics
from vircampype.tools.mathtools import *
from vircampype.tools.messaging import *
from vircampype.tools.miscellaneous import *
from vircampype.tools.photometry import get_default_extinction
from vircampype.tools.plottools import *
from vircampype.tools.productmeta import obs_cards, prov_cards
from vircampype.tools.systemtools import *
from vircampype.tools.tabletools import *
from vircampype.tools.viziertools import *
from vircampype.tools.wcstools import *

logger = logging.getLogger(__name__)


def _build_sky_detector(d, files, master_mask, master_bpm, setup):
    """Process one detector for build_master_sky.

    Parameters
    ----------
    d : int
        HDU index of the detector to process.
    files : SkyImages
        Sky image collection for this group.
    master_mask : MasterImages
        Master source mask.
    master_bpm : MasterImages
        Master bad-pixel mask.
    setup : Setup
        Pipeline setup instance.

    Returns
    -------
    tuple
        (collapsed_float32, hdr, bkg, bkg_std)

    """

    # Get data
    cube = files.hdu2cube(hdu_index=d, dtype=np.float32)

    # Get masks
    sources = master_mask.hdu2cube(hdu_index=d, dtype=np.uint8)
    bpm = master_bpm.hdu2cube(hdu_index=d, dtype=bool)

    # Apply masks
    cube.apply_masks(sources=sources + bpm)

    # Compute sky level in each plane
    bkg, bkg_std = cube.background_planes()

    # Mask planes without a valid sky measurement BEFORE normalization and
    # extremum/sigma rejection so failed planes cannot displace valid data.
    valid_sky = np.isfinite(bkg) & (bkg > 0) & np.isfinite(bkg_std) & (bkg_std > 0)
    if not np.all(valid_sky):
        cube.cube[~valid_sky] = np.nan

    # Normalize to same flux level
    cube.normalize(norm=np.where(valid_sky, bkg, 1.0))

    # Apply sky masks
    cube.apply_masks(
        mask_min=setup.sky_mask_min,
        mask_max=setup.sky_mask_max,
        mask_below=setup.sky_rel_lo,
        mask_above=setup.sky_rel_hi,
        sigma_level=setup.sky_sigma_level,
        sigma_iter=setup.sky_sigma_iter,
    )

    # One scalar weight per plane suffices: flatten's np.ma excludes the
    # masked (non-finite) pixels, so a full-size zeroed weight cube is equivalent.
    # The planes were normalised by their level, so their noise is std/level and
    # the inverse-variance weight is (level/std)^2. Planes without a valid noise
    # estimate (mmm failure: NaN or -1) get zero weight instead of poisoning the
    # combination.
    if setup.sky_combine_metric == "weighted":
        metric = "weighted"
        valid = np.isfinite(bkg_std) & (bkg_std > 0) & np.isfinite(bkg) & (bkg > 0)
        weights = np.where(valid, (bkg / np.where(valid, bkg_std, 1.0)) ** 2, 0.0)
        if not np.any(weights > 0):
            raise ValueError(f"No valid sky noise estimate for detector {d}")
    else:
        metric = string2func(setup.sky_combine_metric)
        weights = None

    # Collapse cube
    collapsed = cube.flatten(metric=metric, axis=0, weights=weights)

    # Create header with sky measurements
    hdr = fits.Header()
    for cidx, bb in enumerate(bkg):
        sky_val = float(np.round(bb, 2)) if np.isfinite(bb) else -1.0
        noise_val = (
            float(np.round(bkg_std[cidx], 2)) if np.isfinite(bkg_std[cidx]) else -1.0
        )
        mjd_val = (
            float(np.round(files.mjd[cidx], 6))
            if np.isfinite(files.mjd[cidx])
            else -1.0
        )
        hdr.set(
            f"HIERARCH PYPE SKY MEAN {cidx}",
            value=sky_val,
            comment="Measured sky (ADU)",
        )
        hdr.set(
            f"HIERARCH PYPE SKY NOISE {cidx}",
            value=noise_val,
            comment="Measured sky noise (ADU)",
        )
        hdr.set(
            f"HIERARCH PYPE SKY MJD {cidx}",
            value=mjd_val,
            comment="MJD of measured sky",
        )

    return collapsed.astype(np.float32), hdr, bkg, bkg_std


def _apply_illumcorr_one_file(idx_file, files, illumcor, sourcemasks):
    """Apply the illumination correction to a single file and write to disk.

    Parameters
    ----------
    idx_file : int
        Index of the file to process.
    files : SkyImages
        Collection holding the input files.
    illumcor : MasterImages
        Matched illumination-correction masters (one per file).
    sourcemasks : MasterImages
        Matched source masks (one per file).

    """

    setup = files.setup
    log = logging.getLogger(__name__)

    # Create output path
    outpath = f"{setup.folders['illumcorr']}{files.names[idx_file]}.ic.fits"

    log.info(
        f"Processing file {idx_file + 1}/{files.n_files}: {os.path.basename(outpath)}"
    )

    # Check for ahead file
    path_ahead = files.paths_full[idx_file].replace(".fits", ".ahead")
    path_ahead_sf = outpath.replace(".fits", ".ahead")
    if not os.path.isfile(path_ahead):
        log.error(f"External header not found: {path_ahead}")
        raise ValueError("External header not found")

    # Check if the file is already there and skip if it is
    if (
        check_file_exists(file_path=outpath, silent=setup.silent)
        and not setup.overwrite
    ):
        # The SCAMP solution may be newer than the corrected image
        copy_file(path_ahead, path_ahead_sf)
        return

    # Read data
    cube_self = files.file2cube(file_index=idx_file)
    cube_flat = illumcor.file2cube(file_index=idx_file)
    cube_mask = sourcemasks.file2cube(file_index=idx_file)

    # Modify read noise, gain, and saturation keywords in headers
    data_headers = []
    for idx_hdr in range(len(files.headers_data[idx_file])):
        # Load current header
        hdr = files.headers_data[idx_file][idx_hdr]

        # Modification factor is mean for the current illumination correction
        mod = np.median(cube_flat[idx_hdr])

        # Add modification factor
        hdr.set(
            "HIERARCH PYPE IC FACTOR",
            value=np.round(mod, 3),
            comment="Median IC modification factor",
        )

        # Adapt keywords
        keywords = [setup.keywords.gain, setup.keywords.saturate]
        mod_func = [np.multiply, np.divide]
        for kw, func in zip(keywords, mod_func):
            # Read comment
            comment = files.headers_data[idx_file][idx_hdr].comments[kw]

            # First save old keyword
            hdr.set(
                f"HIERARCH PYPE BACKUP {kw}",
                value=hdr[kw],
                comment="Value before IC",
            )

            # Now add new keyword and delete old one
            hdr.set(
                kw,
                value=func(files.headers_data[idx_file][idx_hdr][kw], mod),
                comment=comment,
            )

        # Save headers
        data_headers.append(hdr)

    # Copy self for background mask
    cube_self_copy = cube_self.copy()
    cube_self_copy.apply_masks(sources=cube_mask)
    background = cube_self_copy.background(
        mesh_size=setup.ic_background_mesh_size, mesh_filtersize=3
    )[0]

    # Apply background
    cube_self -= background

    # Normalize
    cube_self /= cube_flat
    background /= np.median(cube_flat, axis=(1, 2))[:, np.newaxis, np.newaxis]

    # Add background back in
    cube_self += background

    # Write back to disk
    cube_self.write_mef(
        outpath,
        prime_header=files.headers_primary[idx_file],
        data_headers=data_headers,
    )
    # Copy aheader for swarping
    copy_file(path_ahead, path_ahead_sf)


class SkyImages(FitsImages):
    """Base class for on-sky FITS images with WCS, footprint, and SExtractor support."""

    # GAIN_KEY GAINREF for the full and class_star runs (tiles only)
    use_gainref = False
    # Full and class_star runs detect on the detection image D with its RMS map
    # (tools/detection.py; tiles only)
    dual_detection = False

    def __init__(self, setup, file_paths=None):
        super(SkyImages, self).__init__(setup=setup, file_paths=file_paths)

    # =========================================================================== #
    # Coordinates
    # =========================================================================== #
    _wcs = None

    @property
    def wcs(self):
        """
        Extracts WCS instances for all headers

        Returns
        -------
        List
            Nested list with WCS instances

        """

        # Check if already determined
        if self._wcs is not None:
            return self._wcs

        # Otherwise extract and return
        self._wcs = [[header2wcs(header=hdr) for hdr in h] for h in self.headers_data]
        return self._wcs

    _footprints = None

    @property
    def footprints(self):
        """Return footprints for all detectors of all files in instance."""
        if self._footprints is not None:
            return self._footprints

        self._footprints = [
            [SkyCoord(w.calc_footprint(), unit="deg") for w in ww] for ww in self.wcs
        ]
        return self._footprints

    _footprints_flat = None

    @property
    def footprints_flat(self):
        """Return flat"""
        if self._footprints_flat is not None:
            return self._footprints_flat

        self._footprints_flat = SkyCoord(flat_list(self.footprints))
        return self._footprints_flat

    def footprints_contain(self, skycoord: SkyCoord):
        """
        Test if the given skycoord is contained in the footprint of each WCS.

        Parameters
        ----------
        skycoord : SkyCoord
            The sky coordinate(s) to test.

        Returns
        -------
        List[List[bool]]
            Nested list of booleans, True if skycoord is inside the WCS footprint.
        """
        return [
            [wcs.footprint_contains(skycoord) for wcs in wcs_list]
            for wcs_list in self.wcs
        ]

    @property
    def centroid_all(self):
        """Spherical centroid of all detector footprints."""
        return centroid_sphere(skycoord=self.footprints_flat)

    @property
    def centers_detectors(self):
        """
        Computes the centers for each detector.

        Returns
        -------
        List
            List with WCS centers.

        """

        centers = []
        for ww in self.wcs:
            temp = []
            for w in ww:
                temp.append(
                    SkyCoord(
                        *w.wcs_pix2world(w._naxis[0] / 2, w._naxis[1] / 2, 0),  # noqa
                        unit="deg",
                    )
                )
            centers.append(temp)

        return centers

    # =========================================================================== #
    # Sextractor
    # =========================================================================== #
    def paths_source_tables(self, preset=""):
        """
        Path to sextractor tables for files in instance.

        Returns
        -------
        iterable
            List with table names.
        """

        if preset is None:
            preset = ""

        return [
            x.replace(".fits", f".{preset}.fits.tab").replace("..", ".")
            for x in self.paths_full
        ]

    @property
    def paths_sextractor(self):
        """Image arguments of SExtractor runs (the plain files)."""
        return self.paths_full

    @property
    def paths_sextractor_weights(self):
        """Weight images of SExtractor runs (the global master weights)."""
        return self.get_master_weight_global().paths_full

    @property
    def paths_saturation_maps(self):
        """Saturation map of each image (``<name>.satmap.fits``; FLAG_IMAGE of the
        'full' SExtractor runs)."""
        from vircampype.tools.satmap import saturation_map_path

        return [saturation_map_path(p) for p in self.paths_full]

    def sextractor(
        self,
        preset="scamp",
        silent=None,
        return_cmds=False,
        **kwargs,
    ):
        """
        Runs sextractor based on given presets.

        Parameters
        ----------
        preset : str
            Preset name.
        silent : bool, optional
            Can overrides setup on messaging.
        return_cmds : bool, optional
            Return list of sextractor shell commands instead of running them.

        """

        # Fetch log
        log = logging.getLogger(__name__)

        # Load Sextractor setup
        sxs = SextractorSetup(setup=self.setup)

        if silent is None:
            silent = self.setup.silent

        # Processing info
        print_header(
            header="SOURCE DETECTION",
            left=f"Running Sextractor with preset '{preset}' on {len(self)} files",
            right=None,
            silent=silent,
            logger=log,
        )
        tstart = time.time()

        # Check for existing files and collect indices of tables to create;
        # returned commands cover every file, in file order
        path_tables_clean = []
        indices_to_process = []
        for idx, pt in enumerate(self.paths_source_tables(preset=preset)):
            if not (return_cmds or self.setup.overwrite) and check_file_exists(
                file_path=pt, silent=silent
            ):
                continue
            path_tables_clean.append(pt)
            indices_to_process.append(idx)
        log.info(
            f"Source detection (preset '{preset}'): creating "
            f"{len(indices_to_process)}/{len(self)} catalogs "
            f"({len(self) - len(indices_to_process)} skipped as existing)"
        )

        # The tile's full and class_star runs use the gain at SExtractor's reference
        # weight (GAINREF, written by Pipeline.photometry_tile); a missing, non-finite
        # or non-positive card fails (SExtractor would silently use -GAIN 0)
        use_gainref = self.use_gainref and preset in ("full", "class_star")
        if use_gainref:
            from vircampype.tools.gainref import positive_card

            for i in indices_to_process:
                hdu = self.iter_data_hdu[i][0]
                positive_card(
                    fits.getheader(self.paths_full[i], hdu),
                    "GAINREF",
                    f"{self.paths_full[i]} [HDU {hdu}]",
                )

        # Set some common variables; class_star runs with the 'full' settings and
        # differs only in its outputs
        kwargs_yml = dict(
            path_yml=sxs.path_yml(preset="full" if preset == "class_star" else preset),
            filter_name=sxs.default_filter,
            parameters_name=sxs.path_param(preset=preset),
            gain_key="GAINREF" if use_gainref else self.setup.keywords.gain,
            satur_key=self.setup.keywords.saturate,
            back_size=self.setup.sex_back_size,
            back_filtersize=self.setup.sex_back_filtersize,
        )

        # Read setup based on preset
        if preset.lower() == "fwhm":
            ss = yml2config(
                skip=["catalog_name", "weight_image"],
                detect_thresh=self.setup.sex_fwhm_detect_thresh,
                analysis_thresh=self.setup.sex_fwhm_detect_thresh,
                **kwargs_yml,
            )
        elif preset.lower() in ["scamp", "psfex"]:
            ss = yml2config(skip=["catalog_name", "weight_image"], **kwargs_yml)
        elif preset == "class_star":
            ss = yml2config(
                skip=["catalog_name", "weight_image", "seeing_fwhm", "starnnw_name"],
                **kwargs_yml,
            )
        elif preset == "ic":
            ss = yml2config(
                skip=["catalog_name", "weight_image", "starnnw_name"]
                + list(kwargs.keys()),
                **kwargs_yml,
            )
        elif preset == "full":
            ss = yml2config(
                phot_apertures=",".join([str(ap) for ap in self.setup.apertures]),
                # FLAG_IMAGE/FLAG_TYPE (saturation map) and SEEING_FWHM (measured)
                # come per image below
                skip=["catalog_name", "weight_image", "starnnw_name"]
                + ["flag_image", "flag_type", "seeing_fwhm"]
                + list(kwargs.keys()),
                **kwargs_yml,
            )
        else:
            raise ValueError(f"Preset '{preset}' not supported")

        # Create temporary system file paths
        paths_tables_sex = [
            make_path_system_tempfile(
                prefix=f"{os.path.basename(pt)}_",
                suffix=".sex.cat",
                base_dir=self.setup.local_cache_dir,
            )
            for pt in path_tables_clean
        ]

        # Construct commands for source extraction. 'full' catalogs flag saturated
        # sources from the saturation map of each image (IMAFLAGS_ISO = the largest
        # number of saturated input exposures under a source) and use the measured
        # median FWHM of each image as SEEING_FWHM
        master_weight_paths = self.paths_sextractor_weights
        flag_args = {i: "" for i in indices_to_process}
        if preset == "full":
            for i in indices_to_process:
                path_map = self.paths_saturation_maps[i]
                if not os.path.isfile(path_map):
                    raise PipelineFileNotFoundError(
                        f"Saturation map not found: {path_map}", logger=log
                    )
                flag_args[i] = (
                    f"-FLAG_IMAGE {path_map} -FLAG_TYPE MAX "
                    f"-SEEING_FWHM {self._median_fwhm_arcsec(i):.3f} "
                )
        cmds = [
            (
                f"{sxs.bin} -c {sxs.default_config} {self.paths_sextractor[i]} "
                f"-STARNNW_NAME {sxs.default_nnw} "
                f"-CATALOG_NAME {catalog} "
                f"-WEIGHT_IMAGE {master_weight_paths[i]} {flag_args[i]}{ss}"
            )
            for i, catalog in zip(indices_to_process, paths_tables_sex)
        ]

        # Dual-image runs (tile full and class_star) detect on their own image
        dual = self.dual_detection and preset in ("full", "class_star")
        if dual and self.setup.sex_detection_image_path is not None:
            raise PipelineValueError(
                "sex_detection_image_path is not supported for tile catalogs "
                "(they detect on their own detection image)",
                logger=log,
            )

        # Check if there is a detection image available for each command
        # TODO: Check if this works
        if self.setup.sex_detection_image_path is not None:
            # Check if detection image exists
            if not os.path.isfile(self.setup.sex_detection_image_path):
                emsg = f"Detection image not found at {self.setup.sex_detection_image_path}"
                log.error(emsg)
                raise FileNotFoundError(emsg)

            # Add detection image to sextractor command
            for cmd_idx, i in enumerate(indices_to_process):
                cmds[cmd_idx] = cmds[cmd_idx].replace(
                    self.paths_sextractor[i],
                    f"{self.setup.sex_detection_image_path},{self.paths_sextractor[i]}",
                )

        # Add kwargs to commands
        for key, val in kwargs.items():
            for cmd_idx, _ in enumerate(cmds):
                try:
                    cmds[cmd_idx] += f" -{key.upper()} {val[cmd_idx]}"
                except IndexError:
                    cmds[cmd_idx] += f" -{key.upper()} {val}"

        # Dual-image runs: detection on D (with its RMS map), measurement on the
        # image; the dual options come last (later options win)
        if dual:
            from vircampype.tools.detection import dual_options

            if not return_cmds and indices_to_process:
                self._check_detection_images()
            for cmd_idx, i in enumerate(indices_to_process):
                if os.path.abspath(self.paths_full[i]) != os.path.abspath(
                    self.setup.path_coadd
                ):
                    raise PipelineValueError(
                        f"Dual-image detection is only set up for the tile "
                        f"{self.setup.path_coadd}, not {self.paths_full[i]}",
                        logger=log,
                    )
                image_arg = f" {self.paths_sextractor[i]} "
                cmds[cmd_idx] = cmds[cmd_idx].replace(
                    image_arg, f" {self.setup.path_coadd_det},{image_arg[1:]}", 1
                )
                cmds[cmd_idx] += " " + dual_options(
                    self.setup.path_coadd_det_rms, master_weight_paths[i]
                )

        # Return commands if set
        if return_cmds:
            return cmds

        # Run Sextractor, stamp headers, and publish atomically; clean up any
        # leftover temporary catalogs on failure.
        try:
            run_commands_shell_parallel(
                cmds=cmds,
                silent=True,
                n_jobs=self.setup.n_jobs_sex,
                label="Source detection",
                raise_on_error=True,
            )

            # Add some keywords to primary header
            for cat, i in zip(paths_tables_sex, indices_to_process):
                copy_keywords(
                    path_1=cat,
                    path_2=self.paths_full[i],
                    hdu_1=0,
                    hdu_2=0,
                    keywords=[
                        self.setup.keywords.object,
                        self.setup.keywords.filter_name,
                    ],
                )

            # Move temporary files to final location
            for temp_path, final_path in zip(paths_tables_sex, path_tables_clean):
                move_file(temp_path, final_path)
                remove_file(temp_path)
        finally:
            for temp_path in paths_tables_sex:
                remove_file(temp_path)

        # Report SExtractor memory overflows in the new 'full' catalogs
        if preset == "full":
            for path_cat in path_tables_clean:
                n_deblend, n_extract = count_overflow_flags(path_cat)
                if n_deblend > 0 or n_extract > 0:
                    log.warning(
                        f"SExtractor memory overflow in {path_cat}: {n_deblend} "
                        f"sources with FLAGS & 64 (deblending), {n_extract} with "
                        f"FLAGS & 128 (extraction)"
                    )

        # Print time
        if not silent:
            elapsed = time.time() - tstart
            print_message(
                message=f"\n-> Elapsed time: {elapsed:.2f}s",
                kind="okblue",
                end="\n",
                logger=log,
            )

        # Select return class based on preset
        from vircampype.fits.tables.sextractor import (
            AstrometricCalibratedSextractorCatalogs,
            SextractorCatalogs,
        )

        if preset.lower() in ["scamp", "class_star", "fwhm", "psfex"]:
            cls = SextractorCatalogs
        elif preset == "ic" or preset == "full":
            cls = AstrometricCalibratedSextractorCatalogs
        else:
            raise PipelineValueError(
                logger=log, message=f"Preset '{preset}' not supported"
            )

        # Return Table instance
        return cls(setup=self.setup, file_paths=self.paths_source_tables(preset=preset))

    def _check_detection_images(self):
        """Raise unless the detection image and RMS map of the tile exist (written by
        ``tools.detection.detection_images`` around the dual-image runs)."""
        for path in (self.setup.path_coadd_det, self.setup.path_coadd_det_rms):
            if not os.path.isfile(path):
                raise PipelineFileNotFoundError(
                    f"Detection image not found: {path} (dual-image runs need "
                    "tools.detection.detection_images)"
                )

    def _median_fwhm_pixels(self, idx_file) -> float:
        """Median stellar FWHM (px) of an image from its 'fwhm' preset catalog.

        Median FWHM_IMAGE of the cleaned sources (as in
        ``build_class_star_library``). Raises if the catalog is missing or has no
        clean sources.
        """
        from vircampype.fits.tables.sextractor import SextractorCatalogs

        path_cat = self.paths_source_tables(preset="fwhm")[idx_file]
        if not os.path.isfile(path_cat):
            raise PipelineFileNotFoundError(f"FWHM catalog not found: {path_cat}")
        tables = SextractorCatalogs(setup=self.setup, file_paths=[path_cat])
        fwhms = np.array(
            flat_list(
                [clean_source_table(t)["FWHM_IMAGE"] for t in tables.file2table(0)]
            )
        )
        if fwhms.size == 0:
            raise PipelineValueError(f"No clean sources in FWHM catalog {path_cat}")
        return float(np.median(fwhms))

    def _median_fwhm_arcsec(self, idx_file) -> float:
        """Median stellar FWHM (arcsec) of an image from its 'fwhm' preset catalog:
        ``_median_fwhm_pixels`` times the pixel scale from the WCS of the image's
        first data HDU (mean of both axes)."""
        from astropy.wcs.utils import proj_plane_pixel_scales

        fwhm = self._median_fwhm_pixels(idx_file)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(self.headers_data[idx_file][0])
        pixel_scale = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600
        return fwhm * pixel_scale

    def _winpos_sigmap_option(self, idx_file) -> str:
        """SExtractor option for the WIN window cap of a class_star run ("" = none).

        With ``sex_winpos_cap`` the tile's full catalogue is extracted with the map
        ``<coadd>.winsig.map.fits`` (``Pipeline._build_winsig_map``). The class-star
        catalogue of the tile must use the same map, so that its WIN positions equal
        the full catalogue's (``build_public_catalog`` matches them within 0.1 px).
        Stacks are extracted without the cap and get no map. Raises if the map is
        missing (``photometry_tile`` writes it and runs first).
        """
        if not self.setup.sex_winpos_cap:
            return ""
        if os.path.abspath(self.paths_full[idx_file]) != os.path.abspath(
            self.setup.path_coadd
        ):
            return ""
        path_map = self.setup.path_coadd.replace(".fits", ".winsig.map.fits")
        if not os.path.isfile(path_map):
            raise PipelineFileNotFoundError(
                f"Window cap: {path_map} not found (photometry_tile writes it; the "
                "tile classification needs the same map as the full catalogue)"
            )
        return f" -WINPOS_SIGMAP {path_map}"

    def build_class_star_library(self):
        """Train and apply a star/galaxy classifier from PSF and aperture photometry."""
        # Fetch log
        log = logging.getLogger(__name__)
        log.info(f"Building class star library for {self.n_files} files")

        # Processing info
        print_header(
            header="CLASSIFICATION", left="File", right=None, silent=self.setup.silent
        )
        tstart = time.time()

        # Run Sextractor with FWHM preset
        print_message(message="Building FWHM table...", end="")
        fwhm_catalogs = self.sextractor(preset="fwhm", silent=True)

        # Loop over files
        for idx_file in range(self.n_files):
            # Create output paths
            outpath = self.paths_full[idx_file].replace(".fits", ".cs.fits.tab")

            # Check if the file is already there and skip if it is
            if (
                check_file_exists(file_path=outpath, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                continue

            # Print processing info
            message_calibration(
                n_current=idx_file + 1,
                n_total=self.n_files,
                name=outpath,
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )

            # Read and clean current fwhm catalog
            fcs = [
                clean_source_table(x)
                for x in fwhm_catalogs.file2table(file_index=idx_file)
            ]

            # Get percentiles image quality measurements
            fwhms = np.array(flat_list([x["FWHM_IMAGE"] for x in fcs]))
            fwhm_percentiles = np.percentile(fwhms, [0.5, 99.5])
            fwhm_lo = round_decimals_down(
                fwhm_percentiles[0] * self.setup.coadd_pixel_scale, decimals=3
            )
            fwhm_hi = round_decimals_up(
                fwhm_percentiles[1] * self.setup.coadd_pixel_scale, decimals=3
            )

            # Determine FWHM range
            n_seeing = self.setup.classification_n_seeing
            fwhm_range = np.around(
                np.linspace(fwhm_lo - 0.05, fwhm_hi + 0.05, n_seeing), decimals=3
            )
            step_size = (fwhm_range[-1] - fwhm_range[0]) / (n_seeing - 1)
            if step_size > self.setup.classification_seeing_step_warn:
                log.warning(
                    f"CLASS_STAR FWHM step size {step_size:.3f} arcsec "
                    f"exceeds {self.setup.classification_seeing_step_warn} arcsec "
                    f"(range {fwhm_range[0]:.3f}-{fwhm_range[-1]:.3f} arcsec)"
                )

            # Build comma-separated FWHM string for multi-seeing mode
            fwhm_str = ",".join(f"{f:0.3f}" for f in fwhm_range)

            # Get SExtractor command for this file (no seeing_fwhm kwarg — it's
            # skipped for the class_star run, so we append it manually.
            # We can't use kwargs because strings support indexing without raising
            # IndexError, breaking the try/except pattern in sextractor().)
            cmd = self.sextractor(
                preset="class_star",
                return_cmds=True,
                silent=True,
            )[idx_file]
            # Image argument (optionally "detection,measurement") must be this file
            image_arg = cmd.split(" -STARNNW_NAME ")[0].rsplit(" ", 1)[-1]
            if image_arg.split(",")[-1] != self.paths_sextractor[idx_file]:
                raise PipelineValueError(
                    f"class_star command is not for file {idx_file}"
                )
            cmd += f" -SEEING_FWHM {fwhm_str}"
            # Same WIN window cap as the full catalogue (WIN positions must match)
            cmd += self._winpos_sigmap_option(idx_file)
            # Same detection image as the full catalogue (dual-image runs)
            if self.dual_detection:
                self._check_detection_images()

            # Extract catalog path from command and run (always clean up temp cat)
            catalog_path = cmd.split("-CATALOG_NAME ")[1].split(" ")[0]
            try:
                run_command_shell(cmd=cmd, silent=True, raise_on_error=True)

                # Read single catalog, split 2D CLASS_STAR vector into columns
                tables_out = []
                with fits.open(catalog_path) as hdul_cat:
                    for hdu_idx in range(2, len(hdul_cat), 2):
                        cat_data = Table.read(catalog_path, hdu=hdu_idx)
                        t = Table()
                        t["XWIN_IMAGE"] = cat_data["XWIN_IMAGE"]
                        t["YWIN_IMAGE"] = cat_data["YWIN_IMAGE"]

                        # CLASS_STAR is now shape (nobj, nseeing)
                        class_star = np.array(cat_data["CLASS_STAR"])
                        if class_star.ndim == 1:
                            class_star = class_star[:, np.newaxis]

                        if class_star.shape[1] != len(fwhm_range):
                            raise PipelineError(
                                logger=log,
                                message=(
                                    f"CLASS_STAR has {class_star.shape[1]} columns, "
                                    f"expected {len(fwhm_range)}. The installed "
                                    f"SExtractor binary does not support multi-seeing "
                                    f"CLASS_STAR. Install the modified version from "
                                    f"github.com/smeingast/sextractor "
                                    f"(branch feature/multi-seeing-class-star)."
                                ),
                            )

                        for idx_fwhm, fwhm_val in enumerate(fwhm_range):
                            t[f"CLASS_STAR_{fwhm_val:5.3f}"] = class_star[:, idx_fwhm]

                        tables_out.append(t)

                # Make FITS table
                header_prime = fits.Header()
                for fidx in range(len(fwhm_range)):
                    add_float_to_header(
                        header=header_prime,
                        key=f"HIERARCH PYPE CS FWHM {fidx + 1}",
                        value=fwhm_range[fidx],
                    )
                hdul = fits.HDUList(hdus=[fits.PrimaryHDU(header=header_prime)])
                for t in tables_out:
                    hdul.append(fits.BinTableHDU(t))
                hdul.writeto(outpath, overwrite=True)
            finally:
                remove_file(filepath=catalog_path)

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def build_master_psf(self, preset):
        """Build master PSF model via PSFEx (not yet implemented)."""
        raise NotImplementedError
        # Run Sextractor with PSFEX preset
        # sources_psfex = self.sextractor(preset="psfex")

        # Run PSFEX
        # sources_psfex.psfex(preset=preset)

    def apply_illumination_correction(self):
        """Applies illumination correction to images."""

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(f"Applying illumination correction to {self.n_files} files")

        # Processing info
        print_header(
            header="APPLYING ILLUMINATION CORRECTION", silent=self.setup.silent
        )
        tstart = time.time()

        # Fetch illumination correction for each image
        illumcor = self.get_master_illumination_correction()
        sourcemasks = self.get_master_source_mask()

        # Warm the shared lazy caches (headers/dtypes) so the worker threads
        # only ever read them.
        for collection in (self, illumcor, sourcemasks):
            collection.headers_data, collection.dtypes  # noqa: B018

        # Process files in parallel (threads backend: numpy releases the GIL,
        # FITS I/O serializes). Progress bar driven from this (main) thread.
        from vircampype.pipeline.progress import track

        results = Parallel(
            n_jobs=self.setup.n_jobs_basic,
            prefer="threads",
            return_as="generator_unordered",
        )(
            delayed(_apply_illumcorr_one_file)(idx_file, self, illumcor, sourcemasks)
            for idx_file in range(self.n_files)
        )
        bar_label = None if self.setup.silent else "Illumination correction"
        with track(bar_label, self.n_files) as advance:
            for _ in results:
                advance()

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )


def _process_one_basic_file(
    idx_file,
    files,
    master_gain,
    master_dark,
    master_linearity,
    master_flat,
    dark_cache,
    flat_cache,
):
    """Process a single raw science file through basic calibration and write to disk."""
    setup = files.setup
    log = logging.getLogger(__name__)

    # Create output path
    outpath = (
        f"{setup.folders['processed_basic']}{files.names[idx_file]}.proc.basic.fits"
    )

    log.info(
        f"Processing file {idx_file + 1}/{files.n_files}: {os.path.basename(outpath)}"
    )

    # Skip if already done
    if (
        check_file_exists(file_path=outpath, silent=setup.silent)
        and not setup.overwrite
    ):
        return

    # Read science file into cube
    cube = files.file2cube(file_index=idx_file, hdu_index=None, dtype=np.float32)

    # Fetch calibration data from pre-populated caches (read-only, thread-safe)
    dark = dark_cache[master_dark.paths_full[idx_file]]

    # Linearity coefficients are already loaded in memory — no I/O
    lcff = master_linearity.file2coeff(file_index=idx_file)

    # Norm to NDIT=1 (each DIT starts from a fresh reset in DCR mode, so
    # non-linearity is at the per-DIT level; normalise first so the signal
    # level matches the NDIT=1 linearity calibration frames)
    cube.normalize(norm=files.ndit[idx_file])

    # Linearize (use DIT, not DIT×NDIT: after NDIT normalisation the signal
    # represents one DIT integration, matching the NDIT=1 calibration frames;
    # the reset-overhead factor kk = 1.0011/DIT is only correct at the
    # per-DIT level)
    cube.linearize(coeff=lcff, texptime=files.dit[idx_file])

    # Subtract dark
    cube -= dark

    # Divide by flat if set
    if setup.flat_type == "twilight":
        cube /= flat_cache[master_flat.paths_full[idx_file]]
    elif setup.flat_type != "sky":
        raise PipelineValueError(f"Unsupported flat_type: '{setup.flat_type}'")

    # Add file info to main header
    phdr = files.headers_primary[idx_file].copy()
    phdr.set(setup.keywords.object, value=setup.name, comment="Target designation")
    phdr.set(
        "DARKFILE", value=master_dark.basenames[idx_file], comment="Dark file name"
    )
    phdr.set(
        "LINFILE",
        value=master_linearity.basenames[idx_file],
        comment="Linearity file name",
    )
    phdr.set("FILTER", value=files.passband[idx_file], comment="Filter name")

    # Add setup to header
    setup.add_setup_to_header(header=phdr)

    # Copy data headers
    hdrs_data = [
        files.headers_data[idx_file][idx_hdu].copy()
        for idx_hdu in range(len(files.iter_data_hdu[idx_file]))
    ]

    # Fix headers
    if setup.fix_vircam_headers:
        fix_vircam_headers(prime_header=phdr, data_headers=hdrs_data)

    # Add stuff to data headers
    for idx_hdu, dhdr in enumerate(hdrs_data):
        gain = master_gain.gain[idx_file][idx_hdu] * files.ndit_norm[idx_file]
        rdnoise = master_gain.rdnoise[idx_file][idx_hdu] * np.sqrt(
            files.ndit_norm[idx_file]
        )

        # Grab other parameters
        offseti, noffsets, chipid = (
            phdr["OFFSET_I"],
            phdr["NOFFSETS"],
            dhdr["HIERARCH ESO DET CHIP NO"],
        )
        photstab = offseti + noffsets * (chipid - 1)
        dextinct = get_default_extinction(passband=files.passband[idx_file])

        # Saturation level in the units of the processed data. The presets are
        # full-well levels (raw ADU). The charge collected during the reset-read
        # overhead (1.0011 s) is in the well but removed by CDS, so a pixel
        # saturates at a raw level of preset * DIT / (DIT + 1.0011) (DIT 2 s: 0.67,
        # 5 s: 0.83). At short DIT the linearity model can also turn over below
        # that; pixels above the turnover are clamped to 65535. The lower of the
        # two, with a 3 % margin, goes through the same linearisation as the data
        # (smallest value over the readout channels) and is divided by the
        # detector's median flat. Falls back to the scaled preset if the inversion
        # fails or clamps in all channels. The sky level is subtracted later in
        # process_raw_final.
        dit = float(files.dit[idx_file])
        sat_raw = float(setup.saturation_levels[idx_hdu]) * dit / (dit + 1.0011)
        cff = lcff[idx_hdu]
        cff = cff if isinstance(cff[0], list) else [cff]
        sat_vals = [
            linearize_data(
                data=np.array(
                    [0.97 * min(sat_raw, linearity_turnover(c, dit, 1.0011))]
                ),
                coeff=np.asarray(c, dtype=float),
                texptime=dit,
                reset_read_overhead=1.0011,
            )[0]
            for c in cff
        ]
        sat_vals = [v for v in sat_vals if np.isfinite(v) and v < 65535.0]
        sat_lin = min(sat_vals) if sat_vals else 0.97 * sat_raw
        if setup.flat_type == "twilight":
            flat_plane = flat_cache[master_flat.paths_full[idx_file]].cube[idx_hdu]
            flat_med = float(np.nanmedian(flat_plane))
            if np.isfinite(flat_med) and flat_med > 0:
                sat_lin /= flat_med
                gain *= flat_med

        # Add stuff to header
        dhdr.set(setup.keywords.gain, value=np.round(gain, 3), comment="Gain (e-/ADU)")
        dhdr.set(
            setup.keywords.rdnoise,
            value=np.round(rdnoise, 3),
            comment="Read noise (e-)",
        )
        dhdr.set(
            setup.keywords.saturate,
            value=np.round(sat_lin, 3),
            comment="Saturation level (ADU)",
        )
        dhdr.set("NOFFSETS", value=noffsets, comment="Total number of offsets")
        dhdr.set("OFFSET_I", value=offseti, comment="Current offset iteration")
        dhdr.set(
            "NJITTER", value=phdr["NJITTER"], comment="Total number of jitter positions"
        )
        dhdr.set("JITTER_I", value=phdr["JITTER_I"], comment="Current jitter iteration")
        dhdr.set("PHOTSTAB", value=photstab, comment="Photometric stability ID")
        dhdr.set(
            "SCMPPHOT", value=offseti, comment="Photometric stability ID for Scamp"
        )
        dhdr.set(
            setup.keywords.filter_name,
            value=files.passband[idx_file],
            comment="Filter name",
        )
        dhdr.set("FILTER", value=files.passband[idx_file], comment="Filter name")
        dhdr.set("DEXTINCT", value=dextinct, comment="Default extinction (mag)")

        # Add Airmass
        if setup.set_airmass:
            airmass = get_airmass_from_header(
                header=dhdr, time=dhdr[setup.keywords.date_ut]
            )
            dhdr.set(
                setup.keywords.airmass,
                value=airmass,
                comment="Airmass at time of observation",
            )

    # Write to disk
    cube.write_mef(
        path=outpath, prime_header=phdr, data_headers=hdrs_data, dtype="float32"
    )


class SkyImagesRaw(SkyImages):
    """Raw (unprocessed) sky images before any calibration."""

    def __init__(self, setup, file_paths=None):
        super(SkyImagesRaw, self).__init__(setup=setup, file_paths=file_paths)

    def process_raw_basic(self):
        """Apply dark, flat, linearity, and gain corrections to raw frames."""
        # Processing info
        print_header(
            header="BASIC RAW PROCESSING", right=None, silent=self.setup.silent
        )

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(f"Processing {self.n_files} basic raw files")
        tstart = time.time()

        # Fetch the Masterfiles
        master_gain = self.get_master_gain()
        master_dark = self.get_master_dark(ignore_dit=False)
        master_linearity = self.get_master_linearity()
        master_flat = None
        if self.setup.flat_type == "twilight":
            master_flat = self.get_master_twilight_flat()

        # Pre-populate calibration caches before the parallel section so that
        # all worker threads access them read-only (no locking required).
        dark_cache: dict = {}
        flat_cache: dict = {}
        for idx_file in range(self.n_files):
            dark_path = master_dark.paths_full[idx_file]
            if dark_path not in dark_cache:
                dark_cache[dark_path] = master_dark.file2cube(
                    file_index=idx_file, dtype=np.float32
                )
            if self.setup.flat_type == "twilight":
                flat_path = master_flat.paths_full[idx_file]
                if flat_path not in flat_cache:
                    flat_cache[flat_path] = master_flat.file2cube(
                        file_index=idx_file, dtype=np.float32
                    )

        # Pre-warm lazy cached properties before worker threads start
        _ = (
            self.headers_primary,
            self.headers_data,
            self.iter_data_hdu,
            self.dit,
            self.ndit,
            self.ndit_norm,
            self.passband,
            master_gain.gain,
            master_gain.rdnoise,
            master_linearity.coeff,
            master_linearity.iter_data_hdu,
            master_dark.basenames,
            master_linearity.basenames,
        )

        # Process files in parallel (threads backend: FITS I/O releases the GIL).
        # Progress bar driven from the main thread (a live bar can't be drawn off it).
        from vircampype.pipeline.progress import track

        results = Parallel(
            n_jobs=self.setup.n_jobs_basic,
            prefer="threads",
            return_as="generator_unordered",
        )(
            delayed(_process_one_basic_file)(
                idx_file,
                self,
                master_gain,
                master_dark,
                master_linearity,
                master_flat,
                dark_cache,
                flat_cache,
            )
            for idx_file in range(self.n_files)
        )
        bar_label = None if self.setup.silent else "Basic processing"
        with track(bar_label, self.n_files) as advance:
            for _ in results:
                advance()

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )


class SkyImagesRawScience(SkyImagesRaw):
    def __init__(self, setup, file_paths=None):
        super(SkyImagesRawScience, self).__init__(setup=setup, file_paths=file_paths)


class SkyImagesRawOffset(SkyImagesRaw):
    def __init__(self, setup, file_paths=None):
        super(SkyImagesRawOffset, self).__init__(setup=setup, file_paths=file_paths)


class SkyImagesRawStd(SkyImagesRaw):
    def __init__(self, setup, file_paths=None):
        super(SkyImagesRawStd, self).__init__(setup=setup, file_paths=file_paths)


class SkyImagesProcessed(SkyImages):
    """Basic-processed sky images ready for sky subtraction and calibration."""

    def __init__(self, setup, file_paths=None):
        super(SkyImagesProcessed, self).__init__(setup=setup, file_paths=file_paths)

    def __build_additional_masks(self) -> dict:
        # Fetch log
        log = logging.getLogger(__name__)
        log.info(f"Building additional source masks for {self.n_files} files")

        # Create empty mask list for any additional masks
        additional_masks = dict(ra=[], dec=[], size=[])

        # Load positions and magnitudes of bright sources from master photometry
        master_phot = self.get_master_photometry()
        if self.setup.mask_2mass_sources:
            log.info(f"Adding 2MASS source masks")
            log.info(f"Lower magnitude limit: {self.setup.mask_2mass_sources_bright}")
            log.info(f"Upper magnitude limit: {self.setup.mask_2mass_sources_faint}")
            mag_master = master_phot.mag(passband=self.passband[0])[0][0]
            bright = (mag_master > self.setup.mask_2mass_sources_bright) & (
                mag_master < self.setup.mask_2mass_sources_faint
            )
            mag_bright = mag_master[bright]
            log.info(f"Adding {len(mag_bright)} bright sources to masks")
            additional_masks["ra"].extend(list(master_phot.ra[0][0][bright]))
            additional_masks["dec"].extend(list(master_phot.dec[0][0][bright]))
            additional_masks["size"].extend(
                [int(x) for x in SourceMasks.interp_2mass_size()(mag_bright)]
            )

        if self.setup.mask_bright_galaxies:
            # Load bright galaxy catalog
            log.info(f"Adding bright galaxies to source masks")
            bright_galaxies = SourceMasks.bright_galaxies()
            log.info(f"Found {len(bright_galaxies)} bright galaxies in catalog")
            sc_galaxies = SkyCoord([bg.center for bg in bright_galaxies])

            # Check which ones in footprint
            log.info("Checking which galaxies are in image footprints")
            in_footprints = self.footprints_contain(skycoord=sc_galaxies)
            in_footprints = np.array(in_footprints)
            contained_any = np.any(in_footprints, axis=(0, 1))
            indices = np.where(contained_any)[0]
            log.info(f"Found {len(indices)} galaxies in image footprints")

            """ 
            I do not check if other masks intersect the image footprints, 
            since at present, masks are applied to any part of the image they cover, 
            even if the source lies near the edge. For galaxies, this intersection 
            check is intentionally omitted here as it later takes too long.
            """

            # Save if any remain
            if len(indices) > 0:
                bright_galaxies = bright_galaxies[indices]
                additional_masks["ra"].extend(bright_galaxies.ra_deg)
                additional_masks["dec"].extend(bright_galaxies.dec_deg)
                # size_pix (not size_deg): disk() takes a pixel radius, like the
                # 2MASS and manual-mask paths.
                additional_masks["size"].extend(bright_galaxies.size_pix())

        # Add manual source masks
        if self.setup.additional_source_masks is not None:
            log.info(f"Adding manual source masks")
            log.info(
                f"Number of additional masks: {len(self.setup.additional_source_masks)}"
            )
            additional_masks["ra"].extend(self.setup.additional_source_masks.ra_deg)
            additional_masks["dec"].extend(self.setup.additional_source_masks.dec_deg)
            additional_masks["size"].extend(
                self.setup.additional_source_masks.size_pix()
            )

        log.info(f"Total number of additional masks: {len(additional_masks['ra'])}")
        return additional_masks

    def build_master_source_mask(self):
        """Detect and combine source masks for sky subtraction."""
        # Processing info
        print_header(
            header="MASTER-SOURCEMASK",
            right=None,
            silent=self.setup.silent,
        )

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(f"Building source masks for {self.n_files} files")
        tstart = time.time()

        self.check_compatibility(
            n_files_min=self.setup.source_masks_n_min, n_hdu_max=1, n_filter_max=1
        )

        # Fetch master BPM
        master_bpm = self.get_master_bpm()
        log.info(f"Master BPM: {master_bpm.basenames[0]}")

        # Build additional source masks
        additional_masks = self.__build_additional_masks()
        log.info(f"Additional mask sources: {len(additional_masks['ra'])}")

        # Construct final output names
        outpaths = [
            self.setup.folders["master_object"]
            + f"MASTER-SOURCE-MASK.{self.mjd[i]:0.6f}.FIL_{self.passband[i]}.fits"
            for i in range(self.n_files)
        ]
        if len(set(outpaths)) != len(outpaths):
            raise PipelineValueError(
                "Duplicate MASTER-SOURCE-MASK output paths detected "
                "(colliding MJD/filter)",
                logger=log,
            )

        # Check if all files exist and return if they do
        if (
            all(
                [
                    check_file_exists(file_path=oo, silent=self.setup.silent)
                    for oo in outpaths
                ]
            )
            and not self.setup.overwrite
        ):
            print_elapsed(tstart, logger=log)
            return

        detectors = self.iter_data_hdu[0]
        n_detectors = len(detectors)

        # Per-detector mask results held in memory for direct assembly
        detector_masks: list[np.ndarray | None] = [None] * n_detectors

        for idx_d, d in enumerate(detectors):
            # Print processing info
            message_calibration(
                n_current=d,
                n_total=n_detectors,
                name=f"Detector {d:02d}",
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )
            log.info(f"Processing detector {d}/{max(detectors)}")

            # Get data
            cube_raw = self.hdu2cube(hdu_index=d, dtype=np.float32)
            bpm = master_bpm.hdu2cube(hdu_index=d, dtype=bool)

            # Instantiate empty additional masks
            mask_additional = ImageCube(
                cube=np.full_like(cube_raw.cube, fill_value=False, dtype=bool),
                setup=self.setup,
            )

            # Loop over files and keep only sources that appear on at least one image
            for idx_file in range(self.n_files):
                ww = self.wcs[idx_file][d - 1]
                mxx, myy = ww.wcs_world2pix(
                    additional_masks["ra"], additional_masks["dec"], 0
                )
                # remove those that are too far away from edges
                naxis1 = self.headers_data[idx_file][d - 1]["NAXIS1"]
                naxis2 = self.headers_data[idx_file][d - 1]["NAXIS2"]
                sizes = np.asarray(additional_masks["size"], dtype=float)
                keep = (
                    np.isfinite(mxx)
                    & np.isfinite(myy)
                    & np.isfinite(sizes)
                    & (sizes > 0)
                    & (mxx > -sizes)
                    & (myy > -sizes)
                    & (mxx < naxis1 + sizes)
                    & (myy < naxis2 + sizes)
                )
                for sx, sy, ss in zip(mxx[keep], myy[keep], sizes[keep]):
                    aa, bb = disk((sy, sx), ss, shape=(naxis2, naxis1))
                    mask_additional.cube[idx_file][aa, bb] = True

            # Preprocessing: mask, background, flat/sky, outliers, destripe.
            # cube_raw is not used again after this point, so consume it as
            # the masked working copy instead of allocating a third cube.
            cube_raw_temp = cube_raw.copy()
            cube_masked = cube_raw

            # Apply BPM and additional masks
            cube_masked.apply_masks(bpm=bpm)
            cube_masked.apply_masks(sources=mask_additional)

            # Determine background level
            sky_scale, sky_std = cube_masked.background_planes()

            # Scale to same background level
            cube_masked.scale_planes(1 / sky_scale)

            # Collapse cube to median
            sky_median = cube_masked.flatten(metric=np.nanmedian, axis=0)

            # Depending on setup, use as flat or subtract background
            with warnings.catch_warnings():
                warnings.filterwarnings(action="ignore", category=RuntimeWarning)
                if self.setup.flat_type == "twilight":
                    cube_raw_temp -= sky_scale[:, np.newaxis, np.newaxis] * (
                        sky_median - 1
                    )
                elif self.setup.flat_type == "sky":
                    cube_raw_temp /= sky_median
                else:
                    raise PipelineValueError(
                        f"Unsupported flat_type: '{self.setup.flat_type}'",
                        logger=log,
                    )

            # Add extreme outliers to additional masks
            # TODO: Fix this for twilight mode
            mask_additional.cube += (
                cube_raw_temp.cube
                < sky_scale[:, np.newaxis, np.newaxis]
                - self.setup.source_mask_outlier_sigma
                * sky_std[:, np.newaxis, np.newaxis]
            )

            # Destripe if enabled
            if self.setup.source_masks_destripe:
                cube_raw_temp.destripe(masks=mask_additional)

            # Source detection (BPM pixels are NaN in the detection input)
            cube_raw_temp.apply_masks(bpm=bpm)
            mask_sources = cube_raw_temp.build_source_masks()

            if self.setup.source_mask_closing:
                for pidx, plane in enumerate(mask_sources):
                    mask_sources.cube[pidx] = binary_closing(
                        plane,
                        structure=footprint_rectangle(
                            (
                                self.setup.source_masks_closing_size,
                                self.setup.source_masks_closing_size,
                            )
                        ),
                        iterations=self.setup.source_masks_closing_iter,
                    )

            # QC: detections fixed on the detector (or nebulosity filling it)
            frac_always = always_masked_fraction(
                mask_sources.cube, bpm=bpm.cube.any(axis=0)
            )
            msg = (
                f"Detector {d}: {100 * frac_always:.2f} % of the pixels are masked "
                f"in >= 80 % of the frames"
            )
            if frac_always > 0.01:
                log.warning(msg)
            else:
                log.info(msg)

            mask_sources += mask_additional
            detector_masks[idx_d] = mask_sources.cube.astype(np.uint8)

            # Free heavy float32 cubes
            del cube_masked, cube_raw_temp, cube_raw
            gc.collect()

        # ---- Write final output files directly ----
        for idx_file, outpath in enumerate(outpaths):
            if (
                check_file_exists(file_path=outpath, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                continue

            # Assemble one plane per detector for this file (transpose from
            # detector-major to file-major layout)
            planes = np.array(
                [detector_masks[idx_d][idx_file] for idx_d in range(n_detectors)]
            )

            cards = make_cards(
                keywords=[
                    self.setup.keywords.date_mjd,
                    self.setup.keywords.date_ut,
                    self.setup.keywords.object,
                ],
                values=[
                    self.mjd[idx_file],
                    self.time_obs[idx_file],
                    "MASTER-SOURCE-MASK",
                ],
            )
            prime_header = fits.Header(cards=cards)

            ImageCube(cube=planes, setup=self.setup).write_mef(
                path=outpath,
                prime_header=prime_header,
                dtype=np.uint8,
                overwrite=True,
            )
            # Retire superseded legacy 4-decimal mask for this exposure if present
            legacy_outpath = (
                self.setup.folders["master_object"]
                + f"MASTER-SOURCE-MASK.{self.mjd[idx_file]:0.4f}.FIL_{self.passband[idx_file]}.fits"
            )
            if legacy_outpath != outpath and os.path.isfile(legacy_outpath):
                try:
                    legacy_mjd = fits.getval(
                        legacy_outpath, self.setup.keywords.date_mjd, ext=0
                    )
                    if abs(float(legacy_mjd) - float(self.mjd[idx_file])) < 1e-9:
                        os.remove(legacy_outpath)
                except (OSError, KeyError, ValueError):
                    pass

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def build_master_photometry(self):
        """Download and store 2MASS photometric reference catalog."""
        # Processing info
        print_header(header="MASTER-PHOTOMETRY", right=None, silent=self.setup.silent)

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(f"Building master photometry catalog for {self.n_files} files")
        tstart = time.time()

        # Construct outpath
        outpath = self.setup.folders["master_object"] + "MASTER-PHOTOMETRY.fits.tab"
        log.info(f"Output path: {outpath}")

        # Check if the file is already there and skip if it is
        if (
            not check_file_exists(file_path=outpath, silent=self.setup.silent)
            or self.setup.overwrite
        ):
            # Print processing info
            message_calibration(
                n_current=1,
                n_total=1,
                name=outpath,
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )

            # Determine size to download
            radius = self.setup.catalog_download_radius_factor * np.max(
                self.footprints_flat.separation(self.centroid_all).degree
            )
            log.info(f"Download query radius: {radius:.3f} deg")

            # Get catalog (local cutout or download)
            if self.setup.phot_reference_catalog.lower() == "2mass":
                if self.setup.local_2mass_catalog is not None:
                    log.info(
                        f"Cutting out 2MASS sources from local catalog: "
                        f"{self.setup.local_2mass_catalog}"
                    )
                    table = cutout_2mass(
                        path=self.setup.local_2mass_catalog,
                        skycoord=self.centroid_all,
                        radius=radius,
                    )
                    log.info(f"Extracted {len(table)} sources from local catalog")
                else:
                    log.info("Downloading 2MASS catalog")
                    table = download_2mass(skycoord=self.centroid_all, radius=radius)
                    log.info(f"Downloaded {len(table)} sources")
            else:
                raise ValueError(
                    f"Catalog '{self.setup.phot_reference_catalog}' not supported"
                )

            # Save catalog
            table.write(outpath, format="fits", overwrite=True)
            log.info(f"Catalog saved to {outpath}")

            # Add object info to primary header
            add_key_primary_hdu(
                path=outpath, key=self.setup.keywords.object, value="MASTER-PHOTOMETRY"
            )

        else:
            log.info("File already exists, skipping")

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def build_master_astrometry(self):
        """Build the Gaia DR4 astrometric reference catalog (ESA CDN or local bulk tables)."""
        # Processing info
        print_header(header="MASTER-ASTROMETRY", right=None, silent=self.setup.silent)

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(f"Building master astrometry catalog for {self.n_files} files")
        tstart = time.time()

        # Construct outpath
        outpath = self.setup.folders["master_object"] + "MASTER-ASTROMETRY.fits.tab"
        log.info(f"Output path: {outpath}")

        # Check if the file is already there and skip if it is
        if (
            not check_file_exists(file_path=outpath, silent=self.setup.silent)
            or self.setup.overwrite
        ):
            # Print processing info
            message_calibration(
                n_current=1,
                n_total=1,
                name=outpath,
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )

            # Determine radius of the cone
            radius = self.setup.catalog_download_radius_factor * np.max(
                self.footprints_flat.separation(self.centroid_all).degree
            )
            log.info(f"Gaia cone radius: {radius:.3f} deg")

            # Read the cone (local bulk tables if set, else online from ESA DR4 CDN)
            # and select reference stars (NSS rows are dropped)
            table = gaiatools.load_gaia_cone(
                root=self.setup.local_gaia_catalog,
                skycoord=self.centroid_all,
                radius=radius,
            )
            table, _ = gaiatools.select_gaia_references(
                table, ruwe_max=self.setup.gaia_ruwe_max, ipd_max=gaiatools.IPD_MAX
            )

            # Epochs: Gaia ref_epoch (Julian year, unique after the cut); the output
            # epoch is a decimal year, the pipeline convention of EPOCH
            epoch_in = float(table["ref_epoch"][0])
            if self.setup.warp_gaia:
                epoch_out = self.epoch_mean
            else:
                epoch_out = Time(epoch_in, format="jyear").utc.decimalyear
            log.info(f"Gaia epoch: J{epoch_in}, output epoch: {epoch_out:.4f}")

            # Write to a temporary file with all cards, then move it into place, so
            # that an interrupted run never leaves an incomplete master
            path_part = f"{outpath}.part"
            cards = [
                ("EPOCH", epoch_out, "Catalog epoch (decimal year)"),
                ("GAIAEP", epoch_in, "Gaia reference epoch (Julian year)"),
                *gaiatools.gaia_cards(self.setup.gaia_ruwe_max),
                (self.setup.keywords.object, "MASTER-ASTROMETRY", None),
            ]
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")
                    make_gaia_refcat(
                        table_in=table,
                        path_ldac_out=path_part,
                        epoch_in=epoch_in,
                        epoch_out=epoch_out if self.setup.warp_gaia else None,
                        cache_dir=self.setup.local_cache_dir,
                    )
                with fits.open(path_part, mode="update") as hdul:
                    for key, value, comment in cards:
                        hdul[0].header[key] = (value, comment)
                os.replace(path_part, outpath)
            finally:
                if os.path.exists(path_part):
                    os.remove(path_part)
            log.info(f"Gaia reference catalog saved to {outpath}")

        else:
            # Reuse only a complete master made with this run's Gaia reference
            header = fits.getheader(outpath, 0)
            if header.get(self.setup.keywords.object) != "MASTER-ASTROMETRY":
                raise PipelineValueError(
                    f"'{outpath}' is not a complete master astrometry (no OBJECT = "
                    f"'MASTER-ASTROMETRY'). Delete it to rebuild it.",
                    logger=log,
                )
            gaiatools.check_gaia_cards(
                header, self.setup.gaia_ruwe_max, f"Master astrometry '{outpath}'"
            )
            log.info("File already exists, skipping")

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def build_master_sky(self):
        """
        Builds a sky frame from the given input data. After calibration and masking,
        the frames are normalized with their sky levels and then combined.

        """

        # Processing info
        print_header(header="MASTER-SKY", right=None, silent=self.setup.silent)

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(f"Building master sky from {self.n_files} files")
        tstart = time.time()

        # Split based on filter and interval
        split = self.split_keywords(keywords=[self.setup.keywords.filter_name])
        split = flat_list(
            [
                s.split_window(window=self.setup.sky_window, remove_duplicates=True)
                for s in split
            ]
        )

        # Remove too short entries
        split = prune_list(split, n_min=self.setup.sky_n_min)

        if len(split) == 0:
            raise ValueError("No suitable sequence found for sky images.")

        log.info(f"Number of sky groups: {len(split)}")

        # Now loop through separated files
        for files, fidx in zip(split, range(1, len(split) + 1)):  # type: SkyImages, int
            # Check sequence (at least n files, same nHDU, same NDIT, and same filter)
            files.check_compatibility(
                n_files_min=self.setup.sky_n_min, n_hdu_max=1, n_filter_max=1
            )

            # Create master name
            outpath = (
                f"{files.setup.folders['master_object']}MASTER-SKY."
                f"MJD_{files.mjd_mean:0.4f}."
                f"FIL_{files.passband[0]}.fits"
            )

            # Print processing info
            message_calibration(
                n_current=fidx,
                n_total=len(split),
                name=outpath,
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )

            # Check if the file is already there and skip if it is
            if (
                check_file_exists(file_path=outpath, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                continue

            # Fetch the Masterfiles
            master_bpm = files.get_master_bpm()
            master_mask = files.get_master_source_mask()

            # Pre-warm lazy cached properties before worker threads start
            _ = (
                files.headers,
                files.mjd,
                master_bpm.headers,
                master_mask.headers,
            )

            # Instantiate output
            master_cube = ImageCube(setup=self.setup, cube=None)

            # Process all detectors in parallel
            data_headers = []
            bkg_all, bkg_std_all = [], []
            # threads: FITS I/O + numpy cube ops, releases GIL
            results = Parallel(n_jobs=self.setup.n_jobs, prefer="threads")(
                delayed(_build_sky_detector)(
                    d, files, master_mask, master_bpm, self.setup
                )
                for d in files.iter_data_hdu[0]
            )

            # Reassemble results in detector order
            for collapsed, hdr, bkg, bkg_std in results:
                bkg_all.append(bkg)
                bkg_std_all.append(bkg_std)
                data_headers.append(hdr)
                master_cube.extend(data=collapsed)

            # Compute gain harmonization per exposure so sky brightness drifts
            # across exposures do not inflate flat_scale_std or bias flat_scale;
            # exclude unconverged mmm estimates (bkg_std <= 0 or non-finite).
            bkg_arr = np.asarray(bkg_all, dtype=float)
            bkg_std_arr = np.asarray(bkg_std_all, dtype=float)
            valid_sky = (
                np.isfinite(bkg_arr)
                & (bkg_arr > 0)
                & np.isfinite(bkg_std_arr)
                & (bkg_std_arr > 0)
            )
            bkg_clean = np.where(valid_sky, bkg_arr, np.nan)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                scale_exp = np.nanmedian(bkg_clean, axis=0)
                normed = bkg_clean / np.where(
                    np.isfinite(scale_exp) & (scale_exp > 0), scale_exp, np.nan
                )
                flat_scale_std = np.nanstd(normed, axis=1)
                flat_scale = np.nanmean(normed, axis=1)

            # Apply gain harmonization only for the sky flat path: the master sky is
            # used as a flat field (cube /= sky_norm), so flat_scale[d] must be baked
            # in to normalise inter-detector gains. For the twilight path the science
            # frames are already gain-harmonized by the twilight flat, so sky_norm must
            # have mean=1 per detector; applying flat_scale here would cause sky_level
            # (measured from the already gain-harmonized frame) to be multiplied by
            # flat_scale a second time, over-subtracting sky by a factor flat_scale[d].
            if self.setup.flat_type == "sky":
                if not np.all(np.isfinite(flat_scale) & (flat_scale > 0)):
                    raise PipelineValueError(
                        f"Invalid sky flat scale factors: {flat_scale}", logger=log
                    )
                master_cube.scale_planes(flat_scale)
            elif self.setup.flat_type != "twilight":
                raise PipelineValueError(
                    f"Unsupported flat_type: '{self.setup.flat_type}'", logger=log
                )

            # Mean flat field error
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                flat_err_raw = float(
                    np.round(100.0 * np.nanmean(flat_scale_std), decimals=2)
                )
            flat_err = flat_err_raw if np.isfinite(flat_err_raw) else -1.0
            log.info(f"Mean flat-field variation: {flat_err}%")

            # Create primary header
            hdr_prime = fits.Header()
            hdr_prime.set(keyword=self.setup.keywords.date_mjd, value=files.mjd_mean)
            hdr_prime.set(
                keyword=self.setup.keywords.date_ut, value=files.time_obs_mean.fits
            )
            hdr_prime.set(keyword=self.setup.keywords.object, value="MASTER-SKY")
            hdr_prime.set(self.setup.keywords.dit, value=files.dit[0])
            hdr_prime.set(self.setup.keywords.ndit, value=files.ndit[0])
            hdr_prime.set(self.setup.keywords.filter_name, value=files.passband[0])
            hdr_prime.set("HIERARCH PYPE N_FILES", value=len(files))
            hdr_prime.set("HIERARCH PYPE SKY FLATERR", value=flat_err)

            # Write to disk
            master_cube.write_mef(
                path=outpath, prime_header=hdr_prime, data_headers=data_headers
            )
            log.info(f"Written: {outpath}")

            # QC plot
            if self.setup.qc_plots:
                msky = MasterSky(setup=self.setup, file_paths=outpath)
                msky.qc_plot_sky(paths=None, axis_size=5)
                msky.qc_plot_sky_stability(paths=None, axis_size=5)

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def process_raw_final(self):
        """Subtract sky, apply destriping, and write final processed images."""

        # Processing info
        print_header(
            header="FINAL RAW PROCESSING", right=None, silent=self.setup.silent
        )

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(f"Processing {self.n_files} final raw files")
        tstart = time.time()

        # Fetch the Masterfiles
        master_sky = self.get_master_sky()
        master_source_mask = self.get_master_source_mask()

        # The matched master-sky collection repeats the same file across a sky
        # window; cache the last-read cube instead of re-reading it per file.
        sky_norm_path, sky_norm = None, None

        # Loop over files and apply calibration
        for idx_file in range(self.n_files):
            # Create output path
            outpath = (
                f"{self.setup.folders['processed_final']}"
                f"{self.basenames[idx_file].replace('.proc.basic.', '.proc.final.')}"
            )

            # Check if the file is already there and skip if it is
            if (
                check_file_exists(file_path=outpath, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                continue

            # Print processing info
            message_calibration(
                n_current=idx_file + 1,
                n_total=self.n_files,
                name=outpath,
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )

            # Read file into cube
            cube = self.file2cube(file_index=idx_file, hdu_index=None, dtype=np.float32)

            # Read master sky flat (cached across files with the same master)
            if master_sky.paths_full[idx_file] != sky_norm_path:
                sky_norm = master_sky.file2cube(file_index=idx_file, dtype=np.float32)
                sky_norm_path = master_sky.paths_full[idx_file]

            # Read source mask once (reused for sky subtraction, destriping,
            # and background subtraction)
            source_mask = master_source_mask.file2cube(file_index=idx_file)

            # Flat-field data or subtract background
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                if self.setup.flat_type == "twilight":
                    temp = cube.copy()
                    temp.apply_masks(sources=source_mask)
                    sky_level, _ = temp.background_planes()
                    cube -= sky_norm * sky_level[:, np.newaxis, np.newaxis]
                elif self.setup.flat_type == "sky":
                    cube /= sky_norm
                else:
                    raise PipelineValueError(
                        f"Unsupported flat_type: '{self.setup.flat_type}'",
                        logger=log,
                    )

            # Destriping
            if self.setup.destripe:
                sources_bool = ImageCube(
                    setup=self.setup, cube=source_mask.cube.astype(bool)
                )
                if self.setup.qc_plots:
                    path_qc_destripe = (
                        f"{self.setup.folders['qc_sky']}"
                        f"{self.basenames[idx_file]}_striping.pdf"
                    )
                else:
                    path_qc_destripe = None
                cube.destripe(
                    masks=sources_bool,
                    smooth=True,
                    combine_bad_planes=True,
                    path_plot=path_qc_destripe,
                )

            # Background subtraction
            if self.setup.subtract_background:
                # Apply mask
                temp_cube = cube.copy()
                temp_cube.apply_masks(sources=source_mask)

                # Compute background and sigma
                bg, bgsig = temp_cube.background(
                    mesh_size=self.setup.background_mesh_size,
                    mesh_filtersize=self.setup.background_mesh_filtersize,
                )

                # Save to temp file
                # path_temp = f"{self.setup.folders['temp']}temp_background.fits"
                # bg.write_mef(path=path_temp, overwrite=True, dtype=np.float32)

                # Free ram
                del temp_cube
                gc.collect()

                # Save sky level
                sky, skysig = bg.median(axis=(1, 2)), bgsig.median(axis=(1, 2))

                # Subtract normalized background level
                cube -= bg

            # Otherwise just calculate the sky level
            else:
                sky, skysig = cube.background_planes()

            # Bad pixel interpolation
            if self.setup.interpolate_nan:
                cube.interpolate_nan()

            # Dummy check if too many pixels where masked
            for plane in cube:
                if (
                    np.sum(np.isfinite(plane)) / plane.size
                    < self.setup.min_valid_pixel_fraction
                ):
                    ntot, nmasked = plane.size, np.sum(~np.isfinite(plane))
                    raise ValueError(
                        f"Too many pixels masked ({nmasked / ntot * 100}%) "
                        f"for file {self.basenames[idx_file]} "
                        f"with mask '{master_source_mask.basenames[idx_file]}'"
                    )

            # Add stuff to headers
            hdrs_data = []
            for idx_hdu in range(len(self.iter_data_hdu[idx_file])):
                # Make new header for current HDU
                hdr = self.headers_data[idx_file][idx_hdu].copy()

                # Carry the saturation level through the sky subtraction (and the
                # background-model subtraction) applied to the data above
                sat = float(hdr[self.setup.keywords.saturate])
                if self.setup.flat_type == "twilight":
                    sat -= float(sky_level[idx_hdu])
                elif self.setup.flat_type == "sky":
                    sky_med = float(np.nanmedian(sky_norm.cube[idx_hdu]))
                    if np.isfinite(sky_med) and sky_med > 0:
                        sat /= sky_med
                        if self.setup.keywords.gain in hdr:
                            hdr.set(
                                self.setup.keywords.gain,
                                value=np.round(
                                    float(hdr[self.setup.keywords.gain]) * sky_med, 3
                                ),
                                comment="Gain (e-/ADU)",
                            )
                else:
                    raise PipelineValueError(
                        f"Unsupported flat_type: '{self.setup.flat_type}'",
                        logger=log,
                    )
                if self.setup.subtract_background:
                    sat -= float(sky[idx_hdu])
                hdr.set(
                    self.setup.keywords.saturate,
                    value=np.round(sat, 3),
                    comment="Saturation level (ADU)",
                )

                hdr.set(
                    "SKY",
                    value=np.round(sky[idx_hdu], 3),
                    comment="Measured background after sky/flat correction (ADU)",
                )
                hdr.set(
                    "SKYSIG",
                    value=np.round(skysig[idx_hdu], 3),
                    comment="Standard deviation of sky value (ADU)",
                )

                # Append modified header
                hdrs_data.append(hdr)

            # Add file info to main header
            hdr_prime = self.headers_primary[idx_file].copy()
            hdr_prime.set("SKYFILE", value=master_sky.basenames[idx_file])
            hdr_prime.set("MASKFILE", value=master_source_mask.basenames[idx_file])

            # Write to disk
            cube.write_mef(
                path=outpath,
                prime_header=hdr_prime,
                data_headers=hdrs_data,
                dtype="float32",
            )

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )


class SkyImagesProcessedScience(SkyImagesProcessed):
    """Final-processed science images ready for resampling."""

    def __init__(self, setup, file_paths=None):
        super(SkyImagesProcessedScience, self).__init__(
            setup=setup, file_paths=file_paths
        )

    def build_master_sky_static(self):
        """Build a static master sky from sigma-clipped median of all frames."""
        # Processing info
        print_header(header="MASTER-SKY-STATIC", silent=self.setup.silent)
        log = logging.getLogger(__name__)
        tstart = time.time()

        # Check compatibility
        self.check_compatibility(n_ndit_max=1, n_filter_max=1)

        # Create name
        outpath = (
            f"{self.setup.folders['master_object']}"
            f"MASTER-SKY-STATIC.MJD_{self.mjd_mean:0.4f}.fits"
        )

        # Check if the file is already there
        if (
            check_file_exists(file_path=outpath, silent=self.setup.silent)
            and not self.setup.overwrite
        ):
            print_elapsed(tstart, logger=log)
            return

        # Instantiate output
        master_cube = ImageCube(setup=self.setup, cube=None)

        # Looping over detectors
        data_headers = []
        for idx_hdu in self.iter_data_hdu[0]:
            # Print processing info
            if not self.setup.silent:
                message_calibration(
                    n_current=1,
                    n_total=1,
                    name=outpath,
                    d_current=idx_hdu,
                    d_total=max(self.iter_data_hdu[0]),
                )

            # Load data
            cube = self.hdu2cube(hdu_index=idx_hdu)

            # Compute sky level in each plane
            sky, sky_std = cube.background_planes()

            # Mask 3 sigma level above sky
            cube.apply_masks(
                mask_above=(sky + self.setup.sky_static_sigma * sky_std)[
                    :, np.newaxis, np.newaxis
                ]
            )

            # Normalize to same flux level using valid measurements only
            valid_static = (
                np.isfinite(sky) & (sky > 0) & np.isfinite(sky_std) & (sky_std > 0)
            )
            if not np.any(valid_static):
                raise PipelineValueError(
                    f"No valid static sky measurements for detector {idx_hdu}",
                    logger=log,
                )
            sky_mean = float(np.mean(sky[valid_static]))
            sky_scale = np.where(valid_static, sky / sky_mean, np.nan)
            cube.normalize(norm=sky_scale)

            # Collapse cube
            collapsed = cube.flatten(
                metric=np.nanmedian, axis=0, weights=None, dtype=None
            )

            # Create header with sky measurements
            hdr = fits.Header()
            for cidx in range(len(sky)):
                hdr.set(
                    f"HIERARCH PYPE SKY MEAN {cidx}",
                    value=float(np.round(sky[cidx], 2))
                    if np.isfinite(sky[cidx])
                    else -1.0,
                    comment="Measured sky (ADU)",
                )
                hdr.set(
                    f"HIERARCH PYPE SKY NOISE {cidx}",
                    value=float(np.round(sky_std[cidx], 2))
                    if np.isfinite(sky_std[cidx])
                    else -1.0,
                    comment="Measured sky noise (ADU)",
                )
                hdr.set(
                    f"HIERARCH PYPE SKY MJD {cidx}",
                    value=float(np.round(self.mjd[cidx], 6))
                    if np.isfinite(self.mjd[cidx])
                    else -1.0,
                    comment="MJD of measured sky",
                )
                hdr.set(
                    f"HIERARCH PYPE SKY SCL {cidx}",
                    value=float(np.round(sky_scale[cidx], 6))
                    if np.isfinite(sky_scale[cidx])
                    else -1.0,
                    comment="Sky scale",
                )

            # Create header for extensions
            data_headers.append(hdr)

            # Collapse extensions with specified metric and append to output
            master_cube.extend(data=collapsed.astype(np.float32))

        # Create primary header
        hdr_prime = fits.Header()
        hdr_prime.set(keyword=self.setup.keywords.date_mjd, value=self.mjd_mean)
        hdr_prime.set(
            keyword=self.setup.keywords.date_ut, value=self.time_obs_mean.fits
        )
        hdr_prime.set(keyword=self.setup.keywords.object, value="MASTER-SKY-STATIC")
        hdr_prime.set(self.setup.keywords.dit, value=self.dit[0])
        hdr_prime.set(self.setup.keywords.ndit, value=self.ndit[0])
        hdr_prime.set(self.setup.keywords.filter_name, value=self.passband[0])
        hdr_prime.set("HIERARCH PYPE N_FILES", value=len(self))

        # Write to disk
        master_cube.write_mef(
            path=outpath, prime_header=hdr_prime, data_headers=data_headers
        )

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def build_master_weight_image(self):
        """Build per-image weight maps, zeroing detectors with anomalous background."""

        # Processing info
        print_header(header="MASTER-WEIGHT-IMAGE", silent=self.setup.silent)
        log = logging.getLogger(__name__)
        log.info(f"Building master weight images from {self.n_files} files")
        tstart = time.time()

        # Generate weight outpaths
        outpaths = [
            (
                f"{self.setup.folders['master_object']}"
                f"MASTER-WEIGHT-IMAGE.MJD_{mjd:0.6f}.fits"
            )
            for mjd in self.mjd
        ]
        if len(set(outpaths)) != len(outpaths):
            raise PipelineValueError(
                "Duplicate MASTER-WEIGHT-IMAGE output paths detected (colliding MJD)",
                logger=log,
            )

        # MaxiMasking
        if self.setup.build_individual_weights_maximask:
            # Build commands for MaxiMask
            bin_mm = shutil.which("maximask")
            if bin_mm is None:
                raise PipelineValueError("MaxiMask executable not found")
            cmds_all = [
                f"{shlex.quote(bin_mm)} {shlex.quote(n)} --batch_size 4 --single_mask True"
                for n in self.paths_full
            ]

            # Construct output names for masks
            paths_masks = [x.replace(".fits", ".masks.fits") for x in self.paths_full]

            # Build command list honoring overwrite consistently with the write loop
            cmds = []
            for c, n, o in zip(cmds_all, paths_masks, outpaths):
                if self.setup.overwrite:
                    try:
                        os.remove(n)
                    except FileNotFoundError:
                        pass
                    cmds.append(c)
                elif not (os.path.exists(n) or os.path.exists(o)):
                    cmds.append(c)

            if len(paths_masks) != len(self):
                raise ValueError("Something went wrong with MaxiMask")

            # Run MaxiMask in parallel
            if len(cmds) > 0:
                print_message(f"Running MaxiMask on {len(cmds)} files with 2 threads")
            run_commands_shell_parallel(
                cmds=cmds,
                n_jobs=2,
                silent=True,
                label="MaxiMask",
                raise_on_error=True,
            )
        else:
            paths_masks = None

        # Fetch master
        master_weights = self.get_master_weight_global()
        master_source_masks = self.get_master_source_mask()

        # Loop over files
        for idx_file in range(self.n_files):
            # Check if the file is already there and skip if it is
            if (
                check_file_exists(
                    file_path=outpaths[idx_file], silent=self.setup.silent
                )
                and not self.setup.overwrite
            ):
                continue

            # Print processing info
            message_calibration(
                n_current=idx_file + 1,
                n_total=self.n_files,
                name=outpaths[idx_file],
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )

            # Load data
            master_weight = master_weights.file2cube(file_index=idx_file)
            master_mask = master_source_masks.file2cube(file_index=idx_file)
            cube = self.file2cube(file_index=idx_file)

            # Zero the weight wherever the science frame has no value (e.g. master
            # sky NaN where all sky frames were masked). SWarp does not treat NaN
            # data as bad: with non-zero weight it becomes 0 ADU at full weight.
            master_weight.cube[~np.isfinite(cube.cube)] = 0

            # Load MaxiMask only for exposures actually being built
            bpm_mm = (
                FitsImages(
                    setup=self.setup, file_paths=[paths_masks[idx_file]]
                ).file2cube(file_index=0)
                if paths_masks is not None
                else None
            )

            # Apply MaxiMask to image if set for better background determination
            if bpm_mm is not None:
                cube.cube[(bpm_mm > 1) & (bpm_mm < 128)] = np.nan

            # Get background statistics
            cube.apply_masks(sources=master_mask)
            bg_rms = cube.background(
                mesh_size=self.setup.weight_background_mesh_size, mesh_filtersize=3
            )[1]

            # Apply MaxiMask to weight
            if bpm_mm is not None:
                master_weight.cube[(bpm_mm > 0) & (bpm_mm < 256)] = 0

            # Mask bad pixels
            try:
                # Try to just mask detector 16 (silly workaround)
                master_weight.cube[15][
                    bg_rms[15] > self.setup.weight_bg_rms_factor * np.nanmedian(bg_rms)
                ] = 0
            except IndexError:
                # Mask all detectors
                master_weight.cube[
                    bg_rms > self.setup.weight_bg_rms_factor * np.nanmedian(bg_rms)
                ] = 0

            # Make primary header
            prime_header = fits.Header()
            prime_header[self.setup.keywords.object] = "MASTER-WEIGHT-IMAGE"
            prime_header["HIERARCH PYPE SETUP MAXIMASK"] = (
                self.setup.build_individual_weights_maximask
            )
            prime_header[self.setup.keywords.date_mjd] = self.headers_primary[idx_file][
                self.setup.keywords.date_mjd
            ]

            # Write to disk
            master_weight.write_mef(path=outpaths[idx_file], prime_header=prime_header)
            # Retire superseded legacy 5-decimal weight for this exposure if present
            legacy_weight = (
                f"{self.setup.folders['master_object']}"
                f"MASTER-WEIGHT-IMAGE.MJD_{self.mjd[idx_file]:0.5f}.fits"
            )
            if legacy_weight != outpaths[idx_file] and os.path.isfile(legacy_weight):
                try:
                    legacy_mjd = fits.getval(
                        legacy_weight, self.setup.keywords.date_mjd, ext=0
                    )
                    if abs(float(legacy_mjd) - float(self.mjd[idx_file])) < 1e-9:
                        os.remove(legacy_weight)
                except (OSError, KeyError, ValueError):
                    pass

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def build_coadd_header(self, path_header: str = None):
        """Build the WCS header for the coadded tile from detector footprints."""
        # Processing info
        print_header(header="TILE-HEADER", right=None, silent=self.setup.silent)
        log = logging.getLogger(__name__)
        log.info(f"Building coadd header from {len(self)} files")
        tstart = time.time()

        # Set default output path
        if path_header is None:
            path_header = self.setup.path_coadd_header
        log.info(f"Output path: {path_header}")

        # Check if header exists
        if (
            check_file_exists(file_path=path_header, silent=self.setup.silent)
            and not self.setup.overwrite
        ):
            log.info("File already exists, skipping")
            print_elapsed(tstart, logger=log)
            return

        # Fix VIRCAM headers if set (necessary for building field headers from raw data)
        if self.setup.fix_vircam_headers:
            for hidx in range(len(self)):
                # if not self.setup.silent:
                # if hidx % 5 == 0 or hidx == len(self) - 1:
                #     print(f"Fixing header {hidx + 1} out of {len(self)}")
                fix_vircam_headers(
                    prime_header=self.headers_primary[hidx],
                    data_headers=self.headers_data[hidx],
                )

        # Print message
        message_calibration(
            n_current=1,
            n_total=1,
            name=path_header,
            d_current=None,
            d_total=None,
            silent=self.setup.silent,
        )

        # Construct header from projection if set
        if self.setup.projection is not None:
            # Force the header in the setup, if set
            if self.setup.projection.force_header:
                header_coadd = self.setup.projection.header

            # Otherwise construct image limits (CRPIX1/2, NAXIS1/2)
            else:
                header_coadd = self.setup.projection.subheader_from_skycoord(
                    skycoord=self.footprints_flat, enlarge=0.5
                )

        # Otherwise construct from input
        else:
            # Get optimal rotation of frame
            rotation = np.round(find_optimal_rotation(self.footprints_flat), 2)
            header_coadd = skycoord2header(
                skycoord=self.footprints_flat,
                proj_code="ZEA",
                enlarge=1.0,
                rotation=np.deg2rad(np.round(rotation, 2)),
                round_crval=True,
                cdelt=self.setup.coadd_pixel_scale / 3600,
            )

        # Dummy check
        if (header_coadd["NAXIS1"] > 250000.0) or (header_coadd["NAXIS2"] > 250000.0):
            raise ValueError(
                f"Double check if the image size is correct "
                f"({header_coadd['NAXIS1']},{header_coadd['NAXIS2']})"
            )

        # Write coadd header to disk
        header_coadd.totextfile(path_header, overwrite=True)
        log.info(f"Written: {path_header}")

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def resample(self):
        """Resample images onto the tile grid using SWarp."""

        # Processing info
        print_header(header="RESAMPLING", silent=self.setup.silent)
        log = logging.getLogger(__name__)
        log.info(f"Resampling {self.n_files} files")
        tstart = time.time()

        # Without its SCAMP solution SWarp would fall back to the image WCS
        for path_image, n_headers in zip(self.paths_full, self.n_data_hdu):
            path_ahead = path_image.removesuffix(".fits") + ".ahead"
            if not os.path.isfile(path_ahead):
                raise PipelineFileNotFoundError(
                    f"SCAMP header '{path_ahead}' not found; reset the status from "
                    f"'illumcorr'"
                )
            check_ahead_gaia(path_ahead, self.setup.gaia_ruwe_max, n_headers=n_headers)

        # Load Swarp setup
        sws = SwarpSetup(setup=self.setup)

        # Make system temp directory for resampling
        path_resampled_dir = make_system_tempdir(base_dir=self.setup.local_cache_dir)

        try:
            # Read YML and override defaults; with COMBINE N SWarp writes neither output,
            # but it reads the grid from <imageout>.ahead
            ss = yml2config(
                path_yml=sws.preset_resampling,
                imageout_name=self.setup.path_coadd,
                weightout_name=f"{path_resampled_dir}coadd.weight.fits",
                nthreads=self.setup.n_jobs_swarp,
                resample_suffix=sws.resample_suffix,
                resampling_type=self.setup.resampling_kernel.upper(),
                gain_keyword=self.setup.keywords.gain,
                satlev_keyword=self.setup.keywords.saturate,
                fscale_keyword="FSCLSTCK",
                skip=["weight_image", "weight_thresh", "resample_dir"],
            )

            # Construct commands for resampling
            cmds = [
                (
                    f"{sws.bin} -c {sws.default_config} {path_image} "
                    f"-WEIGHT_IMAGE {weight} "
                    f"-RESAMPLE_DIR {path_resampled_dir} {ss}"
                )
                for path_image, weight in zip(
                    self.paths_full, self.get_master_weight_image().paths_full
                )
            ]

            # Run for each individual image and make MEF
            for idx_file in range(self.n_files):
                # Construct output path
                outpath = (
                    f"{self.setup.folders['resampled']}"
                    f"{self.names[idx_file]}"
                    f"{sws.resample_suffix}"
                )
                outpath_weight = outpath.replace(".fits", ".weight.fits")

                # Check if file already exists
                if (
                    check_file_exists(file_path=outpath, silent=self.setup.silent)
                    and not self.setup.overwrite
                ):
                    # Keep it only if complete and made with this Gaia reference (not,
                    # e.g., a pawprint of a v3.1 run resampled without the cards)
                    if not os.path.isfile(outpath_weight):
                        raise PipelineFileNotFoundError(
                            f"Resampled weight '{outpath_weight}' not found. Delete "
                            f"'{outpath}' to rebuild both."
                        )
                    gaiatools.check_resampled_gaia(
                        outpath,
                        self.setup.gaia_ruwe_max,
                        n_headers=self.n_data_hdu[idx_file],
                    )
                    continue

                # Print processing info
                message_calibration(
                    n_current=idx_file + 1,
                    n_total=len(self),
                    name=outpath,
                    d_current=None,
                    d_total=None,
                    silent=self.setup.silent,
                )

                # Run Swarp
                run_command_shell(cmd=cmds[idx_file], silent=True, raise_on_error=True)

                # Find images generated by swarp.
                paths_images = glob.glob(
                    f"{path_resampled_dir}{self.names[idx_file]}*{sws.resample_suffix}"
                )
                paths_weights = [
                    p.replace(".fits", ".weight.fits") for p in paths_images
                ]

                # Check if files are there
                if len(paths_images) == 0:
                    raise ValueError(
                        f"No resampled images found for file {self.names[idx_file]}"
                    )
                if len(paths_images) != self.n_data_hdu[idx_file]:
                    raise PipelineValueError(
                        f"SWarp wrote {len(paths_images)} detectors for "
                        f"{self.names[idx_file]}, expected {self.n_data_hdu[idx_file]}"
                    )

                # Construct MEF from resampled detectors in temp dir, merge headers
                # before publishing, then publish weight first and science last so an
                # interrupted run never leaves a science pawprint without its weight
                # or merged headers.
                tmp_outpath = os.path.join(
                    path_resampled_dir, f"{self.names[idx_file]}.tmp.fits"
                )
                tmp_outpath_weight = os.path.join(
                    path_resampled_dir, f"{self.names[idx_file]}.tmp.weight.fits"
                )
                make_mef_image(
                    paths_input=sorted(paths_images),
                    overwrite=True,
                    path_output=tmp_outpath,
                    primeheader=self.headers_primary[idx_file],
                    cache_dir=self.setup.local_cache_dir,
                )
                make_mef_image(
                    paths_input=sorted(paths_weights),
                    overwrite=True,
                    path_output=tmp_outpath_weight,
                    primeheader=self.headers_primary[idx_file],
                    cache_dir=self.setup.local_cache_dir,
                )

                # Remove intermediate files
                for x in paths_images:
                    os.remove(x)
                for x in paths_weights:
                    os.remove(x)

                # Copy header entries from original file onto staged MEF
                merge_headers(path_1=tmp_outpath, path_2=self.paths_full[idx_file])

                # Publish atomically: mandatory removal of stale science before
                # publishing replacement weight so mixed pairs cannot survive.
                try:
                    os.remove(outpath)
                except FileNotFoundError:
                    pass
                move_file(tmp_outpath_weight, outpath_weight)
                remove_file(tmp_outpath_weight)
                move_file(tmp_outpath, outpath)
                remove_file(tmp_outpath)
        finally:
            # Remove temporary resampling directory
            shutil.rmtree(path_resampled_dir, ignore_errors=True)

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )


class SkyImagesProcessedOffset(SkyImagesProcessed):
    def __init__(self, setup, file_paths=None):
        super(SkyImagesProcessedOffset, self).__init__(
            setup=setup, file_paths=file_paths
        )


def _swarp_progress_kwargs(setup, paths: list[str]) -> dict:
    """Byte-based progress kwargs for a SWarp coadd onto the tile grid.

    Expected size = image + weight as float32 on the tile geometry. Returns an
    empty dict (run_command_shell then falls back to the spinner) if the coadd
    header is unavailable. For the statistics coadds the geometry is derived by
    SWarp from the inputs, so the total is an estimate; the bar clamps below
    100% until the command exits either way.
    """
    try:
        hdr = fits.Header.fromtextfile(setup.path_coadd_header)
        total = 2 * hdr["NAXIS1"] * hdr["NAXIS2"] * 4
    except (OSError, KeyError):
        return {}
    return {"progress_paths": paths, "progress_total_bytes": total}


def _write_pawprint(
    path_in: str,
    path_out: str,
    primary: fits.Header,
    exptime: float | None,
    cache_dir: str | None,
    path_weight: str | None = None,
) -> None:
    """
    Copy a resampled pawprint MEF into a pawprint product MEF with a new primary.

    Every extension keeps its data and header, minus SWarp's host and run stamps
    (ORIGIN, DATE, AUTHOR), SWarp's ORIGFILE (the tile name) and the stale
    CHECKSUM/DATASUM merged in from the processed frame (the finalizer trusts
    existing checksums). Image extensions (``exptime`` given) get BACKMODE,
    BACKSIG, BACKSKEW (``background_statistics``, pixels with weight > 0), BUNIT and
    EXPTIME; weight extensions (``exptime`` None) get BUNIT only. Every HDU ends
    with one reserved block of 36 blank cards (Phase 3 cards are added in place
    later). The input is opened with memmap, so one extension is in memory at a
    time; the output is written via a local temp file and moved into place.

    Parameters
    ----------
    path_in : str
        Resampled pawprint (image or weight), not modified.
    path_out : str
        Product path; an existing file is overwritten.
    primary : fits.Header
        Primary header of the product.
    exptime : float | None
        Integration time of the exposure for image extensions, None for weights.
    cache_dir : str | None
        Directory for the temporary file; None uses the system temp directory.
    path_weight : str | None, optional
        Weight MEF of the image (required with ``exptime``): the background
        statistics use its pixels with weight > 0 only.
    """
    hdul = fits.HDUList([fits.PrimaryHDU(header=primary)])
    with fits.open(path_in, memmap=True) as hdul_in:
        hdul_w = fits.open(path_weight, memmap=True) if exptime is not None else None
        for idx, hdu in enumerate(hdul_in[1:], start=1):
            hdr = hdu.header.copy()
            for key in (*SWARP_CARDS, "ORIGFILE", "CHECKSUM", "DATASUM"):
                hdr.remove(key, ignore_missing=True, remove_all=True)
            if exptime is not None:
                # Only pixels with weight: masked detector regions (e.g. a bad
                # detector half) are resampled with values but weight 0
                backmod, backsig, backskew = background_statistics(
                    hdu.data, hdul_w[idx].data, name=f"{path_in}[{idx}]"
                )
                hdr.set("BACKMODE", round(backmod, 3), "Background mode")
                hdr.set("BACKSIG", round(backsig, 3), "Background sigma")
                hdr.set("BACKSKEW", round(backskew, 3), "Background skew")
                hdr.set("BUNIT", "adu", "Pixel unit")
                hdr.set("EXPTIME", exptime, "Total integration time (s)")
            else:
                hdr.set("BUNIT", *WEIGHT_BUNIT)
            hdul.append(fits.ImageHDU(data=hdu.data, header=hdr))
        if hdul_w is not None:
            hdul_w.close()

        hdul.update_extend()
        for hdu in hdul:
            for _ in range(36):
                hdu.header.append(fits.Card(), end=True)

        # Write via local temp to avoid many small NAS writes
        path_tmp = make_path_system_tempfile(suffix=".fits", base_dir=cache_dir)
        try:
            hdul.writeto(path_tmp, overwrite=True)
            move_file(path_tmp, path_out)
        finally:
            remove_file(path_tmp)


class SkyImagesResampled(SkyImagesProcessed):
    """Resampled pawprint images on the common tile grid."""

    def __init__(self, setup, file_paths=None):
        super(SkyImagesResampled, self).__init__(setup=setup, file_paths=file_paths)

    @property
    def paths_saturation_maps(self):
        """Pawprint saturation maps, next to the pawprint statistics images."""
        return [
            f"{self.setup.folders['statistics']}{self.names[i]}.satmap"
            f"{self.extensions[i]}"
            for i in range(self.n_files)
        ]

    @property
    def paths_tile_inputs(self) -> list[str]:
        """The exposures of the tile in the order of the input list of SWarp. The PSF of
        the tile uses this list, too: its exposure k is file k, and the inputs in the clip
        log are the detectors of these files, counted through."""
        return self.paths_full

    def build_saturation_maps(self):
        """0/1 saturation map of every resampled pawprint (``tools/satmap.py``)."""
        from vircampype.tools.satmap import (
            build_pawprint_saturation_map,
            pawprint_map_is_current,
        )

        print_header(
            header="PAWPRINT SATURATION MAPS", silent=self.setup.silent, right=None
        )
        log = logging.getLogger(__name__)
        tstart = time.time()
        # Rebuild a map that is missing, older than its image or weight (resampled
        # again after a reset) or made with another saturation level; finished maps
        # are kept on a resume
        todo = [
            i
            for i, p in enumerate(self.paths_saturation_maps)
            if self.setup.overwrite
            or not os.path.isfile(p)
            or not pawprint_map_is_current(p)
            or os.path.getmtime(p) < os.path.getmtime(self.paths_full[i])
            or (
                os.path.isfile(self.paths_full[i].replace(".fits", ".weight.fits"))
                and os.path.getmtime(p)
                < os.path.getmtime(self.paths_full[i].replace(".fits", ".weight.fits"))
            )
        ]
        counts = Parallel(n_jobs=self.setup.n_jobs, prefer="threads")(
            delayed(build_pawprint_saturation_map)(
                self.paths_full[i],
                self.paths_full[i].replace(".fits", ".weight.fits"),
                self.paths_saturation_maps[i],
                self.setup.local_cache_dir,
            )
            for i in todo
        )
        for i, n in zip(todo, counts):
            log.info(f"Saturation map {self.basenames[i]}: {n} flagged pixels")
        print_message(
            message=f"\n-> Elapsed time: {time.time() - tstart:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def build_psf_models(self) -> None:
        """PSFEx model of every detector of every exposure of the tile (4.0 PSF photometry;
        see tools/psfmodel.py)."""
        from vircampype.tools.psfmodel import build_exposure_psf_models

        print_header(header="PAWPRINT PSF MODELS", silent=self.setup.silent, right=None)
        build_exposure_psf_models(
            self.paths_tile_inputs, self.paths_saturation_maps, self.setup
        )

    def build_saturation_maps_stacks(self):
        """Count maps of the stacks: per stack extension, the number of pawprints of
        its offset whose same detector is saturated in a pixel. Always rebuilt (cheap;
        the stacks and pawprint maps may have changed since a previous run)."""
        from vircampype.tools.satmap import (
            add_saturation_counts,
            map_header,
            saturation_map_path,
        )

        print_header(
            header="STACK SATURATION MAPS", silent=self.setup.silent, right=None
        )
        log = logging.getLogger(__name__)
        maps = dict(zip(self.paths_full, self.paths_saturation_maps))
        for files in self.split_keywords(["OFFSET_I"]):
            oidx = files.read_from_prime_headers(keywords=["OFFSET_I"])[0][0]
            path_stack = (
                f"{self.setup.folders['stacks']}{self.setup.name}_{oidx:02d}.stack.fits"
            )
            path_out = saturation_map_path(path_stack)
            paths_maps = [maps[p] for p in files.paths_full]
            out = fits.HDUList([fits.PrimaryHDU()])
            with fits.open(path_stack, memmap=True) as hdul:
                for idx in range(1, len(hdul)):
                    header = hdul[idx].header
                    counts = np.zeros((header["NAXIS2"], header["NAXIS1"]), np.uint8)
                    add_saturation_counts(counts, header, paths_maps, hdu_index=idx)
                    hdr = map_header(header, counts.shape)
                    out.append(fits.ImageHDU(counts, header=hdr))
            path_tmp = make_path_system_tempfile(
                prefix="satmap_", suffix=".fits", base_dir=self.setup.local_cache_dir
            )
            try:
                out.writeto(path_tmp, overwrite=True)
                move_file(path_tmp, path_out)
            finally:
                remove_file(path_tmp)
            log.info(f"Saturation map {os.path.basename(path_out)} written")

    def build_saturation_map_tile(self):
        """Count map of the tile (or mosaic): the number of pawprints saturated in
        each pixel, on the grid of the tile image. Always rebuilt (cheap; the tile and
        pawprint maps may have changed since a previous run)."""
        from vircampype.tools.satmap import (
            build_saturation_count_map,
            saturation_map_path,
        )

        print_header(header="TILE SATURATION MAP", silent=self.setup.silent, right=None)
        build_saturation_count_map(
            self.paths_saturation_maps,
            fits.getheader(self.setup.path_coadd, 0),
            saturation_map_path(self.setup.path_coadd),
            self.setup.local_cache_dir,
        )

    def build_stacks(self):
        """Coadd resampled pawprints per offset position into stacks via SWarp."""
        # Processing info
        print_header(
            header="CREATING STACKS", silent=self.setup.silent, left=None, right=None
        )
        log = logging.getLogger(__name__)
        log.info(f"Building stacks from {self.n_files} resampled files")
        tstart = time.time()

        # Split based on Offset
        split = self.split_keywords(["OFFSET_I"])

        # Sort by mean MJD (just for convenience
        sidx = np.argsort([s.mjd_mean for s in split])
        split = [split[i] for i in sidx]

        # Check sequence
        if len(split) != self.setup.n_offset_positions:
            raise ValueError(
                f"Sequence contains {len(split)} offsets. Expected {self.setup.n_offset_positions}."
            )
        log.info(f"Number of offset positions: {len(split)}")

        for idx_split in range(len(split)):
            # Grab files
            files = split[idx_split]

            # Get index of first frame
            idx_first, idx_last = np.argmin(files.mjd), np.argmax(files.mjd)

            # Load Swarp setup
            sws = SwarpSetup(setup=files.setup)

            # Get current OFFSET ID
            oidx = files.read_from_prime_headers(keywords=["OFFSET_I"])[0][0]

            # Construct output paths for current stack
            path_stack = (
                f"{self.setup.folders['stacks']}{self.setup.name}_{oidx:02d}.stack.fits"
            )
            path_weight = path_stack.replace(".fits", ".weight.fits")

            # Skip only complete pairs; an incomplete pair is rebuilt
            if (
                check_file_exists(file_path=path_stack, silent=self.setup.silent)
                and check_file_exists(file_path=path_weight, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                continue

            # Print processing info
            message_calibration(
                n_current=idx_split + 1,
                n_total=len(split),
                name=path_stack,
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )

            # Read fits header info from input files
            cpkw = [
                "NOFFSETS",
                "OFFSET_I",
                "NJITTER",
                "DEXTINCT",
                "SKY",
                "SKYSIG",
                "MJD-OBS",
                "AIRMASS",
                "ASTIRMS1",
                "ASTIRMS2",
                "ASTRRMS1",
                "ASTRRMS2",
            ]
            cpkw_data = files.read_from_data_headers(keywords=cpkw)
            cpkw_dict = dict(zip(cpkw, cpkw_data))

            # Total integration time of the stack
            exptime_stack = float(sum(files.texptime))

            # Loop over extensions — write SWarp intermediates to local temp
            tmpdir_stacks = make_system_tempdir(base_dir=self.setup.local_cache_dir)
            paths_temp_stacks, paths_temp_weights = [], []
            for idx_data_hdu, idx_iter_hdu in zip(
                files.iter_data_hdu[0], range(len(files.iter_data_hdu[0]))
            ):
                # Construct output path in local temp directory
                paths_temp_stacks.append(
                    f"{tmpdir_stacks}stack_{idx_data_hdu:02d}.fits"
                )
                paths_temp_weights.append(
                    f"{tmpdir_stacks}stack_{idx_data_hdu:02d}.weight.fits"
                )

                # Build swarp options
                cache_base = self.setup.local_cache_dir or tempfile.gettempdir()
                swap_dir = tempfile.mkdtemp(prefix="swarp_swap_", dir=cache_base)
                ss = yml2config(
                    path_yml=sws.preset_coadd,
                    imageout_name=paths_temp_stacks[-1],
                    weightout_name=paths_temp_weights[-1],
                    fscale_keyword="FSCLSTCK",
                    gain_keyword=self.setup.keywords.gain,
                    satlev_keyword=self.setup.keywords.saturate,
                    nthreads=self.setup.n_jobs_swarp,
                    skip=["weight_thresh", "weight_image"],
                    vmem_dir=swap_dir,
                    vmem_max=self.setup.swarp_vmem_max,
                    mem_max=self.setup.swarp_mem_max,
                    combine_bufsize=self.setup.swarp_combine_bufsize,
                )

                # Modify file paths with current extension
                paths_full_mod = [f"{x}[{idx_data_hdu}]" for x in files.paths_full]
                cmd = (
                    f"{sws.bin} {' '.join(paths_full_mod)} -c {sws.default_config} {ss}"
                )

                # Run Swarp in bash (only bash understand the [ext] options,
                # zsh does not); SWarp empties its swap dir, we remove it
                try:
                    run_command_shell(
                        cmd=cmd, shell="bash", silent=True, raise_on_error=True
                    )
                finally:
                    shutil.rmtree(swap_dir, ignore_errors=True)

                # Modify FITS header of combined image
                with fits.open(paths_temp_stacks[-1], mode="update") as hdul:
                    # Set keywords
                    hdul[0].header.set(
                        "NOFFSETS", value=cpkw_dict["NOFFSETS"][idx_first][idx_iter_hdu]
                    )
                    hdul[0].header.set(
                        "OFFSET_I", value=cpkw_dict["OFFSET_I"][idx_first][idx_iter_hdu]
                    )
                    hdul[0].header.set(
                        "NJITTER", value=cpkw_dict["NJITTER"][idx_first][idx_iter_hdu]
                    )
                    hdul[0].header.set(
                        "DEXTINCT", value=cpkw_dict["DEXTINCT"][idx_first][idx_iter_hdu]
                    )
                    sky = np.mean(list(zip(*cpkw_dict["SKY"]))[idx_iter_hdu])
                    hdul[0].header.set("OSKY", value=np.round(sky, 3))
                    skysig = np.mean(list(zip(*cpkw_dict["SKYSIG"]))[idx_iter_hdu])
                    hdul[0].header.set("OSKYSIG", value=np.round(skysig, 3))
                    # Only pixels with weight (masked regions keep values)
                    backmod, backsig, backskew = background_statistics(
                        hdul[0].data,
                        fits.getdata(paths_temp_weights[-1]),
                        name=f"{path_stack}[{idx_data_hdu}]",
                    )
                    hdul[0].header.set(
                        "BACKMODE",
                        value=np.round(backmod, 3),
                        comment="Background mode",
                    )
                    hdul[0].header.set(
                        "BACKSIG",
                        value=np.round(backsig, 3),
                        comment="Background sigma",
                    )
                    hdul[0].header.set(
                        "BACKSKEW",
                        value=np.round(backskew, 3),
                        comment="Background skew",
                    )
                    hdul[0].header.set(
                        "AIRMASS", value=cpkw_dict["AIRMASS"][idx_first][idx_iter_hdu]
                    )
                    hdul[0].header.set(
                        "MJD-OBS", value=cpkw_dict["MJD-OBS"][idx_first][idx_iter_hdu]
                    )
                    mjdend = (
                        cpkw_dict["MJD-OBS"][idx_last][idx_iter_hdu]
                        + (files.dit[idx_last] * files.ndit[idx_last]) / 86400.0
                    )
                    hdul[0].header.set("MJD-END", value=mjdend, after="MJD-OBS")
                    hdul[0].header.set(
                        "DATE-OBS",
                        value=mjd2dateobs(hdul[0].header["MJD-OBS"]),
                        before="MJD-OBS",
                    )
                    hdul[0].header.set("BUNIT", value="adu", comment="Pixel unit")
                    hdul[0].header.set(
                        "EXPTIME",
                        value=exptime_stack,
                        comment="Total integration time (s)",
                    )
                    hdul.flush()

            # Primary header: observation block, stack centre, astrometric RMS
            primary = fits.Header()
            for key, value, comment in obs_cards(files.headers_primary, self.setup):
                primary.set(key, value, comment)

            # Barycentre of the detector centres
            ras, decs = [], []
            for path in paths_temp_stacks:
                hdr = fits.getheader(path)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FITSFixedWarning)
                    ra, dec = WCS(hdr).all_pix2world(
                        0.5 * hdr["NAXIS1"] + 0.5, 0.5 * hdr["NAXIS2"] + 0.5, 1
                    )
                ras.append(float(ra))
                decs.append(float(dec))
            centre = centroid_sphere(SkyCoord(ras, decs, unit="deg"))
            primary.set(
                "RA",
                float(centre.ra.deg),
                "Barycentre of the detector centres, RA (deg)",
            )
            primary.set(
                "DEC",
                float(centre.dec.deg),
                "Barycentre of the detector centres, Dec (deg)",
            )
            hdr_first = fits.getheader(paths_temp_stacks[0])
            for key in ("EQUINOX", "RADESYS"):
                primary.set(key, hdr_first[key], hdr_first.comments[key])
            primary.set("EXPTIME", exptime_stack, "Total integration time (s)")
            primary.set(
                "EXPTMETH", "STACK", "EXPTIME is the sum of the stacked exposures"
            )

            # Internal and external astrometric RMS over all detectors and files
            astirms = (
                np.sqrt(
                    np.mean(np.array(cpkw_dict["ASTIRMS1"]) ** 2)
                    + np.mean(np.array(cpkw_dict["ASTIRMS2"]) ** 2)
                )
                * 3_600_000
            )
            astrrms = (
                np.sqrt(
                    np.mean(np.array(cpkw_dict["ASTRRMS1"]) ** 2)
                    + np.mean(np.array(cpkw_dict["ASTRRMS2"]) ** 2)
                )
                * 3_600_000
            )
            primary.set(
                "ASTIRMS",
                round(float(astirms), 2),
                "Internal astr. dispersion RMS (mas)",
            )
            primary.set(
                "ASTRRMS",
                round(float(astrrms), 2),
                "External astr. dispersion RMS (mas)",
            )

            # Provenance: PROVi cards (make_mef_image carries no provenance extension)
            arcfiles = files.read_from_prime_headers(keywords=["ARCFILE"])[0]
            cards, prov_hdu = prov_cards(arcfiles)
            if prov_hdu is not None:
                raise PipelineValueError(
                    f"Stack {path_stack} has {len(arcfiles)} inputs; "
                    f"at most 9999 fit into PROVi cards"
                )
            for key, value, comment in cards:
                primary.set(key, value, comment)
            log.info(
                f"Stack {idx_split + 1}/{len(split)}: "
                f"NCOMBINE={primary['NCOMBINE']}, "
                f"RA/DEC={primary['RA']:.5f}/{primary['DEC']:.5f} deg, "
                f"ASTIRMS={astirms:.1f} mas, ASTRRMS={astrrms:.1f} mas, "
                f"{len(cards)} PROV entries"
            )

            # The weight's primary carries only the target and filter
            weight_primary = fits.Header()
            for key in ("OBJECT", "FILTER", "HIERARCH ESO INS FILT1 NAME"):
                weight_primary.set(key, primary[key], primary.comments[key])

            # Construct MEF from individual detectors, one reserved header block
            # of 36 blank cards per HDU (Phase 3 cards are added in place later).
            # Old stack out, then the new weight, then the new stack (as for the
            # tile): an interrupted rewrite never resumes as a mixed pair
            remove_file(path_stack)
            make_mef_image(
                paths_input=sorted(paths_temp_weights),
                overwrite=True,
                path_output=path_weight,
                primeheader=weight_primary,
                cache_dir=self.setup.local_cache_dir,
                n_blank=36,
                extension_cards=[("BUNIT", *WEIGHT_BUNIT)],
            )
            make_mef_image(
                paths_input=sorted(paths_temp_stacks),
                overwrite=True,
                path_output=path_stack,
                primeheader=primary,
                cache_dir=self.setup.local_cache_dir,
                n_blank=36,
            )
            # Remove intermediate temp directory
            remove_directory(tmpdir_stacks)

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    @property
    def paths_pawprints(self) -> list[str]:
        """
        Pawprint product paths, one per file in file order.

        The file order is chronological (the raw names are timestamps); the index
        is zero-padded to a width that is constant within the run, so string order
        equals time order.
        """
        width = max(2, len(str(self.n_files)))
        return [
            f"{self.setup.folders['pawprints']}{self.setup.name}_{i:0{width}d}"
            f".pawprint.fits"
            for i in range(1, self.n_files + 1)
        ]

    def build_pawprints(self):
        """
        Write one SCIENCE.MEFIMAGE and one ANCILLARY.WEIGHTMAP per resampled exposure.

        The resampled inputs are not modified. A pair is skipped only when both
        files exist (and overwrite is off); an incomplete pair from an interrupted
        run is rebuilt.
        """
        # Processing info
        print_header(
            header="CREATING PAWPRINTS", silent=self.setup.silent, left=None, right=None
        )
        log = logging.getLogger(__name__)
        log.info(f"Building pawprints from {self.n_files} resampled files")
        tstart = time.time()

        # Product names must fit the 68-character limit of string cards (ASSON1)
        paths = self.paths_pawprints
        names = [os.path.basename(p.replace(".fits", ".weight.fits")) for p in paths]
        too_long = [n for n in names if len(n) > 68]
        if too_long:
            raise PipelineValueError(
                f"{len(too_long)} pawprint weight names exceed 68 characters, "
                f"e.g. {too_long[:3]}"
            )

        for idx, path_out in enumerate(paths):
            path_weight = path_out.replace(".fits", ".weight.fits")

            # Skip only complete pairs; an incomplete pair is rebuilt
            if (
                check_file_exists(file_path=path_out, silent=self.setup.silent)
                and check_file_exists(file_path=path_weight, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                continue

            message_calibration(
                n_current=idx + 1,
                n_total=self.n_files,
                name=path_out,
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )

            raw = self.headers_primary[idx]
            exts = self.headers_data[idx]
            exptime = float(self.texptime[idx])

            # Primary header: observation block, jitter indices
            primary = fits.Header()
            for key, value, comment in obs_cards([raw], self.setup):
                primary.set(key, value, comment)
            for key, comment in (
                ("OFFSET_I", "Offset position index"),
                ("JITTER_I", "Jitter position index"),
            ):
                if key in raw:
                    primary.set(key, raw[key], comment)

            # Barycentre of the detector centres
            ras, decs = [], []
            for hdr in exts:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FITSFixedWarning)
                    ra, dec = WCS(hdr).all_pix2world(
                        0.5 * hdr["NAXIS1"] + 0.5, 0.5 * hdr["NAXIS2"] + 0.5, 1
                    )
                ras.append(float(ra))
                decs.append(float(dec))
            centre = centroid_sphere(SkyCoord(ras, decs, unit="deg"))
            primary.set(
                "RA",
                float(centre.ra.deg),
                "Barycentre of the detector centres, RA (deg)",
            )
            primary.set(
                "DEC",
                float(centre.dec.deg),
                "Barycentre of the detector centres, Dec (deg)",
            )
            for key in ("EQUINOX", "RADESYS"):
                primary.set(key, exts[0][key], exts[0].comments[key])
            primary.set("EXPTIME", exptime, "Total integration time (s)")
            primary.set(
                "EXPTMETH", "SINGLE", "EXPTIME is DIT*NDIT of the single exposure"
            )

            # Internal and external astrometric RMS over all detectors
            for key, comment in (
                ("ASTIRMS", "Internal astr. dispersion RMS (mas)"),
                ("ASTRRMS", "External astr. dispersion RMS (mas)"),
            ):
                a1 = np.array([h[f"{key}1"] for h in exts])
                a2 = np.array([h[f"{key}2"] for h in exts])
                rms = np.sqrt(np.mean(a1**2) + np.mean(a2**2)) * 3_600_000
                primary.set(key, round(float(rms), 2), comment)

            # Provenance: the raw file of this exposure
            cards, prov_hdu = prov_cards([raw["ARCFILE"]])
            assert prov_hdu is None
            for key, value, comment in cards:
                primary.set(key, value, comment)

            # The weight's primary carries only the target and filter
            weight_primary = fits.Header()
            for key in ("OBJECT", "FILTER", "HIERARCH ESO INS FILT1 NAME"):
                weight_primary.set(key, primary[key], primary.comments[key])

            # Old image out, then the new weight, then the new image (as for the
            # tile): an interrupted rewrite never resumes as a mixed pair
            remove_file(path_out)
            _write_pawprint(
                self.paths_full[idx].replace(".fits", ".weight.fits"),
                path_weight,
                weight_primary,
                exptime=None,
                cache_dir=self.setup.local_cache_dir,
            )
            _write_pawprint(
                self.paths_full[idx],
                path_out,
                primary,
                exptime=exptime,
                cache_dir=self.setup.local_cache_dir,
                path_weight=self.paths_full[idx].replace(".fits", ".weight.fits"),
            )
            log.info(
                f"Pawprint {os.path.basename(path_out)}: PROV1={primary['PROV1']}, "
                f"RA/DEC={primary['RA']:.5f}/{primary['DEC']:.5f} deg, "
                f"ASTIRMS={primary['ASTIRMS']:.1f} mas, "
                f"ASTRRMS={primary['ASTRRMS']:.1f} mas, EXPTIME={exptime} s"
            )

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    # def equalize_zero_point(self, stack_catalogs):
    #
    #     # Processing info
    #     print_header(header="EQUALIZING ZERO POINT", silent=self.setup.silent,
    #                  left=os.path.basename(self.setup.path_coadd), right=None)
    #     tstart = time.time()
    #
    #     # Get photometric stability and ZP (AUTO) from catalog headers
    #     photstab = stack_catalogs.read_from_image_headers(keywords=["PHOTSTAB"])[0]
    #     zp_auto =
    #     stack_catalogs.read_from_data_
    #     headers(keywords=["HIERARCH PYPE ZP MAG_AUTO"])[0]
    #
    #     # Flatten lists
    #     photstab_flat, zp_auto_flat = flat_list(photstab), flat_list(zp_auto)
    #
    #     # Compute relative scaling from ZPs
    #     zp_median = np.mean(zp_auto_flat)
    #     scale_zp = [zp_median - zp for zp in zp_auto_flat]
    #     scale_zp = [10**(s/2.5) for s in scale_zp]
    #
    #     # Construct dict for flxscale modifier for each photometric stability ID
    #     scale_zp_dict = dict(zip(photstab_flat, scale_zp))
    #
    #     # Loop over images in instance and write tile scale into headers
    #     for idx_file in range(len(self)):
    #
    #         # Grab current file path
    #         path_file = self.paths_full[idx_file]
    #
    #         # Check if already modified
    #         if "FSCLMOD" in self.headers_primary[idx_file]:
    #             if self.headers_primary[idx_file]["FSCLMOD"] is True:
    #                 print_message(message="{0} already modified.
    #                 ".format(os.path.basename(path_file)),
    #                               kind="warning", end=None)
    #                 continue
    #
    #         # Print processing info
    #         message_calibration(n_current=idx_file + 1,
    #         n_total=self.n_files, name=path_file,
    #                             d_current=None,
    #                             d_total=None, silent=self.setup.silent)
    #
    #         # Open file
    #         file = fits.open(path_file, mode="update")
    #
    #         # Loop over data HDUs
    #         for idx_hdu in self.iter_data_hdu[idx_file]:
    #
    #             # Read header
    #             hdr = file[idx_hdu].header
    #
    #             # Add flux scales
    #             hdr.set("FSCLZERO", value=np.round(scale_zp_dict[hdr["PHOTSTAB"]], 6),
    #                     comment="Relative flux scaling from ZP", after="FSCLSTCK")
    #             hdr.set("FSCLTILE", value=np.round(hdr["FSCLSTCK"]
    #             * hdr["FSCLZERO"], 6),
    #                     comment="Total relative flux scaling for Tile",
    #                     after="FSCLZERO")
    #
    #         # Add modification flag to primary header
    #         file[0].header["FSCLMOD"] = (True, "Tile flux modified")
    #
    #         # Flush and close file
    #         file.close()
    #
    #         # Delete extraced header for current file
    #         self.delete_headers(idx_file=idx_file)
    #
    #     # Also flush header attribute for current instance at the end so
    #     that they are regenerated when requested
    #     self._headers = None
    #
    #     # Print time
    #     print_message(message=f"\n-> Elapsed time: {time.time() - tstart:.2f}s",
    #     kind="okblue", end="\n")

    def build_tile(self):
        """Coadd all resampled pawprints into a single deep tile via SWarp, and keep the
        list of the pixels that it rejects (``Setup.path_coadd_cliplog``)."""
        # Fetch log
        log = logging.getLogger(__name__)

        # Processing info
        print_header(
            header="CREATING TILE",
            silent=self.setup.silent,
            left=os.path.basename(self.setup.path_coadd),
            right=None,
        )
        tstart = time.time()
        log.info(f"Creating tile with {len(self)} images")

        # Run Swarp (weight and clip log are moved first, so a tile image implies both)
        if not (
            check_file_exists(file_path=self.setup.path_coadd, silent=self.setup.silent)
            and os.path.isfile(self.setup.path_coadd_weight)
            and os.path.isfile(self.setup.path_coadd_cliplog)
            and not self.setup.overwrite
        ):
            # Load Swarp setup
            sws = SwarpSetup(setup=self.setup)

            # Make system temp dir for swap
            cache_base = self.setup.local_cache_dir or tempfile.gettempdir()
            swap_dir = tempfile.mkdtemp(prefix="swarp_swap_", dir=cache_base)

            # Generate temporary coadd and coadd weight names on local disk
            path_coadd_tmp = make_path_system_tempfile(
                prefix="swarp_",
                suffix=".fits",
                base_dir=self.setup.local_cache_dir,
            )
            path_weight_tmp = make_path_system_tempfile(
                prefix="swarp_weight_",
                suffix=".fits",
                base_dir=self.setup.local_cache_dir,
            )
            path_cliplog_tmp = make_path_system_tempfile(
                prefix="swarp_clip_",
                suffix=".log",
                base_dir=self.setup.local_cache_dir,
            )
            path_coadd_tmp_hdr = path_coadd_tmp.replace(".fits", ".ahead")

            # Copy coadd header to temp location
            shutil.copyfile(self.setup.path_coadd_header, path_coadd_tmp_hdr)

            ss = yml2config(
                path_yml=sws.preset_coadd,
                imageout_name=path_coadd_tmp,
                weightout_name=path_weight_tmp,
                clip_writelog="Y",
                clip_logname=path_cliplog_tmp,
                fscale_keyword="FSCLTILE",
                gain_keyword=self.setup.keywords.gain,
                satlev_keyword=self.setup.keywords.saturate,
                nthreads=self.setup.n_jobs_swarp,
                skip=["weight_thresh", "weight_image"],
                vmem_dir=swap_dir,
                vmem_max=self.setup.swarp_vmem_max,
                mem_max=self.setup.swarp_mem_max,
                combine_bufsize=self.setup.swarp_combine_bufsize,
            )

            # Write all full paths into a text file in the temp folder
            path_list = f"{self.setup.folders['temp']}swarp_input_files.txt"
            with open(path_list, "w") as f:
                for item in self.paths_tile_inputs:
                    f.write(f"{item}\n")

            # Construct commands for swarping
            cmd = f"{sws.bin} '@{path_list}' -c '{sws.default_config}' {ss}"

            # Run Swarp (percentage bar from the growing output files)
            _, stderr = run_command_shell(
                cmd=cmd,
                silent=True,
                label="Coadding tile",
                raise_on_error=True,
                **_swarp_progress_kwargs(self.setup, [path_coadd_tmp, path_weight_tmp]),
            )

            # Wait to ensure file is written
            time.sleep(self.setup.swarp_post_sleep)

            # Verify coadd and weight against the size the tile header implies
            # (float32 data is a strict lower bound on the file size): SWarp
            # can exit 0 yet leave a truncated file that astropy only rejects
            # much later with a cryptic mmap error.
            try:
                hdr = fits.Header.fromtextfile(self.setup.path_coadd_header)
                size_min = hdr["NAXIS1"] * hdr["NAXIS2"] * 4
            except (OSError, KeyError):
                size_min = 10 * 1024 * 1024
            for path in (path_coadd_tmp, path_weight_tmp):
                size = os.path.getsize(path) if os.path.isfile(path) else 0
                if size < size_min:
                    raise PipelineError(
                        f"SWarp tile output missing or truncated: {path} "
                        f"({size:,} of >= {size_min:,} expected bytes). "
                        f"stderr: {stderr}",
                        logger=log,
                    )
            if not os.path.isfile(path_cliplog_tmp):
                raise PipelineError(
                    f"SWarp wrote no clip log {path_cliplog_tmp}. stderr: {stderr}",
                    logger=log,
                )

            # Remove temporary file list
            try:
                os.remove(path_list)
            except FileNotFoundError:
                pass

            # Compute estimate of astrometric RMS
            cpkw = ["ASTIRMS1", "ASTIRMS2", "ASTRRMS1", "ASTRRMS2"]
            astrms_data = self.read_from_data_headers(keywords=cpkw)
            astrms_dict = dict(zip(cpkw, astrms_data))
            astirms = (
                np.sqrt(
                    np.mean(np.array(astrms_dict["ASTIRMS1"]) ** 2)
                    + np.mean(np.array(astrms_dict["ASTIRMS2"]) ** 2)
                )
                * 3_600_000
            )
            astrrms = (
                np.sqrt(
                    np.mean(np.array(astrms_dict["ASTRRMS1"]) ** 2)
                    + np.mean(np.array(astrms_dict["ASTRRMS2"]) ** 2)
                )
                * 3_600_000
            )
            log.info(f"Internal astr. dispersion RMS: {astirms:.2f} mas")
            log.info(f"External astr. dispersion RMS: {astrrms:.2f} mas")

            # Background statistics from SWarp's image (read-only memmap)
            sci_header = fits.getheader(path_coadd_tmp)
            with (
                fits.open(path_coadd_tmp, memmap=True) as hdul_coadd,
                fits.open(path_weight_tmp, memmap=True) as hdul_cw,
            ):
                # Only pixels with weight (masked regions may keep values)
                backmod, backsig, backskew = background_statistics(
                    hdul_coadd[0].data, hdul_cw[0].data, name=self.setup.path_coadd
                )
            log.info(f"Background mode: {backmod:.3f}")
            log.info(f"Background sigma: {backsig:.3f}")
            log.info(f"Background skew: {backskew:.3f}")

            # Primary header: observation block, image centre, astrometric RMS
            primary = fits.Header()
            for key, value, comment in obs_cards(self.headers_primary, self.setup):
                primary.set(key, value, comment)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FITSFixedWarning)
                ra, dec = WCS(sci_header).all_pix2world(
                    0.5 * sci_header["NAXIS1"] + 0.5,
                    0.5 * sci_header["NAXIS2"] + 0.5,
                    1,
                )
            primary.set("RA", float(ra), "Image centre, RA (deg)")
            primary.set("DEC", float(dec), "Image centre, Dec (deg)")
            for key in ("EQUINOX", "RADESYS"):
                primary.set(key, sci_header[key], sci_header.comments[key])
            primary.set(
                "ASTIRMS",
                round(float(astirms), 2),
                "Internal astr. dispersion RMS (mas)",
            )
            primary.set(
                "ASTRRMS",
                round(float(astrrms), 2),
                "External astr. dispersion RMS (mas)",
            )

            # Provenance: PROVi cards, or PROVXTN and a provenance extension
            arcfiles = self.read_from_prime_headers(keywords=["ARCFILE"])[0]
            cards, prov_hdu = prov_cards(arcfiles)
            for key, value, comment in cards:
                primary.set(key, value, comment)
            extra = [prov_hdu] if prov_hdu is not None else []
            log.info(
                f"Provenance: {len(arcfiles)} raw files "
                f"({'PHASE3PROVENANCE extension' if extra else 'PROVi cards'})"
            )

            # Write the tile image and weight on the local disk
            tpair = time.time()
            path_image_out_tmp = make_path_system_tempfile(
                prefix="tile_", suffix=".fits", base_dir=self.setup.local_cache_dir
            )
            path_weight_out_tmp = make_path_system_tempfile(
                prefix="tile_weight_",
                suffix=".fits",
                base_dir=self.setup.local_cache_dir,
            )
            write_tile_pair(
                path_coadd_tmp,
                path_weight_tmp,
                path_image_out_tmp,
                path_weight_out_tmp,
                primary,
                image_cards=[
                    ("BACKMODE", round(backmod, 3), "Background mode"),
                    ("BACKSIG", round(backsig, 3), "Background sigma"),
                    ("BACKSKEW", round(backskew, 3), "Background skew"),
                ],
                extra_hdus=extra,
            )
            log.info(f"Tile image and weight written in {time.time() - tpair:.1f}s")
            remove_file(path_coadd_tmp)
            remove_file(path_weight_tmp)

            # Old image out, then the new clip log and weight, then the new image: an
            # interrupted replacement never leaves an old image with a new weight or log;
            # an old image that cannot be removed stops here. The setup record goes to qc/
            # (move_file: across filesystems rsync publishes via a temporary name)
            with contextlib.suppress(FileNotFoundError):
                os.remove(self.setup.path_coadd)
            for src, dst in (
                (path_cliplog_tmp, self.setup.path_coadd_cliplog),
                (path_weight_out_tmp, self.setup.path_coadd_weight),
                (path_image_out_tmp, self.setup.path_coadd),
            ):
                move_file(src, dst)
                remove_file(src)
            self.setup.write_sidecar()

            # Remove swap dir
            shutil.rmtree(swap_dir, ignore_errors=True)

            # Remove temporary coadd header
            remove_file(path_coadd_tmp_hdr)

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def build_statistics(self):
        """Compute per-pawprint statistics images (MJD, nimg, exptime, astrometric RMS)."""
        # Processing info
        print_header(
            header="IMAGE STATISTICS", silent=self.setup.silent, left=None, right=None
        )
        log = logging.getLogger(__name__)
        log.info(f"Building image statistics for {self.n_files} files")
        tstart = time.time()

        # Find weights. For resampled frames this resolves to the local
        # SWarp-resampled *.weight.fits sidecars (the per-image weights in the
        # frame's own geometry), not to the global master weight.
        master_weights = self.get_master_weight_global()

        # Reference MJD subtracted from the integer plane: SWarp writes float32, and
        # the weighted mean of raw integer MJDs (~5.8e4) is quantised to 337 s when a
        # set straddles UT midnight. Small offsets (0, 1, 2, ...) average exactly.
        # combine_mjd_images adds the reference back (read from MJDREF). The
        # reference is fixed survey-wide so that mosaics can combine statistics
        # of tiles from different nights; |MJD - 59000| < 4096 d (2009-2031)
        # keeps the float32 error across UT midnight <= 10.5 s.
        mjd_ref = 59000.0

        # Create temporary output paths
        folder_statistics = self.setup.folders["statistics"]
        paths_nimg = [
            folder_statistics + bn.replace(".fits", ".nimg.fits")
            for bn in self.basenames
        ]
        paths_exp = [
            folder_statistics + bn.replace(".fits", ".exptime.fits")
            for bn in self.basenames
        ]
        paths_mjd_frac = [
            folder_statistics + bn.replace(".fits", ".mjd.frac.fits")
            for bn in self.basenames
        ]
        paths_mjd_int = [
            folder_statistics + bn.replace(".fits", ".mjd.int.fits")
            for bn in self.basenames
        ]
        paths_weight = [
            folder_statistics + bn.replace(".fits", ".weight.fits")
            for bn in self.basenames
        ]

        # Statistics grid: blocks of binning x binning pixels (statistics_grid)
        binning = round(1 / self.setup.image_statistics_resize_factor)
        if abs(binning * self.setup.image_statistics_resize_factor - 1) > 1e-9:
            raise PipelineValueError(
                f"image_statistics_resize_factor "
                f"{self.setup.image_statistics_resize_factor} is not 1 / integer",
                logger=log,
            )

        # Loop over files
        for idx_file in range(self.n_files):
            """
            I have to cheat here to get a 64bit MJD value in the coadd Swarp only
            produces 32 bit coadds for some reason, even if all input files (including
            weights) are passed as 64 bit images and the coadd header
            includes BITPIX=-64.
            """

            # Check if the file is already there and skip if it is
            if (
                check_file_exists(
                    file_path=paths_weight[idx_file], silent=self.setup.silent
                )
                and not self.setup.overwrite
            ):
                continue

            # Print processing info
            message_calibration(
                n_current=idx_file + 1,
                n_total=len(self),
                name=self.paths_full[idx_file],
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )

            # Make primary header
            hdr_prime = fits.Header()
            hdr_prime["OFFSET_I"] = self.read_from_prime_headers(keywords=["OFFSET_I"])[
                0
            ][idx_file]
            hdr_prime["MJDREF"] = (mjd_ref, "Reference MJD subtracted from mjd.int")

            # Create output HDULists
            hdul_nimg = fits.HDUList(hdus=[fits.PrimaryHDU(header=hdr_prime.copy())])
            hdul_exptime = fits.HDUList(hdus=[fits.PrimaryHDU(header=hdr_prime.copy())])
            hdul_mjd_int = fits.HDUList(hdus=[fits.PrimaryHDU(header=hdr_prime.copy())])
            hdul_mjd_frac = fits.HDUList(
                hdus=[fits.PrimaryHDU(header=hdr_prime.copy())]
            )
            hdul_weights = fits.HDUList(hdus=[fits.PrimaryHDU(header=hdr_prime.copy())])

            # Loop over extensions
            for idx_hdu in range(len(self.iter_data_hdu[idx_file])):
                # Read header
                header_original = self.headers_data[idx_file][idx_hdu]

                # Coarse grid shared by all images on the projection (exact blocks)
                header_coarse, (s1, e1, s2, e2) = statistics_grid(
                    header=header_original, binning=binning
                )
                wcs_resized = header2wcs(header_coarse)

                # Get shape
                shape = wcs_resized.pixel_shape[::-1]

                # Create image statistics arrays
                arr_nimg = np.full(shape, fill_value=1, dtype=np.uint16)
                arr_exptime = np.full(
                    shape,
                    fill_value=self.dit[idx_file] * self.ndit[idx_file],
                    dtype=np.float32,
                )
                mjd_frac, mjd_int = np.modf(self.mjd[idx_file])
                arr_mjd_int = np.full(
                    shape, fill_value=mjd_int - mjd_ref, dtype=np.float32
                )
                arr_mjd_frac = np.full(shape, fill_value=mjd_frac, dtype=np.float32)
                # Astrometric floor is self-calibrated on the coadded tile vs Gaia
                # in build_statistics_tables, not carried as a per-pawprint image.

                # Read weight
                weight_hdu = fits.getdata(
                    master_weights.paths_full[idx_file], idx_hdu + 1
                )

                # Block mean of the zero-padded weight on the coarse grid
                weight = np.nan_to_num(weight_hdu, nan=0.0, posinf=0.0, neginf=0.0)
                weight = np.pad(np.clip(weight, 0, None), ((s2, e2), (s1, e1)))
                arr_weight = weight.reshape(shape[0], binning, shape[1], binning).mean(
                    axis=(1, 3), dtype=np.float32
                )

                # Mask arrays where weight is 0
                # w0 = arr_weight / np.nanmedian(arr_weight) <= 0.00001
                # arr_nimg[w0], arr_exptime[w0], arr_mjdeff[w0] = 0, 0, np.nan

                # Create header and modify specifically for MJD
                header_resized = wcs_resized.to_header()

                # Extend HDULists
                hdul_nimg.append(
                    fits.ImageHDU(data=arr_nimg, header=header_resized)  # noqa
                )
                hdul_exptime.append(
                    fits.ImageHDU(data=arr_exptime, header=header_resized)  # noqa
                )
                hdul_mjd_frac.append(
                    fits.ImageHDU(data=arr_mjd_frac, header=header_resized)  # noqa
                )
                hdul_mjd_int.append(
                    fits.ImageHDU(data=arr_mjd_int, header=header_resized)  # noqa
                )
                hdul_weights.append(
                    fits.ImageHDU(
                        data=arr_weight.astype(np.float32),  # noqa
                        header=header_resized,
                    )
                )

            # Write all statistics to local temp, then move them into place
            tmpdir_stats = make_system_tempdir(base_dir=self.setup.local_cache_dir)
            stats_map = [
                (hdul_nimg, paths_nimg[idx_file]),
                (hdul_exptime, paths_exp[idx_file]),
                (hdul_mjd_frac, paths_mjd_frac[idx_file]),
                (hdul_mjd_int, paths_mjd_int[idx_file]),
                (hdul_weights, paths_weight[idx_file]),
            ]
            try:
                for hdul, final_path in stats_map:
                    tmp_path = tmpdir_stats + os.path.basename(final_path)
                    hdul.writeto(tmp_path, overwrite=True)
                for _, final_path in stats_map:
                    move_file(tmpdir_stats + os.path.basename(final_path), final_path)
            finally:
                remove_directory(tmpdir_stats)

        # Stellar window variance per detector for the WIN window cap
        if self.setup.sex_winpos_cap:
            self.write_window_variances()

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def write_window_variances(self):
        """Add ``WINVAR`` (stellar window sigma^2, arcsec^2) to the statistics weights.

        One value per detector HDU of each per-pawprint statistics weight image, from
        the pawprint's SCAMP catalogue and ``.ahead`` (``stellar_window_variances``);
        detectors are matched by chip number. Files that already carry it are skipped,
        also with overwrite (a rebuilt statistics file has no WINVAR; a mosaic's
        symlinked tile files keep theirs). Needs the tile's processing folder: mosaics
        read the values through their statistics symlinks.
        """
        from vircampype.tools.winposmap import KEY_CHIP, stellar_window_variances

        folder = self.setup.folders["statistics"]
        for idx_file in range(self.n_files):
            path_w = folder + self.basenames[idx_file].replace(".fits", ".weight.fits")
            with fits.open(path_w) as h:
                done = all("WINVAR" in h[k].header for k in range(1, len(h)))
            if done:
                continue
            name = self.basenames[idx_file].split(".proc.final")[0]
            base = f"{self.setup.folders['processed_final']}{name}.proc.final"
            path_cat, path_ahead = f"{base}.scamp.fits.tab", f"{base}.ahead"
            for path in (path_cat, path_ahead):
                if not os.path.isfile(path):
                    raise PipelineFileNotFoundError(
                        f"Window cap: {path} not found. WINVAR is written at tile level "
                        "(SCAMP catalogue + solution of the pawprint); process the tiles "
                        "with sex_winpos_cap before their mosaics"
                    )
            var = stellar_window_variances(path_cat=path_cat, path_ahead=path_ahead)
            with fits.open(path_w, mode="update") as h:
                for idx_hdu in range(len(h) - 1):
                    chip = int(self.headers_data[idx_file][idx_hdu][KEY_CHIP])
                    h[idx_hdu + 1].header["WINVAR"] = (
                        var.get(chip, 0.0),
                        "Stellar WIN window sigma^2 (arcsec^2), 0=unknown",
                    )

    def coadd_statistics_stacks(self, mode):
        """Coadd per-pawprint statistics images into stack-level statistics."""
        # Processing info
        print_header(
            header=f"STACKS STATISTICS {mode.upper()}",
            silent=self.setup.silent,
            left=None,
            right=None,
        )
        log = logging.getLogger(__name__)
        tstart = time.time()

        # Split based on OFFSET ID
        split = self.split_keywords(keywords=["OFFSET_I"])

        # Loop over OFFSETs
        for idx_split in range(len(split)):
            # Grab current files
            files = split[idx_split]

            # Load Swarp setup
            sws = SwarpSetup(setup=files.setup)

            # Get current OFFSET ID
            oidx = files.read_from_prime_headers(keywords=["OFFSET_I"])[0][0]

            # Get weight paths
            weights = [p.replace(mode, "weight") for p in files.paths_full]

            # Check for existence of weight maps
            if np.sum([os.path.isfile(w) for w in weights]) != len(files):
                raise ValueError("Images and weights not synced")

            # Construct output paths for current stack
            path_stack = (
                f"{self.setup.folders['stacks']}"
                f"{self.setup.name}_{oidx:02d}.stack.{mode}.fits"
            )

            # Check if file already exists
            if (
                check_file_exists(file_path=path_stack, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                continue

            # Print processing info
            message_calibration(
                n_current=idx_split + 1,
                n_total=len(split),
                name=path_stack,
                d_current=None,
                d_total=None,
                silent=self.setup.silent,
            )

            # Generate temporary coadd and coadd weight names on local disk

            # Loop over extensions
            paths_temp_stacks, paths_temp_weights = [], []
            for idx_data_hdu, idx_iter_hdu in zip(
                files.iter_data_hdu[0], range(len(files.iter_data_hdu[0]))
            ):
                # Construct output path
                paths_temp_stacks.append(
                    make_path_system_tempfile(
                        prefix="swarp_",
                        suffix=".fits",
                        base_dir=self.setup.local_cache_dir,
                    )
                )
                paths_temp_weights.append(
                    f"{os.path.splitext(paths_temp_stacks[-1])[0]}.weight.fits"
                )

                # Modify file paths with current extension
                paths_image_mod = [f"{x}[{idx_data_hdu}]" for x in files.paths_full]
                paths_weight_mod = [f"{x}[{idx_data_hdu}]" for x in weights]

                # Build swarp options
                cache_base = self.setup.local_cache_dir or tempfile.gettempdir()
                swap_dir = tempfile.mkdtemp(prefix="swarp_swap_", dir=cache_base)
                ss = yml2config(
                    path_yml=sws.preset_coadd,
                    imageout_name=paths_temp_stacks[-1],
                    weightout_name=paths_temp_weights[-1],
                    skip=["weight_thresh"],
                    weight_image=",".join(paths_weight_mod),
                    nthreads=self.setup.n_jobs_swarp,
                    combine_type=self.setup.image_statistics_combine_type[mode],
                    vmem_dir=swap_dir,
                    vmem_max=self.setup.swarp_vmem_max,
                    mem_max=self.setup.swarp_mem_max,
                    combine_bufsize=self.setup.swarp_combine_bufsize,
                )

                # Construct final command
                cmd = (
                    f"{sws.bin} {' '.join(paths_image_mod)} "
                    f"-c {sws.default_config} {ss}"
                )

                # Run Swarp in bash (zsh does not understand the [ext] options);
                # SWarp empties its swap dir, we remove it
                try:
                    run_command_shell(
                        cmd=cmd, shell="bash", silent=True, raise_on_error=True
                    )
                finally:
                    shutil.rmtree(swap_dir, ignore_errors=True)

            # Create MEF image. paths_temp_stacks is already in detector order;
            # do NOT sort it -- the temp names are random UUIDs, so sorting would
            # scramble the detector->extension mapping.
            make_mef_image(
                paths_input=paths_temp_stacks,
                overwrite=self.setup.overwrite,
                path_output=path_stack,
                primeheader=None,
                cache_dir=self.setup.local_cache_dir,
            )

            # Convert data types
            if "nimg" in mode.lower():
                convert_bitpix_image(path=path_stack, new_type=np.uint16)
            elif "exptime" in mode.lower():
                convert_bitpix_image(path=path_stack, new_type=np.float32)
            elif "mjd" in mode.lower():
                convert_bitpix_image(path=path_stack, new_type=np.float32)
            else:
                raise ValueError

            # Remove temporary files
            [remove_file(f) for f in paths_temp_stacks]
            [remove_file(f) for f in paths_temp_weights]

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    def coadd_statistics_tile(self, mode):
        """Coadd per-pawprint statistics images into tile-level statistics."""
        # Processing info
        print_header(
            header=f"TILE STATISTICS {mode.upper()}",
            silent=self.setup.silent,
            left=None,
            right=None,
        )
        log = logging.getLogger(__name__)
        tstart = time.time()

        # Construct output path
        outpath_final = self.setup.path_coadd.replace(".fits", f".{mode}.fits")
        outpath_final_weight = outpath_final.replace(".fits", ".weight.fits")
        log.info(
            f"Building tile statistics ({mode}): {os.path.basename(outpath_final)}"
        )

        # Check if file already exists
        if (
            check_file_exists(file_path=outpath_final, silent=self.setup.silent)
            and not self.setup.overwrite
        ):
            log.info("File already exists, skipping")
            print_elapsed(tstart, logger=log)
            return

        # Generate temporary coadd and coadd weight names on local disk
        outpath_temp = make_path_system_tempfile(
            prefix="swarp_",
            suffix=".fits",
            base_dir=self.setup.local_cache_dir,
        )
        outpath_temp_weight = outpath_temp.replace(".fits", ".weight.fits")

        # Get weight paths
        paths_weight = [p.replace(mode, "weight") for p in self.paths_full]

        if np.sum([os.path.isfile(w) for w in paths_weight]) != self.n_files:
            raise ValueError("Not all images have weights")

        # Load Swarp setup
        sws = SwarpSetup(setup=self.setup)

        # Save file lists to temporary folder
        path_temp_images = self.setup.folders["temp"] + "swarp_images.lis"
        path_temp_weights = self.setup.folders["temp"] + "swarp_weights.lis"

        with open(path_temp_images, "w") as f1, open(path_temp_weights, "w") as f2:
            f1.write("\n".join(self.paths_full))
            f2.write("\n".join(paths_weight))

        cache_base = self.setup.local_cache_dir or tempfile.gettempdir()
        swap_dir = tempfile.mkdtemp(prefix="swarp_swap_", dir=cache_base)
        ss = yml2config(
            path_yml=sws.preset_coadd,
            weight_image=f"@{path_temp_weights}",
            imageout_name=outpath_temp,
            weightout_name=outpath_temp_weight,
            combine_type=self.setup.image_statistics_combine_type[mode],
            nthreads=self.setup.n_jobs_swarp,
            skip=["weight_thresh", "weight_suffix"],
            vmem_dir=swap_dir,
            vmem_max=self.setup.swarp_vmem_max,
            mem_max=self.setup.swarp_mem_max,
            combine_bufsize=self.setup.swarp_combine_bufsize,
        )

        # Construct commands for source extraction
        cmd = f"{sws.bin} @{path_temp_images} -c {sws.default_config} {ss}"

        # Run Swarp (percentage bar from the growing output files); SWarp empties
        # its swap dir, we remove it
        try:
            run_command_shell(
                cmd=cmd,
                silent=True,
                label=f"Coadding {os.path.basename(outpath_final)}",
                raise_on_error=True,
                **_swarp_progress_kwargs(
                    self.setup, [outpath_temp, outpath_temp_weight]
                ),
            )
        finally:
            shutil.rmtree(swap_dir, ignore_errors=True)

        # Move temp to final
        shutil.move(outpath_temp, outpath_final)
        shutil.move(outpath_temp_weight, outpath_final_weight)
        log.info(f"Written: {outpath_final}")

        # Remove temp files
        remove_file(path_temp_images)
        remove_file(path_temp_weights)

        # Convert data types
        if "nimg" in mode.lower():
            convert_bitpix_image(path=outpath_final, new_type=np.uint16)
        elif "exptime" in mode.lower():
            convert_bitpix_image(path=outpath_final, new_type=np.float32)
        elif "mjd" in mode.lower():
            convert_bitpix_image(path=outpath_final, new_type=np.float32)
        else:
            raise ValueError

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )


class Stacks(SkyImages):
    """Coadded images per offset position (one per jitter set)."""

    def __init__(self, setup, file_paths=None):
        super(Stacks, self).__init__(setup=setup, file_paths=file_paths)


class Pawprints(SkyImages):
    """Single-exposure pawprint products, one MEF per raw exposure."""

    def __init__(self, setup, file_paths=None):
        super(Pawprints, self).__init__(setup=setup, file_paths=file_paths)


class Tile(SkyImages):
    """Deep coadd tile combining all offset positions."""

    use_gainref = True
    dual_detection = True

    def __init__(self, setup, file_paths=None):
        super(Tile, self).__init__(setup=setup, file_paths=file_paths)

    @property
    def iter_data_hdu(self):
        """The primary of the tile image (a PHASE3PROVENANCE extension may follow)."""
        for path, hdrs in zip(self.paths_full, self.headers):
            if hdrs[0].get("NAXIS") != 2:
                raise PipelineValueError(
                    f"{path} has no image in the primary (v3.0 MEF tile?): reset the "
                    "run from 'tile'"
                )
        return [range(0, 1) for _ in self.headers]

    @property
    def paths_weights(self):
        """The weight file of each tile image (``<name>.weight.fits``)."""
        return [p.removesuffix(".fits") + ".weight.fits" for p in self.paths_full]

    @property
    def paths_sextractor(self):
        """The tile image, its primary in SExtractor's ``file.fits[n]`` syntax."""
        return [f"{p}[0]" for p in self.paths_full]

    @property
    def paths_sextractor_weights(self):
        """The weight file of each tile image."""
        return self.paths_weights

    def build_psf_mix(self, exposures: SkyImagesResampled | None) -> None:
        """
        Write ``<tile>.psfmix.fits`` with all that the PSF photometry needs of the exposures
        (tools/psfmix.py).

        Parameters
        ----------
        exposures : SkyImagesResampled | None
            The exposures the tile was made from, with their PSF models in the folder
            ``psf``. None: they are gone, the file of an earlier run is checked instead.
        """
        from vircampype.tools.psfinputs import psf_inputs, read_clip_log
        from vircampype.tools.psfmix import check_mix, mix_id, write_mix
        from vircampype.tools.psfwing import measure_wings

        print_header(header="TILE PSF", silent=self.setup.silent, right=None)
        path = self.setup.path_coadd_psfmix
        path_tile, path_weight = self.paths_full[0], self.paths_weights[0]
        if exposures is None:
            check_mix(path, path_tile, path_weight)
        else:
            inputs = psf_inputs(
                path_tile, exposures.paths_tile_inputs, exposures.paths_saturation_maps
            )
            clip_log = read_clip_log(self.setup.path_coadd_cliplog, inputs)
            path_2mass = self.get_master_photometry().paths_full[0]
            wings = measure_wings(inputs, path_2mass, clip_log)
            write_mix(path, inputs, self.setup.folders["psf"], wings, clip_log)
        logging.getLogger(__name__).info(f"PSF of the tile: {path}, ID {mix_id(path)}")

    def build_psf_catalog(self) -> None:
        """
        PSF photometry of the tile with the PSF of ``<tile>.psfmix.fits``: fit, zero
        point, links to the source list, and the catalog ``<tile>.psf.sources.fits``
        (tools/psffit.py, psfrows.py, psfcatalog.py). ``<tile>.psf.qc.fits`` keeps what
        the QC plots need of the model and sky of the fit, which are deleted.
        """
        from vircampype.tools import psfcatalog, psfqc, psfrows
        from vircampype.tools.psffit import TileFit
        from vircampype.tools.psfinputs import psf_inputs
        from vircampype.tools.psfmix import mix_id, read_mix

        setup = self.setup
        print_header(header="TILE PSF PHOTOMETRY", silent=setup.silent, right=None)
        path_tile, path_mix = self.paths_full[0], setup.path_coadd_psfmix
        path_images = setup.path_coadd_psf_images
        path_ctab = path_tile.removesuffix(".fits") + ".full.fits.ctab"

        # All inputs are read and checked before the fit, which takes long
        mix, identity = read_mix(path_mix, path_tile), mix_id(path_mix)
        logging.getLogger(__name__).info(f"PSF from {path_mix}, ID {identity}")
        inputs = psf_inputs(path_tile, detectors=mix.detectors)
        header = fits.getheader(path_tile)
        master = self.get_master_photometry()
        reference = psfrows.read_reference(master, inputs.band, path_ctab)
        sx = psfrows.read_sx(setup.path_coadd_sources, path_ctab, header)
        gaia = psfqc.read_gaia(self.get_master_astrometry())
        floor = psfcatalog.photometric_floor(
            setup.psf_photometric_error_floor, inputs.band
        )
        psfcatalog.check_inputs(path_tile, reference, mix.tile_law)
        fit = TileFit(
            inputs=inputs,
            path_background=setup.path_coadd_background,
            mix=mix,
            n_workers=setup.n_jobs_psf,
        )
        try:
            with fit:
                k_sigma, blocks = fit.noise()
                cat = fit.fit(k_sigma, blocks, path_images)
            # without the processes of the fit, which keep their memory
            zp, share, calibrators = psfrows.zero_point(
                fit.tile.name, cat, header, reference
            )
            psfrows.assign_sources(sx, cat, fit.tile.fwhm, fit.match_px)
            positions = psfcatalog.calibrate_positions(
                fit.tile.name, cat, header, share, gaia
            )
            catalog = psfcatalog.build_catalog(
                rows=cat,
                sx=sx,
                inputs=inputs,
                positions=positions,
                reference=reference,
                law=mix.tile_law,
                zp=zp[0],
                floor=floor,
                survey=setup.survey_name,
            )
            mag5 = psfcatalog.limiting_magnitude(fit.tile.name, catalog, share)
            # the catalog last: it is then never without the file of its plots
            psfqc.write_residuals(
                path=setup.path_coadd_psf_qc,
                catalog=catalog,
                fitted=cat,
                share=share,
                calibrators=calibrators,
                ref=reference,
                inputs=inputs,
                path_images=path_images,
                mix_id=identity,
            )
            psfcatalog.write_catalog(
                path=setup.path_coadd_psf_sources,
                catalog=catalog,
                inputs=inputs,
                floor=floor,
                limits=reference.limits,
                zero_point=zp,
                k_sigma=k_sigma,
                mix_id=identity,
                wing_radius=mix.wing_radius,
                positions=positions,
                mag5=mag5,
            )
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.remove(path_images)

    def plot_qc_psf_photometry(self) -> None:
        """QC plots of the PSF catalog (tools/psfqc.py), all from files on disk."""
        from vircampype.tools import psfqc, psfrows
        from vircampype.tools.detection import read_background
        from vircampype.tools.psfinputs import positive_card, psf_inputs
        from vircampype.tools.psfmix import read_mix

        setup = self.setup
        print_header(header="TILE QC PSF PHOTOMETRY", silent=setup.silent, right=None)
        path_tile, path = self.paths_full[0], setup.path_coadd_psf_sources
        mix = read_mix(setup.path_coadd_psfmix, path_tile)
        inputs = psf_inputs(path_tile, detectors=mix.detectors)
        header = fits.getheader(path_tile)
        reference = psfrows.read_reference(
            self.get_master_photometry(),
            inputs.band,
            path_tile.removesuffix(".fits") + ".full.fits.ctab",
        )
        gaia = psfqc.read_gaia(self.get_master_astrometry())
        sources = psfqc.read_sources(setup.path_coadd_sources)
        background = read_background(setup.path_coadd_background)[0]
        fwhm = positive_card(background, "FWHMPIX", setup.path_coadd_background)

        # the rows of the fit from the catalog; share and calibrators are not in it
        catalog = psfqc.read_catalog(path)
        fitted = psfqc.fitted_rows(path, catalog, sources, header)
        residuals = psfqc.read_residuals(setup.path_coadd_psf_qc, len(catalog))
        share, calibrators = residuals.share, residuals.calibrators

        base = f"{setup.folders['qc_photometry']}{setup.name}.psf"
        dpi = setup.qc_plot_dpi
        rows = {"catalog": catalog, "fitted": fitted, "inputs": inputs, "dpi": dpi}
        psfqc.plot_reference(
            path=f"{base}.phot.1D.pdf",
            catalog=catalog,
            ref=reference,
            band=inputs.band,
            dpi=dpi,
        )
        psfqc.plot_compare(
            path=f"{base}.compare.pdf",
            sources=sources,
            ref=reference,
            residuals=residuals,
            **rows,
        )
        psfqc.plot_residuals(path=f"{base}.residuals.pdf", residuals=residuals, dpi=dpi)
        psfqc.plot_phot2d(
            path=f"{base}.phot.2D.pdf",
            share=share,
            ref=reference,
            sources=sources,
            **rows,
        )
        psfqc.plot_detections(path=f"{base}.detections.pdf", sources=sources, **rows)
        psfqc.plot_neighbors(
            path=f"{base}.neighbors.pdf",
            share=share,
            calibrators=calibrators,
            ref=reference,
            fwhm=fwhm,
            **rows,
        )
        psfqc.plot_morphology(path=f"{base}.morphology.pdf", sources=sources, **rows)
        psfqc.plot_astrometry(
            path=f"{base}.astrom.pdf", sources=sources, gaia=gaia, **rows
        )
        psfqc.plot_quality(
            path=f"{base}.quality.pdf",
            catalog=catalog,
            ref=reference,
            inputs=inputs,
            dpi=dpi,
        )


class MasterSky(MasterImages):
    """Master sky frames with per-detector sky level and noise metadata."""

    def __init__(self, setup, file_paths=None):
        super(MasterSky, self).__init__(setup=setup, file_paths=file_paths)

    _sky = None

    @property
    def sky(self):
        """
        Reads sky levels from headers.

        Returns
        -------
        List
            List of sky levels.

        """

        # Check if _sky determined
        if self._sky is not None:
            return self._sky

        self._sky = self._read_sequence_from_data_headers(
            keyword="HIERARCH PYPE SKY MEAN"
        )
        return self._sky

    _noise = None

    @property
    def noise(self):
        """
        Reads sky noise levels from headers.

        Returns
        -------
        List
            List of sky noise levels.

        """

        # Check if _sky determined
        if self._noise is not None:
            return self._noise

        self._noise = self._read_sequence_from_data_headers(
            keyword="HIERARCH PYPE SKY NOISE"
        )
        return self._noise

    _sky_mjd = None

    @property
    def sky_mjd(self):
        """
        Reads sky levels from headers.

        Returns
        -------
        List
            List of sky levels.

        """

        # Check if _sky determined
        if self._sky_mjd is not None:
            return self._sky_mjd

        self._sky_mjd = self._read_sequence_from_data_headers(
            keyword="HIERARCH PYPE SKY MJD"
        )
        return self._sky_mjd

    # =========================================================================== #
    # QC
    # =========================================================================== #
    def paths_qc_plots(self, paths, mode):
        """
        Generates paths for QC plots

        Parameters
        ----------
        paths : iterable
            Input paths to override internal paths
        mode : str
            QC mode. Can be either "sky" or "sky_stability".

        Returns
        -------
        iterable
            List of paths.
        """

        if paths is None:
            if mode == "sky":
                return [
                    f"{self.setup.folders['qc_sky']}{fp}.pdf" for fp in self.basenames
                ]
            elif mode == "sky_stability":
                return [
                    f"{self.setup.folders['qc_sky']}{fp}_stability.pdf"
                    for fp in self.basenames
                ]
            else:
                raise ValueError(f"Unknown QC sky plot mode: {mode}")
        else:
            return paths

    def qc_plot_sky(self, paths=None, axis_size=5):
        """
        Generates a simple QC plot for BPMs.

        Parameters
        ----------
        paths : list, optional
            Paths of the QC plot files. If None (default), use relative paths.
        axis_size : int, float, optional
            Axis size. Default is 5.

        """

        # Import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator, MaxNLocator

        # Plot paths
        paths = self.paths_qc_plots(paths=paths, mode="sky")

        for sky, noise, mjd, path in zip(self.sky, self.noise, self.sky_mjd, paths):
            # Get plot grid
            fig, axes = get_plotgrid(
                layout=self.setup.fpa_layout, xsize=axis_size, ysize=axis_size
            )
            axes = axes.ravel()

            # Helpers (filter out invalid -1.0 sentinel / non-positive / non-finite triplets)
            valid_per_det = []
            for s, n, m in zip(sky, noise, mjd):
                s_arr = np.asarray(s, dtype=float)
                n_arr = np.asarray(n, dtype=float)
                m_arr = np.asarray(m, dtype=float)
                ok = (
                    np.isfinite(s_arr)
                    & (s_arr > 0)
                    & np.isfinite(n_arr)
                    & (n_arr > 0)
                    & np.isfinite(m_arr)
                    & (m_arr > 0)
                )
                valid_per_det.append((s_arr[ok], n_arr[ok], m_arr[ok]))

            if not any(len(m) > 0 for _, _, m in valid_per_det):
                plt.close("all")
                continue

            all_mjd = np.concatenate([m for _, _, m in valid_per_det if len(m) > 0])
            all_sky = np.concatenate([s for s, _, _ in valid_per_det if len(s) > 0])
            all_noise = np.concatenate([n for _, n, _ in valid_per_det if len(n) > 0])

            mjd_floor = np.floor(np.min(all_mjd))
            xmin, xmax = (
                0.999 * np.min(24 * (all_mjd - mjd_floor)),
                1.001 * np.max(24 * (all_mjd - mjd_floor)),
            )
            maxnoise = float(np.max(all_noise))
            ymin, ymax = (
                0.98 * np.min(all_sky) - maxnoise,
                1.02 * np.max(all_sky) + maxnoise,
            )

            # Plot
            for idx, (s_det, n_det, m_det) in enumerate(valid_per_det):
                # Grab axes
                ax = axes[idx]

                # Plot sky levels
                if len(s_det) > 0:
                    ax.scatter(
                        24 * (m_det - mjd_floor),
                        s_det,
                        c="#DC143C",
                        lw=0,
                        s=40,
                        alpha=1,
                        zorder=1,
                        rasterized=True,
                    )
                    ax.errorbar(
                        24 * (m_det - mjd_floor),
                        s_det,
                        yerr=n_det,
                        ecolor="#101010",
                        fmt="none",
                        zorder=0,
                    )

                # Annotate detector ID
                ax.annotate(
                    f"Det.ID: {idx + 1:0d}",
                    xy=(0.04, 0.04),
                    xycoords="axes fraction",
                    ha="left",
                    va="bottom",
                )

                # Modify axes
                if idx >= self.setup.fpa_layout[0] * (self.setup.fpa_layout[1] - 1):
                    ax.set_xlabel(f"MJD (h) + {mjd_floor:0n}d")
                else:
                    ax.axes.xaxis.set_ticklabels([])
                if idx % self.setup.fpa_layout[0] == 0:
                    ax.set_ylabel("ADU")
                else:
                    ax.axes.yaxis.set_ticklabels([])

                # Set ranges
                ax.set_xlim(
                    xmin=floor_value(data=xmin, value=0.02),
                    xmax=ceil_value(data=xmax, value=0.02),
                )
                ax.set_ylim(
                    ymin=floor_value(data=ymin, value=50),
                    ymax=ceil_value(data=ymax, value=50),
                )

                # Set ticks
                ax.xaxis.set_major_locator(MaxNLocator(5))
                ax.xaxis.set_minor_locator(AutoMinorLocator())
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.yaxis.set_minor_locator(AutoMinorLocator())

                # Hide first tick label
                xticks, yticks = ax.xaxis.get_major_ticks(), ax.yaxis.get_major_ticks()
                xticks[0].set_visible(False)
                yticks[0].set_visible(False)

            # Save plot
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="tight_layout : falling back to Agg renderer"
                )
                fig.savefig(path, bbox_inches="tight", dpi=self.setup.qc_plot_dpi)
            plt.close("all")

    def qc_plot_sky_stability(self, paths=None, axis_size=5):
        """Plot sky level time-series for each detector to assess stability."""
        # Import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator, MaxNLocator

        # Plot paths
        paths = self.paths_qc_plots(paths=paths, mode="sky_stability")

        for sky, noise, mjd, path in zip(self.sky, self.noise, self.sky_mjd, paths):
            # Filter out invalid -1.0 sentinel / non-finite triplets
            det_series = []
            for s, n, m in zip(sky, noise, mjd):
                s_arr = np.asarray(s, dtype=float)
                n_arr = np.asarray(n, dtype=float)
                m_arr = np.asarray(m, dtype=float)
                ok = (
                    np.isfinite(s_arr)
                    & (s_arr > 0)
                    & np.isfinite(n_arr)
                    & (n_arr > 0)
                    & np.isfinite(m_arr)
                    & (m_arr > 0)
                )
                if np.any(ok):
                    s_ok = s_arr[ok]
                    det_series.append((s_ok - np.median(s_ok), m_arr[ok]))
            if not det_series:
                continue

            all_mjd = np.concatenate([m for _, m in det_series])
            all_sky = np.concatenate([s for s, _ in det_series])
            mjd_floor = np.floor(np.min(all_mjd))
            xmin, xmax = (
                0.999 * np.min(24 * (all_mjd - mjd_floor)),
                1.001 * np.max(24 * (all_mjd - mjd_floor)),
            )
            ymin, ymax = float(np.min(all_sky)), float(np.max(all_sky))

            # Create figure
            fig, ax = plt.subplots(
                nrows=1, ncols=1, **{"figsize": [axis_size, axis_size * 0.6]}
            )

            for ss, mm in det_series:
                ax.plot(24 * (mm - mjd_floor), ss, alpha=0.75)

            # Labels
            ax.set_xlabel(f"MJD (h) + {mjd_floor:0n}d")
            ax.set_ylabel("Sky level - median (ADU)")

            # Set ranges
            ax.set_xlim(
                xmin=floor_value(data=xmin, value=0.02),
                xmax=ceil_value(data=xmax, value=0.02),
            )
            ax.set_ylim(
                ymin=floor_value(data=ymin, value=10),
                ymax=ceil_value(data=ymax, value=10),
            )

            # Set ticks
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_minor_locator(AutoMinorLocator())

            # Save plot
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="tight_layout : falling back to Agg renderer"
                )
                fig.savefig(path, bbox_inches="tight", dpi=self.setup.qc_plot_dpi)
            plt.close("all")


class MasterSourceMask(MasterImages):
    """Master source masks used to exclude sources during sky construction."""

    def __init__(self, setup, file_paths=None):
        super(MasterSourceMask, self).__init__(setup=setup, file_paths=file_paths)

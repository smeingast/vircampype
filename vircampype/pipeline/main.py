import functools
import glob
import json
import logging
import math
import operator
import os.path
import resource
import shlex
import shutil
import sys
import time

from vircampype.fits.common import FitsFiles
from vircampype.fits.images.common import FitsImages
from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.pipeline.logsetup import configure_logging, get_logger
from vircampype.pipeline.setup import Setup
from vircampype.pipeline.status import PipelineStatus, check_status_version
from vircampype.tools.astromatic import (
    check_ahead_gaia,
    verify_sextractor_multi_seeing,
    verify_sextractor_winpos_cap,
)
from vircampype.tools.completeness import qc_completeness_tile
from vircampype.tools.fitstools import (
    build_qc_summary,
    combine_mjd_images,
    compress_images,
)
from vircampype.tools.gaiatools import check_gaia_cards
from vircampype.tools.messaging import print_end, print_stage_skip, print_start
from vircampype.tools.satmap import saturation_map_path
from vircampype.tools.systemtools import *


def _max_rss_gb() -> float:
    """Peak resident set size of this process in GB (bytes on macOS, kB elsewhere)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**30 if sys.platform == "darwin" else 2**20)


def pipeline_step(status_attr: str, *, message: str, guard: str | None = None):
    """Decorator that wraps a Pipeline method with status-check boilerplate.

    Skips execution if the step is already done (prints a warning instead).
    Optionally skips silently if a guard attribute on ``self`` is None.
    On success, sets the status flag to True automatically.

    Parameters
    ----------
    status_attr : str
        Name of the boolean attribute on ``self.status``.
    message : str
        Label used in the "already done" warning (e.g. ``"MASTER-BPM"``).
    guard : str, optional
        If given, the method is skipped entirely when
        ``getattr(self, guard)`` is None (data not available).
    """

    def decorator(method):
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            log = logging.getLogger(__name__)
            if guard is not None and getattr(self, guard) is None:
                log.debug(f"Skipping {message}: guard '{guard}' is None")
                return
            if getattr(self.status, status_attr):
                # Expected resume skip: INFO not warning; one console line per
                # stage.
                log.info(f"Skipping {message}: already complete")
                if not self.setup.silent:
                    print_stage_skip(message)
                return
            log.info(f"START {message}")
            t0 = time.monotonic()
            method(self, *args, **kwargs)
            self.update_status(**{status_attr: True})
            log.info(
                f"DONE {message} ({time.monotonic() - t0:.0f} s, "
                f"process max RSS so far {_max_rss_gb():.1f} GB incl. mmap; status {status_attr} set)"
            )

        return wrapper

    return decorator


# Files the archive never compresses (besides the products)
_ARCHIVE_KEEP = (".background.fits", ".winsig.map.fits")


def _notify_on_completion(method):
    """Decorator that times a pipeline processor and sends a Pushover notification."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        t0 = print_start(obj=self.setup.name)
        try:
            method(self, *args, **kwargs)
        except Exception as e:
            # When the pipeline is driven externally (not via worker.py), this
            # is the only place the failure can reach the file log.
            logging.getLogger(__name__).exception("Pipeline processing failed")
            self._notify_pushover(f"Failed with {type(e).__name__}: {e}")
            raise
        elapsed = time.time() - t0
        print_end(tstart=t0, logger=self.log)
        self._notify_pushover(f"Processing finished in {elapsed / 60:.1f} min.")

    return wrapper


class Pipeline:
    """Top-level pipeline orchestrator for VIRCAM data processing.

    Loads a ``Setup`` from a YAML configuration file, tracks processing
    progress via ``PipelineStatus``, and exposes the full calibration and
    science reduction chain as checkpoint-guarded methods.

    Parameters
    ----------
    setup : str or dict or Setup
        Pipeline configuration (YAML path, dict, or ``Setup`` instance).
    reset_status : bool, optional
        If True, reset all pipeline progress flags on initialisation.
    """

    def __init__(self, setup, reset_status=False, **kwargs):
        self.setup = Setup.load_pipeline_setup(setup, **kwargs)

        # Start logging
        configure_logging(self.setup)
        self.log = get_logger()

        self.log.info("Initializing Pipeline")
        self.log.info(f"Pipeline setup: {json.dumps(self.setup.to_dict, indent=4)}")

        # Instantiate status
        self.log.info("Instantiating pipeline status")
        self.status = PipelineStatus()

        # Read or reset status (skip loading when reset_status=True so a
        # corrupted pipeline_status.p never blocks recovery)
        self.path_status = os.path.join(self.setup.folders["temp"], "pipeline_status.p")
        if reset_status:
            check_status_version(self.path_status)
            self.reset_status()
            self.log.info("Pipeline status has been reset.")
        else:
            self.log.info("Try to read previous pipeline status")
            try:
                self.status.load(path=self.path_status)
                self.log.info(f"Previous pipeline status found at {self.path_status}")
            except FileNotFoundError:
                self.log.info(
                    f"No previous pipeline status found at {self.path_status}"
                )

        # Log status
        self.log.info(
            f"Current pipeline status: {json.dumps(self.status.dict, indent=4)}"
        )

        # Verify SExtractor supports multi-seeing (classification of every source list)
        self.log.info("Verifying SExtractor multi-seeing support")
        verify_sextractor_multi_seeing(setup=self.setup)
        self.log.info("SExtractor multi-seeing support verified")
        if self.setup.sex_winpos_cap:
            verify_sextractor_winpos_cap(setup=self.setup)
            self.log.info("SExtractor window-cap support verified")

    # =========================================================================== #
    def __str__(self):
        return self.status.__str__()

    def __repr__(self):
        return self.status.__repr__()

    def update_status(self, **kwargs):
        """Update pipeline status flags and persist to disk."""
        self.status.update(**kwargs)
        self.status.save(path=self.path_status)

    def reset_status(self):
        """Reset all pipeline status flags to False and persist (and drop the marker
        of an archive, which would exempt the run from the resume checks)."""
        self.status.reset()
        self.status.save(path=self.path_status)
        if os.path.isfile(self._path_archive_marker):
            os.remove(self._path_archive_marker)

    # =========================================================================== #
    # Raw files
    @property
    def raw(self):
        return FitsImages.from_folder(
            path=self.setup.folders["raw"],
            pattern=self.setup.pattern_data,
            setup=self.setup,
            exclude=None,
        )

    @property
    def paths_raw(self):
        return self.raw.paths_full

    _raw_split = None

    # =========================================================================== #
    # VIRCAM splitter
    @property
    def raw_split(self):
        if self._raw_split is not None:
            return self._raw_split

        self._raw_split = self.raw.split_types()
        return self._raw_split

    @property
    def raw_science(self):
        return self.raw_split["science"]

    @property
    def raw_offset(self):
        return self.raw_split["offset"]

    @property
    def raw_science_and_offset(self):
        if self.raw_offset is not None:
            return self.raw_science + self.raw_offset
        else:
            return self.raw_science

    @property
    def raw_std(self):
        return self.raw_split["std"]

    @property
    def dark_science(self):
        return self.raw_split["dark_science"]

    @property
    def dark_lin(self):
        return self.raw_split["dark_lin"]

    @property
    def dark_check(self):
        return self.raw_split["dark_check"]

    @property
    def dark_gain(self):
        return self.raw_split["dark_gain"]

    @property
    def dark_all(self):
        parts = [
            d
            for d in (self.dark_science, self.dark_lin, self.dark_gain)
            if d is not None
        ]
        if not parts:
            return None
        return functools.reduce(operator.add, parts)

    @property
    def flat_twilight(self):
        return self.raw_split["flat_twilight"]

    @property
    def flat_lamp_lin(self):
        return self.raw_split["flat_lamp_lin"]

    @property
    def flat_lamp_check(self):
        return self.raw_split["flat_lamp_check"]

    @property
    def flat_lamp_gain(self):
        return self.raw_split["flat_lamp_gain"]

    # =========================================================================== #
    # Processed image data
    @property
    def _paths_processed_basic_science(self):
        return [
            (
                f"{self.setup.folders['processed_basic']}"
                f"{self.raw_science.names[i]}"
                f".proc.basic.fits"
            )
            for i in range(self.raw_science.n_files)
        ]

    @property
    def processed_basic_science(self):
        # Instantiate
        from vircampype.fits.images.sky import SkyImagesProcessedScience

        images = SkyImagesProcessedScience(
            file_paths=self._paths_processed_basic_science, setup=self.setup
        )

        # Consistency check
        if len(images) != len(self.raw_science):
            raise PipelineValueError("Raw and processed science images not matching.")

        return images

    @property
    def _paths_processed_basic_offset(self):
        return [
            (
                f"{self.setup.folders['processed_basic']}"
                f"{self.raw_offset.names[i]}"
                f".proc.basic.fits"
            )
            for i in range(self.raw_offset.n_files)
        ]

    @property
    def processed_basic_offset(self):
        # Return if no offset files
        if self.raw_offset is None:
            return None

        # Instantiate
        from vircampype.fits.images.sky import SkyImagesProcessedOffset

        images = SkyImagesProcessedOffset(
            file_paths=self._paths_processed_basic_offset, setup=self.setup
        )

        # Consistency check
        if len(images) != len(self.raw_offset):
            raise PipelineValueError("Raw and processed offset images not matching.")

        return images

    @property
    def processed_basic_science_and_offset(self):
        if self.processed_basic_offset is not None:
            return self.processed_basic_science + self.processed_basic_offset
        else:
            return self.processed_basic_science

    @property
    def _paths_processed_science_final(self):
        return [
            (
                f"{self.setup.folders['processed_final']}"
                f"{self.raw_science.names[i]}"
                f".proc.final.fits"
            )
            for i in range(self.raw_science.n_files)
        ]

    @property
    def processed_science_final(self):
        # Instantiate
        from vircampype.fits.images.sky import SkyImagesProcessedScience

        images = SkyImagesProcessedScience(
            file_paths=self._paths_processed_science_final, setup=self.setup
        )

        # Consistency check
        if len(images) != len(self.raw_science):
            raise PipelineValueError("Raw and processed science images not matching.")

        return images

    @property
    def _paths_illumination_corrected(self):
        return [
            (
                f"{self.setup.folders['illumcorr']}"
                f"{self.raw_science.names[i]}"
                f".proc.final.ic.fits"
            )
            for i in range(self.raw_science.n_files)
        ]

    @property
    def illumination_corrected(self):
        from vircampype.fits.images.sky import SkyImagesProcessedScience

        paths = self._paths_illumination_corrected
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            raise PipelineFileNotFoundError(
                f"Missing {len(missing)} of {len(paths)} illumination-corrected "
                f"image(s) (e.g. '{missing[0]}')"
            )
        return SkyImagesProcessedScience(file_paths=paths, setup=self.setup)

    @property
    def _paths_resampled(self):
        return [
            (
                f"{self.setup.folders['resampled']}"
                f"{self.raw_science.names[i]}"
                f".proc.final.ic.resamp.fits"
            )
            for i in range(self.raw_science.n_files)
        ]

    @property
    def resampled(self):
        # Instantiate
        from vircampype.fits.images.sky import SkyImagesResampled

        images = SkyImagesResampled(file_paths=self._paths_resampled, setup=self.setup)

        # Consistency check
        if len(images) != len(self.raw_science):
            raise PipelineValueError("Raw and resampled images not matching.")

        return images

    @property
    def _paths_stacks(self):
        return sorted(glob.glob(f"{self.setup.folders['stacks']}*.stack.fits"))

    @property
    def stacks(self):
        # Instantiate
        from vircampype.fits.images.sky import Stacks

        images = Stacks(file_paths=self._paths_stacks, setup=self.setup)

        # Consistency check
        if len(images) != self.setup.n_offset_positions:
            raise PipelineValueError("Stacks incomplete")

        return images

    @property
    def pawprints(self):
        from vircampype.fits.images.sky import Pawprints

        paths = self.resampled.paths_pawprints
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            raise PipelineValueError(
                f"{len(missing)} pawprint products missing (run build_pawprints), "
                f"e.g. {missing[0]}"
            )
        return Pawprints(file_paths=paths, setup=self.setup)

    @property
    def tile(self):
        from vircampype.fits.images.sky import Tile

        return Tile(setup=self.setup, file_paths=self.setup.path_coadd)

    # =========================================================================== #
    # Source catalogs
    @property
    def _paths_sources_processed_final_scamp(self):
        return [
            p.replace(".fits", ".scamp.fits.tab")
            for p in self._paths_processed_science_final
        ]

    @property
    def sources_processed_final_scamp(self):
        # Instantiate
        from vircampype.fits.tables.sextractor import SextractorCatalogs

        catalogs = SextractorCatalogs(
            file_paths=self._paths_sources_processed_final_scamp, setup=self.setup
        )

        # Consistency check
        if len(catalogs) != len(self.processed_science_final):
            raise PipelineValueError("Images and catalogs not matching.")

        # Return
        return catalogs

    @property
    def _paths_sources_processed_illumcorr(self):
        return [
            p.replace(".fits", ".ic.fits.tab")
            for p in self._paths_processed_science_final
        ]

    @property
    def sources_processed_illumcorr(self):
        # Instantiate
        from vircampype.fits.tables.sextractor import (
            AstrometricCalibratedSextractorCatalogs,
        )

        catalogs = AstrometricCalibratedSextractorCatalogs(
            file_paths=self._paths_sources_processed_illumcorr, setup=self.setup
        )

        # Consistency check
        if len(catalogs) != len(self.processed_science_final):
            raise PipelineValueError("Images and catalogs not matching.")

        # Return
        return catalogs

    @property
    def _paths_sources_resampled_full(self):
        return [p.replace(".fits", ".full.fits.tab") for p in self._paths_resampled]

    @property
    def sources_resampled_full(self):
        # Instantiate
        from vircampype.fits.tables.sextractor import (
            AstrometricCalibratedSextractorCatalogs,
        )

        catalogs = AstrometricCalibratedSextractorCatalogs(
            file_paths=self._paths_sources_resampled_full, setup=self.setup
        )

        # Consistency check
        if len(catalogs) != len(self.resampled):
            raise PipelineValueError("Images and catalogs not matching.")

        # Return
        return catalogs

    @property
    def _paths_sources_stacks_full(self):
        return [p.replace(".fits", ".full.fits.tab") for p in self._paths_stacks]

    @property
    def sources_stacks_full(self):
        # Instantiate
        from vircampype.fits.tables.sextractor import (
            AstrometricCalibratedSextractorCatalogs,
        )

        catalogs = AstrometricCalibratedSextractorCatalogs(
            file_paths=self._paths_sources_stacks_full, setup=self.setup
        )

        # Consistency check
        if len(catalogs) != len(self.stacks):
            raise PipelineValueError("Images and catalogs not matching.")

        # Return
        return catalogs

    @property
    def _paths_sources_resampled_cal(self):
        return [
            p.replace(".fits.tab", ".fits.ctab")
            for p in self._paths_sources_resampled_full
        ]

    @property
    def sources_resampled_cal(self):
        # Instantiate
        from vircampype.fits.tables.sextractor import (
            PhotometricCalibratedSextractorCatalogs,
        )

        catalogs = PhotometricCalibratedSextractorCatalogs(
            file_paths=self._paths_sources_resampled_cal, setup=self.setup
        )

        # Consistency check
        if len(catalogs) != len(self.resampled):
            raise PipelineValueError("Images and catalogs not matching.")

        # Return
        return catalogs

    @property
    def _paths_sources_stacks_cal(self):
        return [
            p.replace(".fits.tab", ".fits.ctab")
            for p in self._paths_sources_stacks_full
        ]

    @property
    def sources_stacks_cal(self):
        # Instantiate
        from vircampype.fits.tables.sextractor import (
            PhotometricCalibratedSextractorCatalogs,
        )

        catalogs = PhotometricCalibratedSextractorCatalogs(
            file_paths=self._paths_sources_stacks_cal, setup=self.setup
        )

        # Consistency check
        if len(catalogs) != len(self.stacks):
            raise PipelineValueError("Images and catalogs not matching.")

        # Return
        return catalogs

    @property
    def _path_sources_tile_full(self):
        return self.setup.path_coadd.replace(".fits", ".full.fits.tab")

    @property
    def sources_tile_full(self):
        # Instantiate
        from vircampype.fits.tables.sextractor import (
            AstrometricCalibratedSextractorCatalogs,
        )

        catalog = AstrometricCalibratedSextractorCatalogs(
            file_paths=self._path_sources_tile_full, setup=self.setup
        )

        if len(catalog) != 1:
            raise PipelineValueError("Tile catalog not found")

        # Return
        return catalog

    @property
    def _path_sources_tile_cal(self):
        return self.setup.path_coadd.replace(".fits", ".full.fits.ctab")

    @property
    def sources_tile_cal(self):
        # Instantiate
        from vircampype.fits.tables.sextractor import (
            PhotometricCalibratedSextractorCatalogs,
        )

        catalog = PhotometricCalibratedSextractorCatalogs(
            file_paths=self._path_sources_tile_cal, setup=self.setup
        )

        if len(catalog) != 1:
            raise PipelineValueError("Calibrated tile catalog not found")

        # Return
        return catalog

    def _paths_resampled_statistics(self, mode):
        return [
            (
                f"{self.setup.folders['statistics']}"
                f"{self.resampled.names[i]}"
                f"."
                f"{mode}"
                f"{self.resampled.extensions[i]}"
            )
            for i in range(self.resampled.n_files)
        ]

    def resampled_statistics(self, mode):
        # Instantiate
        from vircampype.fits.images.sky import SkyImagesResampled

        images = SkyImagesResampled(
            file_paths=self._paths_resampled_statistics(mode=mode), setup=self.setup
        )

        # Consistency check
        if len(images) != len(self.resampled):
            raise PipelineValueError("Image statistics incomplete")

        # Return
        return images

    def _paths_statistics_stacks(self, mode):
        return [p.replace(".fits", f".{mode}.fits") for p in self._paths_stacks]

    def _path_statistics_tile(self, mode):
        return self.setup.path_coadd.replace(".fits", f".{mode}.fits")

    # =========================================================================== #
    # Others
    @property
    def _paths_scamp_headers(self):
        return [
            p.replace(".final.fits", ".final.ahead")
            for p in self._paths_processed_science_final
        ]

    # =========================================================================== #
    # Master calibration
    @pipeline_step("master_bpm", message="MASTER-BPM", guard="flat_lamp_check")
    def build_master_bpm(self):
        """Build master bad-pixel mask from lamp-check flats and darks."""
        self.flat_lamp_check.build_master_bpm(
            darks=self.dark_check, darks_noise=self.dark_lin
        )

    @pipeline_step("master_dark", message="MASTER-DARK", guard="dark_all")
    def build_master_dark(self):
        """Combine dark frames into a master dark."""
        self.dark_all.build_master_dark()

    @pipeline_step("master_gain", message="MASTER-GAIN", guard="flat_lamp_gain")
    def build_master_gain(self):
        """Derive per-detector gain and read-noise tables."""
        self.flat_lamp_gain.build_master_gain(darks=self.dark_gain)

    @pipeline_step(
        "master_linearity", message="MASTER-LINEARITY", guard="flat_lamp_lin"
    )
    def build_master_linearity(self):
        """Derive per-detector non-linearity correction tables."""
        self.flat_lamp_lin.build_master_linearity(darks=self.dark_lin)

    @pipeline_step(
        "master_twilight_flat", message="MASTER-TWILIGHT-FLAT", guard="flat_twilight"
    )
    def build_master_twilight_flat(self):
        """Combine twilight flats into a master flat field."""
        self.flat_twilight.build_master_twilight_flat()

    @pipeline_step(
        "master_weight_global", message="MASTER-WEIGHT-GLOBAL", guard="flat_twilight"
    )
    def build_master_weight_global(self):
        """Build a global weight map from the master twilight flat."""
        self.flat_twilight.build_master_weight_global()

    @pipeline_step("master_source_mask", message="MASTER-SOURCE-MASK")
    def build_master_source_mask(self):
        """Build source masks for sky subtraction from processed images."""
        self.processed_basic_science_and_offset.build_master_source_mask()

    @pipeline_step("master_sky", message="MASTER-SKY")
    def build_master_sky(self):
        """Build master sky frame from science and/or offset images."""
        # If mixed data is requested
        if self.setup.sky_mix_science:
            self.processed_basic_science_and_offset.build_master_sky()

        # If no offset is present and mixing not requested, build from science
        elif self.processed_basic_offset is None:
            self.processed_basic_science.build_master_sky()

        # Otherwise build only from offset
        else:
            self.processed_basic_offset.build_master_sky()

    @pipeline_step(
        "master_photometry", message="MASTER-PHOTOMETRY", guard="raw_science"
    )
    def build_master_photometry(self):
        """Download and store 2MASS photometric reference catalog."""
        self.processed_basic_science.build_master_photometry()

    @pipeline_step("master_astrometry", message="MASTER-ASTROMETRY")
    def build_master_astrometry(self):
        """Build and store Gaia astrometric reference catalog."""
        self.processed_basic_science.build_master_astrometry()

    @pipeline_step("master_weight_image", message="MASTER WEIGHT IMAGE")
    def build_master_weight_image(self):
        """Build per-image weight maps for final processed science data."""
        self.processed_science_final.build_master_weight_image()

    # =========================================================================== #
    # Image processing
    @pipeline_step("processed_raw_basic", message="BASIC RAW PROCESSING")
    def process_raw_basic(self):
        """Apply dark, flat, linearity, and gain corrections to raw frames."""
        self.raw_science_and_offset.process_raw_basic()

    @pipeline_step("processed_raw_final", message="FINAL RAW PROCESSING")
    def process_science_final(self):
        """Apply sky subtraction and final corrections to science images."""
        self.processed_basic_science.process_raw_final()

    def check_gaia_reference(self):
        """Raise unless the existing master astrometry and SCAMP headers of this run
        were made with this run's Gaia reference (release and cut).

        The status flags skip the master and SCAMP steps on a resumed run, so their
        own checks would never see a master or ``.ahead`` from an older reduction
        (e.g. Gaia DR3, v3.1). Products then get ``ASTREF`` of this release.

        Until the pawprints are resampled, a run whose status says SCAMP (or the
        illumination correction) is done must still hold all its ``.ahead`` (or
        ``.ic.ahead``) files: the status skips the step that would notice, and
        SWarp silently falls back to the image WCS without them. After resampling
        the solutions live on in the resampled pawprints, whose detector headers
        carry the Gaia cards (SWarp ``COPY_KEYWORDS``); a mosaic links only these.
        All resampled pawprints present are checked, and after the resampling step
        all must be present, with their weights and one detector per detector of
        their exposure. Archiving deletes the ``.ahead`` files and pawprints; its
        marker (written before the cleanup) exempts the run from their
        completeness, so an interrupted archive can resume, but pawprints present
        (e.g. restored for a rebuild) are always checked.
        """
        master = FitsFiles(setup=self.setup)
        try:
            n_master = len(master.get_master_astrometry())
        except PipelineFileNotFoundError:
            n_master = 0
        if self.status.master_astrometry and n_master == 0:
            raise PipelineValueError(
                "Status says the master astrometry was built, but there is none; "
                "reset the status from 'master_astrometry'",
                logger=self.log,
            )
        # SCAMP solutions and their copies next to the illumination-corrected images
        # (read by SWarp); each needs one header per data HDU of its image, if present
        paths = sorted(
            glob.glob(f"{self.setup.folders['processed_final']}*.ahead")
            + glob.glob(f"{self.setup.folders['illumcorr']}*.ahead")
        )
        images = [path.removesuffix(".ahead") + ".fits" for path in paths]
        present = [image for image in images if os.path.isfile(image)]
        n_data_hdu = {}
        if present:
            files = FitsFiles(setup=self.setup, file_paths=present)
            n_data_hdu = dict(zip(present, files.n_data_hdu))
        for path, image in zip(paths, images):
            check_ahead_gaia(
                path, self.setup.gaia_ruwe_max, n_headers=n_data_hdu.get(image)
            )
        if self.status.archive:
            return
        # Every resampled pawprint present (tile run, mosaic links, or restored after
        # an archive): Gaia cards in every detector header, its weight, and one
        # detector per detector of its exposure. Kept pawprints of an unfinished
        # step are checked again by the resampling.
        paths = sorted(glob.glob(f"{self.setup.folders['resampled']}*.resamp.fits"))
        if self.status.resampled:
            hint = "Reprocess the run from scratch with this release (a mosaic: its tiles)."
        else:
            hint = "Delete it and its weight to rebuild them."
        if paths:
            files = FitsFiles(setup=self.setup, file_paths=paths)
            n_exposure = {
                os.path.abspath(path): n
                for path, n in zip(self._paths_resampled, self.raw_science.n_data_hdu)
            }
            for path, headers in zip(files.paths_full, files.headers_data):
                name = f"Resampled pawprint '{path}'"
                for header in headers:
                    check_gaia_cards(header, self.setup.gaia_ruwe_max, name, hint=hint)
                if not os.path.isfile(path.removesuffix(".fits") + ".weight.fits"):
                    raise PipelineValueError(
                        f"{name} has no weight. {hint}", logger=self.log
                    )
                n = n_exposure.get(path)
                if n is not None and len(headers) != n:
                    raise PipelineValueError(
                        f"{name} has {len(headers)} detectors, its exposure {n}. {hint}",
                        logger=self.log,
                    )
        # Archiving deletes the .ahead files and pawprints; its marker (an
        # interrupted or undone archive) exempts the run from their completeness
        if os.path.isfile(self._path_archive_marker):
            return
        # Steps marked done must have left the files the next steps read: the .ahead
        # files until resampling, then the resampled pawprints
        required = []
        if self.status.resampled:
            required.append(("resampled", "resampled pawprints", self._paths_resampled))
        else:
            if self.status.astrometry:
                required.append(
                    ("astrometry", "SCAMP headers", self._paths_scamp_headers)
                )
            if self.status.illumcorr:
                paths_ic = [
                    path.removesuffix(".fits") + ".ahead"
                    for path in self._paths_illumination_corrected
                ]
                required.append(("illumcorr", "SCAMP headers", paths_ic))
        for step, kind, expected in required:
            missing = [path for path in expected if not os.path.isfile(path)]
            if missing:
                raise PipelineValueError(
                    f"Status says '{step}' is complete, but {len(missing)} of "
                    f"{len(expected)} {kind} are missing (e.g. '{missing[0]}'); "
                    f"reset the status from '{step}'",
                    logger=self.log,
                )

    @pipeline_step("astrometry", message="ASTROMETRY")
    def calibrate_astrometry(self):
        """Run SExtractor and SCAMP for astrometric calibration."""
        self.processed_science_final.sextractor(preset="scamp")
        if self.setup.external_headers:
            nehdr = sum([os.path.isfile(p) for p in self._paths_scamp_headers])
            nfproc = sum(
                [os.path.isfile(p) for p in self._paths_processed_science_final]
            )
            if (nehdr != nfproc) or (nehdr == 0):
                raise PipelineValueError(
                    f"Not enough external headers present ({nehdr}/{nfproc})",
                    logger=self.log,
                )
            # External headers must be complete solutions (one header per detector)
            # against this run's Gaia reference
            for path, n in zip(
                self._paths_scamp_headers, self.processed_science_final.n_data_hdu
            ):
                check_ahead_gaia(path, self.setup.gaia_ruwe_max, n_headers=n)
        else:
            self.sources_processed_final_scamp.scamp()

    @pipeline_step("illumcorr", message="ILLUMINATION CORRECTION")
    def illumination_correction(self):
        """Derive and apply photometric illumination correction."""
        if not self.status.astrometry:
            raise PipelineValueError(
                "Astrometric calibration has to be "
                "completed before illumination correction",
                logger=self.log,
            )
        self.processed_science_final.sextractor(preset="ic")
        self.sources_processed_illumcorr.build_master_illumination_correction()
        self.processed_science_final.apply_illumination_correction()

    @pipeline_step("tile_header", message="TILE HEADER", guard="raw_science")
    def build_coadd_header(self):
        """Build the WCS header for the coadded tile."""
        self.processed_basic_science.build_coadd_header()

    @pipeline_step("resampled", message="PAWPRINT RESAMPLING")
    def resample(self):
        """Resample illumination-corrected images onto the tile grid via SWarp."""
        self.illumination_corrected.resample()

    # =========================================================================== #
    # Image assembly
    @pipeline_step("stacks", message="STACKS")
    def build_stacks(self):
        """Coadd resampled images per offset position into stacks."""
        self.resampled.build_stacks()

    @pipeline_step("pawprints", message="PAWPRINTS")
    def build_pawprints(self):
        """Single-exposure pawprint products from the resampled pawprints.

        One SCIENCE.MEFIMAGE + weight per raw exposure, with PHOTZP, PHOTZPER, PHOTSYS,
        ABMAGLIM, ABMAGSAT, PSF_FWHM and ELLIPTIC in every detector extension and
        FLUXCAL in the primary from the pawprint catalogs.
        """
        self.resampled.build_pawprints()
        self.sources_resampled_cal.write_photometric_cards(self.pawprints)

    @pipeline_step("tile", message="TILE")
    def build_tile(self):
        """Coadd all resampled images into a single deep tile."""
        self.resampled.build_tile()

    @pipeline_step("exposure_map", message="EXPOSURE MAP")
    def exposure_map_tile(self):
        """Exact exposure map of the tile; EXPTIME, EXPTMETH and SKYSQDEG in its primary header."""
        from astropy.io import fits

        from vircampype.tools.expmap import build_exposure_map
        from vircampype.tools.productmeta import set_cards

        tile = self.tile
        header = tile.headers_data[0][0]
        primary = fits.Header(
            {key: tile.headers_primary[0][key] for key in ("OBJECT", "FILTER")}
        )
        resampled = self.resampled
        exptime, area = build_exposure_map(
            paths_weights=resampled.get_master_weight_global().paths_full,
            exptimes=resampled.texptime,
            header=header,
            primary=primary,
            path_out=self.setup.path_coadd_expmap,
            cache_dir=self.setup.local_cache_dir,
            path_coadd_weight=self.setup.path_coadd_weight,
        )
        set_cards(
            self.setup.path_coadd,
            [
                (
                    "EXPTIME",
                    float(exptime),
                    "Median exposure time of covered pixels (s)",
                ),
                ("EXPTMETH", "EXPMAP", "EXPTIME is the median of the exposure map"),
                ("SKYSQDEG", round(area, 6), "Covered sky area (deg2)"),
            ],
        )
        self.log.info(
            f"Exposure map: EXPTIME={exptime:.1f} s, SKYSQDEG={area:.6f} deg2, "
            f"written to {self.setup.path_coadd_expmap}"
        )

    # =========================================================================== #
    # Statistics
    @pipeline_step("statistics_resampled", message="IMAGE STATISTICS")
    def build_statistics_resampled(self):
        """Compute per-pawprint statistics images (MJD, nimg, exptime)."""
        self.resampled.build_statistics()

    @pipeline_step("saturation_maps_resampled", message="PAWPRINT SATURATION MAPS")
    def build_saturation_maps_resampled(self):
        """0/1 saturation map of every resampled pawprint (FLAG_IMAGE source)."""
        self.resampled.build_saturation_maps()

    @pipeline_step("psf_models_resampled", message="PAWPRINT PSF MODELS")
    def build_psf_models_resampled(self):
        """PSFEx model of every detector of the resampled pawprints (4.0 PSF photometry)."""
        if self._psf_from_exposures():
            self.resampled.build_psf_models()

    @pipeline_step("saturation_map_stacks", message="STACK SATURATION MAPS")
    def build_saturation_map_stacks(self):
        """Saturation count maps of the stacks (FLAG_IMAGE of their catalogs)."""
        self.resampled.build_saturation_maps_stacks()

    @pipeline_step("saturation_map_tile", message="TILE SATURATION MAP")
    def build_saturation_map_tile(self):
        """Saturation count map of the tile (FLAG_IMAGE of its catalog)."""
        self.resampled.build_saturation_map_tile()

    @pipeline_step("statistics_stacks", message="STACKS STATISTICS")
    def build_statistics_stacks(self):
        """Coadd statistics images for the stacks and build their statistics tables."""
        # Check MJDREF before coadding, so a mixed set fails before writing
        mjd_ref = self._statistics_mjd_ref()
        for mode in ["mjd.int", "mjd.frac", "nimg", "exptime"]:
            images = self.resampled_statistics(mode=mode)
            images.coadd_statistics_stacks(mode=mode)
        # Combine MJD data
        for pmi, pmf, pmc in zip(
            self._paths_statistics_stacks(mode="mjd.int"),
            self._paths_statistics_stacks(mode="mjd.frac"),
            self._paths_statistics_stacks(mode="mjd.eff"),
        ):
            combine_mjd_images(
                path_file_a=pmi,
                path_file_b=pmf,
                path_file_out=pmc,
                offset=mjd_ref,
                overwrite=True,
            )
        self.sources_stacks_cal.build_statistics_tables(
            astrms_fallback=self._astrms_flat_scalar()
        )

    @pipeline_step("statistics_pawprints", message="PAWPRINTS STATISTICS")
    def build_statistics_pawprints(self):
        """Effective MJD map per pawprint and the pawprint statistics tables."""
        mjd_ref = self._statistics_mjd_ref()
        for pmi, pmf, pme in zip(
            self._paths_resampled_statistics(mode="mjd.int"),
            self._paths_resampled_statistics(mode="mjd.frac"),
            self._paths_resampled_statistics(mode="mjd.eff"),
        ):
            combine_mjd_images(
                path_file_a=pmi,
                path_file_b=pmf,
                path_file_out=pme,
                offset=mjd_ref,
                overwrite=True,
            )
        bases = [
            p.removesuffix(".mjd.eff.fits")
            for p in self._paths_resampled_statistics(mode="mjd.eff")
        ]
        self.sources_resampled_cal.build_statistics_tables(
            astrms_fallback=self._astrms_flat_scalar(), statistics_bases=bases
        )

    def _statistics_mjd_ref(self) -> float:
        """Reference MJD encoded in the per-pawprint mjd.int statistics images.

        Read back from the files actually written so the decoder follows the
        encoder; a set built with different references (or without MJDREF) fails.
        """
        try:
            refs = self.resampled_statistics(mode="mjd.int").read_from_prime_headers(
                keywords=["MJDREF"]
            )[0]
        except KeyError as exc:
            raise PipelineValueError(
                "MJDREF missing in the statistics images; rebuild them "
                "(remove the statistics folder or set overwrite)"
            ) from exc
        refs = set(float(r) for r in refs)
        if len(refs) != 1 or not math.isfinite(next(iter(refs))):
            raise PipelineValueError(
                f"Inconsistent MJDREF in statistics images: {sorted(refs)}"
            )
        return refs.pop()

    def _astrms_flat_scalar(self) -> tuple[float, float, float]:
        """Conservative flat-SCAMP astrometric floor fallback (mas, mas, corr).

        Reads the high-S/N external SCAMP RMS ``ASTRMSH1/2`` -- a per-field *group*
        scalar that ``scamp()`` writes into the ``.ahead`` and resampling propagates
        into the resampled-pawprint headers -- and returns
        ``(3.6e6 * max(ASTRMSH1), 3.6e6 * max(ASTRMSH2), 0.0)``. The max over
        contributing pawprints reproduces the old constant per-pawprint astrms map
        for a single-field tile and stays conservative across a mosaic's
        heterogeneous SCAMP groups; the correlation fallback is 0 (diagonal-only).
        This is only the fallback/shrink target -- the self-calibration overwrites
        it wherever it has enough Gaia stars. Fail-loud if ``ASTRMSH1/2`` is absent
        (solution predates the high-S/N floor, or the ``.ahead`` cache is stale).
        """
        import math

        try:
            a1, a2 = self.resampled.read_from_data_headers(["ASTRMSH1", "ASTRMSH2"])
        except KeyError as e:
            raise PipelineValueError(
                f"High-S/N external astrometric RMS {e} missing from the resampled "
                "pawprint headers; refusing to fall back to an inflated floor. "
                "Re-run SCAMP or clear the stale .ahead cache so ASTRMSH1/2 is written.",
                logger=self.log,
            ) from e
        v1 = [v for f in a1 for v in f if v is not None and math.isfinite(v)]
        v2 = [v for f in a2 for v in f if v is not None and math.isfinite(v)]
        if not v1 or not v2 or max(v1) <= 0 or max(v2) <= 0:
            raise PipelineValueError(
                "High-S/N external astrometric RMS (ASTRMSH1/2) is non-finite or "
                "non-positive in the resampled-pawprint headers; re-run SCAMP.",
                logger=self.log,
            )
        return 3_600_000 * max(v1), 3_600_000 * max(v2), 0.0

    def _coadd_statistics_tile_numpy(self, mjd_ref: float) -> None:
        """Tile statistics maps without SWarp (same output, see tools/statscoadd.py)."""
        import vircampype
        from vircampype.tools.astromatic import SwarpSetup
        from vircampype.tools.messaging import print_header, print_message
        from vircampype.tools.statscoadd import (
            STATISTICS_MODES,
            coadd_statistics_maps,
            statistics_output_paths,
        )

        print_header(header="TILE STATISTICS", silent=self.setup.silent)
        log = logging.getLogger(__name__)
        tstart = time.time()
        paths_final = statistics_output_paths(self.setup.path_coadd)
        if not self.setup.overwrite and all(
            os.path.isfile(p) for p in paths_final.values()
        ):
            log.info("Tile statistics already exist, skipping")
            return

        images = {m: self.resampled_statistics(mode=m) for m in STATISTICS_MODES}
        paths_values = {m: images[m].paths_full for m in STATISTICS_MODES}
        paths_weight = [p.replace(".nimg.", ".weight.") for p in paths_values["nimg"]]
        if not all(os.path.isfile(p) for p in paths_weight):
            raise PipelineValueError("Not all statistics images have weights")
        swarp_preset = read_yml(SwarpSetup(setup=self.setup).preset_coadd)

        # Write to local temp, then move into place
        tmpdir = make_system_tempdir(base_dir=self.setup.local_cache_dir)
        try:
            paths_tmp = {
                k: os.path.join(tmpdir, os.path.basename(p))
                for k, p in paths_final.items()
            }
            coadd_statistics_maps(
                paths_weight=paths_weight,
                paths_values=paths_values,
                paths_out=paths_tmp,
                mjd_ref=mjd_ref,
                swarp_preset=swarp_preset,
                software=("vircampype", vircampype.__version__),
                mem_max=self.setup.statistics_coadd_mem_max,
                n_threads=self.setup.n_jobs,
            )
            try:
                for k, p in paths_final.items():
                    move_file(paths_tmp[k], p)
            except Exception:
                # All nine or none: a partial set would be skipped on rerun
                for p in paths_final.values():
                    if os.path.isfile(p):
                        os.remove(p)
                raise
        finally:
            remove_directory(tmpdir)
        log.info(f"Written tile statistics: {list(paths_final.values())}")
        print_message(
            message=f"\n-> Elapsed time: {time.time() - tstart:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    @pipeline_step("statistics_tile", message="TILE STATISTICS")
    def build_statistics_tile(self):
        """Coadd statistics images for the tile and build statistics tables."""
        # Check MJDREF before coadding, so a mixed set fails before writing
        mjd_ref = self._statistics_mjd_ref()
        use_swarp = self.setup.statistics_coadd == "swarp"
        if not use_swarp:
            from vircampype.tools.statscoadd import StatisticsCoaddUnsupported

            try:
                self._coadd_statistics_tile_numpy(mjd_ref=mjd_ref)
            except StatisticsCoaddUnsupported as e:
                logging.getLogger(__name__).warning(
                    f"numpy statistics coadd not applicable ({e}); using SWarp"
                )
                use_swarp = True
        if use_swarp:
            for mode in ["mjd.int", "mjd.frac", "nimg", "exptime"]:
                images = self.resampled_statistics(mode=mode)
                images.coadd_statistics_tile(mode=mode)
            # Combine MJD data
            combine_mjd_images(
                path_file_a=self._path_statistics_tile(mode="mjd.int"),
                path_file_b=self._path_statistics_tile(mode="mjd.frac"),
                path_file_out=self._path_statistics_tile(mode="mjd.eff"),
                offset=mjd_ref,
                overwrite=True,
            )

        self.sources_tile_cal.build_statistics_tables(
            astrms_fallback=self._astrms_flat_scalar()
        )

    # =========================================================================== #
    # Classification
    @pipeline_step("classification_stacks", message="STACKS CLASSIFICATION")
    def classification_stacks(self):
        """Run star/galaxy classification on stack catalogs."""
        self.stacks.build_class_star_library()

    @pipeline_step("classification_pawprints", message="PAWPRINTS CLASSIFICATION")
    def classification_pawprints(self):
        """Run star/galaxy classification on the resampled pawprints."""
        self.resampled.build_class_star_library()

    @pipeline_step("classification_tile", message="TILE CLASSIFICATION")
    def classification_tile(self):
        """Run star/galaxy classification on the tile catalog.

        Detects on the detection image of the full catalog (rebuilt from
        ``<tile>.background.fits``), so that its sources and WIN positions match.
        """
        with self._tile_detection_images():
            self.tile.build_class_star_library()

    # =========================================================================== #
    # Photometry
    @pipeline_step("photometry_pawprints", message="PAWPRINT PHOTOMETRY")
    def photometry_pawprints(self):
        """Extract and photometrically calibrate pawprint source catalogs."""
        # FWHM catalogs give SEEING_FWHM of the full run (reused by the classification)
        self.resampled.sextractor(preset="fwhm")
        self.resampled.sextractor(preset="full")
        self.sources_resampled_full.calibrate_photometry()

    @pipeline_step("photometry_stacks", message="STACKS PHOTOMETRY")
    def photometry_stacks(self):
        """Extract and photometrically calibrate stack source catalogs.

        Writes PHOTZP, PHOTZPER, PHOTSYS, ABMAGLIM, ABMAGSAT, PSF_FWHM and ELLIPTIC
        into every stack extension and FLUXCAL into the stack primaries.
        """
        # FWHM catalogs give SEEING_FWHM of the full run (reused by the classification)
        self.stacks.sextractor(preset="fwhm")
        self.stacks.sextractor(preset="full")
        self.sources_stacks_full.calibrate_photometry()
        self.sources_stacks_cal.write_photometric_cards(self.stacks)

    def _check_tile_background(self):
        """Refuse to reuse a tile full catalog without its detection background.

        The full catalog is extracted on the detection image built from
        ``<tile>.background.fits``; the classification and the completeness rebuild
        it from there. A catalog without a valid background (made before 3.5, or
        an inconsistent product set) raises.
        """
        if not os.path.isfile(self.setup.path_coadd):
            return
        # Only bypass when overwrite is enabled AND photometry_tile will actually run
        if self.setup.overwrite and not self.status.photometry_tile:
            return
        path_cat = self.tile.paths_source_tables(preset="full")[0]
        if os.path.isfile(path_cat):
            self._validate_tile_background(path_cat)

    def _validate_tile_background(self, path_cat: str):
        """Raise unless the detection background of the full catalog path_cat is a
        valid product for the tile."""
        from astropy.io import fits

        from vircampype.tools.detection import read_background

        header = fits.getheader(self.setup.path_coadd, 0)
        try:
            read_background(
                self.setup.path_coadd_background,
                parent_shape=(header["NAXIS2"], header["NAXIS1"]),
            )
        except (PipelineFileNotFoundError, PipelineValueError) as e:
            raise PipelineValueError(
                f"{path_cat} has no valid detection background ({e}): reset from "
                "'photometry_tile' with overwrite (rebuilds the background, the "
                "catalogs and the products and QC derived from them)",
                logger=self.log,
            ) from e

    def _tile_detection_images(self):
        """Context with the tile detection image and RMS map written (temporary)."""
        from vircampype.tools.detection import detection_images

        tile = self.tile
        return detection_images(
            path_image=tile.paths_full[0],
            path_weight=tile.paths_weights[0],
            path_background=self.setup.path_coadd_background,
            path_det=self.setup.path_coadd_det,
            path_rms=self.setup.path_coadd_det_rms,
        )

    def _build_tile_background(self):
        """Detection background of the tile from its 'fwhm' catalog (median FWHM of
        the clean sources, SEXMWSCL)."""
        from vircampype.tools.astromatic import sextractor2imagehdr
        from vircampype.tools.detection import build_background

        tile = self.tile
        path_fwhm = tile.paths_source_tables(preset="fwhm")[0]
        headers = sextractor2imagehdr(path_fwhm)
        if not headers or "SEXMWSCL" not in headers[0]:
            raise PipelineValueError(
                f"SEXMWSCL missing in {path_fwhm}", logger=self.log
            )
        build_background(
            path_image=tile.paths_full[0],
            path_weight=tile.paths_weights[0],
            path_satmap=tile.paths_saturation_maps[0],
            path_out=self.setup.path_coadd_background,
            fwhm_px=tile._median_fwhm_pixels(0),
            sigfac=headers[0]["SEXMWSCL"],
        )

    def _check_tile_winpos_cap(self):
        """Refuse to reuse a tile full catalog made with the opposite sex_winpos_cap."""
        from astropy.io import fits

        if not os.path.isfile(self.setup.path_coadd):
            return
        # Only bypass when overwrite is enabled AND photometry_tile will actually run
        if self.setup.overwrite and not self.status.photometry_tile:
            return
        path_cat = self.tile.paths_source_tables(preset="full")[0]
        if not os.path.isfile(path_cat):
            return
        capped = "WINPSMAP" in fits.getheader(path_cat, 0)
        if capped != self.setup.sex_winpos_cap:
            raise PipelineValueError(
                f"{path_cat} was built {'with' if capped else 'without'} the window "
                f"cap, sex_winpos_cap is {self.setup.sex_winpos_cap}; remove it (and "
                "the products derived from it) or reset from 'photometry_tile' "
                "(with overwrite)",
                logger=self.log,
            )

    @pipeline_step("photometry_tile", message="TILE PHOTOMETRY")
    def photometry_tile(self):
        """Extract and photometrically calibrate the tile source catalog.

        Sources are detected on D = tile - background with its noise map and measured
        on the tile (``tools/detection.py``); the background product
        ``<tile>.background.fits`` is rebuilt with every new full catalog (the old
        catalog is removed first, so that no old catalog pairs with a new
        background). With ``sex_winpos_cap`` the WIN window is capped at the local
        stellar size (``WINPOS_SIGMAP``); the catalogue records the map
        (``WINPSMAP``). An existing catalogue made with the other setting, or
        without its background, raises: remove it (and the products derived from
        it) or set overwrite. Writes PHOTZP, PHOTZPER, PHOTSYS, ABMAGLIM, ABMAGSAT,
        PSF_FWHM, ELLIPTIC and FLUXCAL into the tile image.
        """
        from astropy.io import fits

        path_cat = self.tile.paths_source_tables(preset="full")[0]
        reuse = os.path.isfile(path_cat) and not self.setup.overwrite
        self._check_tile_catalog_orphans()
        if reuse:
            capped = "WINPSMAP" in fits.getheader(path_cat, 0)
            if capped != self.setup.sex_winpos_cap:
                raise PipelineValueError(
                    f"{path_cat} was built {'with' if capped else 'without'} the window "
                    f"cap, sex_winpos_cap is {self.setup.sex_winpos_cap}; remove it (and "
                    "the products derived from it) or set overwrite",
                    logger=self.log,
                )
            # Before anything touches the tile (fwhm run, GAINREF)
            self._validate_tile_background(path_cat)
        # FWHM catalogs give SEEING_FWHM of the full run (reused by the classification)
        # and the reference weight of the tile gain GAINREF; the tile's is always
        # rebuilt so that R matches the current tile and settings
        try:
            os.remove(self.tile.paths_source_tables(preset="fwhm")[0])
        except FileNotFoundError:
            pass
        self.tile.sextractor(preset="fwhm")
        self._write_tile_gainref(path_reused=path_cat if reuse else None)
        if reuse:
            self.tile.sextractor(preset="full")
        else:
            # The old catalog goes before the new background is published (an
            # error must stop here, not leave it paired with the new background)
            try:
                os.remove(path_cat)
            except FileNotFoundError:
                pass
            self._build_tile_background()
            kwargs = {}
            if self.setup.sex_winpos_cap:
                kwargs["winpos_sigmap"] = [self._build_winsig_map()]
            with self._tile_detection_images():
                self.tile.sextractor(preset="full", **kwargs)
            if self.setup.sex_winpos_cap:
                with fits.open(path_cat, mode="update") as hdul:
                    hdul[0].header["WINPSMAP"] = (
                        os.path.basename(kwargs["winpos_sigmap"][0]),
                        "WIN window capped at the local stellar size",
                    )
        self.sources_tile_full.calibrate_photometry()
        self.sources_tile_cal.write_photometric_cards(self.tile)

    def _check_tile_catalog_orphans(self):
        """Without overwrite, products derived from an earlier full catalog would be
        reused with a new one: raise if they exist while the full catalog is missing."""
        path_cat = self.tile.paths_source_tables(preset="full")[0]
        if os.path.isfile(path_cat) or self.setup.overwrite:
            return
        orphans = [p for p in self._tile_catalog_dependents() if os.path.isfile(p)]
        if orphans:
            raise PipelineValueError(
                f"{path_cat} is missing but products derived from an earlier one exist: "
                f"delete {', '.join(orphans)} and rerun",
                logger=self.log,
            )

    def _tile_catalog_dependents(self) -> list[str]:
        """Tile files derived from the full catalog (``<name>.full.fits.tab``). The kept
        PSF mix is one only if the run has the exposures to make it again; without them it
        is an input, and must not be named as a file to delete."""
        setup, base = self.setup, self.setup.path_coadd.removesuffix(".fits")
        paths = [
            f"{base}.full.fits.ctab",
            f"{base}.full.fits.ctab.stats",
            f"{base}.cs.fits.tab",
            setup.path_coadd_sources,
        ]
        if setup.build_psf_photometry:
            paths += [setup.path_coadd_psf_sources, setup.path_coadd_psf_qc]
            if self._psf_from_exposures():
                paths.append(setup.path_coadd_psfmix)
        return paths

    def _write_tile_gainref(self, path_reused: str | None = None) -> float:
        """Write GAINREF = K * R into the tile header (gain at SExtractor's reference
        weight, used as GAIN_KEY by the tile full and class_star runs) and return it.

        K is the gain per unit weight from the resampled pawprints, the exposure map
        and the weight; R comes from the tile 'fwhm' catalog, whose background and
        weight settings must equal those of the full run (MAP_WEIGHT, RESCALE_WEIGHTS
        Y, WEIGHT_GAIN Y). SWarp's GAIN stays. A full catalog about to be reused
        (``path_reused``) must have been extracted with this gain; otherwise it raises,
        naming the catalog products to delete, and the tile stays untouched.
        """
        from vircampype.fits.images.sky import Tile
        from vircampype.tools.gainref import (
            GAINREF_COMMENT,
            check_catalog_gain,
            gain_per_second,
            gain_per_weight,
            positive_card,
            reference_weight,
            sextractor_options,
        )
        from vircampype.tools.productmeta import set_cards

        if self.setup.sex_detection_image_path is not None:
            raise PipelineValueError(
                "The tile GAINREF does not support a SExtractor detection image "
                "(sex_detection_image_path) in 3.3",
                logger=self.log,
            )
        tile = self.tile
        cmd_fwhm = tile.sextractor(preset="fwhm", return_cmds=True, silent=True)[0]
        # The full command before GAINREF exists (only its other settings matter)
        probe = Tile(setup=self.setup, file_paths=tile.paths_full)
        probe.use_gainref = False
        # The comparison is about the measurement side (the detection side of the
        # dual-image run has its own RMS map and background)
        probe.dual_detection = False
        cmd_full = probe.sextractor(preset="full", return_cmds=True, silent=True)[0]
        opts_fwhm, opts_full = (
            sextractor_options(cmd_fwhm),
            sextractor_options(cmd_full),
        )
        for key in (
            "BACK_SIZE",
            "BACK_FILTERSIZE",
            "BACK_TYPE",
            "WEIGHT_TYPE",
            "RESCALE_WEIGHTS",
            "WEIGHT_GAIN",
            "WEIGHT_IMAGE",
        ):
            if opts_fwhm.get(key) is None or opts_fwhm.get(key) != opts_full.get(key):
                raise PipelineValueError(
                    f"{key} differs between the tile fwhm ({opts_fwhm.get(key)}) and "
                    f"full ({opts_full.get(key)}) runs of {tile.paths_full[0]}",
                    logger=self.log,
                )
        # GAINREF = K * R holds for MAP_WEIGHT with gain modulated by the weights
        for key, value in (
            ("WEIGHT_TYPE", "MAP_WEIGHT"),
            ("RESCALE_WEIGHTS", "Y"),
            ("WEIGHT_GAIN", "Y"),
        ):
            if opts_full.get(key) != value:
                raise PipelineValueError(
                    f"Tile GAINREF needs {key} {value}, the full run of "
                    f"{tile.paths_full[0]} has {opts_full.get(key)}",
                    logger=self.log,
                )

        resampled = self.resampled
        kw = self.setup.keywords
        rate = gain_per_second(
            paths=resampled.paths_full,
            headers_primary=resampled.headers_primary,
            headers_data=resampled.headers_data,
            key_gain=kw.gain,
            key_dit=kw.dit,
            key_ndit=kw.ndit,
        )
        k = gain_per_weight(
            path_expmap=self.setup.path_coadd_expmap,
            path_weight=tile.paths_weights[0],
            rate=rate,
        )
        r = reference_weight(tile.paths_source_tables(preset="fwhm")[0])
        gainref = k * r
        if not (math.isfinite(gainref) and gainref > 0):
            raise PipelineValueError(
                f"Invalid GAINREF {gainref} for {tile.paths_full[0]}", logger=self.log
            )
        hdu = tile.iter_data_hdu[0][0]
        gain_swarp = positive_card(tile.headers_data[0][0], kw.gain, tile.paths_full[0])
        if path_reused is not None:
            check_catalog_gain(
                path_reused, gainref, dependents=self._tile_catalog_dependents()
            )
        set_cards(tile.paths_full[0], [("GAINREF", gainref, GAINREF_COMMENT)], hdu=hdu)
        self.log.info(
            f"Tile GAINREF {gainref:.3f} = K {k:.3f} x R {r:.6f} (gain per second "
            f"{rate:.4f}); SWarp GAIN {gain_swarp:.3f}, GAIN/GAINREF "
            f"{gain_swarp / gainref:.3f}"
        )
        return gainref

    def _build_winsig_map(self) -> str:
        """SExtractor map of the local stellar window sigma for the tile (WIN cap).

        Coadds the per-detector ``WINVAR`` of the per-pawprint statistics weights (added
        where missing) and writes the ``WINPOS_SIGMAP`` file next to the coadd.
        """
        from vircampype.tools.statscoadd import (
            StatisticsCoaddUnsupported,
            coadd_window_sigma_map,
        )
        from vircampype.tools.winposmap import write_winpos_sigmap

        path_sig = self.setup.path_coadd.replace(".fits", ".winsig.fits")
        path_map = self.setup.path_coadd.replace(".fits", ".winsig.map.fits")
        paths_weight = self._paths_resampled_statistics(mode="weight")
        self.resampled.write_window_variances()  # skips files that have it
        try:
            n_valid = coadd_window_sigma_map(
                paths_weight=paths_weight,
                path_out=path_sig,
                mem_max=self.setup.statistics_coadd_mem_max,
            )
        except StatisticsCoaddUnsupported as e:
            raise PipelineValueError(
                f"Window cap needs numpy-coaddable statistics: {e}", logger=self.log
            ) from e
        if n_valid == 0:
            raise PipelineValueError(
                "Window cap: no stellar window size for any detector", logger=self.log
            )
        write_winpos_sigmap(
            path_sigma_arcsec=path_sig,
            header_image=self.tile.headers_data[0][0],
            path_out=path_map,
        )
        self.log.info(f"Window-cap map written: {path_map}")
        return path_map

    @pipeline_step("photerr_internal", message="INTERNAL PHOTOMETRIC ERROR")
    def photerr_internal(self):
        """Estimate internal photometric errors from pawprint overlaps."""
        self.sources_resampled_cal.photerr_internal()
        if self.setup.qc_plots:
            self.sources_resampled_cal.plot_qc_photerr_internal()

    # =========================================================================== #
    # QC
    @pipeline_step("qc_photometry_stacks", message="STACKS QC PHOTOMETRY")
    def qc_photometry_stacks(self):
        """Generate QC plots for stack photometric calibration."""
        self.sources_stacks_cal.plot_qc_phot_zp(axis_size=5)
        self.sources_stacks_cal.plot_qc_phot_ref1d(axis_size=5)
        self.sources_stacks_cal.plot_qc_phot_ref2d(axis_size=5)

    @pipeline_step("qc_photometry_tile", message="TILE QC PHOTOMETRY")
    def qc_photometry_tile(self):
        """Generate QC plots for tile photometric calibration."""
        self.sources_tile_cal.plot_qc_phot_zp(axis_size=5)
        self.sources_tile_cal.plot_qc_phot_ref1d(axis_size=5)
        self.sources_tile_cal.plot_qc_phot_ref2d(axis_size=5)

    @pipeline_step("qc_astrometry_stacks", message="STACKS QC ASTROMETRY")
    def qc_astrometry_stacks(self):
        """Generate QC plots for stack astrometric residuals and write CRDER1/2."""
        self.sources_stacks_cal.plot_qc_astrometry_1d()
        self.sources_stacks_cal.plot_qc_astrometry_2d()
        self.sources_stacks_cal.write_crder(self.stacks)

    @pipeline_step("qc_astrometry_pawprints", message="PAWPRINTS QC ASTROMETRY")
    def qc_astrometry_pawprints(self):
        """Write CRDER1/2 into every pawprint product detector."""
        self.sources_resampled_cal.write_crder(self.pawprints)

    @pipeline_step("qc_psf_stacks", message="STACKS QC PSF")
    def qc_psf_stacks(self):
        """Generate QC plots for stack PSF FWHM."""
        if self.setup.qc_plots:
            self.sources_stacks_cal.plot_qc_psf_2d()
            self.sources_stacks_cal.plot_qc_psf_1d()

    @pipeline_step("qc_astrometry_tile", message="TILE QC ASTROMETRY")
    def qc_astrometry_tile(self):
        """Generate QC plots for tile astrometric residuals and write CRDER1/2."""
        self.sources_tile_cal.plot_qc_astrometry_1d()
        self.sources_tile_cal.plot_qc_astrometry_2d()
        # Tile (or mosaic) regions may come from different epochs: each source is
        # compared with Gaia at its own epoch (MJDEFF of the statistics tables)
        self.sources_tile_cal.write_crder(self.tile, epochs_from_stats=True)

    @pipeline_step("qc_psf_tile", message="TILE QC PSF")
    def qc_psf_tile(self):
        """Generate QC plots for tile PSF FWHM."""
        if self.setup.qc_plots:
            self.sources_tile_cal.plot_qc_psf_2d()
            self.sources_tile_cal.plot_qc_psf_1d()

    @pipeline_step("qc_completeness_tile", message="TILE QC COMPLETENESS")
    def qc_completeness_tile(self):
        """Run completeness analysis on the tile and generate QC plots."""
        qc_completeness_tile(
            image_path=self.tile.paths_full[0],
            setup=self.setup,
        )

    # =========================================================================== #
    # QC summary
    def build_qc_summary(self, force: bool = False):
        """Build the QC summary table from stacks, tile and pawprints (``force``:
        also when the status marks it complete)."""

        if self.status.qc_summary and not force:
            # Routine checkpoint skip: INFO + console line, not a warning.
            logging.getLogger(__name__).info(
                "Skipping QC SUMMARY TABLE: already complete"
            )
            if not self.setup.silent:
                print_stage_skip("QC SUMMARY TABLE")
            return

        stacks = tile = pawprints = None
        if self.setup.build_stacks:
            try:
                stacks = self.stacks
            except Exception as e:
                logging.getLogger(__name__).warning(
                    f"QC summary: stacks unavailable ({e}); section skipped"
                )
        if self.setup.build_tile:
            try:
                tile = self.tile
            except Exception as e:
                logging.getLogger(__name__).warning(
                    f"QC summary: tile unavailable ({e}); section skipped"
                )
        if self.setup.build_pawprints:
            try:
                pawprints = self.pawprints
            except Exception as e:
                logging.getLogger(__name__).warning(
                    f"QC summary: pawprints unavailable ({e}); section skipped"
                )

        result = build_qc_summary(
            setup=self.setup, stacks=stacks, tile=tile, pawprints=pawprints
        )
        if result is not None:
            self.update_status(qc_summary=True)

    def finalize_products(self):
        """Check and seal every product (PRODCATG, ASSONi, checksums); the PSF catalog
        gets no PRODCATG.

        Not a status step: it is idempotent and runs at the end of every run, after the
        last header edit.
        """
        from vircampype.tools.productmeta import finalize_products

        logging.getLogger(__name__).info("Finalizing Phase 3 products")
        finalize_products(self)

    # =========================================================================== #
    # Photometry refresh of a finished run
    def refresh_photometry(self):
        """Bring the photometric error model of a finished run up to date in place.

        For a new ``photometric_error_floor``, ``psf_photometric_error_floor`` for the
        PSF catalog, or PHOTZPER formula only: for every
        delivered product family (pawprints, stacks, tile, as built) the
        photometric cards are recomputed from the existing calibrated catalogs and
        written into the images; every card but PHOTZPER must keep its value. Then
        the source lists (PHOTIERR, MAGERR, QFLG), the ZP and Gaia QC plots,
        those of the PSF catalog and the QC summary are deleted and built again, the PSF
        catalog gets its new PHOTIERR, MAGERR and QFLG (no new fit), and all products
        are sealed again
        (PROCSOFT/PROCCOMM of this version, the original ones kept in
        ORIGSOFT/ORIGCOMM). The status, SExtractor, the calibrated tables,
        completeness, statistics and classification are not touched, and no pixel data
        are written. Safe to run again after an interruption.

        Raises
        ------
        PipelineValueError
            If the run builds no products or has not finished them, or a
            photometric card other than PHOTZPER would change.
        """
        log = logging.getLogger(__name__)
        families = [
            (flag, step)
            for flag, step in (
                (self.setup.build_pawprints, "public_catalog_pawprints"),
                (self.setup.build_stacks, "public_catalog_stacks"),
                (self.setup.build_tile, "public_catalog"),
                (self.setup.build_psf_photometry, "psf_photometry_tile"),
                (self.setup.build_psf_photometry, "qc_psf_photometry_tile"),
            )
            if flag
        ]
        if not families:
            raise PipelineValueError("Setup builds no products to refresh", logger=log)
        unfinished = [step for _, step in families if not getattr(self.status, step)]
        if unfinished:
            raise PipelineValueError(
                f"Run not finished ({', '.join(unfinished)} not complete); "
                "refresh only finished runs",
                logger=log,
            )
        self.check_psf_catalog()
        log.info(
            "Refreshing photometry with photometric_error_floor="
            f"{self.setup.photometric_error_floor}, psf_photometric_error_floor="
            f"{self.setup.psf_photometric_error_floor}"
        )

        # Photometric cards first: the source lists copy them from the images
        unchanged = ("PHOTZP", "PHOTSYS", "ABMAGLIM", "ABMAGSAT", "PSF_FWHM")
        unchanged += ("ELLIPTIC",)
        built = []  # (catalogs, images, ZP plot)
        if self.setup.build_pawprints:
            built.append((self.sources_resampled_cal, self.pawprints, False))
        if self.setup.build_stacks:
            built.append((self.sources_stacks_cal, self.stacks, True))
        if self.setup.build_tile:
            built.append((self.sources_tile_cal, self.tile, True))
        for catalogs, images, _ in built:
            catalogs.write_photometric_cards(images, unchanged=unchanged)
        floor = self.setup.photometric_error_floor
        if self.setup.build_psf_photometry:
            from vircampype.tools.psfcatalog import refresh_catalog

            refresh_catalog(
                path=self.setup.path_coadd_psf_sources,
                floor=self.setup.psf_photometric_error_floor,
            )

        # Delete what is regenerated, then build it again (a failure leaves it missing)
        paths = [os.path.join(self.setup.folders["qc"], "qc_summary.ecsv")]
        qc_astrometry = self.setup.folders["qc_astrometry"]
        for catalogs, images, zp_plot in built:
            sources = [p.replace(".fits", ".sources.fits") for p in images.paths_full]
            paths += sources
            if zp_plot:
                paths += catalogs.paths_qc_plots(paths=None, prefix="zp")
                # Gaia QC plots: their high-S/N sample is cut on MAGERR
                paths += [
                    f"{qc_astrometry}{os.path.basename(p)}_astr_{kind}.pdf"
                    for p in sources
                    for kind in ("refscatter", "pixerror1d")
                ]
        if self.setup.build_psf_photometry:
            # Plots select by MAGERR or QFLG
            folder = glob.escape(self.setup.folders["qc_photometry"])
            paths += glob.glob(f"{folder}{glob.escape(self.setup.name)}.psf.*.pdf")
        for path in paths:
            if os.path.isfile(path):
                os.remove(path)
        for catalogs, images, zp_plot in built:
            if zp_plot:
                catalogs.plot_qc_phot_zp(axis_size=5)
            catalogs.build_public_catalog(
                photerr_internal=floor, paths_images=images.paths_full
            )
            if zp_plot and self.setup.qc_plots:
                catalogs.plot_qc_astrometry_scatter()
        if self.setup.build_psf_photometry and self.setup.qc_plots:
            self.tile.plot_qc_psf_photometry()  # reads the source list, too

        self.build_qc_summary(force=True)
        self.finalize_products()
        log.info("Photometry refresh complete")

    # =========================================================================== #
    @pipeline_step("public_catalog_pawprints", message="PAWPRINTS SOURCE LISTS")
    def build_public_catalog_pawprints(self):
        """Write the source list of every pawprint product (one table per detector)."""
        self.sources_resampled_cal.build_public_catalog(
            photerr_internal=self.setup.photometric_error_floor,
            paths_images=self.resampled.paths_pawprints,
        )

    @pipeline_step("public_catalog_stacks", message="STACKS SOURCE LISTS")
    def build_public_catalog_stacks(self):
        """Write the source list of every stack (one table per detector) and plot its
        offsets against Gaia."""
        self.sources_stacks_cal.build_public_catalog(
            photerr_internal=self.setup.photometric_error_floor,
        )
        if self.setup.qc_plots:
            self.sources_stacks_cal.plot_qc_astrometry_scatter()

    @pipeline_step("public_catalog", message="PUBLIC CATALOG")
    def build_public_catalog(self):
        """Build the public release source catalog from the tile and plot its offsets
        against Gaia."""
        self.sources_tile_cal.build_public_catalog(
            photerr_internal=self.setup.photometric_error_floor,
        )
        if self.setup.qc_plots:
            self.sources_tile_cal.plot_qc_astrometry_scatter()

    # =========================================================================== #
    # PSF photometry of the tile (4.0)
    def _psf_from_exposures(self) -> bool:
        """The PSF of the tile is made from the resampled exposures if the run has them
        (True). If all of them are gone (archived or cleaned run), the kept file is used
        (False). Stops if only some are gone: a PSF is never made from a part of them."""
        paths = self._paths_resampled
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing and len(missing) < len(paths):
            raise PipelineValueError(
                f"{len(missing)} of {len(paths)} resampled exposures are missing (e.g. "
                f"'{missing[0]}'), the PSF of the tile needs all: restore them or reset "
                f"the run from 'resampled'",
                logger=self.log,
            )
        return not missing

    def check_psf_mix(self):
        """Stop at once, not after hours, if the PSF of the tile cannot be used: the kept
        file is missing, damaged or of another version and will not be made in this run,
        or the tile was made without the clip log that it is made with. The pixels of the
        kept file are compared with those of the tile in ``psf_mix_tile``. All of the file
        (0.4 to 1 GB) is read only if the fit is still to run."""
        if not (self.setup.build_psf_photometry and self.status.resampled):
            return
        if self.status.psf_mix_tile or not self._psf_from_exposures():
            from vircampype.tools.psfmix import verify_mix

            verify_mix(
                self.setup.path_coadd_psfmix,
                self.setup.name,
                whole=not self.status.psf_photometry_tile,
            )
        elif self.status.tile and not os.path.isfile(self.setup.path_coadd_cliplog):
            raise PipelineFileNotFoundError(
                f"{self.setup.path_coadd} has no clip log "
                f"{self.setup.path_coadd_cliplog}: reset the run from 'tile'",
                logger=self.log,
            )

    def check_psf_catalog(self):
        """A PSF catalog that the status calls finished must be there with the file of
        its plots, undamaged, and be that of this tile, its kept PSF and this version:
        stop at once if not."""
        if not (self.setup.build_psf_photometry and self.status.psf_photometry_tile):
            return
        from vircampype.tools.psfcatalog import check_catalog

        check_catalog(
            path=self.setup.path_coadd_psf_sources,
            path_tile=self.setup.path_coadd,
            path_mix=self.setup.path_coadd_psfmix,
            path_qc=self.setup.path_coadd_psf_qc,
        )

    @pipeline_step("psf_mix_tile", message="TILE PSF")
    def psf_mix_tile(self):
        """Keep the PSF of the tile: weights, PSF models and wings of the exposures."""
        exposures = self.resampled if self._psf_from_exposures() else None
        self.tile.build_psf_mix(exposures)

    @pipeline_step("psf_photometry_tile", message="TILE PSF PHOTOMETRY")
    def psf_photometry_tile(self):
        """PSF photometry and PSF catalog of the tile."""
        self.tile.build_psf_catalog()

    @pipeline_step("qc_psf_photometry_tile", message="TILE QC PSF PHOTOMETRY")
    def qc_psf_photometry_tile(self):
        """QC plots of the PSF catalog, from files: they can fail without a new fit."""
        if self.setup.qc_plots:
            self.tile.plot_qc_psf_photometry()

    # =========================================================================== #
    # Cleaning/archiving
    def shallow_clean(self):
        """Remove intermediate processing steps,
        but leave the most important files in the directory tree."""
        log = logging.getLogger(__name__)
        targets = [
            (self.setup.folders["illumcorr"], "*"),
            (self.setup.folders["processed_basic"], "*"),
            (self.setup.folders["processed_final"], "*.fits"),
            (self.setup.folders["processed_final"], "*.fits.tab"),
            (self.setup.folders["processed_final"], "*.ahead"),
            # Science pawprints before their weights: an interrupted cleanup
            # leaves no pawprint without its weight (check_gaia_reference)
            (self.setup.folders["resampled"], "*.resamp.fits"),
            (self.setup.folders["resampled"], "*"),
            # PSF models of the resampled pawprints; the kept PSF mix has them
            (self.setup.folders["psf"], "*"),
            (self.setup.folders["statistics"], "*"),
        ]
        for path, pattern in targets:
            n_removed = clean_directory(path, pattern=pattern)
            log.info(f"Cleaned {path} (pattern '{pattern}'): {n_removed} files")

    def deep_clean(self):
        """Runs a shallow clean followed by deleting the pipeline status"""
        self.shallow_clean()
        # WARNING so the removal of the status (and the run logs in temp,
        # including the live one) is visible on the console and on record.
        logging.getLogger(__name__).warning(
            f"Deep clean: removing pipeline status and logs from "
            f"{self.setup.folders['temp']}"
        )
        clean_directory(self.setup.folders["temp"])

    @property
    def _path_archive_marker(self) -> str:
        """Exists while archiving runs (and after an interrupted archive)."""
        return f"{self.setup.folders['temp']}archive_in_progress"

    @pipeline_step("archive", message="ARCHIVING")
    def archive(self):
        """Run a shallow clean and compress all remaining FITS images.

        Delivered products (primary header with PRODCATG) are never compressed.
        A marker file is written before the cleanup and stays: the cleanup deletes
        files that ``check_gaia_reference`` would otherwise require when an
        interrupted archive resumes (or the run is unarchived). ``reset_status``
        removes it.
        """
        from astropy.io import fits

        open(self._path_archive_marker, "w").close()
        self.shallow_clean()

        # Find all remaining FITS files (recursive), except the products
        fits_files = sorted(
            glob.glob(self.setup.folders["object"] + "/**/*.fits", recursive=True)
        )
        n_all = len(fits_files)
        fits_files = [f for f in fits_files if "PRODCATG" not in fits.getheader(f, 0)]
        logging.getLogger(__name__).info(
            f"Archive: {n_all - len(fits_files)} product files left uncompressed"
        )
        # Lossy compression would break the exact rebuild of the tile detection
        # images (background), the WIN window cap (map) and the PSF catalog with its
        # plots (its other inputs are products or no FITS images)
        keep = set()
        if self.setup.build_psf_photometry or os.path.isfile(
            self.setup.path_coadd_psf_sources
        ):  # also the catalog of an earlier run with the switch on
            modes = ("mjd.eff", "exptime", "nimg")
            keep = {self._path_statistics_tile(m) for m in modes}
            keep |= {saturation_map_path(self.setup.path_coadd)}
            keep |= {self.setup.path_coadd_psfmix, self.setup.path_coadd_psf_qc}
            keep |= {self.setup.path_coadd_psf_sources, self.setup.path_coadd_sources}
            keep = {os.path.realpath(p) for p in keep}
        fits_files = [
            f
            for f in fits_files
            if not f.endswith(_ARCHIVE_KEEP) and os.path.realpath(f) not in keep
        ]

        if fits_files:
            n_jobs = min(self.setup.n_jobs, 2)
            compress_images(
                fits_files,
                q=self.setup.fpack_quantization_factor,
                n_jobs=n_jobs,
            )

    def unarchive(self):
        """Uncompress all compressed FITS files and reset archive status."""

        # Find all compressed files (recursive)
        fz_files = sorted(
            glob.glob(self.setup.folders["object"] + "/**/*.fz", recursive=True)
        )

        if fz_files:
            funpack_bin = shutil.which("funpack")
            if funpack_bin is None:
                raise PipelineFileNotFoundError("funpack executable not found in PATH")
            cmds = [f"{shlex.quote(funpack_bin)} -F {shlex.quote(f)}" for f in fz_files]
            n_jobs = min(self.setup.n_jobs, 2)
            run_commands_shell_parallel(
                cmds=cmds,
                n_jobs=n_jobs,
                silent=True,
                label="Decompressing",
                raise_on_error=True,
            )
            missing = [
                f.removesuffix(".fz")
                for f in fz_files
                if not os.path.isfile(f.removesuffix(".fz"))
            ]
            if missing:
                raise PipelineFileNotFoundError(
                    f"funpack did not restore {len(missing)} file(s) "
                    f"(e.g. '{missing[0]}')"
                )

        self.update_status(archive=False)

    # =========================================================================== #
    # Notifications
    def _notify_pushover(self, message: str) -> None:
        """Send a Pushover notification if credentials are configured."""
        if self.setup.pushover_user_key and self.setup.pushover_api_token:
            import requests

            try:
                notify_pushover(
                    title=f"vircampype: {self.setup.name}",
                    message=message,
                    user_key=self.setup.pushover_user_key,
                    api_token=self.setup.pushover_api_token,
                )
            except requests.RequestException as exc:
                self.log.warning(f"Pushover notification failed: {exc}")

    # =========================================================================== #
    # Pipeline processors
    @_notify_on_completion
    def process_calibration(self):
        """Sequentially build master calibration files."""

        # Master bad pixel mask
        self.build_master_bpm()

        # Master non-linearity tables
        self.build_master_linearity()

        # Master darks
        self.build_master_dark()

        # Master gain and read noise tables
        self.build_master_gain()

        # Master flat
        self.build_master_twilight_flat()

        # Global master weight
        self.build_master_weight_global()

    @_notify_on_completion
    def process_science(self):
        """Sequentially process science data."""

        # Before any status flag can skip a step: refuse to resume a reduction whose
        # astrometry was made with another Gaia release or cut
        self.check_gaia_reference()
        self.check_psf_mix()
        self.check_psf_catalog()

        # Basic processing
        self.process_raw_basic()

        # Build static sky, source masks, dynamic sky, and master photometry
        self.build_master_photometry()
        self.build_master_astrometry()
        self.build_master_source_mask()
        self.build_master_sky()

        # Final science data and weight maps
        self.process_science_final()

        # Build final weights
        self.build_master_weight_image()

        # Build coadd header and run scamp
        self.build_coadd_header()
        self.calibrate_astrometry()

        # Illumination correction, resampling, and image stats
        self.illumination_correction()
        self.resample()

        # Build statistics (required for mosaics/deep stacks, not for phase 3)
        self.build_statistics_resampled()

        # Saturation map of every pawprint (stacks, tile and pawprints count them)
        self.build_saturation_maps_resampled()

        # PSF model of every pawprint (for the PSF photometry of the tile)
        if self.setup.build_psf_photometry:
            self.build_psf_models_resampled()

        # Single-exposure pawprint products: catalogs, files with their photometric cards,
        # CRDER
        if self.setup.build_pawprints:
            self.photometry_pawprints()
            self.build_pawprints()
            self.qc_astrometry_pawprints()
            self.build_statistics_pawprints()
            self.classification_pawprints()
            self.build_public_catalog_pawprints()
        # self.photerr_internal()

        # Build and calibrate stacks
        if self.setup.build_stacks:
            self.build_stacks()
            self.build_saturation_map_stacks()
            self.photometry_stacks()
            self.qc_photometry_stacks()
            self.qc_astrometry_stacks()
            self.qc_psf_stacks()
            self.build_statistics_stacks()
            self.classification_stacks()
            self.build_public_catalog_stacks()

        # Build and calibrate tile, then its source list (photometry writes PHOTZP into
        # the tile image before the completeness run reads it)
        if self.setup.build_tile:
            self.build_tile()
            self.build_saturation_map_tile()
            self.exposure_map_tile()
            self._check_tile_winpos_cap()
            self._check_tile_background()
            self.photometry_tile()
            self.qc_photometry_tile()
            self.qc_psf_tile()
            if self.setup.build_completeness:
                self.qc_completeness_tile()
            self.build_statistics_tile()
            self.qc_astrometry_tile()  # needs the statistics tables (epochs)
            self.classification_tile()
            self.build_public_catalog()
            if self.setup.build_psf_photometry:
                self.psf_mix_tile()
                self.psf_photometry_tile()
                self.qc_psf_photometry_tile()

        # Build QC summary table
        self.build_qc_summary()

        # Phase 3 check and identity cards of every product, after the last header edit
        self.finalize_products()

        if self.setup.archive:
            self.archive()

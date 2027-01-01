import dataclasses
import logging
import os
import pickle

from vircampype.pipeline.errors import PipelineValueError

log = logging.getLogger(__name__)


def _running_version() -> str:
    """major.minor of the running vircampype (recorded in the saved status)."""
    import vircampype

    return ".".join(vircampype.__version__.split(".")[:2])


def _check_version(path: str, version: str | None) -> None:
    """Raise unless a status file's version is the running major.minor."""
    if version != _running_version():
        started = f"v{version}" if version else "a version before 3.3"
        raise PipelineValueError(
            f"{path}: run started with {started}; process with "
            f"{_running_version()} only from a clean setup (--reset all)",
            logger=log,
        )


def check_status_version(path: str) -> None:
    """Version check of an existing status file before a progress reset, which would
    otherwise reuse the products of another version. No file, or an unreadable one
    (reset recovers from a corrupted status), passes."""
    try:
        with open(path, "rb") as f:
            status = pickle.load(f)
    except FileNotFoundError:
        return
    except (OSError, EOFError, pickle.UnpicklingError) as e:
        log.warning(f"Unreadable pipeline status {path} ({e}); resetting it")
        return
    if isinstance(status, dict):
        _check_version(path, status.get("version"))


# Order follows Pipeline.process_science and must be kept in sync with it
_SCIENCE_PREFIX = (
    "processed_raw_basic",
    "master_photometry",
    "master_astrometry",
    "master_source_mask",
    "master_sky",
    "processed_raw_final",
    "master_weight_image",
    "tile_header",
    "astrometry",
    "illumcorr",
    "resampled",
    "statistics_resampled",
    "saturation_maps_resampled",
    "photometry_pawprints",
    "photerr_internal",
)
_PAWPRINT_STEPS = (
    "pawprints",
    "qc_astrometry_pawprints",
    "statistics_pawprints",
    "classification_pawprints",
    "public_catalog_pawprints",
)
_STACK_STEPS = (
    "stacks",
    "saturation_map_stacks",
    "photometry_stacks",
    "qc_photometry_stacks",
    "qc_astrometry_stacks",
    "qc_psf_stacks",
    "statistics_stacks",
    "classification_stacks",
    "public_catalog_stacks",
)
_TILE_STEPS = (
    "tile",
    "saturation_map_tile",
    "exposure_map",
    "photometry_tile",
    "qc_photometry_tile",
    "qc_psf_tile",
    "qc_completeness_tile",
    "statistics_tile",
    "qc_astrometry_tile",
    "classification_tile",
    "public_catalog",
)
# The PSF photometry (4.0) needs the PSF models of the resampled pawprints and everything of
# the tile, nothing of the pawprint products and the stacks
_PSF_MODELS = ("psf_models_resampled",)
_PSF_STEPS = ("psf_mix_tile", "psf_photometry_tile", "qc_psf_photometry_tile")
_TAIL = (*_PSF_STEPS, "qc_summary", "archive")


@dataclasses.dataclass
class PipelineStatus:
    """
    Class to manage and store the status of a pipeline.

    Attributes
    ----------
    master_bpm : bool
        Status of Master BPM, defaults to False.
    master_linearity : bool
        Status of Master Linearity, defaults to False.
    master_dark : bool
        Status of Master Dark, defaults to False.
    master_gain : bool
        Status of Master Gain, defaults to False.
    master_twilight_flat : bool
        Status of Master Twilight Flat, defaults to False.
    master_weight_global : bool
        Status of Master Weight Global, defaults to False.
    processed_raw_basic : bool
        Status of Processed Raw Basic, defaults to False.
    master_source_mask : bool
        Status of Master Source Mask, defaults to False.
    master_sky : bool
        Status of Master Sky, defaults to False.
    master_photometry : bool
        Status of Master Photometry, defaults to False.
    master_astrometry : bool
        Status of Master Astrometry, defaults to False.
    processed_raw_final : bool
        Status of Processed Raw Final, defaults to False.
    master_weight_image : bool
        Status of Master Weight Image, defaults to False.
    tile_header : bool
        Status of Tile Header, defaults to False.
    astrometry : bool
        Status of Astrometry, defaults to False.
    illumcorr : bool
        Status of Illumination Correction, defaults to False.
    resampled : bool
        Status of Resampled, defaults to False.
    statistics_resampled : bool
        Status of Statistics for Resampled, defaults to False.
    saturation_maps_resampled : bool
        Status of the pawprint saturation maps, defaults to False.
    psf_models_resampled : bool
        Status of the pawprint PSF models (4.0 PSF photometry), defaults to False.
    photometry_pawprints : bool
        Status of Photometry Pawprints, defaults to False.
    photerr_internal : bool
        Status of Photometry Error Internal, defaults to False.
    pawprints : bool
        Status of the single-exposure pawprint products, defaults to False.
    qc_astrometry_pawprints : bool
        Status of the pawprint CRDER cards, defaults to False.
    stacks : bool
        Status of Stacks, defaults to False.
    saturation_map_stacks : bool
        Status of the stack saturation maps, defaults to False.
    statistics_stacks : bool
        Status of Statistics Stacks, defaults to False.
    classification_stacks : bool
        Status of Classification Stacks, defaults to False.
    photometry_stacks : bool
        Status of Photometry Stacks, defaults to False.
    qc_photometry_stacks : bool
        Status of Quality Control Photometry Stacks, defaults to False.
    qc_astrometry_stacks : bool
        Status of Quality Control Astrometry Stacks, defaults to False.
    exposure_map : bool
        Status of Exposure Map, defaults to False.
    psf_mix_tile : bool
        Status of the kept file with the PSF of the tile (4.0), defaults to False.
    psf_photometry_tile : bool
        Status of the PSF catalog of the tile (4.0), defaults to False.
    qc_psf_photometry_tile : bool
        Status of the QC plots of the PSF catalog (4.0), defaults to False.

    Methods
    -------
    update(**kwargs):
        Updates the statuses of provided attributes.
    reset():
        Resets all status attributes to False.
    save(path: str):
        Saves the current instance's status dictionary to a file.
    load(path: str):
        Loads an instance's status dictionary from a file.

    """

    master_bpm: bool = False
    master_linearity: bool = False
    master_dark: bool = False
    master_gain: bool = False
    master_twilight_flat: bool = False
    master_weight_global: bool = False
    processed_raw_basic: bool = False
    master_source_mask: bool = False
    master_sky: bool = False
    master_photometry: bool = False
    master_astrometry: bool = False
    processed_raw_final: bool = False
    master_weight_image: bool = False
    tile_header: bool = False
    astrometry: bool = False
    illumcorr: bool = False
    resampled: bool = False
    statistics_resampled: bool = False
    saturation_maps_resampled: bool = False
    psf_models_resampled: bool = False
    photometry_pawprints: bool = False
    photerr_internal: bool = False
    pawprints: bool = False
    qc_astrometry_pawprints: bool = False
    statistics_pawprints: bool = False
    classification_pawprints: bool = False
    public_catalog_pawprints: bool = False
    stacks: bool = False
    saturation_map_stacks: bool = False
    statistics_stacks: bool = False
    classification_stacks: bool = False
    photometry_stacks: bool = False
    qc_photometry_stacks: bool = False
    qc_astrometry_stacks: bool = False
    qc_psf_stacks: bool = False
    public_catalog_stacks: bool = False
    tile: bool = False
    saturation_map_tile: bool = False
    exposure_map: bool = False
    statistics_tile: bool = False
    classification_tile: bool = False
    photometry_tile: bool = False
    qc_photometry_tile: bool = False
    qc_astrometry_tile: bool = False
    qc_psf_tile: bool = False
    qc_completeness_tile: bool = False
    qc_summary: bool = False
    public_catalog: bool = False
    psf_mix_tile: bool = False
    psf_photometry_tile: bool = False
    qc_psf_photometry_tile: bool = False
    archive: bool = False

    def update(self, **kwargs):
        """
        Updates the statuses of provided attributes.

        Parameters
        ----------
        **kwargs : kwargs
            Keyword arguments representing the statuses to update.

        Raises
        ------
        ValueError
            If provided status attribute does not exist.

        """
        for key, value in kwargs.items():
            if key not in dataclasses.asdict(self):
                raise ValueError(f"Cannot set pipeline status for attribute '{key}'")
            else:
                setattr(self, key, value)

    def reset(self):
        """
        Resets all status attributes to False.

        """
        for field in dataclasses.fields(self):
            setattr(self, field.name, False)

    def reset_from(self, step: str) -> None:
        """
        Clears `step` and everything that depends on it (later steps of its
        group plus the tail, for a pawprint or stack step without the PSF photometry of
        the tile; a prefix step also clears the pawprint, stack and tile branches and
        the PSF models).
        Does not save; callers save.

        Raises
        ------
        ValueError
            If the run is archived or `step` is unknown.

        """
        if self.archive:
            raise ValueError("Cannot reset an archived run: unarchive first")
        for group in (
            _SCIENCE_PREFIX,
            _PAWPRINT_STEPS,
            _STACK_STEPS,
            _TILE_STEPS,
            _PSF_MODELS,
            _TAIL,
        ):
            if step in group:
                break
        else:
            raise ValueError(f"Unknown pipeline step '{step}'")
        names = group[group.index(step) :] + (() if group is _TAIL else _TAIL)
        if group in (_PAWPRINT_STEPS, _STACK_STEPS):
            names = tuple(n for n in names if n not in _PSF_STEPS)
        if group is _SCIENCE_PREFIX:
            names += _PAWPRINT_STEPS + _STACK_STEPS + _TILE_STEPS + _PSF_MODELS
        for name in names:
            setattr(self, name, False)

    def save(self, path: str):
        """
        Saves the current instance's status dictionary, with the pipeline version
        (major.minor) under the key ``version``, to a file.

        Parameters
        ----------
        path : str
            The path of the file to save to.

        """
        part = f"{path}.{os.getpid()}.part"
        try:
            with open(part, "wb") as f:
                pickle.dump(
                    {**dataclasses.asdict(self), "version": _running_version()}, f
                )
                f.flush()
                os.fsync(f.fileno())
            os.replace(part, path)
        finally:
            if os.path.exists(part):
                os.remove(part)

    def load(self, path: str):
        """
        Loads an instance's status dictionary from a file.

        Parameters
        ----------
        path : str
            The path of the file to load from.

        Raises
        ------
        PipelineValueError
            If the run was started with another pipeline version (major.minor), or
            before versions were recorded (pre-3.3).
        ValueError
            If loaded file contains keys that are not in the dataclass fields.

        """
        with open(path, "rb") as f:
            status = pickle.load(f)
        _check_version(path, status.pop("version", None))
        for key in ("phase3", "psf_models_stacks"):
            if key in status:
                log.warning(f"Dropping removed pipeline status key '{key}'")
                del status[key]
        self.update(**status)

    @property
    def dict(self) -> dict:
        """
        Returns the status dictionary.

        Returns
        -------
        dict
            The status dictionary.

        """
        return dataclasses.asdict(self)

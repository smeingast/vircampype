import os
import tempfile
from collections.abc import Iterable

import numpy as np
from astropy.io import fits
from astropy.table import Table

from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.gaiatools import check_gaia_cards
from vircampype.tools.systemtools import *

__all__ = [
    "sextractor2imagehdr",
    "read_aheaders",
    "write_aheaders",
    "check_ahead_gaia",
    "verify_sextractor_multi_seeing",
    "verify_sextractor_winpos_cap",
    "SextractorSetup",
    "SwarpSetup",
    "ScampSetup",
    "PSFExSetup",
    "SkymakerSetup",
]


def sextractor2imagehdr(path):
    """
    Obtains image headers from sextractor catalogs.

    Parameters
    ----------
    path : str
        Path to Sextractor FITS table.

    Returns
    -------
    iterable
        List of image headers found in file.

    """

    # Read image headers into tables
    with fits.open(path) as hdulist:
        headers = []
        for i in range(1, len(hdulist), 2):
            fhc = hdulist[i].data["Field Header Card"][0]
            fhc = [
                item.decode("UTF-8") if isinstance(item, bytes) else item
                for item in fhc
            ]
            header_string = "\n".join(fhc)
            header = fits.Header.fromstring(header_string, sep="\n")
            headers.append(header)

    # Convert to headers and return
    return headers


def read_aheaders(path: str, strict: bool = False):
    """
    Reads aheader files created by scamp into FITS header instances.

    Parameters
    ----------
    path : str
        Path to aheader file
    strict : bool, optional
        Raise PipelineValueError if the file holds no header or its last header
        has no closing END card (an incomplete file).

    Returns
    -------
    list
        List containing each extension as a fits Header.

    """

    # Create empty list of output headers
    headers = []

    # Open file
    with open(path, "r") as file:
        lines = file.read().splitlines()

    # Parse line-wise; an HDU ends at an END-only line. Match the exact line,
    # not the substring "END" (a card VALUE like OBJECT='BENDER' contains it).
    cards = []
    for line in lines:
        if line.strip() == "END":
            if cards:
                headers.append(fits.Header(cards))
            cards = []
            continue
        if not line.strip():
            continue
        card = fits.Card.fromstring(line)
        card.verify(option="silentfix+ignore")
        if not card.is_blank:
            cards.append(card)

    # Trailing cards without a closing END (defensive; scamp always writes it)
    if strict and (cards or not headers):
        raise PipelineValueError(
            f"SCAMP header '{path}' is incomplete "
            f"({'no closing END card' if cards else 'no headers'}). "
            f"Delete it to re-solve."
        )
    if cards:
        headers.append(fits.Header(cards))

    # Return list of headers
    return headers


def write_aheaders(headers: Iterable, path: str):
    """
    Write a list of FITS headers into the astromatic aheader format.

    Parameters
    ----------
    headers : Iterable
        List of headers.
    path : str
        File path to write to.

    """

    # Convert to strings
    headers_str = [h.tostring(endcard=True, padding=False, sep="\n") for h in headers]

    # Join all extensions together
    ss = "\n".join(headers_str)

    # Write to a temporary file next to the target and move it into place, so that
    # an interrupted write never leaves a truncated header file
    path_part = f"{path}.part"
    with open(path_part, "w") as file:
        file.write(ss)
    os.replace(path_part, path)


def check_ahead_gaia(
    path: str, ruwe_max: float | None, n_headers: int | None = None
) -> None:
    """Raise PipelineValueError unless the .ahead file is a complete SCAMP solution
    against this run's Gaia reference.

    Every header must carry :func:`~vircampype.tools.gaiatools.gaia_cards` (release
    and cut), the file must end with an END card and, if given, hold ``n_headers``
    headers. Keeps solutions against another Gaia release or cut (cached, left in a
    resumed run folder, or supplied as external headers) out of a run.
    """
    headers = read_aheaders(path, strict=True)
    if n_headers not in (None, len(headers)):
        raise PipelineValueError(
            f"SCAMP header '{path}' is incomplete ({len(headers)} headers of "
            f"{n_headers}). Delete it to re-solve."
        )
    for header in headers:
        check_gaia_cards(header, ruwe_max, f"SCAMP header '{path}'")


def verify_sextractor_winpos_cap(setup):
    """Verify that the SExtractor binary knows WINPOS_SIGMAP (window-cap patch).

    Raises PipelineError if ``sex -dd`` does not list the parameter.
    """
    import subprocess

    from vircampype.pipeline.errors import PipelineError

    sxs = SextractorSetup(setup=setup)
    try:
        res = subprocess.run(
            [sxs.bin, "-dd"], capture_output=True, text=True, check=False
        )
    except OSError as e:
        raise PipelineError(f"Cannot run SExtractor '{sxs.bin}': {e}") from e
    if res.returncode != 0:
        raise PipelineError(
            f"SExtractor '{sxs.bin} -dd' failed (exit {res.returncode}): "
            f"{res.stderr.strip()}"
        )
    if "WINPOS_SIGMAP" not in res.stdout:
        raise PipelineError(
            f"SExtractor '{sxs.bin}' has no WINPOS_SIGMAP (sex_winpos_cap needs the "
            "window-cap build)"
        )


def verify_sextractor_multi_seeing(setup):
    """Verify that the SExtractor binary supports multi-seeing CLASS_STAR.

    Runs SExtractor on a tiny synthetic image with two SEEING_FWHM values and
    checks that the output CLASS_STAR column is 2D.  Raises PipelineError if
    the installed binary does not support multi-seeing.

    Parameters
    ----------
    setup : Setup
        Pipeline setup (used to locate the SExtractor binary and resources).

    """
    import shutil
    import subprocess

    from vircampype.pipeline.errors import PipelineError

    sxs = SextractorSetup(setup=setup)

    # Create a minimal 64x64 FITS image with a few bright sources
    rng = np.random.default_rng(0)
    data = rng.normal(100, 10, (64, 64)).astype(np.float32)
    for x, y in [(20, 20), (40, 40), (10, 50)]:
        data[y - 1 : y + 2, x - 1 : x + 2] += 500

    tmp_dir = tempfile.mkdtemp(prefix="sex_check_")
    path_image = os.path.join(tmp_dir, "test.fits")
    path_catalog = os.path.join(tmp_dir, "test.cat")
    path_param = os.path.join(tmp_dir, "test.param")

    try:
        fits.PrimaryHDU(data).writeto(path_image, overwrite=True)

        with open(path_param, "w") as f:
            f.write("XWIN_IMAGE\nYWIN_IMAGE\nCLASS_STAR\n")

        argv = [
            sxs.bin,
            "-c",
            sxs.default_config,
            path_image,
            "-CATALOG_NAME",
            path_catalog,
            "-CATALOG_TYPE",
            "FITS_LDAC",
            "-PARAMETERS_NAME",
            path_param,
            "-FILTER_NAME",
            sxs.default_filter,
            "-STARNNW_NAME",
            sxs.default_nnw,
            "-WEIGHT_TYPE",
            "NONE",
            "-DETECT_THRESH",
            "3.0",
            "-SEEING_FWHM",
            "0.8,1.0",
            "-VERBOSE_TYPE",
            "QUIET",
        ]
        try:
            res = subprocess.run(argv, capture_output=True, text=True, check=False)
        except OSError as e:
            raise PipelineError(f"Cannot run SExtractor '{sxs.bin}': {e}") from e
        if res.returncode != 0 or not os.path.isfile(path_catalog):
            raise PipelineError(
                f"SExtractor multi-seeing check failed (exit {res.returncode}): "
                f"{res.stderr.strip()}"
            )

        cat_data = Table.read(path_catalog, hdu=2)
        class_star = np.array(cat_data["CLASS_STAR"])

        if class_star.ndim != 2 or class_star.shape[1] != 2:
            raise PipelineError(
                message=(
                    "The installed SExtractor binary does not support "
                    "multi-seeing CLASS_STAR. Install the modified version "
                    "from github.com/smeingast/sextractor "
                    "(branch feature/multi-seeing-class-star)."
                ),
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class AstromaticSetup:
    _package_name = ""

    def __init__(self, setup):
        from vircampype.pipeline.main import Setup

        self.setup = Setup.load_pipeline_setup(setup)
        if not os.path.isfile(self.bin):
            raise ValueError(f"Cannot find executable '{self.bin_name}'")

    @property
    def bin(self):
        return which(self.bin_name)

    @property
    def bin_name(self):
        return ""

    @property
    def package(self):
        return f"vircampype.resources.astromatic.{self._package_name}"

    @property
    def package_presets(self):
        return f"{self.package}.presets"

    @property
    def default_config(self):
        """
        Searches for default config file in resources.

        Returns
        -------
        str
            Path to default config

        """
        return get_resource_path(package=self.package, resource="default.config")


class SextractorSetup(AstromaticSetup):
    _package_name = "sextractor"

    def __init__(self, setup):
        super().__init__(setup=setup)

    @property
    def bin_name(self):
        return self.setup.bin_sex

    @property
    def default_filter(self):
        """
        Path for default convolution filter.

        Returns
        -------
        str
            Path to file.
        """

        return get_resource_path(package=self.package, resource="gauss_2.0_5x5.conv")

    @property
    def default_nnw(self):
        """
        Path for default nnw file.

        Returns
        -------
        str
            Path to file.
        """

        return get_resource_path(package=self.package, resource="default.nnw")

    def path_yml(self, preset):
        """
        Returns path to sextractor yml file, given preset.

        Parameters
        ----------
        preset : str
            Which preset to use.

        Returns
        -------
        str
            Path to preset yml.
        """

        return get_resource_path(package=self.package_presets, resource=f"{preset}.yml")

    def path_param(self, preset):
        """
        Returns path to sextractor param file, given preset.

        Parameters
        ----------
        preset : str
            Which preset to use.

        Returns
        -------
        str
            Path to preset param.
        """

        return get_resource_path(
            package=self.package_presets, resource=f"{preset}.param"
        )


class SwarpSetup(AstromaticSetup):
    _package_name = "swarp"

    def __init__(self, setup):
        super().__init__(setup=setup)

    @property
    def bin_name(self):
        return self.setup.bin_swarp

    @property
    def resample_suffix(self):
        """
        Returns resample suffix.

        Returns
        -------
        str
            Resample suffix.
        """
        return ".resamp.fits"

    @property
    def preset_resampling(self):
        """
        Obtains path to resampling preset for swarp.

        Returns
        -------
        str
            Path to preset.
        """
        return get_resource_path(
            package=self.package_presets, resource="resampling.yml"
        )

    @property
    def preset_coadd(self):
        """
        Obtains path to coadd preset for swarp.

        Returns
        -------
        str
            Path to preset.
        """
        return get_resource_path(package=self.package_presets, resource="coadd.yml")


class ScampSetup(AstromaticSetup):
    _package_name = "scamp"

    def __init__(self, setup):
        super().__init__(setup=setup)

    @property
    def bin_name(self):
        return self.setup.bin_scamp

    @property
    def preset_config(self) -> str:
        """
        Returns path to the scamp preset config based on scamp_mode.

        Returns
        -------
        str
            Path to preset config.

        """
        if self.setup.scamp_mode == "loose":
            return self._path_config_loose
        elif self.setup.scamp_mode == "fix_focalplane":
            return self._path_config_fix_focalplane
        else:
            raise ValueError(f"Scamp mode '{self.setup.scamp_mode}' not supported")

    @property
    def _path_config_loose(self) -> str:
        """
        Searches for loose config file in resources.

        Returns
        -------
        str
            Path to loose config.

        """
        return get_resource_path(
            package=self.package_presets, resource="scamp_loose.yml"
        )

    @property
    def _path_config_fix_focalplane(self) -> str:
        """
        Searches for fix focalplane config file in resources.

        Returns
        -------
        str
            Path to fix focalplane config.

        """
        return get_resource_path(package=self.package_presets, resource="scamp_ffp.yml")

    @staticmethod
    def qc_types(joined=False):
        """
        QC check plot types for scamp.

        Parameters
        ----------
        joined : bool, optional
            If set, list will be joined by ',' to make it readable for scamp.

        Returns
        -------
        iterable, str
            List or str with QC checkplot types.

        """
        types = [
            "SKY_ALL",
            "FGROUPS",
            "DISTORTION",
            "ASTR_INTERROR1D",
            "ASTR_INTERROR2D",
            "ASTR_REFERROR1D",
            "ASTR_REFERROR2D",
            "ASTR_PIXERROR1D",
            "ASTR_SUBPIXERROR1D",
            "ASTR_CHI2",
            "ASTR_REFSYSMAP",
            "ASTR_XPIXERROR2D",
            "ASTR_YPIXERROR2D",
            "SHEAR_VS_AIRMASS",
        ]
        # "PHOT_ERROR", "PHOT_ERRORVSMAG", "PHOT_ZPCORR", "PHOT_ZPCORR3D"]
        if joined:
            return ",".join(types)
        else:
            return types

    def qc_names(self, joined=False):
        """
        List or str containing scamp QC plot names.

        Parameters
        ----------
        joined : bool, optional
            If set, list will be joined by ',' to make it readable for scamp.

        Returns
        -------
        iterable, str
            List or str with QC checkplot types.

        """
        names = [
            f"{self.setup.folders['qc_astrometry']}scamp_{qt.lower()}"
            for qt in self.qc_types(joined=False)
        ]
        if joined:
            return ",".join(names)
        else:
            return names


class PSFExSetup(AstromaticSetup):
    _package_name = "psfex"

    def __init__(self, setup):
        super().__init__(setup=setup)

    @property
    def bin_name(self):
        return self.setup.bin_psfex

    def path_yml(self, preset):
        """
        Returns path to PSFEx yml file, given preset.

        Parameters
        ----------
        preset : str
            Which preset to use.

        Returns
        -------
        str
            Path to preset yml.
        """

        return get_resource_path(package=self.package_presets, resource=f"{preset}.yml")

    @staticmethod
    def checkplot_types(joined=False):
        """
        QC check plot types for psfex.

        Parameters
        ----------
        joined : bool, optional
            If set, list will be joined by ',' to make it readable for psfex.

        Returns
        -------
        iterable, str
            List or str with QC checkplot types.

        """
        types = [
            "SELECTION_FWHM",
            "FWHM",
            "ELLIPTICITY",
            "COUNTS",
            "COUNT_FRACTION",
            "CHI2",
            "RESIDUALS",
        ]
        if joined:
            return ",".join(types)
        else:
            return types

    def checkplot_names(self, joined=False):
        """
        List or str containing psfex QC plot names.

        Parameters
        ----------
        joined : bool, optional
            If set, list will be joined by ',' to make it readable for psfex.

        Returns
        -------
        iterable, str
            List or str with QC checkplot names.

        """
        names = [
            f"{self.setup.folders['qc_psf']}{ct.lower()}"
            for ct in self.checkplot_types(joined=False)
        ]
        if joined:
            return ",".join(names)
        else:
            return names

    @staticmethod
    def checkimage_types(joined=False):
        """
        QC check image types for psfex.

        Parameters
        ----------
        joined : bool, optional
            If set, list will be joined by ',' to make it readable for psfex.

        Returns
        -------
        iterable, str
            List or str with QC checkimage types.

        """
        types = ["SNAPSHOTS_IMRES", "SAMPLES", "RESIDUALS"]
        if joined:
            return ",".join(types)
        else:
            return types

    def checkimage_names(self, joined=False):
        """
        List or str containing psfex check image names.

        Parameters
        ----------
        joined : bool, optional
            If set, list will be joined by ',' to make it readable for psfex.

        Returns
        -------
        iterable, str
            List or str with QC check image names.

        """
        names = [
            f"{self.setup.folders['qc_psf']}{qt.lower()}"
            for qt in self.checkimage_types(joined=False)
        ]
        if joined:
            return ",".join(names)
        else:
            return names


class SkymakerSetup(AstromaticSetup):
    _package_name = "skymaker"

    def __init__(self, setup):
        super().__init__(setup=setup)

    @property
    def bin_name(self):
        return self.setup.bin_skymaker

    def path_yml(self, preset):
        """
        Returns path to Skymaker yml file, given preset.

        Parameters
        ----------
        preset : str
            Which preset to use.

        Returns
        -------
        str
            Path to preset yml.
        """

        return get_resource_path(package=self.package_presets, resource=f"{preset}.yml")

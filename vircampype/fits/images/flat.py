import logging
import time
import warnings

import numpy as np
from astropy.io import fits
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit

from vircampype.data.cube import ImageCube
from vircampype.fits.images.bpm import MasterBadPixelMask
from vircampype.fits.images.common import FitsImages, MasterImages
from vircampype.fits.tables.gain import MasterGain
from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.tools.fitstools import *
from vircampype.tools.mathtools import *
from vircampype.tools.messaging import *
from vircampype.tools.miscellaneous import *
from vircampype.tools.plottools import *


def robust_variance(data: np.ndarray) -> float:
    """
    Outlier-robust variance estimate, (1.4826 * MAD)^2, ignoring NaNs. Returns NaN
    if there are no finite pixels.
    """
    data = np.asarray(data, dtype=np.float64)
    med = np.nanmedian(data)
    if not np.isfinite(med):
        return np.nan
    mad = np.nanmedian(np.abs(data - med))
    return float((1.4826 * mad) ** 2)


def robust_gain_rdnoise(
    f0: np.ndarray,
    f1: np.ndarray,
    d0: np.ndarray,
    d1: np.ndarray,
    ndit: int = 1,
    n_channels: int = 16,
) -> tuple[float, float, np.ndarray]:
    """
    Outlier-robust gain (e-/ADU) and read noise (e-) of one detector from a pair of
    flats (f0, f1) and a pair of darks (d0, d1). Masked pixels must be NaN.

    The second flat is scaled to the level of the first to remove lamp mismatch,
    f1' = d1 + k * (f1 - d1) with k = median(f0 - d0) / median(f1 - d1). Variances
    of the difference images are the robust (1.4826 * MAD)^2. Gain and read noise are
    computed per readout channel (``n_channels`` equal-width blocks along x) and the
    median over channels is returned. After scaling, the flat difference variance
    corresponds to a signal of S0 + k^2 * S1 = (1 + k) * S0 (= 2 * S0 for matched
    lamps), so gain = (1 + k) * S0 / (var_flat - var_dark).
    Read noise follows the 2 * NDIT convention.

    Returns
    -------
    tuple
        Detector gain, detector read noise, and the per-channel gains.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        s0, s1 = np.nanmedian(f0 - d0), np.nanmedian(f1 - d1)
        scale = (
            s0 / s1
            if np.isfinite(s0) and np.isfinite(s1) and s0 > 0 and s1 > 0
            else np.nan
        )
        f1s = d1 + scale * (f1 - d1)

        width = f0.shape[1] // n_channels
        gains = np.full(n_channels, np.nan)
        rdnoises = np.full(n_channels, np.nan)
        for ch in range(n_channels):
            sl = np.s_[:, ch * width : (ch + 1) * width]
            fvar = robust_variance(f0[sl] - f1s[sl])
            dvar = robust_variance(d0[sl] - d1[sl])
            sig = np.nanmedian(f0[sl] - d0[sl])
            # Read-noise variance in the flat difference is (1 + k^2 + (1-k)^2) * R,
            # the dark difference holds 2 * R
            denom = fvar - 0.5 * (1 + scale**2 + (1 - scale) ** 2) * dvar
            if np.isfinite(denom) and denom > 0 and sig > 0:
                gains[ch] = (1.0 + scale) * sig / denom
                rdnoises[ch] = gains[ch] * np.sqrt(dvar / (2 * ndit))
        if np.all(np.isnan(gains)):
            return np.nan, np.nan, gains
        return float(np.nanmedian(gains)), float(np.nanmedian(rdnoises)), gains


def closest_group(groups: list, mjd: float, max_lag: float):
    """
    Return the group whose mean MJD is closest to ``mjd``, or None if the
    difference exceeds ``max_lag`` (days).
    """
    if not groups:
        return None
    diffs = [abs(g.mjd_mean - mjd) for g in groups]
    idx = int(np.argmin(diffs))
    return groups[idx] if diffs[idx] <= max_lag else None


def pair_noise_mask(
    cube: np.ndarray,
    dit: list[float],
    mjd: list[float],
    threshold: float,
    n_channels: int = 16,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Flag pixels with excess temporal noise from pairs of same-DIT dark frames.

    Frames with identical DIT are paired in time order; per pixel the noise is
    estimated as 1.4826 * median(|a - b|) / sqrt(2) over all pairs (robust against
    cosmic rays). Pixels whose noise exceeds ``threshold`` times the median noise of
    their readout channel (``n_channels`` equal-width channels along x) are flagged.

    Returns
    -------
    tuple
        Boolean mask, per-pixel noise image, and the number of pairs used.
    """
    dit = np.round(np.asarray(dit, dtype=float), 3)
    mjd = np.asarray(mjd, dtype=float)

    # Build same-DIT pairs (consecutive in time)
    pairs = []
    for d in np.unique(dit):
        idx = np.flatnonzero(dit == d)
        idx = idx[np.argsort(mjd[idx])]
        pairs.extend(zip(idx[0::2], idx[1::2]))
    if len(pairs) < 3:
        return np.zeros(cube.shape[1:], dtype=bool), None, len(pairs)

    # Robust temporal noise from pair differences
    diffs = np.stack([cube[a] - cube[b] for a, b in pairs]) / np.sqrt(2)
    noise = 1.4826 * np.nanmedian(np.abs(diffs), axis=0)

    # Compare to per-channel median noise
    mask = np.zeros(noise.shape, dtype=bool)
    channel_width = noise.shape[1] // n_channels
    for ch in range(n_channels):
        x0, x1 = ch * channel_width, (ch + 1) * channel_width
        ch_med = np.nanmedian(noise[:, x0:x1])
        mask[:, x0:x1] = noise[:, x0:x1] > threshold * ch_med

    return mask, noise, len(pairs)


class FlatImages(FitsImages):
    def __init__(self, setup, file_paths=None):
        super(FlatImages, self).__init__(setup=setup, file_paths=file_paths)


class FlatTwilight(FlatImages):
    def __init__(self, setup, file_paths=None):
        super(FlatTwilight, self).__init__(setup=setup, file_paths=file_paths)

    def build_master_twilight_flat(self):
        """
        Builds a masterflat from the given flat fields. Also calculates a global gain
        harmonization which is applied to all detectors. Different filters (as reported
        in the fits header) will be split into different masterflats. In addition, if
        masterweights should be created, this method will also create them after
        building all masterflats.

        """

        # Processing info
        print_header(header="MASTER-FLAT", right=None, silent=self.setup.silent)

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(
            f"Building master twilight flats from {self.n_files} files:\n{self.basenames2log}"
        )
        tstart = time.time()

        # Split based on lag and filter
        split = self.split_keywords(keywords=[self.setup.keywords.filter_name])
        split = flat_list([s.split_lag(max_lag=self.setup.flat_max_lag) for s in split])
        log.info(f"Number of flat groups: {len(split)}")

        # Now loop through separated files and build the Masterdarks
        for files, fidx in zip(split, range(1, len(split) + 1)):
            # Check flat sequence (at least three files, same nHDU, same NDIT,
            # and same filter)
            files.check_compatibility(
                n_files_min=self.setup.flat_n_min,
                n_hdu_max=1,
                n_ndit_max=1,
                n_filter_max=1,
            )

            # Create Master name
            outpath = (
                f"{files.setup.folders['master_common']}"
                f"MASTER-TWILIGHT-FLAT.MJD_"
                f"{files.mjd_mean:0.4f}.FIL_{files.passband[0]}.fits"
            )
            log.info(
                f"Processing flat group {fidx}/{len(split)} "
                f"({len(files)} files, filter: {files.passband[0]}): {outpath}"
            )

            # Check if the file is already there and skip if it is
            if (
                check_file_exists(file_path=outpath, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                log.info("File already exists, skipping")
                continue

            # Fetch the Masterfiles
            master_bpms = files.get_master_bpm()
            log.info(f"Master BPM:\n{master_bpms.basenames2log}")
            master_darks = files.get_master_dark()
            log.info(f"Master dark:\n{master_darks.basenames2log}")
            master_linearity = files.get_master_linearity()
            log.info(f"Master linearity:\n{master_linearity.basenames2log}")

            for master in [master_bpms, master_darks, master_linearity]:
                if len(master) != len(files):
                    raise ValueError("Fetched Master sequences do not match")

            # initialize empty lists and data structures
            master_flat, flux = ImageCube(setup=self.setup, cube=None), []

            # Start looping over detectors
            data_headers = []
            for d in files.iter_data_hdu[0]:
                # Print processing info
                message_calibration(
                    n_current=fidx,
                    n_total=len(split),
                    name=outpath,
                    d_current=d,
                    d_total=max(files.iter_data_hdu[0]),
                    silent=self.setup.silent,
                )

                # Get data
                cube = files.hdu2cube(hdu_index=d, dtype=np.float32)

                # Get master calibration
                bpm = master_bpms.hdu2cube(hdu_index=d, dtype=np.uint8)
                dark = master_darks.hdu2cube(hdu_index=d, dtype=np.float32)
                lcff = master_linearity.hdu2coeff(hdu_index=d)
                sat = self.setup.saturation_levels[d - 1]

                # Scale to NDIT=1: each DIT resets in DCR mode, so non-linearity is
                # per-DIT; match the NDIT=1 linearity calibration frames.
                cube.normalize(files.ndit)

                # Mask saturated pixels BEFORE linearization against the DIT-dependent
                # raw CDS saturation + turnover ceiling (matching sky.py). Discard
                # planes where >50% of valid (non-BPM) pixels are saturated, since CDS
                # saturation can also depress remaining pixels below the ceiling.
                for i, (dit, cff) in enumerate(zip(files.dit_norm, lcff)):
                    sat_lim = raw_saturation_limit(sat, dit, cff)
                    sat_mask = cube.cube[i] > sat_lim
                    valid = bpm.cube[i] == 0
                    sat_frac = float(sat_mask[valid].mean()) if np.any(valid) else 1.0
                    if sat_frac > 0.5:
                        cube.cube[i] = np.nan
                        log.warning(
                            f"Detector {d}: discarded saturated twilight plane {i + 1} "
                            f"({100 * sat_frac:.1f}% valid pixels > {sat_lim:.0f} ADU)"
                        )
                    else:
                        cube.cube[i][sat_mask] = np.nan

                # Linearize with DIT, not DIT×NDIT: after NDIT normalisation the
                # signal is one DIT integration; kk = 1.0011/DIT only holds per-DIT.
                cube.linearize(coeff=lcff, texptime=files.dit_norm)

                # Subtract master dark
                cube -= dark

                # Apply BPM mask (saturation was already masked pre-linearization)
                cube.apply_masks(bpm=bpm)

                # Determine flux for each plane of the cube
                flux_measured = cube.background_planes()[0]
                flux.append(flux_measured.copy())

                # Discard planes with non-finite or below-threshold flux (NaN in the
                # cube and in the flux used for exposure scaling and global coeffs)
                low_flux = ~np.isfinite(flux_measured) | (
                    flux_measured < self.setup.flat_min_flux
                )
                if np.any(low_flux):
                    cube.cube[low_flux] = np.nan
                    flux[-1][low_flux] = np.nan
                    # Discarding input planes changes the master: surface it.
                    log.warning(
                        f"Detector {d}: discarded {int(low_flux.sum())} planes "
                        f"with flux < {self.setup.flat_min_flux} ADU or saturated"
                    )

                n_usable = int(np.isfinite(flux[-1]).sum())
                if n_usable < self.setup.flat_n_min:
                    raise PipelineValueError(
                        f"Detector {d}: only {n_usable} usable twilight planes "
                        f"remain after saturation/flux rejection "
                        f"(flat_n_min={self.setup.flat_n_min})"
                    )

                # Scale the cube with the fluxes
                cube.scale_planes(scales=1 / flux[-1])

                # After flux scaling we can also safely apply the remaining masks
                cube.apply_masks(
                    mask_min=self.setup.flat_mask_min,
                    mask_max=self.setup.flat_mask_max,
                    mask_below=self.setup.flat_rel_lo,
                    mask_above=self.setup.flat_rel_hi,
                    sigma_level=self.setup.flat_sigma_level,
                    sigma_iter=self.setup.flat_sigma_iter,
                )

                # One scalar weight per plane; non-finite pixels are excluded by
                # np.ma inside flatten, so a zeroed full-size cube is equivalent.
                if self.setup.flat_metric == "weighted":
                    metric = "weighted"
                    weights = np.nan_to_num(flux[-1])
                else:
                    metric = string2func(self.setup.flat_metric)
                    weights = None

                # Flatten data
                flat = cube.flatten(metric=metric, axis=0, weights=weights, dtype=None)
                if not np.any(np.isfinite(flat)):
                    raise PipelineValueError(
                        f"Detector {d}: flattened twilight flat has no finite pixels "
                        f"({n_usable} usable input planes)"
                    )

                # Create header with flux measurements
                cards_flux = []
                for cidx in range(len(flux[-1])):
                    flux_card = (
                        np.round(flux_measured[cidx], 3)
                        if np.isfinite(flux_measured[cidx])
                        else 0.0
                    )
                    cards_flux.append(
                        make_cards(
                            keywords=[
                                f"HIERARCH PYPE FLAT FLUX {cidx}",
                                f"HIERARCH PYPE FLAT MJD {cidx}",
                            ],
                            values=[
                                flux_card,
                                np.round(files.mjd[cidx], 5),
                            ],
                            comments=["Measured flux (ADU)", "MJD of measured flux"],
                        )
                    )
                data_headers.append(fits.Header(cards=flat_list(cards_flux)))

                # Flatten cube
                master_flat.extend(data=flat.astype(np.float32))

            # Convert to array
            flux = np.array(flux)

            # Exposure scale: median of the detector levels (robust to one bad
            # detector; discarded planes are NaN and drop out)
            scale_exposure = np.nanmedian(flux, axis=0)

            # Norm fluxes
            flux_normed = flux / scale_exposure

            # Now we can determine the flat field error
            flat_error = np.nanstd(flux_normed, axis=1)

            # And the global flat field coefficients
            coeff_global = np.nanmean(flux_normed, axis=1)
            if not np.all(np.isfinite(coeff_global)):
                raise PipelineValueError(
                    f"Non-finite master flat coefficients: {coeff_global}"
                )

            # Apply the global coefficients to the normed master flat
            master_flat.scale_planes(scales=coeff_global)

            # Make primary header
            prime_header = fits.Header()
            add_float_to_header(
                header=prime_header,
                key=self.setup.keywords.dit,
                value=files.dit[0],
                decimals=2,
            )
            add_int_to_header(
                header=prime_header, key=self.setup.keywords.ndit, value=files.ndit[0]
            )
            prime_header[self.setup.keywords.filter_name] = files.passband[0]
            add_float_to_header(
                header=prime_header,
                key=self.setup.keywords.date_mjd,
                value=files.mjd_mean,
                decimals=6,
            )
            prime_header[self.setup.keywords.date_ut] = files.time_obs_mean.fits
            prime_header[self.setup.keywords.object] = "MASTER-TWILIGHT-FLAT"
            add_int_to_header(
                header=prime_header, key="HIERARCH PYPE N_FILES", value=len(files)
            )

            # Add global scale factors and flat field error to data headers
            for dh, gs, fe in zip(data_headers, coeff_global, flat_error):
                add_float_to_header(
                    header=dh, key="HIERARCH PYPE FLAT SCALE", value=gs, decimals=4
                )
                add_float_to_header(
                    header=dh, key="HIERARCH PYPE FLAT ERROR", value=fe, decimals=4
                )

            # Write to disk
            master_flat.write_mef(
                path=outpath, prime_header=prime_header, data_headers=data_headers
            )
            log.info(f"Written: {outpath}")

            # QC plot
            if self.setup.qc_plots:
                mflat = MasterFlat(setup=self.setup, file_paths=outpath)
                mflat.qc_plot_flat(paths=None, axis_size=5)

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )

    # =========================================================================== #
    # Master Weight
    # =========================================================================== #
    def build_master_weight_global(self):
        """
        Creates master weights from master flats. The difference between them is that
        NaNs are replaced with 0s and there is an additional option to mask relative
        and absolute values.

        """

        # Processing info
        print_header(
            header="MASTER-WEIGHT-GLOBAL", right=None, silent=self.setup.silent
        )

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(
            f"Building master weight maps from {self.n_files} files:\n{self.basenames2log}"
        )
        tstart = time.time()

        # Get unique Master flats
        master_flats = self.get_unique_master_twilight_flats()
        log.info(f"Master flats:\n{master_flats.basenames2log}")

        # Generate outpaths
        outpaths = [
            x.replace("MASTER-TWILIGHT-FLAT", "MASTER-WEIGHT-GLOBAL")
            for x in master_flats.paths_full
        ]

        # Loop over files and apply calibration
        for idx in range(len(master_flats)):
            log.info(f"Processing {idx + 1}/{len(master_flats)}: {outpaths[idx]}")

            # Check if the file is already there and skip if it is
            if (
                check_file_exists(file_path=outpaths[idx], silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                log.info("File already exists, skipping")
                continue

            # Print processing info
            if not self.setup.silent:
                message_calibration(
                    n_current=idx + 1,
                    n_total=len(master_flats),
                    name=outpaths[idx],
                    d_current=None,
                    d_total=None,
                )

            # Read file into cube
            cube = master_flats.file2cube(file_index=idx, hdu_index=None, dtype=None)

            # Apply absolute masks
            cube.apply_masks(
                mask_below=self.setup.weight_mask_abs_min,
                mask_above=self.setup.weight_mask_abs_max,
            )

            # Get median for each plane
            median = cube.median(axis=(1, 2))[:, np.newaxis, np.newaxis]

            # Norm each plane by its median
            cube /= median

            # Mask relative values
            cube.apply_masks(
                mask_below=self.setup.weight_mask_rel_min,
                mask_above=self.setup.weight_mask_rel_max,
            )

            # Scale back to original
            cube *= median

            # Interpolate NaNs if set (cosmetic function can't be used since this would
            # also apply e.g. de-striping)
            if self.setup.interpolate_nan:
                cube.interpolate_nan()

            # Replace remaining NaNs with 0 weight
            cube.replace_nan(value=0)

            # Modify type in primary header
            prime_header = master_flats.headers_primary[idx].copy()
            prime_header[self.setup.keywords.object] = "MASTER-WEIGHT-GLOBAL"

            # Write to file
            cube.write_mef(
                path=outpaths[idx],
                prime_header=prime_header,
                data_headers=master_flats.headers_data[idx],
            )
            log.info(f"Written: {outpaths[idx]}")

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )


def robust_level(data: np.ndarray, sigma: float = 5.0, maxiters: int = 5) -> float:
    """
    Sigma-clipped median of the finite values in ``data`` (MAD-based clipping).
    Unlike a sky-mode estimator (mmm) this is stable for the broad, skewed pixel
    distributions of lamp flats. Returns NaN if there are no finite values.
    """
    d = np.asarray(data, dtype=np.float64).ravel()
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan
    med = np.median(d)
    for _ in range(maxiters):
        std = 1.4826 * np.median(np.abs(d - med))
        if std <= 0:
            break
        keep = np.abs(d - med) <= sigma * std
        if keep.all():
            break
        d = d[keep]
        med = np.median(d)
    return float(med)


def linearity_fit_points(
    texptime: np.ndarray,
    flux: np.ndarray,
    satlevel: float,
    fraction: float,
    min_distinct: int = 4,
    reset_read_overhead: float = 1.0011,
) -> tuple[np.ndarray, bool]:
    """
    Boolean mask of ramp points used for the per-channel linearity fit: finite
    flux strictly below ``fraction`` x CDS saturation level
    ``satlevel * texptime / (texptime + reset_read_overhead)``. If that leaves
    fewer than ``min_distinct`` distinct exposure times, fall back to the plain
    CDS saturation cut (flux <= CDS saturation). Returns the mask and a flag
    that is True on fallback.
    """
    texptime = np.asarray(texptime, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    cds_sat = satlevel * texptime / (texptime + reset_read_overhead)
    finite = np.isfinite(flux)
    mask = finite & (flux < fraction * cds_sat)
    if np.unique(texptime[mask]).size < min_distinct:
        return finite & (flux <= cds_sat), True
    return mask, False


class FlatLampLin(FlatImages):
    def __init__(self, setup, file_paths=None):
        super(FlatLampLin, self).__init__(setup=setup, file_paths=file_paths)

    # =========================================================================== #
    # Master Linearity
    # =========================================================================== #
    def build_master_linearity(self, darks):
        # Processing info
        print_header(header="MASTER-LINEARITY", silent=self.setup.silent)

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(
            f"Building master linearity from {self.n_files} files:\n{self.basenames2log}"
        )
        tstart = time.time()

        if darks is None or len(darks) == 0:
            raise PipelineFileNotFoundError(
                "No linearity dark frames available to pair with linearity flats"
            )

        # Split based on lag and filter
        split_flat = self.split_lag(max_lag=self.setup.linearity_max_lag)
        split_dark = darks.split_lag(max_lag=self.setup.linearity_max_lag)
        log.info(f"Number of linearity groups: {len(split_flat)}")

        # Match each linearity flat group 1-to-1 with its closest dark group in time
        matched_pairs = []
        used_dark_ids = set()
        max_lag_days = self.setup.linearity_max_lag / 24
        for fidx, sflats in enumerate(split_flat):
            sdarks = closest_group(split_dark, sflats.mjd_mean, max_lag=max_lag_days)
            if sdarks is None:
                raise ValueError(
                    f"No matching linearity dark group within "
                    f"{self.setup.linearity_max_lag} h for flat group {fidx + 1} "
                    f"(MJD {sflats.mjd_mean:.4f})"
                )
            if id(sdarks) in used_dark_ids:
                raise ValueError(
                    f"Ambiguous linearity pairing: dark group at MJD "
                    f"{sdarks.mjd_mean:.4f} matched more than one flat group"
                )
            used_dark_ids.add(id(sdarks))
            matched_pairs.append((sflats, sdarks, fidx))

        for sflats, sdarks, fidx in matched_pairs:
            # Check exposure sequence
            if (sflats.dit != sdarks.dit) | (sflats.ndit != sdarks.ndit):
                raise ValueError("Linearity flat/dark sequence is broken")

            # Check sequence suitability for linearity (same nHDU, at least five
            # different exposure times and same NDIT)
            sflats.check_compatibility(n_hdu_max=1, n_dit_min=5, n_ndit_max=1)

            # The fit model assumes single reads (NDIT = 1), as in ESO's recipe
            if set(sflats.ndit) != {1}:
                raise ValueError("Linearity sequence must have NDIT = 1")

            # Create Master name
            outpath = (
                f"{sflats.setup.folders['master_common']}"
                f"MASTER-LINEARITY.MJD_{sflats.mjd_mean:0.4f}.fits.tab"
            )
            log.info(
                f"Processing linearity group {fidx + 1}/{len(split_flat)}: {outpath}"
            )

            # Check if the file is already there and skip if it is
            if (
                check_file_exists(file_path=outpath, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                log.info("File already exists, skipping")
                continue

            # Find BPMs
            master_bpm = sflats.get_master_bpm()
            log.info(f"Master BPM:\n{master_bpm.basenames2log}")

            # Initialize empty list for table HDUs
            table_hdus = []

            # Start detector loop
            for idx_hdu in sflats.iter_data_hdu[0]:
                # Print processing info
                message_calibration(
                    n_current=fidx + 1,
                    n_total=len(split_flat),
                    name=outpath,
                    d_current=idx_hdu,
                    d_total=max(sflats.iter_data_hdu[0]),
                    silent=self.setup.silent,
                )

                # Read data
                cube_flat = sflats.hdu2cube(hdu_index=idx_hdu)
                cube_dark = sdarks.hdu2cube(hdu_index=idx_hdu)
                cube_bpm = master_bpm.hdu2cube(hdu_index=idx_hdu)

                # Subtract dark from flat
                cube_flat -= cube_dark

                # Mask bad pixels
                cube_flat.apply_masks(bpm=cube_bpm)

                # Determine detector-level flux (kept for QC table columns); same
                # robust estimator as the per-channel fluxes below
                flux = np.array([robust_level(plane) for plane in cube_flat.cube])

                # Grab saturation level and exposure times
                satlevel = self.setup.saturation_levels[idx_hdu - 1]
                texptime = np.array(sflats.texptime)

                # Find values above CDS saturation limit (detector-level)
                cds_sat = satlevel * texptime / (texptime + 1.0011)
                saturated = flux > cds_sat

                # Number of readout channels and channel width
                n_channels = 16
                channel_width = cube_flat.cube.shape[2] // n_channels

                # Per-channel fitting
                cards_coeff, cards_poly = [], []
                channel_nl10000 = []
                ref_adu = self.setup.linearity_reference_adu
                ch_npts, ch_at_bound = [], []

                for ch in range(n_channels):
                    x0, x1 = ch * channel_width, (ch + 1) * channel_width

                    # Measure per-channel flux for each plane (sigma-clipped
                    # median; the mmm sky mode is erratic on lamp flats)
                    ch_flux = np.array(
                        [robust_level(plane[:, x0:x1]) for plane in cube_flat.cube]
                    )

                    # Select fit points below a fraction of the saturation level
                    ch_use, fell_back = linearity_fit_points(
                        texptime,
                        ch_flux,
                        satlevel,
                        self.setup.linearity_fit_fraction,
                    )
                    if fell_back:
                        log.warning(
                            f"Detector {idx_hdu} channel {ch}: fewer than 4 "
                            f"exposure times below the fit cap; using saturation "
                            f"cut only"
                        )
                    ch_flux_clean = ch_flux[ch_use]
                    ch_texptime_clean = texptime[ch_use]
                    n_distinct = int(np.unique(ch_texptime_clean).size)
                    if n_distinct < 3:
                        raise PipelineValueError(
                            f"Detector {idx_hdu} channel {ch}: only {n_distinct} "
                            f"distinct exposure times below CDS saturation "
                            f"(at least 3 required for linearity fit)"
                        )
                    ch_npts.append(int(ch_use.sum()))

                    # Fit per-channel linearity
                    ch_coeff, _ = curve_fit(  # noqa
                        linearity_fitfunc,
                        ch_texptime_clean,
                        ch_flux_clean,
                        p0=[1, -1, -0.001],
                        bounds=([1, -np.inf, -np.inf], [np.inf, 0, np.inf]),
                    )

                    # One generous outlier pass (e.g. a lamp flicker frame): drop
                    # points beyond 5 sigma (MAD) of the residuals and refit
                    res = ch_flux_clean - linearity_fitfunc(
                        ch_texptime_clean, *ch_coeff
                    )
                    mad = 1.4826 * np.median(np.abs(res - np.median(res)))
                    good = np.abs(res - np.median(res)) <= 5 * mad
                    if (
                        mad > 0
                        and 4 <= good.sum() < len(good)
                        and np.unique(ch_texptime_clean[good]).size >= 3
                    ):
                        ch_texptime_clean = ch_texptime_clean[good]
                        ch_flux_clean = ch_flux_clean[good]
                        ch_npts[-1] = int(good.sum())
                        ch_coeff, _ = curve_fit(  # noqa
                            linearity_fitfunc,
                            ch_texptime_clean,
                            ch_flux_clean,
                            p0=[1, -1, -0.001],
                            bounds=([1, -np.inf, -np.inf], [np.inf, 0, np.inf]),
                        )

                    # Record coefficients pinned at a bound (b1 >= 1, b2 <= 0)
                    if (
                        ch_coeff[0] <= 1 + 1e-6
                        or ch_coeff[1] / ch_coeff[0] ** 2 >= -1e-12
                    ):
                        ch_at_bound.append(ch)

                    # Compute normalized final coefficients
                    ch_coeff_norm = [
                        ch_coeff[i] / ch_coeff[0] ** (i + 1)
                        for i in range(len(ch_coeff))
                    ]

                    # Add 0 order term
                    ch_coeff = np.insert(ch_coeff, 0, 0)
                    ch_coeff_norm = np.insert(ch_coeff_norm, 0, 0)

                    # Per-channel NL at reference ADU
                    if ch_flux.min() <= ref_adu <= ch_flux.max():
                        ch_flux_lin = np.array(
                            [
                                linearize_data(
                                    data=f,
                                    coeff=ch_coeff_norm,
                                    texptime=t,
                                    reset_read_overhead=1.0011,
                                )
                                for f, t in zip(ch_flux, texptime)
                            ]
                        )
                        ch_nl = float(
                            (interp1d(ch_flux, ch_flux_lin)(ref_adu) / ref_adu - 1)
                            * 100
                        )
                    else:
                        ch_nl = np.nan
                    channel_nl10000.append(ch_nl)

                    # Write per-channel coefficient cards
                    for cidx in range(len(ch_coeff_norm)):
                        cards_coeff.append(
                            fits.Card(
                                keyword=f"HIERARCH PYPE COEFF LINEAR {ch} {cidx}",
                                value=ch_coeff_norm[cidx],
                                comment=f"Lin coeff ch{ch} order{cidx}",
                            )
                        )
                        cards_poly.append(
                            fits.Card(
                                keyword=f"HIERARCH PYPE COEFF POLY {ch} {cidx}",
                                value=ch_coeff[cidx],
                                comment=f"Poly coeff ch{ch} order{cidx}",
                            )
                        )

                # Log fit cap and per-channel point counts
                log.info(
                    f"Detector {idx_hdu}: linearity fit cap "
                    f"{self.setup.linearity_fit_fraction * satlevel:.0f} ADU, "
                    f"points per channel: " + " ".join(str(n) for n in ch_npts)
                )
                if ch_at_bound:
                    log.warning(
                        f"Detector {idx_hdu}: linearity coefficient at fit bound "
                        f"(b1=1 or b2=0) in channel(s) {ch_at_bound}"
                    )

                # Detector-level NL10000 as mean across channels (for QC)
                if np.any(np.isfinite(channel_nl10000)):
                    nl10000 = float(np.nanmean(channel_nl10000))
                    log.info(
                        f"Detector {idx_hdu}: mean NL at {ref_adu} ADU = {nl10000:.3f}% "
                        f"(range {np.nanmin(channel_nl10000):.3f}% to "
                        f"{np.nanmax(channel_nl10000):.3f}%)"
                    )
                else:
                    nl10000 = np.nan
                    log.warning(
                        f"Detector {idx_hdu}: linearity ramp did not reach reference "
                        f"ADU ({ref_adu}); QC NL10000 left undefined"
                    )

                # Linearize detector-level flux for QC table columns using
                # mean coefficients across all channels
                n_orders = 4
                det_coeff_norm = [
                    float(
                        np.mean(
                            [
                                cards_coeff[ch * n_orders + cidx].value
                                for ch in range(n_channels)
                            ]
                        )
                    )
                    for cidx in range(n_orders)
                ]
                flux_lin = []
                for f, t in zip(flux, texptime):
                    flux_lin.append(
                        linearize_data(
                            data=f,
                            coeff=det_coeff_norm,
                            texptime=t,
                            reset_read_overhead=1.0011,
                        )
                    )
                flux_lin = np.asarray(flux_lin)

                # Create header with mode flag and per-channel coefficients
                hdr = fits.Header(
                    cards=[
                        fits.Card(
                            keyword="HIERARCH PYPE LINEARITY MODE",
                            value="channel",
                            comment="Per-channel linearity coefficients",
                        )
                    ]
                    + cards_coeff
                    + cards_poly
                )

                # Add QC values
                add_float_to_header(
                    header=hdr,
                    key="HIERARCH PYPE QC SATURATION",
                    value=satlevel,
                    decimals=1,
                    comment="Saturation limit (ADU)",
                )
                if np.isfinite(nl10000):
                    add_float_to_header(
                        header=hdr,
                        key="HIERARCH PYPE QC NL10000",
                        value=nl10000,
                        decimals=3,
                        comment="Mean non-linearity at ref ADU (%)",
                    )
                else:
                    hdr.append(
                        fits.Card(
                            keyword="HIERARCH PYPE QC NL10000",
                            value=None,
                            comment="Mean non-linearity at ref ADU (%)",
                        )
                    )

                # Add data to HDU
                cdit = fits.Column(name="texp", format="D", array=texptime)
                cflux = fits.Column(name="flux", format="D", array=flux)
                cflux_lin = fits.Column(name="flux_lin", format="D", array=flux_lin)
                cmask = fits.Column(name="saturated", format="L", array=saturated)
                table_hdus.append(
                    fits.TableHDU.from_columns(
                        columns=[cdit, cflux, cflux_lin, cmask], header=hdr
                    )
                )

            # Make cards for primary headers
            prime_cards = make_cards(
                keywords=[
                    self.setup.keywords.date_mjd,
                    self.setup.keywords.date_ut,
                    self.setup.keywords.object,
                    "HIERARCH PYPE N_FILES",
                ],
                values=[
                    sflats.mjd_mean,
                    sflats.time_obs_mean.fits,
                    "MASTER-LINEARITY",
                    len(sflats),
                ],
            )
            prime_header = fits.Header(cards=prime_cards)

            # Save table
            thdulist = fits.HDUList([fits.PrimaryHDU(header=prime_header)] + table_hdus)
            thdulist.writeto(fileobj=outpath, overwrite=self.setup.overwrite)
            log.info(f"Written: {outpath}")

            # Make QC plots if set
            if self.setup.qc_plots:
                from vircampype.fits.tables.linearity import MasterLinearity

                ml = MasterLinearity(setup=self.setup, file_paths=outpath)
                ml.qc_plot_linearity_detector(paths=None, axis_size=5)
                ml.qc_plot_linearity_fit(paths=None, axis_size=5)
                ml.qc_plot_linearity_delta(paths=None, axis_size=5)

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )


class FlatLampCheck(FlatImages):
    def __init__(self, setup, file_paths=None):
        super(FlatLampCheck, self).__init__(setup=setup, file_paths=file_paths)

    # =========================================================================== #
    # Master Bad Pixel Mask
    # =========================================================================== #
    def build_master_bpm(self, darks, darks_noise=None):
        """
        Builds a bad pixel mask from lamp check flats (temporal flicker) and,
        optionally, from same-DIT dark pairs (excess noise; ``darks_noise``).
        """

        # Processing info
        print_header(header="MASTER-BPM", silent=self.setup.silent)

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(
            f"Building master BPMs from {self.n_files} files:\n{self.basenames2log}"
        )
        tstart = time.time()

        # Split files based on maximum time lag is set
        split = self.split_lag(max_lag=self.setup.bpm_max_lag)
        log.info(f"Number of BPM groups: {len(split)}")

        # Dark pairs (DARK,LINEARITY) for the noise criterion
        split_noise = []
        if self.setup.bpm_noise_mask:
            if darks_noise is None:
                log.warning("No DARK,LINEARITY frames; skipping BPM noise criterion")
            else:
                split_noise = darks_noise.split_lag(
                    max_lag=self.setup.linearity_max_lag
                )

        # Now loop through separated files and build Masterbpm
        for files, idx_print in zip(split, range(1, len(split) + 1)):
            # Check sequence compatibility
            files.check_compatibility(
                n_hdu_max=1, n_dit_max=1, n_ndit_max=1, n_files_min=self.setup.bpm_n_min
            )

            # Create Master name
            outpath = (
                f"{files.setup.folders['master_common']}"
                f"MASTER-BPM.NDIT_{files.ndit[0]}.MJD_{files.mjd_mean:0.4f}.fits"
            )
            log.info(f"Processing BPM group {idx_print}/{len(split)}: {outpath}")

            # Check if the file is already there and skip if it is
            if (
                check_file_exists(file_path=outpath, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                log.info("File already exists, skipping")
                continue

            # Find corresponding dark file
            master_dark = files.match_mjd(match_to=darks, max_lag=1)
            log.info(f"Matched dark: {master_dark.basenames2log}")

            # Find dark pairs of the same calibration block
            noise_darks = closest_group(
                split_noise, files.mjd_mean, max_lag=self.setup.linearity_max_lag / 24
            )
            if noise_darks is not None:
                log.info(f"Noise darks:\n{noise_darks.basenames2log}")
            elif split_noise:
                log.warning("No noise darks matched to BPM group; skipping noise mask")

            # Instantiate output
            master_bpm = ImageCube(setup=self.setup)

            # Start looping over detectors
            data_headers = []
            for d in files.iter_data_hdu[0]:
                # Print processing info
                if not self.setup.silent:
                    message_calibration(
                        n_current=idx_print,
                        n_total=len(split),
                        name=outpath,
                        d_current=d,
                        d_total=len(files.iter_data_hdu[0]),
                    )

                # Get data
                cube = files.hdu2cube(hdu_index=d, dtype=np.float32)

                # Read dark
                dark = master_dark.hdu2cube(hdu_index=d)

                # Subtract dark from cube
                cube -= dark

                # Collapse cube with median
                mflat = cube.flatten(metric=np.nanmedian, axis=0)

                # Replace values close to 0 with NaN
                mflat[np.abs(mflat) < 0.001] = np.nan

                # Normalize cube with flattened data
                cube.cube = cube.cube / mflat

                # Mask low and high relative values
                cube.apply_masks(
                    mask_below=1 - self.setup.bpm_rel_threshold,
                    mask_above=1 + self.setup.bpm_rel_threshold,
                )

                # Count bad pixels per stack, normalized to the number of input images
                nbad_pix = np.sum(~np.isfinite(cube.cube), axis=0) / files.n_files

                # Flag pixels above the bad-fraction threshold
                bpm = nbad_pix >= self.setup.bpm_frac

                # Flag pixels with excess temporal noise in dark pairs
                nbad_noise = 0
                if noise_darks is not None:
                    mask_noise, _, npairs = pair_noise_mask(
                        cube=noise_darks.hdu2cube(hdu_index=d, dtype=np.float32).cube,
                        dit=noise_darks.dit,
                        mjd=noise_darks.mjd,
                        threshold=self.setup.bpm_noise_threshold,
                    )
                    if npairs < 3:
                        log.warning(
                            f"Detector {d}: only {npairs} same-DIT dark pairs; "
                            f"skipping noise criterion"
                        )
                    else:
                        log.info(
                            f"Detector {d}: {int(np.sum(mask_noise))} noisy pixels "
                            f"from {npairs} dark pairs "
                            f"({int(np.sum(mask_noise & ~bpm))} new)"
                        )
                    nbad_noise = int(np.sum(mask_noise))
                    bpm |= mask_noise
                bpm = bpm.astype(np.uint8)

                # Make header cards
                cards = make_cards(
                    keywords=[
                        "HIERARCH PYPE NBADPIX",
                        "HIERARCH PYPE BADFRAC",
                        "HIERARCH PYPE NBADPIX NOISE",
                    ],
                    values=[
                        int(np.sum(bpm)),
                        np.round(np.sum(bpm) / bpm.size, decimals=5),
                        nbad_noise,
                    ],
                    comments=[
                        "Number of bad pixels",
                        "Fraction of bad pixels",
                        "Number of pixels flagged by noise",
                    ],
                )
                data_headers.append(fits.Header(cards=cards))

                # Append HDU
                master_bpm.extend(data=bpm)

            # Make cards for primary headers
            prime_cards = make_cards(
                keywords=[
                    self.setup.keywords.dit,
                    self.setup.keywords.ndit,
                    self.setup.keywords.date_mjd,
                    self.setup.keywords.date_ut,
                    self.setup.keywords.object,
                    "HIERARCH PYPE N_FILES",
                ],
                values=[
                    files.dit[0],
                    files.ndit[0],
                    files.mjd_mean,
                    files.time_obs_mean.fits,
                    "MASTER-BPM",
                    len(files),
                ],
            )
            prime_header = fits.Header(cards=prime_cards)

            # Write to disk
            master_bpm.write_mef(
                path=outpath, prime_header=prime_header, data_headers=data_headers
            )
            log.info(f"Written: {outpath}")

            # QC plot
            if self.setup.qc_plots:
                mbpm = MasterBadPixelMask(setup=self.setup, file_paths=outpath)
                mbpm.qc_plot_bpm(paths=None, axis_size=5)

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )


class FlatLampGain(FlatImages):
    def __init__(self, setup, file_paths=None):
        super(FlatLampGain, self).__init__(setup=setup, file_paths=file_paths)

    def build_master_gain(self, darks):
        """
        Preliminary (not universal) routine to calculate gain and Flat tables. For the
        moment only works with VIRCAM and maybe not even under all circumstance. The
        gain and read noise are calculated using Janesick's method.

        See e.g. Hand book of CCD astronomy.

        Parameters
        ----------
        darks : DarkImages
            Corresponding dark images for the method.


        """

        # Processing info
        print_header(header="MASTER-GAIN", right=None, silent=self.setup.silent)

        # Fetch log
        log = logging.getLogger(__name__)
        log.info(
            f"Building master gain table from {self.n_files} files:\n{self.basenames2log}"
        )
        tstart = time.time()

        if darks is None or len(darks) == 0:
            raise PipelineFileNotFoundError(
                "No gain dark frames available to pair with gain flats"
            )

        # Split based on lag
        split_flats = self.split_lag(max_lag=self.setup.gain_max_lag, sort_mjd=True)
        split_darks = darks.split_lag(max_lag=self.setup.gain_max_lag, sort_mjd=True)
        log.info(f"Number of gain groups: {len(split_flats)}")

        if len(split_flats) != len(split_darks):
            raise ValueError("Provided darks do not match to input flats!")

        # Now loop through separated files and build the Gain Table
        for idx in range(len(split_flats)):
            # Grab files
            flats, darks = split_flats[idx], split_darks[idx]

            # Check sequence suitability for Dark (same number of HDUs and NDIT)
            flats.check_compatibility(n_hdu_max=1, n_ndit_max=1, n_filter_max=1)
            if len(flats) < 2 or len(flats) != len(darks):
                raise ValueError("Gain sequence not compatible!")

            # DITs and NDITs must match
            if (
                np.sum(np.abs(np.array(flats.dit) - np.array(darks.dit)) < 0.001)
            ) != len(flats) or flats.ndit != darks.ndit:
                raise ValueError("Gain sequence not compatible!")

            # Create master name
            outpath = (
                f"{flats.setup.folders['master_common']}"
                f"MASTER-GAIN.MJD_{flats.mjd_mean:0.4f}.fits.tab"
            )
            log.info(f"Processing gain group {idx + 1}/{len(split_flats)}: {outpath}")

            # Check if the file is already there and skip if it is
            if (
                check_file_exists(file_path=outpath, silent=self.setup.silent)
                and not self.setup.overwrite
            ):
                log.info("File already exists, skipping")
                continue

            # Print processing info
            if not self.setup.silent:
                message_calibration(
                    n_current=idx + 1,
                    n_total=len(split_flats),
                    name=outpath,
                    d_current=None,
                    d_total=None,
                )

            # Get BPM
            mbpms = flats.get_master_bpm()
            log.info(f"Master BPM:\n{mbpms.basenames2log}")

            # Read data
            f0 = flats.file2cube(file_index=0, dtype=np.float32)
            f1 = flats.file2cube(file_index=1, dtype=np.float32)
            d0 = darks.file2cube(file_index=0, dtype=np.float32)
            d1 = darks.file2cube(file_index=1, dtype=np.float32)
            m0 = mbpms.file2cube(file_index=0, dtype=np.uint8)
            m1 = mbpms.file2cube(file_index=1, dtype=np.uint8)

            # Mask bad pixels
            f0.apply_masks(bpm=m0), f1.apply_masks(bpm=m1)
            d0.apply_masks(bpm=m0), d1.apply_masks(bpm=m1)

            # Mask saturated pixels in flats (raw frames are NDIT-summed)
            ndit_flat = flats.ndit[0]
            for idx_hdu in range(len(self.setup.saturation_levels)):
                sat_thr = self.setup.saturation_levels[idx_hdu] * ndit_flat
                f0.cube[idx_hdu][f0.cube[idx_hdu] > sat_thr] = np.nan
                f1.cube[idx_hdu][f1.cube[idx_hdu] > sat_thr] = np.nan

            # Robust per-detector gain and read noise (median over readout channels)
            n_det = f0.cube.shape[0]
            gain, rdnoise = np.full(n_det, np.nan), np.full(n_det, np.nan)
            for i in range(n_det):
                gain[i], rdnoise[i], gch = robust_gain_rdnoise(
                    f0.cube[i],
                    f1.cube[i],
                    d0.cube[i],
                    d1.cube[i],
                    ndit=darks.ndit[0],
                )
                if not np.isfinite(gain[i]):
                    # Science-affecting fallback (gain becomes NaN): surface it.
                    log.warning(
                        f"MASTER-GAIN: detector {i + 1} has non-positive variance "
                        f"difference in all channels; gain set to NaN"
                    )
                    continue
                gmed = np.nanmedian(gch)
                scatter = np.nanmedian(np.abs(gch - gmed)) / gmed
                if scatter > 0.1:
                    log.warning(
                        f"MASTER-GAIN: detector {i + 1} channel gains scatter by "
                        f"{100 * scatter:.1f}% (MAD/median) > 10%"
                    )

            log.info(
                f"qc gain gain_mean_e_adu={np.nanmean(gain):.3f} "
                f"gain_min_e_adu={np.nanmin(gain):.3f} "
                f"gain_max_e_adu={np.nanmax(gain):.3f} "
                f"rdnoise_mean_e={np.nanmean(rdnoise):.3f} "
                f"rdnoise_min_e={np.nanmin(rdnoise):.3f} "
                f"rdnoise_max_e={np.nanmax(rdnoise):.3f}"
            )

            # Make header cards
            prime_cards = make_cards(
                keywords=[
                    self.setup.keywords.dit,
                    self.setup.keywords.ndit,
                    self.setup.keywords.date_mjd,
                    self.setup.keywords.date_ut,
                    self.setup.keywords.object,
                    "HIERARCH PYPE N_FILES",
                ],
                values=[
                    flats.dit[0],
                    flats.ndit[0],
                    flats.mjd_mean,
                    flats.time_obs_mean.fits,
                    "MASTER-GAIN",
                    len(flats),
                ],
            )
            prhdu = fits.PrimaryHDU(header=fits.Header(cards=prime_cards))

            # Create table HDU for output
            tbhdu = fits.TableHDU.from_columns(
                [
                    fits.Column(name="gain", format="D", array=gain),
                    fits.Column(name="rdnoise", format="D", array=rdnoise),
                ]
            )
            thdulist = fits.HDUList([prhdu, tbhdu])

            # Write
            thdulist.writeto(fileobj=outpath, overwrite=self.setup.overwrite)
            log.info(f"Written: {outpath}")

            # QC plot
            if self.setup.qc_plots:
                mgain = MasterGain(setup=self.setup, file_paths=outpath)
                mgain.qc_plot_gain(paths=None, axis_size=5)
                mgain.qc_plot_rdnoise(paths=None, axis_size=5)

        # Print time
        elapsed = time.time() - tstart
        print_message(
            message=f"\n-> Elapsed time: {elapsed:.2f}s",
            kind="okblue",
            end="\n",
            logger=log,
        )


class MasterFlat(MasterImages):
    def __init__(self, setup, file_paths=None):
        super(MasterFlat, self).__init__(setup=setup, file_paths=file_paths)

    # =========================================================================== #
    # Properties
    # =========================================================================== #
    _flux = None

    @property
    def flux(self):
        """
        Reads flux measurements of used flats into list.

        Returns
        -------
        List
            List of fluxes.

        """

        # Check if already determined
        if self._flux is not None:
            return self._flux

        self._flux = self._read_sequence_from_data_headers(
            keyword="HIERARCH PYPE FLAT FLUX"
        )
        return self._flux

    _flux_mjd = None

    @property
    def flux_mjd(self):
        """
        Reads MJDs of flux measurements of used flats into list.

        Returns
        -------
        List
            List of MJDs.

        """

        # Check if already determined
        if self._flux_mjd is not None:
            return self._flux_mjd

        self._flux_mjd = self._read_sequence_from_data_headers(
            keyword="HIERARCH PYPE FLAT MJD"
        )
        return self._flux_mjd

    @property
    def gainscale(self):
        """
        Read used gainscale from data headers.

        Returns
        -------
        List
            List of gainscales.

        """
        return self.read_from_data_headers(keywords=["HIERARCH PYPE FLAT SCALE"])[0]

    def paths_qc_plots(self, paths):
        """
        Generates paths for QC plots

        Parameters
        ----------
        paths : iterable
            Input paths to override internal paths

        Returns
        -------
        iterable
            List of paths.
        """

        if paths is None:
            return [f"{self.setup.folders['qc_flat']}{fp}.pdf" for fp in self.basenames]
        else:
            return paths

    def qc_plot_flat(self, paths=None, axis_size=4):
        """
        Creates the QC plot for the flat fields. Should only be used together with the
        above method.

        Parameters
        ----------
        paths : List, optional
            Paths of the QC plot files. If None (default), use relative path
        axis_size : int, float, optional
            Axis size. Default is 4.

        """

        # Import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator, MaxNLocator

        # Generate path for plots
        paths = self.paths_qc_plots(paths=paths)

        for flux, mjd, gs, path in zip(self.flux, self.flux_mjd, self.gainscale, paths):
            # Get plot grid
            fig, axes = get_plotgrid(
                layout=self.setup.fpa_layout, xsize=axis_size, ysize=axis_size
            )
            axes = axes.ravel()

            # Helpers
            mjd_floor = np.floor(np.min(mjd))
            xmin, xmax = (
                0.9999 * np.min(24 * (mjd - mjd_floor)),
                1.0001 * np.max(24 * (mjd - mjd_floor)),
            )
            allflux = flat_list(flux)
            ymin, ymax = 0.98 * np.min(allflux), 1.02 * np.max(allflux)

            # Loop and plot
            for idx in range(len(flux)):
                # Grab axes
                ax = axes[idx]

                # Plot flux
                ax.scatter(
                    24 * (mjd[idx] - mjd_floor),
                    flux[idx],
                    c="#DC143C",
                    lw=0,
                    s=40,
                    alpha=0.7,
                    zorder=0,
                    rasterized=True,
                )

                # Annotate detector ID and gain scale
                ax.annotate(
                    f"Scale={gs[idx]:.3f}",
                    xy=(0.96, 0.96),
                    xycoords="axes fraction",
                    ha="right",
                    va="top",
                )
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
                    ymin=floor_value(data=ymin, value=1000),
                    ymax=ceil_value(data=ymax, value=1000),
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


class MasterTwilightFlat(MasterFlat):
    def __init__(self, setup, file_paths=None):
        super(MasterTwilightFlat, self).__init__(setup=setup, file_paths=file_paths)


class MasterSkyFlat(MasterFlat):
    def __init__(self, setup, file_paths=None):
        super(MasterSkyFlat, self).__init__(setup=setup, file_paths=file_paths)


class MasterWeight(MasterImages):
    def __init__(self, setup, file_paths=None):
        super(MasterWeight, self).__init__(setup=setup, file_paths=file_paths)


class MasterIlluminationCorrection(MasterImages):
    def __init__(self, setup, file_paths=None):
        super(MasterIlluminationCorrection, self).__init__(
            setup=setup, file_paths=file_paths
        )

    @property
    def nsources(self):
        return self.read_from_data_headers(keywords=["HIERARCH PYPE IC NSOURCES"])[0]

    @property
    def flx_std(self):
        return self.read_from_data_headers(keywords=["HIERARCH PYPE IC STD"])[0]

    def qc_plot2d(self, paths=None, axis_size=4):

        # Import
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator, MaxNLocator

        # Generate path for plots
        if paths is None:
            paths = [
                f"{self.setup.folders['qc_illumcorr']}{fp}.pdf" for fp in self.basenames
            ]

        for idx_file in range(self.n_files):
            # Create figure
            fig, ax_file = get_plotgrid(
                layout=self.setup.fpa_layout, xsize=axis_size, ysize=axis_size
            )
            ax_file = ax_file.ravel()
            cax = fig.add_axes([0.3, 0.92, 0.4, 0.02])

            # Read data
            cube = self.file2cube(file_index=idx_file)

            # Determine vmin/vmax
            vmin, vmax = np.percentile(cube.cube, 0.1), np.percentile(cube.cube, 99.9)

            for idx_hdu in range(len(self.iter_data_hdu[idx_file])):
                # Fetch current axes
                ax = ax_file[idx_hdu]

                # Draw image
                im = ax.imshow(
                    cube[idx_hdu],
                    vmin=vmin,
                    vmax=vmax,
                    cmap=plt.get_cmap("RdYlBu_r", 30),
                    origin="lower",
                    rasterized=True,
                )

                # Add colorbar
                cbar = plt.colorbar(
                    mappable=im,
                    cax=cax,
                    orientation="horizontal",
                    label="Relative Flux",
                )
                cbar.ax.xaxis.set_ticks_position("top")
                cbar.ax.xaxis.set_label_position("top")

                # Limits
                ax.set_xlim(0, self.headers_data[idx_file][idx_hdu]["NAXIS1"] - 1)
                ax.set_ylim(0, self.headers_data[idx_file][idx_hdu]["NAXIS2"] - 1)

                # Annotate detector ID
                ax.annotate(
                    f"Det.ID: {idx_hdu + 1:0d}",
                    xy=(0.02, 1.005),
                    xycoords="axes fraction",
                    ha="left",
                    va="bottom",
                )

                # Annotate number of sources used
                ax.annotate(
                    f"N = {self.nsources[idx_file][idx_hdu]:0d}",
                    xy=(0.98, 1.005),
                    xycoords="axes fraction",
                    ha="right",
                    va="bottom",
                )

                # Modify axes
                if idx_hdu < self.setup.fpa_layout[1]:
                    ax.set_xlabel("X (pix)")
                else:
                    ax.axes.xaxis.set_ticklabels([])
                if idx_hdu % self.setup.fpa_layout[0] == self.setup.fpa_layout[0] - 1:
                    ax.set_ylabel("Y (pix)")
                else:
                    ax.axes.yaxis.set_ticklabels([])

                # Set equal aspect ratio
                ax.set_aspect("equal")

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
                fig.savefig(
                    paths[idx_file], bbox_inches="tight", dpi=self.setup.qc_plot_dpi
                )
            plt.close("all")

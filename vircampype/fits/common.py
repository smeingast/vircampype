import glob
import hashlib
import json
import logging
import os
import shelve
import tempfile
import threading
import time

import numpy as np
from astropy.time import Time
from joblib import Parallel, delayed

from vircampype.pipeline.errors import PipelineFileNotFoundError, PipelineValueError
from vircampype.pipeline.setup import Setup
from vircampype.tools.fitstools import read_fits_headers
from vircampype.tools.gaiatools import check_gaia_cards

# Header shelve caches accumulate (one per tile, hash-keyed, never removed);
# sweep anything untouched for two weeks. mtime updates on every write, so
# live reductions keep theirs fresh.
_HEADER_DB_MAX_AGE_DAYS = 14
_HEADER_DB_LOCK = threading.Lock()
_swept_header_db_dirs: set[str] = set()


def _sweep_stale_header_dbs(base_dir: str) -> None:
    """Remove header shelve files in ``base_dir`` older than the retention age."""
    if base_dir in _swept_header_db_dirs:
        return
    _swept_header_db_dirs.add(base_dir)
    cutoff = time.time() - _HEADER_DB_MAX_AGE_DAYS * 86400
    n_removed = 0
    for path in glob.glob(os.path.join(base_dir, "vircampype_headers_*")):
        try:
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
                n_removed += 1
        except OSError:
            pass
    if n_removed > 0:
        logging.getLogger(__name__).info(
            f"Removed {n_removed} stale header cache file(s) from {base_dir}"
        )


class FitsFiles:
    """Base class managing collections of FITS file paths, headers, and metadata.

    Provides header caching, time-based splitting/matching, and master
    calibration lookup for all downstream FITS file types.
    """

    def __init__(self, setup, file_paths=None):
        """
        Top-level class of FITS files. Contains basic information on file structure and
        the headers.

        Parameters
        ----------
        setup : str, dict, Setup
            Either a string pointing to the location of a pipeline YML, or a dict, or a
            Setup instance.
        file_paths : iterable, optional.
            Paths to FITS files.

        """

        # Set setup
        self.setup = Setup.load_pipeline_setup(setup)
        self._set_paths(file_paths, sort=True)

    def _set_paths(self, file_paths, *, sort: bool = True) -> None:
        """Populate path attributes; ``sort=False`` preserves 1-to-1 match order."""
        if file_paths is None:
            paths = []
        elif isinstance(file_paths, str):
            paths = [file_paths]
        else:
            paths = list(file_paths)

        resolved = [os.path.abspath(x) for x in paths]
        if sort:
            resolved.sort()

        self._sorted = sort
        self.paths_full = resolved
        self.basenames = [os.path.basename(x) for x in self.paths_full]
        self.names = [
            x.removesuffix(".fits.fz").removesuffix(".fits") for x in self.basenames
        ]
        self.extensions = [os.path.splitext(x)[1] for x in self.basenames]
        self.directories = [os.path.dirname(x) + "/" for x in self.paths_full]

    @classmethod
    def _from_ordered_paths(cls, setup, file_paths):
        """Construct a collection preserving exact ``file_paths`` order (no sorting)."""
        obj = cls(setup=setup, file_paths=[])
        obj._set_paths(file_paths, sort=False)
        return obj

    @property
    def n_files(self):
        """Number of FITS files in this collection."""
        return len(self.paths_full)

    # =========================================================================== #
    #   Magic methods
    # =========================================================================== #
    def __str__(self):
        return str(self.paths_full)

    def __repr__(self):
        return str(self.paths_full)

    def __iter__(self):
        return iter(self.paths_full)

    def __setitem__(self, key, item):
        # Only if file exists
        if os.path.isfile(item):
            self.paths_full[key] = item
        else:
            raise FileNotFoundError(f"The specified file '{item}' does not exist.")

    def __getitem__(self, key):
        paths = self.paths_full[key]
        if not getattr(self, "_sorted", True):
            return self.__class__._from_ordered_paths(
                setup=self.setup, file_paths=paths
            )
        return self.__class__(setup=self.setup, file_paths=paths)

    def __len__(self):
        return self.n_files

    def __add__(self, other):
        paths = self.paths_full + other.paths_full
        if not getattr(self, "_sorted", True) or not getattr(other, "_sorted", True):
            return self.__class__._from_ordered_paths(
                setup=self.setup, file_paths=paths
            )
        return self.__class__(setup=self.setup, file_paths=paths)

    def __iadd__(self, other):
        paths = self.paths_full + other.paths_full
        if not getattr(self, "_sorted", True) or not getattr(other, "_sorted", True):
            return self.__class__._from_ordered_paths(
                setup=self.setup, file_paths=paths
            )
        return self.__class__(setup=self.setup, file_paths=paths)

    # =========================================================================== #
    # I/O
    # =========================================================================== #
    @classmethod
    def from_folder(cls, path, setup, pattern=None, exclude=None):
        """
        Loads all files from the given folder into a FitsFiles (or child) instance.

        Parameters
        ----------
        path : str
            Path to folder.
        setup : str, dict, Setup
            Either a string pointing to the location of a pipeline YML, or a dict, or a
            Setup instance.
        pattern : str, optional
            Substring to identify FITS files. Default is None, which loads all files in
            the folder.
        exclude : str, optional
            Substring contained in filenames for files that should be excluded.

        Returns
        -------
            Instance with the found files built from the requested class.

        """

        # Append / if not set
        if not path.endswith("/"):
            path += "/"

        if pattern is not None:
            file_paths = glob.glob(path + pattern)
        else:
            file_paths = glob.glob(path + "*")

        if exclude is not None:
            file_paths = [x for x in file_paths if exclude not in x]

        # Return new instance
        return cls(setup=setup, file_paths=file_paths)

    @property
    def basenames2log(self):
        """Return basenames as a JSON-formatted string for logging."""
        return f"{json.dumps(self.basenames, indent=4)}"

    # =========================================================================== #
    # Headers
    # =========================================================================== #
    @property
    def paths_headers(self):
        """Paths to cached header files in the temp directory."""
        return [f"{self.setup.folders['temp']}{x}.header" for x in self.basenames]

    @property
    def _path_header_db(self) -> str:
        """Path to the consolidated header shelve database (without extension)."""
        # Store on local filesystem to avoid NFS/shelve corruption when
        # multiple containers access the same pipeline temp directory.
        path_hash = hashlib.md5(self.setup.folders["temp"].encode()).hexdigest()[:12]
        base = self.setup.local_cache_dir or tempfile.gettempdir()
        _sweep_stale_header_dbs(base)
        return os.path.join(base, f"vircampype_headers_{path_hash}")

    _headers = None

    @staticmethod
    def _file_signature(path: str) -> tuple[int, int] | None:
        """Return a ``(size, mtime_ns)`` signature for validating the header cache.

        Returns None if the file cannot be stat'd, which is treated as a cache
        miss (the file is then read directly, as before).
        """
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (st.st_size, st.st_mtime_ns)

    @property
    def headers(self):
        """All FITS headers, lazily loaded and cached via shelve database.

        Entries are keyed by full path and validated against the file's
        ``(size, mtime)`` signature. Full paths, because collections may hold files
        with the same basename in different folders (e.g. a master in both master
        directories), and basename keys would hand one file's headers to the other.
        A product regenerated under the same path (e.g. ``overwrite=True``, or a
        SCAMP re-solve that rewrites the
        merged ``.ahead``/header keywords such as GAIN/MJD/ASTRMSH/ASTCORR)
        therefore misses the cache and is re-read, instead of silently returning
        the stale header. Old bare-list entries fail the format check and are
        transparently re-read and upgraded.
        """
        # Check if already determined
        if self._headers is not None:
            return self._headers

        # Current on-disk signatures; a mismatch invalidates the cached entry.
        signatures = [self._file_signature(p) for p in self.paths_full]

        # Split into reusable and missing/stale, preserving original order.
        with _HEADER_DB_LOCK:
            if self._headers is not None:
                return self._headers
            missing_indices = []
            with shelve.open(self._path_header_db) as db:
                for idx, key in enumerate(self.paths_full):
                    entry = db.get(key)
                    if not (
                        isinstance(entry, dict)
                        and entry.get("sig") is not None
                        and entry["sig"] == signatures[idx]
                    ):
                        missing_indices.append(idx)

                # Read missing/stale files in parallel and write back to shelve
                if missing_indices:
                    missing_paths = [self.paths_full[i] for i in missing_indices]
                    new_headers = Parallel(n_jobs=self.setup.n_jobs, prefer="threads")(
                        delayed(read_fits_headers)(p) for p in missing_paths
                    )
                    for idx, fileheaders in zip(missing_indices, new_headers):
                        db[self.paths_full[idx]] = {
                            "sig": signatures[idx],
                            "headers": fileheaders,
                        }

                # Assemble in original order
                headers = [db[path]["headers"] for path in self.paths_full]

            # Return all headers
            self._headers = headers
        return self._headers

    @property
    def headers_primary(self):
        """
        Returns a list of primary headers for all files.

        Returns
        -------
        iterable
            List of primary headers.

        """

        return [hdrs[0] for hdrs in self.headers]

    def read_from_prime_headers(self, keywords):
        """
        Simple method to return a list with lists for the individual values of the
        supplied keys from the primary headers

        Parameters
        ----------
        keywords : list[str]
            List of FITS header keys in the primary header

        Returns
        -------
        iterable
            List of lists for all input keywords (unpackable) containing the stored
            value in the headers

        Raises
        ------
        TypeError
            When the supplied keywords are not in a list.

        """

        if not isinstance(keywords, list):
            raise TypeError("Keywords must be in a list!")

        # Return values
        return [
            [h[k] for h in self.headers_primary]
            if k is not None
            else [None for _ in range(len(self))]
            for k in keywords
        ]

    _headers_data = None

    @property
    def headers_data(self):
        """
        Returns a list of data headers for all files.

        Returns
        -------
        iterable
            List of lists of data extension headers, one inner list per file.

        """

        if self._headers_data is not None:
            return self._headers_data

        self._headers_data = [
            [hdrs[i] for i in idx]
            for hdrs, idx in zip(self.headers, self.iter_data_hdu)
        ]
        return self._headers_data

    def read_from_data_headers(self, keywords, file_index=None):
        """
        Method to return a list with lists for the individual values of the supplied
        keys from the data headers.

        Parameters
        ----------
        keywords : list[str]
            List of FITS header keys in the primary header
        file_index : int, optional
            If set, only retrieve values from given file.

        Returns
        -------
        iterable
            Triple stacked list: List which contains a list of all keywords which in
            turn contain the values from all data headers.

        Raises
        ------
        TypeError
            When the supplied keywords are not in a list.

        """

        if not isinstance(keywords, list):
            raise TypeError("Keywords must be in a list!")

        if file_index is None:
            headers_data = self.headers_data[:]
        else:
            headers_data = [self.headers_data[file_index]]

        # Return values
        return [[[e[k] for e in h] for h in headers_data] for k in keywords]

    def _read_sequence_from_data_headers(self, keyword, start_index=0):
        """
        Retrieves values from dataheaders that are atored in a sequence like
        'keyword 0' - 'keyword 1' - ...

        Parameters
        ----------
        keyword : str
            Keyword in header
        start_index : int, optional
            Starting index of header entries. Default is 0.

        Returns
        -------
        List
            List of values

        """

        if self.n_files == 0:
            return []

        idx, temp = start_index, []
        while True:
            try:
                temp.append(
                    self.read_from_data_headers(keywords=[f"{keyword} {idx}"])[0]
                )
                idx += 1
            except KeyError:
                break

        temp = np.rollaxis(np.array(temp), axis=1)
        return [t.T.tolist() for t in temp]

    def delete_headers(self, idx_file=None):
        """Removes header entries from the consolidated header database."""

        with _HEADER_DB_LOCK, shelve.open(self._path_header_db) as db:
            if idx_file is None:
                for key in self.paths_full:
                    db.pop(key, None)
            else:
                db.pop(self.paths_full[idx_file], None)

    # =========================================================================== #
    # Some properties
    # =========================================================================== #
    @property
    def n_data_hdu(self):
        """Number of data HDUs for each file"""
        return [len(h) for h in self.headers_data]

    @property
    def iter_data_hdu(self):
        """
        Property which holds an iterator for each file containing the indices for data
        access. In general it is assumed here that the primary HDU always has index 0.
        If there is only one HDU, then this is assumed to be the primary HDU which also
        contains data. If there are extensions, then the primary HDU is not assumed to
        contain data!

        Returns
        -------
        iterable
            List of iterators for header indices of HDUs which hold data.
        """
        return [
            range(0, 1) if len(hdrs) == 1 else range(1, len(hdrs))
            for hdrs in self.headers
        ]

    _n_hdu = None

    @property
    def n_hdu(self):
        """
        Property which holds the total number of HDUs for all input Fits files

        Returns
        -------
        iterable
            List of the number of HDUs for each input file
        """

        # Check if already determined
        if self._n_hdu is not None:
            return self._n_hdu

        self._n_hdu = [len(h) for h in self.headers]

        # Return
        return self._n_hdu

    _time_obs = None

    @property
    def time_obs(self):
        """
        Returns obstime as Time instance.

        Returns
        -------
        Time
            Time instance covering all input files.

        """

        # Check if already determined
        if self._time_obs is not None:
            return self._time_obs
        else:
            pass
        self._time_obs = Time(
            self.read_from_prime_headers([self.setup.keywords.date_mjd])[0],
            scale="utc",
            format="mjd",
        )

        return self._time_obs

    @property
    def mjd(self):
        """
        Property that holds all MJDs for the observations in a list.

        Returns
        -------
        iterable
            List of MJDs for all files.

        """

        return self.time_obs.mjd

    @property
    def mjd_mean(self):
        """
        Mean MJD for all files of the current instance.

        Returns
        -------
        float
            Mean MJD of instance files.
        """

        return np.mean(self.mjd)

    @property
    def time_obs_mean(self):
        """Mean observation time as an ``astropy.time.Time`` instance."""
        return Time(self.mjd_mean, format="mjd")

    @property
    def epoch_mean(self):
        """Mean observation epoch as a decimal year."""
        return self.time_obs_mean.decimalyear

    # =========================================================================== #
    # Splitting
    # =========================================================================== #
    def split_lag(self, max_lag, sort_mjd=False):
        """
        Splitting function which splits the input files based on a given maximum time
        difference.

        Parameters
        ----------
        max_lag : float, integer
            Maximum allowed time difference between split sets in hours
        sort_mjd : bool, optional
            If set, sort the output list by increasing mjd.

        Returns
        -------
        List
            List holding individual FitsFiles instance based on determined splits.

        """

        # Sort input by MJD
        mjd_sorted = sorted(self.mjd)
        sort_index = sorted(range(self.n_files), key=lambda k: self.mjd[k])
        sorted_paths = [self.paths_full[i] for i in sort_index]

        # Get for all files the integer hour relative to the start and the time between
        hour = [(m - min(mjd_sorted)) * 24 for m in mjd_sorted]

        # Get lag
        lag = [a - b for a, b in zip(hour[1:], hour[:-1])]

        # Get the indices where the data is spread out over more than max_lag
        split_indices = [i + 1 for k, i in zip(lag, range(len(lag))) if k > max_lag]

        # Add first and last index
        split_indices.insert(0, 0)
        split_indices.append(len(mjd_sorted))

        # Now just split at the indices
        split_list = []
        for idx in range(len(split_indices)):
            try:
                # Get current upper and lower
                lower = split_indices[idx]
                upper = split_indices[idx + 1]

                # Append files (preserving chronological MJD order)
                split_list.append(
                    self.__class__._from_ordered_paths(
                        setup=self.setup, file_paths=sorted_paths[lower:upper]
                    )
                )

            # On the last iteration we get an Index error since there is no idx + 1
            except IndexError:
                pass

        # Sort by MJD
        if sort_mjd:
            sidx = np.argsort([s.mjd_mean for s in split_list])
            split_list = [split_list[i] for i in sidx]

        # Return the list which contains the separated file paths
        return split_list

    def split_window(self, window, remove_duplicates=True):
        """
        Splits input files based on time intervals

        Parameters
        ----------
        window : float, int
            Time window in minutes for which to create FitsList entries
            (+/- around self.mjd).
        remove_duplicates : bool, optional
            When set, list duplicates will be removed (default = True)

        Returns
        -------
        List
            List holding individual FitsFiles instance based on determined splits.

        """

        # Keep everything within interval
        split_indices = [
            [
                i
                for i, t in enumerate([abs(1440 * (mjd - m)) for m in self.mjd])
                if t < window / 2
            ]
            for mjd in self.mjd
        ]

        # Remove duplicates (preserve first-occurrence order)
        if remove_duplicates:
            seen = set()
            deduped = []
            for x in split_indices:
                key = tuple(x)
                if key not in seen:
                    seen.add(key)
                    deduped.append(x)
            split_indices = deduped

        # Create FitsFiles entries for list
        split_list = []
        for s_idx in split_indices:
            split_list.append(
                self.__class__(
                    setup=self.setup, file_paths=[self.paths_full[idx] for idx in s_idx]
                )
            )

        # Return List
        return split_list

    def split_keywords(self, keywords):
        """
        General file-splitting method for any keywords in the primary FITS header.

        Parameters
        ----------
        keywords : list[str]
            List of header keywords

        Returns
        -------
        iterable
            List with split FitsFiles entries based on unique keyword-value
            combinations.

        """

        # Get the entries for the keywords
        entries = self.read_from_prime_headers(keywords=keywords)

        # Construct list of tuples with the keywords
        tup = [tuple(i) for i in zip(*entries)]

        # Find unique entries (preserve first-occurrence order)
        utup = list(dict.fromkeys(tup))

        # Get the split indices
        split_indices = [[i for i, j in enumerate(tup) if j == k] for k in utup]

        split_list = []
        for s_idx in split_indices:
            split_list.append(
                self.__class__(
                    setup=self.setup, file_paths=[self.paths_full[idx] for idx in s_idx]
                )
            )

        return split_list

    # =========================================================================== #
    # Matcher
    # =========================================================================== #
    def match_mjd(self, match_to, max_lag=None):
        """
        Matches all entries in the current instance with the match_to instance
        according to the closest match in time.

        Parameters
        ----------
        match_to : FitsFiles
            FitsFiles (or any child) instance out of which the matches should be drawn.
        max_lag : int, float, optional
            Maximum allowed time difference for matching in days. Default is None.

        Returns
        -------
            Matched files

        Raises
        ------
        ValueError
            When the maximum time difference is exceeded.

        """

        # Check if input is indeed a FitsFiles class
        # if self.__class__.__mro__[-2] != match_to.__class__.__mro__[-2]:
        #     raise ValueError("Input objects are not FitsFiles class")

        if len(match_to) == 0:
            return match_to.__class__(setup=self.setup, file_paths=[])

        # Loop through each file
        matched = []
        for mjd in self.mjd:
            # Calculate differences (the float here suppresses a weird warning)
            mjd_diff = [abs(float(mjd) - x) for x in match_to.mjd]

            # Raise Error when there is no file available within the maximum lag
            if max_lag is not None:
                if np.min(mjd_diff) > max_lag:
                    raise ValueError(
                        f"No match within allowed time frame "
                        f"({max_lag} < {np.round(np.min(mjd_diff), decimals=4)})"
                    )

            # Get minimum index and append files
            matched.append(match_to.paths_full[mjd_diff.index(min(mjd_diff))])

        # Return in exact 1-to-1 order of self.paths_full
        return match_to.__class__._from_ordered_paths(
            setup=self.setup, file_paths=matched
        )

    # =========================================================================== #
    # Master finder
    # =========================================================================== #
    def get_master_images(self):
        """
        Gets all MasterImages for current instance

        Returns
        -------
        MasterImages
            MasterImages instance with all master fits files in the mastercalibration d
            irectory.

        Raises
        ------
        PipelineFileNotFoundError
            If no files are found.

        """
        from vircampype.fits.images.common import MasterImages

        # Get paths in the master calibration directory
        paths = glob.glob(self.setup.folders["master_common"] + "*.fits") + glob.glob(
            self.setup.folders["master_object"] + "*.fits"
        )

        # If there is nothing, issue error
        if len(paths) < 1:
            raise ValueError("No master calibration images found!")

        return MasterImages(setup=self.setup, file_paths=paths)

    def get_master_tables(self):
        """
        Gets all MasterTables for current instance

        Returns
        -------
        MasterTables
            MasterTables instance with all master fits tables in the mastercalibration
            directory.

        Raises
        ------
        PipelineFileNotFoundError
            If no files are found.

        """
        from vircampype.fits.tables.common import MasterTables

        # Get paths in the master calibration directory
        paths = glob.glob(
            self.setup.folders["master_common"] + "*.fits.tab"
        ) + glob.glob(self.setup.folders["master_object"] + "*.fits.tab")

        # If there is nothing, issue error
        if len(paths) < 1:
            raise PipelineFileNotFoundError("No master calibration tables found!")

        return MasterTables(setup=self.setup, file_paths=paths)

    def get_master_photometry(self):
        """
        Get for all files in self the corresponding MasterPhotometry table.

        Returns
        -------
        MasterPhotometry
            MasterPhotometry instance holding for all files in self the corresponding
            MasterPhotometry table.

        """
        return self.get_master_tables().photometry

    def get_master_astrometry(self):
        """
        Returns master astrometry catalog

        Returns
        -------
        MasterAstrometry
            MasterAstrometry instance.

        Raises
        ------
        PipelineValueError
            If a master astrometry catalog was not made with the Gaia release and
            reference cut of this run (``gaiatools.gaia_cards``), e.g. a DR3 master
            of a v3.1 run folder, or if the master directories hold more than one
            (SCAMP would use one of them unchecked).

        """
        master = self.get_master_tables().astrometry
        unique = sorted({os.path.realpath(p) for p in master.paths_full})
        if len(unique) > 1:
            raise PipelineValueError(
                f"More than one master astrometry: {', '.join(unique)}. Keep only "
                f"the one in '{self.setup.folders['master_object']}'."
            )
        if len(unique) < len(master):
            # The same file twice (both master directories are one folder)
            master = master.__class__(setup=self.setup, file_paths=unique)
        for path, header in zip(master.paths_full, master.headers_primary):
            check_gaia_cards(
                header, self.setup.gaia_ruwe_max, f"Master astrometry '{path}'"
            )
        return master

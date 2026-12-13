import errno
import glob
import importlib
import logging
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import requests
import yaml

__all__ = [
    "make_folder",
    "which",
    "read_yml",
    "yml2config",
    "run_commands_shell_parallel",
    "run_command_shell",
    "get_resource_path",
    "rsync_file",
    "move_file",
    "copy_file",
    "remove_file",
    "remove_directory",
    "clean_directory",
    "notify_pushover",
    "make_symlinks",
    "make_executable",
    "cmd_prepend_libraries",
    "remove_ansi_codes",
    "wait_for_process_slot",
    "make_path_system_tempfile",
    "make_system_tempdir",
]

log = logging.getLogger(__name__)

# Poll interval (s) for the byte-monitor progress branch of run_command_shell;
# a module constant so tests can shrink the real-time wait.
_PROGRESS_POLL_INTERVAL = 0.5

# Bytes of stdout/stderr kept at each end when logging captured tool output.
_OUTPUT_KEEP = 4000


def _truncate_output(text: str, keep: int = _OUTPUT_KEEP) -> str:
    """Bound captured tool output for logging: keep head + tail, note the gap."""
    if len(text) <= 2 * keep:
        return text
    omitted = len(text) - 2 * keep
    return f"{text[:keep]}\n... [{omitted} bytes truncated] ...\n{text[-keep:]}"


def _decode_stream(raw: bytes) -> str:
    """Decode subprocess output as UTF-8, falling back to latin-1."""
    try:
        return raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace").strip()


def _clean_captured_output(text: str) -> str:
    """Render captured tool output as a terminal would display it: astromatic
    progress updates overwrite in place (cursor-up ESC[1A prefix or a carriage
    return), so keep only each final state, then strip all ANSI codes."""
    lines: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.rsplit("\r", 1)[-1]
        if line.startswith("\x1b[1A") and lines:
            lines.pop()
        # Stray ESC bytes survive remove_ansi_codes only in incomplete
        # sequences (tool killed mid-write); drop them too.
        line = remove_ansi_codes(line).replace("\x1b", "").rstrip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def make_folder(path: str) -> None:
    """
    Creates a folder at the specified path.

    Parameters
    ----------
    path : str
        Path where the new folder should be created.

    Returns
    -------
    None
    """
    os.makedirs(path, exist_ok=True)


def which(program: str) -> str:
    """
    Returns the path for an arbitrary executable shell program defined in the PATH
    environment variable.

    Parameters
    ----------
    program : str
        Shell binary name.

    Returns
    -------
    str
        The full path to the executable shell program. If the program is not found,
        returns an informative message.
    """

    # Check if path contains file and is executable
    def is_exe(f_path):
        return os.path.isfile(f_path) and os.access(f_path, os.X_OK)

    # Get path and name
    fpath, fname = os.path.split(program)

    if fpath:
        # If a path is given, and the file is executable, we just return the path
        if is_exe(program):
            return program

    # If no path is given (as usual) we loop through $PATH
    else:
        for path in os.environ["PATH"].split(os.pathsep):
            path = path.strip('"')

            # Create executable names at current path
            exe_file = os.path.join(path, program)

            # Test is we have a match and return if so
            if is_exe(exe_file):
                return exe_file

    # If we don't find anything, we return None
    return f"No executable found for specified program {program}."


def read_yml(path_yml: str) -> dict:
    """
    Reads a YAML file and returns its content.

    Parameters
    ----------
    path_yml : str
        Path to the YAML file to read.

    Returns
    -------
    dict
        The data from the YAML file. Could be a list, dict, etc.
        Depending on the YAML contents. If an error occurs during reading,
        None is returned.
    """
    # Read YAML
    with open(path_yml, "r") as stream:
        try:
            return yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            log.error(f"Could not parse YAML file {path_yml}: {exc}")
            raise ValueError(f"Could not read YAML file at {path_yml}.") from exc


def yml2config(path_yml: str, skip=None, **kwargs) -> str:
    """
    Reads a YML file at a given path and converts the entries to a string that can be
    passed to astromatic tools.

    Parameters
    ----------
    path_yml : str
        Path to YML file.
    skip : list, optional
        If set, ignore the given keywords in the list
    kwargs
        Any available setup parameter can be overwritten
        (e.g. catalog_name="catalog.fits")

    Returns
    -------
    str
        Full string constructed from YML setup. Keys with an empty YML value (None
        or "") and no kwargs override are left out, so the tool uses its default.

    """

    # Read file
    setup = read_yml(path_yml=path_yml)

    # Loop over setup and construct command
    s = ""
    for key, val in setup.items():
        # Skip if set
        if skip is not None:
            if key.lower() in [s.lower() for s in skip]:
                continue

        # Convert key to lower case
        key = key.lower()

        # Strip any whitespace
        if isinstance(val, str):
            val = val.replace(" ", "")

        # Overwrite with kwargs; leave out empty values (no literal "None")
        if key in kwargs:
            s += f"-{key.upper()} {kwargs[key]} "
        elif val is not None and val != "":
            s += f"-{key.upper()} {val} "

    return s


def cmd_prepend_libraries(cmd: str) -> str:
    """
    Prepends libraries to the command based on the system environment.

    Parameters
    ----------
    cmd : str
        The command to which libraries are to be prepended.

    Returns
    -------
    str
        The modified command with libraries prepended.
        If system is MacOS (darwin) and LD_LIBRARY_PATH or DYLD_LIBRARY_PATH
        are in the system environment, these are prepended to the command.
        If DYLD_LIBRARY_PATH is not in the system environment, a fallback is used.

    Notes
    -----
    This function serves as a workaround for a known issue on macOS systems
    where dynamic libraries need to be manually appended.
    Ref: https://stackoverflow.com/questions/48657710/
    """

    # Get system environment
    sys_env = os.environ.copy()

    # If in a Mac, we need to append the dynamic libraries manually
    if sys.platform == "darwin":
        if "LD_LIBRARY_PATH" in sys_env:
            cmd = (
                f"export LD_LIBRARY_PATH={shlex.quote(sys_env['LD_LIBRARY_PATH'])} "
                f"&& {cmd}"
            )
        if "DYLD_LIBRARY_PATH" in sys_env:
            cmd = (
                f"export DYLD_LIBRARY_PATH={shlex.quote(sys_env['DYLD_LIBRARY_PATH'])} "
                f"&& {cmd}"
            )
        # This is a silly workaround because DYLD_LIBRARY_PATH is for some reason
        # not in sys_env even though it should be defined.
        else:
            dyld_library_path = (
                "/opt/intel/oneapi/compiler/latest/mac/compiler/"
                "lib:/opt/intel/oneapi/mkl/latest/lib:"
            )
            cmd = f"export DYLD_LIBRARY_PATH={dyld_library_path} && {cmd}"

    return cmd


def run_commands_shell_parallel(
    cmds,
    n_jobs: int = 1,
    shell: str = "bash",
    silent: bool = True,
    label: str | None = None,
    raise_on_error: bool = False,
):
    """
    Runs a list of shell commands in parallel using a thread pool.

    Maintains exactly ``n_jobs`` concurrent subprocesses. As soon as one
    finishes, the next command starts immediately (no batch synchronisation).

    Parameters
    ----------
    cmds : sized
        List of shell commands
    n_jobs : int, optional
        Number of parallel jobs.
    shell : str
        Shell name. Default is 'zsh'.
    silent : bool, optional
        Whether or not to print information about the process. Default is True.
    label : str | None, optional
        If set (and ``silent``), render a determinate progress bar with this
        description, advanced as each command completes. No-op off a TTY / off
        the main thread. A non-silent batch inherits the terminal, so no bar.

    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Append dynamic libraries
    cmds = [cmd_prepend_libraries(cmd) for cmd in cmds]
    shell_path = shutil.which(shell)
    if shell_path is None:
        raise FileNotFoundError(f"Shell executable not found: '{shell}'")

    def _run_one(cmd: str) -> None:
        # The command line itself is always recorded, also for non-silent
        # batches whose output is not captured.
        log.debug(f"ran: {cmd}")
        stdout, stderr = "", ""
        if silent:
            # Capture to the DEBUG file log; subprocess.run drains the pipes,
            # so PIPE can't deadlock.
            result = subprocess.run(
                cmd,
                shell=True,
                executable=shell_path,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            stdout, stderr = (
                _clean_captured_output(_decode_stream(result.stdout)),
                _clean_captured_output(_decode_stream(result.stderr)),
            )
            if stdout:
                log.debug(f"stdout:\n{_truncate_output(stdout)}")
            if stderr:
                log.debug(f"stderr:\n{_truncate_output(stderr)}")
        else:
            # Non-silent: inherit the terminal as before (live output).
            result = subprocess.run(cmd, shell=True, executable=shell_path)
        if result.returncode != 0:
            log.warning(
                f"command exited with code {result.returncode}: {cmd}"
                + (f"\n{_truncate_output(stderr)}" if stderr else "")
            )
            if raise_on_error:
                raise subprocess.CalledProcessError(
                    result.returncode, cmd, output=stdout, stderr=stderr
                )

    # Drive a determinate progress bar from this (main) thread as each command
    # finishes. Only when output is captured (silent): a non-silent batch
    # inherits the terminal and its live output would fight a bar.
    from vircampype.pipeline.progress import track

    bar_label = label if silent else None
    with (
        ThreadPoolExecutor(max_workers=n_jobs) as pool,
        track(bar_label, len(cmds)) as advance,
    ):
        futures = [pool.submit(_run_one, cmd) for cmd in cmds]
        try:
            for f in as_completed(futures):
                f.result()
                advance()
        except Exception:
            for pending in futures:
                pending.cancel()
            raise


def run_command_shell(
    cmd: str,
    shell: str = "bash",
    silent: bool = False,
    label: str | None = None,
    progress_paths: list[str] | None = None,
    progress_total_bytes: int | None = None,
    raise_on_error: bool = False,
) -> tuple[str, str]:
    """
    Runs a single shell command in the specified shell.

    Parameters
    ----------
    cmd : str
        Command to run.
    shell : str
        Shell executable name. Default is 'zsh'.
    silent : bool
        Whether to run silently.
    label : str | None, optional
        If set, show an animated spinner with this description while the command
        runs (e.g. SCAMP, the tile coadd). No-op off a TTY / off the main thread.
    progress_paths : list[str] | None, optional
        Output files the command grows while it runs (e.g. the SWarp coadd and
        its weight). Together with ``progress_total_bytes``, their summed size
        drives a percentage bar instead of the indeterminate spinner.
    progress_total_bytes : int | None, optional
        Expected final size of ``progress_paths`` combined, in bytes.
    raise_on_error : bool, optional
        If True, raise ``subprocess.CalledProcessError`` (carrying stdout and
        stderr) on a non-zero exit code instead of only logging a warning.

    Returns
    ----------
    tuple
        The stdout and stderr of the command.

    Raises
    ------
    subprocess.CalledProcessError
        If ``raise_on_error`` is set and the command exits non-zero.
    """

    # Append dynamic libraries
    cmd = cmd_prepend_libraries(cmd)

    from vircampype.pipeline.progress import monitor, spinner, stop_progress

    if progress_paths and progress_total_bytes:
        # Byte-monitor path: watch the growing output files and render a
        # percentage bar. Output goes to temp FILES (nothing drains pipes
        # during the poll loop, so PIPE would deadlock on chatty tools) and is
        # read back afterwards for the same DEBUG record as the spinner path.
        # The bar is clamped below 100% while the command runs: the size is a
        # best-effort proxy (pre-allocation or an estimated total must never
        # show a full bar before the command exits).
        shell_path = shutil.which(shell)
        if shell_path is None:
            raise FileNotFoundError(f"Shell executable not found: '{shell}'")
        with (
            tempfile.TemporaryFile() as fout,
            tempfile.TemporaryFile() as ferr,
            monitor(label, progress_total_bytes) as set_completed,
        ):
            process = subprocess.Popen(
                cmd,
                shell=True,
                executable=shell_path,
                stdout=fout,
                stderr=ferr,
                start_new_session=True,
            )
            ceiling = int(progress_total_bytes * 0.99)
            try:
                while process.poll() is None:
                    size = 0
                    for p in progress_paths:
                        try:
                            size += os.stat(p).st_size
                        except OSError:
                            pass
                    set_completed(min(size, ceiling))
                    time.sleep(_PROGRESS_POLL_INTERVAL)
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except OSError:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except OSError:
                        process.kill()
                    process.wait()
                raise
            if process.returncode == 0:
                set_completed(progress_total_bytes)
            fout.seek(0)
            ferr.seek(0)
            stdout_raw, stderr_raw = fout.read(), ferr.read()
        returncode = process.returncode
    else:
        # Animate a spinner while the (single, long) command runs. Its output
        # is captured here and only printed after completion, so the spinner
        # never collides with live tool output.
        shell_path = shutil.which(shell)
        if shell_path is None:
            raise FileNotFoundError(f"Shell executable not found: '{shell}'")
        with spinner(label):
            result = subprocess.run(
                cmd,
                shell=True,
                executable=shell_path,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        stdout_raw, stderr_raw = result.stdout, result.stderr
        returncode = result.returncode

    # Decode the command output and collapse in-place progress updates
    try:
        stdout = stdout_raw.decode("utf-8").strip()
        stderr = stderr_raw.decode("utf-8", errors="replace").strip()
    except UnicodeDecodeError:  # if utf-8 fails, try latin-1
        stdout = stdout_raw.decode("latin-1", errors="replace").strip()
        stderr = stderr_raw.decode("latin-1", errors="replace").strip()
    stdout, stderr = _clean_captured_output(stdout), _clean_captured_output(stderr)

    # Record the command and its (bounded) output in the file log at DEBUG.
    log.debug(f"ran: {cmd}")
    if stdout:
        log.debug(f"stdout:\n{_truncate_output(stdout)}")
    if stderr:
        log.debug(f"stderr:\n{_truncate_output(stderr)}")
    if returncode != 0:
        log.warning(
            f"command exited with code {returncode}: {cmd}"
            + (f"\n{_truncate_output(stderr)}" if stderr else "")
        )
        if raise_on_error:
            # Finalize a live spinner/bar first so the traceback prints
            # cleanly instead of fighting the rich Live display.
            if label is not None:
                stop_progress()
            raise subprocess.CalledProcessError(
                returncode, cmd, output=stdout, stderr=stderr
            )

    # If not in silent mode, print the output to terminal
    if not silent:
        # Spinner (label set) leaves rich Live active, redirecting stdout;
        # finalize it first so tool output prints to the real stdout.
        if label is not None:
            stop_progress()
        if stdout:
            print(stdout)
        if stderr:
            print(stderr)

    # Return command outputs (stdout and stderr)
    return stdout, stderr


def get_resource_path(package: str, resource: str) -> str:
    """
    Returns the path to an included resource.

    Parameters
    ----------
    package : str
        package name (e.g. vircampype.resources.sextractor).
    resource : str
        Name of the resource (e.g. default.conv)

    Returns
    -------
    str
        Path to resource.

    """

    # Import package
    importlib.import_module(name=package)

    # Return path to resource
    return os.path.join(os.path.dirname(sys.modules[package].__file__), resource)


def rsync_file(src: str, dst: str) -> None:
    """
    Copy ``src`` to ``dst`` via ``rsync``, skipping the transfer if contents match.

    Uses ``rsync -rlt --checksum`` (not ``-a``: SMB shares refuse permission and owner
    changes) and compares files by checksum (slower than size/mtime checks, but more
    accurate). Creates the destination
    parent directory if needed.

    Parameters
    ----------
    src : str
        Source file path.
    dst : str
        Destination file path.

    Returns
    -------
    None

    Raises
    ------
    subprocess.CalledProcessError
        If ``rsync`` exits with a non-zero status.
    FileNotFoundError
        If ``rsync`` is not found on ``PATH``.
    """
    # Create destination directory as needed
    dst_p = Path(dst)
    if dst.endswith("/"):
        dst_p.mkdir(parents=True, exist_ok=True)
    else:
        dst_p.parent.mkdir(parents=True, exist_ok=True)

    # Use original strings to preserve trailing slashes (rsync semantics:
    # trailing slash on src means "copy contents", no slash means "copy dir")
    cmd = ["rsync", "-rlt", "--checksum", "--", src, dst]
    log.debug(f"ran: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        stderr = _decode_stream(result.stderr)
        log.warning(
            f"rsync exited with code {result.returncode}: {src} -> {dst}\n"
            f"{_truncate_output(stderr)}"
        )
        raise subprocess.CalledProcessError(
            result.returncode, cmd, output=result.stdout, stderr=result.stderr
        )


def move_file(src: str, dst: str) -> None:
    """
    Move a finished temp file into place, overwriting ``dst``.

    On the same filesystem this is an atomic rename (no second write of the data);
    across filesystems (e.g. local temp -> NAS) it falls back to ``rsync_file``,
    i.e. one bulk copy. The caller removes ``src`` in the fallback case.

    Parameters
    ----------
    src : str
        Source file path.
    dst : str
        Destination file path (not a directory).
    """
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        rsync_file(src, dst)


def copy_file(a: str, b: str) -> None:
    """
    Function that copies a file from a source path to a destination.

    Parameters
    ----------
    a : str
        Source file path.
    b : str
        Destination file path.

    Returns
    -------
    None
    """
    try:
        shutil.copy2(a, b)
    except OSError:
        shutil.copy(a, b)


def remove_file(filepath: str) -> None:
    """
    Function to remove a file. If the file is not found, the function does nothing.

    Parameters
    ----------
    filepath : str
        The path to the file to remove.

    Returns
    -------
    None
    """
    try:
        os.remove(filepath)
    except OSError:
        pass


def remove_directory(path_folder: str) -> None:
    """
    Function to remove a directory.
    If the directory is not found, the function does nothing.

    Parameters
    ----------
    path_folder : str
        The path to the folder to remove.

    Returns
    -------
    None
    """

    def _on_exc(func, path, exc):
        """Skip OS-locked metadata files (e.g. .AppleDouble / .nfs*) on network shares."""
        if isinstance(exc, OSError) and exc.errno in (errno.EBUSY, errno.ENOTEMPTY):
            pass
        else:
            raise exc

    try:
        shutil.rmtree(path_folder, onexc=_on_exc)
    except FileNotFoundError:
        pass


def clean_directory(directorypath: str, pattern: str = "*") -> int:
    """
    Function to remove files in a directory, following a name pattern.

    Parameters
    ----------
    directorypath : str
        The directory that needs to be cleaned.
    pattern : str, optional
        The name pattern to match file names. Default is "*", matching all files.

    Returns
    -------
    int
        Number of matched files (removal is attempted for each).
    """
    if not directorypath.endswith("/"):
        directorypath = directorypath + "/"
    files = glob.glob(directorypath + pattern)
    for f in files:
        remove_file(f)
    return len(files)


def notify_pushover(
    message: str,
    title: str,
    user_key: str,
    api_token: str,
) -> None:
    """Send a notification via the Pushover service.

    Parameters
    ----------
    message : str
        The notification message body.
    title : str
        The notification title.
    user_key : str
        Pushover user key.
    api_token : str
        Pushover application API token.
    """
    requests.post(
        "https://api.pushover.net/1/messages.json",
        data={
            "token": api_token,
            "user": user_key,
            "title": title,
            "message": message,
        },
        timeout=10,
    )


def make_symlinks(paths_files: list[str], paths_links: list[str]) -> None:
    """
    Create symbolic links for all items in paths_files to corresponding paths in
    paths_links

    Parameters
    ----------
    paths_files : List[str]
        List of source paths.
    paths_links : List[str]
        List of destination paths for the symbolic links.

    Returns
    -------
    None
    """
    for pp, ll in zip(paths_files, paths_links):
        if not os.path.isfile(ll):
            os.symlink(pp, ll)


def make_executable(path: str) -> None:
    """
    Make a file executable.

    Parameters
    ----------
    path : str
        Path to the file to make executable

    Returns
    -------
    None
    """
    st = os.stat(path)
    os.chmod(path, st.st_mode | stat.S_IEXEC)


def remove_ansi_codes(s: str) -> str:
    """
    Remove ANSI escape codes from the string s.

    Parameters
    ----------
    s : str
        The string to remove escape codes from.

    Returns
    -------
    str
        The string s with all ANSI escape codes removed.

    """
    # ANSI escape codes start with the sequence ESC[,
    # followed by a semicolon-separated series of numbers, and end with an 'm'
    ansi_escape = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
    return ansi_escape.sub("", s)


def _count_running(executable: str) -> int:
    """
    Count running processes with the given executable name.

    Parameters
    ----------
    executable : str
        Executable name to match exactly (as in `pgrep -x`, e.g. `"scamp"`).

    Returns
    -------
    int
        Number of matching processes.
    """
    cp = subprocess.run(
        ["pgrep", "-x", executable],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    return len(cp.stdout.split())


def wait_for_process_slot(
    executable: str,
    max_running: int = 1,
    poll_s: float = 2.0,
    timeout_s: float | None = None,
):
    """
    Wait until fewer than `max_running` processes with the given name are running.

    A polling throttle, not a strict lock: callers that poll at the same moment
    can both start, so the limit may briefly be exceeded by one.

    Parameters
    ----------
    executable : str
        Executable name to match exactly (as in `pgrep -x`, e.g. `"scamp"`).
    max_running : int, optional
        Number of instances allowed to run at once. Default is 1.
    poll_s : float, optional
        Seconds between checks. Default is 2.0.
    timeout_s : float | None, optional
        Max seconds to wait; `None` waits indefinitely.

    Raises
    ------
    TimeoutError
        If the timeout is exceeded.
    """
    t0 = time.time()
    while _count_running(executable) >= max_running:
        if timeout_s is not None and (time.time() - t0) > timeout_s:
            raise TimeoutError(
                f"Timed out waiting for a free {executable} slot "
                f"(max {max_running} running)."
            )
        time.sleep(poll_s)


def make_path_system_tempfile(
    prefix: str = "", suffix: str = ".tmp", base_dir: str | None = None
) -> str:
    """
    Return a unique temp file path in the given (or system) temp directory.

    Parameters
    ----------
    prefix : str, optional
        Prefix string prepended to the filename, by default "".
    suffix : str, optional
        File suffix (including leading dot), by default ".tmp".
    base_dir : str, optional
        Base directory for the temp file. If ``None``, the system temp
        directory is used.

    Returns
    -------
    str
        Temp file path (file is not created).
    """
    base = base_dir if base_dir is not None else tempfile.gettempdir()
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, f"{prefix}{uuid.uuid4().hex}{suffix}")


def make_system_tempdir(base_dir: str | None = None) -> str:
    """
    Create a unique temporary directory in the given (or system) temp directory.

    Parameters
    ----------
    base_dir : str, optional
        Base directory under which the new directory is created.
        If ``None``, the system temp directory is used.

    Returns
    -------
    str
        Path to the created temporary directory.
    """
    base = base_dir if base_dir is not None else tempfile.gettempdir()
    path = os.path.join(base, uuid.uuid4().hex)
    os.makedirs(path)
    return path + os.sep

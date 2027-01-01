#!/usr/bin/env python3
"""
VIRCAM pipeline entrypoint.

Usage examples:
    python vircam_worker.py --setup /path/to/setup.yml
    python vircam_worker.py --reset progress --setup /path/to/setup.yml
    python vircam_worker.py --reset cache --setup /path/to/setup.yml
    python vircam_worker.py --reset all --setup /path/to/setup.yml
    python vircam_worker.py --sort /path/to/files/*fits
    python vircam_worker.py --refresh-photometry --setup /path/to/setup.yml
    python vircam_worker.py --check-refresh /old/path_pype/name --setup /path/to/setup.yml

Tip (dev install):
    Either install `vircampype` or add the project root to PYTHONPATH, e.g.
        export PYTHONPATH="/path/to/vircampype:${PYTHONPATH}"
"""

import argparse
import datetime
import fnmatch
import glob
import hashlib
import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path


def get_worker_path() -> str:
    """Return absolute path to this script (useful for logging or workers)."""
    return os.path.abspath(__file__)


def _set_console_title(title: str) -> None:
    """Set terminal title (best-effort)."""
    try:
        sys.stdout.write(f"\x1b]2;{title}\x07")
        sys.stdout.flush()
    except Exception:  # noqa
        # Non-critical; ignore if unsupported.
        pass


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline for VIRCAM images.")
    parser.add_argument(
        "-s", "--setup", help="Input setup file", type=str, default=None
    )
    parser.add_argument(
        "--sort",
        help=(
            "Sort files into calibration and individual object folders by passing "
            "their paths (e.g. /path/to/files/*fits)"
        ),
        nargs="+",
        default=None,
    )
    parser.add_argument(
        "--reset",
        help=(
            "Reset pipeline state. Scope: "
            "'progress' clears checkpoint state so the pipeline re-runs from scratch; "
            "'cache' removes cached header databases for this setup; "
            "'all' removes the entire output folder."
        ),
        choices=["progress", "cache", "all"],
        default=None,
        metavar="{progress,cache,all}",
    )
    parser.add_argument(
        "--refresh-photometry",
        help=(
            "Refresh a finished run for a new photometric error model: photometric "
            "cards, source lists, PSF catalog, ZP, Gaia and PSF QC plots and QC "
            "summary, then reseal products."
        ),
        action="store_true",
    )
    parser.add_argument(
        "--check-refresh",
        help=(
            "Compare the refreshed products with their copies before the refresh "
            "(object folder path_pype/<name> of the copy); exit 1 on any deviation."
        ),
        default=None,
        metavar="REFERENCE",
    )
    parser.add_argument(
        "--dry-run",
        help="Validate setup (check all paths exist) without processing.",
        action="store_true",
    )

    return parser.parse_known_args(argv)


def _parse_setup_overrides(extra: list[str]) -> dict:
    """Parse leftover CLI args (``--key value``) into a dict of Setup overrides."""
    overrides: dict = {}
    i = 0
    while i < len(extra):
        arg = extra[i]
        if not arg.startswith("--"):
            raise SystemExit(f"Unrecognised argument: {arg}")
        key = arg.lstrip("-").replace("-", "_")
        if i + 1 >= len(extra) or extra[i + 1].startswith("--"):
            raise SystemExit(f"Missing value for {arg}")
        value = extra[i + 1]
        # Try to cast to int/float/bool so the dataclass gets the right type.
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                pass
        else:
            if value.lower() in ("true", "false"):
                value = value.lower() == "true"
        overrides[key] = value
        i += 2
    return overrides


def _run_sort(paths: Sequence[str]) -> None:
    from vircampype.pipeline.logsetup import configure_standalone_logging
    from vircampype.tools.datatools import (
        sort_vircam_calibration,
        sort_vircam_science,
        split_in_science_and_calibration,
    )

    # No Setup exists on the sort path; configure a standalone log so the
    # top-level handler and any sort logging reach a real file.
    date_string = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    configure_standalone_logging(
        os.path.join(tempfile.gettempdir(), f"vircampype_sort_{date_string}.log")
    )

    paths_science, paths_calib = split_in_science_and_calibration(
        paths_files=list(paths)
    )
    sort_vircam_calibration(paths_calib=paths_calib)
    sort_vircam_science(paths_science=paths_science)
    print(
        f"Sorted {len(paths_calib)} calibration and {len(paths_science)} science files."
    )


def _validate_reset_all_target(cfg) -> Path:
    """Resolve and validate the target directory for ``--reset all`` before rmtree."""
    from vircampype.pipeline.errors import PipelineValueError

    pype_root = Path(cfg.path_pype).resolve()
    obj_path = Path(cfg.folders["object"])
    if obj_path.is_symlink():
        raise PipelineValueError(
            f"Refusing to delete symlink '{obj_path}' during '--reset all'"
        )
    expected = (pype_root / cfg.name).resolve()
    target = obj_path.resolve()
    if target == pype_root or pype_root not in target.parents or target != expected:
        raise PipelineValueError(
            f"Refusing to delete '{target}': not a strict descendant of '{pype_root}'"
        )
    for label, protected in (
        ("path_data", cfg.path_data),
        ("path_master_common", cfg.path_master_common),
    ):
        prot = Path(protected).resolve()
        if prot == target or target in prot.parents:
            raise PipelineValueError(
                f"Refusing to delete '{target}': contains {label} ('{prot}')"
            )
    return target


def _validate_reset_temp_dir(cfg) -> Path:
    """Validate that the object and temp directories are not symlinks escaping pype."""
    from vircampype.pipeline.errors import PipelineValueError

    obj_target = _validate_reset_all_target(cfg)
    temp_path = Path(cfg.folders["temp"])
    if temp_path.is_symlink():
        raise PipelineValueError(
            f"Refusing to reset symlinked temp directory '{temp_path}'"
        )
    resolved_temp = temp_path.resolve()
    if resolved_temp != obj_target and obj_target not in resolved_temp.parents:
        raise PipelineValueError(
            f"Refusing to reset temp directory '{resolved_temp}': outside '{obj_target}'"
        )
    return resolved_temp


def _run_pipeline(
    setup: str | None,
    reset: str | None,
    dry_run: bool = False,
    refresh: bool = False,
    check_refresh: str | None = None,
    **setup_overrides,
) -> int:
    from vircampype.pipeline.main import Pipeline
    from vircampype.pipeline.setup import Setup
    from vircampype.pipeline.status import check_status_version
    from vircampype.tools.systemtools import remove_directory, remove_file

    log = logging.getLogger(__name__)

    # Handle explicit resets from validated Setup before Pipeline() so a corrupt
    # pipeline_status.p never blocks recovery and no open log FD sits inside the
    # deleted output tree. Dry-run keeps precedence over --reset.
    if reset and not dry_run:
        cfg = Setup.load_pipeline_setup(setup, **setup_overrides)
        _set_console_title(cfg.name)

        if reset == "cache":
            cache_dir = Path(cfg.local_cache_dir or tempfile.gettempdir())
            temp_dir = _validate_reset_temp_dir(cfg)
            path_hash = hashlib.md5(cfg.folders["temp"].encode()).hexdigest()[:12]
            removed_cache = 0
            if cache_dir.is_dir():
                for entry in cache_dir.iterdir():
                    if entry.is_file() and entry.name.startswith(
                        f"vircampype_headers_{path_hash}"
                    ):
                        try:
                            entry.unlink()
                            removed_cache += 1
                        except FileNotFoundError:
                            pass
            removed_temp = 0
            if temp_dir.is_dir():
                for entry in temp_dir.iterdir():
                    if entry.is_file() and ".imageheader" in entry.name:
                        try:
                            entry.unlink()
                            removed_temp += 1
                        except FileNotFoundError:
                            pass
            total_removed = removed_cache + removed_temp
            log.info(
                f"Reset 'cache': removed {removed_cache} header DB file(s) from "
                f"{cache_dir} and {removed_temp} imageheader cache file(s) from {temp_dir}"
            )
            print(
                f"Removed {total_removed} cached header file(s) "
                f"({removed_cache} from {cache_dir}, {removed_temp} from {temp_dir})"
            )
            return

        if reset == "all":
            target = _validate_reset_all_target(cfg)
            log.warning(f"Reset 'all': removing output folder {target}")
            remove_directory(str(target))
            return

        if reset == "progress":
            temp_dir = _validate_reset_temp_dir(cfg)
            # Resetting would reuse the products of another version on disk
            check_status_version(str(temp_dir / "pipeline_status.p"))
            paths_remove = (
                [
                    entry
                    for entry in temp_dir.iterdir()
                    if entry.is_file()
                    and not fnmatch.fnmatch(entry.name, "pipeline_*.log*")
                ]
                if temp_dir.is_dir()
                else []
            )
            log.warning(
                f"Reset 'progress': removing {len(paths_remove)} file(s) from "
                f"{temp_dir} (pipeline logs kept)"
            )
            for entry in paths_remove:
                try:
                    entry.unlink()
                except FileNotFoundError:
                    pass
            return 0

    pipeline = Pipeline(setup=setup, **setup_overrides)
    _set_console_title(pipeline.setup.name)

    if dry_run:
        print(f"Setup '{pipeline.setup.name}' validated successfully.")
        return 0

    if refresh:
        pipeline.refresh_photometry()
        return 0

    if check_refresh:
        from vircampype.tools.refreshcheck import check_refresh as compare

        problems = compare(pipeline, reference=check_refresh)
        for problem in problems:
            log.error(problem)
            print(problem)
        print(
            f"Refresh check {pipeline.setup.name}: "
            + (f"{len(problems)} deviation(s)" if problems else "OK")
        )
        return 1 if problems else 0

    if "calibration" in pipeline.setup.name.lower():
        pipeline.process_calibration()
    else:
        pipeline.process_science()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args, extra = _parse_args(argv)

    try:
        if args.sort:
            _run_sort(args.sort)
            return 0

        if args.reset and (args.refresh_photometry or args.check_refresh):
            raise SystemExit("--reset cannot be combined with a photometry refresh")
        if args.refresh_photometry and args.check_refresh:
            raise SystemExit("Run --refresh-photometry and --check-refresh separately")
        status = _run_pipeline(
            setup=args.setup,
            reset=args.reset,
            dry_run=args.dry_run,
            refresh=args.refresh_photometry,
            check_refresh=args.check_refresh,
            **_parse_setup_overrides(extra),
        )
        return status or 0
    except Exception:
        # Stop the progress bar for a clean traceback, log once at CRITICAL,
        # then re-raise to keep the non-zero exit the cluster contract needs.
        from vircampype.pipeline.progress import stop_progress

        stop_progress()
        logging.getLogger("vircampype").critical(
            "Unhandled exception; pipeline run aborting", exc_info=True
        )
        raise
    finally:
        from vircampype.pipeline.progress import stop_progress

        stop_progress()


if __name__ == "__main__":
    raise SystemExit(main())

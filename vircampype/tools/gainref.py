"""Tile gain at SExtractor's reference weight (GAINREF).

With MAP_WEIGHT, RESCALE_WEIGHTS=Y and WEIGHT_GAIN=Y SExtractor uses the local gain
GAIN * W / R, with the reference weight R = (SEXMWSCL / SEXBKDEV)^2. SWarp writes the
tile GAIN at the densest overlap, so SExtractor needs the gain at R instead:
GAINREF = K * R, with K the gain per unit weight, the median over covered pixels of
r * EXPMAP / WEIGHT (r: gain per second of exposure of the input pawprints).
"""

import os
import re

import numpy as np
from astropy.io import fits

from vircampype.pipeline.errors import PipelineValueError
from vircampype.tools.astromatic import sextractor2imagehdr

__all__ = [
    "GAINREF_COMMENT",
    "check_catalog_gain",
    "gain_per_second",
    "gain_per_weight",
    "positive_card",
    "reference_weight",
    "sextractor_options",
]

GAINREF_COMMENT = "Gain at SExtractor reference weight (e-/ADU)"


def _positive(value, what: str, path: str) -> float:
    """value as a finite positive float; raises naming the file otherwise."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise PipelineValueError(f"Invalid {what} ({value!r}) in {path}")
    if not np.isfinite(value) or value <= 0:
        raise PipelineValueError(
            f"Non-positive or non-finite {what} ({value}) in {path}"
        )
    return value


def positive_card(header: fits.Header, key: str, path: str) -> float:
    """Header card as a finite positive float; raises naming the file otherwise."""
    if key not in header:
        raise PipelineValueError(f"{key} missing in {path}")
    return _positive(header[key], key, path)


def _image_header(path_catalog: str) -> fits.Header:
    """Image header of the first extension of a SExtractor LDAC catalog."""
    if not os.path.isfile(path_catalog):
        raise PipelineValueError(f"SExtractor catalog not found: {path_catalog}")
    headers = sextractor2imagehdr(path_catalog)
    if not headers:
        raise PipelineValueError(
            f"No image header in SExtractor catalog {path_catalog}"
        )
    return headers[0]


def gain_per_second(
    paths: list[str],
    headers_primary: list[fits.Header],
    headers_data: list[list[fits.Header]],
    key_gain: str,
    key_dit: str,
    key_ndit: str,
) -> float:
    """Median GAIN / (DIT * NDIT) over all detector HDUs of the resampled pawprints.

    GAIN comes from each data header, DIT and NDIT from the primary header. Raises on
    a missing or non-positive value, naming the file.
    """
    rates = []
    for path, primary, data in zip(paths, headers_primary, headers_data, strict=True):
        texp = _positive(primary.get(key_dit), key_dit, path) * _positive(
            primary.get(key_ndit), key_ndit, path
        )
        for header in data:
            rates.append(_positive(header.get(key_gain), key_gain, path) / texp)
    if not rates:
        raise PipelineValueError("No resampled pawprint headers for the tile gain")
    return float(np.median(rates))


def gain_per_weight(
    path_expmap: str, path_weight: str, rate: float, step: int = 4
) -> float:
    """K: median of rate * EXPMAP / WEIGHT over pixels with finite WEIGHT > 0.

    The maps are sampled every ``step`` pixels along both axes.
    """
    for path in (path_expmap, path_weight):
        if not os.path.isfile(path):
            raise PipelineValueError(f"Tile gain: {path} not found")
    with (
        fits.open(path_expmap, memmap=True) as hdul_exp,
        fits.open(path_weight, memmap=True) as hdul_wei,
    ):
        expmap, weight = hdul_exp[0].data, hdul_wei[0].data
        if expmap is None or weight is None or expmap.shape != weight.shape:
            raise PipelineValueError(
                f"Exposure map {path_expmap} and weight {path_weight} are missing or "
                "differ in shape"
            )
        expmap = np.asarray(expmap[::step, ::step], dtype=np.float64)
        weight = np.asarray(weight[::step, ::step], dtype=np.float64)
    valid = np.isfinite(weight) & (weight > 0)
    if not valid.any():
        raise PipelineValueError(
            f"No pixel with finite positive weight in {path_weight}"
        )
    k = float(np.median(rate * expmap[valid] / weight[valid]))
    return _positive(k, "gain per unit weight K", path_expmap)


def reference_weight(path_catalog: str) -> float:
    """R = (SEXMWSCL / SEXBKDEV)^2 from the image header of a SExtractor LDAC catalog."""
    header = _image_header(path_catalog)
    scale = positive_card(header, "SEXMWSCL", path_catalog)
    sigma = positive_card(header, "SEXBKDEV", path_catalog)
    return (scale / sigma) ** 2


def check_catalog_gain(
    path_catalog: str, gainref: float, dependents: list[str] | tuple = ()
) -> None:
    """Raise unless the gain SExtractor used for a catalog (SEXGAIN) equals gainref.

    The error names the catalog and every existing file of ``dependents`` (the
    products derived from it), all of which must be deleted before a rerun.
    """
    stale = [path_catalog] + [p for p in dependents if os.path.isfile(p)]
    advice = f"delete {', '.join(stale)} and rerun"
    try:
        sexgain = positive_card(_image_header(path_catalog), "SEXGAIN", path_catalog)
    except PipelineValueError as e:
        raise PipelineValueError(f"{e}: {advice}") from e
    if not np.isclose(sexgain, gainref, rtol=1e-6, atol=0):
        raise PipelineValueError(
            f"{path_catalog} was extracted with gain {sexgain}, the tile GAINREF is "
            f"{gainref}: {advice}"
        )


def sextractor_options(cmd: str) -> dict[str, str]:
    """'-KEY value' pairs of a SExtractor command (the last value of a repeated key)."""
    tokens = cmd.split()
    return {
        tok[1:]: tokens[i + 1]
        for i, tok in enumerate(tokens[:-1])
        if re.fullmatch(r"-[A-Z_]+", tok)
    }

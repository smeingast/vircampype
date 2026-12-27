"""Vendored crowdsource: iterative PSF photometry of crowded fields.

Source: https://github.com/schlafly/crowdsource, commit ``UPSTREAM``, MIT license
(see LICENSE). Only the modules needed for ``fit_im`` are here: crowdsource_base.py,
psf.py and galconv.py. They are kept as upstream wrote them, do not reformat them.

Changes, all in crowdsource_base.py and each marked with a ``vircampype`` comment:

- Patch 1 (``fit_im``, lines 1295-1297): the S/N that decides which sources are removed
  between iterations uses the flux error of the unit PSF. Upstream computed it from the
  PSF times flux, so the number of removed sources depended on the image units.
- Patch 2 (``build_sparse_matrix``, lines 475-476): sources found in the current
  iteration (flux guess 0) keep their position-derivative columns. Upstream multiplied
  them by 0, so sources from the last detection pass stayed on integer pixels.
- Imports (lines 22 and 1589): psf and galconv are imported from this package.

After an update of upstream, check again what vircampype replaces or calls inside it: the
functions exchanged during a fit in ``psffit.crowdsource_hooks`` (``get_sizes``,
``peakfind``, ``psfvalsharpcut``) and ``compute_stats``, called in ``psfrows.py``.

``SHA256`` holds the hashes of the files as committed here (tests/test_crowdsource.py),
so an edit cannot go unnoticed. Unused parts of the files need modules that are not
vendored (basisspline, util_efs).
"""

UPSTREAM = "e648ee9b7a5d80701788efdbe88a58de8af72910"
CSCOMMIT = f"{UPSTREAM[:7]}+2 patches"  # header card of the products
SHA256 = {
    "LICENSE": "c0548f0412ee2ca4aeb5fa4e56a798b76c93d5be09118e3c35baac696d414885",
    "crowdsource_base.py": "16363d1990151f4d8e5d6cd64ecb98ce544ef7493e9aa4dab1be4ccf481f6963",
    "galconv.py": "c5404af327780247a082dd763be4143e5d60096a4eaf4b1301acc70533d1f580",
    "psf.py": "dc1cedc6fafb480aaf2249318bef5d1cc5fac4eead7c764260bc099ca82a3b26",
}

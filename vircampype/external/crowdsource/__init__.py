"""Vendored crowdsource: iterative PSF photometry of crowded fields.

Source: https://github.com/schlafly/crowdsource, commit ``UPSTREAM``, MIT license
(see LICENSE). Only the modules needed for ``fit_im`` are here: crowdsource_base.py,
psf.py and galconv.py. They are kept as upstream wrote them, do not reformat them.

Changes, all in crowdsource_base.py and each marked with a ``vircampype`` comment:

- Patch 1 (``fit_im``, lines 1312-1314): the S/N that decides which sources are removed
  between iterations uses the flux error of the unit PSF. Upstream computed it from the
  PSF times flux, so the number of removed sources depended on the image units.
- Patch 2 (``build_sparse_matrix``, lines 479-480): sources found in the current
  iteration (flux guess 0) keep their position-derivative columns. Upstream multiplied
  them by 0, so sources from the last detection pass stayed on integer pixels.
- Patch 3 (``peakfind``, lines 206 and 211-226): one band is used as it is, not averaged.
  Upstream weighted the PSF of the sharpness test with the median inverse variance, so it
  became NaN and every source was lost where more than half of the pixels have weight 0,
  and it raised zero weights to 1e-15, so masked pixels did not count as masked. The
  lines of upstream for more bands are the same, one level deeper. A PSF with the
  attribute ``detection`` brings the PSF with which peaks are found.
- Patch 5 (``fit_im``, lines 1064 and 1093): the history of the iterations does not keep the
  two significance images of every pass, but whether the pass found few new sources.
- Patch 6 (``fit_im``, line 1057): no peak on a masked pixel in the first pass either.
  Upstream took all of them as sources, several per saturated star.
- Patch 7 (``sky_im``, line 885): an image without 20 good pixels in any bin of the sky is
  an error. Upstream printed a line and took the median of the image, masked pixels
  included.
- Patch 8 (``sky_im``, lines 888-889): the sky of a bin belongs to the center of its
  pixels. Upstream placed it half a pixel farther.
- Patch 9 (``fit_im``, lines 1149-1151): model and sky model of a region without a source
  are 0. Upstream kept those of the last pass that had one.
- Patch 10 (``fit_im``, lines 972, 1028, 1077-1087, 1105, 1230-1238, 1304-1309, 1329-1334,
  1356, 1383 and 1410; ``get_sizes``, lines 902 and 927-928): every star of ``blist`` is one
  source that keeps its row in the list (``listed``, -1 for a peak; also a column of the
  result). It has the largest stamp, stays within ``maxmove`` px of its position in the
  list, and wins against a source within 1 px. It is removed if its flux is not positive,
  or if a listed star with more flux is within 1 px. If a flux is not positive in the last
  pass, the star is taken out of the model (right for one region, ``ntilex`` = ``ntiley`` =
  1) and that pass is done again; ``passes`` in the result counts all of them. Upstream
  knew a listed star by its position (5 px), and kept every source with a flux above 1e5 in
  units of the image. Its function ``add_bright_stars`` is not used any more and removed.
- Imports (lines 22 and 1607): psf and galconv are imported from this package.

There is no patch 4 any more: it stopped the fit above ``maxstars``, but the memory limit
of ``psffit.stamp_sizes`` comes first and counts the stamps too.

After an update of upstream, check again what vircampype replaces inside it:
``get_sizes``, exchanged during a fit in ``psffit.stamp_sizes``.

``SHA256`` holds the hashes of the files as committed here (tests/test_crowdsource.py),
so an edit cannot go unnoticed. Unused parts of the files need modules that are not
vendored (basisspline, util_efs).
"""

UPSTREAM = "e648ee9b7a5d80701788efdbe88a58de8af72910"
CSCOMMIT = f"{UPSTREAM[:7]}+9 patches"  # header card of the products
SHA256 = {
    "LICENSE": "c0548f0412ee2ca4aeb5fa4e56a798b76c93d5be09118e3c35baac696d414885",
    "crowdsource_base.py": "366fecbb07c19351954287a98ad96c958f87fcabf023eeb0ae3713ae1520ab53",
    "galconv.py": "c5404af327780247a082dd763be4143e5d60096a4eaf4b1301acc70533d1f580",
    "psf.py": "dc1cedc6fafb480aaf2249318bef5d1cc5fac4eead7c764260bc099ca82a3b26",
}

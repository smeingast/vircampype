"""Vendored crowdsource: iterative PSF photometry of crowded fields.

Source: https://github.com/schlafly/crowdsource, commit ``UPSTREAM``, MIT license
(see LICENSE). Only the modules needed for ``fit_im`` are here: crowdsource_base.py,
psf.py and galconv.py. They are kept as upstream wrote them, do not reformat them.

Changes, all in crowdsource_base.py and each marked with a ``vircampype`` comment:

- Patch 1 (``fit_im``, lines 1306-1308): the S/N that decides which sources are removed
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
- Patch 4 (``fit_im``, lines 971 and 1101-1105): more than ``maxstars`` sources before
  pruning raise ``MaxStarsError`` before their matrix is allocated. Upstream fitted them,
  stopped looking for more and did not report it.
- Patch 5 (``fit_im``, lines 1071 and 1103): the history of the iterations does not keep the
  two significance images of every pass, but whether the pass found few new sources.
- Patch 6 (``fit_im``, lines 1064 and 1085-1088): no peak on a masked pixel in the first
  pass either, and a star of ``blist`` replaces the peaks within 5 px. Upstream took all
  peaks on masked pixels as sources, several per saturated star, and left out the star of
  the list if one of them was near.
- Patch 7 (``sky_im``, line 885): an image without 20 good pixels in any bin of the sky is
  an error. Upstream printed a line and took the median of the image, masked pixels
  included.
- Patch 8 (``sky_im``, lines 888-889): the sky of a bin belongs to the center of its
  pixels. Upstream placed it half a pixel farther.
- Patch 9 (``fit_im``, lines 1158-1160): model and sky model of a region without a source
  are 0. Upstream kept those of the last pass that had one.
- Imports (lines 22 and 1600): psf and galconv are imported from this package.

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
    "crowdsource_base.py": "6b8ac4d6245f60f670035a30bee5f028ef5e5161ea70b890948dbd3097ebbab8",
    "galconv.py": "c5404af327780247a082dd763be4143e5d60096a4eaf4b1301acc70533d1f580",
    "psf.py": "dc1cedc6fafb480aaf2249318bef5d1cc5fac4eead7c764260bc099ca82a3b26",
}

"""The PSF catalog as a product: archive. No mocks, real files and steps."""

import os
import shutil
import tempfile
import unittest

import numpy as np
from astropy.io import fits

from tests.test_cube import make_test_setup
from tests.test_psffit import SmallTile
from vircampype.pipeline.main import Pipeline
from vircampype.pipeline.status import PipelineStatus
from vircampype.tools import psffit, psfmix
from vircampype.tools.psfinputs import psf_inputs


def make_pipeline(setup) -> Pipeline:
    """As ``Pipeline(setup)``, without the test of SExtractor."""
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.setup, pipeline.status = setup, PipelineStatus()
    pipeline.path_status = os.path.join(setup.folders["temp"], "status.p")
    return pipeline


class ProductCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.setup = make_test_setup(
            tmp.name, name="T", build_psf_photometry=True, silent=True
        )
        self.pipeline = make_pipeline(self.setup)


@unittest.skipIf(shutil.which("fpack") is None, "fpack not available")
class TestArchive(ProductCase):
    def test_rebuild_after_archive(self):
        """Everything the fit reads is there as it was. Other images are compressed."""
        setup = self.setup
        tile = SmallTile(setup.folders["tile"])
        self.addCleanup(psfmix._close_weights)
        for path in (setup.path_coadd, setup.path_coadd_weight):
            fits.setval(path, "PRODCATG", value="SCIENCE.IMAGE")
        other = tile.path("T.astrms1.fits")
        fits.writeto(other, np.zeros((64, 64), "f4"))
        self.pipeline.archive()
        self.assertFalse(os.path.exists(other))
        self.assertTrue(os.path.exists(f"{other}.fz"))

        mix = psfmix.read_mix(setup.path_coadd_psfmix, setup.path_coadd)
        inputs = psf_inputs(setup.path_coadd, [], stacks=mix.stacks)
        psffit.TileFit(inputs, setup.path_coadd_background, mix, n_workers=1)
        mjd, exptime = psffit._epochs(setup.path_coadd, [280.0], [-37.0])
        self.assertEqual((mjd[0], exptime[0]), (58000.5, 60))


if __name__ == "__main__":
    unittest.main()

"""The PSF catalog as a product: sealing, refresh, its check, the check of a resumed
run, archive. Real files and steps."""

import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

import vircampype
from tests.test_cube import make_test_setup
from tests.test_psfcatalog import Files
from tests.test_psffit import SmallTile
from tests.test_refresh import _add_error_model
from tests.test_sdpcheck import make_products
from vircampype.pipeline.errors import (
    PipelineError,
    PipelineFileNotFoundError,
    PipelineValueError,
)
from vircampype.pipeline.main import Pipeline
from vircampype.pipeline.status import PipelineStatus
from vircampype.tools import psffit, psfmix, refreshcheck
from vircampype.tools.productmeta import set_cards
from vircampype.tools.psfcatalog import refresh_catalog
from vircampype.tools.psfinputs import psf_inputs
from vircampype.tools.sdpcheck import verify_checksums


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
        self.tmp = tmp.name
        self.setup = make_test_setup(
            tmp.name, name="T", build_psf_photometry=True, silent=True
        )
        self.pipeline = make_pipeline(self.setup)


class CatalogCase(ProductCase):
    """The products of a tile run, with a small PSF catalog. The fit is not made: its
    rows are those of ``Files``, and the kept file is a file of any content."""

    def setUp(self):
        super().setUp()
        setup = self.setup
        setup.photometric_error_floor = setup.psf_photometric_error_floor = 0.01
        paths = make_products(setup.folders["tile"], name="T", final=False)
        _add_error_model(paths["sources"])
        set_cards(paths["tile"], [("BACKSIG", 5.0, "")])
        self.path = setup.path_coadd_psf_sources
        self.write_mix(1.0)
        folder = os.path.join(self.tmp, "fit")
        os.makedirs(folder)
        files = Files(folder)
        files.inputs = replace(files.inputs, path_tile=setup.path_coadd)
        # the bright star next to row 6 is there on the grid of this tile, too
        ra, dec = WCS(fits.getheader(setup.path_coadd)).all_pix2world(300, 251.9, 0)
        star = SkyCoord([ra], [dec], unit="deg")
        files.reference = replace(files.reference, bright_sky=star)
        rows = files.fitted()
        rows["FLUX"][2] = 53.7  # S/N 5.02: C with the floor 0.01, D with 0.07
        mix_id = psfmix.mix_id(setup.path_coadd_psfmix)
        files.write(self.path, files.build(rows, 0.01), 0.01, mix_id)
        self.write_qc(PROV1="T.fits", PSFMIXID=mix_id)

    def write_qc(self, n: int | None = 7, **cards) -> None:
        """Of the file of the plots only the cards and the number of rows count here."""
        hdus = [fits.PrimaryHDU(header=fits.Header(cards))]
        if n is not None:
            hdus.append(fits.BinTableHDU(Table({"SHARE": np.zeros(n)}), name="ROWS"))
        fits.HDUList(hdus).writeto(self.setup.path_coadd_psf_qc, overwrite=True)

    def write_mix(self, value: float) -> None:
        data = np.full((4, 4), value, "f4")
        path = self.setup.path_coadd_psfmix
        header = fits.Header({"MIXVERS": psfmix.MIX_VERSION})
        fits.writeto(path, data, header, overwrite=True, checksum=True)

    def content(self) -> list:
        """Cards (without those of the sealing) and data of every HDU, and the size."""
        sealing = ("CHECKSUM", "DATASUM", "DATE")
        out = [os.path.getsize(self.path)]
        with fits.open(self.path) as f:
            for k, hdu in enumerate(f):
                cards = [tuple(c) for c in hdu.header.cards if c.keyword not in sealing]
                data = None if hdu.data is None else hdu.data.tobytes()
                out.append((cards, f.fileinfo(k)["datLoc"], data))
        return out


class TestSealing(CatalogCase):
    def test_sealed_with_the_products(self):
        before = self.content()
        self.pipeline.finalize_products()
        primary, table = (fits.getheader(self.path, k) for k in range(2))
        for header in (primary, table):
            self.assertTrue({"CHECKSUM", "DATASUM"} <= set(header))
        self.assertEqual(verify_checksums(self.path), [])
        self.assertIn("DATE", primary)
        version = f"vircampype v{vircampype.__version__}"
        self.assertEqual(primary["PROCSOFT"], version)
        self.assertNotIn("PRODCATG", primary)
        with fits.open(self.path) as f:
            self.assertEqual(f[1].data.tobytes(), before[2][2])
            self.assertEqual(f.fileinfo(1)["datLoc"], before[2][1])

    def test_damaged_or_missing(self):
        """Not sealed again over wrong data."""
        self.pipeline.finalize_products()
        with fits.open(self.path) as f:
            start = f.fileinfo(1)["datLoc"]
        with open(self.path, "r+b") as f:
            f.seek(start)
            f.write(b"Z")
        with self.assertRaisesRegex(PipelineError, "psf.sources.fits.*DATASUM"):
            self.pipeline.finalize_products()
        os.remove(self.path)
        with self.assertRaisesRegex(PipelineError, "psf.sources.fits: cannot be read"):
            self.pipeline.finalize_products()


class TestRefresh(CatalogCase):
    def setUp(self):
        super().setUp()
        self.pipeline.finalize_products()
        self.old = os.path.join(self.tmp, "old")
        shutil.copytree(self.setup.folders["object"], self.old)

    def refresh(self, floor: float) -> None:
        """As ``refresh_photometry`` does with the PSF catalog."""
        self.setup.psf_photometric_error_floor = floor
        refresh_catalog(self.path, floor)
        self.pipeline.finalize_products()

    def check(self) -> list[str]:
        """``--check-refresh``; the calibrated tables do not exist here."""
        with patch.object(refreshcheck, "_photzper_problems", return_value=[]):
            return refreshcheck.check_refresh(self.pipeline, self.old)

    def test_another_floor_and_back(self):
        """The same data, cards and values, and checksums that are right, with every
        supported astropy."""
        before = self.content()
        for floor, letters in ((0.07, "AADXXEH"), (0.01, "AACXXEH")):
            self.refresh(floor)
            self.assertEqual(verify_checksums(self.path), [])
            self.assertEqual(self.check(), [])
            with fits.open(self.path) as f:
                self.assertEqual(f[0].header["PHOTIERR"], floor)
                self.assertEqual("".join(f[1].data["QFLG"]), letters)
                self.assertTrue(all("DATASUM" in hdu.header for hdu in f))
            (self.assertNotEqual if floor == 0.07 else self.assertEqual)(
                self.content(), before
            )

    def test_check_of_the_refresh(self):
        """Every change that a refresh must not make, and a wrong error or grade."""
        self.refresh(0.07)
        good = os.path.join(self.tmp, "good.fits")
        shutil.copyfile(self.path, good)
        for column, row, value, message in (
            ("MAG", 0, 9.0, "column MAG changed"),
            ("HALO", 1, 0.5, "column HALO changed"),
            ("MAGERR", 0, 0.08, "1 MAGERR values do not follow from SNR"),
            ("QFLG", 0, "B", "1 QFLG values not as expected"),
            ("QFLG", 6, "D", "1 QFLG values not as expected"),  # was H
            ("PHOTIERR", 0, 0.05, "PHOTIERR 0.05, expected 0.07"),
            ("PSFZP", 1, 24.0, r"header changed \(PSFZP\)"),
        ):
            with self.subTest(column=column, row=row):
                shutil.copyfile(good, self.path)
                if column in ("PHOTIERR", "PSFZP"):  # row: HDU
                    set_cards(self.path, [(column, value, "")], hdu=row)
                else:
                    with fits.open(self.path, mode="update") as f:
                        f[1].data[column][row] = value
                        for key in ("CHECKSUM", "DATASUM"):
                            f[1].header.remove(key)
                found = [p for p in self.check() if "psf.sources" in p]
                self.assertRegex("; ".join(found), message)
        # the next float32: no tolerance, a grade cannot hide in it
        shutil.copyfile(good, self.path)
        with fits.open(self.path, mode="update") as f:
            err = f[1].data["MAGERR"]
            err[0] = np.nextafter(err[0], np.float32(1))
            for key in ("CHECKSUM", "DATASUM"):
                f[1].header.remove(key)
        self.assertRegex("; ".join(self.check()), "1 MAGERR values do not follow")
        # not sealed, and missing
        shutil.copyfile(good, self.path)
        set_cards(self.path, [("PSFZP", fits.getheader(good, 1)["PSFZP"], "")], hdu=1)
        self.assertRegex("; ".join(self.check()), "psf.sources.fits: not sealed")
        os.remove(self.path)
        self.assertRegex("; ".join(self.check()), "psf.sources.fits: missing")
        shutil.copyfile(good, self.path)
        self.assertEqual(self.check(), [])
        self.setup.psf_photometric_error_floor = None  # default in H: 0.014
        self.assertRegex("; ".join(self.check()), "PHOTIERR 0.07, expected 0.014")


class TestResume(CatalogCase):
    def setUp(self):
        super().setUp()
        self.pipeline.status.psf_photometry_tile = True

    def assertStopped(self, error, message: str) -> None:
        """A resumed run stops before all steps."""
        with self.assertRaisesRegex(error, message):
            Pipeline.process_science.__wrapped__(self.pipeline)

    def test_finished_catalog(self):
        self.pipeline.check_psf_catalog()
        self.pipeline.finalize_products()
        self.pipeline.check_psf_catalog()

    def test_source_list_under_its_name(self):
        shutil.copyfile(self.setup.path_coadd_sources, self.path)
        self.assertStopped(PipelineValueError, "psf.sources.fits: .*other columns")

    def test_catalog_of_something_else(self):
        for card, hdu, value, message in (
            ("PROV1", 0, "other.fits", "other tile"),
            ("PSFERRV", 1, 4, "other error model"),
            ("PSFMIXID", 1, "b" * 64, "other PSF mix"),
        ):
            with self.subTest(card=card):
                old = fits.getheader(self.path, hdu)[card]
                set_cards(self.path, [(card, value, "")], hdu=hdu)
                self.assertStopped(PipelineValueError, f"{message}.*reset the run")
                set_cards(self.path, [(card, old, "")], hdu=hdu)
        self.pipeline.check_psf_catalog()
        self.write_mix(2.0)  # the kept file was made again
        self.assertStopped(PipelineValueError, "other PSF mix")

    def test_catalog_of_an_older_version(self):
        """Made with the PSF of the stacks: refused by a run and by a refresh."""
        with fits.open(self.setup.path_coadd_psfmix, mode="update") as f:
            del f[0].header["MIXVERS"]
        message = "psfmix.fits: is of an older version: reset the run from 'tile'"
        self.assertStopped(PipelineValueError, message)
        self.pipeline.status.public_catalog = True
        self.pipeline.status.qc_psf_photometry_tile = True
        with self.assertRaisesRegex(PipelineValueError, message):
            self.pipeline.refresh_photometry()

    def test_missing_catalog(self):
        os.remove(self.path)
        self.assertStopped(PipelineFileNotFoundError, "psf.sources.fits")
        self.pipeline.status.psf_photometry_tile = False  # not made yet
        self.pipeline.check_psf_catalog()

    def test_file_of_the_plots(self):
        """Missing or of another fit: found at the start, not by a plot or a refresh."""
        mix_id = psfmix.mix_id(self.setup.path_coadd_psfmix)
        for cards, message in (
            ({"PROV1": "other.fits", "PSFMIXID": mix_id}, "qc.fits of another tile"),
            ({"PROV1": "T.fits", "PSFMIXID": "b" * 64}, "qc.fits of another PSF mix"),
            ({"PROV1": "T.fits"}, "qc.fits of another PSF mix"),
        ):
            self.write_qc(**cards)
            self.assertStopped(PipelineValueError, f"{message}.*reset the run")
        for n in (6, None):  # of a fit with other rows, or without its table
            self.write_qc(n, PROV1="T.fits", PSFMIXID=mix_id)
            self.assertStopped(PipelineValueError, "qc.fits of another number of rows")
        os.remove(self.setup.path_coadd_psf_qc)
        self.assertStopped(PipelineValueError, "no T.psf.qc.fits.*reset the run")

    def test_damaged_catalog(self):
        self.pipeline.finalize_products()
        with fits.open(self.path) as f:
            start = f.fileinfo(1)["datLoc"]
        with open(self.path, "r+b") as f:
            f.seek(start)
            f.write(b"Z")
        self.assertStopped(PipelineValueError, "psf.sources.fits.*DATASUM does not")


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
        inputs = psf_inputs(setup.path_coadd, detectors=mix.detectors)
        psffit.TileFit(inputs, setup.path_coadd_background, mix, n_workers=1)
        mjd, exptime = psffit._epochs(setup.path_coadd, [280.0], [-37.0])
        self.assertEqual((mjd[0], exptime[0]), (58000.5, 60))


if __name__ == "__main__":
    unittest.main()

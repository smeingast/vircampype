"""Photometry refresh of a finished run (3.3.1): PHOTZPER, software stamp, check."""

import os
import shutil
import tempfile
import types
import unittest
import unittest.mock

import numpy as np
from astropy.io import fits

import vircampype
from tests.test_productmeta import product_list
from tests.test_sdpcheck import make_products
from vircampype.fits.tables.sextractor import PhotometricCalibratedSextractorCatalogs
from vircampype.pipeline.errors import PipelineValueError
from vircampype.pipeline.main import Pipeline
from vircampype.tools import productmeta
from vircampype.tools.productmeta import finalize_files, set_cards, software_cards
from vircampype.tools.refreshcheck import compare_products
from vircampype.tools.tabletools import quality_grade

FLOOR_OLD, FLOOR_NEW = 0.010, 0.007
# A (bright, floor dominated), B -> A with the lower floor, X (unusable)
MAGERR_OLD = np.array([0.0101, 0.10860, 0.25], dtype=np.float32)
CFLG = np.array([False, False, True])


def _new_magerr(magerr_old):
    old = magerr_old.astype(float)
    return np.sqrt(old**2 - FLOOR_OLD**2 + FLOOR_NEW**2).astype(np.float32)


def _add_error_model(path: str) -> None:
    """Give the fixture source list MAGERR, CFLG and QFLG columns and PHOTIERR."""
    with fits.open(path) as hdul:
        primary, old = hdul[0].header, hdul[1]
        columns = [
            fits.Column(name=c.name, format=c.format, array=old.data[c.name])
            for c in old.columns
        ]
        n_old = len(columns)
        columns += [
            fits.Column(name="MAGERR", format="E", array=MAGERR_OLD),
            fits.Column(name="CFLG", format="L", array=CFLG),
            fits.Column(
                name="QFLG", format="1A", array=quality_grade(MAGERR_OLD, CFLG)
            ),
        ]
        table = fits.BinTableHDU.from_columns(columns)
        for card in old.header.cards:
            if card.keyword.startswith(("TUNIT", "TUCD", "TCOMM")) or (
                card.keyword not in table.header and not card.is_blank
            ):
                table.header[card.keyword] = card.value
        for index, (unit, ucd, comment) in enumerate(
            (
                ("mag", "stat.error;phot.mag", "Magnitude error"),
                ("", "meta.code", "Unusable measurement"),
                ("", "meta.code.qual", "Quality grade"),
            ),
            start=n_old + 1,
        ):
            table.header[f"TUNIT{index}"] = unit
            table.header[f"TUCD{index}"] = ucd
            table.header[f"TCOMM{index}"] = comment
        primary = fits.Header([c for c in primary.cards if not c.is_blank])
        primary["PHOTIERR"] = FLOOR_OLD
        hdus = [fits.PrimaryHDU(header=primary), table]
    hdul = fits.HDUList(hdus)
    for hdu in hdul:
        for _ in range(36):
            hdu.header.append(fits.Card(), end=True)
    hdul.writeto(path, overwrite=True)
    # An in-place data edit makes astropy >= 8 move the TUNITn cards: do one now,
    # so that the reference already has the card order _refresh leaves
    with fits.open(path, mode="update") as hdul:
        hdul[1].data["MAGERR"][:] = MAGERR_OLD


def _refresh(paths: dict, photzper: float = 0.015, magerr=None, qflg=None) -> None:
    """What refresh_photometry writes: PHOTZPER, source list error model, seal."""
    card = [("PHOTZPER", photzper, "Uncertainty of PHOTZP (mag)")]
    set_cards(paths["tile"], card, hdu=0)
    for stack in paths["stacks"]:
        for hdu in range(1, 17):
            set_cards(stack, card, hdu=hdu)
    set_cards(paths["sources"], [("PHOTIERR", FLOOR_NEW, "Internal error")], hdu=0)
    set_cards(paths["sources"], card, hdu=1)
    with fits.open(paths["sources"], mode="update") as hdul:
        data = hdul[1].data
        new = _new_magerr(data["MAGERR"]) if magerr is None else magerr
        data["MAGERR"][:] = new
        data["QFLG"][:] = quality_grade(new, data["CFLG"]) if qflg is None else qflg
    finalize_files(product_list(paths))


class TestSoftwareCards(unittest.TestCase):
    def test_original_kept_once(self):
        current = f"vircampype v{vircampype.__version__}"
        with unittest.mock.patch.object(
            productmeta, "vircampype_commit", return_value="b" * 12
        ):
            header = fits.Header(
                {"PROCSOFT": "vircampype v3.3.0", "PROCCOMM": "a" * 12}
            )
            cards = {k: v for k, v, _ in software_cards(header)}
            self.assertEqual(cards["PROCSOFT"], current)
            self.assertEqual(cards["PROCCOMM"], "b" * 12)
            self.assertEqual(cards["ORIGSOFT"], "vircampype v3.3.0")
            self.assertEqual(cards["ORIGCOMM"], "a" * 12)

            # Refreshed again: the original stays, nothing new
            header.update(cards)
            self.assertEqual(
                [k for k, _, _ in software_cards(header)], ["PROCSOFT", "PROCCOMM"]
            )
            # A product of this version gets no original cards
            header = fits.Header({"PROCSOFT": current, "PROCCOMM": "b" * 12})
            self.assertEqual(len(software_cards(header)), 2)


class TestCompareProducts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.old = os.path.join(tmp.name, "old")
        self.new = os.path.join(tmp.name, "new")
        paths = make_products(self.old, final=False)
        _add_error_model(paths["sources"])
        software = [
            ("PROCSOFT", "vircampype v3.3.0", "Reduction software"),
            ("PROCCOMM", "a" * 12, "vircampype git commit"),
        ]
        for path in (paths["tile"], paths["sources"], *paths["stacks"]):
            set_cards(path, software, hdu=0)
        # The reference as sealed by an older version
        with (
            unittest.mock.patch.object(vircampype, "__version__", "3.3.0"),
            unittest.mock.patch.object(
                productmeta, "vircampype_commit", return_value="a" * 12
            ),
        ):
            finalize_files(product_list(paths))
        self.assertNotIn("ORIGSOFT", fits.getheader(paths["tile"]))
        shutil.copytree(self.old, self.new)
        self.paths = self._paths(self.new)

    @staticmethod
    def _paths(folder):
        """The make_products layout under folder."""
        name = "tiny"
        return {
            "tile": os.path.join(folder, f"{name}.fits"),
            "tile_weight": os.path.join(folder, f"{name}.weight.fits"),
            "expmap": os.path.join(folder, f"{name}.expmap.fits"),
            "sources": os.path.join(folder, f"{name}.sources.fits"),
            "stacks": [os.path.join(folder, f"{name}_01.stack.fits")],
            "weights": [os.path.join(folder, f"{name}_01.stack.weight.fits")],
        }

    def compare(self, floor=FLOOR_NEW):
        return compare_products(
            product_list(self.paths), root=self.new, reference=self.old, floor=floor
        )

    def test_refresh_passes(self):
        _refresh(self.paths)
        with self.assertLogs("vircampype.tools.refreshcheck", "INFO") as logs:
            self.assertEqual(self.compare(), [])
        self.assertIn("1 of 3 QFLG changed", logs.output[0])
        for key in ("tile", "sources"):
            primary = fits.getheader(self.paths[key])
            self.assertEqual(
                primary["PROCSOFT"], f"vircampype v{vircampype.__version__}"
            )
            self.assertEqual(primary["ORIGSOFT"], "vircampype v3.3.0")
            self.assertEqual(primary["ORIGCOMM"], "a" * 12)
        data = fits.getdata(self.paths["sources"], 1)
        self.assertEqual(list(np.char.strip(data["QFLG"])), ["A", "A", "X"])

    def test_pixel_change_detected(self):
        with fits.open(self.paths["tile"], mode="update") as hdul:
            hdul[0].data[0, 0] += 1
        _refresh(self.paths)
        problems = self.compare()
        self.assertEqual(len(problems), 1)
        self.assertIn("tiny.fits[0]: DATASUM", problems[0])

    def test_header_change_detected(self):
        card = [("PHOTZP", 25.2, "Zero point")]
        set_cards(self.paths["tile"], card, hdu=0)
        set_cards(self.paths["sources"], card, hdu=1)
        _refresh(self.paths)
        problems = self.compare()
        self.assertTrue(any("header changed (PHOTZP)" in p for p in problems))

    def test_column_change_detected(self):
        with fits.open(self.paths["sources"], mode="update") as hdul:
            hdul[1].data["MAG"][0] += 0.1
        _refresh(self.paths)
        self.assertEqual(
            [p for p in self.compare() if "column" in p],
            ["tiny.sources.fits[1]: column MAG changed"],
        )

    def test_wrong_magerr_and_qflg_detected(self):
        magerr = _new_magerr(MAGERR_OLD)
        magerr[0] = 0.02
        _refresh(self.paths, magerr=magerr, qflg=np.array(["A", "B", "X"]))
        problems = self.compare()
        self.assertTrue(any("1 MAGERR values differ" in p for p in problems))
        self.assertTrue(
            any("1 QFLG values not the MAGERR grade" in p for p in problems)
        )

    def test_other_floor_detected(self):
        _refresh(self.paths)
        problems = self.compare(floor=0.008)
        self.assertTrue(any("PHOTIERR 0.007, expected 0.008" in p for p in problems))
        self.assertTrue(any("MAGERR values differ" in p for p in problems))


class TestWritePhotometricCards(unittest.TestCase):
    def _run(self, present: dict, unchanged):
        catalogs = types.SimpleNamespace(
            paths_full=["cat.fits"],
            iter_data_hdu=[[1]],
            setup=None,
            passband=["H"],
        )
        images = types.SimpleNamespace(
            paths_full=["img.fits"], iter_data_hdu=[[0]], headers_data=[[present]]
        )
        cards = [("PHOTZP", 25.1, ""), ("PHOTZPER", 0.004, ""), ("ABMAGLIM", 21.0, "")]
        cards += [("PSF_FWHM", 0.8, "")]
        module = "vircampype.fits.tables.sextractor"
        with (
            unittest.mock.patch(f"{module}.Table.read"),
            unittest.mock.patch(f"{module}.fits.getheader"),
            unittest.mock.patch(f"{module}.photometric_cards", return_value=cards),
            unittest.mock.patch(f"{module}.set_cards") as set_cards_mock,
        ):
            PhotometricCalibratedSextractorCatalogs.write_photometric_cards(
                catalogs, images, unchanged=unchanged
            )
        return set_cards_mock

    def test_unchanged_cards_pass(self):
        present = fits.Header({"PHOTZP": 25.1, "PHOTZPER": 0.011, "ABMAGLIM": 21.0})
        mock = self._run(present, unchanged=("PHOTZP", "ABMAGLIM"))
        self.assertEqual(mock.call_count, 2)  # data HDU, then FLUXCAL in the primary

    def test_changed_card_raises_before_writing(self):
        present = fits.Header({"PHOTZP": 25.2, "PHOTZPER": 0.011, "ABMAGLIM": 21.0})
        with self.assertRaisesRegex(PipelineValueError, "PHOTZP would change"):
            self._run(present, unchanged=("PHOTZP",))


class TestRefreshPhotometry(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name + "/"

    def _pipeline(self):
        folder = self.folder
        setup = types.SimpleNamespace(
            name="tile",
            build_pawprints=False,
            build_stacks=False,
            build_tile=True,
            build_psf_photometry=False,
            path_coadd=f"{folder}tile.fits",
            path_coadd_psf_sources=f"{folder}tile.psf.sources.fits",
            photometric_error_floor=FLOOR_NEW,
            psf_photometric_error_floor=0.03,
            qc_plots=True,
            folders={"qc": folder, "qc_astrometry": folder, "qc_photometry": folder},
        )
        self.old = [
            f"{folder}tile.sources.fits",
            f"{folder}tile.zp.pdf",
            f"{folder}qc_summary.ecsv",
            f"{folder}tile.sources.fits_astr_refscatter.pdf",
            f"{folder}tile.sources.fits_astr_pixerror1d.pdf",
        ]
        for path in self.old:
            open(path, "w").close()
        catalogs = unittest.mock.Mock()
        catalogs.paths_qc_plots.return_value = [f"{folder}tile.zp.pdf"]
        # Regenerated files must be gone when they are built again
        catalogs.build_public_catalog.side_effect = lambda **_: self.assertFalse(
            os.path.exists(self.old[0])
        )
        pipeline = types.SimpleNamespace(
            setup=setup,
            status=types.SimpleNamespace(
                public_catalog=True,
                psf_photometry_tile=False,
                qc_psf_photometry_tile=False,
            ),
            sources_tile_cal=catalogs,
            tile=types.SimpleNamespace(
                paths_full=[f"{folder}tile.fits"],
                plot_qc_psf_photometry=unittest.mock.Mock(),
            ),
            check_psf_catalog=unittest.mock.Mock(),
            build_qc_summary=unittest.mock.Mock(),
            finalize_products=unittest.mock.Mock(),
        )
        return pipeline, catalogs

    def test_refreshes_tile(self):
        pipeline, catalogs = self._pipeline()
        Pipeline.refresh_photometry(pipeline)
        args, kwargs = catalogs.write_photometric_cards.call_args
        self.assertIs(args[0], pipeline.tile)
        self.assertIn("PHOTZP", kwargs["unchanged"])
        self.assertNotIn("PHOTZPER", kwargs["unchanged"])
        for path in self.old:
            self.assertFalse(os.path.exists(path), path)
        catalogs.plot_qc_phot_zp.assert_called_once()
        catalogs.plot_qc_astrometry_scatter.assert_called_once()
        catalogs.build_public_catalog.assert_called_once_with(
            photerr_internal=FLOOR_NEW, paths_images=pipeline.tile.paths_full
        )
        pipeline.build_qc_summary.assert_called_once_with(force=True)
        pipeline.finalize_products.assert_called_once()

    def test_refreshes_psf_catalog(self):
        """Checked before anything is written, changed after the cards of the tile, its
        plots made again after the source list; refused if it is not finished."""
        pipeline, catalogs = self._pipeline()
        pipeline.setup.build_psf_photometry = True
        for step in ("psf_photometry_tile", "qc_psf_photometry_tile"):
            with self.assertRaisesRegex(PipelineValueError, rf"{step} not"):
                Pipeline.refresh_photometry(pipeline)
            setattr(pipeline.status, step, True)
        catalogs.write_photometric_cards.assert_not_called()
        plot = f"{self.folder}tile.psf.phot.1D.pdf"
        open(plot, "w").close()
        pipeline.tile.plot_qc_psf_photometry.side_effect = lambda: self.assertFalse(
            os.path.exists(plot)
        )
        calls = unittest.mock.Mock()
        calls.attach_mock(pipeline.check_psf_catalog, "check")
        calls.attach_mock(catalogs.write_photometric_cards, "cards")
        calls.attach_mock(catalogs.build_public_catalog, "sources")
        calls.attach_mock(pipeline.tile.plot_qc_psf_photometry, "plots")
        calls.attach_mock(pipeline.finalize_products, "seal")
        with unittest.mock.patch(
            "vircampype.tools.psfcatalog.refresh_catalog", calls.refresh
        ):
            Pipeline.refresh_photometry(pipeline)
        order = ["check", "cards", "refresh", "sources", "plots", "seal"]
        self.assertEqual([c[0] for c in calls.mock_calls], order)
        calls.refresh.assert_called_once_with(
            path=pipeline.setup.path_coadd_psf_sources, floor=0.03
        )

    def test_unfinished_run_refused(self):
        pipeline, catalogs = self._pipeline()
        pipeline.status.public_catalog = False
        with self.assertRaisesRegex(PipelineValueError, "Run not finished"):
            Pipeline.refresh_photometry(pipeline)
        catalogs.write_photometric_cards.assert_not_called()
        self.assertTrue(all(os.path.exists(p) for p in self.old))

    def test_nothing_built_refused(self):
        pipeline, _ = self._pipeline()
        pipeline.setup.build_tile = False
        with self.assertRaisesRegex(PipelineValueError, "no products"):
            Pipeline.refresh_photometry(pipeline)


if __name__ == "__main__":
    unittest.main()

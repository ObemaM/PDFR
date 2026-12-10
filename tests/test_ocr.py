import builtins
import importlib.util
import io
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from rag1.indexer import INDEX_VERSION, index_pdf, prepare_index
from rag1.ocr import OcrExtractor, RapidOcrBackend, _find_tesseract_rus_eng, default_ocr_extractor
from rag1.pipeline import search

HAS_RAPIDOCR = importlib.util.find_spec('rapidocr') is not None
HAS_PILLOW = importlib.util.find_spec('PIL') is not None


def _render_png(text_lines: list[str], *, width: int = 800, height: int = 180) -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)
    font = None
    for candidate in ('C:/Windows/Fonts/arial.ttf', 'C:/Windows/Fonts/DejaVuSans.ttf'):
        if Path(candidate).is_file():
            font = ImageFont.truetype(candidate, 30)
            break
    if font is None:
        font = ImageFont.load_default()
    for idx, line in enumerate(text_lines):
        draw.text((24, 24 + idx * 48), line, fill='black', font=font)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


class FakeOcrBackend:
    def __init__(self, responses: list[str], *, fail_on_call: int | None = None, lang: str = 'rus+eng'):
        self.name = 'fake-ocr'
        self.language = lang
        self.responses = list(responses)
        self.fail_on_call = fail_on_call
        self.calls = 0

    def validate(self) -> None:
        return None

    def recognize_png(self, png_bytes: bytes, *, width: int, height: int) -> str:
        del png_bytes, width, height
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError('Simulated OCR failure')
        return self.responses.pop(0) if self.responses else ''


class OcrIndexingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        prepare_index(self.db)

    def _build_synthetic_pdf(self, path: Path) -> None:
        # Use solid RGB PNG bytes via PyMuPDF pixmap when Pillow isn't installed.
        if HAS_PILLOW:
            mixed_png = _render_png(['Scan code: KESTREL-4082', 'Метод градиентного спуска'])
            scan_png = _render_png(['Image only page: ORION-913', 'Случайный лес и бустинг'])
        else:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 60), False)
            pix.clear_with(240)
            mixed_png = pix.tobytes('png')
            scan_png = pix.tobytes('png')

        with pymupdf.open() as doc:
            # Page 1: mixed native text + raster image
            p1 = doc.new_page()
            p1.insert_text((36, 36), 'Native lecture header line.')
            p1.insert_image(pymupdf.Rect(36, 80, 500, 180), stream=mixed_png)
            # Page 2: image-only scan
            p2 = doc.new_page()
            p2.insert_image(pymupdf.Rect(36, 36, 500, 150), stream=scan_png)
            # Page 3: native text only (no raster images)
            p3 = doc.new_page()
            p3.insert_text((36, 36), 'Plain native page without raster images.')
            doc.save(path)

    def test_mixed_scan_and_native_pages_without_duplicating_native_text_and_toggling_ocr(self):
        pdf = self.root / 'mixed.pdf'
        self._build_synthetic_pdf(pdf)

        # 1) OCR off: page 2 has no native text
        res_off = index_pdf(self.db, pdf, ocr=False)
        self.assertEqual(res_off.page_count, 3)
        self.assertEqual(res_off.ocr_pages, 0)
        self.assertEqual(res_off.pages_without_text, (2,))
        self.assertTrue(res_off.changed)

        # 2) Toggle OCR on: reindexes unchanged PDF, skips page 3 (no raster images)
        backend = FakeOcrBackend(['Raster code ZEBRA-77', 'Scan-only secret FALCON-99'])
        extractor = OcrExtractor(backend=backend)
        res_on = index_pdf(self.db, pdf, ocr=True, ocr_extractor=extractor)
        self.assertTrue(res_on.changed)
        self.assertEqual(res_on.ocr_pages, 2)
        self.assertEqual(backend.calls, 2)
        self.assertEqual(res_on.pages_without_text, ())

        page1_text = self.db.execute(
            'SELECT text FROM chunks WHERE page_number = 1'
        ).fetchone()[0]
        self.assertEqual(page1_text.count('Native lecture header line.'), 1)
        self.assertIn('Raster code ZEBRA-77', page1_text)
        self.assertEqual([h.page_number for h in search(self.db, 'FALCON-99')], [2])

        # 3) Repeat OCR on with same settings -> skipped via SHA-256 + version_tag
        backend2 = FakeOcrBackend(['unused'])
        res_skip = index_pdf(self.db, pdf, ocr=True, ocr_extractor=OcrExtractor(backend=backend2))
        self.assertFalse(res_skip.changed)
        self.assertEqual(backend2.calls, 0)

        # 4) Parameter affecting output (min_side_px) triggers reindex
        backend3 = FakeOcrBackend(['Raster code ZEBRA-77', 'Scan-only secret FALCON-99'])
        res_param = index_pdf(
            self.db,
            pdf,
            ocr=True,
            ocr_extractor=OcrExtractor(backend=backend3, min_side_px=32),
        )
        self.assertTrue(res_param.changed)
        self.assertEqual(backend3.calls, 2)

        # 5) Toggle OCR off again -> reindexes back to INDEX_VERSION without OCR
        res_off_again = index_pdf(self.db, pdf, ocr=False)
        self.assertTrue(res_off_again.changed)
        self.assertEqual(res_off_again.pages_without_text, (2,))
        stored_ver = self.db.execute('SELECT index_version FROM documents').fetchone()[0]
        self.assertEqual(stored_ver, INDEX_VERSION)

    def test_ocr_failure_preserves_previous_index_and_missing_backend_explains_setup(self):
        pdf = self.root / 'mixed.pdf'
        self._build_synthetic_pdf(pdf)
        index_pdf(self.db, pdf, ocr=False)
        before_chunks = self.db.execute('SELECT page_number, text FROM chunks ORDER BY id').fetchall()

        failing_extractor = OcrExtractor(backend=FakeOcrBackend(['ok'], fail_on_call=2))
        with self.assertRaises(RuntimeError):
            index_pdf(self.db, pdf, ocr=True, ocr_extractor=failing_extractor)
        after_chunks = self.db.execute('SELECT page_number, text FROM chunks ORDER BY id').fetchall()
        self.assertEqual(before_chunks, after_chunks)

        real_import = builtins.__import__

        def block_rapidocr(name, globals=None, locals=None, fromlist=(), level=0):
            if name == 'rapidocr' or name.startswith('rapidocr.'):
                raise ModuleNotFoundError("No module named 'rapidocr'", name='rapidocr')
            return real_import(name, globals, locals, fromlist, level)

        with patch('rag1.ocr._find_tesseract_rus_eng', return_value=None), \
             patch('builtins.__import__', side_effect=block_rapidocr):
            extractor = default_ocr_extractor()
            with self.assertRaises(RuntimeError) as ctx:
                extractor.validate()
        self.assertIn('.[ocr]', str(ctx.exception))
        self.assertIn('Tesseract', str(ctx.exception))

    @unittest.skipUnless(HAS_PILLOW, 'требует Pillow для создания JPEG 2000')
    def test_ocr_reads_jpeg2000_with_embedded_alpha_and_an_external_mask(self):
        from PIL import Image, features

        if not features.check_codec('jpg_2000'):
            self.skipTest('Pillow не поддерживает JPEG 2000')

        pdf = self.root / 'transparent.pdf'
        image = Image.new('RGBA', (120, 60), (96, 128, 160, 192))
        encoded = io.BytesIO()
        image.save(encoded, format='JPEG2000')
        mask = io.BytesIO()
        image.getchannel('A').save(mask, format='PNG')

        with pymupdf.open() as document:
            page = document.new_page()
            xref = page.insert_image(
                pymupdf.Rect(36, 36, 276, 156),
                stream=_render_png(['Placeholder'], width=120, height=60),
                mask=mask.getvalue(),
            )
            document.update_stream(xref, encoded.getvalue(), compress=False)
            document.xref_set_key(xref, 'Filter', '/JPXDecode')
            document.xref_set_key(xref, 'SMaskInData', '1')
            document.save(pdf)

        with pymupdf.open(pdf) as document:
            xref, mask_xref = document[0].get_images()[0][:2]
            self.assertGreater(mask_xref, 0)
            self.assertTrue(pymupdf.Pixmap(document, xref).alpha)

        extractor = OcrExtractor(backend=FakeOcrBackend(['Raster reference LYNX-842']))
        result = index_pdf(self.db, pdf, ocr=True, ocr_extractor=extractor)

        self.assertEqual(result.ocr_pages, 1)
        self.assertEqual([hit.page_number for hit in search(self.db, 'LYNX-842')], [1])

    @unittest.skipUnless(HAS_RAPIDOCR and HAS_PILLOW, 'требует rapidocr (.[ocr]) и Pillow')
    def test_real_rapidocr_extracts_rus_eng_from_mixed_and_scan_pages(self):
        pdf = self.root / 'real_ocr.pdf'
        self._build_synthetic_pdf(pdf)

        extractor = OcrExtractor(backend=RapidOcrBackend())
        res = index_pdf(self.db, pdf, ocr=True, ocr_extractor=extractor)
        self.assertEqual(res.ocr_pages, 2)
        self.assertEqual(res.pages_without_text, ())

        p1 = self.db.execute('SELECT text FROM chunks WHERE page_number = 1').fetchone()[0]
        p2 = self.db.execute('SELECT text FROM chunks WHERE page_number = 2').fetchone()[0]
        p3 = self.db.execute('SELECT text FROM chunks WHERE page_number = 3').fetchone()[0]

        self.assertEqual(p1.count('Native lecture header line.'), 1)
        self.assertIn('KESTREL-4082', p1)
        self.assertIn('градиентного', p1)
        self.assertIn('ORION-913', p2)
        self.assertIn('Случайный', p2)
        self.assertEqual(p3, 'Plain native page without raster images.')
        self.assertEqual([h.page_number for h in search(self.db, 'KESTREL')], [1])

    def test_inline_bi_ei_images_are_ocrd_unused_resources_skipped_and_literal_dupes_removed(self):
        pdf = self.root / 'inline_and_unused.pdf'
        with pymupdf.open() as doc:
            # Page 1: inline BI..EI 32x32 grayscale image + native line duplicated by OCR
            p1 = doc.new_page()
            p1.insert_text((36, 36), 'Repeated native header.')
            orig_refs = p1.get_contents()
            w, h = 32, 32
            raw = bytes([255] * (w * h))
            stream = f'q 100 0 0 100 50 600 cm BI /W {w} /H {h} /CS /G /BPC 8 ID '.encode('ascii') + raw + b' EI Q'
            xref_s = doc.get_new_xref()
            doc.update_object(xref_s, '<< >>')
            doc.update_stream(xref_s, stream)
            refs = ' '.join(f'{x} 0 R' for x in [*orig_refs, xref_s])
            doc.xref_set_key(p1.xref, 'Contents', f'[{refs}]')

            # Page 2: declared image XObject in /Resources that is NEVER drawn
            p2 = doc.new_page()
            img_pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), False)
            img_pix.clear_with(250)
            p2.insert_image(pymupdf.Rect(36, 80, 160, 180), stream=img_pix.tobytes('png'))
            doc.update_stream(p2.get_contents()[0], b'')
            p2.insert_text((36, 36), 'Only native text drawn here.')
            self.assertEqual(len(p2.get_images(full=True)), 1)
            self.assertEqual(p2.get_image_info(xrefs=True), [])
            doc.save(pdf)

        backend = FakeOcrBackend(['Repeated   native header.\nUnique inline token'])
        res = index_pdf(self.db, pdf, ocr=True, ocr_extractor=OcrExtractor(backend=backend))
        self.assertEqual(res.ocr_pages, 1)
        self.assertEqual(backend.calls, 1)
        p1_text = self.db.execute('SELECT text FROM chunks WHERE page_number = 1').fetchone()[0]
        self.assertEqual(p1_text.count('Repeated native header.'), 1)
        self.assertIn('Unique inline token', p1_text)

    def test_autodetects_project_data_tessdata_and_preserves_explicit_tessdata_prefix(self):
        project_td = self.root / 'project_tessdata'
        explicit_td = self.root / 'explicit_tessdata'
        for folder in (project_td, explicit_td):
            folder.mkdir()
            (folder / 'rus.traineddata').write_bytes(b'rus')
            (folder / 'eng.traineddata').write_bytes(b'eng')

        with patch('rag1.ocr.PROJECT_TESSDATA_DIR', project_td), \
             patch('rag1.ocr.pymupdf.get_tessdata', side_effect=RuntimeError('none')), \
             patch.dict(os.environ, {}, clear=False):
            os.environ.pop('TESSDATA_PREFIX', None)
            self.assertEqual(_find_tesseract_rus_eng(), str(project_td))

            with patch.dict(os.environ, {'TESSDATA_PREFIX': str(explicit_td)}):
                self.assertEqual(_find_tesseract_rus_eng(), str(explicit_td))

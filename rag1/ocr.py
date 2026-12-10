"""Локальный OCR для сканов и растровых изображений на страницах PDF (рус+англ)."""

from __future__ import annotations

import hashlib
import io
import os
import threading
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pymupdf

DEFAULT_OCR_LANGUAGE = 'rus+eng'
MIN_RASTER_SIDE_PX = 16


class OcrBackend(Protocol):
    name: str
    language: str

    def validate(self) -> None: ...

    def recognize_png(self, png_bytes: bytes, *, width: int, height: int) -> str: ...


PROJECT_TESSDATA_DIR = Path(__file__).resolve().parents[1] / 'data' / 'tessdata'


def _has_rus_eng_tessdata(path: Path) -> bool:
    return (path / 'rus.traineddata').is_file() and (path / 'eng.traineddata').is_file()


def _find_tesseract_rus_eng() -> str | None:
    candidates: list[Path] = []
    if env_dir := os.environ.get('TESSDATA_PREFIX', '').strip():
        candidates.append(Path(env_dir).expanduser())
    try:
        if pymupdf_dir := pymupdf.get_tessdata():
            candidates.append(Path(pymupdf_dir))
    except (AttributeError, OSError, RuntimeError):
        pass
    candidates.append(PROJECT_TESSDATA_DIR)
    candidates.append(Path.cwd() / 'data' / 'tessdata')

    for tess_dir in candidates:
        if _has_rus_eng_tessdata(tess_dir):
            return str(tess_dir)
    return None


class TesseractOcrBackend:
    """Встроенный PyMuPDF + Tesseract OCR (при наличии локальных rus+eng tessdata)."""

    def __init__(self, tessdata: str, language: str = DEFAULT_OCR_LANGUAGE) -> None:
        self.name = 'tesseract'
        self.tessdata = tessdata
        self.language = language

    def validate(self) -> None:
        tess_dir = Path(self.tessdata)
        missing = [
            f'{lang}.traineddata'
            for lang in self.language.split('+')
            if lang and not (tess_dir / f'{lang}.traineddata').is_file()
        ]
        if missing:
            raise RuntimeError(
                f'В каталоге tessdata ({self.tessdata}) отсутствуют языки Tesseract: {", ".join(missing)}.'
            )

    def recognize_png(self, png_bytes: bytes, *, width: int, height: int) -> str:
        with pymupdf.open() as tmp_pdf:
            page = tmp_pdf.new_page(width=max(1, width), height=max(1, height))
            page.insert_image(page.rect, stream=png_bytes)
            textpage = page.get_textpage_ocr(
                flags=0,
                language=self.language,
                dpi=72,
                full=True,
                tessdata=self.tessdata,
            )
            return page.get_text('text', textpage=textpage, sort=True).strip()


class RapidOcrBackend:
    """Локальный ONNX OCR (RapidOCR PP-OCRv5 cyrillic для русского и английского)."""

    def __init__(self, language: str = 'cyrillic') -> None:
        self.name = 'rapidocr-ppocrv5'
        self.language = language
        self._engine: Any | None = None

    def validate(self) -> None:
        self._ensure_engine()

    def _ensure_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        try:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
        except ModuleNotFoundError as error:
            raise RuntimeError(
                'Локальный OCR недоступен: языковые файлы Tesseract (rus.traineddata, eng.traineddata) '
                f'не найдены в data\\tessdata / TESSDATA_PREFIX, а пакет rapidocr не установлен ({error.name}). '
                'Положи rus.traineddata и eng.traineddata в data\\tessdata '
                "либо установи fallback: python -m pip install -e '.[ocr]'."
            ) from error

        try:
            self._engine = RapidOCR(params={
                'Global.log_level': 'warning',
                'Rec.lang_type': LangRec.CYRILLIC,
                'Rec.ocr_version': OCRVersion.PPOCRV5,
                'Rec.model_type': ModelType.MOBILE,
            })
        except Exception as error:
            raise RuntimeError(
                f'Не удалось инициализировать локальный RapidOCR ({self.language}): {error}. '
                'Проверь наличие ONNX-моделей RapidOCR в .venv или доступ к кэшу.'
            ) from error
        return self._engine

    def recognize_png(self, png_bytes: bytes, *, width: int, height: int) -> str:
        del width, height
        engine = self._ensure_engine()
        try:
            result = engine(png_bytes)
        except Exception as error:
            raise RuntimeError(f'Ошибка локального OCR (RapidOCR): {error}') from error
        texts = getattr(result, 'txts', None)
        if not texts:
            return ''
        return '\n'.join(line.strip() for line in texts if isinstance(line, str) and line.strip())


def _pixmap_to_png_bytes(pix: pymupdf.Pixmap) -> bytes:
    if pix.colorspace is None or pix.colorspace != pymupdf.csRGB:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    if pix.alpha:
        try:
            from PIL import Image

            rgba = Image.frombytes('RGBA', (pix.width, pix.height), pix.samples)
            bg = Image.new('RGB', rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            buf = io.BytesIO()
            bg.save(buf, format='PNG')
            return buf.getvalue()
        except ModuleNotFoundError:
            return pymupdf.Pixmap(pix, 0).tobytes('png')
    return pix.tobytes('png')


def _normalize_image_bytes(raw_bytes: bytes) -> bytes:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
                rgba = img.convert('RGBA')
                bg = Image.new('RGB', rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                out = io.BytesIO()
                bg.save(out, format='PNG')
                return out.getvalue()
            if img.format == 'PNG' and img.mode in ('RGB', 'L'):
                return raw_bytes
            out = io.BytesIO()
            img.convert('RGB').save(out, format='PNG')
            return out.getvalue()
    except Exception:
        return raw_bytes


def extract_page_raster_images(
    pdf: pymupdf.Document,
    page: pymupdf.Page,
    *,
    min_side_px: int = MIN_RASTER_SIDE_PX,
) -> list[tuple[bytes, int, int]]:
    """Извлеки только реально отрисованные растровые изображения (включая inline BI..EI)."""
    visible_infos = page.get_image_info(xrefs=True)
    if not visible_infos:
        return []

    smask_by_xref = {
        item[0]: item[1]
        for item in page.get_images(full=True)
        if item[0] > 0 and item[1] > 0
    }

    inline_blocks: list[dict[str, Any]] = []
    if any(info.get('xref', 0) <= 0 for info in visible_infos):
        text_dict = page.get_text('dict', flags=pymupdf.TEXT_PRESERVE_IMAGES)
        inline_blocks = [
            block for block in text_dict.get('blocks', [])
            if block.get('type') == 1 and isinstance(block.get('image'), (bytes, bytearray))
        ]

    seen_keys: set[tuple[int, bytes]] = set()
    extracted: list[tuple[bytes, int, int]] = []
    inline_cursor = 0

    for info in visible_infos:
        width = int(info.get('width', 0) or 0)
        height = int(info.get('height', 0) or 0)
        if width < min_side_px or height < min_side_px:
            continue

        xref = int(info.get('xref', 0) or 0)
        if xref > 0:
            key = (xref, bytes(info.get('digest') or b''))
            if key in seen_keys:
                continue
            seen_keys.add(key)

            pix = pymupdf.Pixmap(pdf, xref)
            try:
                smask = smask_by_xref.get(xref, 0)
                # The decoder can already supply alpha (for example, from JPEG 2000).
                if smask > 0 and not pix.alpha:
                    mask_pix = pymupdf.Pixmap(pdf, smask)
                    try:
                        pix = pymupdf.Pixmap(pix, mask_pix)
                    finally:
                        mask_pix = None
                png_bytes = _pixmap_to_png_bytes(pix)
                extracted.append((png_bytes, pix.width, pix.height))
            finally:
                pix = None
        else:
            matched_block: dict[str, Any] | None = None
            while inline_cursor < len(inline_blocks):
                candidate = inline_blocks[inline_cursor]
                inline_cursor += 1
                if (
                    int(candidate.get('width', 0) or 0) == width
                    and int(candidate.get('height', 0) or 0) == height
                ):
                    matched_block = candidate
                    break
            if matched_block is None:
                for candidate in inline_blocks:
                    if (
                        int(candidate.get('width', 0) or 0) == width
                        and int(candidate.get('height', 0) or 0) == height
                    ):
                        matched_block = candidate
                        break
            if matched_block is None:
                continue
            raw_bytes = bytes(matched_block['image'])
            digest = hashlib.sha256(raw_bytes).digest()
            key = (0, digest)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            extracted.append((_normalize_image_bytes(raw_bytes), width, height))
    return extracted


@dataclass
class OcrExtractor:
    """Координатор локального OCR по растровым изображениям PDF."""

    backend: OcrBackend
    min_side_px: int = MIN_RASTER_SIDE_PX
    _validated: bool = field(default=False, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def validate(self) -> None:
        with self._lock:
            if not self._validated:
                self.backend.validate()
                self._validated = True

    def version_tag(self, base_version: int) -> int:
        signature = (
            f'v{base_version}:ocr=2:backend={self.backend.name}:'
            f'lang={self.backend.language}:min_px={self.min_side_px}'
        )
        return 1000 + (zlib.crc32(signature.encode('utf-8')) & 0x3FFFFFFF)

    def extract_page(self, pdf: pymupdf.Document, page: pymupdf.Page) -> tuple[str, bool]:
        """Верни (распознанный_текст, запускался_ли_OCR) для страницы."""
        images = extract_page_raster_images(pdf, page, min_side_px=self.min_side_px)
        if not images:
            return '', False

        self.validate()
        parts: list[str] = []
        with self._lock:
            for png_bytes, width, height in images:
                text = self.backend.recognize_png(png_bytes, width=width, height=height).strip()
                if text:
                    parts.append(text)
        return '\n'.join(parts), True


def default_ocr_extractor() -> OcrExtractor:
    """Выбери локальный OCR-бэкенд: Tesseract (rus+eng) при наличии, иначе RapidOCR."""
    forced = os.environ.get('RAG1_OCR_BACKEND', '').strip().lower()
    if forced == 'tesseract':
        tessdata = _find_tesseract_rus_eng()
        if not tessdata:
            raise RuntimeError(
                'Запрошен RAG1_OCR_BACKEND=tesseract, но Tesseract или языковые файлы '
                'rus.traineddata / eng.traineddata не найдены.'
            )
        return OcrExtractor(backend=TesseractOcrBackend(tessdata))

    if forced != 'rapidocr':
        tessdata = _find_tesseract_rus_eng()
        if tessdata:
            return OcrExtractor(backend=TesseractOcrBackend(tessdata))

    return OcrExtractor(backend=RapidOcrBackend())

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pymupdf

if TYPE_CHECKING:
    from rag1.ocr import OcrExtractor

# Bump when extraction or chunking changes so existing PDFs are reindexed.
INDEX_VERSION = 1
CHUNK_WORDS = 220
OVERLAP_WORDS = 30

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    source_path TEXT NOT NULL UNIQUE,
    content_hash TEXT NOT NULL,
    index_version INTEGER NOT NULL,
    page_count INTEGER NOT NULL,
    pages_without_text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    chunk_number INTEGER NOT NULL,
    text TEXT NOT NULL,
    UNIQUE (document_id, page_number, chunk_number)
);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    embedding BLOB NOT NULL CHECK (length(embedding) > 0 AND length(embedding) % 4 = 0),
    PRIMARY KEY (model, chunk_id)
);

CREATE INDEX IF NOT EXISTS chunk_embeddings_chunk_id ON chunk_embeddings (chunk_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts (rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_update AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO chunks_fts (rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS invalidate_chunk_embeddings AFTER UPDATE OF text ON chunks
WHEN new.text IS NOT old.text BEGIN
    DELETE FROM chunk_embeddings WHERE chunk_id = old.id;
END;
"""


@dataclass(frozen=True)
class IndexResult:
    page_count: int
    chunk_count: int
    pages_without_text: tuple[int, ...]
    changed: bool
    ocr_pages: int = 0


def pdf_files(source: Path) -> list[Path]:
    source = source.resolve(strict=True)
    if source.is_dir():
        files = sorted(
            path for path in source.rglob('*')
            if path.suffix.lower() == '.pdf' and path.is_file()
        )
        if not files:
            raise ValueError(f'No PDF files found in {source}')
        return files
    if source.is_file() and source.suffix.lower() == '.pdf':
        return [source]
    raise ValueError(f'Expected a PDF file or a directory: {source}')


def prepare_index(connection: sqlite3.Connection) -> None:
    connection.execute('PRAGMA foreign_keys = ON')
    connection.executescript(SCHEMA)


def split_page(text: str) -> Iterator[str]:
    words = list(re.finditer(r'\S+', text))
    for start in range(0, len(words), CHUNK_WORDS - OVERLAP_WORDS):
        end = min(start + CHUNK_WORDS, len(words))
        yield text[words[start].start():words[end - 1].end()]
        if end == len(words):
            break


def _merge_native_and_ocr(native_text: str, ocr_text: str) -> str:
    if not native_text:
        return ocr_text
    if not ocr_text:
        return native_text
    native_lines = {' '.join(line.split()) for line in native_text.splitlines() if line.strip()}
    filtered_ocr = [
        line for line in ocr_text.splitlines()
        if line.strip() and ' '.join(line.split()) not in native_lines
    ]
    if not filtered_ocr:
        return native_text
    return f'{native_text}\n' + '\n'.join(filtered_ocr)


def index_pdf(
    connection: sqlite3.Connection,
    source: Path,
    *,
    ocr: bool = False,
    ocr_extractor: OcrExtractor | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> IndexResult:
    source = source.resolve(strict=True)
    extractor: OcrExtractor | None = None
    target_version = INDEX_VERSION
    if ocr:
        if ocr_extractor is None:
            from rag1.ocr import default_ocr_extractor

            extractor = default_ocr_extractor()
        else:
            extractor = ocr_extractor
        extractor.validate()
        target_version = extractor.version_tag(INDEX_VERSION)

    with connection:
        # Serialize writers before reading the file, so updates cannot publish stale snapshots.
        connection.execute('BEGIN IMMEDIATE')
        payload = source.read_bytes()
        content_hash = hashlib.sha256(payload).hexdigest()
        previous = connection.execute(
            'SELECT id, content_hash, index_version, page_count, pages_without_text '
            'FROM documents WHERE source_path = ?', (str(source),),
        ).fetchone()
        if previous and previous[1:3] == (content_hash, target_version):
            count = connection.execute(
                'SELECT count(*) FROM chunks WHERE document_id = ?', (previous[0],),
            ).fetchone()[0]
            return IndexResult(previous[3], count, tuple(json.loads(previous[4])), changed=False, ocr_pages=0)

        chunks: list[tuple[int, int, str]] = []
        pages_without_text: list[int] = []
        ocr_pages = 0
        with pymupdf.open(stream=payload, filetype='pdf') as pdf:
            if not pdf.is_pdf or not pdf.page_count:
                raise ValueError('Expected a PDF with at least one page')
            if pdf.needs_pass:
                raise ValueError('PDF requires a password')
            for page_number, page in enumerate(pdf, start=1):
                if checkpoint is not None:
                    checkpoint()
                native_text = page.get_text('text', sort=True).strip()
                ocr_text = ''
                if extractor is not None:
                    ocr_text, ran_ocr = extractor.extract_page(pdf, page)
                    if ran_ocr:
                        ocr_pages += 1
                text = _merge_native_and_ocr(native_text, ocr_text)
                if not text:
                    pages_without_text.append(page_number)
                for chunk_number, chunk in enumerate(split_page(text), start=1):
                    chunks.append((page_number, chunk_number, chunk))
            page_count = pdf.page_count

        metadata = (content_hash, target_version, page_count, json.dumps(pages_without_text))
        if previous:
            document_id = previous[0]
            connection.execute('DELETE FROM chunks WHERE document_id = ?', (document_id,))
            connection.execute(
                'UPDATE documents SET content_hash = ?, index_version = ?, page_count = ?, '
                'pages_without_text = ? WHERE id = ?', (*metadata, document_id),
            )
        else:
            document_id = connection.execute(
                'INSERT INTO documents '
                '(source_path, content_hash, index_version, page_count, pages_without_text) '
                'VALUES (?, ?, ?, ?, ?)', (str(source), *metadata),
            ).lastrowid

        connection.executemany(
            'INSERT INTO chunks (document_id, page_number, chunk_number, text) VALUES (?, ?, ?, ?)',
            ((document_id, *chunk) for chunk in chunks),
        )
        return IndexResult(page_count, len(chunks), tuple(pages_without_text), changed=True, ocr_pages=ocr_pages)

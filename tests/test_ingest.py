import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import pymupdf


class IngestTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.database = self.root / 'test.sqlite3'

    def write_pdf(self, path, *page_texts):
        with pymupdf.open() as pdf:
            for text in page_texts:
                page = pdf.new_page()
                for index, line in enumerate(text.splitlines()):
                    page.insert_text((36, 36 + 14 * index), line)
            pdf.save(path)

    def ingest(self, source):
        return subprocess.run(
            [sys.executable, '-m', 'rag1', 'ingest', str(source), '--db', str(self.database)],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
        )

    def rows(self, sql, parameters=()):
        with closing(sqlite3.connect(self.database)) as connection:
            return connection.execute(sql, parameters).fetchall()

    def hits(self, term):
        return self.rows(
            'SELECT c.page_number, c.text FROM chunks_fts '
            'JOIN chunks c ON c.id = chunks_fts.rowid WHERE chunks_fts MATCH ?',
            (term,),
        )

    def test_indexes_text_with_one_based_pdf_page_and_reports_empty_pages(self):
        pdf = self.root / 'source.pdf'
        self.write_pdf(pdf, 'First page', '', 'The deadline is April 22.')
        result = self.ingest(pdf)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Pages without text: 2', result.stdout)
        self.assertEqual(self.hits('deadline'), [(3, 'The deadline is April 22.')])

    def test_unchanged_pdf_is_skipped_and_changed_pdf_replaces_old_search_entries(self):
        pdf = self.root / 'policy.pdf'
        self.write_pdf(pdf, 'oldword')
        self.assertEqual(self.ingest(pdf).returncode, 0)
        original = self.rows('SELECT * FROM chunks')

        again = self.ingest(pdf)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn('unchanged', again.stdout)
        self.assertEqual(self.rows('SELECT * FROM chunks'), original)

        self.write_pdf(pdf, 'newword')
        result = self.ingest(pdf)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.hits('oldword'), [])
        self.assertEqual(self.hits('newword'), [(1, 'newword')])
        self.assertEqual(self.rows('SELECT count(*) FROM documents'), [(1,)])

    def test_invalid_replacement_preserves_last_successful_index(self):
        pdf = self.root / 'policy.pdf'
        self.write_pdf(pdf, 'searchable')
        self.assertEqual(self.ingest(pdf).returncode, 0)
        pdf.write_bytes(b'This is not a PDF')

        result = self.ingest(pdf)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('policy.pdf', result.stderr)
        self.assertEqual(self.hits('searchable'), [(1, 'searchable')])

    def test_directory_ingest_splits_long_pages_with_overlap_and_keeps_sources(self):
        nested = self.root / 'nested'
        nested.mkdir()
        words = [f'item{i:03}' for i in range(300)]
        lines = [' '.join(words[i:i + 10]) for i in range(0, len(words), 10)]
        self.write_pdf(nested / 'long.PDF', '\n'.join(lines))
        self.write_pdf(self.root / 'short.pdf', 'another document')
        result = self.ingest(self.root)
        self.assertEqual(result.returncode, 0, result.stderr)

        chunks = self.rows(
            'SELECT page_number, chunk_number, text FROM chunks '
            'JOIN documents ON documents.id = chunks.document_id '
            'WHERE source_path = ? ORDER BY chunk_number',
            (str((nested / 'long.PDF').resolve()),),
        )
        self.assertEqual([(p, n) for p, n, _ in chunks], [(1, 1), (1, 2)])
        self.assertEqual(chunks[0][2].split(), words[:220])
        self.assertEqual(chunks[1][2].split(), words[190:])
        self.assertEqual(self.rows('SELECT count(*) FROM documents'), [(2,)])

    def test_missing_source_leaves_no_database(self):
        result = self.ingest(self.root / 'missing.pdf')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing.pdf', result.stderr)
        self.assertFalse(self.database.exists())

    def test_trial_reuses_an_in_memory_index_without_creating_files(self):
        pdf = self.root / 'sample.pdf'
        self.write_pdf(pdf, 'Launch deadline is April 22.')
        result = subprocess.run(
            [sys.executable, '-X', 'utf8', '-m', 'rag1', 'trial'],
            input=f'{self.root}\ndeadline?\nlaunch?\n\n',
            cwd=self.root,
            env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1])},
            capture_output=True, text=True, encoding='utf-8', timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count('Launch deadline is April 22.'), 2)
        self.assertEqual(list(self.root.iterdir()), [pdf])

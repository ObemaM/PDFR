import builtins
import importlib.util
import io
import os
import sqlite3
import struct
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pymupdf

from rag1 import __main__ as cli
from rag1.hybrid import merge_candidates, search_hybrid
from rag1.indexer import prepare_index
from rag1.pipeline import Hit
from rag1.reranker import DEFAULT_RERANK_MODEL, LocalCrossEncoder

HAS_NUMPY = importlib.util.find_spec('numpy') is not None


class HybridMergeAndRankingTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        prepare_index(self.db)

    def test_union_by_chunk_id_gives_no_bonus_for_hitting_both_retrievers(self):
        hw_copy_a = Hit(10, 'hw1.pdf', 1, 'Домашнее задание: опишите метод kNN.', -12.0)
        hw_copy_b = Hit(20, 'hw2.pdf', 1, 'Домашнее задание. Вопрос: метод kNN.', -11.0)
        answer_chunk = Hit(30, 'slides.pdf', 4, 'Метод kNN классифицирует по ближайшим соседям.', -1.0)

        lexical_calls = []
        dense_calls = []
        rerank_calls = []

        def fake_lexical(_conn, _q, *, limit):
            lexical_calls.append(limit)
            return [hw_copy_a, hw_copy_b, answer_chunk][:limit]

        def fake_dense(_conn, _q, *, limit):
            dense_calls.append(limit)
            return [
                Hit(hw_copy_a.chunk_id, hw_copy_a.source_path, 1, hw_copy_a.text, 0.99),
                Hit(answer_chunk.chunk_id, answer_chunk.source_path, 4, answer_chunk.text, 0.50),
            ][:limit]

        def fake_rerank(_q, texts):
            rerank_calls.append(list(texts))
            # pool is sorted by chunk_id: [10, 20, 30]
            return [0.2, 0.1, 0.95]

        hits = search_hybrid(
            self.db,
            'Как работает метод kNN?',
            limit=3,
            rerank=fake_rerank,
            lexical_retrieve=fake_lexical,
            dense_retrieve=fake_dense,
        )
        self.assertEqual(lexical_calls, [10])
        self.assertEqual(dense_calls, [10])
        # Chunk 10 appeared in both searches, yet was passed to rerank only once and lost to 30.
        self.assertEqual(len(rerank_calls[0]), 3)
        self.assertEqual([h.chunk_id for h in hits], [30, 10, 20])
        self.assertEqual([round(h.score, 2) for h in hits], [0.95, 0.2, 0.1])

    def test_deterministic_tie_break_by_chunk_id_when_reranker_scores_equal(self):
        pool_lex = [
            Hit(50, 'b.pdf', 1, 'Одинаковый фрагмент', -5.0),
            Hit(12, 'a.pdf', 1, 'Одинаковый фрагмент', -1.0),
        ]
        pool_den = [
            Hit(30, 'c.pdf', 1, 'Другой фрагмент', 0.99),
        ]
        hits = search_hybrid(
            self.db,
            'вопрос',
            limit=5,
            rerank=lambda _q, texts: [0.5 for _ in texts],
            lexical_retrieve=lambda _c, _q, *, limit: pool_lex[:limit],
            dense_retrieve=lambda _c, _q, *, limit: pool_den[:limit],
        )
        self.assertEqual([h.chunk_id for h in hits], [12, 30, 50])

    def test_expands_candidate_pool_for_large_limit_or_candidates_option(self):
        seen_limits = []

        def fake_lex(_c, _q, *, limit):
            seen_limits.append(('lex', limit))
            return [Hit(1, 'a.pdf', 1, 'alpha', -1.0)]

        def fake_den(_c, _q, *, limit):
            seen_limits.append(('den', limit))
            return [Hit(2, 'b.pdf', 1, 'beta', 0.8)]

        search_hybrid(
            self.db,
            'тест',
            limit=15,
            candidate_limit=10,
            rerank=lambda _q, texts: [0.1] * len(texts),
            lexical_retrieve=fake_lex,
            dense_retrieve=fake_den,
        )
        search_hybrid(
            self.db,
            'тест',
            limit=5,
            candidate_limit=20,
            rerank=lambda _q, texts: [0.1] * len(texts),
            lexical_retrieve=fake_lex,
            dense_retrieve=fake_den,
        )
        self.assertEqual(seen_limits, [('lex', 15), ('den', 15), ('lex', 20), ('den', 20)])

    def test_empty_query_or_empty_pool_skips_reranker(self):
        called = False

        def fail_rerank(_q, _texts):
            nonlocal called
            called = True
            return []

        self.assertEqual(
            search_hybrid(
                self.db,
                '   ',
                rerank=fail_rerank,
                lexical_retrieve=lambda *_a, **_k: [],
                dense_retrieve=lambda *_a, **_k: [],
            ),
            [],
        )
        self.assertEqual(
            search_hybrid(
                self.db,
                'нет совпадений',
                rerank=fail_rerank,
                lexical_retrieve=lambda *_a, **_k: [],
                dense_retrieve=lambda *_a, **_k: [],
            ),
            [],
        )
        self.assertFalse(called)

    def test_merge_candidates_deduplicates_only_by_chunk_id(self):
        a = Hit(5, 'a.pdf', 1, 'same', -2.0)
        b = Hit(2, 'b.pdf', 1, 'same', -1.0)
        a_dense = Hit(5, 'a.pdf', 1, 'same', 0.9)
        merged = merge_candidates([a, b], [a_dense])
        self.assertEqual([h.chunk_id for h in merged], [2, 5])

    def test_demotes_configured_control_question_phrases_without_deleting_them(self):
        quiz_chunk = Hit(10, 'quiz.pdf', 1, 'Вопросы рубежного\nконтроля: опишите метод kNN.', -5.0)
        answer_chunk = Hit(20, 'lecture.pdf', 4, 'Метод kNN классифицирует объект по ближайшим соседям.', -1.0)

        # Even if reranker scores the quiz echo higher (2.0 vs 0.5), demotion puts answer first.
        hits = search_hybrid(
            self.db,
            'Метод kNN',
            limit=5,
            rerank=lambda _q, texts: [2.0 if 'рубежного' in t else 0.5 for t in texts],
            lexical_retrieve=lambda _c, _q, *, limit: [quiz_chunk, answer_chunk][:limit],
            dense_retrieve=lambda _c, _q, *, limit: [quiz_chunk, answer_chunk][:limit],
        )
        self.assertEqual([h.chunk_id for h in hits], [20, 10])

        # Custom demote phrase works, and empty tuple disables demotion.
        hits_custom = search_hybrid(
            self.db,
            'Метод kNN',
            limit=5,
            demote_phrases=['ближайшим соседям'],
            rerank=lambda _q, texts: [0.5 if 'рубежного' in t else 2.0 for t in texts],
            lexical_retrieve=lambda _c, _q, *, limit: [quiz_chunk, answer_chunk][:limit],
            dense_retrieve=lambda _c, _q, *, limit: [quiz_chunk, answer_chunk][:limit],
        )
        self.assertEqual([h.chunk_id for h in hits_custom], [10, 20])

        hits_disabled = search_hybrid(
            self.db,
            'Метод kNN',
            limit=5,
            demote_phrases=(),
            rerank=lambda _q, texts: [2.0 if 'рубежного' in t else 0.5 for t in texts],
            lexical_retrieve=lambda _c, _q, *, limit: [quiz_chunk, answer_chunk][:limit],
            dense_retrieve=lambda _c, _q, *, limit: [quiz_chunk, answer_chunk][:limit],
        )
        self.assertEqual([h.chunk_id for h in hits_disabled], [10, 20])

    def test_rrf_fusion_skips_reranker_and_keeps_demotion_when_disabled(self):
        quiz_chunk = Hit(10, 'quiz.pdf', 1, 'Вопросы рубежного контроля: тема kNN.', -5.0)
        both_chunk = Hit(20, 'lecture.pdf', 4, 'Метод kNN классифицирует по ближайшим соседям.', -1.0)
        dense_only = Hit(30, 'notes.pdf', 2, 'Дополнительная заметка о расстоянии.', 0.8)

        with patch('rag1.hybrid.LocalCrossEncoder', side_effect=AssertionError('reranker must not be created')):
            hits = search_hybrid(
                self.db,
                'Метод kNN',
                limit=5,
                use_reranker=False,
                lexical_retrieve=lambda _c, _q, *, limit: [quiz_chunk, both_chunk][:limit],
                dense_retrieve=lambda _c, _q, *, limit: [both_chunk, dense_only][:limit],
            )
        self.assertEqual([h.chunk_id for h in hits], [20, 30, 10])


class RerankerFallbackAndErrorTests(unittest.TestCase):
    def test_rejects_unsupported_rerank_model_with_clear_message(self):
        reranker = LocalCrossEncoder('nonexistent/unknown-reranker-xyz')
        with patch('rag1.reranker.supported_rerank_models', return_value=(DEFAULT_RERANK_MODEL,)):
            with self.assertRaises(ValueError) as ctx:
                reranker.validate()
        self.assertIn('не поддерживается', str(ctx.exception))
        self.assertIn(DEFAULT_RERANK_MODEL, str(ctx.exception))

    def test_falls_back_to_cpu_when_default_device_fails(self):
        build_calls = []

        class FakeEncoder:
            def __init__(self, force_cpu):
                self.force_cpu = force_cpu

            def rerank(self, _q, docs):
                if not self.force_cpu:
                    raise RuntimeError('CUDA out of memory')
                return [0.75 for _ in docs]

        def fake_build(self, *, force_cpu):
            build_calls.append(force_cpu)
            return FakeEncoder(force_cpu)

        reranker = LocalCrossEncoder(DEFAULT_RERANK_MODEL)
        with patch.object(reranker, 'validate', return_value=None), \
             patch.object(LocalCrossEncoder, '_build_encoder', fake_build):
            scores = reranker('вопрос', ['текст 1', 'текст 2'])

        self.assertEqual(build_calls, [False, True])
        self.assertEqual(scores, [0.75, 0.75])

    @unittest.skipUnless(
        os.environ.get('RAG1_RUN_LIVE_RERANKER_TEST') == '1',
        'Opt-in live cross-encoder test (set RAG1_RUN_LIVE_RERANKER_TEST=1 with cached weights)',
    )
    def test_real_local_cross_encoder_ranks_russian_answer_above_unrelated_on_cpu(self):
        docs = [
            'Сегодня в городе ожидается ясная погода без осадков.',
            'Метод k ближайших соседей (kNN) относит объект к классу большинства его k ближайших соседей в пространстве признаков.',
        ]
        with patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'}):
            reranker = LocalCrossEncoder(DEFAULT_RERANK_MODEL, cpu_only=True)
            scores = reranker('Как работает метод k ближайших соседей?', docs)
        self.assertEqual(len(scores), 2)
        self.assertGreater(scores[1], scores[0])


class HybridCliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.db_path = self.root / 'index.sqlite3'

        pdf = self.root / 'ml.pdf'
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((36, 36), 'AdaBoost boosts weak classifiers sequentially.')
            page2 = doc.new_page()
            page2.insert_text((36, 36), 'Homework: explain AdaBoost algorithm.')
            doc.save(pdf)

        stdout = io.StringIO()
        with patch('sys.argv', ['rag1', 'ingest', str(pdf), '--db', str(self.db_path)]), \
             redirect_stdout(stdout):
            self.assertEqual(cli.main(), 0)

    def _seed_embeddings(self):
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            chunk_ids = [row[0] for row in conn.execute('SELECT id FROM chunks ORDER BY id').fetchall()]
            v1 = struct.pack('<2f', 1.0, 0.0)
            v2 = struct.pack('<2f', 0.8, 0.6)
            conn.executemany(
                'INSERT INTO chunk_embeddings (chunk_id, model, embedding) VALUES (?, ?, ?)',
                [(chunk_ids[0], 'test-emb', v1), (chunk_ids[1], 'test-emb', v2)],
            )

    @unittest.skipUnless(HAS_NUMPY, 'требует numpy (.[dense] или .[hybrid])')
    def test_search_and_ask_hybrid_cli_entrypoints(self):
        self._seed_embeddings()

        class FakeReranker:
            def __init__(self, model_name=DEFAULT_RERANK_MODEL):
                self.model_name = model_name

            def validate(self):
                return None

            def __call__(self, _q, texts):
                return [1.5 if 'boosts weak' in t else 0.1 for t in texts]

        chat_calls = []

        def fake_chat(model, messages):
            chat_calls.append((model, messages))
            return 'AdaBoost boosts weak classifiers [S1].'

        with patch('rag1.vectors.lm_studio_embeddings', return_value=[[1.0, 0.0]]), \
             patch('rag1.reranker.LocalCrossEncoder', FakeReranker), \
             patch('rag1.__main__.lm_studio_chat', fake_chat):
            out = io.StringIO()
            with patch('sys.argv', [
                'rag1', 'search', 'AdaBoost algorithm', '--mode', 'hybrid',
                '--limit', '1', '--candidates', '10', '--embedding-model', 'test-emb',
                '--db', str(self.db_path),
            ]), redirect_stdout(out):
                rc = cli.main()
            self.assertEqual(rc, 0)
            self.assertIn('(rerank 1.500)', out.getvalue())
            self.assertIn('boosts weak classifiers', out.getvalue())

            out_ask = io.StringIO()
            with patch('sys.argv', [
                'rag1', 'ask', 'AdaBoost algorithm', '--mode', 'hybrid',
                '--model', 'test-llm', '--limit', '7', '--embedding-model', 'test-emb',
                '--db', str(self.db_path),
            ]), redirect_stdout(out_ask):
                rc_ask = cli.main()
            self.assertEqual(rc_ask, 0)
            self.assertIn('AdaBoost boosts weak classifiers [S1].', out_ask.getvalue())
            self.assertEqual(chat_calls[0][0], 'test-llm')

    @unittest.skipUnless(HAS_NUMPY, 'требует numpy (.[dense] или .[hybrid])')
    def test_trial_hybrid_builds_in_memory_embeddings_and_reuses_reranker(self):
        rerank_instances = []

        class FakeReranker:
            def __init__(self, model_name=DEFAULT_RERANK_MODEL):
                rerank_instances.append(self)

            def validate(self):
                return None

            def __call__(self, _q, texts):
                return [1.0 if 'boosts weak' in t else 0.2 for t in texts]

        def fake_embed(_model, texts):
            return [[1.0, 0.0] for _ in texts]

        inputs = iter([str(self.root / 'ml.pdf'), 'AdaBoost', 'classifiers', ''])
        out = io.StringIO()
        with patch('builtins.input', lambda _prompt='': next(inputs)), \
             patch('rag1.vectors.lm_studio_embeddings', fake_embed), \
             patch('rag1.reranker.LocalCrossEncoder', FakeReranker), \
             patch('sys.argv', ['rag1', 'trial', '--mode', 'hybrid', '--limit', '1']), \
             redirect_stdout(out):
            rc = cli.main()
        self.assertEqual(rc, 0)
        self.assertEqual(len(rerank_instances), 1)
        self.assertIn('Эмбеддингов в памяти: 2.', out.getvalue())
        self.assertEqual(out.getvalue().count('(rerank 1.000)'), 2)

    def test_missing_fastembed_dependency_prints_clear_error(self):
        real_import = builtins.__import__

        def blocking_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == 'fastembed' or name.startswith('fastembed.'):
                raise ModuleNotFoundError("No module named 'fastembed'", name='fastembed')
            return real_import(name, globals, locals, fromlist, level)

        err = io.StringIO()
        with patch('builtins.__import__', side_effect=blocking_import), \
             patch('sys.argv', ['rag1', 'search', 'вопрос', '--mode', 'hybrid', '--db', str(self.db_path)]), \
             redirect_stderr(err):
            rc = cli.main()
        self.assertEqual(rc, 1)
        self.assertIn('.[hybrid]', err.getvalue())

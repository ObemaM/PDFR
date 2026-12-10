import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

from rag1.indexer import prepare_index
from rag1.lmstudio import LmStudioTimeoutError, chat_timeout_seconds, lm_studio_chat, lm_studio_chat_stream
from rag1.pipeline import NO_EVIDENCE, Hit, answer_question, build_messages, search


class IndexedDatabase(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        prepare_index(self.db)
        self.db.executemany(
            'INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)',
            [(1, 'policy.pdf', 'test-a', 1, 6, '[]'),
             (2, 'exceptions.pdf', 'test-b', 1, 5, '[]')],
        )
        self.db.executemany(
            'INSERT INTO chunks VALUES (?, ?, ?, ?, ?)',
            [(10, 1, 2, 1, 'Срок подачи заявки — 22 апреля.'),
             (11, 2, 5, 1, 'При сбое портала возможно продление.'),
             (12, 1, 3, 1, 'Регламент регламент регламент.'),
             (13, 1, 4, 1, 'Регламент: адрес офиса.')],
        )


class SearchTests(IndexedDatabase):
    def test_finds_two_pages_for_a_plain_question(self):
        hits = search(self.db, 'Какой СРОК подачи и когда возможно продление?')
        self.assertEqual({(hit.source_path, hit.page_number) for hit in hits},
                         {('policy.pdf', 2), ('exceptions.pdf', 5)})
        self.assertTrue(all(hit.text for hit in hits))

    def test_orders_by_bm25_and_limits_the_number_of_hits(self):
        hits = search(self.db, 'регламент')
        self.assertEqual([hit.chunk_id for hit in hits], [12, 13])
        self.assertLess(hits[0].score, hits[1].score)
        self.assertEqual(search(self.db, 'регламент', limit=1), hits[:1])

    def test_handles_punctuation_and_empty_or_unmatched_questions(self):
        self.assertEqual([hit.chunk_id for hit in search(self.db, '«продление»: (?) + *')], [11])
        self.assertEqual(search(self.db, ' -- "?" '), [])
        self.assertEqual(search(self.db, 'терминкоторогонет'), [])


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.hits = [
            Hit(10, str(Path('archive') / 'policy.pdf'), 2, 'Срок — 22 апреля.', -1.0),
            Hit(11, 'exceptions.pdf', 5, 'Продление возможно при сбое.', -0.5),
        ]

    def test_builds_messages_with_question_and_source_metadata(self):
        question = 'Какой срок и когда его продлевают?'
        messages = build_messages(question, self.hits)
        self.assertEqual([message['role'] for message in messages], ['system', 'user'])
        self.assertTrue(messages[0]['content'].strip())
        user_text = messages[1]['content']
        for marker in (question, '[S1]', '[S2]', 'policy.pdf', 'exceptions.pdf',
                       'стр. 2', 'стр. 5', self.hits[0].text, self.hits[1].text):
            self.assertIn(marker, user_text)
        self.assertNotIn(str(Path('archive') / 'policy.pdf'), user_text)
        self.assertLess(user_text.index('[S1]'), user_text.index('[S2]'))

    def test_budget_excludes_a_source_that_does_not_fit_whole(self):
        long_hit = Hit(14, 'long.pdf', 1, 'лишний текст ' * 100, -0.1)
        user_text = build_messages('Когда?', [self.hits[0], long_hit],
                                   max_context_chars=100)[1]['content']
        self.assertIn(self.hits[0].text, user_text)
        self.assertNotIn('long.pdf', user_text)
        self.assertNotIn('лишний текст', user_text)


class AnswerTests(IndexedDatabase):
    def test_sends_the_retrieved_evidence_to_an_injected_generator(self):
        calls = []

        def fake_generate(messages):
            calls.append(messages)
            return '22 апреля [S1].'

        answer = answer_question(self.db, 'Какой срок подачи заявки?', fake_generate, limit=1)
        self.assertEqual(answer, '22 апреля [S1].')
        self.assertEqual(len(calls), 1)
        self.assertIn('Срок подачи заявки — 22 апреля.', calls[0][1]['content'])
        self.assertNotIn('адрес офиса', calls[0][1]['content'])

    def test_refuses_locally_when_search_finds_nothing(self):
        def fake_generate(messages):
            self.fail('The generator should not run without evidence')

        self.assertEqual(answer_question(self.db, 'терминкоторогонет', fake_generate), NO_EVIDENCE)


class LmStudioChatTests(unittest.TestCase):
    def test_uses_4096_default_max_tokens_and_reports_reasoning_truncation(self):
        captured = []

        def fake_request(_path, payload):
            captured.append(payload)
            return {
                'choices': [{
                    'finish_reason': 'length',
                    'message': {'role': 'assistant', 'content': '', 'reasoning_content': 'думаю...'},
                }],
            }

        with patch('rag1.lmstudio.request', side_effect=fake_request):
            with self.assertRaises(RuntimeError) as ctx:
                lm_studio_chat('test-model', [{'role': 'user', 'content': 'hi'}])
        self.assertEqual(captured[0]['max_tokens'], 4096)
        self.assertIn('4096', str(ctx.exception))
        self.assertIn('рассуждениях', str(ctx.exception))

    def test_timeout_raises_clear_error_without_waiting(self):
        class TimeoutClient:
            def __init__(self, *_a, **_kw):
                pass

            def request(self, *_a, **_kw):
                return None

            def getresponse(self):
                raise TimeoutError('timed out')

            def close(self):
                return None

        with patch('rag1.lmstudio.HTTPConnection', TimeoutClient):
            with self.assertRaises(LmStudioTimeoutError) as ctx:
                lm_studio_chat('test-model', [{'role': 'user', 'content': 'hi'}], timeout=12.0)
        self.assertIn('12', str(ctx.exception))

    def test_stream_ignores_reasoning_and_stops_at_done(self):
        sse_lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"secret thinking"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"world"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n',
            b'data: [DONE]\n',
        ]

        class FakeResponse:
            status = 200
            reason = 'OK'

            def __init__(self):
                self._idx = 0

            def readline(self):
                if self._idx >= len(sse_lines):
                    return b''
                line = sse_lines[self._idx]
                self._idx += 1
                return line

        class FakeClient:
            def __init__(self, *_a, **_kw):
                self.closed = False

            def request(self, *_a, **_kw):
                return None

            def getresponse(self):
                return FakeResponse()

            def close(self):
                self.closed = True

        with patch('rag1.lmstudio.HTTPConnection', FakeClient):
            events = list(lm_studio_chat_stream('test-model', [{'role': 'user', 'content': 'hi'}]))
        self.assertEqual([e['type'] for e in events], ['token', 'token', 'done'])
        self.assertEqual(''.join(e['text'] for e in events if e['type'] == 'token'), 'Hello world')
        self.assertEqual(events[-1]['answer'], 'Hello world')
        self.assertEqual(events[-1]['usage'], {'prompt_tokens': 10, 'completion_tokens': 2})

    def test_chat_timeout_rejects_nan_inf_and_non_positive(self):
        for bad in ('nan', 'inf', '-inf', '0', '-5'):
            with patch.dict('os.environ', {'RAG1_CHAT_TIMEOUT': bad}):
                with self.assertRaises(RuntimeError):
                    chat_timeout_seconds()

import importlib.util
import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from rag1.lmstudio import LmStudioTimeoutError
from rag1.pipeline import Hit

HAS_WEB = importlib.util.find_spec('fastapi') is not None


@unittest.skipUnless(HAS_WEB, 'требует fastapi (.[web])')
class WebAppTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from rag1.web import create_app

        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.pdf = self.root / 'sample.pdf'
        with pymupdf.open() as doc:
            p1 = doc.new_page()
            p1.insert_text((36, 36), 'Alpha signal code is ORION-913.')
            p2 = doc.new_page()
            p2.insert_text((36, 36), 'Beta filler text ' * 40)
            doc.save(self.pdf)

        self.app = create_app(chat_model='test-chat')
        self.client_cm = TestClient(self.app, base_url='http://127.0.0.1:8000')
        self.client = self.client_cm.__enter__()
        self.addCleanup(self.client_cm.__exit__, None, None, None)

    def test_serves_same_origin_index_without_cdn_and_checks_health(self):
        resp = self.client.get('/')
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn('https://', resp.text)
        self.assertNotIn('http://', resp.text)

        with patch('rag1.web._check_lm_studio', return_value=(True, 'LM Studio OK')):
            health = self.client.get('/api/health')
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()['indexed'], False)
        self.assertEqual(self.client.get('/docs').status_code, 404)
        self.assertEqual(self.client.get('/redoc').status_code, 404)
        self.assertEqual(self.client.get('/openapi.json').status_code, 200)

    def test_browser_launcher_checks_root_health_then_opens_admin(self):
        from rag1.web import _open_when_ready

        admin_url = 'http://127.0.0.1:8000/admin'
        with patch('rag1.web.urllib.request.urlopen') as probe, patch('rag1.web.webbrowser.open') as launch:
            probe.return_value.__enter__.return_value.status = 200
            _open_when_ready(admin_url)

        probe.assert_called_once_with('http://127.0.0.1:8000/api/health', timeout=1)
        launch.assert_called_once_with(admin_url)

    def test_friend_access_cannot_manage_index(self):
        from fastapi.testclient import TestClient
        from rag1.web import create_app

        app = create_app(public_host='rag.example', user_password='friend-secret', admin_password='admin-secret')
        with TestClient(app, base_url='https://rag.example') as friends:
            self.assertEqual(friends.get('/').status_code, 401)
            self.assertEqual(friends.get('/', auth=('user', 'friend-secret')).status_code, 200)
            for path in ('/admin', '/api/admin/status', '/static/admin.html'):
                self.assertEqual(friends.get(path, auth=('user', 'friend-secret')).status_code, 404)
            for path in ('/api/index', '/api/index/stream', '/api/index/stop'):
                self.assertEqual(friends.post(path, auth=('user', 'friend-secret')).status_code, 404)
            with patch('rag1.web._check_lm_studio', return_value=(True, 'OK')):
                response = friends.get('/api/health', auth=('user', 'friend-secret'))
                self.assertEqual(response.json(), {'lm_studio_ok': True})
            response = friends.post(
                '/api/ask/stream', auth=('user', 'friend-secret'),
                headers={'Origin': 'https://rag.example'}, json={'question': 'signal'},
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn('Индекс ещё не загружен', response.text)
        with TestClient(app, base_url='http://127.0.0.1:8000') as admin:
            self.assertEqual(admin.get('/admin', auth=('user', 'friend-secret')).status_code, 401)
            self.assertEqual(admin.get('/admin', auth=('admin', 'admin-secret')).status_code, 200)

    def test_cancel_index_preserves_active_and_persisted_index(self):
        from fastapi.testclient import TestClient
        from rag1.indexer import index_pdf
        from rag1.web import create_app

        index_file = self.root / 'index.sqlite3'
        app = create_app(index_file=index_file)
        replacement = self.root / 'replacement.pdf'
        replacement.write_bytes(self.pdf.read_bytes())
        reached_page = threading.Event()
        release_page = threading.Event()
        replies = []

        def slow_index(connection, path, **kwargs):
            reached_page.set()
            if not release_page.wait(timeout=5):
                raise RuntimeError('Test did not release index worker')
            return index_pdf(connection, path, **kwargs)

        with TestClient(app, base_url='http://127.0.0.1:8000') as client:
            first = client.post('/api/index', json={'path': str(self.pdf), 'mode': 'lexical'})
            self.assertEqual(first.status_code, 200)
            with patch('rag1.web.index_pdf', side_effect=slow_index):
                worker = threading.Thread(target=lambda: replies.append(client.post(
                    '/api/index/stream', json={'path': str(replacement), 'mode': 'lexical'},
                )))
                worker.start()
                try:
                    self.assertTrue(reached_page.wait(timeout=5))
                    self.assertTrue(client.get('/api/admin/status').json()['indexing'])
                    self.assertTrue(client.post('/api/index/stop').json()['stopping'])
                finally:
                    release_page.set()
                    worker.join(timeout=5)
                self.assertFalse(worker.is_alive())
                self.assertIn('"cancelled": true', replies[0].text)
            self.assertEqual(client.get('/api/admin/status').json()['summary']['path'], str(self.pdf))

        with TestClient(create_app(index_file=index_file), base_url='http://127.0.0.1:8000') as restarted:
            self.assertEqual(restarted.get('/api/admin/status').json()['summary']['path'], str(self.pdf))
            with patch('rag1.web.lm_studio_chat', return_value='Restored index'):
                response = restarted.post('/api/ask', json={'question': 'ORION-913?'})
                self.assertEqual(response.json()['answer'], 'Restored index')

    def test_rejects_untrusted_host_and_allows_loopback_hosts(self):
        with patch('rag1.web._check_lm_studio', return_value=(True, 'LM Studio OK')):
            self.assertEqual(self.client.get('/api/health', headers={'Host': 'example.com'}).status_code, 400)
            self.assertEqual(self.client.get('/api/health', headers={'Host': 'example.com:8000'}).status_code, 400)
            self.assertEqual(self.client.get('/api/health', headers={'Host': '[::1]:8000'}).status_code, 200)
            self.assertEqual(self.client.get('/api/health', headers={'Host': 'localhost:8000'}).status_code, 200)
            self.assertEqual(
                self.client.post(
                    '/api/ask',
                    json={'question': 'test', 'mode': 'lexical'},
                    headers={'Origin': 'https://example.com'},
                ).status_code,
                403,
            )
            self.assertEqual(
                self.client.post(
                    '/api/ask',
                    json={'question': 'test', 'mode': 'lexical'},
                    headers={'Origin': 'http://127.0.0.1:9999'},
                ).status_code,
                403,
            )
            self.assertEqual(
                self.client.post(
                    '/api/ask',
                    json={'question': 'test', 'mode': 'lexical'},
                    headers={'Origin': 'http://127.0.0.1:8000'},
                ).status_code,
                400,
            )

    def test_switching_to_hybrid_after_lexical_index_gives_clear_error(self):
        resp = self.client.post('/api/index', json={'path': str(self.pdf), 'mode': 'lexical'})
        self.assertEqual(resp.status_code, 200)

        ask = self.client.post('/api/ask', json={'question': 'ORION-913?', 'mode': 'hybrid', 'limit': 7})
        self.assertEqual(ask.status_code, 400)
        self.assertIn('нажми Индексировать в режиме Гибридный', ask.json()['detail'])

    def test_index_is_in_memory_and_failed_reindex_preserves_old_index(self):
        resp = self.client.post('/api/index', json={'path': str(self.pdf), 'mode': 'lexical'})
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(payload['files_indexed'], 1)
        self.assertEqual(payload['chunk_count'], 2)
        self.assertEqual(payload['ocr'], False)
        self.assertEqual(payload['ocr_pages'], 0)
        self.assertEqual(list(self.root.iterdir()), [self.pdf])

        bad = self.client.post('/api/index', json={'path': str(self.root / 'missing.pdf'), 'mode': 'lexical'})
        self.assertEqual(bad.status_code, 400)

        with patch('rag1.web.lm_studio_chat', return_value='Code is ORION-913 [S1].'):
            ask = self.client.post('/api/ask', json={'question': 'ORION-913 code?', 'mode': 'lexical', 'limit': 7})
        self.assertEqual(ask.status_code, 200)
        data = ask.json()
        self.assertEqual(data['answer'], 'Code is ORION-913 [S1].')
        self.assertEqual(data['sources'][0]['id'], 'S1')
        self.assertEqual(data['sources'][0]['filename'], 'sample.pdf')
        self.assertEqual(data['sources'][0]['page_number'], 1)

    def test_ask_defaults_to_limit_10_and_failed_ocr_preserves_previous_index(self):
        from rag1.web import AskRequest

        self.assertEqual(AskRequest(question='test').limit, 10)

        ok_resp = self.client.post('/api/index', json={'path': str(self.pdf), 'mode': 'lexical'})
        self.assertEqual(ok_resp.status_code, 200)

        with patch('rag1.web.default_ocr_extractor', side_effect=RuntimeError('OCR unavailable')):
            fail_ocr = self.client.post('/api/index', json={'path': str(self.pdf), 'mode': 'lexical', 'ocr': True})
        self.assertEqual(fail_ocr.status_code, 503)

        with patch('rag1.web.lm_studio_chat', return_value='Still working [S1].'):
            ask = self.client.post('/api/ask', json={'question': 'ORION-913?', 'mode': 'lexical'})
        self.assertEqual(ask.status_code, 200)
        self.assertEqual(ask.json()['answer'], 'Still working [S1].')

    @staticmethod
    def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
        events = []
        for block in raw_text.strip().split('\n\n'):
            if not block.strip():
                continue
            event_name = 'message'
            data_lines = []
            for line in block.splitlines():
                if line.startswith('event:'):
                    event_name = line[6:].strip()
                elif line.startswith('data:'):
                    data_lines.append(line[5:].strip())
            if data_lines:
                events.append((event_name, json.loads('\n'.join(data_lines))))
        return events

    def test_stream_index_and_ask_stage_order_timings_and_skip_unused_stages(self):
        # 1) Lexical index stream skips ocr & embeddings
        idx_resp = self.client.post('/api/index/stream', json={'path': str(self.pdf), 'mode': 'lexical', 'ocr': False})
        self.assertEqual(idx_resp.status_code, 200)
        idx_events = self._parse_sse(idx_resp.text)
        idx_done = [d for ev, d in idx_events if ev == 'done'][0]
        self.assertEqual([s['id'] for s in idx_done['stages']], ['pdf_read'])
        self.assertTrue(all(s['duration_ms'] is not None for s in idx_done['stages']))

        # 2) Lexical ask stream skips dense & rerank
        def fake_stream(_model, _messages):
            yield {'type': 'token', 'text': 'ORION-913 '}
            yield {'type': 'token', 'text': 'confirmed.'}
            yield {'type': 'done', 'answer': 'ORION-913 confirmed.', 'usage': {'prompt_tokens': 5, 'completion_tokens': 2}, 'finish_reason': 'stop'}

        with patch('rag1.web.lm_studio_chat_stream', side_effect=fake_stream):
            ask_resp = self.client.post('/api/ask/stream', json={'question': 'ORION-913?', 'mode': 'lexical'})
        self.assertEqual(ask_resp.status_code, 200)
        events = self._parse_sse(ask_resp.text)
        done_payload = [d for ev, d in events if ev == 'done'][0]
        self.assertEqual([s['id'] for s in done_payload['stages']], ['bm25', 'context', 'lm_wait', 'lm_generate'])
        self.assertEqual([d['text'] for ev, d in events if ev == 'token'], ['ORION-913 ', 'confirmed.'])
        self.assertTrue(all(s['duration_ms'] is not None for s in done_payload['stages']))

    def test_ask_and_stream_report_timeout_stage_and_elapsed_without_retry(self):
        self.client.post('/api/index', json={'path': str(self.pdf), 'mode': 'lexical'})
        call_count = 0

        def fake_timeout(*_a, **_kw):
            nonlocal call_count
            call_count += 1
            raise LmStudioTimeoutError('LM Studio не ответил за 120 с (127.0.0.1:1234)')

        with patch('rag1.web.lm_studio_chat', side_effect=fake_timeout):
            resp = self.client.post('/api/ask', json={'question': 'ORION-913?', 'mode': 'lexical'})
        self.assertEqual(resp.status_code, 504)
        self.assertEqual(call_count, 1)
        self.assertIn('Ожидание LM Studio', resp.json()['detail'])

        def fake_stream_timeout(*_a, **_kw):
            yield {'type': 'token', 'text': 'Partial '}
            raise LmStudioTimeoutError('LM Studio перестал отвечать (таймаут чтения 120 с)')

        with patch('rag1.web.lm_studio_chat_stream', side_effect=fake_stream_timeout):
            s_resp = self.client.post('/api/ask/stream', json={'question': 'ORION-913?', 'mode': 'lexical'})
        self.assertEqual(s_resp.status_code, 200)
        events = self._parse_sse(s_resp.text)
        err_payload = [d for ev, d in events if ev == 'error'][0]
        self.assertEqual(err_payload['stage'], 'lm_generate')
        self.assertEqual(err_payload['partial_answer'], 'Partial ')
        self.assertIn('Генерация ответа', err_payload['detail'])
        self.assertEqual([s['status'] for s in err_payload['stages']][-1], 'error')

    def test_static_js_does_not_use_inner_html(self):
        js = (Path(__file__).resolve().parents[1] / 'rag1' / 'static' / 'app.js').read_text(encoding='utf-8')
        self.assertNotIn('innerHTML', js)

    def test_live_http_stream_emits_rerank_running_before_rerank_completes(self):
        import http.client
        import socket
        import threading
        import time
        import uvicorn

        self.client.post('/api/index', json={'path': str(self.pdf), 'mode': 'lexical'})
        with self.app.state.rag.lock:
            self.app.state.rag.index_mode = 'hybrid'

        allow_rerank_finish = threading.Event()

        def blocking_rerank(_q, texts):
            if not allow_rerank_finish.wait(timeout=5):
                raise RuntimeError('rerank running event was buffered until rerank finished')
            return [1.0 for _ in texts]

        def fake_dense(_conn, _q, *, limit, model=''):
            del model
            return [Hit(1, str(self.pdf), 1, 'Alpha signal code is ORION-913.', 0.9)][:limit]

        def fake_stream(_model, _messages):
            yield {'type': 'token', 'text': 'ORION-913'}
            yield {'type': 'done', 'answer': 'ORION-913', 'usage': None, 'finish_reason': 'stop'}

        self.app.state.rag.reranker = blocking_rerank

        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]

        config = uvicorn.Config(self.app, host='127.0.0.1', port=port, log_level='error')
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)

        with patch('rag1.vectors.search_dense', side_effect=fake_dense), \
             patch('rag1.web.lm_studio_chat_stream', side_effect=fake_stream):
            thread.start()
            try:
                for _ in range(50):
                    try:
                        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
                        conn.request('GET', '/api/health')
                        if conn.getresponse().status == 200:
                            conn.close()
                            break
                        conn.close()
                    except OSError:
                        time.sleep(0.05)

                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
                body = json.dumps({'question': 'ORION-913?', 'mode': 'hybrid'})
                conn.request('POST', '/api/ask/stream', body=body, headers={'Content-Type': 'application/json'})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)

                seen_stages = []
                saw_rerank_running_before_finish = False
                done_received = False
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode('utf-8').strip()
                    if not line.startswith('data:'):
                        continue
                    payload = json.loads(line[5:].strip())
                    if 'id' in payload and 'status' in payload:
                        seen_stages.append((payload['id'], payload['status']))
                        if payload['id'] == 'rerank' and payload['status'] == 'running':
                            saw_rerank_running_before_finish = True
                            allow_rerank_finish.set()
                    if 'answer' in payload:
                        done_received = True
                        break
                conn.close()
            finally:
                server.should_exit = True
                thread.join(timeout=5)

        self.assertTrue(saw_rerank_running_before_finish)
        self.assertTrue(done_received)
        self.assertIn(('rerank', 'running'), seen_stages)
        self.assertIn(('rerank', 'done'), seen_stages)

    def test_sources_match_exact_context_char_prompt_budget(self):
        with self.app.state.rag.lock:
            conn = sqlite3.connect(':memory:', check_same_thread=False)
            self.app.state.rag.connection = conn
            self.app.state.rag.index_mode = 'lexical'

        hits = [
            Hit(1, 'a.pdf', 1, 'A' * 7000, -2.0),
            Hit(2, 'b.pdf', 2, 'B' * 7000, -1.0),
        ]
        captured_messages = []

        def fake_chat(_model, messages):
            captured_messages.extend(messages)
            return 'Answer [S1].'

        with patch('rag1.web.search', return_value=hits), \
             patch('rag1.web.lm_studio_chat', side_effect=fake_chat):
            resp = self.client.post('/api/ask', json={'question': 'test', 'mode': 'lexical', 'limit': 10})
        self.assertEqual(resp.status_code, 200)
        sources = resp.json()['sources']
        self.assertEqual([s['id'] for s in sources], ['S1'])
        self.assertEqual(sources[0]['filename'], 'a.pdf')
        self.assertIn('[S1] a.pdf, стр. 1', captured_messages[1]['content'])
        self.assertNotIn('[S2]', captured_messages[1]['content'])

    def test_web_demotes_control_questions_and_allows_custom_demote_phrases(self):
        with self.app.state.rag.lock:
            conn = sqlite3.connect(':memory:', check_same_thread=False)
            self.app.state.rag.connection = conn
            self.app.state.rag.index_mode = 'lexical'

        hits = [
            Hit(1, 'quiz.pdf', 1, 'Вопросы рубежного контроля: тема 1', -5.0),
            Hit(2, 'lecture.pdf', 2, 'Полезный ответ по теме 1.', -1.0),
        ]
        with patch('rag1.web.search', return_value=hits), \
             patch('rag1.web.lm_studio_chat', return_value='Ответ [S1].'):
            resp_default = self.client.post('/api/ask', json={'question': 'тема 1', 'mode': 'lexical'})
            resp_custom = self.client.post(
                '/api/ask',
                json={'question': 'тема 1', 'mode': 'lexical', 'demote_phrases': ['Полезный ответ']},
            )
        self.assertEqual([s['filename'] for s in resp_default.json()['sources']], ['lecture.pdf', 'quiz.pdf'])
        self.assertEqual([s['filename'] for s in resp_custom.json()['sources']], ['quiz.pdf', 'lecture.pdf'])

    def test_web_hybrid_skips_reranker_by_default_and_serves_favicon(self):
        with patch('rag1.web._check_lm_studio', return_value=(True, 'LM Studio OK')):
            health = self.client.get('/api/health').json()
        self.assertIsNone(health['rerank_model'])
        fav = self.client.get('/favicon.ico')
        self.assertEqual(fav.status_code, 200)
        self.assertEqual(fav.headers['content-type'], 'image/svg+xml')

        self.client.post('/api/index', json={'path': str(self.pdf), 'mode': 'lexical'})
        with self.app.state.rag.lock:
            self.app.state.rag.index_mode = 'hybrid'

        def fake_dense(_conn, _q, *, limit, model=''):
            del model
            return [Hit(1, str(self.pdf), 1, 'Alpha signal code is ORION-913.', 0.9)][:limit]

        def fake_stream(_model, _messages):
            yield {'type': 'token', 'text': 'ORION-913'}
            yield {'type': 'done', 'answer': 'ORION-913', 'usage': None, 'finish_reason': 'stop'}

        with patch('rag1.vectors.search_dense', side_effect=fake_dense), \
             patch('rag1.web.lm_studio_chat_stream', side_effect=fake_stream):
            s_resp = self.client.post('/api/ask/stream', json={'question': 'ORION-913?', 'mode': 'hybrid'})
        self.assertEqual(s_resp.status_code, 200)
        events = self._parse_sse(s_resp.text)
        done_payload = [d for ev, d in events if ev == 'done'][0]
        self.assertEqual([s['id'] for s in done_payload['stages']], ['bm25', 'dense', 'context', 'lm_wait', 'lm_generate'])

    def test_admin_monitor_tracks_online_clients_usage_and_reset(self):
        from fastapi.testclient import TestClient
        from rag1.web import create_app

        app = create_app(public_host='rag.example', user_password='friend-secret', admin_password='admin-secret')
        with TestClient(app, base_url='http://127.0.0.1:8000') as admin_cli:
            admin_cli.post('/api/index', json={'path': str(self.pdf), 'mode': 'lexical'}, auth=('admin', 'admin-secret'))

            def fake_stream(_model, _messages):
                yield {'type': 'token', 'text': 'ORION-913'}
                yield {
                    'type': 'done',
                    'answer': 'ORION-913',
                    'usage': {
                        'prompt_tokens': 120,
                        'completion_tokens': 30,
                        'completion_tokens_details': {'reasoning_tokens': 10},
                    },
                    'finish_reason': 'stop',
                }

            with TestClient(app, base_url='https://rag.example') as guest_cli:
                self.assertEqual(
                    guest_cli.post('/api/admin/usage/reset', auth=('user', 'friend-secret')).status_code,
                    404,
                )
                with patch('rag1.web._check_lm_studio', return_value=(True, 'OK')):
                    guest_cli.get(
                        '/api/health',
                        auth=('user', 'friend-secret'),
                        headers={'X-Client-Id': 'friend_abc1', 'X-Forwarded-For': '100.64.0.12'},
                    )
                with patch('rag1.web.lm_studio_chat_stream', side_effect=fake_stream):
                    resp = guest_cli.post(
                        '/api/ask/stream',
                        auth=('user', 'friend-secret'),
                        headers={
                            'Origin': 'https://rag.example',
                            'X-Client-Id': 'friend_abc1',
                            'X-Forwarded-For': '100.64.0.12',
                        },
                        json={'question': 'ORION-913?'},
                    )
                self.assertEqual(resp.status_code, 200)

            # Admin polling with X-Client-Role=admin does not create an extra user entry
            with patch('rag1.web._check_lm_studio', return_value=(True, 'OK')):
                admin_cli.get('/api/health', headers={'X-Client-Id': 'adm_1111', 'X-Client-Role': 'admin'})

            mon = admin_cli.get('/api/admin/status', auth=('admin', 'admin-secret')).json()['monitor']
            self.assertEqual(mon['online_users'], 1)
            self.assertEqual(mon['online_public'], 1)
            self.assertEqual(mon['total_requests'], 1)
            self.assertEqual(mon['completed_requests'], 1)
            self.assertEqual(mon['prompt_tokens'], 120)
            self.assertEqual(mon['completion_tokens'], 30)
            self.assertEqual(mon['reasoning_tokens'], 10)
            self.assertEqual(mon['total_tokens'], 150)
            self.assertEqual(len(mon['clients']), 1)
            self.assertEqual(mon['clients'][0]['channel'], 'public')
            self.assertIn('100.64.0.12', mon['clients'][0]['label'])

            reset = admin_cli.post('/api/admin/usage/reset', auth=('admin', 'admin-secret'))
            self.assertEqual(reset.status_code, 200)
            mon_after = reset.json()['monitor']
            self.assertEqual(mon_after['total_requests'], 0)
            self.assertEqual(mon_after['total_tokens'], 0)
            self.assertEqual(mon_after['online_users'], 1)

    def test_sse_emits_keepalive_ping_during_slow_generation(self):
        import time

        self.client.post('/api/index', json={'path': str(self.pdf), 'mode': 'lexical'})

        def slow_stream(_model, _messages):
            time.sleep(0.08)
            yield {'type': 'token', 'text': 'ORION-913'}
            yield {'type': 'done', 'answer': 'ORION-913', 'usage': None, 'finish_reason': 'stop'}

        with patch('rag1.web.SSE_KEEPALIVE_SECONDS', 0.02), \
             patch('rag1.web.lm_studio_chat_stream', side_effect=slow_stream):
            resp = self.client.post('/api/ask/stream', json={'question': 'ORION-913?', 'mode': 'lexical'})
        self.assertEqual(resp.status_code, 200)
        self.assertIn(': ping\n\n', resp.text)
        events = self._parse_sse(resp.text)
        self.assertEqual([d for ev, d in events if ev == 'done'][0]['answer'], 'ORION-913')

    def test_admin_parse_xlsx_extracts_questions_and_is_blocked_for_guests(self):
        import io
        import zipfile
        from fastapi.testclient import TestClient
        from rag1.web import create_app

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as zf:
            zf.writestr(
                'xl/sharedStrings.xml',
                '<sst><si><t>Первый вопрос?</t></si><si><t>Второй   вопрос?</t></si></sst>',
            )
            zf.writestr(
                'xl/worksheets/sheet1.xml',
                '<worksheet><sheetData>'
                '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'
                '<row r="2"><c r="A2" t="s"><v>1</v></c></row>'
                '<row r="3"><c r="A3" t="inlineStr"><is><t>Третий вопрос?</t></is></c></row>'
                '</sheetData></worksheet>',
            )

        resp = self.client.post('/api/admin/parse-xlsx', content=buf.getvalue())
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()['questions'], ['Первый вопрос?', 'Второй вопрос?', 'Третий вопрос?'])
        self.assertEqual(self.client.post('/api/admin/parse-xlsx', content=b'not-a-zip').status_code, 400)

        app = create_app(public_host='rag.example', user_password='friend-secret', admin_password='admin-secret')
        with TestClient(app, base_url='https://rag.example') as guest_cli:
            self.assertEqual(
                guest_cli.post('/api/admin/parse-xlsx', auth=('user', 'friend-secret'), content=buf.getvalue()).status_code,
                404,
            )

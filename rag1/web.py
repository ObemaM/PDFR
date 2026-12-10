"""Локальный веб-интерфейс FastAPI для RAG-1 (127.0.0.1, SQLite :memory:)."""

from __future__ import annotations

import base64
import binascii
import hmac
import io
import json
import os
import queue
import re
import sqlite3
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from http.client import HTTPConnection
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag1.hybrid import search_hybrid
from rag1.indexer import index_pdf, pdf_files, prepare_index
from rag1.lmstudio import (
    DEFAULT_EMBEDDING_MODEL,
    LmStudioTimeoutError,
    lm_studio_chat,
    lm_studio_chat_stream,
)
from rag1.ocr import OcrExtractor, default_ocr_extractor
from rag1.pipeline import (
    NO_EVIDENCE,
    Hit,
    build_messages,
    default_context_chars,
    demote_hits,
    search,
    select_context_hits,
)
from rag1.reranker import DEFAULT_RERANK_MODEL, LocalCrossEncoder

DEFAULT_CHAT_MODEL = os.environ.get('RAG1_CHAT_MODEL', 'qwen3.8-9b-distill-uncensored-heretic')
DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8000
DEFAULT_WEB_CANDIDATES = 20
SSE_KEEPALIVE_SECONDS = 8.0
MAX_XLSX_BYTES = 2 * 1024 * 1024
MAX_XLSX_UNZIPPED_BYTES = 10 * 1024 * 1024
ONLINE_WINDOW_SECONDS = 90.0
MAX_TRACKED_CLIENTS = 200
_CLIENT_ID_RE = re.compile(r'^[A-Za-z0-9_-]{6,40}$')
LOOPBACK_HOSTS = {'127.0.0.1', 'localhost', '::1'}
STATIC_DIR = Path(__file__).resolve().parent / 'static'

STAGE_LABELS = {
    'pdf_read': 'Чтение PDF',
    'ocr': 'OCR изображений',
    'embeddings': 'Вычисление эмбеддингов',
    'bm25': 'Поиск BM25',
    'dense': 'Векторный поиск (dense)',
    'rerank': 'Локальный реранкер',
    'context': 'Сборка контекста',
    'lm_wait': 'Ожидание LM Studio',
    'lm_generate': 'Генерация ответа',
}


class IndexRequest(BaseModel):
    path: str
    mode: Literal['hybrid', 'lexical'] = 'hybrid'
    ocr: bool = False


class AskRequest(BaseModel):
    question: str
    mode: Literal['hybrid', 'lexical'] | None = None
    limit: int = Field(default=10, ge=1, le=20)
    demote_phrases: list[str] | None = None


@dataclass
class AppState:
    chat_model: str = DEFAULT_CHAT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    rerank_model: str = DEFAULT_RERANK_MODEL
    lock: threading.Lock = field(default_factory=threading.Lock)
    connection: sqlite3.Connection | None = None
    index_mode: Literal['hybrid', 'lexical'] | None = None
    indexed_path: str | None = None
    reranker: LocalCrossEncoder | None = None
    ocr_extractor: OcrExtractor | None = None
    jobs_lock: threading.Lock = field(default_factory=threading.Lock)
    index_job: threading.Event | None = None
    index_stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    index_summary: dict[str, Any] | None = None
    index_result: str = ''
    active_answers: int = 0
    started_at: float = field(default_factory=time.time)
    total_requests: int = 0
    completed_requests: int = 0
    cancelled_requests: int = 0
    error_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    clients: dict[str, dict[str, Any]] = field(default_factory=dict)

    def close_connection(self) -> None:
        with self.lock:
            conn = self.connection
            self.connection = None
            self.index_mode = None
            self.indexed_path = None
        if conn is not None:
            conn.close()


class IndexCancelled(Exception):
    pass


class _StageTracker:
    """Упорядоченная история этапов и их фактических длительностей."""

    def __init__(self, emit: Callable[[str, dict[str, Any]], None] | None = None) -> None:
        self._emit = emit
        self._started_at: dict[str, float] = {}
        self._records: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self.active_id: str | None = None

    def start(self, stage_id: str, detail: str = '') -> dict[str, Any]:
        if stage_id not in self._records:
            self._order.append(stage_id)
        self._started_at[stage_id] = time.perf_counter()
        self.active_id = stage_id
        record = {
            'id': stage_id,
            'label': STAGE_LABELS.get(stage_id, stage_id),
            'status': 'running',
            'detail': detail,
            'duration_ms': None,
        }
        self._records[stage_id] = record
        if self._emit is not None:
            self._emit('stage', dict(record))
        return record

    def update(self, stage_id: str, detail: str) -> dict[str, Any]:
        record = self._records.get(stage_id)
        if record is None:
            return self.start(stage_id, detail)
        record['detail'] = detail
        if self._emit is not None:
            self._emit('stage', dict(record))
        return record

    def finish(
        self,
        stage_id: str,
        detail: str = '',
        *,
        duration_ms: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if stage_id not in self._records:
            self._order.append(stage_id)
        if duration_ms is None:
            started = self._started_at.get(stage_id, time.perf_counter())
            duration_ms = round((time.perf_counter() - started) * 1000, 1)
        record = {
            'id': stage_id,
            'label': STAGE_LABELS.get(stage_id, stage_id),
            'status': 'done',
            'detail': detail,
            'duration_ms': round(duration_ms, 1),
        }
        if extra:
            record.update(extra)
        self._records[stage_id] = record
        if self.active_id == stage_id:
            self.active_id = None
        if self._emit is not None:
            self._emit('stage', dict(record))
        return record

    def fail_active(self, detail: str = '') -> dict[str, Any] | None:
        primary: dict[str, Any] | None = None
        now = time.perf_counter()
        for stage_id in self._order:
            current = self._records.get(stage_id)
            if current is None or current.get('status') != 'running':
                continue
            started = self._started_at.get(stage_id, now)
            duration_ms = round((now - started) * 1000, 1)
            record = {
                'id': stage_id,
                'label': STAGE_LABELS.get(stage_id, stage_id),
                'status': 'error',
                'detail': detail if stage_id == self.active_id and detail else current.get('detail', ''),
                'duration_ms': duration_ms,
            }
            self._records[stage_id] = record
            if self._emit is not None:
                self._emit('stage', dict(record))
            if stage_id == self.active_id or primary is None:
                primary = record
        self.active_id = None
        return primary

    def summary(self) -> list[dict[str, Any]]:
        return [dict(self._records[stage_id]) for stage_id in self._order]


class _TimedOcrProxy:
    """Прокси вокруг OcrExtractor для замера времени OCR без дублирования логики индексатора."""

    def __init__(
        self,
        extractor: OcrExtractor,
        on_page: Callable[[int], None],
    ) -> None:
        self._extractor = extractor
        self._on_page = on_page
        self.elapsed_s = 0.0
        self.pages_processed = 0

    def validate(self) -> None:
        self._extractor.validate()

    def version_tag(self, base_version: int) -> int:
        return self._extractor.version_tag(base_version)

    def extract_page(self, pdf: Any, page: Any) -> tuple[str, bool]:
        t0 = time.perf_counter()
        text, ran_ocr = self._extractor.extract_page(pdf, page)
        if ran_ocr:
            self.elapsed_s += time.perf_counter() - t0
            self.pages_processed += 1
            self._on_page(self.pages_processed)
        return text, ran_ocr


def _is_trusted_loopback_host(host_header: str) -> bool:
    host = host_header.strip()
    if not host:
        return False
    if host.startswith('['):
        end = host.find(']')
        if end == -1:
            return False
        name = host[1:end].lower()
        rest = host[end + 1:]
        if rest and not (rest.startswith(':') and rest[1:].isdigit()):
            return False
        return name == '::1'
    name, sep, port = host.partition(':')
    if sep and not port.isdigit():
        return False
    return name.lower() in {'127.0.0.1', 'localhost'}


def _check_lm_studio() -> tuple[bool, str]:
    try:
        with closing(HTTPConnection('127.0.0.1', 1234, timeout=2)) as client:
            client.request('GET', '/v1/models')
            response = client.getresponse()
            response.read()
        if response.status == 200:
            return True, 'LM Studio доступен на 127.0.0.1:1234'
        return False, f'LM Studio ответил HTTP {response.status}'
    except OSError:
        return False, 'LM Studio недоступен на 127.0.0.1:1234'


def _sse(event: str, data: dict[str, Any]) -> str:
    return f'event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'


def _queue_sse_stream(
    run_fn: Callable[[Callable[[str, dict[str, Any]], None], threading.Event], None],
) -> StreamingResponse:
    events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()
    cancel_event = threading.Event()

    def emit(event: str, payload: dict[str, Any]) -> None:
        if not cancel_event.is_set():
            events.put((event, payload))

    def worker() -> None:
        try:
            run_fn(emit, cancel_event)
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream_events() -> Iterator[str]:
        try:
            while True:
                try:
                    item = events.get(timeout=SSE_KEEPALIVE_SECONDS)
                except queue.Empty:
                    yield ': ping\n\n'
                    continue
                if item is None:
                    break
                event_name, payload = item
                yield _sse(event_name, payload)
        finally:
            cancel_event.set()

    return StreamingResponse(
        stream_events(),
        media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


def _index_into_memory(
    source_path: str,
    mode: Literal['hybrid', 'lexical'],
    embedding_model: str,
    reranker: LocalCrossEncoder | None,
    *,
    ocr: bool = False,
    ocr_extractor: OcrExtractor | None = None,
    tracker: _StageTracker | None = None,
    checkpoint: Callable[[], None],
) -> tuple[sqlite3.Connection, dict[str, Any]]:
    clean_path = source_path.strip().strip('"').strip("'")
    if not clean_path:
        raise ValueError('Укажи путь к PDF-файлу или папке.')

    if ocr:
        if ocr_extractor is None:
            ocr_extractor = default_ocr_extractor()
        ocr_extractor.validate()

    sources = pdf_files(Path(clean_path).expanduser())
    connection = sqlite3.connect(':memory:', check_same_thread=False)
    stages = tracker or _StageTracker()

    try:
        connection.execute('PRAGMA temp_store = MEMORY')
        prepare_index(connection)

        files_ok = 0
        total_pages = 0
        total_chunks = 0
        total_ocr_pages = 0
        pages_without_text: list[dict[str, Any]] = []
        warnings: list[str] = []

        stages.start('pdf_read', f'0/{len(sources)} файлов')
        ocr_proxy: _TimedOcrProxy | None = None
        if ocr and ocr_extractor is not None:
            def _on_ocr_page(count: int) -> None:
                stages.update('ocr', f'{count} стр.')

            stages.start('ocr', '0 стр.')
            ocr_proxy = _TimedOcrProxy(ocr_extractor, _on_ocr_page)

        t_read_start = time.perf_counter()
        for idx, pdf in enumerate(sources, start=1):
            checkpoint()
            try:
                result = index_pdf(
                    connection,
                    pdf,
                    ocr=ocr,
                    ocr_extractor=ocr_proxy,  # type: ignore[arg-type]
                    checkpoint=checkpoint,
                )
            except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
                warnings.append(f'{pdf.name}: {error}')
                stages.update('pdf_read', f'{idx}/{len(sources)} файлов · {total_pages} стр.')
                continue
            files_ok += 1
            total_pages += result.page_count
            total_chunks += result.chunk_count
            total_ocr_pages += result.ocr_pages
            stages.update(
                'pdf_read',
                f'{idx}/{len(sources)} файлов · {total_pages} стр. · {total_chunks} фрагм.',
            )
            if result.pages_without_text:
                pages_without_text.append({
                    'filename': pdf.name,
                    'pages': list(result.pages_without_text),
                })

        checkpoint()
        total_read_s = time.perf_counter() - t_read_start
        ocr_s = ocr_proxy.elapsed_s if ocr_proxy is not None else 0.0
        pdf_only_ms = max(0.0, (total_read_s - ocr_s) * 1000)

        if files_ok == 0:
            detail = '; '.join(warnings) if warnings else 'Не удалось проиндексировать ни одного PDF.'
            raise ValueError(detail)

        stages.finish(
            'pdf_read',
            f'{files_ok}/{len(sources)} файлов · {total_pages} стр. · {total_chunks} фрагм.',
            duration_ms=pdf_only_ms,
        )
        if ocr:
            stages.finish('ocr', f'{total_ocr_pages} стр.', duration_ms=ocr_s * 1000)

        embeddings_count = 0
        if mode == 'hybrid':
            from rag1.vectors import build_embeddings

            stages.start('embeddings', f'0/{total_chunks} фрагм.')
            if reranker is not None:
                reranker.validate()

            def _on_batch(written: int, total: int) -> None:
                checkpoint()
                stages.update('embeddings', f'{written}/{total} фрагм.')

            checkpoint()
            embeddings_count, remaining = build_embeddings(
                connection,
                embedding_model,
                on_batch=_on_batch,
            )
            if remaining:
                raise RuntimeError('Не для всех фрагментов удалось вычислить эмбеддинги.')
            stages.finish('embeddings', f'{embeddings_count}/{total_chunks} фрагм.')

        summary = {
            'path': clean_path,
            'mode': mode,
            'ocr': ocr,
            'ocr_pages': total_ocr_pages,
            'files_indexed': files_ok,
            'files_total': len(sources),
            'page_count': total_pages,
            'chunk_count': total_chunks,
            'embeddings_count': embeddings_count,
            'pages_without_text': pages_without_text,
            'warnings': warnings,
            'stages': stages.summary(),
        }
        return connection, summary
    except Exception:
        connection.close()
        raise


def _retrieve_and_build_prompt(
    state: AppState,
    request: AskRequest,
    tracker: _StageTracker,
) -> tuple[list[Hit], list[Hit], list[dict[str, str]]]:
    question = request.question.strip()
    if not question:
        raise ValueError('Введи непустой вопрос.')

    with state.lock:
        if state.connection is None:
            raise ValueError('Индекс ещё не загружен. Обратитесь к администратору.')

        if request.mode is None:
            request.mode = state.index_mode
        if request.mode == 'lexical':
            tracker.start('bm25')
            t_bm = time.perf_counter()
            raw_hits = search(state.connection, question, limit=max(DEFAULT_WEB_CANDIDATES, request.limit))
            hits = demote_hits(raw_hits, request.demote_phrases, higher_is_better=False)[:request.limit]
            tracker.finish('bm25', f'{len(hits)} канд.', duration_ms=(time.perf_counter() - t_bm) * 1000)
        else:
            if state.index_mode != 'hybrid':
                raise ValueError(
                    'Индекс собран в режиме BM25 без эмбеддингов: '
                    'нажми Индексировать в режиме Гибридный (Hybrid).'
                )

            def _on_hybrid_stage(stage_id: str, payload: dict[str, Any]) -> None:
                status = payload.get('status')
                if status == 'running':
                    detail = f'{payload["pool"]} канд.' if 'pool' in payload else ''
                    tracker.start(stage_id, detail)
                elif status == 'done':
                    if stage_id in ('bm25', 'dense'):
                        detail = f'{payload["count"]} канд.'
                    elif stage_id == 'rerank':
                        detail = f'{payload["pool"]} → {payload["count"]} фрагм.'
                    else:
                        detail = ''
                    tracker.finish(stage_id, detail, duration_ms=payload.get('duration_ms'))

            hits = search_hybrid(
                state.connection,
                question,
                limit=request.limit,
                candidate_limit=DEFAULT_WEB_CANDIDATES,
                model=state.embedding_model,
                rerank=state.reranker,
                use_reranker=state.reranker is not None,
                on_stage=_on_hybrid_stage,
                demote_phrases=request.demote_phrases,
            )

    if not hits:
        return [], [], []

    context_budget = default_context_chars()
    tracker.start('context')
    t_ctx = time.perf_counter()
    used_hits = select_context_hits(hits, max_context_chars=context_budget)
    messages = build_messages(question, used_hits, max_context_chars=context_budget)
    context_chars = sum(len(m['content']) for m in messages[1:])
    tracker.finish(
        'context',
        f'{len(used_hits)}/{len(hits)} ист. · {context_chars}/{context_budget} симв.',
        duration_ms=(time.perf_counter() - t_ctx) * 1000,
    )
    return hits, used_hits, messages


def _format_sources(used_hits: list[Hit]) -> list[dict[str, Any]]:
    return [
        {
            'id': f'S{number}',
            'filename': Path(hit.source_path).name,
            'page_number': hit.page_number,
            'text': hit.text,
            'score': round(float(hit.score), 4),
        }
        for number, hit in enumerate(used_hits, start=1)
    ]


def _swap_connection(state: AppState, new_conn: sqlite3.Connection, summary: dict[str, Any]) -> None:
    old_conn: sqlite3.Connection | None = None
    with state.lock:
        old_conn = state.connection
        state.connection = new_conn
        state.index_mode = summary['mode']
        state.indexed_path = summary['path']
    if old_conn is not None:
        old_conn.close()


def _stage_index(
    connection: sqlite3.Connection, summary: dict[str, Any],
    destination: Path, checkpoint: Callable[[], None],
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        with connection:
            connection.execute('CREATE TABLE rag_web_index (summary TEXT NOT NULL)')
            connection.execute('INSERT INTO rag_web_index VALUES (?)', (json.dumps(summary),))
        with closing(sqlite3.connect(staged)) as backup:
            connection.backup(backup, pages=64, progress=lambda *_: checkpoint())
        return staged
    except Exception:
        staged.unlink(missing_ok=True)
        raise


def _restore_index(state: AppState, path: Path) -> None:
    connection = sqlite3.connect(':memory:', check_same_thread=False)
    try:
        with closing(sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True)) as saved:
            saved.backup(connection)
        summary = json.loads(connection.execute('SELECT summary FROM rag_web_index').fetchone()[0])
        _swap_connection(state, connection, summary)
        state.index_summary = summary
    except Exception:
        connection.close()
        raise


def _authorized(header: str, username: str, password: str) -> bool:
    scheme, _, encoded = header.partition(' ')
    if scheme.lower() != 'basic':
        return False
    try:
        value = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        return False
    return hmac.compare_digest(value, f'{username}:{password}'.encode())



def create_app(
    *,
    chat_model: str = DEFAULT_CHAT_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    index_file: Path | None = None,
    public_host: str = '',
    user_password: str = '',
    admin_password: str = '',
) -> FastAPI:
    public_host = public_host.strip().lower()
    if public_host and (not user_password or not admin_password or user_password == admin_password):
        raise ValueError('Для доступа друзей задайте разные RAG1_USER_PASSWORD и RAG1_ADMIN_PASSWORD.')
    use_reranker = os.environ.get('RAG1_USE_RERANKER', '').strip().lower() in {'1', 'true', 'yes', 'on'}
    state = AppState(
        chat_model=chat_model,
        embedding_model=embedding_model,
        rerank_model=rerank_model,
        reranker=LocalCrossEncoder(model_name=rerank_model) if use_reranker else None,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            if index_file is not None and index_file.exists():
                _restore_index(state, index_file)
            yield
        finally:
            state.close_connection()

    app = FastAPI(title='PDFR', docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.rag = state

    @app.middleware('http')
    async def require_loopback_host(request: Request, call_next):
        host_header = request.headers.get('host', '').strip()
        public = bool(public_host and host_header.lower() == public_host)
        if not public and not _is_trusted_loopback_host(host_header):
            return PlainTextResponse('Invalid host header', status_code=400)
        path = request.url.path
        admin = path in {'/admin', '/static/admin.html'} or path.startswith('/api/admin') or path.startswith('/api/index')
        request.state.public = public
        assets = {'/static/style.css', '/static/app.js', '/static/markdown.js', '/static/vue.global.prod.js'}
        if path.startswith('/static/') and path not in assets:
            return PlainTextResponse('Not found', status_code=404)
        if public and path not in {'/', '/api/health', '/api/ask/stream', '/favicon.ico', *assets}:
            return PlainTextResponse('Not found', status_code=404)
        origin = request.headers.get('origin')
        if origin is not None:
            parsed = urllib.parse.urlsplit(origin.strip())
            if (
                parsed.scheme.lower() != ('https' if public else request.url.scheme.lower())
                or parsed.netloc.lower() != host_header.lower()
            ):
                return PlainTextResponse('Cross-origin request rejected', status_code=403)
        password = user_password if public else admin_password if admin else ''
        username = 'user' if public else 'admin'
        if password and not _authorized(request.headers.get('authorization', ''), username, password):
            return PlainTextResponse(
                'Требуется вход', status_code=401,
                headers={'WWW-Authenticate': f'Basic realm="RAG {username}", charset="UTF-8"'},
            )
        return await call_next(request)

    app.mount('/static', StaticFiles(directory=str(STATIC_DIR)), name='static')

    @app.get('/')
    def index_page(request: Request) -> FileResponse:
        _touch_client(state, request)
        return FileResponse(STATIC_DIR / 'index.html')

    @app.get('/admin')
    def admin_page() -> FileResponse:
        return FileResponse(STATIC_DIR / 'admin.html')

    @app.get('/favicon.ico')
    def favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / 'pdfr.svg', media_type='image/svg+xml')

    @app.get('/api/health')
    def health(request: Request) -> dict[str, Any]:
        is_admin_client = not request.state.public and request.headers.get('x-client-role') == 'admin'
        if not is_admin_client:
            _touch_client(state, request)
        if request.state.public:
            lm_ok, _ = _check_lm_studio()
            return {'lm_studio_ok': lm_ok}
        with state.lock:
            indexed = state.connection is not None
            index_mode = state.index_mode
            indexed_path = state.indexed_path
        lm_ok, lm_message = _check_lm_studio()
        return {
            'status': 'ok',
            'indexed': indexed,
            'index_mode': index_mode,
            'indexed_path': indexed_path if not public_host else None,
            'chat_model': state.chat_model,
            'embedding_model': state.embedding_model,
            'rerank_model': state.rerank_model if state.reranker is not None else None,
            'lm_studio_ok': lm_ok,
            'lm_studio_message': lm_message,
        }

    @app.get('/api/admin/status')
    def admin_status() -> dict[str, Any]:
        with state.jobs_lock:
            return {
                'indexing': state.index_job is not None,
                'stopping': state.index_job is not None and state.index_job.is_set(),
                'stages': list(state.index_stages.values()),
                'summary': state.index_summary,
                'index_result': state.index_result,
                'active_answers': state.active_answers,
                'monitor': _build_monitor_snapshot(state),
            }

    @app.post('/api/admin/usage/reset')
    def admin_usage_reset() -> dict[str, Any]:
        with state.jobs_lock:
            _reset_monitor_counters(state)
            return {'ok': True, 'monitor': _build_monitor_snapshot(state)}

    @app.post('/api/admin/parse-xlsx')
    async def admin_parse_xlsx(request: Request) -> dict[str, list[str]]:
        raw = await request.body()
        try:
            questions = _extract_xlsx_questions(raw)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {'questions': questions}

    @app.post('/api/index/stop')
    def stop_index() -> dict[str, bool]:
        with state.jobs_lock:
            if state.index_job is None or state.index_result == 'done':
                return {'stopping': False}
            state.index_job.set()
            return {'stopping': True}

    def _run_index(request: IndexRequest, emit=None) -> dict[str, Any]:
        with state.jobs_lock:
            if state.index_job is not None:
                raise RuntimeError('Индексация уже выполняется.')
            job = threading.Event()
            state.index_job = job
            state.index_stages = {}
            state.index_result = 'running'

        def checkpoint() -> None:
            if job.is_set():
                raise IndexCancelled('Индексация остановлена. Активный индекс сохранён.')

        def report(event, payload):
            if event == 'stage':
                with state.jobs_lock:
                    state.index_stages[payload['id']] = dict(payload)
            if emit is not None:
                emit(event, payload)

        tracker = _StageTracker(emit=report)
        staged = None
        new_conn = None
        try:
            if request.ocr and state.ocr_extractor is None:
                state.ocr_extractor = default_ocr_extractor()
            new_conn, summary = _index_into_memory(
                request.path,
                request.mode,
                state.embedding_model,
                state.reranker,
                ocr=request.ocr,
                ocr_extractor=state.ocr_extractor,
                tracker=tracker,
                checkpoint=checkpoint,
            )
            checkpoint()
            if index_file is not None:
                staged = _stage_index(new_conn, summary, index_file, checkpoint)
            with state.lock:
                with state.jobs_lock:
                    checkpoint()
                    if staged is not None:
                        staged.replace(index_file)
                    old_conn = state.connection
                    state.connection = new_conn
                    state.index_mode = request.mode
                    state.indexed_path = summary['path']
                    new_conn = None
                    state.index_summary = summary
                    state.index_result = 'done'
            if old_conn is not None:
                old_conn.close()
            return summary
        except Exception as error:
            tracker.fail_active()
            with state.jobs_lock:
                state.index_result = 'cancelled' if isinstance(error, IndexCancelled) else 'error'
            raise
        finally:
            if new_conn is not None:
                new_conn.close()
            if staged is not None:
                staged.unlink(missing_ok=True)
            with state.jobs_lock:
                state.index_job = None

    @app.post('/api/index')
    def api_index(request: IndexRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            summary = _run_index(request)
        except IndexCancelled as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except ModuleNotFoundError as error:
            raise HTTPException(
                status_code=500,
                detail=f'Отсутствует зависимость ({error.name}). Установи extras .[hybrid,web].',
            ) from error
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except (RuntimeError, sqlite3.Error) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        summary['total_ms'] = round((time.perf_counter() - t0) * 1000, 1)
        return summary

    @app.post('/api/index/stream')
    def api_index_stream(request: IndexRequest) -> StreamingResponse:
        def run_index(
            emit: Callable[[str, dict[str, Any]], None],
            cancel_event: threading.Event,
        ) -> None:
            del cancel_event
            t_start = time.perf_counter()
            stages = {}

            def forward(event, payload):
                if event == 'stage':
                    stages[payload['id']] = payload
                emit(event, payload)

            try:
                summary = _run_index(request, emit=forward)
                summary['total_ms'] = round((time.perf_counter() - t_start) * 1000, 1)
                emit('done', summary)
            except ModuleNotFoundError as error:
                emit('error', {
                    'detail': f'Отсутствует зависимость ({error.name}). Установи extras .[hybrid,web].',
                    'elapsed_ms': round((time.perf_counter() - t_start) * 1000, 1),
                    'stages': list(stages.values()),
                })
            except (OSError, ValueError, RuntimeError, IndexCancelled, sqlite3.Error) as error:
                emit('error', {
                    'detail': str(error),
                    'cancelled': isinstance(error, IndexCancelled),
                    'elapsed_ms': round((time.perf_counter() - t_start) * 1000, 1),
                    'stages': list(stages.values()),
                })

        return _queue_sse_stream(run_index)

    @app.post('/api/ask')
    def api_ask(request: AskRequest, http: Request) -> dict[str, Any]:
        t_total = time.perf_counter()
        tracker = _StageTracker()
        client_key = _touch_client(state, http)
        _record_ask_start(state, client_key)
        status = 'error'
        try:
            try:
                hits, used_hits, messages = _retrieve_and_build_prompt(state, request, tracker)
            except ModuleNotFoundError as error:
                raise HTTPException(
                    status_code=500,
                    detail=f'Отсутствует зависимость ({error.name}). Установи extras .[hybrid,web].',
                ) from error
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            except RuntimeError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error

            if not hits:
                status = 'done'
                return {
                    'answer': NO_EVIDENCE,
                    'sources': [],
                    'mode': request.mode,
                    'model': state.chat_model,
                    'stages': tracker.summary(),
                    'total_ms': round((time.perf_counter() - t_total) * 1000, 1),
                }

            tracker.start('lm_wait', state.chat_model)
            t_lm = time.perf_counter()
            try:
                answer = lm_studio_chat(state.chat_model, messages)
            except LmStudioTimeoutError as error:
                elapsed_s = time.perf_counter() - t_lm
                tracker.fail_active(f'{elapsed_s:.1f} с')
                raise HTTPException(
                    status_code=504,
                    detail=f'{error} (этап: {STAGE_LABELS["lm_wait"]}, прошло {elapsed_s:.1f} с)',
                ) from error
            except RuntimeError as error:
                elapsed_s = time.perf_counter() - t_lm
                tracker.fail_active(f'{elapsed_s:.1f} с')
                raise HTTPException(status_code=503, detail=str(error)) from error

            tracker.finish('lm_wait', state.chat_model, duration_ms=(time.perf_counter() - t_lm) * 1000)
            status = 'done'
            return {
                'answer': answer,
                'sources': _format_sources(used_hits),
                'mode': request.mode,
                'model': state.chat_model,
                'stages': tracker.summary(),
                'total_ms': round((time.perf_counter() - t_total) * 1000, 1),
            }
        finally:
            _record_ask_finish(state, client_key, status=status)

    @app.post('/api/ask/stream')
    def api_ask_stream(request: AskRequest, http: Request) -> StreamingResponse:
        if not request.question.strip():
            raise HTTPException(status_code=400, detail='Введи непустой вопрос.')
        client_key = _touch_client(state, http)

        def run_ask(
            send: Callable[[str, dict[str, Any]], None],
            cancel_event: threading.Event,
        ) -> None:
            def emit(event: str, payload: dict[str, Any]) -> None:
                if http.state.public:
                    if event == 'stage':
                        return
                    if event == 'done':
                        payload = {key: payload[key] for key in ('answer', 'sources')}
                    if event == 'error':
                        detail = 'Не удалось подготовить ответ.'
                        if payload.get('detail', '').startswith('Индекс ещё не загружен'):
                            detail = 'Индекс ещё не загружен. Обратитесь к администратору.'
                        payload = {'detail': detail, 'partial_answer': payload.get('partial_answer', '')}
                send(event, payload)

            t_total = time.perf_counter()
            tracker = _StageTracker(emit=emit)
            partial_parts: list[str] = []
            stream_iter: Iterator[dict[str, Any]] | None = None
            ask_status = 'error'
            usage_payload: dict[str, Any] | None = None
            _record_ask_start(state, client_key)

            try:
                hits, used_hits, messages = _retrieve_and_build_prompt(state, request, tracker)
                if cancel_event.is_set():
                    ask_status = 'cancelled'
                    return

                if not hits:
                    ask_status = 'done'
                    emit('done', {
                        'answer': NO_EVIDENCE,
                        'sources': [],
                        'mode': request.mode,
                        'model': state.chat_model,
                        'stages': tracker.summary(),
                        'total_ms': round((time.perf_counter() - t_total) * 1000, 1),
                    })
                    return

                sources = _format_sources(used_hits)
                emit('sources', {'sources': sources})

                tracker.start('lm_wait', f'{state.chat_model} (до первого видимого текста)')
                t_wait_start = time.perf_counter()
                first_visible = False
                done_payload: dict[str, Any] | None = None

                stream_iter = lm_studio_chat_stream(state.chat_model, messages)
                for chunk in stream_iter:
                    if cancel_event.is_set():
                        ask_status = 'cancelled'
                        return
                    if chunk['type'] == 'token':
                        if not first_visible:
                            first_visible = True
                            tracker.finish(
                                'lm_wait',
                                'первый видимый токен',
                                duration_ms=(time.perf_counter() - t_wait_start) * 1000,
                            )
                            tracker.start('lm_generate', state.chat_model)
                        piece = chunk['text']
                        partial_parts.append(piece)
                        emit('token', {'text': piece})
                    elif chunk['type'] == 'done':
                        done_payload = chunk

                if cancel_event.is_set():
                    ask_status = 'cancelled'
                    return

                usage_payload = done_payload.get('usage') if isinstance(done_payload, dict) else None
                usage_detail = _format_usage_detail(usage_payload)
                tracker.finish('lm_generate', usage_detail or 'завершено')

                answer = done_payload['answer'] if done_payload else ''.join(partial_parts)
                result_payload: dict[str, Any] = {
                    'answer': answer,
                    'sources': sources,
                    'mode': request.mode,
                    'model': state.chat_model,
                    'stages': tracker.summary(),
                    'total_ms': round((time.perf_counter() - t_total) * 1000, 1),
                }
                if isinstance(usage_payload, dict):
                    result_payload['usage'] = usage_payload
                ask_status = 'done'
                emit('done', result_payload)

            except ModuleNotFoundError as error:
                failed = tracker.fail_active()
                emit('error', {
                    'detail': f'Отсутствует зависимость ({error.name}). Установи extras .[hybrid,web].',
                    'stage': failed['id'] if failed else None,
                    'elapsed_ms': round((time.perf_counter() - t_total) * 1000, 1),
                    'partial_answer': ''.join(partial_parts),
                    'stages': tracker.summary(),
                })
            except (ValueError, LmStudioTimeoutError, RuntimeError) as error:
                failed = tracker.fail_active()
                stage_label = failed['label'] if failed else 'обработка'
                stage_s = (failed['duration_ms'] / 1000) if failed and failed['duration_ms'] is not None else 0.0
                detail = (
                    f'{error} (этап: {stage_label}, прошло {stage_s:.1f} с)'
                    if isinstance(error, LmStudioTimeoutError)
                    else str(error)
                )
                emit('error', {
                    'detail': detail,
                    'stage': failed['id'] if failed else None,
                    'elapsed_ms': round((time.perf_counter() - t_total) * 1000, 1),
                    'partial_answer': ''.join(partial_parts),
                    'stages': tracker.summary(),
                })
            finally:
                try:
                    if stream_iter is not None and hasattr(stream_iter, 'close'):
                        stream_iter.close()
                finally:
                    _record_ask_finish(state, client_key, status=ask_status, usage=usage_payload)

        return _queue_sse_stream(run_ask)

    return app


def _parse_user_agent(ua: str) -> str:
    low = ua.lower()
    if 'edg/' in low:
        browser = 'Edge'
    elif 'opr/' in low or 'opera' in low:
        browser = 'Opera'
    elif 'yabrowser' in low:
        browser = 'Yandex'
    elif 'chrome/' in low and 'safari/' in low:
        browser = 'Chrome'
    elif 'firefox/' in low:
        browser = 'Firefox'
    elif 'safari/' in low:
        browser = 'Safari'
    elif 'curl' in low or 'python' in low or 'httpx' in low:
        browser = 'CLI/API'
    else:
        browser = 'Браузер'

    if 'iphone' in low or 'ipad' in low:
        device = 'iOS'
    elif 'android' in low:
        device = 'Android'
    elif 'windows' in low:
        device = 'Windows'
    elif 'mac os x' in low or 'macintosh' in low:
        device = 'macOS'
    elif 'linux' in low:
        device = 'Linux'
    else:
        device = ''
    return f'{browser} · {device}' if device else browser


def _client_ip(request: Request) -> str:
    if getattr(request.state, 'public', False):
        forwarded = request.headers.get('x-forwarded-for', '')
        if forwarded:
            first = forwarded.split(',', 1)[0].strip()
            if first:
                return first[:48]
        real_ip = request.headers.get('x-real-ip', '').strip()
        if real_ip:
            return real_ip[:48]
    return (request.client.host if request.client else '') or 'local'


def _touch_client(state: AppState, request: Request) -> str:
    now = time.time()
    raw_id = request.headers.get('x-client-id', '').strip()
    ip = _client_ip(request)
    browser = _parse_user_agent(request.headers.get('user-agent', ''))
    channel = 'public' if getattr(request.state, 'public', False) else 'local'
    if _CLIENT_ID_RE.match(raw_id):
        key = f'{channel}:{raw_id}'
    else:
        key = f'{channel}:ip:{ip}'

    with state.jobs_lock:
        entry = state.clients.get(key)
        if entry is None:
            if len(state.clients) >= MAX_TRACKED_CLIENTS:
                oldest = min(
                    state.clients.items(),
                    key=lambda kv: (kv[1]['active_answers'] > 0, kv[1]['last_seen']),
                )[0]
                state.clients.pop(oldest, None)
            entry = {
                'id': key,
                'ip': ip,
                'browser': browser,
                'label': f'{browser} ({ip})' if ip else browser,
                'channel': channel,
                'first_seen': now,
                'last_seen': now,
                'active_answers': 0,
                'requests': 0,
                'errors': 0,
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'reasoning_tokens': 0,
            }
            state.clients[key] = entry
        else:
            entry['last_seen'] = now
            entry['ip'] = ip
            entry['browser'] = browser
            entry['label'] = f'{browser} ({ip})' if ip else browser
    return key


def _record_ask_start(state: AppState, client_key: str) -> None:
    now = time.time()
    with state.jobs_lock:
        state.active_answers += 1
        state.total_requests += 1
        entry = state.clients.get(client_key)
        if entry is not None:
            entry['last_seen'] = now
            entry['active_answers'] += 1
            entry['requests'] += 1


def _record_ask_finish(
    state: AppState,
    client_key: str,
    *,
    status: str,
    usage: dict[str, Any] | None = None,
) -> None:
    now = time.time()
    p_tok = usage.get('prompt_tokens') if isinstance(usage, dict) and isinstance(usage.get('prompt_tokens'), int) else 0
    c_tok = usage.get('completion_tokens') if isinstance(usage, dict) and isinstance(usage.get('completion_tokens'), int) else 0
    details = usage.get('completion_tokens_details') if isinstance(usage, dict) else None
    r_tok = details.get('reasoning_tokens') if isinstance(details, dict) and isinstance(details.get('reasoning_tokens'), int) else 0

    with state.jobs_lock:
        state.active_answers = max(0, state.active_answers - 1)
        if status == 'done':
            state.completed_requests += 1
        elif status == 'cancelled':
            state.cancelled_requests += 1
        else:
            state.error_requests += 1
        state.prompt_tokens += p_tok
        state.completion_tokens += c_tok
        state.reasoning_tokens += r_tok

        entry = state.clients.get(client_key)
        if entry is not None:
            entry['last_seen'] = now
            entry['active_answers'] = max(0, entry['active_answers'] - 1)
            if status == 'error':
                entry['errors'] += 1
            entry['prompt_tokens'] += p_tok
            entry['completion_tokens'] += c_tok
            entry['reasoning_tokens'] += r_tok


def _reset_monitor_counters(state: AppState) -> None:
    now = time.time()
    state.started_at = now
    state.total_requests = 0
    state.completed_requests = 0
    state.cancelled_requests = 0
    state.error_requests = 0
    state.prompt_tokens = 0
    state.completion_tokens = 0
    state.reasoning_tokens = 0
    for key in list(state.clients):
        entry = state.clients[key]
        is_recent = entry['active_answers'] > 0 or (now - entry['last_seen']) <= ONLINE_WINDOW_SECONDS
        if not is_recent:
            del state.clients[key]
            continue
        entry['requests'] = 0
        entry['errors'] = 0
        entry['prompt_tokens'] = 0
        entry['completion_tokens'] = 0
        entry['reasoning_tokens'] = 0


def _build_monitor_snapshot(state: AppState) -> dict[str, Any]:
    now = time.time()
    clients_out: list[dict[str, Any]] = []
    online_users = 0
    online_public = 0
    online_local = 0
    for entry in state.clients.values():
        idle = max(0, int(round(now - entry['last_seen'])))
        online = entry['active_answers'] > 0 or idle <= ONLINE_WINDOW_SECONDS
        if online:
            online_users += 1
            if entry['channel'] == 'public':
                online_public += 1
            else:
                online_local += 1
        clients_out.append({
            'id': entry['id'],
            'label': entry['label'],
            'channel': entry['channel'],
            'online': online,
            'idle_seconds': idle,
            'active_answers': entry['active_answers'],
            'requests': entry['requests'],
            'errors': entry['errors'],
            'prompt_tokens': entry['prompt_tokens'],
            'completion_tokens': entry['completion_tokens'],
            'reasoning_tokens': entry['reasoning_tokens'],
            'total_tokens': entry['prompt_tokens'] + entry['completion_tokens'],
        })
    clients_out.sort(
        key=lambda c: (-int(c['active_answers'] > 0), -int(c['online']), c['idle_seconds']),
    )
    return {
        'online_users': online_users,
        'online_public': online_public,
        'online_local': online_local,
        'active_answers': state.active_answers,
        'total_requests': state.total_requests,
        'completed_requests': state.completed_requests,
        'cancelled_requests': state.cancelled_requests,
        'error_requests': state.error_requests,
        'prompt_tokens': state.prompt_tokens,
        'completion_tokens': state.completion_tokens,
        'reasoning_tokens': state.reasoning_tokens,
        'total_tokens': state.prompt_tokens + state.completion_tokens,
        'uptime_seconds': max(0, int(round(now - state.started_at))),
        'clients': clients_out,
    }


def _extract_xlsx_questions(raw: bytes) -> list[str]:
    """Извлечь непустые вопросы из первого листа .xlsx без внешних зависимостей."""
    if not raw:
        raise ValueError('Файл пуст.')
    if len(raw) > MAX_XLSX_BYTES:
        raise ValueError('Файл слишком большой (максимум 2 МБ).')
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as error:
        raise ValueError('Не удалось открыть .xlsx как Excel-файл.') from error

    with zf:
        total_size = sum(info.file_size for info in zf.infolist())
        if total_size > MAX_XLSX_UNZIPPED_BYTES:
            raise ValueError('Содержимое архива .xlsx превышает допустимый размер.')
        sheets = sorted(
            name for name in zf.namelist()
            if name.startswith('xl/worksheets/sheet') and name.endswith('.xml')
        )
        if not sheets:
            raise ValueError('В Excel-файле не найдены листы.')

        shared: list[str] = []
        if 'xl/sharedStrings.xml' in zf.namelist():
            root_ss = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            for si in root_ss.iter():
                if si.tag.endswith('}si') or si.tag == 'si':
                    parts = [t.text or '' for t in si.iter() if t.tag.endswith('}t') or t.tag == 't']
                    shared.append(''.join(parts))

        root_sheet = ET.fromstring(zf.read(sheets[0]))
        questions: list[str] = []
        for row in root_sheet.iter():
            if not (row.tag.endswith('}row') or row.tag == 'row'):
                continue
            row_texts: list[str] = []
            for cell in row:
                if not (cell.tag.endswith('}c') or cell.tag == 'c'):
                    continue
                ctype = cell.attrib.get('t', '')
                text = ''
                if ctype == 's':
                    v = next((ch for ch in cell if ch.tag.endswith('}v') or ch.tag == 'v'), None)
                    if v is not None and v.text and v.text.isdigit():
                        idx = int(v.text)
                        if 0 <= idx < len(shared):
                            text = shared[idx]
                elif ctype == 'inlineStr':
                    parts = [t.text or '' for t in cell.iter() if t.tag.endswith('}t') or t.tag == 't']
                    text = ''.join(parts)
                else:
                    v = next((ch for ch in cell if ch.tag.endswith('}v') or ch.tag == 'v'), None)
                    if v is not None and v.text:
                        text = v.text
                cleaned = ' '.join(text.split())
                if cleaned:
                    row_texts.append(cleaned)
            if row_texts:
                questions.append(row_texts[0])
        return questions


def _format_usage_detail(usage: dict[str, Any] | None) -> str:
    if not isinstance(usage, dict):
        return ''
    parts: list[str] = []
    if isinstance(usage.get('prompt_tokens'), int):
        parts.append(f'вход {usage["prompt_tokens"]} ток.')
    if isinstance(usage.get('completion_tokens'), int):
        parts.append(f'выход {usage["completion_tokens"]} ток.')
    details = usage.get('completion_tokens_details')
    if isinstance(details, dict) and isinstance(details.get('reasoning_tokens'), int):
        parts.append(f'рассуждения {details["reasoning_tokens"]} ток.')
    return ' · '.join(parts)


def _open_when_ready(url: str) -> None:
    health_url = urllib.parse.urljoin(url, '/api/health')
    for _ in range(75):
        try:
            with urllib.request.urlopen(health_url, timeout=1) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)


def run_server(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    chat_model: str = DEFAULT_CHAT_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    open_browser: bool = False,
) -> int:
    if host not in LOOPBACK_HOSTS:
        raise ValueError('Веб-сервер разрешено запускать только на локальном адресе (127.0.0.1).')
    if port < 1 or port > 65535:
        raise ValueError('Порт должен быть в диапазоне 1..65535.')

    import uvicorn

    app = create_app(
        chat_model=chat_model,
        embedding_model=embedding_model,
        rerank_model=rerank_model,
        index_file=Path(os.environ.get('RAG1_INDEX_FILE') or (
            Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'RAG' / 'index.sqlite3'
        )).expanduser(),
        public_host=os.environ.get('RAG1_PUBLIC_HOST', ''),
        user_password=os.environ.get('RAG1_USER_PASSWORD', ''),
        admin_password=os.environ.get('RAG1_ADMIN_PASSWORD', ''),
    )
    if open_browser:
        url = f'http://{host}:{port}/admin'
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()

    uvicorn.run(app, host=host, port=port, log_level='info')
    return 0

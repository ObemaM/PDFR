import argparse
import sqlite3
import sys
from contextlib import closing
from functools import partial
from http.client import HTTPException
from pathlib import Path

from rag1.hybrid import DEFAULT_HYBRID_CANDIDATES
from rag1.indexer import index_pdf, pdf_files, prepare_index
from rag1.lmstudio import DEFAULT_EMBEDDING_MODEL, lm_studio_chat
from rag1.pipeline import NO_EVIDENCE, Retriever, answer_question, search
from rag1.reranker import DEFAULT_RERANK_MODEL

DEFAULT_INDEX = Path('data/index.sqlite3')


def index_sources(
    connection: sqlite3.Connection, sources: list[Path], *, ocr: bool = False,
) -> int:
    prepare_index(connection)
    ocr_extractor = None
    if ocr:
        from rag1.ocr import default_ocr_extractor

        ocr_extractor = default_ocr_extractor()
        ocr_extractor.validate()

    failures = 0
    for pdf in sources:
        try:
            result = index_pdf(connection, pdf, ocr=ocr, ocr_extractor=ocr_extractor)
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
            print(f'{pdf}: {error}', file=sys.stderr)
            failures += 1
            continue
        status = 'indexed' if result.changed else 'unchanged'
        ocr_note = f', {result.ocr_pages} OCR pages' if result.ocr_pages else ''
        print(f'{pdf}: {status}, {result.page_count} pages, {result.chunk_count} chunks{ocr_note}')
        if result.pages_without_text:
            pages = ', '.join(map(str, result.pages_without_text))
            print(f'  Pages without text: {pages}')
    return failures


def ingest_pdfs(source: Path, database: Path, *, ocr: bool = False) -> int:
    sources = pdf_files(source)
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database, timeout=30)) as connection:
        failures = index_sources(connection, sources, ocr=ocr)
    print(f'Index: {database}')
    return int(failures > 0)


def run_query(
    connection: sqlite3.Connection, question: str, args: argparse.Namespace, retrieve: Retriever,
) -> None:
    if args.model is not None:
        generate = partial(lm_studio_chat, args.model)
        print(answer_question(connection, question, generate, limit=args.limit, retrieve=retrieve))
        return

    hits = retrieve(connection, question, limit=args.limit)
    if not hits:
        print(NO_EVIDENCE)
    for rank, hit in enumerate(hits, start=1):
        source = f'{rank}. {Path(hit.source_path).name}, стр. {hit.page_number}'
        if args.mode == 'dense':
            source += f' (cosine {hit.score:.3f})'
        elif args.mode == 'hybrid':
            source += f' (rerank {hit.score:.3f})'
        print(source)
        print(f'{hit.text}\n')


def run_trial(args: argparse.Namespace, retrieve: Retriever) -> int:
    source = input('Путь к PDF или папке: ').strip().strip('"')
    if not source:
        return 0
    sources = pdf_files(Path(source).expanduser())
    with closing(sqlite3.connect(':memory:')) as connection:
        connection.execute('PRAGMA temp_store = MEMORY')
        failures = index_sources(connection, sources, ocr=args.ocr)
        if failures == len(sources):
            return 1
        if args.mode in ('dense', 'hybrid'):
            from rag1.vectors import build_embeddings

            written, _ = build_embeddings(connection, args.embedding_model)
            print(f'Эмбеддингов в памяти: {written}.')

        print('Индекс в памяти. Пустая строка завершит сеанс.')
        while question := input('Вопрос: ').strip():
            run_query(connection, question, args, retrieve)
    return int(failures > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description='Локальный RAG по PDF')
    commands = parser.add_subparsers(dest='command', required=True)
    ingest = commands.add_parser('ingest', help='Проиндексировать PDF или папку с PDF')
    ingest.add_argument('source', type=Path)
    embed = commands.add_parser('embed', help='Вычислить эмбеддинги для чанков')
    search_parser = commands.add_parser('search', help='Найти фрагменты по BM25, эмбеддингам или hybrid')
    ask_parser = commands.add_parser('ask', help='Ответить по источникам через LM Studio')
    trial = commands.add_parser('trial', help='Проверить локальные PDF с индексом только в памяти')
    trial.add_argument('--model', help='Модель LM Studio для ответа. По умолчанию только поиск')
    web_parser = commands.add_parser('web', help='Запустить локальный браузерный интерфейс FastAPI')
    web_parser.add_argument('--host', default='127.0.0.1', help='Локальный адрес (только loopback, по умолчанию 127.0.0.1)')
    web_parser.add_argument('--port', type=int, default=8000)
    web_parser.add_argument('--model', default='qwen3.8-9b-distill-uncensored-heretic',
                            help='Идентификатор модели генерации в LM Studio')
    web_parser.add_argument('--rerank-model', default=DEFAULT_RERANK_MODEL,
                            help='Локальная модель cross-encoder для режима hybrid')
    web_parser.add_argument('--open', action='store_true', help='Открыть браузер после запуска сервера')
    ask_parser.add_argument('--model', required=True, help='Идентификатор модели в LM Studio')
    search_parser.set_defaults(model=None)
    for command in (search_parser, ask_parser):
        command.add_argument('question')
    for command in (search_parser, ask_parser, trial):
        command.add_argument('--limit', type=int, default=5)
        command.add_argument('--mode', choices=('lexical', 'dense', 'hybrid'), default='lexical')
        command.add_argument('--candidates', type=int, default=DEFAULT_HYBRID_CANDIDATES,
                             help='Число кандидатов от BM25 и от dense в режиме hybrid (по умолчанию 10)')
        command.add_argument('--rerank-model', default=DEFAULT_RERANK_MODEL,
                             help='Локальная модель cross-encoder для режима hybrid')
        command.add_argument('--demote', action='append', dest='demote_phrases', default=None,
                             help='Фраза-маркер для понижения фрагментов в hybrid (можно повторять)')
    for command in (embed, search_parser, ask_parser, trial, web_parser):
        command.add_argument('--embedding-model', default=DEFAULT_EMBEDDING_MODEL,
                             help='Идентификатор Qwen3 Embedding в LM Studio')
    for command in (ingest, trial):
        command.add_argument(
            '--ocr',
            action='store_true',
            help='Распознавать текст на сканах и растровых изображениях в PDF (рус+англ)',
        )
    for command in (ingest, embed, search_parser, ask_parser):
        command.add_argument('--db', type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()

    try:
        if args.command == 'web':
            from rag1.web import run_server

            return run_server(
                host=args.host,
                port=args.port,
                chat_model=args.model,
                embedding_model=args.embedding_model,
                rerank_model=args.rerank_model,
                open_browser=args.open,
            )

        if args.command in ('search', 'ask', 'trial'):
            if args.limit < 1:
                parser.error('--limit должен быть положительным')
            if args.candidates < 1:
                parser.error('--candidates должен быть положительным')
            retrieve: Retriever = search
            if args.mode == 'dense':
                from rag1.vectors import search_dense

                retrieve = partial(search_dense, model=args.embedding_model)
            elif args.mode == 'hybrid':
                from rag1.hybrid import search_hybrid
                from rag1.reranker import LocalCrossEncoder
                from rag1.vectors import search_dense

                reranker = LocalCrossEncoder(model_name=args.rerank_model)
                reranker.validate()
                retrieve = partial(
                    search_hybrid,
                    candidate_limit=args.candidates,
                    model=args.embedding_model,
                    rerank=reranker,
                    dense_retrieve=partial(search_dense, model=args.embedding_model),
                    demote_phrases=args.demote_phrases,
                )
            if args.command == 'trial':
                return run_trial(args, retrieve)

        database = args.db.resolve()
        if args.command == 'ingest':
            return ingest_pdfs(args.source, database, ocr=args.ocr)
        if not database.is_file():
            raise FileNotFoundError(f'Индекс не найден: {database}. Сначала запусти ingest.')

        if args.command == 'embed':
            from rag1.vectors import build_embeddings

            with closing(sqlite3.connect(database, timeout=30)) as connection:
                prepare_index(connection)
                written, remaining = build_embeddings(connection, args.embedding_model)
            print(f'Модель: {args.embedding_model}. Добавлено векторов: {written}. Без векторов: {remaining}.')
            if remaining:
                print('Индекс изменился во время обработки. Запусти embed ещё раз.', file=sys.stderr)
            return int(remaining > 0)

        with closing(sqlite3.connect(f'{database.as_uri()}?mode=ro', uri=True)) as connection:
            run_query(connection, args.question, args, retrieve)
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    except ModuleNotFoundError as error:
        if args.command == 'web' and error.name in ('fastapi', 'uvicorn', 'starlette', 'pydantic'):
            print(
                f"Для веб-интерфейса отсутствует зависимость ({error.name}). "
                "Установи: python -m pip install -e '.[web]'",
                file=sys.stderr,
            )
            return 1
        if getattr(args, 'mode', None) == 'hybrid' and error.name in (
            'numpy', 'fastembed', 'onnxruntime', 'tokenizers', 'huggingface_hub',
        ):
            print(
                f"Для гибридного режима отсутствует зависимость ({error.name}). "
                "Установи: python -m pip install -e '.[hybrid]'",
                file=sys.stderr,
            )
            return 1
        if error.name != 'numpy':
            raise
        print("Для векторного режима установи зависимости: python -m pip install -e '.[dense]'", file=sys.stderr)
        return 1
    except (sqlite3.Error, HTTPException, OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())

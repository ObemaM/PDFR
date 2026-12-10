"""Локальный поиск по PDF и генерация ответа по найденным источникам."""

import os
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

Message = dict[str, str]
NO_EVIDENCE = 'В документах не нашлось подтверждения для ответа.'
DEFAULT_CONTEXT_CHARS = 12000
DEFAULT_DEMOTE_PHRASES = ('вопросы рубежного контроля',)
DEFAULT_DEMOTE_PENALTY = 10.0
SYSTEM_PROMPT = (
    '1. Используй информацию из презентаций как основной источник знаний.\n'
    '2. На теоретические вопросы давай конкретные и достаточно подробные ответы. '
    'Извлекай из презентаций все относящиеся к вопросу определения, характеристики, '
    'описания, назначения, принципы работы и особенности.\n'
    '3. На практические вопросы формируй последовательную пошаговую инструкцию '
    'на основе материалов презентаций. При необходимости дополняй её своими '
    'знаниями для логической полноты.\n'
    '4. Не указывай источники, названия презентаций и номера слайдов. '
    'Выдавай сразу готовый ответ на вопрос.\n'
    '5. Не генерируй ответ в виде таблиц.\n'
    '6. Если запрос начинается с «Практическое задание», дай нумерованный план выполнения (1., 2., 3., …).'
)


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    source_path: str
    page_number: int
    text: str
    score: float


class Retriever(Protocol):
    def __call__(
        self, connection: sqlite3.Connection, question: str, *, limit: int,
    ) -> list[Hit]: ...


def search(connection: sqlite3.Connection, question: str, *, limit: int = 5) -> list[Hit]:
    """Верни до limit фрагментов по BM25. Пустой запрос и отсутствие совпадений дают []."""
    query_words = re.findall(r'[^\W_]+', question)
    if not query_words:
        return []

    query = ' OR '.join(f'"{word}"' for word in query_words)
    limit = max(1, limit)

    rows = connection.execute('''
        SELECT c.id, d.source_path, c.page_number, c.text,
            bm25(chunks_fts) AS score
        FROM chunks_fts
        JOIN chunks AS c ON c.id = chunks_fts.rowid
        JOIN documents AS d ON d.id = c.document_id
        WHERE chunks_fts MATCH ?
        ORDER BY score ASC, c.id ASC
        LIMIT ?
    ''', (query, limit)).fetchall()

    return [Hit(*row) for row in rows]

def default_context_chars() -> int:
    """Бюджет символов для источников в рамках окна 8192 токенов (по умолчанию 12000)."""
    raw = os.environ.get('RAG1_CONTEXT_CHARS')
    if raw is None or not raw.strip():
        return DEFAULT_CONTEXT_CHARS
    try:
        value = int(raw)
    except ValueError as error:
        raise RuntimeError('RAG1_CONTEXT_CHARS должен быть положительным целым числом') from error
    if value < 1:
        raise RuntimeError('RAG1_CONTEXT_CHARS должен быть положительным целым числом')
    return value


def default_demote_phrases() -> tuple[str, ...]:
    """Верни фразы-маркеры для понижения в выдаче (RAG1_DEMOTE_PHRASES через ';' или новую строку)."""
    raw = os.environ.get('RAG1_DEMOTE_PHRASES')
    if raw is None:
        return DEFAULT_DEMOTE_PHRASES
    return tuple(part.strip() for part in re.split(r'[;\n]+', raw) if part.strip())


def default_demote_penalty() -> float:
    """Величина штрафа к оценке за совпадение с понижаемой фразой."""
    raw = os.environ.get('RAG1_DEMOTE_PENALTY')
    if raw is None or not raw.strip():
        return DEFAULT_DEMOTE_PENALTY
    try:
        value = float(raw)
    except ValueError as error:
        raise RuntimeError('RAG1_DEMOTE_PENALTY должен быть неотрицательным числом') from error
    if value < 0:
        raise RuntimeError('RAG1_DEMOTE_PENALTY должен быть неотрицательным числом')
    return value


def _normalize_phrase_text(text: str) -> str:
    return ' '.join(text.lower().split())


def demote_hits(
    hits: Sequence[Hit],
    phrases: Sequence[str] | None = None,
    *,
    penalty: float | None = None,
    higher_is_better: bool = True,
) -> list[Hit]:
    """Понизь фрагменты, содержащие настраиваемые маркерные фразы, не удаляя их из выдачи."""
    active_phrases = default_demote_phrases() if phrases is None else phrases
    norm_phrases = tuple(
        norm for phrase in active_phrases if (norm := _normalize_phrase_text(phrase))
    )
    active_penalty = default_demote_penalty() if penalty is None else penalty
    if not hits or not norm_phrases or active_penalty <= 0:
        return list(hits)

    adjusted: list[Hit] = []
    for hit in hits:
        norm_text = _normalize_phrase_text(hit.text)
        if any(phrase in norm_text for phrase in norm_phrases):
            new_score = hit.score - active_penalty if higher_is_better else hit.score + active_penalty
            adjusted.append(Hit(hit.chunk_id, hit.source_path, hit.page_number, hit.text, new_score))
        else:
            adjusted.append(hit)

    if higher_is_better:
        adjusted.sort(key=lambda item: (-item.score, item.chunk_id))
    else:
        adjusted.sort(key=lambda item: (item.score, item.chunk_id))
    return adjusted


def select_context_hits(
    hits: Sequence[Hit], *, max_context_chars: int | None = None,
) -> list[Hit]:
    """Выбери фрагменты, которые целиком помещаются в бюджет символов контекста."""
    budget = default_context_chars() if max_context_chars is None else max_context_chars
    selected: list[Hit] = []
    blocks: list[str] = []
    for number, hit in enumerate(hits, start=1):
        filename = Path(hit.source_path).name
        block = f'[S{number}] {filename}, стр. {hit.page_number}\n{hit.text}'

        if len('\n\n'.join([*blocks, block])) > budget:
            break
        blocks.append(block)
        selected.append(hit)
    return selected


def build_messages(
    question: str, hits: Sequence[Hit], *, max_context_chars: int | None = None,
) -> list[Message]:
    """Собери сообщения system и user. Ограничь размер блока источников."""
    budget = default_context_chars() if max_context_chars is None else max_context_chars
    selected = select_context_hits(hits, max_context_chars=budget)
    blocks = [
        f'[S{number}] {Path(hit.source_path).name}, стр. {hit.page_number}\n{hit.text}'
        for number, hit in enumerate(selected, start=1)
    ]

    context = '\n\n'.join(blocks)
    return [
        {
            'role': 'system',
            'content': SYSTEM_PROMPT,
        },
        {
            'role': 'user',
            'content': f'Вопрос: {question}\n\nИсточники:\n{context}',
        },
    ]


def answer_question(
    connection: sqlite3.Connection,
    question: str,
    generate: Callable[[list[Message]], str],
    *,
    limit: int = 5,
    retrieve: Retriever = search,
) -> str:
    """Проведи вопрос через поиск, сборку контекста и генерацию."""
    hits = retrieve(connection, question, limit=limit)
    if not hits:
        return NO_EVIDENCE

    messages = build_messages(question, hits)
    return generate(messages)

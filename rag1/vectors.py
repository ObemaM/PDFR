import sqlite3  # noqa: I001
from collections.abc import Callable

import numpy as np

from rag1.lmstudio import DEFAULT_EMBEDDING_MODEL, lm_studio_embeddings
from rag1.pipeline import Hit


VECTOR_DTYPE = '<f4'
BATCH_SIZE = 16
QUERY_INSTRUCTION = 'Given a question, retrieve passages that answer the question.'


def normalized_embeddings(model: str, texts: list[str]) -> np.ndarray:
    try:
        vectors = np.asarray(lm_studio_embeddings(model, texts), dtype=VECTOR_DTYPE)
    except (ValueError, TypeError, OverflowError) as error:
        raise RuntimeError('LM Studio вернул некорректные эмбеддинги') from error
    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not vectors.shape[1]:
        raise RuntimeError('LM Studio вернул эмбеддинги неожиданной размерности')
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise RuntimeError('LM Studio вернул нулевой или некорректный вектор')
    return (vectors / norms).astype(VECTOR_DTYPE, copy=False)


def build_embeddings(
    connection: sqlite3.Connection,
    model: str,
    *,
    on_batch: Callable[[int, int], None] | None = None,
) -> tuple[int, int]:
    """Return the number of vectors written and the number of chunks still missing vectors."""
    total_missing = connection.execute('''
        SELECT count(*) FROM chunks AS c
        WHERE NOT EXISTS (
            SELECT 1 FROM chunk_embeddings AS e WHERE e.model = ? AND e.chunk_id = c.id
        )
    ''', (model,)).fetchone()[0]
    written = 0
    last_id = 0
    while True:
        batch = connection.execute('''
            SELECT c.id, c.text
            FROM chunks AS c
            LEFT JOIN chunk_embeddings AS e ON e.chunk_id = c.id AND e.model = ?
            WHERE c.id > ? AND e.chunk_id IS NULL
            ORDER BY c.id
            LIMIT ?
        ''', (model, last_id, BATCH_SIZE)).fetchall()
        if not batch:
            break

        vectors = normalized_embeddings(model, [text for _, text in batch])
        with connection:
            connection.execute('BEGIN IMMEDIATE')
            existing = connection.execute('''
                SELECT length(embedding) FROM chunk_embeddings WHERE model = ? LIMIT 1
            ''', (model,)).fetchone()
            if existing and existing[0] != vectors.shape[1] * vectors.itemsize:
                raise RuntimeError('Размерность модели изменилась. Используй новый идентификатор модели.')

            # Не записываем вектор, если этот чанк заменили во время запроса к LM Studio.
            cursor = connection.executemany('''
                INSERT INTO chunk_embeddings (chunk_id, model, embedding)
                SELECT id, ?, ? FROM chunks WHERE id = ? AND text = ?
                ON CONFLICT (model, chunk_id) DO NOTHING
            ''', ((model, vector.tobytes(), chunk_id, text)
                  for (chunk_id, text), vector in zip(batch, vectors)))
            written += cursor.rowcount
        if on_batch is not None:
            on_batch(written, total_missing)
        last_id = batch[-1][0]

    remaining = connection.execute('''
        SELECT count(*) FROM chunks AS c
        WHERE NOT EXISTS (
            SELECT 1 FROM chunk_embeddings AS e WHERE e.model = ? AND e.chunk_id = c.id
        )
    ''', (model,)).fetchone()[0]
    return written, remaining


def search_dense(
    connection: sqlite3.Connection, question: str, *, limit: int = 5,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[Hit]:
    """Return the exact top-k by cosine similarity over the indexed chunks."""
    question = question.strip()
    if not question or limit < 1:
        return []
    if connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'chunk_embeddings'").fetchone() is None:
        raise ValueError('Векторный индекс не создан. Сначала запусти embed.')

    rows = connection.execute('''
        SELECT c.id, d.source_path, c.page_number, c.text, e.embedding
        FROM chunks AS c
        JOIN documents AS d ON d.id = c.document_id
        LEFT JOIN chunk_embeddings AS e ON e.chunk_id = c.id AND e.model = ?
        ORDER BY c.id
    ''', (model,)).fetchall()
    if not rows:
        return []
    if any(row[4] is None for row in rows):
        raise ValueError(f'Для модели {model} есть чанки без эмбеддингов. Запусти embed ещё раз.')

    query_text = f'Instruct: {QUERY_INSTRUCTION}\nQuery:{question}'
    query = normalized_embeddings(model, [query_text])[0]
    if any(len(row[4]) != query.nbytes for row in rows):
        raise ValueError('Размерности векторного индекса и модели не совпадают.')

    matrix = np.stack([np.frombuffer(row[4], dtype=VECTOR_DTYPE) for row in rows])
    scores = matrix @ query
    indices = np.argsort(-scores, kind='stable')[:limit]
    return [Hit(*rows[index][:4], float(scores[index])) for index in indices]

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator
from contextlib import closing
from http.client import HTTPConnection

from rag1.pipeline import Message

DEFAULT_EMBEDDING_MODEL = 'text-embedding-qwen3-embedding-0.6b'
DEFAULT_MAX_TOKENS = 4096
DEFAULT_CHAT_TIMEOUT = 120.0


class LmStudioTimeoutError(RuntimeError):
    """Исключение при превышении таймаута ожидания ответа LM Studio."""


def _max_tokens() -> int:
    raw = os.environ.get('RAG1_MAX_TOKENS')
    if raw is None or not raw.strip():
        return DEFAULT_MAX_TOKENS
    try:
        value = int(raw)
    except ValueError as error:
        raise RuntimeError('RAG1_MAX_TOKENS должен быть положительным целым числом') from error
    if value < 1:
        raise RuntimeError('RAG1_MAX_TOKENS должен быть положительным целым числом')
    return value


def chat_timeout_seconds() -> float:
    raw = os.environ.get('RAG1_CHAT_TIMEOUT')
    if raw is None or not raw.strip():
        return DEFAULT_CHAT_TIMEOUT
    try:
        value = float(raw)
    except ValueError as error:
        raise RuntimeError('RAG1_CHAT_TIMEOUT должен быть положительным числом секунд') from error
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError('RAG1_CHAT_TIMEOUT должен быть конечным положительным числом секунд')
    return value


def _build_headers() -> dict[str, str]:
    headers = {'Content-Type': 'application/json'}
    if token := os.environ.get('RAG1_LM_STUDIO_TOKEN'):
        headers['Authorization'] = f'Bearer {token}'
    return headers


def request(path: str, payload: dict, *, timeout: float | None = None) -> dict:
    effective_timeout = chat_timeout_seconds() if timeout is None else timeout
    body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    headers = _build_headers()

    with closing(HTTPConnection('127.0.0.1', 1234, timeout=effective_timeout)) as client:
        try:
            client.request('POST', path, body=body, headers=headers)
            response = client.getresponse()
            raw_body = response.read()
        except ConnectionRefusedError as error:
            raise RuntimeError('LM Studio недоступен на 127.0.0.1:1234') from error
        except TimeoutError as error:
            raise LmStudioTimeoutError(
                f'LM Studio не ответил за {effective_timeout:g} с (127.0.0.1:1234)'
            ) from error
        except OSError as error:
            raise RuntimeError(f'Ошибка соединения с LM Studio: {error}') from error
        if response.status != 200:
            raise RuntimeError(f'LM Studio ответил HTTP {response.status} {response.reason} ({path})')
        try:
            result = json.loads(raw_body)
        except ValueError as error:
            raise RuntimeError('LM Studio вернул некорректный JSON') from error

    if not isinstance(result, dict):
        raise RuntimeError('LM Studio вернул ответ неожиданного формата')
    return result


def lm_studio_chat(model: str, messages: list[Message], *, timeout: float | None = None) -> str:
    max_tokens = _max_tokens()
    payload = {
        'model': model, 'messages': messages, 'temperature': 0.2,
        'max_tokens': max_tokens, 'stream': False,
    }
    result = (
        request('/v1/chat/completions', payload)
        if timeout is None
        else request('/v1/chat/completions', payload, timeout=timeout)
    )
    try:
        choice = result['choices'][0]
        message = choice['message']
        answer = message['content']
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError('LM Studio вернул ответ неожиданного формата') from error
    if not isinstance(answer, str) or not answer.strip():
        reasoning = message.get('reasoning_content') or message.get('reasoning')
        if choice.get('finish_reason') == 'length' and isinstance(reasoning, str) and reasoning.strip():
            raise RuntimeError(
                f'Модель исчерпала лимит max_tokens ({max_tokens}) на рассуждениях '
                'и не успела сформировать ответ'
            )
        raise RuntimeError('LM Studio вернул пустой ответ')
    return answer


def lm_studio_chat_stream(
    model: str,
    messages: list[Message],
    *,
    timeout: float | None = None,
) -> Iterator[dict]:
    """Стриминг публичного текста ответа LM Studio через SSE без выдачи рассуждений."""
    max_tokens = _max_tokens()
    effective_timeout = chat_timeout_seconds() if timeout is None else timeout
    payload = {
        'model': model,
        'messages': messages,
        'temperature': 0.2,
        'max_tokens': max_tokens,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    headers = _build_headers()

    with closing(HTTPConnection('127.0.0.1', 1234, timeout=effective_timeout)) as client:
        try:
            client.request('POST', '/v1/chat/completions', body=body, headers=headers)
            response = client.getresponse()
        except ConnectionRefusedError as error:
            raise RuntimeError('LM Studio недоступен на 127.0.0.1:1234') from error
        except TimeoutError as error:
            raise LmStudioTimeoutError(
                f'LM Studio не ответил за {effective_timeout:g} с (127.0.0.1:1234)'
            ) from error
        except OSError as error:
            raise RuntimeError(f'Ошибка соединения с LM Studio: {error}') from error

        if response.status != 200:
            raise RuntimeError(
                f'LM Studio ответил HTTP {response.status} {response.reason} (/v1/chat/completions)'
            )

        content_parts: list[str] = []
        seen_reasoning = False
        finish_reason: str | None = None
        usage: dict | None = None
        saw_done = False

        while True:
            try:
                raw_line = response.readline()
            except TimeoutError as error:
                raise LmStudioTimeoutError(
                    f'LM Studio перестал отвечать (таймаут чтения {effective_timeout:g} с)'
                ) from error
            except OSError as error:
                raise RuntimeError(f'Соединение с LM Studio прервано: {error}') from error

            if not raw_line:
                break

            line = raw_line.decode('utf-8', errors='replace').strip()
            if not line or line.startswith(':'):
                continue
            if not line.startswith('data:'):
                continue

            data_str = line[5:].strip()
            if data_str == '[DONE]':
                saw_done = True
                break

            try:
                chunk = json.loads(data_str)
            except ValueError as error:
                raise RuntimeError('LM Studio вернул некорректный JSON в потоке SSE') from error

            if not isinstance(chunk, dict):
                raise RuntimeError('LM Studio вернул неожиданный элемент потока SSE')
            if 'error' in chunk and chunk['error']:
                err = chunk['error']
                detail = err.get('message') if isinstance(err, dict) else str(err)
                raise RuntimeError(f'Ошибка LM Studio: {detail or err}')

            if isinstance(chunk.get('usage'), dict):
                usage = chunk['usage']

            choices = chunk.get('choices')
            if not isinstance(choices, list) or not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, dict):
                continue
            if choice.get('finish_reason') is not None:
                finish_reason = str(choice['finish_reason'])

            delta = choice.get('delta')
            if not isinstance(delta, dict):
                delta = choice.get('message') if isinstance(choice.get('message'), dict) else {}

            reasoning_piece = delta.get('reasoning_content') or delta.get('reasoning')
            if isinstance(reasoning_piece, str) and reasoning_piece.strip():
                seen_reasoning = True

            content_piece = delta.get('content')
            if isinstance(content_piece, str) and content_piece:
                content_parts.append(content_piece)
                yield {'type': 'token', 'text': content_piece}

        answer = ''.join(content_parts)
        if not answer.strip():
            if finish_reason == 'length' and seen_reasoning:
                raise RuntimeError(
                    f'Модель исчерпала лимит max_tokens ({max_tokens}) на рассуждениях '
                    'и не успела сформировать ответ'
                )
            raise RuntimeError('LM Studio вернул пустой ответ')
        if not saw_done and finish_reason is None:
            raise RuntimeError('Поток ответа LM Studio оборвался до завершения')

        yield {
            'type': 'done',
            'answer': answer,
            'usage': usage,
            'finish_reason': finish_reason,
        }


def lm_studio_embeddings(model: str, texts: list[str]) -> list[list[float]]:
    result = request('/v1/embeddings', {'model': model, 'input': texts})
    try:
        entries = sorted(result['data'], key=lambda item: item['index'])
        if [item['index'] for item in entries] != list(range(len(texts))):
            raise ValueError('Unexpected embedding indices')
        return [item['embedding'] for item in entries]
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError('LM Studio вернул эмбеддинги неожиданного формата') from error

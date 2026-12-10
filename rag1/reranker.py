"""Локальный cross-encoder реранкер для гибридного поиска."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

DEFAULT_RERANK_MODEL = 'jinaai/jina-reranker-v2-base-multilingual'
RECOMMENDED_RERANK_MODELS = (
    'jinaai/jina-reranker-v2-base-multilingual',
    'BAAI/bge-reranker-v2-m3-int8',
    'BAAI/bge-reranker-v2-m3',
)


class Reranker(Protocol):
    def __call__(self, question: str, texts: Sequence[str]) -> Sequence[float]: ...


def default_cache_dir() -> str:
    """Верни постоянный каталог кэша моделей fastembed."""
    return os.environ.get('FASTEMBED_CACHE_PATH') or str(Path.home() / '.cache' / 'fastembed')


def _import_text_cross_encoder() -> Any:
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder


def supported_rerank_models() -> tuple[str, ...]:
    """Верни список моделей реранкера, поддерживаемых установленным fastembed."""
    text_cross_encoder = _import_text_cross_encoder()
    return tuple(item['model'] for item in text_cross_encoder.list_supported_models())


class LocalCrossEncoder:
    """Ленивый локальный cross-encoder с автоматическим откатом на CPU."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        *,
        cache_dir: str | None = None,
        cpu_only: bool = False,
    ) -> None:
        self.model_name = model_name.strip()
        self.cache_dir = cache_dir if cache_dir is not None else default_cache_dir()
        self.cpu_only = cpu_only
        self._encoder: Any | None = None
        self._using_cpu = cpu_only

    def validate(self) -> None:
        """Проверь наличие зависимостей и поддержку выбранной модели реранкера."""
        if not self.model_name:
            raise ValueError('Укажи непустое имя модели реранкера в --rerank-model.')
        supported = supported_rerank_models()
        if not any(self.model_name.lower() == name.lower() for name in supported):
            choices = ', '.join(RECOMMENDED_RERANK_MODELS)
            raise ValueError(
                f'Модель реранкера "{self.model_name}" не поддерживается fastembed. '
                f'Рекомендуемые многоязычные модели: {choices}.'
            )

    def _build_encoder(self, *, force_cpu: bool) -> Any:
        text_cross_encoder = _import_text_cross_encoder()
        if force_cpu:
            return text_cross_encoder(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
                cuda=False,
                providers=['CPUExecutionProvider'],
            )
        return text_cross_encoder(
            model_name=self.model_name,
            cache_dir=self.cache_dir,
        )

    def _ensure_loaded(self) -> Any:
        if self._encoder is not None:
            return self._encoder

        self.validate()
        try:
            self._encoder = self._build_encoder(force_cpu=self.cpu_only)
            self._using_cpu = self.cpu_only
        except Exception as error:
            if self.cpu_only:
                raise RuntimeError(
                    f'Не удалось загрузить локальный реранкер "{self.model_name}" на CPU: {error}'
                ) from error
            try:
                self._encoder = self._build_encoder(force_cpu=True)
                self._using_cpu = True
            except Exception as cpu_error:
                raise RuntimeError(
                    f'Не удалось загрузить локальный реранкер "{self.model_name}" '
                    f'(включая CPU fallback): {cpu_error}'
                ) from cpu_error
        return self._encoder

    def __call__(self, question: str, texts: Sequence[str]) -> list[float]:
        """Оцени релевантность каждого фрагмента вопросу без нормализации исходных поисков."""
        documents = list(texts)
        if not documents:
            return []

        encoder = self._ensure_loaded()
        try:
            scores = [float(score) for score in encoder.rerank(question, documents)]
        except Exception as error:
            if self._using_cpu:
                raise RuntimeError(
                    f'Ошибка локального реранкера "{self.model_name}": {error}'
                ) from error
            try:
                self._encoder = self._build_encoder(force_cpu=True)
                self._using_cpu = True
                scores = [float(score) for score in self._encoder.rerank(question, documents)]
            except Exception as cpu_error:
                raise RuntimeError(
                    f'Ошибка локального реранкера "{self.model_name}" '
                    f'(включая CPU fallback): {cpu_error}'
                ) from cpu_error

        if len(scores) != len(documents) or not all(math.isfinite(score) for score in scores):
            raise RuntimeError(
                f'Локальный реранкер "{self.model_name}" вернул некорректные оценки.'
            )
        return scores

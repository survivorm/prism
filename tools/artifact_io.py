"""Тонкий shim: реализация `dump_json_atomic` перенесена в prism/artifact_io.py
(решение оператора 16.12, AGENTS.md «Ядро prism/» п.5). Логика здесь НЕ дублируется.

Оба стиля импорта продолжают работать: `from tools.artifact_io import …` и
`from artifact_io import …` (у части скриптов в sys.path лежит только tools/,
поэтому корень репозитория подставляется в shim-е).
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from prism.infra.artifact_io import dump_json_atomic  # noqa: E402

__all__ = ["dump_json_atomic"]

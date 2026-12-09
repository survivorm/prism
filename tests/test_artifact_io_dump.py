"""Тесты tools/artifact_io.dump_json_atomic (создан после инцидента 09.12, r2-прогон TB9-PRE).

Мотивация: модуль отвечал за запись ВСЕХ артефактов линии и не имел ни одного теста.
Прогон tb9_object_validity r2 досчитал всё и упал на `dump_json_atomic(OUT, res)` —
сигнатура `(obj, path, indent)`, то есть объект уехал в `path`. Тест ниже фиксирует
и порядок аргументов, и обещание докстринга (NaN → ValueError, целевой файл нетронут).
"""
from __future__ import annotations

import inspect
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.artifact_io import dump_json_atomic  # noqa: E402


def test_signature_object_first():
    """Аргументы НЕ перепутаны местами (регрессия на мой собственный вызов (path, obj))."""
    p = inspect.signature(dump_json_atomic).parameters
    assert list(p)[:2] == ["obj", "path"], f"ожидалось (obj, path), получено {list(p)}"


def test_writes_json_to_path(tmp_path):
    tgt = tmp_path / "sub" / "art.json"          # каталог обязан создаваться сам
    obj = {"a": 1, "b": [1.5, "текст"], "c": {"d": True}}
    dump_json_atomic(obj, str(tgt))
    assert json.loads(tgt.read_text(encoding="utf-8")) == obj


def test_nan_raises_and_target_untouched(tmp_path):
    tgt = tmp_path / "art.json"
    tgt.write_text('{"sentinel": 1}', encoding="utf-8")
    try:
        dump_json_atomic({"x": float("nan")}, str(tgt))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN обязан падать (allow_nan=False), иначе артефакт молча лжёт")
    assert json.loads(tgt.read_text(encoding="utf-8")) == {"sentinel": 1}
    assert not [f for f in os.listdir(tmp_path) if ".tmp." in f], "мусорный .tmp.* обязан убираться"


def test_inf_is_not_silently_written(tmp_path):
    tgt = tmp_path / "art.json"
    raised = False
    try:
        dump_json_atomic({"x": math.inf}, str(tgt))
    except ValueError:
        raised = True
    assert raised and not tgt.exists()

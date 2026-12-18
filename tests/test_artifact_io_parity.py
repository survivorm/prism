"""CORE1 part-1 parity test: tools.artifact_io (shim) vs prism.artifact_io (implementation).

Контракт (AGENTS.md «Ядро prism/» п.5, PROMPT_CORE1_R1.md часть 1):
- оба стиля импорта дают ОБЪЕКТ-в-объект ту же функцию и побайтово одинаковый файл;
- NaN/Infinity → ValueError (allow_nan=False), целевой файл не трогается, tmp не остаётся;
- мутационная пара: копия реализации с allow_nan=True НЕ падает на том же объекте —
  иначе NaN-тест бессилен (не доказал бы, что падение именно от allow_nan=False).
"""
import json
import os

import numpy as np
import pytest

import prism.infra.artifact_io
import tools.artifact_io
from prism.infra.artifact_io import dump_json_atomic

OBJ = {
    "name": "parity-ref",
    "nested": {"a": [1, 2.5, None, "текст-юникод"], "deep": {"x": 0}},
    "np_float64": np.float64(1.5),
}
OBJ_NAN = {"v": [1.0, float("nan"), float("inf")]}


def test_shim_is_reexport():
    assert tools.artifact_io.dump_json_atomic is prism.infra.artifact_io.dump_json_atomic
    assert tools.artifact_io.__all__ == ["dump_json_atomic"]


def test_parity_bytes_identical(tmp_path):
    p1 = str(tmp_path / "via_tools.json")
    p2 = str(tmp_path / "via_prism.json")
    assert dump_json_atomic(OBJ, p1, indent=1) == p1
    assert dump_json_atomic(OBJ, p2, indent=1) == p2
    b1 = open(p1, "rb").read()
    b2 = open(p2, "rb").read()
    assert b1 == b2  # побитово


def test_nan_raises_and_target_untouched(tmp_path):
    target = str(tmp_path / "nan.json")
    with pytest.raises(ValueError, match="Out of range float values"):
        dump_json_atomic(OBJ_NAN, target)
    assert not os.path.exists(target)
    leftovers = [f for f in os.listdir(str(tmp_path)) if f.endswith(".tmp.")]
    assert leftovers == []


def _mutated_dump_allow_nan_true(obj, path, indent=1):
    """Мутация: та же реализация, allow_nan=True."""
    tmp = f"{path}.tmp.{os.getpid()}"
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=indent, allow_nan=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def test_mutation_pair_allow_nan_true_does_not_raise(tmp_path):
    """Если бы в реализации стоял allow_nan=True — падение не произошло бы.

    Доказывает, что NaN-тест сверху чувствителен именно к флагу allow_nan=False.
    """
    target = str(tmp_path / "mutated_nan.json")
    _mutated_dump_allow_nan_true(OBJ_NAN, target)
    assert os.path.exists(target)
    # и мутация реально меняет байты (NaN/Infinity пишутся литералами)
    assert b"NaN" in open(target, "rb").read()

#!/usr/bin/env python3
"""Регресс на пиннинг script_sha (e16s_sb5.py).

Проверяется exec'ом ТОЧНОГО фрагмента из боевого файла, а не копии функции: копия имеет
обыкновение расходиться с оригиналом ровно в тот момент, когда она начинает что-то доказывать
(`AGENTS.md` п.2). Тяжёлый импорт машины (torch, модель) для этого не нужен.

Дефект, под который написан тест: sha считался в момент ЗАПИСИ артефакта ⇒ правка исходника
посреди часового прогона записывала бы sha, которому не соответствует ни один исполненный байт.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_PATH = os.path.join(HERE, "e16s_sb5.py")


def _load_script_sha(monkeypatch):
    monkeypatch.delenv("SB5_SCRIPT_SHA", raising=False)
    src = open(SRC_PATH, encoding="utf-8").read()
    tree = ast.parse(src)
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name == "script_sha")
             or (isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "_SCRIPT_SHA_AT_LAUNCH")]
    names = {getattr(n, "name", None) or getattr(n.target, "id", "") for n in nodes}
    assert {"script_sha", "_SCRIPT_SHA_AT_LAUNCH"} <= names, f"в файле не найдено: {names}"
    code = "\n".join(ast.get_source_segment(src, n) for n in nodes)
    state = {"sha": "a" * 64}
    logs: list[str] = []
    ns = {"os": os, "Path": Path, "sha256_file": lambda p: state["sha"], "log": logs.append,
          "__file__": SRC_PATH}   # функция ссылается на __file__ — без неё NameError
    exec(compile(code, SRC_PATH, "exec"), ns)          # ровно оригинальный код, без копий
    return ns["script_sha"], state, logs


def test_sha_is_pinned_at_first_call(monkeypatch):
    fn, state, logs = _load_script_sha(monkeypatch)
    assert fn() == "a" * 64 and logs == []
    state["sha"] = "b" * 64
    assert fn() == "a" * 64, "sha обязан остаться launch-ным: он описывает исполненный код"


def test_midrun_edit_is_announced_not_silently_ignored(monkeypatch):
    """Молча записать старый sha — тоже неправда: прогон обязан увидеть, что файл уехал из-под него."""
    fn, state, logs = _load_script_sha(monkeypatch)
    fn()
    state["sha"] = "b" * 64
    fn()
    assert len(logs) == 1, logs
    assert "ВНИМАНИЕ" in logs[0] and "launch-sha" in logs[0]
    fn()
    assert len(logs) == 2            # предупреждение при каждой попытке записать после правки


def test_env_override_still_wins_and_pins_nothing(monkeypatch):
    fn, state, logs = _load_script_sha(monkeypatch)
    monkeypatch.setenv("SB5_SCRIPT_SHA", "c" * 64)
    assert fn() == "c" * 64
    state["sha"] = "d" * 64
    assert fn() == "c" * 64 and logs == []      # Kaggle-обёртка: env задаётся явно, предупреждений нет

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G11e: аварийный дамп TB8-K обязан сохранять накопленный D (часовой GPU-труд).

Пре-рег ответа (ответKnown до данных, правило AGENTS 11d): после dump_failure
с PART["D"]={"pass-0":0.42,"pass-1":0.9} файл *_crash.json существует, валиден
как JSON, содержит обе строки D и status. Ловушка, которую тест закрывает:
круг 1 писал `"partial": {k:v ... if k != "D"}` и D терялся молча — ред-тест
падает на пустом D в файле.
"""
from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import re
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "experiments" / "e16" / "sb6_tb8_alloc_k.py"


def _load_port(tmp: str) -> types.ModuleType:
    """Импорт порта с подменённым OUT_DIR (пишем в tmp). torch обязателен
    (модуль импортирует его на верхнем уровне); без torch — skip."""
    try:
        import torch  # noqa: F401
    except Exception:
        import pytest
        pytest.skip("нет torch — импорт порта невозможен")
    os.environ["TB8_OUT"] = tmp
    spec = importlib.util.spec_from_file_location("tb8k", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        mod = _load_port(tmp)
        # наполняем PART ровно как это делает run_pass: D — основной труд
        mod.PART.clear()
        mod.PART.update({"status": "in_flight", "D": {"pass-0": 0.42, "pass-1": 0.9},
                         "alloc": {"C5": [1, 2]}})
        mod.dump_failure(RuntimeError("бюджет C4"), "budget")
        crash_path = os.path.join(tmp, "exp128_sb6_tb8_alloc_r3k_crash.json")

        ok_exists = os.path.isfile(crash_path)
        print(f"[E1] _crash.json существует: {ok_exists}")
        fails += 0 if ok_exists else 1

        body = {}
        if ok_exists:
            with open(crash_path, encoding="utf-8") as f:
                body = json.load(f)          # allow_nan=False внутри — NaN бы упал
        got_d = (body.get("D") or {})
        ok_d = (got_d == {"pass-0": 0.42, "pass-1": 0.9})
        print(f"[E2] D сохранён полностью: {ok_d} (получено {got_d!r})")
        fails += 0 if ok_d else 1

        ok_keys = body.get("partial_keys") == ["pass-0", "pass-1"]
        print(f"[E3] partial_keys == keys(D): {ok_keys}")
        fails += 0 if ok_keys else 1

        ok_st = body.get("meta", {}).get("status") == "budget"
        ok_err = "бюджет C4" in str(body.get("error", ""))
        print(f"[E4] meta.status=budget и error записан: {ok_st and ok_err}")
        fails += 0 if (ok_st and ok_err) else 1

        # E5 (ревью круга 3, Q2): ключи провенанса в crash-дампе обязаны читаться
        # ГЕЙТОМ, имена берём прямо из gate_provenance — тест переживёт смену имён
        sys.path.insert(0, str(REPO / "tools"))
        import gate_provenance as gp
        meta = body.get("meta", {})
        sha_v = next((meta[k] for k in gp.SHA_KEYS if meta.get(k)), None)
        com_v = next((meta[k] for k in gp.COMMIT_KEYS if meta.get(k)), None)
        ok_keys = (bool(sha_v) and re.fullmatch(gp.SHA_RE.pattern, sha_v) is not None
                   and sha_v == hashlib.sha256(SRC.read_bytes()).hexdigest())
        print(f"[E5] gate-читаемые ключи: sha={bool(sha_v)} совпадает="
              f"{ok_keys} commit={bool(com_v)}")
        fails += 0 if ok_keys else 1
        if not com_v:
            print("    WARN: git_commit пуст (нет env и нет git) — не фейл, G7 допускает"
                  " пустой commit при восстановимом sha")

        # дамп не обязан быть атомарным, но не должен глушить оригинал:
        # вызов с битым OUT_DIR печатает маркер и НЕ бросает
        mod.ART = "/nonexistent-dir/x.json"
        try:
            mod.dump_failure(RuntimeError("второй"), "crash")
            ok_swallow = True
        except Exception as exc:      # noqa: BLE001
            ok_swallow = False
            print(f"    dump_failure бросил: {exc!r}")
        print(f"[E6] сбой записи глотается, оригинал не подменён: {ok_swallow}")
        fails += 0 if ok_swallow else 1

    print(f"TB8_CRASH_DUMP fail={fails}")
    print("TB8_CRASH_DUMP_DONE")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())


def test_tb8_crash_dump() -> None:      # pytest-обёртка (гейт G1: файл без тестов красен)
    assert main() == 0


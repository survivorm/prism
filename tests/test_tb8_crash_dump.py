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
import subprocess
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

        # E7 (ревью круга 4, класс P4): прогнать НАСТОЯЩИЙ гейт по всем трём формам
        # дампа. Ловушка, закрытая здесь: sha-подобный ключ в узле со script привязывается
        # к этому script (local_script_sha/store_sha256 давали ложный P4 до фикса
        # local_source+path); реплика — из констант порта, не на память
        names = []
        try:
            # E7 проверяет КОНТРАКТ сборки: git_commit берётся ТОЛЬКО из метки сборки
            # (GIT_COMMIT_MAIN больше не резервная ветка на `git rev-parse HEAD`, ревью
            # порта круга 2 п.4) ⇒ локально он пуст и P1_COMMIT_MISSING краснеет ЧЕСТНО.
            # Чтобы гейт проверял форму при реалистичном Kaggle-состоянии, ставим сюда
            # валидный коммит (как это делает инжект tools/kaggle_tb8.sh).
            mod.GIT_COMMIT_BUILD = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                text=True).stdout.strip()
            assert len(mod.GIT_COMMIT_BUILD) >= 8, "нет git — E7 нечего проверять"
            loc_sha_t = hashlib.sha256((REPO / mod.LOCAL_SCRIPT).read_bytes()).hexdigest()
            # crash-форма перечитывается с диска и пересобирается С ТЕМ ЖЕ commit,
            # что и две другие (метка ставилась выше) — иначе сравниваем разные состояния
            body["meta"]["git_commit"] = mod.GIT_COMMIT_BUILD
            part = {"status": "after_c4", "D": {"pass-0": 0.42},
                    "meta": mod._provenance()}
            final = {"meta": {**mod._provenance(),
                              "local_source": {"script": mod.LOCAL_SCRIPT,
                                               "script_sha": loc_sha_t},
                              "store_sha256": mod.STORE_SHA256,
                              "path": mod.LOCAL_STORE_ORIGINAL},
                     "claim": {"x": 1}}
            for nm, obj in (("_test_gatecheck_crash.json", body),
                            ("_test_gatecheck_partial.json", part),
                            ("_test_gatecheck_final.json", final)):
                p = REPO / "results" / "E16s" / nm
                p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
                names.append(p)
            gfails, gchecked, _, gstats = gp.check_artifacts(str(REPO))
            mine = [f for f in gfails if "_test_gatecheck_" in f[1]]
            ok_g7 = (gchecked >= 3 and not mine)
            print(f"[E7] gate_provenance по 3 формам: checked={gchecked} "
                  f"наших-фейлов={len(mine)} data_sha_checked={gstats['data_sha_checked']} "
                  f"OK={ok_g7}")
            for f_ in mine[:4]:
                print(f"    {f_[0]} {f_[1]}: {f_[2][:90]}")
            fails += 0 if ok_g7 else 1
        finally:
            for p in names:
                p.unlink(missing_ok=True)

    print(f"TB8_CRASH_DUMP fail={fails}")
    print("TB8_CRASH_DUMP_DONE")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())


def test_tb8_crash_dump() -> None:      # pytest-обёртка (гейт G1: файл без тестов красен)
    assert main() == 0



# ------------------------------------------------------------------ провенанс сборки (r3k)
def _load_port_mod():
    import importlib.util as iu
    sys.path.insert(0, os.path.join(REPO, "experiments", "e16"))
    spec = iu.spec_from_file_location(
        "tb8k", os.path.join(REPO, "experiments", "e16", "sb6_tb8_alloc_k.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)      # импорт не трогает GPU/стор (всё в main)
    return mod


def test_markers_unique_in_git_file():
    """Ровно одно вхождение каждого маркера: при двух str.replace обвязки съедает
    маркеры внутри функции де-инжекта — провенанс выглядит заполненным и невосстановим
    (прецедент 12:36)."""
    k = _load_port_mod()
    src = open(os.path.join(REPO, "experiments", "e16", "sb6_tb8_alloc_k.py"),
               encoding="utf-8").read()
    for name, mk in k._markers().items():
        assert src.count(mk) == 1, (name, mk, src.count(mk))


def test_markers_match_wrapper_script():
    """Имена маркеров в коде и в обвязке обязаны совпадать (расхождение = молча
    невосстановимый sha; прецедент @@BUILT_AT@@, 12:46)."""
    k = _load_port_mod()
    wrap = open(os.path.join(REPO, "tools", "kaggle_tb8.sh"), encoding="utf-8").read()
    for name, mk in k._markers().items():
        assert wrap.count(mk) >= 2, (name, mk, wrap.count(mk))   # замена + пост-проверка


def test_inject_then_deinject_is_identity(tmp_path):
    """Известный ответ: залитые байты → де-инжект → sha гитового файла ТОЧНО."""
    import hashlib
    import shutil
    k = _load_port_mod()
    src_path = os.path.join(REPO, "experiments", "e16", "sb6_tb8_alloc_k.py")
    git_blob = hashlib.sha256(open(src_path, "rb").read()).hexdigest()
    dst = tmp_path / "script.py"
    shutil.copy(src_path, dst)
    commit, lsha, built = "a" * 40, "b" * 64, "2026-01-01T00:00:00Z"
    txt = dst.read_text(encoding="utf-8")
    rep = {"commit": commit, "local_sha": lsha, "built_at": built}
    for mk, val in [(k._markers()[key], rep[key]) for key in k._markers()]:
        assert txt.count(mk) == 1
        txt = txt.replace(mk, val)
    dst.write_text(txt, encoding="utf-8")
    import importlib.util as iu
    spec = iu.spec_from_file_location("tb8k_inj", str(dst))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runtime, git_sha = mod._shas()
    assert runtime == hashlib.sha256(txt.encode("utf-8")).hexdigest()
    assert git_sha == git_blob, (git_sha[:12], git_blob[:12])
    prov = mod._provenance()
    assert prov["script_sha"] == git_blob and prov["git_commit"] == commit
    assert prov["build_stamp"] == rep and prov["kernel_runtime_sha"] == runtime


def test_uninjected_stamp_is_not_a_commit():
    """Пуш мимо обвязки: незаменённый маркер НЕ должен притворяться коммитом."""
    k = _load_port_mod()
    assert k._stamp_val("commit") == "" or len(k._stamp_val("commit")) >= 8
    assert k._stamp_val("commit") not in k._markers().values()


def test_store_not_resolved_at_import():
    """Путь стора определяется в main под try (ревью порта круга 2, п.3б): при импорте
    он пуст, а не «прежний невалидный абсолют»."""
    k = _load_port_mod()
    assert k.STORE == "", k.STORE

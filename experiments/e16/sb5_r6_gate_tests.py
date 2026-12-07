#!/usr/bin/env python
"""САМО-АУДИТ гейтов R6 (MAJOR-1, MAJOR-2, minor-2) — исполняются РЕАЛЬНЫЕ функции модуля
e16s_sb5, не копии. Негативные ветки обязательны (AGENTS.md п.2: guard обязан быть протестирован
exec'ом точного фрагмента, глазами не считается).

Два режима:
  pytest -q experiments/e16/sb5_r6_gate_tests.py     # собирается сборщиком (гейт G1)
  python3 experiments/e16/sb5_r6_gate_tests.py       # печатает строки PASS/FAIL + маркер
Маркер: R6_GATE_TESTS_DONE"""
import importlib
import json
import os
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

QUANT_PIN_REF = "1a73ca54dbcf2a5e"
STORE_PROBE_REF = "0149141e9b9aae95"
_CACHE: dict = {}


def _fresh(**env):
    """Импорт машины заново с заданным SB5_DEV/SB5_* (пины можно переопределить env'ом)."""
    for k in ("SB5_DEV", "SB5_QUANT_PIN", "SB5_PARITY_ART", "SB5_MANIFEST_SHA", "SB5_STORE_PROBE_SHA"):
        os.environ.pop(k, None)
    os.environ.update({k: str(v) for k, v in env.items()})
    for m in [k for k in sys.modules if k.startswith("e16s_sb5")]:
        del sys.modules[m]
    return importlib.import_module("e16s_sb5")


def _store():
    """Настоящий стор (mmap — без пика RSS)."""
    if "st" not in _CACHE:
        import torch
        _CACHE["st"] = torch.load("/data/e16s_sb3a/sb3a_layers.pt", map_location="cpu",
                                  mmap=True, weights_only=False)
    return _CACHE["st"]


def _check(name, fn, want):
    """want='ok' — не бросает; want=подстрока — обязан бросить с этой подстрокой.
    Возвращает (имя, ok, ожидание_исключения, что_вышло)."""
    try:
        fn()
        got, err = "ok", ""
    except BaseException as e:                        # SystemExit/AssertionError — оба ловим
        got, err = type(e).__name__, str(e)
    good = (got == "ok") if want == "ok" else (want in err or got != "ok")
    return (name, good, want != "ok", f"{got}: {err[:88]}")


def _run_all() -> list:
    import torch
    res = []

    # T1: пустой env НЕ выключает пин (ревью R6 MAJOR-1)
    X = _fresh(SB5_QUANT_PIN="")
    res.append(("T1 QUANT_PIN неубиваем пустым env", X.QUANT_PIN == QUANT_PIN_REF, False,
                f"QUANT_PIN={X.QUANT_PIN!r}"))

    # T2/T3: store_probe на РЕАЛЬНЫХ байтах; негатив на битом пине
    st = _store()
    res.append(_check("T2 store_probe позитив", lambda: X._store_probe(st, "(test)"), "ok"))
    X.STORE_PROBE_SHA = "0" * 16
    res.append(_check("T3 store_probe негатив (битый пин)", lambda: X._store_probe(st, "(bad)"),
                      "store_probe"))
    X.STORE_PROBE_SHA = STORE_PROBE_REF

    # T5: ловит ПОДСОВЫВАНИЕ строк (норма почти та же, байты другие) — то, что rms_store не ловит
    st2 = {"h_Q": st["h_Q"].clone(), "h_F": st["h_F"].clone()}
    st2["h_Q"][3][10] = st2["h_Q"][3][11]
    res.append(_check("T5 store_probe ловит подсовывание строк", lambda: X._store_probe(st2, "(swap)"),
                      "store_probe"))
    del st2

    # T6..T15: _require_parity по всем веткам
    X.DEV = torch.device("cpu")
    res.append(_check("T6 parity: CPU full-run не гейтится", lambda: X._require_parity(512), "ok"))
    X.DEV = torch.device("cuda")
    os.environ.pop("SB5_PARITY_ART", None)
    res.append(_check("T7 parity: cuda full-run без env = STOP", lambda: X._require_parity(512),
                      "SB5_FATAL parity"))
    os.environ["SB5_PARITY_ART"] = "/nonexistent/sb5_parity_r5.json"
    res.append(_check("T8 parity: cuda, файла нет = STOP", lambda: X._require_parity(512),
                      "SB5_FATAL parity"))
    os.environ["SB5_PARITY_ART"] = ""
    res.append(_check("T9 parity: cuda, пустой env = STOP", lambda: X._require_parity(512),
                      "SB5_FATAL parity"))
    os.environ.pop("SB5_PARITY_ART", None)
    res.append(_check("T10 parity: cuda, 8 доков (S2/S3) — не гейтится", lambda: X._require_parity(8), "ok"))

    tmp = pathlib.Path(tempfile.mkdtemp())

    def art(par, md, tau):
        p = tmp / f"p_{par}_{md}_{tau}.json"
        p.write_text(json.dumps({"meta": {"tau_parity": tau}, "SB5_PARITY": par,
                                 "max_abs_delta": md}), encoding="utf-8")
        return str(p)

    os.environ["SB5_PARITY_ART"] = art("OK", 0.0012, 0.005)
    res.append(_check("T11 parity: OK/Δ<τ — пропуск", lambda: X._require_parity(512), "ok"))
    os.environ["SB5_PARITY_ART"] = art("FAIL", 0.0012, 0.005)
    res.append(_check("T12 parity: SB5_PARITY=FAIL = STOP", lambda: X._require_parity(512),
                      "SB5_FATAL parity"))
    os.environ["SB5_PARITY_ART"] = art("OK", 0.0090, 0.005)
    res.append(_check("T13 parity: Δ>τ = STOP", lambda: X._require_parity(512), "SB5_FATAL parity"))
    os.environ["SB5_PARITY_ART"] = art("OK", 0.0040, 0.040)      # τ расширен после данных
    res.append(_check("T14 parity: расширенный τ = STOP", lambda: X._require_parity(512),
                      "SB5_FATAL parity"))
    os.environ["SB5_PARITY_ART"] = art("OK", float("nan"), 0.005)
    res.append(_check("T15 parity: NaN-дельта = STOP (NaN<=τ ложь)", lambda: X._require_parity(512),
                      "SB5_FATAL parity"))

    # T16/T17: пин манифеста (позитив на настоящем файле, негатив на подменённом)
    real = pathlib.Path("/data/e16s_sb5_kaggle2/MANIFEST.json")
    X.DEV = torch.device("cpu")
    X.EXP_MAN, X.EXPORT_DIR = None, real.parent
    res.append(_check("T16 MANIFEST позитив (sha=пин)", lambda: X._exp_manifest(), "ok"))
    bad = tmp / "exp"
    bad.mkdir()
    (bad / "MANIFEST.json").write_text(
        real.read_text(encoding="utf-8").replace('"sha256"', '"sha99"', 1), encoding="utf-8")
    X.EXP_MAN, X.EXPORT_DIR = None, bad
    res.append(_check("T17 MANIFEST негатив (подменённый) = STOP", lambda: X._exp_manifest(),
                      "MANIFEST.json sha"))
    return res


def results() -> list:
    if "res" not in _CACHE:
        _CACHE["res"] = _run_all()
    return _CACHE["res"]


# ---------- pytest ----------
def test_r6_gates_all_branches_pass():
    bad = [r for r in results() if not r[1]]
    assert not bad, f"гейты R6 не прошли: {bad}"


def test_r6_gates_include_negative_branches():
    """Мета-тест: файл не должен выродиться в одни позитивные проверки (иначе «тесты есть,
    guard'ы не тронуты»)."""
    neg = [r for r in results() if r[2]]
    assert len(neg) >= 8, f"негативных веток {len(neg)} (<8): гейты не проверяются"


# ---------- скрипт-режим (маркер для само-аудита) ----------
if __name__ == "__main__":
    for name, good, _neg, detail in results():
        print(f"{'PASS' if good else 'FAIL'} {name} -> {detail}", flush=True)
    n, f = len(results()), sum(1 for r in results() if not r[1])
    print(f"\nR6_GATE_TESTS n={n} fail={f}")
    print("R6_GATE_TESTS_DONE" if f == 0 else f"R6_GATE_TESTS_FAILED={f}")

#!/usr/bin/env python3
"""G13: обязательные поля НОВЫХ артефактов (17.12, Запрос 24).

Нормы — docs/RULES_EXPERIMENT.md пункт 10 («машина версионируется
(machine + machine_subrevision в claim и манифестах)») и §trackio пункт 2
(«краш — НЕ молча… status ok|crash|interrupted», started_at/finished_at).
Поля живут в tools/gate_artifact_fields_spec.json — ДОПОЛНЯЕМЫЙ список
(запрос оператора, Запрос 24): добавить поле = одна запись JSON.

Скоуп (механика G7): results/**/*.json, СОЗДАННЫЕ не раньше EPOCH
(первый коммит, тронувший файл; untracked = mtime). Исключение
`*.smoke.json` — смок-артефакт не ран-артефакт (house-конвенция
именования). Проверка — только к claim-shaped JSON (топ-уровень несёт
хотя бы один из claim_shape_keys); data-stores (чистые данные) не
краснеют и считаются в data_skipped (молчание не дефект — счётчик
печатаются).

v1 — только недвусмысленные поля (F1–F4, см. spec): machine, status,
meta.started_at, meta.finished_at. DEFERRED (active=false + причина в
spec): R-статус+spread (суждение о каналах; цель правила — опубликованные
числа в доках), peak_est/peak_rss_gb (нет определения «тяжёлого» прогона),
axis_fingerprints и meta.machine.formulas (условные требования — суждение).

Allowlist НЕТ намеренно: поле в новый артефакт добавляется одной строкой —
allowlist легализовал бы его постоянное отсутствие (антисмысл пункта 10).

Запуск:
    tools/gate_artifact_fields.py            # гейт (RC 0/1)
    tools/gate_artifact_fields.py --selftest # designed-сценарий (п.11д/п.22)
"""
from __future__ import annotations

import datetime
import fnmatch
import glob
import json
import os
import subprocess
import sys

SPEC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "gate_artifact_fields_spec.json")


def _first_add_map(repo, rels):
    """rel -> first-add ts за ОДИН git-вызов (batch-версия _git_first_add_ts).

    git log идёт newest-first: последний попавшийся ts для пути = САМОЕ СТАРОЕ
    добавляющее коммит = first add. Untracked (нет в выводе) — mtime-фолбэк
    вызывающим (механика G7).
    """
    out = {}
    if not rels:
        return out
    p = subprocess.run(
        ["git", "-C", repo, "log", "--diff-filter=A", "--no-renames",
         "--format=%ct%x1e", "--name-only", "--", "results/"],
        capture_output=True, text=True)
    rels = set(rels)
    cur_ts = None
    # split("\n"), НЕ splitlines(): splitlines() ест U+001E как line-boundary
    # (проверено 17.12: ts-строка «пропадала» вместе с разделителем)
    for line in p.stdout.split("\n"):
        if "\x1e" in line:
            head = line.split("\x1e", 1)[0].strip()
            if head.isdigit():
                cur_ts = float(head)
            continue
        rel = line.strip()
        if cur_ts is not None and rel in rels:
            out[rel] = cur_ts  # перезапись: последний (самый старый) = first add
    return out


def load_spec(path=SPEC_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _resolve(obj, field):
    """JSON-путь через точку: meta.machine.formulas."""
    cur = obj
    for part in field.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def check_field(obj, entry):
    """-> (ok, message)."""
    rule = entry["rule"]
    present, value = _resolve(obj, entry["field"])
    if not present:
        return False, f"{entry['id']} {entry['field']}: поле отсутствует"
    if rule == "nonempty_string":
        if not isinstance(value, str) or not value.strip():
            return False, (f"{entry['id']} {entry['field']}: ожидала непустую "
                           f"строку, дано {value!r}")
    elif rule == "enum":
        if value not in entry.get("values", []):
            return False, (f"{entry['id']} {entry['field']}: {value!r} не в "
                           f"{entry.get('values')}")
    elif rule == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, f"{entry['id']} {entry['field']}: ожидало число, дано {value!r}"
    elif rule == "nonempty":
        if value is None or value == "" or value == [] or value == {}:
            return False, f"{entry['id']} {entry['field']}: пусто"
    else:
        raise SystemExit(f"gate_artifact_fields_spec.json: неизвестное rule={rule!r} "
                         f"для {entry['id']} — исправьте spec (fail-closed)")
    return True, ""


def check(repo, spec):
    """-> (violations, checked, exempt, data_skipped, smoke_skipped, deferred)."""
    epoch = spec["epoch"]
    cut = datetime.datetime.strptime(epoch, "%Y-%m-%dT%H:%M:%SZ")
    cut_ts = cut.replace(tzinfo=datetime.timezone.utc).timestamp()
    claim_keys = set(spec["claim_shape_keys"])
    excludes = spec.get("exclude_patterns", [])

    violations, checked, exempt = [], 0, 0
    data_skipped, smoke_skipped = 0, 0
    active = [f for f in spec["fields"] if f.get("active", True)]
    deferred = [f for f in spec["fields"] if not f.get("active", True)]

    all_paths = sorted(glob.glob(os.path.join(repo, spec["glob"]), recursive=True))
    rels = [os.path.relpath(p, repo) for p in all_paths
            if os.path.isfile(p) and not any(fnmatch.fnmatch(os.path.basename(p), pat)
                                             for pat in excludes)]
    ts_map = _first_add_map(repo, rels)

    for path in all_paths:
        if not os.path.isfile(path):
            continue
        rel = os.path.relpath(path, repo)
        base = os.path.basename(path)
        if any(fnmatch.fnmatch(base, pat) for pat in excludes):
            smoke_skipped += 1
            continue
        added = ts_map.get(rel)
        if added is None:
            added = float(os.path.getmtime(path))
        if added < cut_ts:
            exempt += 1
            continue
        try:
            obj = json.load(open(path, encoding="utf-8"))
        except Exception as exc:
            violations.append((rel, ["UNREADABLE", str(exc)[:60]]))
            continue
        if not isinstance(obj, dict) or not (claim_keys & set(obj.keys())):
            data_skipped += 1
            continue
        checked += 1
        fails = []
        for entry in active:
            ok, msg = check_field(obj, entry)
            if not ok:
                fails.append(msg)
        if fails:
            violations.append((rel, fails))
    return violations, checked, exempt, data_skipped, smoke_skipped, deferred


def selftest():
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix="g13_selftest_")
    try:
        os.makedirs(os.path.join(tmp, "results"))
        spec = load_spec()

        good = {
            "kind": "claim",
            "machine": "selftest-machine-r1",
            "status": "ok",
            "script_sha256": "x" * 64,
            "meta": {"started_at": "2026-12-17T09:00:00Z",
                     "finished_at": "2026-12-17T09:30:00Z"},
        }
        with open(os.path.join(tmp, "results", "good.json"), "w", encoding="utf-8") as f:
            json.dump(good, f)
        bad = dict(good)
        bad["status"] = "mystery"          # F2: не в enum
        del bad["meta"]["finished_at"]     # F4: отсутствует
        with open(os.path.join(tmp, "results", "bad.json"), "w", encoding="utf-8") as f:
            json.dump(bad, f)
        data = {"values": [1, 2, 3]}       # data-store: без claim-ключей => skip
        with open(os.path.join(tmp, "results", "data.json"), "w", encoding="utf-8") as f:
            json.dump(data, f)

        far_future = "2999-01-01T00:00:00Z"
        violations, checked, exempt, data_skipped, smoke_skipped, deferred = check(tmp, {
            **spec, "epoch": far_future})
        # EPOCH в будущем: всё legacy
        assert (violations, checked, data_skipped) == ([], 0, 0), \
            f"future-epoch должен exempt-ить всё: {violations} {checked}"
        violations, checked, exempt, data_skipped, smoke_skipped, deferred = check(tmp, spec)
        # EPOCH из spec (2026-12-17): файлы созданы «сейчас» (2026-12-17 > cut)
        print(f"G13 selftest: в {tmp}")
        print(f"  checked={checked} exempt={exempt} data_skipped={data_skipped} "
              f"smoke_skipped={smoke_skipped} deferred={len(deferred)}")
        print(f"  violations: {violations}")
        if checked != 2 or data_skipped != 1:
            print("SELFTEST_FAIL: selector claim-shaped/data неверен")
            return 1
        bad_rel = [v for v in violations if v[0].endswith("bad.json")]
        if not bad_rel:
            print("SELFTEST_FAIL: bad.json не пойман")
            return 1
        msgs = " | ".join(bad_rel[0][1])
        if "F2" not in msgs or "F4" not in msgs:
            print(f"SELFTEST_FAIL: ожидаю F2 и F4 в {msgs}")
            return 1
        print("G13 selftest: designed-сценарий работает (нет поля => RC=1)")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_gate(repo="."):
    repo = os.path.abspath(repo)
    spec = load_spec()
    (violations, checked, exempt, data_skipped,
     smoke_skipped, deferred) = check(repo, spec)
    print(f"G13 artifact-fields (EPOCH={spec['epoch']}; скоуп = созданы не раньше, "
          f"claim-shaped, без *.smoke.json)")
    print(f"активных полей: {len([f for f in spec['fields'] if f.get('active', True)])}, "
          f"deferred (долг, не валит): {len(deferred)}")
    for f in deferred:
        print(f"  DEFERRED {f['id']} {f['field']}: {f.get('deferred', '')[:80]}")
    print(f"в скоупе (claim-shaped): {checked}, legacy_exempt={exempt}, "
          f"data_skipped={data_skipped}, smoke_skipped={smoke_skipped}")
    for rel, fails in violations:
        print(f"  VIOLATION {rel}:")
        for msg in fails:
            print(f"    {msg}")
    rc = 1 if violations else 0
    print(f"G13: rc={rc}")
    return rc


def main(argv):
    if "--selftest" in argv:
        return selftest()
    return run_gate(".")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

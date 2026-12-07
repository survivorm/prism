#!/usr/bin/env python3
"""G7 — провенанс артефакта обязан быть ВОССТАНОВИМЫМ, а не просто записанным.

Зачем (замер 2026.12.07, линия E16s SB5-r5). В `sb5_restore_r5.json` поле `meta.script_sha`
есть — и всё равно ни одно из чисел r5 нельзя соотнести с кодом:

  * `20d64423d5ef3868…` (сам артефакт + ckpt `d7a2b693`) — не совпадает ни с одной из 11 версий
    `experiments/e16/e16s_sb5.py` в git;
  * `edfc08120885eab1…` (ckpt `98a2ba61`, доки 0–2 того же прогона) — тоже не в git;
  * `19ff7b56a2284556…` (`sb5_sensitivity_r5.json`) — в git есть (`3a063c4`);
  * `trackio` для `exp113_e16s_sb5_restore_r5` содержит ДВА других sha (`edfc0812`, `5749f8e8`)
    под одним именем рана, а `exp115_e16s_sb5_fp16_floor_full_r1` — вообще без `script_sha`.

Итог: заголовочный артефакт собран из накоплений двух незакоммиченных ревизий. Наличие поля
`script_sha` от этого не спасает — спасает только проверка, что отпечаток **кому-то
принадлежит**: файлу на диске или блобу на записанном коммите. Отсюда правила гейта.

Правила (применяются к файлам, созданным НЕ РАНЬШЕ `EPOCH`; остальное — grandfathered,
число экземптов печатается в строке итога, молча не исчезает):

  P1  в артефакте есть `script_sha` (64 hex), `script` (путь в репозитории) и `git_commit`;
  P2  `script_sha` совпадает с sha256 файла на диске ИЛИ с sha256 блоба `git_commit:script`
      (иначе числа невосстановимы → PROV_SHA_NOT_RECONSTRUCTIBLE);
  P3  trackio (`configs.config`): `script_sha` есть, восстанавливается по скрипту из
      `_Command`, и под одним `run_name` не два разных sha (ловушка trackio 0.45.1:
      повторный init с тем же именем создаёт дубль, и «какой код дал эти числа» становится
      вопросом веры).

Ни сети, ни GPU, ни весов. Пути и `EPOCH` параметризуются — тесты гоняют на фейковых деревьях.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time

# Момент введения гейта: всё, создано позже, обязано соответствовать; всё до — экземпт.
EPOCH = "2026-12-07T12:00:00"
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
META_KEYS = ("meta", "provenance", "scope")
SHA_KEYS = ("script_sha", "sha256_script", "code_sha")
SCRIPT_KEYS = ("script", "script_path", "code_path")
COMMIT_KEYS = ("git_commit", "commit", "head_commit")


def _fields(obj):
    """(sha, script, commit) из верхнего уровня и meta/provenance/scope — первое найденное."""
    roots = [obj] + [obj[k] for k in META_KEYS if isinstance(obj.get(k), dict)]
    out = {}
    for key, keys in (("sha", SHA_KEYS), ("script", SCRIPT_KEYS), ("commit", COMMIT_KEYS)):
        for r in roots:
            for k in keys:
                v = r.get(k)
                if isinstance(v, str) and v.strip():
                    out[key] = v.strip()
                    break
            if key in out:
                break
    return out.get("sha"), out.get("script"), out.get("commit")


def _sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _git_blob_sha(repo, commit, relpath):
    """sha256 содержимого блоба `commit:relpath`; None — коммита/пути нет или git недоступен."""
    if not commit or not relpath:
        return None
    try:
        p = subprocess.run(["git", "-C", repo, "cat-file", "blob", f"{commit}:{relpath}"],
                           capture_output=True)
    except OSError:
        return None
    if p.returncode != 0:
        return None
    return hashlib.sha256(p.stdout).hexdigest()


def check_artifacts(repo, epoch=EPOCH, patterns=("results/**/*.json",), max_mb=8):
    """-> (fails[(код,относ_путь,детали)], checked, exempt)"""
    fails, checked, exempt = [], 0, 0
    import datetime
    cut = datetime.datetime.fromisoformat(epoch).timestamp()
    seen = set()
    for pat in patterns:
        for path in sorted(glob.glob(os.path.join(repo, pat), recursive=True)):
            if path in seen or not os.path.isfile(path):
                continue
            seen.add(path)
            if os.path.getmtime(path) < cut:
                exempt += 1
                continue
            if os.path.getsize(path) > max_mb * 1024 * 1024:
                continue
            try:
                obj = json.load(open(path, encoding="utf-8"))
            except Exception as exc:
                fails.append(("ARTIFACT_UNREADABLE", os.path.relpath(path, repo), str(exc)[:80]))
                continue
            if not isinstance(obj, dict):
                continue
            checked += 1
            rel = os.path.relpath(path, repo)
            sha, script, commit = _fields(obj)
            if not sha or not SHA_RE.match(sha):
                fails.append(("P1_SHA_MISSING", rel, f"script_sha={str(sha)[:16]!r}"))
                continue
            if not script:
                fails.append(("P1_SCRIPT_MISSING", rel, "нет поля script/script_path"))
                continue
            if not commit or not COMMIT_RE.match(commit):
                fails.append(("P1_COMMIT_MISSING", rel, f"git_commit={str(commit)[:12]!r}"))
                continue
            abs_script = os.path.join(repo, script)
            disk = _sha256_file(abs_script) if os.path.isfile(abs_script) else None
            blob = _git_blob_sha(repo, commit, script)
            if sha in (disk, blob):
                continue
            if disk is None and blob is None:
                fails.append(("P2_SCRIPT_UNREACHABLE", rel,
                              f"{script} нет на диске и в {commit[:8]}"))
            else:
                fails.append(("P2_SHA_NOT_RECONSTRUCTIBLE", rel,
                              "записан %s; диск %s; git %s" % (
                                  sha[:12], (disk or "—")[:12], (blob or "—")[:12])))
    return fails, checked, exempt


def check_trackio(repo, epoch=EPOCH, db_rel=".trackio/prism.db"):
    """-> (fails[(код,run_name,детали)], runs_checked). Нет БД — пустой список, не падение."""
    db = os.path.join(repo, db_rel)
    if not os.path.exists(db):
        return [], 0
    import datetime
    cut = datetime.datetime.fromisoformat(epoch).timestamp()
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        rows = con.execute("select run_name, config, created_at from configs").fetchall()
    except sqlite3.Error:
        return [], 0
    by_run, fails, checked = {}, [], 0
    for run_name, cfg, created in rows:
        try:
            t = datetime.datetime.fromisoformat(str(created).replace("Z", "+00:00")).timestamp()
        except Exception:
            t = cut + 1
        if t < cut:
            continue
        try:
            d = json.loads(cfg or "{}")
        except Exception:
            d = {}
        checked += 1
        sha = d.get("script_sha")
        cmd = d.get("_Command") or ""
        script = cmd.split()[1] if len(cmd.split()) > 1 else ""
        by_run.setdefault(run_name, set()).add(str(sha))
        if not sha or not SHA_RE.match(str(sha)):
            fails.append(("P3_TK_SHA_MISSING", run_name, f"script_sha={str(sha)[:12]!r}"))
            continue
        if not script or not os.path.isfile(os.path.join(repo, script)):
            fails.append(("P3_TK_SCRIPT_UNKNOWN", run_name, f"_Command={cmd[:60]!r}"))
            continue
        if _sha256_file(os.path.join(repo, script)) != sha:
            fails.append(("P3_TK_SHA_NOT_RECONSTRUCTIBLE", run_name,
                          "записан %s, диск %s" % (str(sha)[:12], _sha256_file(
                              os.path.join(repo, script))[:12])))
    for run_name, shas in sorted(by_run.items()):
        clean = {s for s in shas if s and s != "None"}
        if len(clean) > 1:
            fails.append(("P3_TK_DUP_SHA", run_name, "sha=" + ",".join(sorted(x[:12] for x in clean))))
    return fails, checked


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    repo = argv[0] if argv else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    epoch = argv[1] if len(argv) > 1 else EPOCH
    t0 = time.time()
    afails, achecked, aexempt = check_artifacts(repo, epoch)
    tfails, tchecked = check_trackio(repo, epoch)
    for code, rel, detail in afails:
        print(f"{code} {rel}  ({detail})")
    for code, run_name, detail in tfails:
        print(f"{code} trackio:{run_name}  ({detail})")
    print(f"G7: checked={achecked} legacy_exempt={aexempt} trackio_checked={tchecked} "
          f"artifact_failures={len(afails)} trackio_failures={len(tfails)} "
          f"epoch={epoch} t={time.time() - t0:.1f}s")
    return 1 if (afails or tfails) else 0


if __name__ == "__main__":
    raise SystemExit(main())

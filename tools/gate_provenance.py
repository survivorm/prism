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

import datetime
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
# ВАЖНО (после R3CODE/F3): наивные строки читаются как UTC. Момент введения — 12:00 по зоне
# бокса (Europe/Moscow), т.е. 09:00Z; запись «12:00» без суффикса теперь означала бы 15:00 MSK
# и молча снимала бы проверку со всех сегодняшних артефактов.
EPOCH = "2026-12-07T09:00:00Z"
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


def _to_utc_ts(value) -> float:
    """UTC-aware таймстемп (R3CODE/F3).

    Прежний `fromisoformat(<naive>).timestamp()` трактовал наивную строку по ЛОКАЛЬНОЙ зоне,
    а `created_at` trackio пишет наивный UTC. Замер на одном репо и одной epoch:
    `TZ=UTC → checked=0 legacy_exempt=882 RC=0`, `TZ=Europe/Moscow → checked=9 RC=1`, т.е. в UTC
    (Kaggle/CI) гейт был зелёным потому, что ничего не проверял. Наивное время читаем как UTC,
    явный offset уважаем; сравнение идёт с `time.time()`, который от зоны не зависит.
    """
    s = str(value).strip().replace("Z", "+00:00")
    dt = datetime.datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.timestamp()


def _git_available(repo, _cache={}):
    """Проверка коммита возможна только там, где есть git. Без git её невозможно исполнить —
    тогда она НЕ выдаёт «всё хорошо», а помечается в итоге (`git=absent`), чтобы пустота
    не выглядела зелёной (тот же класс дефекта, что F3)."""
    if repo not in _cache:
        try:
            p = subprocess.run(["git", "-C", repo, "rev-parse", "--git-dir"], capture_output=True)
            _cache[repo] = (p.returncode == 0)
        except OSError:
            _cache[repo] = False
    return _cache[repo]


def _git_commit_exists(repo, commit) -> bool:
    """R3CODE/M3: раньше `git_commit` было достаточно написать правдоподобно."""
    if not commit or not COMMIT_RE.match(commit):
        return False
    try:
        p = subprocess.run(["git", "-C", repo, "cat-file", "-e", f"{commit}^{{commit}}"],
                           capture_output=True)
    except OSError:
        return False
    return p.returncode == 0


def _git_first_add_ts(repo, relpath):
    """M1: возраст — дата первого коммита пути, а не mtime (его ставят checkout/rsync/HF)."""
    try:
        p = subprocess.run(["git", "-C", repo, "log", "--diff-filter=A", "--format=%ct",
                            "--", relpath], capture_output=True, text=True)
    except OSError:
        return None
    lines = [x for x in (p.stdout or "").split() if x.strip().isdigit()]
    return float(lines[-1]) if lines else None


SHA_KEY_RE = re.compile(r"(^|_)(sha256|sha|hash)$|^(sha256|hash)_")
DIRTY_KEYS = ("git_dirty_at_launch", "dirty", "git_dirty")
ALLOWED_SCRIPT_PREFIX = ("experiments/", "tools/", "src/", "py/", "sycl_prism/", "docs/")


def _walk_provenance(obj, path="", depth=0):
    """Все узлы артефакта с отпечатком кода/данных (R3CODE/F1: раньше смотрели только верх).

    -> (путь_в_дереве, ключ, sha, script, commit, data_path)
    """
    if depth > 8:
        return
    if isinstance(obj, dict):
        shas = [(k, v.strip()) for k, v in obj.items()
                if isinstance(v, str) and SHA_RE.match(v.strip()) and SHA_KEY_RE.search(k)]
        if shas:
            script = next((obj[k].strip() for k in SCRIPT_KEYS
                           if isinstance(obj.get(k), str) and obj[k].strip()), None)
            commit = next((obj[k].strip() for k in COMMIT_KEYS
                           if isinstance(obj.get(k), str) and COMMIT_RE.match(obj[k].strip())), None)
            data_path = obj.get("path") if isinstance(obj.get("path"), str) else None
            for k, sha in shas:
                yield (f"{path}.{k}" if path else k, k, sha, script, commit,
                       data_path.strip() if data_path else None)
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                yield from _walk_provenance(v, f"{path}.{k}" if path else k, depth + 1)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:50]):
            if isinstance(v, (dict, list)):
                yield from _walk_provenance(v, f"{path}[{i}]", depth + 1)


def _reconstructible(repo, sha, script, commits):
    """(ok, disk, blob). Перебирает записанные коммиты в порядке приоритета."""
    abs_script = os.path.join(repo, script) if script else None
    disk = _sha256_file(abs_script) if abs_script and os.path.isfile(abs_script) else None
    blob = None
    for c in [x for x in commits if x]:
        blob = _git_blob_sha(repo, c, script)
        if sha in (disk, blob):
            return True, disk, blob
    return False, disk, blob


def check_artifacts(repo, epoch=EPOCH, patterns=("results/**/*.json",), max_mb=8):
    """-> (fails, checked, exempt, stats). P1/P2 — верхний уровень, P4 — всё дерево артефакта.

    M2: пропуски перестали быть молчаливыми (`big_unchecked`/`nonrecord`/`n_json`/...). В RC они
    не идут намеренно: включать их = менять правило задним числом для 22 уже существующих
    больших файлов (AGENTS п.10); молчание было дефектом, краснота «на вчера» — нет.
    """
    fails, checked, exempt = [], 0, 0
    stats = {"big_unchecked": 0, "nonrecord": 0, "n_json": 0, "mtime_fallback": 0,
             "unbound_sha": 0, "dirty_no_note": 0, "data_sha_checked": 0, "data_absent": 0}
    try:
        cut = _to_utc_ts(epoch)
    except Exception as exc:
        return [("G7_EPOCH_UNPARSEABLE", str(epoch), str(exc)[:60])], 0, 0, stats
    seen = set()
    for pat in patterns:
        for path in sorted(glob.glob(os.path.join(repo, pat), recursive=True)):
            if path in seen or not os.path.isfile(path):
                continue
            seen.add(path)
            stats["n_json"] += 1
            rel = os.path.relpath(path, repo)
            added = _git_first_add_ts(repo, rel)
            if added is None:
                added = os.path.getmtime(path)
                stats["mtime_fallback"] += 1
            if added < cut:
                exempt += 1
                continue
            if os.path.getsize(path) > max_mb * 1024 * 1024:
                stats["big_unchecked"] += 1
                continue
            try:
                obj = json.load(open(path, encoding="utf-8"))
            except Exception as exc:
                fails.append(("ARTIFACT_UNREADABLE", rel, str(exc)[:80]))
                continue
            if not isinstance(obj, dict):
                stats["nonrecord"] += 1
                continue
            checked += 1
            sha, script, commit = _fields(obj)
            top = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
            if isinstance(top, dict) and top.get("data_sha") and top.get("data_sha") == top.get("script_sha"):
                fails.append(("P3B_DATA_SHA_IS_CODE_SHA", rel,
                              "data_sha == script_sha: данные не опознать (подделка одного = другое)"))
            if not sha or not SHA_RE.match(sha):
                fails.append(("P1_SHA_MISSING", rel, f"script_sha={str(sha)[:16]!r}"))
                continue
            if not script:
                fails.append(("P1_SCRIPT_MISSING", rel, "нет поля script/script_path"))
                continue
            if os.path.isabs(script) or ".." in script.split(os.sep) or \
                    not script.startswith(ALLOWED_SCRIPT_PREFIX):
                fails.append(("P2_SCRIPT_OUTSIDE_REPO", rel,
                              f"script={script!r} — код вне репозитория неотличим от прогона вслепую"))
                continue
            if not commit or not COMMIT_RE.match(commit):
                fails.append(("P1_COMMIT_MISSING", rel, f"git_commit={str(commit)[:12]!r}"))
                continue
            if not _git_available(repo) or _git_commit_exists(repo, commit):
                pass
            else:
                fails.append(("P2_COMMIT_UNKNOWN", rel, f"git_commit={commit[:12]} нет в репозитории"))
                continue
            dirty = any(isinstance(src, dict) and src.get(k) is True
                        for src in (top, obj) for k in DIRTY_KEYS)
            if dirty and not (top.get("git_dirty_note") or top.get("git_dirty_diff")
                              or obj.get("git_dirty_note")):
                stats["dirty_no_note"] += 1
            ok, disk, blob = _reconstructible(repo, sha, script, [commit])
            if not ok:
                if disk is None and blob is None:
                    fails.append(("P2_SCRIPT_UNREACHABLE", rel, f"{script} нет на диске и в {commit[:8]}"))
                else:
                    fails.append(("P2_SHA_NOT_RECONSTRUCTIBLE", rel,
                                  "записан %s; диск %s; git %s" % (sha[:12], (disk or "—")[:12],
                                                                   (blob or "—")[:12])))
                continue
            for npath, nkey, nsha, nscript, ncommit, ndata in _walk_provenance(obj):
                if ndata and (nkey == "sha256" or nkey.endswith("_sha256")):
                    absp = os.path.join(repo, ndata)
                    if not os.path.isfile(absp):
                        stats["data_absent"] += 1
                        continue
                    stats["data_sha_checked"] += 1
                    if _sha256_file(absp) != nsha:
                        fails.append(("P4_DATA_SHA_MISMATCH", f"{rel}#{npath}",
                                      f"{ndata}: записан {nsha[:12]}, диск {_sha256_file(absp)[:12]}"))
                    continue
                if not nscript:
                    stats["unbound_sha"] += 1
                    print(f"P4_SHA_UNBOUND {rel}#{npath}  ({nsha[:12]} ни к какому скрипту не привязан)")
                    continue
                ok2, _, _ = _reconstructible(repo, nsha, nscript, [ncommit, commit])
                if not ok2:
                    fails.append(("P4_NESTED_SHA_NOT_RECONSTRUCTIBLE", f"{rel}#{npath}",
                                  f"{nscript}: записан {nsha[:12]}"))
    return fails, checked, exempt, stats


def check_trackio(repo, epoch=EPOCH, db_rel=".trackio/prism.db"):
    """-> (fails, runs_checked, note). Нет БД — note="absent" (это норма: БД gitignored и
    регенерируется из логов). Но ОШИБКА чтения — не тишина: m6 R3CODE, после `rename configs`
    гейт возвращал ([], 0) и RC=0, то есть ломаемая проверка.

    m7: скрипт ищем в `_Command` как токен, кончающийся на `.py` (прежнее `split()[1]` ломалось
    на `-u`/`-m`), и сверяем sha с диском ИЛИ с блобом записанного коммита (иначе правка скрипта
    навсегда красит прошлые прогоны, у P2 такая ветка уже была).
    """
    db = os.path.join(repo, db_rel)
    if not os.path.exists(db):
        return [], 0, "absent"
    try:
        cut = _to_utc_ts(epoch)
    except Exception:
        return [("G7_EPOCH_UNPARSEABLE", str(epoch), "epoch не читается")], 0, "epoch_bad"
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        rows = con.execute("select run_name, config, created_at from configs").fetchall()
        con.close()
    except sqlite3.Error as exc:
        return [("TK_DB_UNREADABLE", db_rel, str(exc)[:80])], 0, "error"
    by_run, fails, checked = {}, [], 0
    for run_name, cfg, created in rows:
        try:
            t = _to_utc_ts(created)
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
        toks = cmd.split()
        script = next((t2 for t2 in toks if t2.endswith(".py")), "")
        script = script.split("::")[-1] if script else ""
        commit = d.get("git_commit") or ""
        by_run.setdefault(run_name, set()).add(str(sha))
        if not sha or not SHA_RE.match(str(sha)):
            fails.append(("P3_TK_SHA_MISSING", run_name, f"script_sha={str(sha)[:12]!r}"))
            continue
        if not script:
            fails.append(("P3_TK_SCRIPT_UNKNOWN", run_name, f"_Command={cmd[:60]!r}"))
            continue
        abs_script = os.path.join(repo, script)
        disk = _sha256_file(abs_script) if os.path.isfile(abs_script) else None
        blob = _git_blob_sha(repo, commit, script) if commit else None
        if str(sha) not in (disk, blob):
            fails.append(("P3_TK_SHA_NOT_RECONSTRUCTIBLE", run_name,
                          "записан %s, диск %s, git %s" % (str(sha)[:12], (disk or "—")[:12],
                                                           (blob or "—")[:12])))
    for run_name, shas in sorted(by_run.items()):
        clean = {s for s in shas if s and s != "None"}
        if len(clean) > 1:
            fails.append(("P3_TK_DUP_SHA", run_name, "sha=" + ",".join(sorted(x[:12] for x in clean))))
    return fails, checked, "ok"


def _g7_allowlist(repo):
    """Записи G7 в общем `tools/gate_allowlist.txt`: код/путь + причина + links.

    Зачем: у M1-починки (возраст = дата первого коммита, а не mtime) есть обратная сторона —
    артефакты, созданные ДО гейта, но закоммиченные ПОЗЖЕ, перестают быть «старыми». Для
    задокументированных эпизодов (r5: утерянные ревизии; r6: прогон под грязным деревом)
    честный путь — именованная запись с причиной, которую видно в ревью, а не подкручивание
    epoch под конкретные файлы. Неиспользованная запись даёт ALLOWLIST_UNUSED (as in G2).
    """
    path = os.path.join(repo, "tools", "gate_allowlist.txt")
    if not os.path.isfile(path):
        return []
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gate_allowlist import load_entries
    return [e for e in load_entries(path) if e["gate"] == "G7"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    repo = argv[0] if argv else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    epoch = argv[1] if len(argv) > 1 else EPOCH
    t0 = time.time()
    afails, achecked, aexempt, st = check_artifacts(repo, epoch)
    tfails, tchecked, tknote = check_trackio(repo, epoch)
    try:
        allow = _g7_allowlist(repo)
    except SystemExit as exc:                       # битая строка allowlist — падение, не тишина
        print(f"G7_ALLOWLIST_MALFORMED {exc}")
        return 1
    used = set()

    def allowed(code, target):
        for e in allow:
            if e["path"] in (target, f"{code}:{target}"):
                used.add(e["path"])
                return True
        return False

    kept_a = []
    for code, rel, detail in afails:
        if allowed(code, rel):
            print(f"ALLOWED {code} {rel}  (allowlist)")
        else:
            kept_a.append((code, rel, detail))
    kept_t = []
    for code, run, detail in tfails:
        if allowed(code, f"trackio:{run}"):
            print(f"ALLOWED {code} trackio:{run}  (allowlist)")
        else:
            kept_t.append((code, run, detail))
    afails, tfails = kept_a, kept_t
    for e in allow:
        if e["path"] not in used:
            print(f"ALLOWLIST_UNUSED G7 {e['path']}  (строкa {e['lineno']}: {e['reason'][:60]})")
    unused = [e for e in allow if e["path"] not in used]
    for code, rel, detail in afails:
        print(f"{code} {rel}  ({detail})")
    for code, run_name, detail in tfails:
        print(f"{code} trackio:{run_name}  ({detail})")
    # F3-страховка: пустая проверка не должна выглядеть как «всё хорошо».
    if achecked == 0 and st["n_json"] > 0 and aexempt == 0 and not afails:
        afails.append(("G7_NOTHING_CHECKED", "results/**/*.json",
                       f"файлов {st['n_json']}, проверено 0 — вырезка/парсинг сломаны"))
        print(f"G7_NOTHING_CHECKED results/**/*.json  (файлов {st['n_json']}, проверено 0)")
    print(f"G7: checked={achecked} legacy_exempt={aexempt} trackio_checked={tchecked} tk={tknote} "
          f"artifact_failures={len(afails)} trackio_failures={len(tfails)} "
          f"| n_json={st['n_json']} mtime_fallback={st['mtime_fallback']} "
          f"big_unchecked={st['big_unchecked']} nonrecord={st['nonrecord']} "
          f"unbound_sha={st['unbound_sha']} dirty_no_note={st['dirty_no_note']} "
          f"data_sha_checked={st['data_sha_checked']} data_absent={st['data_absent']} "
          f"| epoch={epoch} tz={time.tzname[0]} git={'on' if _git_available(repo) else 'ABSENT'} "
          f"t={time.time() - t0:.1f}s")
    return 1 if (afails or tfails or unused) else 0


if __name__ == "__main__":
    raise SystemExit(main())

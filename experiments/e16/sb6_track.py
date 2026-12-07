#!/usr/bin/env python3
"""Обвязка провенанса + trackio для этапов SB6 (один модуль, не пять копий).

Почему отдельный модуль (замер 2026.12.07, G7 `tools/gate_provenance.py`):
в r5 поле `meta.script_sha` было, но не принадлежало ни одной ревизии в git, а под одним
trackio-именем лежали два разных sha — числа остались без хозяйки. Класс `Trackio` к тому же
скопирован в пяти скриптах линии (`e16s_sb1/sb2_extract/sb2_sweep/replay/r25`), и расходятся
копии молча. Здесь — одна реализация и САМОПРОВЕРКА: ни один артефакт не считается записанным,
пока его sha не окажется восстановимым (диск или блоб на записанном коммите).

Правила, которые модуль исполняет вместо меня:
  * `provenance()` берёт sha того скрипта, который исполняется, и HEAD на момент запуска;
  * `write_artifact()` пишет через `artifact_io.dump_json_atomic` (allow_nan=False, атомарно)
    и тут же проверяет P1/P2 гейта G7 — несоответствие = исключение, а не тихий файл;
  * `Trackio` — step = wall-секунды, stage-точки, `started_at`/`finished_at`, при крахе
    в atexit пишется `status=crash` (иначе ран неотличим от живого).
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHA_RE_OK = 64


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def git_head(repo: str = REPO) -> str:
    p = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("git rev-parse HEAD: %s" % p.stderr.strip()[:120])
    return p.stdout.strip()


def git_blob_sha(commit: str, relpath: str, repo: str = REPO):
    p = subprocess.run(["git", "-C", repo, "cat-file", "blob", f"{commit}:{relpath}"],
                       capture_output=True)
    return None if p.returncode != 0 else hashlib.sha256(p.stdout).hexdigest()


def rel(path: str) -> str:
    return os.path.relpath(os.path.abspath(path), REPO)


def provenance(script_path: str) -> dict:
    """Отпечаток ИСПОЛНЯЕМОГО кода. sha считается по факту запуска, а не «на глазок».

    `git_commit_dirty`: если в скрипте есть незакоммиченные правки, это видно сразу — иначе
    «прогон под не-HEAD» маскируется под воспроизводимый (именно так r5 и получилsha, которого
    нет в истории). Прогон под грязным кодом разрешён, но статус обязан это нести.
    """
    rel_script = rel(script_path)
    head = git_head()
    p = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--", rel_script],
                       capture_output=True, text=True)
    return {
        "script": rel_script,
        "script_sha": sha256_file(script_path),
        "git_commit": head,
        "git_dirty_at_launch": bool(p.stdout.strip()),
        "launched_at": datetime.now().isoformat(),
    }


def check_reconstructible(meta: dict) -> None:
    """P1/P2 гейта G7 — локально, до того как артефакт уедет в доки."""
    sha, script, commit = meta.get("script_sha"), meta.get("script"), meta.get("git_commit")
    if not (isinstance(sha, str) and len(sha) == SHA_RE_OK):
        raise RuntimeError("G7/P1: script_sha отсутствует или не 64 hex: %r" % (str(sha)[:16],))
    if not script:
        raise RuntimeError("G7/P1: нет поля script — восстанавливать не от чего")
    if not commit:
        raise RuntimeError("G7/P1: нет git_commit")
    abs_script = os.path.join(REPO, script)
    disk = sha256_file(abs_script) if os.path.isfile(abs_script) else None
    if sha not in (disk, git_blob_sha(commit, script)):
        raise RuntimeError("G7/P2: script_sha %s не совпадает ни с диском (%s), ни с блобом %s (%s)"
                           % (sha[:12], (disk or "—")[:12], commit[:8],
                              (git_blob_sha(commit, script) or "—")[:12]))


def write_artifact(obj: dict, path: str, meta: dict | None = None) -> str:
    """Артефакт = dump_json_atomic + проверенный провенанс. Возвращает путь относительно репо.

    Дефект R3CODE/F2: раньше проверялся аргумент `meta`, а писалось `{**meta, **obj["meta"]}` —
    приоритет был у sha, пришедшего внутри объекта. Скрипт, скопировавший `meta` из старого
    артефакта (r5 делал ровно это), тихо писал чужой отпечаток при зелёном гейте. Теперь:
    (1) главенствует проверенный `meta`; (2) проверяется СОБРАННЫЙ словарь; (3) после записи
    файл перечитывается и проверка прогоняется ещё раз по факту с диска.
    """
    sys.path.insert(0, os.path.join(REPO, "tools"))
    from artifact_io import dump_json_atomic
    abs_path = path if os.path.isabs(path) else os.path.join(REPO, path)
    if meta is not None:
        merged = dict((obj.get("meta") or {}) if isinstance(obj.get("meta"), dict) else {})
        stolen = {k: v for k, v in merged.items()
                  if k in ("script_sha", "script", "git_commit") and meta.get(k) != v}
        merged.update(meta)                       # проверенный провенанс главенствует
        check_reconstructible(merged)
        if stolen:
            print("[write_artifact] поля провенанса из obj.meta перезаписаны проверенными: %s"
                  % ",".join(sorted(stolen)), flush=True)
        obj = dict(obj)
        obj["meta"] = merged
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    dump_json_atomic(obj, abs_path)
    if meta is not None:
        with open(abs_path, encoding="utf-8") as fh:
            back = json.load(fh)
        check_reconstructible(back.get("meta") or {})
        for k in ("script_sha", "script", "git_commit"):
            if (back.get("meta") or {}).get(k) != meta.get(k):
                raise RuntimeError("G7/P5: после записи %s=%r, а просили %r" %
                                   (k, (back.get("meta") or {}).get(k), meta.get(k)))
    return rel(abs_path)


class Trackio:
    """trackio по AGENTS: step = wall-секунды, stage-точки, crash-финиш в atexit."""

    def __init__(self, name: str, cfg: dict, on: bool = True, group: str = "E16s"):
        self.on = on
        self.tr = None
        self.t0 = time.time()
        self.done = False
        if not on:
            return
        try:
            import trackio
            os.environ.setdefault("TRACKIO_DIR", os.path.join(REPO, ".trackio"))
            self.tr = trackio.init(project="prism", name=name, group=group, config=cfg)
            self.tr.log({"t": 0.0, "started_at": cfg.get("started_at")
                         or datetime.now().isoformat()}, step=0.0)
        except Exception as e:
            print("trackio: недоступен (%s) — прогон без тайм-меток" % e, flush=True)
            self.on = False
            return
        atexit.register(self._on_exit)

    def t(self) -> float:
        return time.time() - self.t0

    def _log(self, d: dict) -> None:
        if not self.on:
            return
        try:
            self.tr.log(d, step=round(self.t(), 1))
        except Exception as e:
            print("trackio.log: %s" % e, flush=True)

    def stage(self, name: str, **extra) -> None:
        print("[trackio] stage %s @ %.0fs" % (name, self.t()), flush=True)
        self._log(dict({"stage": name, "stage_s": round(self.t(), 1)}, **extra))

    def point(self, d: dict) -> None:
        self._log(d)

    def finish(self, extra: dict | None = None, status: str = "ok") -> None:
        if self.done:
            return
        if self.on:
            d = {"finished_at": datetime.now().isoformat(), "status": status,
                 "t": round(self.t(), 1), "duration": round(self.t(), 1)}
            if extra:
                d.update(extra)
            self._log(d)
            try:
                self.tr.finish()
            except Exception as e:
                print("trackio.finish: %s" % e, flush=True)
        self.done = True

    def _on_exit(self) -> None:
        if self.done:
            return
        self.done = True
        if not self.on:
            return
        try:
            self.tr.log({"finished_at": datetime.now().isoformat(), "status": "crash",
                         "t": round(self.t(), 1)}, step=round(self.t(), 1))
            self.tr.finish()
        except Exception:
            pass

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Обёртка прогона: трекинг в trackio + JSON-лог, эксперимент запускается как дочерний процесс.

Зачем: trackio в `.venv` сломан (`ImportError: httpx` из huggingface_hub 1.28), поэтому обёртку
гоняем системным `python3` (там trackio 0.45.1 + hf 1.33 работают), а эксперимент — `.venv/bin/python`.

Правило 7.2 AGENTS.md: прогон без trackio = прогон без тайм-меток. Здесь гарантируется:
  t=0    — config: started_at, revision, script_sha, git_commit, seed, device, model, log, cmd
  t=T    — finished_at, status (ok|crash|interrupted), duration, rc, md5 лога
Если trackio импортировать не удалось — обёртка НЕ падает (эксперимент важнее), печатает
`TRACKIO_UNAVAILABLE` и всё равно пишет JSON-строку провенанса, чтобы прогон можно было
замигрировать позже (`experiments/trackio_migration.py` читает логи).

Запуск (только через ./run_one.sh, AGENTS.md):
  ./run_one.sh e80_r1 "python3 experiments/trackio_run.py exp80_ring_r1 --rev r1 \\
      --seed 80 --device cpu --model none -- .venv/bin/python experiments/e71_80/exp80_ring.py"
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_of(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def md5_of(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_name")
    ap.add_argument("--rev", default="r1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="none")
    ap.add_argument("--log", default=None, help="путь лога (по умолчанию /tmp/<run_name>.log)")
    a, rest = ap.parse_known_args()
    # ВАЖНО: не REMAINDER — argparse съедает опции после первого позиционного в REMAINDER
    # (проверено: ['name','--rev','r1','--','x.py'] -> cmd=['--rev','r1','--','x.py'])
    cmd = [c for c in rest if c != "--"]
    if not cmd:
        print("нужна команда после --", file=sys.stderr)
        return 2
    script = next((c for c in cmd if c.endswith(".py") and Path(c).exists()), None)
    log = a.log or f"/tmp/{a.run_name}.log"

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    config = dict(started_at=started, revision=a.rev, seed=a.seed, device=a.device,
                  model=a.model, log=log, cmd=" ".join(cmd),
                  script_sha=sha256_of(ROOT / script) if script else None,
                  git_commit=git_commit())

    tk = None
    try:
        import trackio
        tk = trackio
        tk.init(project="prism", name=a.run_name, config=config)  # БД берётся из TRACKIO_DIR (run_one.sh экспортирует)
        tk.log({"stage": "start", "stage_s": 0.0}, step=0)
    except Exception as e:  # noqa: BLE001 — трекинг не должен убивать эксперимент
        print(f"TRACKIO_UNAVAILABLE: {type(e).__name__}: {e}", flush=True)
        tk = None

    t0 = time.time()
    status = "crash"
    rc = -1
    prov = dict(run_name=a.run_name, **config)
    try:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        p.wait()
        rc = p.returncode
        status = "ok" if rc == 0 else "crash"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        dur = round(time.time() - t0, 1)
        prov.update(finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    status=status, rc=rc, duration=dur, log_md5=md5_of(log))
        if tk is not None:
            try:
                tk.log(dict(prov, stage="finish", stage_s=dur), step=int(dur))
                tk.finish()
            except Exception as e:  # noqa: BLE001
                print(f"TRACKIO_FINISH_FAILED: {type(e).__name__}: {e}", flush=True)
        print("RUN_PROVENANCE " + json.dumps(prov, ensure_ascii=False), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())

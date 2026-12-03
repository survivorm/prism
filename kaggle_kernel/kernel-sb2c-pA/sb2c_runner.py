"""E16S SB2c c1 — runner для ядра Kaggle: одна стадия (машина `e16s_sb2c` по всей сетке N<=512).

Диск-онли (форвардов нет): вход — неизменный стор 1.5 ГБ из приватного датасета
`prism-e16s-sb2b-r3-inputs`, код машины + эталон r3 (`sb2b_relation_r3.json` для гейта
воспроизведения G-rep) — из code-датасета `prism-e16s-sb2c-c1-code`, `config.json` (V=248320) —
из публичного датасета весов (веса не читаются).

Зонда отдельной стадией нет: проверка воспроизведения идёт на первой точке (N=16), и при провале
G-rep ядро останавливается до N=32 (ТЗ `docs/TZ_E16S_SB2C.md` §6). Артефакт и лог кладутся в
`/kaggle/working/` и забираются `kaggle kernels output`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

KIN = Path("/kaggle/input")
OUT = Path("/kaggle/working/results/E16s")
LOGS = Path("/kaggle/working/logs")
THREADS = int(os.environ.get("PRISM_KERNEL_THREADS", "4"))
PART = "16,32,64"                    # заполняется в копии раннера для части сетки: "256", "512", "16,32,64"
MAX_N = 64                     # потолок сетки, если PART не задан


def ls(p: Path) -> list[str]:
    """listdir вместо isdir/exists: на FUSE-монтировании Kaggle они лгут (docs/kaggle.md, п.13)."""
    try:
        return sorted(os.listdir(p))
    except OSError:
        return []


def find_input(*keys: str, root: Path = KIN, depth: int = 3) -> Path | None:
    for name in ls(root):
        p = root / name
        if all(k in name.lower() for k in keys):
            return p
        if depth > 1:
            found = find_input(*keys, root=p, depth=depth - 1)
            if found is not None:
                return found
    return None


def child(parent: Path, name: str) -> Path | None:
    if name in ls(parent):
        return parent / name
    for sub_ in ls(parent):
        if name in ls(parent / sub_):
            return parent / sub_ / name
    return None


def run(cmd: list[str], log: Path, env: dict) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log.open("w", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env).wait()
    print(f"[{log.name}] rc={rc} t={time.time() - t0:.0f}s", flush=True)
    print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]), flush=True)
    return rc


def model_dir(ds: Path) -> Path:
    pub = find_input("qwen35", "08b") or find_input("qwen", "0.8b") or find_input("qwen3.5")
    for cand in ([pub] if pub else []) + [child(ds, "model")]:
        if cand and "config.json" in ls(cand):
            return cand
    raise AssertionError(f"нет config.json ни в публичном датасете ({pub}), ни в {ds}/model")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = find_input("prism", "e16s", "sb2b", "input")
    assert ds is not None, f"нет датасета prism-e16s-sb2b-r3-inputs в {ls(KIN)}"
    code = find_input("prism", "e16s", "sb2c", "code") or ds
    assert "e16s_sb2c_relation.py" in ls(code), f"в {code} нет кода машины: {ls(code)}"
    assert "sb2b_relation_r3.json" in ls(code), f"в {code} нет эталона r3 для G-rep: {ls(code)}"
    store, mani = ds / "sb2_store_b4.pt", ds / "sb2_store_b4_manifest.json"
    assert "sb2_store_b4.pt" in ls(ds), f"нет стора в {ds}: {ls(ds)}"
    ref = code / "sb2b_relation_r3.json"
    anchor = code if "sb2_sweep_smoke.json" in ls(code) else ds
    # STOP-5 (ТЗ §7.5): полная сетка не запускается без артефакта зонда — он обязан быть передан
    assert "sb2_probe_relation.json" in ls(code), f"в {code} нет артефакта зонда: {ls(code)}"
    probe = code / "sb2_probe_relation.json"

    model = model_dir(ds)
    cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
    V = int(cfg["text_config"]["vocab_size"]) if "text_config" in cfg else int(cfg["vocab_size"])
    print(f"store={store} ({store.stat().st_size / 2**30:.2f} GiB) model_config={model} V={V} "
          f"threads={THREADS} cpu={os.cpu_count()} ref={ref}", flush=True)

    env = dict(os.environ, PRISM_E16S_MODEL_DIR=str(model), PYTHONUNBUFFERED="1")
    # Сетка гоняется ЧАСТЯМИ: ядро Kaggle живёт <=12 ч, а полная сетка при 20 проходах = 18.6 ч
    # (замер смоука: 939 поз. x 12 проходов = 1225 с => 0.109 с/поз-проход). PART задаётся в этой
    # копии раннера (см. TZ §9.2); склейка частей - `--merge` локально, disk-only.
    tag = PART.replace(",", "-") if PART else f"max{MAX_N}"
    art = OUT / f"sb2c_relation_c1_part_{tag}.json"
    args = [sys.executable, str(code / "e16s_sb2c_relation.py"),
            "--store", str(store), "--manifest", str(mani),
            "--ref-r3", str(ref), "--smoke", str(anchor / "sb2_sweep_smoke.json"),
            "--probe", str(probe), "--threads", str(THREADS), "--out", str(art), "--resume"]
    # --resume всегда: машина пишет артефакт после КАЖДОЙ точки, поэтому перезапуск ядра
    # продолжает с последней завершённой точки, а не с нуля (проверено e2e: /tmp/e2e_resume.py)
    if PART:
        args += ["--grid", PART]
    else:
        args += ["--max-n", str(MAX_N)]
    print(f"grid_part={PART or '(вся <=%d)' % MAX_N} out={art.name}", flush=True)
    rc = run(args, LOGS / "machine.log", env)
    if not art.exists():
        print(f"MACHINE_FAILED rc={rc} — артефакта нет", flush=True)
        return 1
    a = json.loads(art.read_text(encoding="utf-8"))
    labels = {k: v.get("label") for k, v in (a.get("labels") or {}).items()}
    gates = {k: (v or {}).get("ok") for k, v in (a.get("gates") or {}).items()}
    print(f"machine: rc={rc} status={a.get('status')} gates={json.dumps(gates)} "
          f"labels={json.dumps(labels, ensure_ascii=False)}", flush=True)
    print(f"artifact={art} sha256={hashlib.sha256(art.read_bytes()).hexdigest()}", flush=True)
    # лог машины кладём в /kaggle/working, чтобы он попал в вывод ядра рядом с артефактом
    src = LOGS / "machine.log"
    if src.exists():
        (Path("/kaggle/working") /
         f"e16s_sb2c_relation_c1_part_{PART.replace(',', '-') or 'max%d' % MAX_N}.log").write_text(
            src.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

"""E16S SB2b r3 — runner для ядра Kaggle: зонд (N=16) -> полная сетка (N<=512).

Диск-онли (форвардов нет): вход — стор 1.5 ГБ и артефакты-якоря из приватного датасета
`prism-e16s-sb2b-r3-inputs`; модель — только `config.json` (V=248320) из ПУБЛИЧНОГО датасета
`qwen35-08b-weights` (веса не нужны и не читаются).

Порядок и STOP — по ТЗ `docs/TZ_E16S_SB2B.md` (r3) §5/§7: зонд первым (иначе STOP-5), полная
сетка только при его успехе. Артефакты кладутся в `/kaggle/working/results/E16s/` и забираются
`kaggle kernels output`.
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


def ls(p: Path) -> list[str]:
    """listdir вместо isdir/exists: на FUSE-монтировании Kaggle они лгут (docs/kaggle.md, п.13)."""
    try:
        return sorted(os.listdir(p))
    except OSError:
        return []


def find_input(*keys: str, root: Path = KIN, depth: int = 3) -> Path | None:
    """Датасет в /kaggle/input: встречаются оба вида — /kaggle/input/<slug> и
    /kaggle/input/datasets/<owner>/<slug> (проверено на первом пуше: в корне был только `datasets`)."""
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
    """Файл/папка по имени, на один уровень глубже (Kaggle иногда вкладывает slug)."""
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
    """V берётся из config.json: сначала публичный датасет весов, потом копия в своём датасете."""
    pub = find_input("qwen35", "08b") or find_input("qwen", "0.8b") or find_input("qwen3.5")
    for cand in ([pub] if pub else []) + [child(ds, "model")]:
        if cand and "config.json" in ls(cand):
            return cand
    raise AssertionError(f"нет config.json ни в публичном датасете ({pub}), ни в {ds}/model")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    # стор 1.5 ГБ — отдельный неизменный датасет; код/якоря — маленький версионируемый (чтобы
    # правка кода не тянула повторную заливку 1.5 ГБ). Оба плоские (Kaggle CLI пропускает папки).
    ds = find_input("prism", "e16s", "sb2b", "input")
    assert ds is not None, f"нет датасета prism-e16s-sb2b-r3-inputs в {ls(KIN)}"
    code = find_input("prism", "e16s", "sb2b", "code") or ds
    refs = code
    assert "e16s_sb2b_relation.py" in ls(code), f"в {code} нет кода машины: {ls(code)}"
    store, mani = ds / "sb2_store_b4.pt", ds / "sb2_store_b4_manifest.json"
    assert "sb2_store_b4.pt" in ls(ds), f"нет стора в {ds}: {ls(ds)}"

    model = model_dir(ds)
    cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
    V = int(cfg["text_config"]["vocab_size"]) if "text_config" in cfg else int(cfg["vocab_size"])
    print(f"store={store} ({store.stat().st_size / 2**30:.2f} GiB) model_config={model} V={V} "
          f"threads={THREADS} cpu={os.cpu_count()}", flush=True)

    env = dict(os.environ, PRISM_E16S_MODEL_DIR=str(model), PYTHONUNBUFFERED="1")
    probe_out = OUT / "sb2_probe_relation.json"
    rc = run([sys.executable, str(code / "e16s_sb2_probe_relation.py"),
              "--grid", "16", "--store", str(store), "--manifest", str(mani),
              "--smoke", str(refs / "sb2_sweep_smoke.json"), "--threads", str(THREADS),
              "--out", str(probe_out)], LOGS / "probe.log", env)
    if rc != 0 or not probe_out.exists():
        print(f"PROBE_FAILED rc={rc} artifact={probe_out.exists()} — полная сетка НЕ запускается (§7.5)",
              flush=True)
        return 1
    pr = json.loads(probe_out.read_text(encoding="utf-8"))
    gates_ok = {k: (v or {}).get("ok") for k, v in (pr.get("gates") or {}).items()}
    print(f"probe: status={pr.get('status')} gates={json.dumps(gates_ok)}", flush=True)
    if pr.get("status") != "ok":
        print(f"PROBE_NOT_OK stop_reasons={pr.get('stop_reasons')} — полная сетка НЕ запускается (§7.5)",
              flush=True)
        return 1

    art = OUT / "sb2b_relation_r3.json"
    rc = run([sys.executable, str(code / "e16s_sb2b_relation.py"),
              "--store", str(store), "--manifest", str(mani),
              "--smoke", str(refs / "sb2_sweep_smoke.json"), "--probe", str(probe_out),
              "--threads", str(THREADS), "--out", str(art)], LOGS / "machine.log", env)
    if not art.exists():
        print(f"MACHINE_FAILED rc={rc} — артефакта нет", flush=True)
        return 1
    a = json.loads(art.read_text(encoding="utf-8"))
    labels = {k: v.get("label") for k, v in (a.get("labels") or {}).items()}
    print(f"machine: rc={rc} status={a.get('status')} labels={json.dumps(labels, ensure_ascii=False)}",
          flush=True)
    print(f"artifact={art} sha256={hashlib.sha256(art.read_bytes()).hexdigest()}", flush=True)
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

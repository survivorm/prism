#!/usr/bin/env python3
"""sb5_kaggle_build.py — собрать Kaggle-ядро для SB5 analyze (полный корпус) с resume.

Механика (см. docs/kaggle.md, образец tools/kaggle_s11_r2c_full.sh):
  cell 1 — base64 исходников машины + base64(gzip) чекпоинта (если есть) → /kaggle/working,
           env (SB5_EXPORT/SB5_CKPT/SB5_DEV/OMP_NUM_THREADS), затем subprocess analyze;
  cell 2 — маркёры: печатает SB5B64_CKPT_BEGIN/<b64>/END и SB5B64_ART_BEGIN/<b64>/END в конце,
           чтобы обёртка могла забрать чекпоинт и артефакт из kernel logs (output-pull не нужен).
Ядро НЕ интерпретирует числа. Ядерный скоуп (сколько доков за сессию) считает обёртка из
t/док чекпоинта и передаёт через env SB5_DOCS.

Использование: python3 experiments/e16/sb5_kaggle_build.py --dir /tmp/ksb5 [--docs 60] [--ckpt PATH]
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = [  # плоский sys.path в ядре: все модули кладём в один каталог
    "experiments/e16/e16s_sb5.py", "experiments/e16/e16s_sb2_sweep.py",
    "experiments/e16/e16s_sb2_extract.py", "experiments/e16/e16s_sb3a_layers.py",
    "tools/prism_map.py", "tools/artifact_io.py",
]
MARK_CKPT = "SB5B64_CKPT"
MARK_ART = "SB5B64_ART"
MARK_DONE = "SB5_KAGGLE_SESSION_DONE"


def sha16(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/tmp/ksb5")
    ap.add_argument("--docs", type=int, default=60, help="доков за сессию (чанк resume)")
    ap.add_argument("--pos-cap", type=int, default=10 ** 9)
    ap.add_argument("--ckpt", default="", help="локальный чекпоинт для resume (пусто = с нуля)")
    ap.add_argument("--slug", default="prism-e16s-sb5-restore")
    ap.add_argument("--dataset", default="prism-e16s-sb5", help="Kaggle-dataset с экспортом (MANIFEST.json в корне)")
    ap.add_argument("--threads", type=int, default=2, help="OMP на Kaggle (2 vCPU)")
    ap.add_argument("--session-budget", type=float, default=27000.0, help="потолок стадии, с")
    a = ap.parse_args()

    kdir = Path(a.dir)
    kdir.mkdir(parents=True, exist_ok=True)
    srcs = {}
    for rel in SRC:
        p = ROOT / rel
        if not p.is_file():
            print(f"FAIL нет исходника {rel}")
            return 1
        srcs[p.name] = base64.b64encode(p.read_bytes()).decode()
    ck_b64 = ""
    if a.ckpt:
        raw = Path(a.ckpt).read_bytes()
        ck_b64 = base64.b64encode(gzip.compress(raw, 6)).decode()
        print(f"чекпоинт {len(raw)/1e6:.1f}МБ → b64 {len(ck_b64)/1e6:.1f}МБ sha={sha16(raw)}")
    src_b64 = base64.b64encode(gzip.compress(json.dumps(srcs).encode(), 9)).decode()

    cell1 = (
        "import base64, gzip, json, os, sys\n"
        "W='/kaggle/working'; os.makedirs(W+'/e16', exist_ok=True)\n"
        f"src=json.loads(gzip.decompress(base64.b64decode('{src_b64}')))\n"
        "for n,b in src.items(): open(W+'/e16/'+n,'wb').write(base64.b64decode(b))\n"
        f"ck='{ck_b64}'\n"
        "if ck: open(W+'/ckpt.json','wb').write(gzip.decompress(base64.b64decode(ck)))\n"
        f"os.environ['SB5_EXPORT']=[p for p in __import__('glob').glob('/kaggle/input/*/MANIFEST.json')][0].rsplit('/',1)[0]\n"
        "os.environ['SB5_CKPT']=W\n"
        "os.environ['SB5_DEV']='cpu'\n"
        f"os.environ['OMP_NUM_THREADS']='{a.threads}'\n"
        f"os.environ['SB5_SCRIPT_SHA']='{hashlib.sha256((ROOT / 'experiments/e16/e16s_sb5.py').read_bytes()).hexdigest()}'\n"
        f"os.environ['SB5_DOCS']='{a.docs}'\n"
        f"os.environ['SB5_POS_CAP']='{a.pos_cap}'\n"
        f"os.environ['SB5_SESSION_BUDGET']='{a.session_budget}'\n"
        "print('SB5_KERNEL_HELPERS_OK files=',len(src),'ckpt=',bool(ck),'export=',os.environ['SB5_EXPORT'])\n"
    )
    # cell 2 — тонкий ДРАЙВЕР: машина выполняется как файл из cell 1 (иначе script_sha/провенанс
    # считались бы от .ipynb, а не от исходника). Ничего не интерпретирует.
    driver = f'''import base64 as _b64, glob as _g, os as _o, subprocess as _sp, sys as _s, time as _t
t0 = _t.time()
W = "/kaggle/working"
rc = _sp.call([_s.executable, W + "/e16/e16s_sb5.py", "--analyze",
               "--n-docs", _o.environ["SB5_DOCS"], "--n-eval-pos-cap", _o.environ["SB5_POS_CAP"]], cwd=W + "/e16")
print("SB5_SESSION_RC=" + str(rc) + " t=" + format(_t.time() - t0, ".0f") + "s")
ck = sorted(_g.glob(W + "/sb5_ckpt_*.json"))
if ck:
    print("{MARK_CKPT}_BEGIN " + ck[-1] + " " + _b64.b64encode(open(ck[-1], "rb").read()).decode() + " {MARK_CKPT}_END")
art = sorted(_g.glob(W + "/sb5_restore_*.json"))
if art:
    print("{MARK_ART}_BEGIN " + art[-1] + " " + _b64.b64encode(open(art[-1], "rb").read()).decode() + "{MARK_ART}_END")
print("{MARK_DONE}")
'''
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None,
                     "source": cell1.splitlines(keepends=True)},
                    {"cell_type": "code", "metadata": {}, "execution_count": None,
                     "source": driver.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"}, "accelerator": "none"},
          "nbformat": 4, "nbformat_minor": 5}
    (kdir / "kernel.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    machine = (ROOT / "experiments/e16/e16s_sb5.py").read_bytes()
    meta = {"id": f"voroninmichael/{a.slug}", "title": "Prism: E16s SB5 restore full (CPU resume)",
            "code_file": "kernel.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_internet": False,
            "dataset_sources": [f"voroninmichael/{a.dataset}"] if a.dataset else [],
            "kernel_sources": [], "competition_sources": [], "model_sources": []}
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    cjk = sum(1 for ln in machine.decode("utf-8").splitlines() if any(0x3000 <= ord(c) <= 0x9fff for c in ln))
    print(f"собрано: {kdir}/kernel.ipynb cell1={len(cell1)}B driver={len(driver)}B "
          f"machine_sha={sha16(machine)} src={len(srcs)} cjk_lines={cjk} docs={a.docs}")
    if cjk:
        print("FAIL CJK в исходниках")
        return 1
    print("SB5_BUILD_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

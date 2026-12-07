#!/usr/bin/env python3
"""sb5_kaggle_build_r5.py — собрать Kaggle-T4 ядро для SB5 r5 (TZ §8c: full-GPU, стадии S0–S5).

Отличие от sb5_kaggle_build.py (r4-CPU, остаётся откат-путём):
- enable_gpu=true (T4), nb-metadata accelerator=gpu;
- cell0 — преамбула: публикация MemTotal/MemAvailable + torch-baseline + жёсткий гейт 6 GB
  (TZ §8c.4; в-скриптовом гейт в _load_causal — двойная страховка);
- driver — стадии S0–S5 (self_check → preflight GPU → parity8 CPU → parity8 GPU → G-parity →
  full 512 GPU), stop-on-first-failure, маркер SB5_R5_<STAGE>_RC= на каждую;
- харвест: чекпоинты (mtime>t0) + ВСЕ sb5-артефакты (главный из results/E16s — r4-драйвер их
  не видел: glob W/sb5_restore_*.json не ловит W/results/E16s/), parity-артефакты с суффиксами.

Использование: python3 experiments/e16/sb5_kaggle_build_r5.py --dir /tmp/ksb5r5
"""
from __future__ import annotations

import argparse
import base64
import gzip
import os
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = [  # плоский sys.path в ядре: все модули кладём в один каталог
    "experiments/e16/e16s_sb5.py", "experiments/e16/e16s_sb2_sweep.py",
    "experiments/e16/e16s_sb2_extract.py", "experiments/e16/e16s_sb3a_layers.py", "experiments/e16/e16s_sb2c_relation.py",
    "experiments/e16/sb5_parity_check.py",
    "tools/prism_map.py", "tools/artifact_io.py",
]
MARK_CKPT = "SB5B64_CKPT"
MARK_ART = "SB5B64_ART"
MARK_DONE = "SB5_KAGGLE_SESSION_DONE"


def sha16(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/tmp/ksb5r5")
    ap.add_argument("--docs", type=int, default=512, help="доков полного прогона (S5)")
    ap.add_argument("--session", default="s1", help="id сессии (имя дельта-чекпоинта S5)")
    ap.add_argument("--slug", default="prism-e16s-sb5-restore")
    ap.add_argument("--export-dir", default="/data/e16s_sb5_kaggle2",
                    help="локальный каталог экспорта для пред-push гейта (--check-export)")
    ap.add_argument("--no-flat-check", action="store_true",
                    help="не собирать локально flat-окружение (только для отладки самого билдера)")
    ap.add_argument("--dataset", default="prism-e16s-sb5", help="Kaggle-dataset с экспортом (MANIFEST.json в корне)")
    ap.add_argument("--ckpt-dataset", default="prism-e16s-sb5-ckpt",
                    help="датасет с накопленными sb5_ckpt_*.json (монтируется в ядро)")
    ap.add_argument("--threads", type=int, default=2, help="OMP на Kaggle (2 vCPU, CPU-стадии)")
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
    # ГЕЙТ ПЕРЕД УДАЛЁННЫМ прогоном: flat-окружение ядра собирается и импортируется ЛОКАЛЬНО
    # (прецедент: два удалённых прогона сгорели на ModuleNotFoundError, который виден локально за секунды).
    import subprocess
    if not a.no_flat_check:
        import shutil
        import tempfile
        td = Path(tempfile.mkdtemp(prefix="sb5flat_"))
        try:
            for n, b in srcs.items():
                (td / n).write_bytes(base64.b64decode(b))
            env = dict(os.environ, SB5_OUT=str(td / "out/E16s"), SB5_CKPT=str(td / "out"),
                       SB5_DEV="cpu")
            r = subprocess.run([sys.executable, "-c",
                                "import e16s_sb5; import sb5_parity_check; print('FLAT_OK', e16s_sb5.REV)"],
                               cwd=td, capture_output=True, text=True, timeout=300, env=env)
            out = (r.stdout + r.stderr).strip().splitlines()
            if r.returncode != 0:
                print("FAIL flat-import ядра не собирается:", *(out[-6:]), sep="\n  ")
                return 1
            print("flat-import OK:", out[-1] if out else "")
        finally:
            shutil.rmtree(td, ignore_errors=True)
        # Тот же принцип для ДАННЫХ: Kaggle-путь загрузки стора исполняется локально
        # (с побитовой сверкой со срезом оригинала) до того, как что-либо улетит на ядро.
        if a.export_dir:
            if not Path(a.export_dir, "MANIFEST.json").is_file():
                print(f"FAIL нет экспорта {a.export_dir}/MANIFEST.json")
                return 1
            r2 = subprocess.run([sys.executable, "experiments/e16/e16s_sb5.py", "--check-export"],
                                cwd=str(ROOT), capture_output=True, text=True, timeout=1800,
                                env=dict(os.environ, SB5_EXPORT=a.export_dir, OMP_NUM_THREADS="4"))
            tail2 = (r2.stdout + r2.stderr).strip().splitlines()
            if r2.returncode != 0 or "CHECK_EXPORT_OK" not in r2.stdout:
                print("FAIL export-путь не проходит локально:", *tail2[-5:], sep="\n  ")
                return 1
            print("export-check OK:", tail2[-1])
    src_b64 = base64.b64encode(gzip.compress(json.dumps(srcs).encode(), 9)).decode()

    # cell0 — преамбула (TZ §8c.4, R5.1): публикация RAM + torch-baseline ПЕРЕД чем-либо +
    # жёсткий гейт 6 GB (fail-closed: ячейка падает ⇒ ядро ERROR ⇒ обёртка видит).
    cell0 = (
        "import os, resource, sys\n"
        "_mi = {}\n"
        "for _ln in open('/proc/meminfo'):\n"
        "    if _ln.split(':')[0] in ('MemTotal', 'MemAvailable'):\n"
        "        _mi[_ln.split(':')[0]] = int(_ln.split()[1])\n"
        "print('SB5_R5_MEMINFO ' + str(_mi) + ' kB', flush=True)\n"
        "_base_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024\n"
        "print('SB5_R5_BASELINE_RSS_MB=%.1f' % _base_rss, flush=True)\n"
        "if _mi.get('MemAvailable', 0) < 6 * 1024 * 1024:\n"
        "    print('SB5_R5_MEM_GATE_FAIL MemAvailable=%d kB < 6291456 kB (6 GB) — STOP (TZ §8c.4)' % _mi.get('MemAvailable', 0), flush=True)\n"
        "    sys.exit(1)\n"
        "import torch as _tc\n"
        "_ok = _tc.cuda.is_available()\n"
        "print('SB5_R5_TORCH ' + _tc.__version__ + ' cuda=' + str(_ok) +\n"
        "      ' gpu=' + (_tc.cuda.get_device_name(0) if _ok else 'none') +\n"
        "      ' vram_GB=%.2f' % ((_tc.cuda.get_device_properties(0).total_memory / 1e9) if _ok else 0.0), flush=True)\n"
        "if not _ok:\n"
        "    print('SB5_R5_CUDA_GATE_FAIL: cuda недоступен — STOP (ядро должно быть T4)', flush=True)\n"
        "    sys.exit(1)\n"
        "print('SB5_R5_PREAMBLE_OK', flush=True)\n"
    )
    cell1 = (
        "import base64, gzip, json, os, sys\n"
        "W='/kaggle/working'; os.makedirs(W+'/e16', exist_ok=True)\n"
        f"src=json.loads(gzip.decompress(base64.b64decode('{src_b64}')))\n"
        "for n,b in src.items(): open(W+'/e16/'+n,'wb').write(base64.b64decode(b))\n"
        "import glob as _gp, os as _os\n"
        "print('SB5_TREE=', sorted(_os.listdir('/kaggle/input')))\n"
        "_mans = sorted(_gp.glob('/kaggle/input/**/MANIFEST.json', recursive=True))\n"
        "_exp = None\n"
        "for _m in _mans:\n"
        "    try:\n"
        "        _j0 = __import__('json').loads(open(_m, 'rb').read())\n"
        "    except Exception as _e:\n"
        "        print('SB5_MANIFEST_SKIP', _m, repr(_e)[:80]); continue\n"
        "    if 'tensors' in _j0 and 'ids' in _j0:\n"
        "        _exp = _m.rsplit('/', 1)[0]; break\n"
        "print('SB5_MANIFESTS=', _mans, 'chosen=', _exp)\n"
        "assert _exp, 'SB5_EXPORT_NOT_FOUND в /kaggle/input: ' + str(_mans)\n"
        "os.environ['SB5_EXPORT'] = _exp\n"
        # чекпоинты из смонтированного ckpt-датасета: во входном датасете (он с MANIFEST.json)
        # файлов sb5_ckpt_*.json нет — проверено на экспорте; если появится, исключить по _exp
        "for _f in [q for q in _gp.glob('/kaggle/input/**/sb5_ckpt_*.json', recursive=True)\n"
        "           if not q.startswith(_exp + '/')]:\n"
        "    open(W + '/' + _f.rsplit('/',1)[-1], 'wb').write(open(_f,'rb').read())\n"
        "print('SB5_KERNEL_CKPT_FILES=',len(__import__('glob').glob(W+'/sb5_ckpt_*.json')))\n"
        "os.environ['SB5_CKPT']=W\n"
        "os.environ['SB5_OUT']=W+'/results/E16s'\n"
        "os.environ['SB5_DEV']='cpu'\n"
        f"os.environ['OMP_NUM_THREADS']='{a.threads}'\n"
        f"os.environ['SB5_SCRIPT_SHA']='{hashlib.sha256((ROOT / 'experiments/e16/e16s_sb5.py').read_bytes()).hexdigest()}'\n"
        f"os.environ['SB5_DOCS_FULL']='{a.docs}'\n"
        f"os.environ['SB5_SESSION_FULL']='{a.session}'\n"
        "print('SB5_KERNEL_HELPERS_OK files=',len(src),'export=',os.environ['SB5_EXPORT'])\n"
    )
    # cell2 — ДРАЙВЕР (TZ §8c.6): стадии S0–S5, stop-on-first-failure, маркеры на каждую.
    driver = f'''import base64 as _b64, glob as _g, json as _j, os as _o, subprocess as _sp, sys as _s, time as _t
t0 = _t.time()
W = "/kaggle/working"

def _stage(name, args, extra):
    env = dict(_o.environ)
    env.update(extra)
    rc = _sp.call([_s.executable, W + "/e16/e16s_sb5.py"] + args, cwd=W + "/e16", env=env)
    print("SB5_R5_%s_RC=%d t=%.0fs" % (name, rc, _t.time() - t0), flush=True)
    return rc

GPU = {{"SB5_DEV": "cuda", "SB5_ALLOW_CUDA": "1"}}
CPU = {{"SB5_DEV": "cpu"}}
PC8 = ["--n-docs", "8", "--n-eval-pos-cap", "1000000000"]
# Общие CKPT=W для всех стадий: модель rebuild'ится ОДИН раз (экономия 2×3.2 GB диска);
# чекпоинты не пересекаются — scope_hash различается (dev: S2=cpu vs S3=cuda; n_eval_docs
# parity=8 vs full=512), SESSION_ID различается.
CPU8 = dict(CPU, SB5_OUT=W + "/parity_cpu/results/E16s", SB5_SESSION="parity_cpu")
GPU8 = dict(GPU, SB5_OUT=W + "/parity_gpu/results/E16s", SB5_SESSION="parity_gpu")

rc = _stage("S0_SELFCHECK", ["--self-check"], CPU)
if rc == 0:
    rc = _stage("S1_PREFLIGHT", ["--preflight", "--n-docs", "3"], GPU)
if rc == 0:
    rc = _stage("S2_PARITY_CPU", ["--analyze"] + PC8, CPU8)
if rc == 0:
    rc = _stage("S3_PARITY_GPU", ["--analyze"] + PC8, GPU8)
if rc == 0:
    rc = _sp.call([_s.executable, W + "/e16/sb5_parity_check.py",
                   "--cpu", W + "/parity_cpu/results/E16s/sb5_restore_r5.json",
                   "--gpu", W + "/parity_gpu/results/E16s/sb5_restore_r5.json",
                   "--tau", "0.005", "--out", W + "/sb5_parity_r5.json"], cwd=W + "/e16")
    print("SB5_R5_S4_PARITY_RC=%d t=%.0fs" % (rc, _t.time() - t0), flush=True)
if rc == 0:
    full = dict(GPU, SB5_SESSION=_o.environ["SB5_SESSION_FULL"],
                SB5_SESSION_BUDGET="7200",  # backstop ВЫШЕ машинного 3600 (TZ §8c.4): машинный
                                            # чек срабатывает первым (RC=2); здесь — зависание в доке
                SB5_PARITY_ART=W + "/sb5_parity_r5.json",  # R6 MAJOR-2: machine-гейт S5 (fail-closed)
                SB5_OUT=W + "/results/E16s", SB5_CKPT=W)
    rc = _stage("S5_FULL", ["--analyze", "--n-docs", _o.environ["SB5_DOCS_FULL"],
                            "--n-eval-pos-cap", "1000000000"], full)
print("SB5_R5_TOTAL_RC=%d t=%.0fs" % (rc, _t.time() - t0), flush=True)
# харвест: чекпоинты (переписанные этой сессией) + ВСЕ артефакты (r4-баг: glob W/sb5_restore_*
# не видел W/results/E16s/; ключи — relative-пути, чтобы parity-дубли не затирали друг друга)
ck = [q for q in _g.glob(W + "/sb5_ckpt_*.json") if _o.path.getmtime(q) >= t0 - 2]
if ck:
    blob = {{q.split("/")[-1]: _b64.b64encode(open(q, "rb").read()).decode() for q in ck}}
    print("{MARK_CKPT}_BEGIN " + _b64.b64encode(_j.dumps(blob).encode()).decode() + " {MARK_CKPT}_END")
arts = sorted(set(_g.glob(W + "/sb5_*.json") + _g.glob(W + "/results/E16s/sb5_*.json")
                  + _g.glob(W + "/parity_cpu/results/E16s/sb5_*.json")
                  + _g.glob(W + "/parity_gpu/results/E16s/sb5_*.json")))
if arts:
    blob = {{q[len(W) + 1:]: _b64.b64encode(open(q, "rb").read()).decode() for q in arts}}
    print("{MARK_ART}_BEGIN " + _b64.b64encode(_j.dumps(blob).encode()).decode() + " {MARK_ART}_END")
print("{MARK_DONE}")
'''
    nb = {"cells": [
        {"cell_type": "code", "metadata": {}, "execution_count": None,
         "source": cell0.splitlines(keepends=True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None,
         "source": cell1.splitlines(keepends=True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None,
         "source": driver.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"}, "accelerator": "gpu"},
          "nbformat": 4, "nbformat_minor": 5}
    (kdir / "kernel.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    machine = (ROOT / "experiments/e16/e16s_sb5.py").read_bytes()
    # title ОБЯЗАН слагифицироваться ровно в id: несовпадение дало 409 Conflict при push
    meta = {"id": f"voroninmichael/{a.slug}", "title": a.slug.replace("-", " "),
            "code_file": "kernel.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": False,
            "dataset_sources": [f"voroninmichael/{x}" for x in [a.dataset, a.ckpt_dataset] if x],
            "kernel_sources": [], "competition_sources": [], "model_sources": []}
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    cjk = sum(1 for ln in machine.decode("utf-8").splitlines() if any(0x3000 <= ord(c) <= 0x9fff for c in ln))
    print(f"собрано: {kdir}/kernel.ipynb cell0={len(cell0)}B cell1={len(cell1)}B driver={len(driver)}B "
          f"machine_sha={sha16(machine)} src={len(srcs)} cjk_lines={cjk} docs_full={a.docs} GPU=true")
    if cjk:
        print("FAIL CJK в исходниках")
        return 1
    print("SB5_R5_BUILD_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

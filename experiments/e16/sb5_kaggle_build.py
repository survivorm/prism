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
import os
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = [  # плоский sys.path в ядре: все модули кладём в один каталог
    "experiments/e16/e16s_sb5.py", "experiments/e16/e16s_sb2_sweep.py",
    "experiments/e16/e16s_sb2_extract.py", "experiments/e16/e16s_sb3a_layers.py", "experiments/e16/e16s_sb2c_relation.py",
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
    ap.add_argument("--ckpt-dir", default="", help="аварийный фолбэк: вложить чекпоинты в ядро")
    ap.add_argument("--ckpt-dataset", default="prism-e16s-sb5-ckpt",
                    help="датасет с накопленными sb5_ckpt_*.json (монтируется в ядро, обновляется обёрткой)")
    ap.add_argument("--session", default="s1", help="id сессии (имя дельта-чекпоинта)")
    ap.add_argument("--slug", default="prism-e16s-sb5-restore")
    ap.add_argument("--export-dir", default="/data/e16s_sb5_kaggle2",
                    help="локальный каталог экспорта для пред-push гейта (--check-export)")
    ap.add_argument("--no-flat-check", action="store_true",
                    help="не собирать локально flat-окружение (только для отладки самого билдера)")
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
    # ГЕЙТ ПЕРЕД УДАЛЁННЫМ прогоном: flat-окружение ядра (все модули в одном каталоге, без
    # packages) собирается и импортируется ЛОКАЛЬНО. Два удалённых прогона сгорели на
    # ModuleNotFoundError (sb2c_relation), который локально виден за секунды.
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
                                "import e16s_sb5; print('FLAT_OK', e16s_sb5.REV)"],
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
    # Перенос состояния МЕЖДУ сессиями: накопленный чекпоинт ездит отдельным датасетом
    # (--ckpt-dataset), а не вложением в ноутбук: при 25 сессиях вложение дало бы квадратичный
    # рост ядра (итог ~8МБ × 25 пушей). Вложение (--ckpt-dir) оставлено как аварийный фолбэк.
    # Дельта ТЕКУЩЕЙ сессии возвращается через stdout-маркер (она маленькая), накопленное — датасетом.
    ck_files = {}
    if a.ckpt_dir:
        for p in sorted(Path(a.ckpt_dir).glob("sb5_ckpt_*.json")):
            ck_files[p.name] = base64.b64encode(gzip.compress(p.read_bytes(), 6)).decode()
        print(f"вложено чекпоинтов: {len(ck_files)} "
              f"({sum(len(v) for v in ck_files.values())/1e6:.1f}МБ b64)")
    src_b64 = base64.b64encode(gzip.compress(json.dumps(srcs).encode(), 9)).decode()

    ck_b64 = base64.b64encode(gzip.compress(json.dumps(ck_files).encode(), 6)).decode()
    cell1 = (
        "import base64, gzip, json, os, sys\n"
        "W='/kaggle/working'; os.makedirs(W+'/e16', exist_ok=True)\n"
        f"src=json.loads(gzip.decompress(base64.b64decode('{src_b64}')))\n"
        "for n,b in src.items(): open(W+'/e16/'+n,'wb').write(base64.b64decode(b))\n"
        f"cks=json.loads(gzip.decompress(base64.b64decode('{ck_b64}'))) if {bool(ck_files)} else {{}}\n"
        "for n,b in cks.items(): open(W+'/'+n,'wb').write(gzip.decompress(base64.b64decode(b)))\n"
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
        f"os.environ['SB5_DOCS']='{a.docs}'\n"
        f"os.environ['SB5_POS_CAP']='{a.pos_cap}'\n"
        f"os.environ['SB5_SESSION']='{a.session}'\n"
        f"os.environ['SB5_SESSION_BUDGET']='{a.session_budget}'\n"
        "print('SB5_KERNEL_HELPERS_OK files=',len(src),'cks=',len(cks),'export=',os.environ['SB5_EXPORT'])\n"
    )
    # cell 2 — тонкий ДРАЙВЕР: машина выполняется как файл из cell 1 (иначе script_sha/провенанс
    # считались бы от .ipynb, а не от исходника). Ничего не интерпретирует.
    driver = f'''import base64 as _b64, glob as _g, json as _j, os as _o, subprocess as _sp, sys as _s, time as _t
t0 = _t.time()
W = "/kaggle/working"
rc = _sp.call([_s.executable, W + "/e16/e16s_sb5.py", "--analyze",
               "--n-docs", _o.environ["SB5_DOCS"], "--n-eval-pos-cap", _o.environ["SB5_POS_CAP"]], cwd=W + "/e16")
print("SB5_SESSION_RC=" + str(rc) + " t=" + format(_t.time() - t0, ".0f") + "s")
# харвест = ВСЕ файлы чекпоинтов, ПЕРЕПИСАННЫЕ этой сессией (mtime>t0): дельта обязана быть,
# иначе сессия с 0 новых доков потеряла бы шапку и обёртка не заметила бы потери работы
ck = [q for q in _g.glob(W + "/sb5_ckpt_*.json") if _o.path.getmtime(q) >= t0 - 2]
if ck:
    blob = {{q.split("/")[-1]: _b64.b64encode(open(q, "rb").read()).decode() for q in ck}}
    print("{MARK_CKPT}_BEGIN " + _b64.b64encode(_j.dumps(blob).encode()).decode() + " {MARK_CKPT}_END")
art = sorted(set(_g.glob(W + "/sb5_restore_*.json") + _g.glob(W + "/results/E16s/sb5_*.json")))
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
    # title ОБЯЗАН слагифицироваться ровно в id: несовпадение дало 409 Conflict при push
    meta = {"id": f"voroninmichael/{a.slug}", "title": a.slug.replace("-", " "),
            "code_file": "kernel.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_internet": False,
            "dataset_sources": [f"voroninmichael/{x}" for x in [a.dataset, a.ckpt_dataset] if x],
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

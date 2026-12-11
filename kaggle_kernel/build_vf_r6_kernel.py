#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Сборка kaggle_kernel/kernel-vf-r6/kernel.ipynb из исходников репозитория.

Источник истины — файлы репо (скрипт/банк/батарея); кернел = упаковка.
Разрешение модели — проверенным механизмом AT8_7 (resolve_model: kernel_sources ->
working -> HF), ячейка берётся ПОСЛОВНО из kernel-at8-7/kernel.ipynb (без перепечатки).
HF_TOKEN в метаданные НЕ пишется (пустая строка в git; толкатель подставляет из
.env.hf при push, на Kaggle env is_private).
"""
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KD = os.path.join(ROOT, 'kaggle_kernel', 'kernel-vf-r6')
SCRIPT = os.path.join(ROOT, 'experiments/e16/vf_gen_r6_t4.py')
BANK3 = os.path.join(ROOT, 'data/vfacet/bank_v3.json')
BANK31 = os.path.join(ROOT, 'data/vfacet/bank_v31.json')
BATTERY = os.path.join(ROOT, 'data/vfacet/judge_battery_v2.json')
AT87 = os.path.join(ROOT, 'kaggle_kernel', 'kernel-at8-7', 'kernel.ipynb')


def cell(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': src.splitlines(keepends=True)}


def nb_write(cells, path):
    nb = {'cells': cells, 'metadata': {'kernelspec': {'language': 'python', 'name': 'python', 'display_name': 'Python'},
                                       'language_info': {'name': 'python', 'version': '3'}},
          'nbformat': 4, 'nbformat_minor': 5}
    with open(path, 'w') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)


# --- вытащить pip-ячейку и resolve_model-ячейку из AT8_7 (пословно) ---
nb87 = json.load(open(AT87))
pip_cell = ''.join(''.join(c['source']) for c in nb87['cells'] if 'pip install' in ''.join(c['source']))
resolve_cell = ''
for c in nb87['cells']:
    s = ''.join(c['source'])
    if 'def resolve_model' in s:
        resolve_cell = s
        break
assert pip_cell and resolve_cell, 'AT8_7 cells not found'

script_src = open(SCRIPT).read()
bank3_src = open(BANK3).read()
bank31_src = open(BANK31).read()
batt_src = open(BATTERY).read()
sha_script = hashlib.sha256(script_src.encode()).hexdigest()
sha_bank3 = hashlib.sha256(bank3_src.encode()).hexdigest()
sha_bank31 = hashlib.sha256(bank31_src.encode()).hexdigest()
sha_batt = hashlib.sha256(batt_src.encode()).hexdigest()

cells = [
    cell(pip_cell),
    cell(resolve_cell),
    cell(
        "import os, json, hashlib\n"
        "WORK = '/kaggle/working'\n"
        "os.makedirs(WORK + '/data/vfacet', exist_ok=True)\n"
        "os.makedirs(WORK + '/results/E16s', exist_ok=True)\n"
        "os.makedirs(WORK + '/experiments/e16', exist_ok=True)\n"
    ),
    "BANK3 = r'''%s'''\nBANK31 = r'''%s'''\nBATTERY = r'''%s'''\n"
    "open('/kaggle/working/data/vfacet/bank_v3.json','w').write(BANK3)\n"
    "open('/kaggle/working/data/vfacet/bank_v31.json','w').write(BANK31)\n"
    "open('/kaggle/working/data/vfacet/judge_battery_v2.json','w').write(BATTERY)\n"
    "import hashlib\n"
    "assert hashlib.sha256(BANK3.encode()).hexdigest() == '%s'\n"
    "assert hashlib.sha256(BANK31.encode()).hexdigest() == '%s'\n"
    "assert hashlib.sha256(BATTERY.encode()).hexdigest() == '%s'\n"
    "print('@@LINE STAGED | banks+battery sha ok')\n" % (bank3_src, bank31_src, batt_src, sha_bank3, sha_bank31, sha_batt),
    "SRC = r'''%s'''\n"
    "import hashlib\nassert hashlib.sha256(SRC.encode()).hexdigest() == '%s'\n"
    "open('/kaggle/working/experiments/e16/vf_gen_r6_t4.py','w').write(SRC)\n"
    "import os\nos.environ['PRISM_EXP_SCRIPT_SHA'] = '%s'\n"
    "print('@@LINE SCRIPT_STAGED | sha', '%s'[:16])\n" % (script_src, sha_script, sha_script, sha_script),
    "import os\n"
    "_g = resolve_model('Qwen/Qwen3.5-0.8B')\n"
    "if _g.startswith('Qwen/'):\n"
    "    from huggingface_hub import snapshot_download\n"
    "    _g = snapshot_download(_g, local_dir='/kaggle/working/qwen35-08b')\n"
    "GEN_PATH = _g\nprint('@@LINE GEN_RESOLVED |', GEN_PATH)\n"
    "_j = '/kaggle/working/qwen3-4b-instruct-2507'\n"
    "if not os.path.exists(os.path.join(_j, 'config.json')):\n"
    "    from huggingface_hub import snapshot_download\n"
    "    _j = snapshot_download('Qwen/Qwen3-4B-Instruct-2507', local_dir=_j)\n"
    "JUDGE_PATH = _j\nprint('@@LINE JUDGE_RESOLVED |', JUDGE_PATH)\n",
    cell(
        "# SMOKE: 6 fp-предметов с судьёй (батарея+цена). Цена карт — первыми 10 картами полного рана.\n"
        "import subprocess, sys, time\n"
        "cmd = [sys.executable, '/kaggle/working/experiments/e16/vf_gen_r6_t4.py',\n"
        "       '--rev', 'r6', '--bank', '/kaggle/working/data/vfacet/bank_v3.json',\n"
        "       '--battery', '/kaggle/working/data/vfacet/judge_battery_v2.json',\n"
        "       '--out', '/kaggle/working/results/E16s/vf_gen_r6_smoke.json',\n"
        "       '--model', GEN_PATH, '--judge-dir', JUDGE_PATH,\n"
        "       '--smoke', '6']\n"
        "t = time.time(); r = subprocess.run(cmd, cwd='/kaggle/working')\n"
        "print('@@LINE SMOKE_RC |', r.returncode, f'{time.time()-t:.0f}s')\n"
        "assert r.returncode == 0, 'SMOKE FAIL - polny ran ne zapuskaetsya'\n"
    ),
    cell(
        "# FULL r6 (банк v3). После PASS смока.\n"
        "import subprocess, sys, time\n"
        "cmd = [sys.executable, '/kaggle/working/experiments/e16/vf_gen_r6_t4.py',\n"
        "       '--rev', 'r6', '--bank', '/kaggle/working/data/vfacet/bank_v3.json',\n"
        "       '--battery', '/kaggle/working/data/vfacet/judge_battery_v2.json',\n"
        "       '--out', '/kaggle/working/results/E16s/vf_gen_r6_t4.json',\n"
        "       '--model', GEN_PATH, '--judge-dir', JUDGE_PATH, '--full']\n"
        "t = time.time(); r = subprocess.run(cmd, cwd='/kaggle/working')\n"
        "print('@@LINE FULL_RC |', r.returncode, f'{time.time()-t:.0f}s')\n"
        "print(open('/kaggle/working/results/E16s/vf_gen_r6_t4.json').read()[:1500])\n"
    ),
]
cells = [c if isinstance(c, dict) else cell(c) for c in cells]
os.makedirs(KD, exist_ok=True)
nb_write(cells, os.path.join(KD, 'kernel.ipynb'))

meta = {
    'kernel_type': 'notebook', 'is_gpu_enabled': True, 'machine_shape': 'NvidiaTeslaT4',
    'accelerator': 'gpu', 'enable_internet': True, 'language': 'python',
    'code_file': 'kernel.ipynb', 'id': 'voroninmichael/prism-vf-r6-t4-judge-bank-v3',  # id==slug тайтла (v2 фиксилось вручную, теперь в билдере)
    'title': 'Prism: VF r6 T4 + judge (bank v3)',
    'kernel_sources': ['voroninmichael/prism-readout-pull'],
    'env': [{'key': 'HF_TOKEN', 'value': '', 'is_private': True},
            {'key': 'HF_HOME', 'value': '/kaggle/working/.hf_cache', 'is_private': False}],
}
json.dump(meta, open(os.path.join(KD, 'kernel-metadata.json'), 'w'), indent=1)
print('@@LINE KERNEL_BUILD |', KD)
print('sha script=%s bank3=%s bank31=%s batt=%s' % (sha_script[:12], sha_bank3[:12], sha_bank31[:12], sha_batt[:12]))
print('VF_KERNEL_BUILD_DONE')

#!/usr/bin/env python
"""phi_smoke.py <stage> [...] — локальный смоук стадий ТОЙ ЖЕ СБОРКОЙ, что делает kernel.

Склеивает experiments/_audit_checks/phi_lib.py + phi_<stage>_*.py в один модуль и исполняет —
то есть ловит и ошибки импорта, и ошибки внутри стадии, до пуша в Kaggle.
Модели подменяются через PRISM_STAGE_MODELS (по умолчанию tiny GPT2 из /tmp/tiny_gpt2).

Пример: PRISM_KAGGLE_ROOT=/tmp/kphi_smoke PHI_LEN=96 .venv/bin/python tools/phi_smoke.py s1 s2
"""
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "experiments", "_audit_checks", "phi_lib.py")


def stage_file(st):
    hits = glob.glob(os.path.join(ROOT, "experiments", "_audit_checks", f"phi_{st}_*.py"))
    return hits[0] if hits else None


def marker_of(st):
    src = open(stage_file(st)).read()
    return re.search(r'MARKER = "([A-Z0-9_]+)"', src).group(1)


def main():
    stages = sys.argv[1:] or ["s1", "s2", "s3", "s4", "s5", "s6"]
    worst = 0
    for st in stages:
        sf = stage_file(st)
        if not sf:
            print(f"{st}: НЕТ ФАЙЛА СТАДИИ")
            worst = 1
            continue
        src = (f"import os\nos.environ.setdefault('PHI_STAGE_SHA', 'smoke')\n"
               + open(LIB).read() + "\n\n# ---------------- стадия ----------------\n" + open(sf).read())
        code = compile(src, f"<{st}>", "exec")
        print(f"\n=== смоук {st} ({os.path.basename(sf)})", flush=True)
        g = {"__name__": "__main__", "__file__": sf}
        rc = 0
        try:
            exec(code, g)
        except SystemExit as e:
            rc = int(e.code or 0)
        mk = marker_of(st)
        art = os.path.join(os.environ.get("PRISM_KAGGLE_ROOT", "/kaggle/working"),
                           "results", "theory_phi", f"{st}.json")
        ok_art = os.path.exists(art)
        detail = ""
        if ok_art:
            try:
                d = json.load(open(art))
                detail = f"models={len(d.get('models') or {})} errors={len(d.get('errors') or {})} " \
                         f"truncated={d.get('truncated')}"
                ok_art = d.get("stage") == st
            except Exception as e:
                detail, ok_art = f"json битый: {type(e).__name__}", False
        print(f"--- {st}: rc={rc} маркер ожидался {mk} артефакт={'есть' if ok_art else 'НЕТ'} {detail}")
        if rc != 0 or not ok_art:
            worst = 1
    print("\nSMOKE_%s" % ("OK" if worst == 0 else "FAIL"))
    return worst


if __name__ == "__main__":
    sys.exit(main())

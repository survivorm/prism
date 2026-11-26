#!/usr/bin/env python3
"""build_kernel_4b.py — собрать standalone Kaggle-ядро AT0_13 4B из шаблона.

Инжектит: пул (`data/pool_exp27b_20261006.json` → POOL_IDS), md5 первых 16 токенов по
докам, sha256 пула, путь+sha пререгистрации (ТЗ AT0_12 r3 / AT0_13 r2) и sha256
локального скрипта-близнеца (at0_13_own_path_r2.py).

Использование:
  python3 experiments/kaggle_at0_13/build_kernel_4b.py
  ./kaggle_run.sh experiments/kaggle_at0_13/at0_13_4b.py at0-13-4b gpu
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TEMPLATE = os.path.join(HERE, "at0_13_4b_template.py")
OUT = os.path.join(HERE, "at0_13_4b.py")
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
DOMAINS = ["wiki", "math", "code", "chat"]
PREREG_PATH = "docs/dynamic/TZ_AT0_12_r3_AT0_13_r2.md"
TWIN = os.path.join(ROOT, "experiments/_audit_checks/at0_13_own_path_r2.py")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    raw = open(POOL, "rb").read()
    pool = json.loads(raw)["input_ids"]
    ids = {d: [[int(t) for t in doc] for doc in pool[d][:8]] for d in DOMAINS}
    lens = sorted({len(doc) for v in ids.values() for doc in v})
    assert lens == [256], f"ожидались доки длины 256, получено {lens}"
    md5s = []
    for d in DOMAINS:
        for doc in ids[d]:
            # тот же отпечаток, что в AT0_11f/r1/r2: md5 первых 16 id как int64
            b = b"".join(int(t).to_bytes(8, "little", signed=True) for t in doc[:16])
            assert len(b) == 16 * 8
            md5s.append(hashlib.md5(b).hexdigest()[:16])

    src = open(TEMPLATE, encoding="utf-8").read()
    import json as _json
    cfg_path = "/data/Qwen/Qwen3.5-4B/config.json"
    if not os.path.exists(cfg_path):
        raise SystemExit("нет /data/Qwen/Qwen3.5-4B/config.json — глубина модели не определена")
    cfg = _json.load(open(cfg_path))
    nl = cfg["text_config"]["num_hidden_layers"]
    subs = {
        "__NL__": str(int(nl)),
        "__POOL_IDS__": json.dumps(ids, separators=(",", ":")),
        "__POOL_MD5__": json.dumps(md5s),
        "__POOL_SHA256__": json.dumps(hashlib.sha256(raw).hexdigest()),
        "__PREREG__": json.dumps({"path": PREREG_PATH,
                                  "sha256": sha256_file(os.path.join(ROOT, PREREG_PATH))}),
        "__SCRIPT_SHA_LOCAL__": json.dumps(sha256_file(TWIN)),
    }
    for k, v in subs.items():
        assert src.count(k) == 1, f"плейсхолдер {k}: {src.count(k)} вхождений"
        src = src.replace(k, v)
    assert "__POOL_IDS__" not in src and "__PREREG__" not in src, "плейсхолдер не подставлен"
    assert "POOL_IDS = {" in src
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"written {OUT} ({os.path.getsize(OUT)} B)")
    print(f"pool_sha256={subs['__POOL_SHA256__']}  ndocs={len(md5s)}")
    print(f"prereg_sha256={json.loads(subs['__PREREG__'])['sha256'][:16]}  "
          f"twin_sha256={json.loads(subs['__SCRIPT_SHA_LOCAL__'])[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

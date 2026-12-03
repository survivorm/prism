"""S11 v3 rule check (S11) — model-free проверка ЕДИНОГО правила j' из ТЗ §2 (s11_v3_influence).

Без модели: только токенизация gpt2. Считает по объявленному сплиту main (docs 6..15,
180 клеток) и пилоту (docs 0..3, 72 клеток):
  * no_bucket_substitute — нет кандидата j' с bucket(cnt_t(j'))==bucket(cnt_t(ids[j]))
    (ТЗ §2 утверждает 0/180 — проверка);
  * n_pair(d) — пар ⇔ документ дал ok-измерение и в high, и в low
    (high ⇔ resid>=1, low ⇔ resid==0; ТЗ §3: main {5,7,6,5,4,2}, пилот {1,1,3,2,2,2});
  * баланс cnt_t-бакетов по рукам (G4-дескриптор; ТЗ: low — 61% B1, 88/144).

Определения bucket/cnt_t/resid/j' скопированы дословно из s11_v3_influence.py
(каноническая машина r3), чтобы проверка относилась к объявленному правилу.

Артефакт: results/local_probe/s11_v3_rule_check.json. Маркер: S11_V3_RULE_CHECK_DONE.
"""
import json
import os
import sys
import zlib
import hashlib
import datetime
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
POOL = os.path.join(ROOT, "data", "calib_pins",
                    "wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json")
OUT = os.path.join(ROOT, "results", "local_probe", "s11_v3_rule_check.json")
MODEL = "gpt2"
TGRID = [128, 224, 320]
DGRID = [1, 2, 4, 8, 16, 32]
WIN = 32
SEED = 20261202
MAIN_IDX = list(range(6, 16))
PILOT_IDX = list(range(0, 4))
MARKER = "S11_V3_RULE_CHECK_DONE"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- дословно s11_v3_influence.py (машина s11_v3_influence, ТЗ §2) ---
def bucket(cnt):
    if cnt == 1:
        return "B1"
    if cnt <= 3:
        return "B2"
    return "B3"


def cnt_t_map(ids, t):
    m = defaultdict(int)
    for k in range(t + 1):
        m[ids[k]] += 1
    return m


def resid_of(ids, t, j):
    tok = ids[j]
    lo = max(0, t - WIN)
    return sum(1 for k in range(lo, t + 1) if k != j and ids[k] == tok)


def pick_substitute(ids, t, j, doc_id):
    cm = cnt_t_map(ids, t)
    tok = ids[j]
    b = bucket(cm[tok])
    cand = sorted({v for v, c in cm.items() if v != tok and bucket(c) == b})
    if not cand:
        return None
    key = zlib.crc32(f"{doc_id}|{j}".encode("utf-8")) % 100003
    rng = np.random.default_rng(SEED + key)
    return cand[int(rng.integers(len(cand)))]
# ---------------------------------------------------------------------


def scan(docs_ids, idx_list):
    no_sub = 0
    n_cell = 0
    meas = []  # (doc_idx, d, w, bucket)
    for di in idx_list:
        ids = docs_ids[di]
        for t in TGRID:
            assert t + 1 < len(ids), f"t+1 за границей: doc{di} t={t} T={len(ids)}"
            for d in DGRID:
                j = t + 1 - d
                assert j >= 0
                n_cell += 1
                r = resid_of(ids, t, j)
                w = "high" if r >= 1 else "low"
                b = bucket(cnt_t_map(ids, t)[ids[j]])
                jp = pick_substitute(ids, t, j, di)
                if jp is None:
                    no_sub += 1
                    continue
                assert jp != ids[j] and bucket(cnt_t_map(ids, t)[jp]) == b
                meas.append((di, d, w, b))
    n_pair = {}
    for d in DGRID:
        docs_high = {m[0] for m in meas if m[1] == d and m[2] == "high"}
        docs_low = {m[0] for m in meas if m[1] == d and m[2] == "low"}
        n_pair[d] = len(docs_high & docs_low)
    balance = {}
    for w in ("high", "low"):
        sub = [m for m in meas if m[2] == w]
        bc = {b: sum(1 for m in sub if m[3] == b) for b in ("B1", "B2", "B3")}
        bc["n"] = len(sub)
        for b in ("B1", "B2", "B3"):
            bc[f"frac_{b}"] = round(bc[b] / len(sub), 4) if sub else None
        balance[w] = bc
    return dict(no_sub=no_sub, n_cell=n_cell, n_pair=n_pair, balance=balance,
                n_meas=len(meas))


def main():
    t0 = datetime.datetime.now().isoformat(timespec="seconds")
    pool_sha = sha256_file(POOL)
    print(f"start {t0} pool_sha={pool_sha[:16]} script_sha={sha256_file(__file__)[:16]}")
    assert pool_sha.startswith("251ea70a8c6925a2"), f"пул не тот: {pool_sha[:16]}"
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(MODEL)
    pool = json.load(open(POOL))
    docs_ids = [tk(x, add_special_tokens=False)["input_ids"] for x in pool["texts"]]
    print(f"docs={len(docs_ids)} T={[len(x) for x in docs_ids][:16]}")

    main_res = scan(docs_ids, MAIN_IDX)
    pilot_res = scan(docs_ids, PILOT_IDX)

    for name, res, n in (("main(6..15)", main_res, 180), ("pilot(0..3)", pilot_res, 72)):
        assert res["n_cell"] == n, f"{name}: клеток {res['n_cell']} != {n}"
        print(f"{name}: no_bucket_substitute={res['no_sub']}/{res['n_cell']} "
              f"n_pair={res['n_pair']} meas={res['n_meas']}")
        print(f"  balance={json.dumps(res['balance'])}")

    print(f"TZ check: no_sub main 0/180 -> {main_res['no_sub']}/180; "
          f"n_pair main {{5,7,6,5,4,2}} -> {main_res['n_pair']}; "
          f"pilot {{1,1,3,2,2,2}} -> {pilot_res['n_pair']}")

    from tools.artifact_io import dump_json_atomic
    payload = dict(source="s11_v3_rule_check", started_at=t0,
                   finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                   pool_sha256=pool_sha, model=MODEL, seed=SEED,
                   t_grid=TGRID, d_grid=DGRID, win=WIN,
                   main=main_res, pilot=pilot_res,
                   script_sha256=sha256_file(__file__), marker=MARKER)
    dump_json_atomic(payload, OUT)
    print(f"ARTIFACT {OUT} sha={sha256_file(OUT)[:16]}")
    print(MARKER)


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    main()

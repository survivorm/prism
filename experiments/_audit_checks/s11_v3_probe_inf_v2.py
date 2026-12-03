"""S11 v3 — зонд влияния v2: перегенерация по ЕДИНОМУ правилу j' из ТЗ §2 (классовый бакет).

Отличие от s11_v3_probe_inf.py (старый зонд, устаревшее правило):
  1. Замена j' — классовое равенство бакетов cnt_t (B1: cnt_t=1, B2: {2,3}, B3: >=4),
     кандидаты — уникальные id контекста ids[0..t], rng по (doc, j) — дословно §2 /
     s11_v3_influence.py (старый зонд: точное равенство счётчиков + кандидаты-id).
  2. Частотный регистр — cnt_t (k <= t, видимый контекст), а не по всему документу
     (следствие правила bucket(cnt_t(...)); bag-дескриптор тоже на cnt_t, как TZ N1).
  3. Страта w по §2 r3: resid(j) = #{k in [t-32,t], k != j : ids[k]==ids[j]};
     high ⇔ resid>=1, low ⇔ resid==0. Статуса no_pair_frequency (c<2) в r3 нет.
Всё остальное — как в старом зонде: 4 документа 0..3, t ∈ {128,224,320},
d ∈ {1,2,4,8,16,32}, j = t+1-d, inf = ce0 - cej, kl, cells/perdoc/by_d, поля артефакта.

Добавлены CLI --log/--out (лонч через run_one.sh) и диагностические поля resid/bucket.

Артефакт: results/local_probe/s11_v3_probe_inf_v2.json (или --out).
Маркер: S11_V3_PROBE_V2_DONE.
"""
import argparse
import json
import os
import time
import zlib
import hashlib
import datetime
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
POOL = os.path.join(ROOT, "data", "calib_pins",
                    "wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json")
OUT = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_inf_v2.json")
LOG = os.path.join(ROOT, "logs", "S11", "s11_v3_probe_v2.log")

MODEL = "gpt2"
N_DOCS = 4
TGRID = [128, 224, 320]
DGRID = [1, 2, 4, 8, 16, 32]
WIN = 32
SEED = 20261202
MARKER = "S11_V3_PROBE_V2_DONE"

_logf = None


def logline(s):
    global _logf
    print(s, flush=True)
    if _logf:
        _logf.write(s + "\n")
        _logf.flush()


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


def resid_of(ids, t, j):
    tok = ids[j]
    lo = max(0, t - WIN)
    return sum(1 for k in range(lo, t + 1) if k != j and ids[k] == tok)


def pick_substitute(cm, ids, j, doc_id):
    """ТЗ §2 ЕДИНАЯ формула; cm = cnt_t_map(ids, t). None => no_bucket_substitute."""
    tok = ids[j]
    b = bucket(cm[tok])
    cand = sorted({v for v, c in cm.items() if v != tok and bucket(c) == b})
    if not cand:
        return None
    key = zlib.crc32(f"{doc_id}|{j}".encode("utf-8")) % 100003
    rng = np.random.default_rng(SEED + key)
    return cand[int(rng.integers(len(cand)))]
# ---------------------------------------------------------------------


def main():
    global _logf
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=LOG)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    _logf = open(args.log, "w")
    t0 = time.time()
    started = datetime.datetime.now().isoformat(timespec="seconds")
    logline(f"S11_V3_PROBE_V2 start {started} model={MODEL} docs={N_DOCS} rule=class-bucket-§2")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tk = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).eval()
    pool = json.load(open(POOL))
    docs = pool["texts"][:N_DOCS]
    ids_all = [tk(t, add_special_tokens=False)["input_ids"] for t in docs]
    Ts = [len(x) for x in ids_all]
    logline(f"pool sha={sha256_file(POOL)[:16]} fp={pool['fp']} T={Ts}")
    assert min(Ts) >= 384, "пул не тот: T<384"
    assert sha256_file(POOL).startswith("251ea70a8c6925a2"), "пул не тот"

    def fwd(ctx):
        with torch.no_grad():
            out = model(torch.tensor([ctx]))
        return torch.log_softmax(out.logits[0, -1].float(), -1)

    def bag_ce(cnt, y, V):
        tot = sum(cnt.values())
        return -np.log((cnt.get(y, 0) + 0.5) / (tot + 0.5 * V))

    rows = []
    n_fwd = 0
    for di, ids in enumerate(ids_all):
        for t in TGRID:
            if t + 1 >= len(ids):
                continue
            cnt = {}  # cnt_t: видимый контекст ids[0..t] (ТЗ §2)
            for i in ids[:t + 1]:
                cnt[i] = cnt.get(i, 0) + 1
            V = len(cnt)
            y = ids[t + 1]
            lp0 = fwd(ids[:t + 1])
            n_fwd += 1
            ce0 = float(-lp0[y])
            p0 = lp0.exp()
            cb0 = bag_ce(cnt, y, V)
            for d in DGRID:
                j = t + 1 - d
                if j < 0:
                    continue
                tok = ids[j]
                c = cnt[tok]
                b = bucket(c)
                r = resid_of(ids, t, j)
                w = "high" if r >= 1 else "low"
                jp = pick_substitute(cnt, ids, j, di)
                if jp is None:
                    rows.append(dict(doc=di, t=t, d=d, j=j, cnt=c, bucket=b, resid=r,
                                     w=w, status="no_bucket_substitute"))
                    continue
                assert jp != tok and bucket(cnt[jp]) == b
                ctx = list(ids[:t + 1])
                ctx[j] = jp
                lpj = fwd(ctx)
                n_fwd += 1
                cej = float(-lpj[y])
                kl = float(torch.sum(p0 * (lp0 - lpj)))
                cnt_j = dict(cnt)
                cnt_j[tok] = cnt_j[tok] - 1
                if cnt_j[tok] == 0:
                    del cnt_j[tok]
                cnt_j[jp] = cnt_j.get(jp, 0) + 1
                inf_bag = cb0 - bag_ce(cnt_j, y, V)
                rows.append(dict(doc=di, t=t, d=d, j=j, cnt=c, bucket=b, resid=r, w=w,
                                 status="ok", ce0=ce0, cej=cej, inf=ce0 - cej, kl=kl,
                                 inf_bag=inf_bag, jp=jp))
            logline(f"  doc={di} t={t} ce0={ce0:.4f} rows={len(rows)} fwd={n_fwd} wall={time.time()-t0:.1f}s")

    ok = [r for r in rows if r["status"] == "ok"]
    logline(f"rows total={len(rows)} ok={len(ok)} "
            f"no_freq={sum(1 for r in rows if r['status']=='no_pair_frequency')} "
            f"no_sub={sum(1 for r in rows if r['status']=='no_bucket_substitute')}")

    cells = {}
    for d in DGRID:
        for w in ("high", "low"):
            vals = [r["inf"] for r in ok if r["d"] == d and r["w"] == w]
            cells[f"{d}|{w}"] = dict(n=len(vals),
                                     med=float(np.median(vals)) if vals else None,
                                     sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                                     absmed=float(np.median(np.abs(vals))) if vals else None)
    # per-doc median по t — единица анализа документ
    perdoc = {}
    for d in DGRID:
        for w in ("high", "low"):
            for di in range(N_DOCS):
                v = [r["inf"] for r in ok if r["d"] == d and r["w"] == w and r["doc"] == di]
                perdoc.setdefault(f"{d}|{w}", {})[di] = float(np.median(v)) if v else None
    dtab = {}
    for d in DGRID:
        hi, lo = perdoc[f"{d}|high"], perdoc[f"{d}|low"]
        pairs = [(hi[k], lo[k]) for k in hi if hi.get(k) is not None and lo.get(k) is not None]
        diff = np.array([a - b for a, b in pairs])
        absmed = np.median([abs(r["inf"]) for r in ok if r["d"] == d]) if any(r["d"] == d for r in ok) else None
        dtab[d] = dict(n_pairs=len(pairs),
                       delta_med=float(np.median(diff)) if len(diff) else None,
                       sd_diff=float(np.std(diff, ddof=1)) if len(diff) > 1 else None,
                       mde80=float(2.8 * np.std(diff, ddof=1) / np.sqrt(len(diff)))
                       if len(diff) > 1 else None,
                       absmed=float(absmed) if absmed else None,
                       rel_delta=float(np.median(diff) / absmed) if len(diff) and absmed else None)

    payload = dict(source="s11_v3_probe_inf_v2", script_sha256=sha256_file(__file__),
                   pool_sha256=sha256_file(POOL), pool_fp=pool["fp"], model=MODEL,
                   seed=SEED, started_at=started,
                   finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                   wall_s=round(time.time() - t0, 1), docs=N_DOCS, t_grid=TGRID,
                   d_grid=DGRID, win=WIN, n_fwd=n_fwd, rows=rows, cells=cells, by_d=dtab,
                   marker=MARKER)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, args.out)
    logline(f"ARTIFACT {args.out} sha={sha256_file(args.out)[:16]} wall={payload['wall_s']}s")
    for d in DGRID:
        x = dtab[d]
        logline(f"  d={d:2d} n_pairs={x['n_pairs']} delta_med={x['delta_med']} "
                f"mde80={x['mde80']} absmed={x['absmed']} rel={x['rel_delta']}")
    logline(f"S11_V3_PROBE_V2 {MARKER}")


if __name__ == "__main__":
    main()

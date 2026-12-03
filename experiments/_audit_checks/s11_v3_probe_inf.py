"""S11 v3 — зонд исполности пре-рега (архитектор, НЕ вердикт).

Цель: до правки `docs/TZ_S11_r3_influence.md` получить фактические числа —
масштаб inf по d, SD для Δ_w(d), заполняемость клеток (sparse), —
чтобы пороги (FLOOR, mde) были объявлены по факту шкалы, а не по догадке.

Не является экспериментом вердикта: вердикт не выдаётся, θ-гейты не проверяются.
Артефакт: results/local_probe/s11_v3_probe_inf.json + лог logs/S11/s11_v3_probe.log.

Пул: data/calib_pins/wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json
(fp 36f68b77ea1c6707, sha 251ea70a...), документы 0..3, позиции t ∈ {128,224,320}.

Страты w (проверка конфаунда «важность vs частота»):
  high = cnt(token) ∈ {2,3} и есть повтор в окне [t-32, t];
  low  = cnt(token) ∈ {2,3} и все прочие вхождения ВНЕ [t-32, t];
  (оба класса — один частотный бакет ⇒ частота зафиксирована, различие только по локальности)
Замена j' — из того же cnt-бакета, детерминированный rng по (doc, j).
"""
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
OUT = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_inf.json")
LOG = os.path.join(ROOT, "logs", "S11", "s11_v3_probe.log")

MODEL = "gpt2"
N_DOCS = 4
TGRID = [128, 224, 320]
DGRID = [1, 2, 4, 8, 16, 32]
WIN = 32
SEED = 20261202
MARKER = "S11_V3_PROBE_DONE"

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


def main():
    global _logf
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    _logf = open(LOG, "w")
    t0 = time.time()
    started = datetime.datetime.now().isoformat(timespec="seconds")
    logline(f"S11_V3_PROBE start {started} model={MODEL} docs={N_DOCS}")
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

    def fwd(ctx):
        with torch.no_grad():
            out = model(torch.tensor([ctx]))
        return torch.log_softmax(out.logits[0, -1].float(), -1)

    def bag_ce(cnt, y, V):
        tot = sum(cnt.values())
        return -np.log((cnt.get(y, 0) + 0.5) / (tot + 0.5 * V))

    rows = []
    for di, ids in enumerate(ids_all):
        cnt = {}
        for i in ids:
            cnt[i] = cnt.get(i, 0) + 1
        V = len(cnt)
        for t in TGRID:
            if t + 1 >= len(ids):
                continue
            y = ids[t + 1]
            lp0 = fwd(ids[:t + 1])
            ce0 = float(-lp0[y])
            p0 = lp0.exp()
            cb0 = bag_ce(cnt, y, V)
            for d in DGRID:
                j = t + 1 - d
                if j < 0:
                    continue
                tok = ids[j]
                c = cnt[tok]
                if c < 2:
                    rows.append(dict(doc=di, t=t, d=d, j=j, cnt=c, w=None,
                                     status="no_pair_frequency"))
                    continue
                inwin = any(ids[k] == tok and k != j and k >= t - WIN for k in range(max(0, t - WIN), t + 1))
                w = "high" if inwin else "low"
                cand = [k for k in cnt if cnt[k] == c and k != tok]
                if not cand:
                    rows.append(dict(doc=di, t=t, d=d, j=j, cnt=c, w=w,
                                     status="no_bucket_substitute"))
                    continue
                rng = np.random.default_rng(SEED + zlib.crc32(f"{di}|{j}".encode()) % 100003)
                jp = int(cand[int(rng.integers(len(cand)))])
                ctx = list(ids[:t + 1])
                ctx[j] = jp
                lpj = fwd(ctx)
                cej = float(-lpj[y])
                kl = float(torch.sum(p0 * (lp0 - lpj)))
                cnt_j = dict(cnt)
                cnt_j[tok] = cnt_j[tok] - 1
                if cnt_j[tok] == 0:
                    del cnt_j[tok]
                cnt_j[jp] = cnt_j.get(jp, 0) + 1
                inf_bag = cb0 - bag_ce(cnt_j, y, V)
                rows.append(dict(doc=di, t=t, d=d, j=j, cnt=c, w=w, status="ok",
                                 ce0=ce0, cej=cej, inf=ce0 - cej, kl=kl,
                                 inf_bag=inf_bag, jp=jp))
            logline(f"  doc={di} t={t} ce0={ce0:.4f} rows={len(rows)} wall={time.time()-t0:.1f}s")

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

    payload = dict(source="s11_v3_probe_inf", script_sha256=sha256_file(__file__),
                   pool_sha256=sha256_file(POOL), pool_fp=pool["fp"], model=MODEL,
                   seed=SEED, started_at=started,
                   finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                   wall_s=round(time.time() - t0, 1), docs=N_DOCS, t_grid=TGRID,
                   d_grid=DGRID, win=WIN, rows=rows, cells=cells, by_d=dtab,
                   marker=MARKER)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, OUT)
    logline(f"ARTIFACT {OUT} sha={sha256_file(OUT)[:16]} wall={payload['wall_s']}s")
    for d in DGRID:
        x = dtab[d]
        logline(f"  d={d:2d} n_pairs={x['n_pairs']} delta_med={x['delta_med']} "
                f"mde80={x['mde80']} absmed={x['absmed']} rel={x['rel_delta']}")
    logline(f"S11_V3_PROBE {MARKER}")


if __name__ == "__main__":
    main()

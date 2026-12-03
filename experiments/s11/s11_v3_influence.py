#!/usr/bin/env python
"""S11 v3 r3: прибор влияния токена на предсказание (T35).

TZ: docs/TZ_S11_r3_influence.md (machine: s11_v3_influence, machine_subrevision: r3).
Реализует §1-§8: руки N0/main/N2/N3/IDREM/N1, статистика (§5: глобальный
документо-уровневый перестановочный тест со стандартизованным S, per-d Wilcoxon
дескриптор, r_d, убывание), гейты G1-G8 (§6), пилот (§8: шкала, MC mde_global).

Запуск:
  pilot: python experiments/s11/s11_v3_influence.py --mode pilot --model gpt2
  main:  python experiments/s11/s11_v3_influence.py --mode main  --model gpt2
  smol:  python experiments/s11/s11_v3_influence.py --mode {pilot,main} --model smol [--dtype bf16]
Детерминированно: SEED=20261202 (выборы j'), SEED_MC=20261203 (MC). Без батчинга/padding.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import zlib
from collections import defaultdict

import numpy as np

# --- замороженные константы ТЗ r3 -------------------------------------------
SEED = 20261202
SEED_MC = 20261203
B_MC = 20000
ALPHA = 0.05
K_FLOOR = 0.1
WIN = 32
TGRID = (128, 224, 320)
DGRID = (1, 2, 4, 8, 16, 32)
POOL_SHA = "251ea70a8c6925a21f50aba141a28d8e4a53c10fa019810119b2b0ce176692ca"
POOL_REL = "data/calib_pins/wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json"
TZ_REL = "docs/TZ_S11_r3_influence.md"
MAIN_DOCS = (6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
PILOT_DOCS = (0, 1, 2, 3)
# замороженные коэффициенты mde (ТЗ §5; assert-проверка в коде)
COEF_FROZEN = {2: 9.9579, 3: 3.0965, 4: 2.0805, 5: 1.6625, 6: 1.4248, 7: 1.2672}
# структура n_pair main (ТЗ §3) — для MC mde_global
NPAIR_MAIN = {1: 5, 2: 7, 4: 6, 8: 5, 16: 4, 32: 2}

# limits[] — дословно из ТЗ §11 (копируются в claim, ТЗ §7.3)
LIMITS = [
    "1. `inf_j` (single substitution) смешивает «ценность per-вхождение» с «долей информации, "
    "которую удаляет замена»: рука `high` ⇒ `cnt_t >= 2` (mean `resid` 1.50 vs 0.00, медианы "
    "1.0/0.0; окно 32, позиция j исключена, замер на main 10 доков), рука `low` — `B1` в 61% "
    "внутри руки (88/144; 49% от всех 180 измерений). Вердикт скоупится per-вхождением при "
    "смешанном частотном регистре; рука `IDREM` — механизм-чек кратности.",
    "2. Пилот-документы 0…3 пересекаются с пулом AT8_4 (n12-пин) — пилот калибровочный, не несёт "
    "вердикта; основной сплит 6…15 — 0/10 пересечений.",
    "3. `w` — прокси локальной повторности (окно 32), не универсальное «важность»; `w2` (TF-IDF) "
    "— чувствительность.",
    "4. SmolLM2 — robustness на T4/bf16 с гейтом шума; не несёт вердикта (primary — gpt2, "
    "объявлено до данных).",
    "5. Обоснование отказа от φ (§0) — на нуле «мешка эмбеддингов» gpt2 (`wte`), 8 доков: "
    "геометрия эмбеддингов gpt2, не «модель вообще».",
    "6. N1 bag на этом пуле вырожден (`y ∈ {ids[j], j'}` в 1/180, main 10 доков; `y == ids[j]` — "
    "0/180) — частотный контроль: G4-число (дескриптор) + дизайн (одинаковый `cnt_t`-бакет у `j'` "
    "в main/IDREM).",
    "7. `protocol.max_length = 512` в пине не контролировался ни в каких единицах (max = 2509 "
    "Qwen-токенов); на прибор не влияет (окно `C_t` <= 321).",
    "8. Q1 (φ-дескриптор, v3 §3.3) — за рамками r3 (нет шага/бюджета/артефакта в P0–P5); "
    "публикуется только как обоснование §0.",
    "9. `NO` практически недостижим при текущем масштабе (`mde_global ≈ 1.05·sd_pooled` — MC-оценка "
    "для стандартизованного `S` по спецификации §5; зондовая sd одной клетки d=1|low = 2.42 nat "
    "⇒ оценка ~2.5 nat; фактическое — из пилот-claim; во всех случаях >> floor 0.00546 nat) — "
    "зафиксировано до данных (NEW-MINOR-1 R5: пересчитано на стандартизованный S); `UNDETERMINED` — "
    "легитимный исход; `next_step` = расширение пула (n ≈ 20–24, новый `pool_sha`, новая ревизия), "
    "не подбор порогов.",
]
# репо (robustness)
REPOS = {
    "gpt2": ("gpt2", "gpt2"),
    "smol": ("HuggingFaceTB/SmolLM2-1.7B", "smol"),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bucket(cnt):
    """ТЗ §2: классы B1: cnt=1, B2: cnt in {2,3}, B3: cnt>=4."""
    if cnt == 1:
        return "B1"
    if cnt <= 3:
        return "B2"
    return "B3"


def cnt_t_map(ids, t):
    """cnt_t(id) = #{k <= t : ids[k] = id} — по видимому контексту (ТЗ §2)."""
    m = defaultdict(int)
    for k in range(t + 1):
        m[ids[k]] += 1
    return m


def resid_of(ids, t, j):
    """ТЗ §2: resid(j) = #{k in [t-32, t], k != j : ids[k] = ids[j]}."""
    tok = ids[j]
    lo = max(0, t - WIN)
    n = 0
    for k in range(lo, t + 1):
        if k != j and ids[k] == tok:
            n += 1
    return n


def _rng_for(doc, j, salt=""):
    key = zlib.crc32(f"{doc}|{j}{salt}".encode("utf-8")) % 100003
    return np.random.default_rng(SEED + key)


def pick_substitute(ids, t, j, doc_id):
    """ТЗ §2 ЕДИНАЯ формула: j' != ids[j], bucket(cnt_t(j')) == bucket(cnt_t(ids[j])),
    кандидаты из ids[0..t]. None => no_bucket_substitute."""
    cm = cnt_t_map(ids, t)
    tok = ids[j]
    b = bucket(cm[tok])
    cand = sorted({v for v, c in cm.items() if v != tok and bucket(c) == b})
    if not cand:
        return None
    rng = _rng_for(doc_id, j)
    return cand[int(rng.integers(len(cand)))]


def pick_swap_k(ids, t, j, doc_id):
    """ТЗ §2 N3: ближайшая позиция > j с тем же bucket; иначе ближайшая < j.
    None => infeasible."""
    cm = cnt_t_map(ids, t)
    b = bucket(cm[ids[j]])
    for pos in range(j + 1, t + 1):
        if bucket(cm[ids[pos]]) == b:
            return pos
    for pos in range(j - 1, -1, -1):
        if bucket(cm[ids[pos]]) == b:
            return pos
    return None


def pick_n2(ids, t, j, doc_id, vocab_size):
    """ТЗ §2 N2: случайный id словаря, assert j' not in C_t и j' != ids[j]."""
    visible = set(ids[: t + 1])
    rng = _rng_for(doc_id, j, salt="|n2")
    while True:
        v = int(rng.integers(vocab_size))
        if v != ids[j] and v not in visible:
            return v


def bag_ce(ids, t, j, jp, y, cnt_map):
    """ТЗ §2 N1 (model-free): p_bag(id) = (cnt_t[id]+0.5)/(t+1+0.5*V_t), V_t до замены.
    inf_bag = ce_bag0 - ce_bag_j."""
    V_t = len(cnt_map)  # distinct id in C_t (заморожено до замены)
    denom = t + 1 + 0.5 * V_t
    cnt0 = dict(cnt_map)
    # замена: ids[j] -> jp (jp в C_t по построению main/IDREM; для N2-варианта не вызывается)
    cnt1 = dict(cnt0)
    cnt1[ids[j]] = cnt1.get(ids[j], 0) - 1
    if cnt1[ids[j]] == 0:
        del cnt1[ids[j]]
    cnt1[jp] = cnt1.get(jp, 0) + 1
    p0 = (cnt0.get(y, 0) + 0.5) / denom
    p1 = (cnt1.get(y, 0) + 0.5) / denom
    return -math.log(p0) - (-math.log(p1))


# --- torch-слой ---------------------------------------------------------------
def make_model(model_key, dtype, device):
    import torch
    from transformers import AutoModelForCausalLM

    repo, _tag = REPOS[model_key]
    m = AutoModelForCausalLM.from_pretrained(
        repo, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    m.eval()
    return m, torch


def forward_ce_kl(model, torch, ids, t, device):
    """Один forward без батчинга/padding. Возвращает (ce_nat, logp_vec) в позиции t
    (логиты позиции t предсказывают ids[t+1])."""
    import torch as _torch
    x = _torch.tensor([ids], dtype=_torch.long, device=device)
    with _torch.no_grad():
        out = model(x)
    logits = out.logits[0, t]
    logp = _torch.log_softmax(logits.float(), dim=-1)
    ce = float(-logp[int(ids[t + 1])])
    return ce, logp


def kl_div(p0_logp, pj_logp, torch):
    """KL(p0 || pj), нат; p*_logp — векторы log_softmax."""
    p0 = torch.exp(p0_logp)
    return float(torch.sum(p0 * (p0_logp - pj_logp)).item())


# --- измерения ----------------------------------------------------------------
def measure_doc(model, torch, tk, ids, doc_id, device, T, log):
    """Возвращает list измерений (dict) для одного документа."""
    vocab_size = tk.vocab_size
    meas = []
    for t in TGRID:
        if t + 1 >= T:  # per-t гейт (ТЗ §1)
            log(f"  doc{doc_id} t={t}: SKIP t+1>=T (per-t гейт)")
            continue
        cm = cnt_t_map(ids, t)
        y = ids[t + 1]
        t0 = time.time()
        ce0, logp0 = forward_ce_kl(model, torch, ids, t, device)
        # N0/G3: повторный forward того же базового входа (ТЗ §6: один forward — G1 и G3)
        ce0_id, _ = forward_ce_kl(model, torch, ids, t, device)
        identity_dev = abs(ce0 - ce0_id)
        if identity_dev != 0.0:  # битово (fp32)
            raise RuntimeError(f"G1/G3: identity_dev={identity_dev!r} != 0 (doc{doc_id}, t={t})")
        base_wall = time.time() - t0
        log(f"  doc{doc_id} t={t}: ce0={ce0:.6f} identity_dev=0.0 (G1/G3 ok) base_wall={base_wall:.2f}s")
        for d in DGRID:
            j = t + 1 - d
            if j < 0:
                continue
            tok = ids[j]
            r = resid_of(ids, t, j)
            w = "high" if r >= 1 else "low"
            cnt = cm[tok]
            b = bucket(cnt)
            cell = {"doc": doc_id, "t": t, "d": d, "j": j, "tok": int(tok), "y": int(y),
                    "w": w, "resid": int(r), "cnt_t": int(cnt), "bucket": b,
                    "ce0": float(ce0)}
            # --- main: j' по ЕДИНОЙ формуле
            jp = pick_substitute(ids, t, j, doc_id)
            if jp is None:
                cell["flag"] = "no_bucket_substitute"
                meas.append(cell)
                log(f"    d={d}: no_bucket_substitute")
                continue
            cell["jp"] = int(jp)
            cell["cnt_jp"] = int(cm.get(jp, 0))  # для cnt_drift (ТЗ §7.3, NEW-NOTE-1 R4)
            assert jp != tok, "G2: j' == ids[j]"
            assert bucket(cm.get(jp, 0)) == b, f"G2: bucket(j') != bucket(ids[j]) (doc{doc_id} t={t} d={d})"
            # main forward
            ids_main = list(ids[: t + 1])
            ids_main[j] = jp
            ids_main = ids_main + list(ids[t + 1:])
            ce_main, logp_main = forward_ce_kl(model, torch, ids_main, t, device)
            cell["inf_main"] = float(ce0 - ce_main)
            cell["kl_main"] = kl_div(logp0, logp_main, torch)
            # --- IDREM: все вхождения tok в C_t -> jp
            ids_idrem = list(ids)
            for k in range(t + 1):
                if ids[k] == tok:
                    ids_idrem[k] = jp
            ce_idrem, logp_idrem = forward_ce_kl(model, torch, ids_idrem, t, device)
            cell["inf_idrem"] = float(ce0 - ce_idrem)
            # --- N2: случайный id словаря (не из C_t)
            jp2 = pick_n2(ids, t, j, doc_id, vocab_size)
            assert jp2 not in cm, "G2(N2): j' в C_t"
            ids_n2 = list(ids[: t + 1])
            ids_n2[j] = jp2
            ids_n2 = ids_n2 + list(ids[t + 1:])
            ce_n2, logp_n2 = forward_ce_kl(model, torch, ids_n2, t, device)
            cell["inf_n2"] = float(ce0 - ce_n2)
            # --- N3: swap j <-> k
            k = pick_swap_k(ids, t, j, doc_id)
            if k is None:
                cell["flag_n3"] = "infeasible"
            elif ids[k] == tok:
                cell["flag_n3"] = "noop_swap"
                cell["inf_n3"] = 0.0
                cell["k"] = k
            else:
                cell["k"] = k
                ids_swap = list(ids[: t + 1])
                ids_swap[j], ids_swap[k] = ids_swap[k], ids_swap[j]
                ids_swap = ids_swap + list(ids[t + 1:])
                ce_swap, logp_swap = forward_ce_kl(model, torch, ids_swap, t, device)
                cell["inf_n3"] = float(ce0 - ce_swap)
                cell["kl_n3"] = kl_div(logp0, logp_swap, torch)
            # --- N1: model-free bag
            cell["inf_bag"] = float(bag_ce(ids, t, j, jp, y, cm))
            meas.append(cell)
            log(f"    d={d}: j={j} w={w} resid={r} cnt={cnt}({b}) inf_main={cell['inf_main']:+.5f} "
                f"inf_idrem={cell['inf_idrem']:+.5f} inf_n2={cell['inf_n2']:+.5f} "
                f"inf_n3={cell.get('inf_n3', float('nan')):+.5f} inf_bag={cell['inf_bag']:+.5f}")
    return meas


# --- статистика (ТЗ §5) --------------------------------------------------------
def _exact_wilcoxon(diffs):
    """Точный двухсторонний Wilcoxon signed-rank (R-конвенция: p = #{|W+ − E| >= |w_obs − E|}/2^n,
    n <= 8 => перечисление). Нули исключаются (n уменьшается, публикуется)."""
    nz = [d for d in diffs if d != 0.0]
    n_zero = len(diffs) - len(nz)
    n = len(nz)
    if n == 0:
        return 1.0, 0, n_zero
    abs_vals = sorted(abs(d) for d in nz)
    # ранги по |d| (связки — средний ранг)
    ranks = []
    for d in nz:
        a = abs(d)
        lo = sum(1 for x in abs_vals if x < a)
        hi = sum(1 for x in abs_vals if x <= a)
        ranks.append((lo + hi + 1) / 2.0)
    from itertools import product
    w_obs = sum(r for r, d in zip(ranks, nz) if d > 0)
    e_obs = sum(ranks) / 2.0
    cnt = 0
    total = 0
    for signs in product((0, 1), repeat=n):
        w = sum(r for r, s in zip(ranks, signs) if s == 1)
        total += 1
        if abs(w - e_obs) >= abs(w_obs - e_obs) - 1e-12:
            cnt += 1
    return min(cnt / total, 1.0), n, n_zero


def _spearman_exact_p(d_vals, m_vals):
    """Точный двусторонний permutation p для Spearman (n=6: 720 перестановок)."""
    from itertools import permutations

    def _ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for q in range(i, j + 1):
                r[order[q]] = avg
            i = j + 1
        return r

    def _rho(a, b):
        ra, rb = _ranks(a), _ranks(b)
        ma, mb = np.mean(ra), np.mean(rb)
        num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(len(ra)))
        den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((x - mb) ** 2 for x in rb))
        return 0.0 if den == 0 else num / den

    n = len(d_vals)
    rho_obs = _rho(d_vals, m_vals)
    cnt = 0
    tot = 0
    for perm in permutations(range(n)):
        rp = [m_vals[perm[i]] for i in range(n)]
        if abs(_rho(d_vals, rp)) >= abs(rho_obs) - 1e-12:
            cnt += 1
        tot += 1
    return rho_obs, cnt / tot


def global_sign_perm_test(units, docs_list):
    """ТЗ §5: S = sum_{units} delta/m_d; шаблоны 2^n_docs (знак всех Δ одного док);
    точный двухсторонний p. units: list((doc, d, delta, m_d))."""
    n_docs = len(docs_list)
    doc_idx = {d: i for i, d in enumerate(docs_list)}
    vals = [u[2] / u[3] for u in units]
    doc_sum = [0.0] * n_docs
    for (doc, _, _, _), v in zip(units, vals):
        doc_sum[doc_idx[doc]] += v
    signs = np.array([[(1.0 if ((mask >> i) & 1) == 0 else -1.0)
                       for mask in range(1 << n_docs)] for i in range(n_docs)], dtype=np.float64)
    # строки i: 1024 знаков документа i; S_t = doc_sum @ signs
    S_all = signs.T @ np.array(doc_sum)
    S_obs = float(S_all[0])
    p = float(np.mean(np.abs(S_all) >= abs(S_obs) - 1e-12))
    return S_obs, p, 1 << n_docs


def coef_mde(n):
    from scipy import stats
    c = float((stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) / math.sqrt(n))
    assert n in COEF_FROZEN and abs(c - COEF_FROZEN[n]) < 1e-4, \
        f"coef({n})={c} != замороженного {COEF_FROZEN[n]} (ТЗ §5)"
    return c


def mc_mde_global(sd_d, m_d, main_units, docs_list, B=B_MC, seed=SEED_MC):
    """ТЗ §5 (полная спецификация): delta_k = k*0.01*sd_pooled, k=1..300;
    eps ~ N(0, sd_d[d]); S = Σ (delta+eps)/m_d[unit] — тот же стандартизованный
    статистик, что в основном тесте (m_d — median|inf|(d) пилота, заморожено);
    независимость (doc,d); мощность p_global-теста при 0.05.
    main_units: list((doc, d)) — структура пар main (факт по пулу)."""
    rng = np.random.default_rng(seed)
    sd_pooled = float(np.mean([sd_d[d] for _, d in main_units]))
    if sd_pooled == 0.0:  # нулевая дисперсия => бесконечное разрешение
        return 0.0, 0.0, []

    n_docs = len(docs_list)
    signs = np.array([(1.0 if ((mask >> i) & 1) == 0 else -1.0)
                      for mask in range(1 << n_docs) for i in range(n_docs)],
                     dtype=np.float64).reshape(1 << n_docs, n_docs)
    doc_idx = {d: i for i, d in enumerate(docs_list)}
    unit_doc = [doc_idx[u[0]] for u in main_units]
    unit_d = [u[1] for u in main_units]
    M = np.zeros((n_docs, len(main_units)))
    for i, (di, d) in enumerate(zip(unit_doc, unit_d)):
        M[di, i] = 1.0
    grid = []
    for k in range(1, 301):
        delta = k * 0.01 * sd_pooled
        rejections = 0
        for _ in range(B):
            eps = rng.normal(0.0, 1.0, size=len(main_units))
            eps = [eps[i] * sd_d[unit_d[i]] for i in range(len(main_units))]
            m_unit = [m_d[unit_d[i]] if m_d[unit_d[i]] > 0 else 1.0 for i in range(len(main_units))]
            val = np.array([(delta + eps[i]) / m_unit[i] for i in range(len(main_units))])
            doc_sum = M @ val
            S_all = signs @ doc_sum
            S_obs = S_all[0]
            p = float(np.mean(np.abs(S_all) >= abs(S_obs) - 1e-12))
            if p < ALPHA:
                rejections += 1
        grid.append((k, delta, rejections / B))
    mde = None
    for k, delta, power in grid:
        if power >= 0.80:
            mde = delta
            break
    return mde, sd_pooled, grid


def analyze(meas, docs_list, mde_global=None, is_pilot=False, log=print, mc_units=None):
    """ТЗ §5: все величины + вердикт (main) / шкала (pilot)."""
    # n_pair по d (факт)
    pair_docs = {d: set() for d in DGRID}
    per_doc_d = defaultdict(dict)  # (doc, d) -> {"high": [...], "low": [...]}
    for m in meas:
        if "inf_main" not in m:
            continue
        per_doc_d[(m["doc"], m["d"])].setdefault(m["w"], []).append(m["inf_main"])
    # пара: док дал и high, и low (ТЗ §3)
    for (doc, d), arms in per_doc_d.items():
        if "high" in arms and "low" in arms:
            pair_docs[d].add(doc)
    n_pair = {d: len(pair_docs[d]) for d in DGRID}
    # Δ_{doc,d}
    delta_units = []
    for (doc, d), arms in sorted(per_doc_d.items()):
        if "high" not in arms or "low" not in arms:
            continue
        dh = float(np.median(arms["high"]))
        dl = float(np.median(arms["low"]))
        delta_units.append({"doc": doc, "d": d, "delta": dh - dl,
                            "n_t_high": len(arms["high"]), "n_t_low": len(arms["low"]),
                            "med_high": dh, "med_low": dl})
    # median|inf|(d) — по ВСЕМ ok-измерениям d (обе руки, все доки, все t) (ТЗ §5)
    absinf = {d: [abs(m["inf_main"]) for m in meas if m["d"] == d and "inf_main" in m] for d in DGRID}
    med_abs = {d: (float(np.median(v)) if v else 0.0) for d, v in absinf.items()}
    tested = [d for d in DGRID if n_pair[d] >= 3]
    # Δ_w(d), r_d, per-d Wilcoxon (дескриптор), mde_80(d)
    per_d = {}
    for d in DGRID:
        du = [u for u in delta_units if u["d"] == d]
        if not du:
            per_d[d] = {"n_pair": 0, "testable": False}
            continue
        deltas = [u["delta"] for u in du]
        dw = float(np.median(deltas))
        r_d = dw / med_abs[d] if med_abs[d] > 0 else 0.0
        p_w, n_used, n_zero = _exact_wilcoxon(deltas)
        sd = float(np.std(deltas, ddof=1)) if len(deltas) >= 2 else None
        mde_d = None
        if sd is not None and len(deltas) in COEF_FROZEN:
            mde_d = coef_mde(len(deltas)) * sd / math.sqrt(len(deltas))
        per_d[d] = {"n_pair": n_pair[d], "testable": n_pair[d] >= 3,
                    "delta_w": dw, "r_d": r_d, "wilcoxon_p_desc": p_w,
                    "wilcoxon_n_used": n_used, "wilcoxon_n_zero": n_zero,
                    "sd": sd, "mde_80": mde_d,
                    "n_t_per_cell": [(u["n_t_high"], u["n_t_low"]) for u in du],
                    "medians_doc": [{"doc": u["doc"], "med_high": u["med_high"],
                                     "med_low": u["med_low"], "delta": u["delta"]} for u in du]}
    # глобальный тест
    units = [(u["doc"], u["d"], u["delta"], med_abs[u["d"]]) for u in delta_units]
    S_obs, p_global, n_templates = global_sign_perm_test(units, docs_list) if units else (0.0, 1.0, 1)
    med_delta_all = float(np.median([u["delta"] for u in delta_units])) if delta_units else 0.0
    # убывание: все 6 d (ТЗ §5)
    d_vals = [d for d in DGRID if med_abs[d] > 0]
    rho, p_decay = (_spearman_exact_p([float(d) for d in d_vals], [med_abs[d] for d in d_vals])
                    if len(d_vals) >= 5 else (0.0, 1.0))
    # G4-дескриптор (ТЗ §4/§6): cnt_t и resid по рукам по d
    g4 = {}
    for d in DGRID:
        rows = [m for m in meas if m["d"] == d and "inf_main" in m]
        if not rows:
            g4[d] = None
            continue
        hi = [m for m in rows if m["w"] == "high"]
        lo = [m for m in rows if m["w"] == "low"]
        g4[d] = {"high": {"n": len(hi), "med_cnt": float(np.median([m["cnt_t"] for m in hi])) if hi else None,
                          "mean_resid": float(np.mean([m["resid"] for m in hi])) if hi else None},
                 "low": {"n": len(lo), "med_cnt": float(np.median([m["cnt_t"] for m in lo])) if lo else None,
                         "mean_resid": float(np.mean([m["resid"] for m in lo])) if lo else None}}
    out = {"n_docs": len(docs_list), "docs": list(docs_list),
           "n_measurements": len([m for m in meas if "inf_main" in m]),
           "n_pair": n_pair, "tested": tested, "n_tested": len(tested),
           "med_abs_inf": {str(d): med_abs[d] for d in DGRID},
           "per_d": {str(d): per_d[d] for d in DGRID},
           "delta_units": delta_units,
           "S_obs": S_obs, "p_global": p_global, "n_templates": n_templates,
           "median_delta_all": med_delta_all,
           "rho_decay": rho, "p_decay": p_decay,
           "g4_balance_desc": {str(d): g4[d] for d in DGRID}}
    # --- пилот: sd/mde-проекции + MC
    if is_pilot:
        sd_d = {}
        for d in DGRID:
            du = [u["delta"] for u in delta_units if u["d"] == d]
            sd_d[d] = float(np.std(du, ddof=1)) if len(du) >= 2 else None
        n_pairs_pilot = len(delta_units)
        # ТЗ §5 (NEW-MINOR-6 R4): sd_pooled — ОДНО определение: pooled по d ∈ {4,8,16,32}
        # (9 клеток, где n_pair_pilot >= 2); sd_pooled_pilot (11 клеток) — дескриптор, в MC не участвует
        deltas_9 = [u["delta"] for u in delta_units if u["d"] in (4, 8, 16, 32)]
        sd_pooled = float(np.std(deltas_9, ddof=1)) if len(deltas_9) >= 2 else None
        sd_pooled_pilot = float(np.std([u["delta"] for u in delta_units], ddof=1)) if n_pairs_pilot >= 2 else None
        out["pilot"] = {
            "n_pair_pilot": n_pair, "n_pairs_pilot": n_pairs_pilot,
            "sd_d": {str(d): sd_d[d] for d in DGRID},
            "sd_pooled": sd_pooled,
            "sd_pooled_pilot_desc": sd_pooled_pilot,
            "floor_scale_desc": {str(d): med_abs[d] for d in DGRID},
            "k_frozen": K_FLOOR,
        }
        # структура main по пулу (model-free; ТЗ §5): факт из пула (доки × d),
        # per-d суммы assert-проверяются в s11_pool_structure (NPAIR_MAIN)
        if mc_units is None:
            raise ValueError("pilot: mc_units обязателен (структура main из пула)")
        sd_for_mc = {d: (sd_d[d] if sd_d[d] is not None else
                         (sd_pooled if sd_pooled is not None else 1.0)) for d in DGRID}
        mde_global, sd_pooled_mc, mc_grid = mc_mde_global(sd_for_mc, med_abs, mc_units,
                                                          list(MAIN_DOCS), B=B_MC)
        out["pilot"]["mde_global"] = mde_global
        out["pilot"]["mde_global_sd_pooled"] = sd_pooled_mc
        out["pilot"]["mde_global_grid_coarse"] = [(k, dl, pw) for (k, dl, pw) in mc_grid
                                                  if k % 25 == 0]
        out["verdict"] = "pilot_no_verdict"
    else:
        # --- вердикт (ТЗ §5)
        n_t = len(tested)
        n_req = max(4, math.ceil(2 / 3 * n_t))
        pos_ok = [d for d in tested if per_d[d]["r_d"] >= K_FLOOR]
        neg_ok = [d for d in tested if per_d[d]["r_d"] <= -K_FLOOR]
        all_pos = all(per_d[d]["r_d"] >= 0 for d in tested) if tested else False
        all_neg = all(per_d[d]["r_d"] <= 0 for d in tested) if tested else False
        decay_ok = (rho < 0 and p_decay < ALPHA)
        floor_min = min(K_FLOOR * med_abs[d] for d in DGRID if med_abs[d] > 0)
        reasons = []
        if p_global < ALPHA and med_delta_all >= 0 and n_t >= 5 and len(pos_ok) >= n_req \
                and all_pos and decay_ok:
            verdict = "YES"
        elif p_global < ALPHA and med_delta_all <= 0 and n_t >= 5 and len(neg_ok) >= n_req \
                and all_neg and decay_ok:
            verdict = "YES_NEG"
        elif (p_global >= ALPHA and all(abs(per_d[d]["r_d"]) < K_FLOOR for d in tested)
              and mde_global is not None and mde_global <= floor_min):
            verdict = "NO"
        else:
            verdict = "UNDETERMINED"
            if p_global >= ALPHA:
                reasons.append("p_global >= 0.05")
            if n_t < 5:
                reasons.append(f"|tested| = {n_t} < 5")
            if verdict in ("UNDETERMINED",):
                if p_global < ALPHA and med_delta_all >= 0:
                    if len(pos_ok) < n_req:
                        reasons.append(f"r_d >= 0.1: {len(pos_ok)}/{n_req} required")
                    if not all_pos:
                        reasons.append("r_d < 0 на некоторых tested d (смешанные знаки)")
                    if not decay_ok:
                        reasons.append(f"убывание: rho={rho:.4f}, p={p_decay:.4f}")
                elif p_global < ALPHA and med_delta_all <= 0:
                    if len(neg_ok) < n_req:
                        reasons.append(f"r_d <= -0.1: {len(neg_ok)}/{n_req} required")
                    if not all_neg:
                        reasons.append("r_d > 0 на некоторых tested d (смешанные знаки)")
                    if not decay_ok:
                        reasons.append(f"убывание: rho={rho:.4f}, p={p_decay:.4f}")
        out["verdict"] = verdict
        out["verdict_reason"] = "; ".join(reasons) if reasons else "rule satisfied"
        out["mde_global"] = mde_global
    # G6 (ТЗ §6): median|inf|(d=1) >= 3·median|inf|(d=32) — проверяется и в пилоте
    # (ранний abort), и на основном; провал = INSTRUMENT_DEFECT (заменяет вердикт)
    g6_ok = float(med_abs[DGRID[0]]) >= 3.0 * float(med_abs[DGRID[-1]])
    out["g6_decay_ok"] = bool(g6_ok)
    if not g6_ok:
        out["verdict"] = "INSTRUMENT_DEFECT"
        out["verdict_reason"] = (f"G6_decay: median|inf|({DGRID[0]})={med_abs[DGRID[0]]} < 3*median|inf|({DGRID[-1]})={3.0*med_abs[DGRID[-1]]}")
    return out


# --- trackio -------------------------------------------------------------------
def trackio_init(run_name, config):
    try:
        import trackio as tk
        tk.init(project="prism", run_name=run_name)
        tk.config(**{k: v for k, v in config.items()})
        tk.log({}, step=0.0)
        return tk
    except Exception as e:
        print(f"[trackio] init failed: {e}", file=sys.stderr)
        return None


def trackio_point(tk, payload, step):
    if tk is not None:
        try:
            tk.log(payload, step=step)
        except Exception as e:
            print(f"[trackio] log failed: {e}", file=sys.stderr)


def trackio_finish(tk, step, status):
    if tk is not None:
        try:
            tk.log({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": status}, step=step)
            tk.finish()
        except Exception as e:
            print(f"[trackio] finish failed: {e}", file=sys.stderr)


# --- прогон --------------------------------------------------------------------
def run(args, log):
    import torch
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    t_start = time.time()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")

    # G7: штампы ДО загрузки модели (ТЗ §6)
    tz_path = f"{args.repo_root}/{TZ_REL}"
    start_stamp = {
        "tz_sha256": sha256_file(tz_path),
        "tz_mtime": os.path.getmtime(tz_path),
        "git_head": __import__("subprocess").run(["git", "rev-parse", "HEAD"], cwd=args.repo_root,
                                                 capture_output=True, text=True).stdout.strip(),
        "git_dirty": __import__("subprocess").run(["git", "status", "--porcelain"], cwd=args.repo_root,
                                                  capture_output=True, text=True).stdout.strip()[:2000],
    }
    log(f"start_stamp (G7, до модели): {json.dumps(start_stamp)}")

    from s11_pool_structure import load_pool
    texts = load_pool(args.repo_root)  # G8: sha внутри load_pool; порядок = JSON
    log(f"G8 ok: pool sha={POOL_SHA[:16]}..., n_docs_pool={len(texts)}")

    from s11_pool_structure import compute_structure
    units_main, per_d_main, T_main = compute_structure(texts, list(MAIN_DOCS))
    assert per_d_main == NPAIR_MAIN, f"n_pair main struct != ТЗ: {per_d_main}"
    log(f"structure main: {per_d_main} (== ТЗ NPAIR_MAIN)")

    model, torch = make_model(args.model, dtype, device)
    tk = AutoTokenizerSafe(args.model)
    vocab_size = tk.vocab_size
    args.tkio = None  # для main(): trackio-finish при crash

    docs = list(PILOT_DOCS) if args.mode == "pilot" else list(MAIN_DOCS)
    log(f"mode={args.mode} model={args.model} dtype={args.dtype} docs={docs} vocab={vocab_size}")

    tkio = trackio_init(
        f"expS11_v3_influence_{args.mode}_r3",
        {"started_at": started_at, "revision": "r3",
         "script_sha": sha256_file(__file__)[:16], "seed": SEED, "device": str(device),
         "model": args.model, "pool_sha256": POOL_SHA, "mode": args.mode,
         "log": args.log},
    )
    trackio_point(tkio, {"stage": "data", "stage_s": time.time() - t_start}, time.time() - t_start)
    args.tkio = tkio

    meas_all = []
    walls = []
    for doc_id in docs:
        ids = tk(texts[doc_id], add_special_tokens=False)["input_ids"]
        T = len(ids)
        log(f"doc{doc_id}: T={T}")
        # per-t гейт: t+1 <= T-1 для каждого t в TGRID (TЗ §1)
        for t in TGRID:
            if t + 1 >= T:
                raise SystemExit(f"SYSTEM_ERROR: per-t гейт нарушен (doc{doc_id}, t={t}, T={T})")
        m0 = time.time()
        meas = measure_doc(model, torch, tk, ids, doc_id, device, T, log)
        walls.append((time.time() - m0) / max(1, sum(1 for _ in DGRID) * 3 + 2))
        meas_all.extend(meas)
        trackio_point(tkio, {"stage": f"doc{doc_id}", "stage_s": time.time() - t_start},
                      time.time() - t_start)

    # Г6-ранний abort (ТЗ §8): по ВСЕМ 4 документам пилота (до MC/claim)
    if args.mode == "pilot":
        g6_early = analyze(meas_all, docs, is_pilot=False, log=lambda m: None)
        if not g6_early["g6_decay_ok"]:
            log(f"EARLY ABORT (G6, 4 дока пилота): median|inf|(d=1)={g6_early['med_abs_inf']['1']} "
                f"< 3*median|inf|(d=32)={3.0 * g6_early['med_abs_inf']['32']:.4f}")
            dump_early_stop(tkio, t_start, "G6_early_abort_pilot")
            raise SystemExit(2)

    trackio_point(tkio, {"stage": "analysis", "stage_s": time.time() - t_start}, time.time() - t_start)
    mde_global = None
    if args.mode == "main" and args.mde_global is not None:
        mde_global = args.mde_global
    result = analyze(meas_all, docs, mde_global=mde_global, is_pilot=(args.mode == "pilot"),
                     log=log, mc_units=units_main)
    # claim-поля (ТЗ §7.3, AGENTS п.10: машина версионируется)
    result["machine"] = "s11_v3_influence"
    result["machine_subrevision"] = "r3"
    result["seed"] = SEED
    result["seed_mc"] = SEED_MC
    result["limits"] = LIMITS
    # cnt_drift (NEW-NOTE-1 R4): распределение |cnt_t(j') - cnt_t(ids[j])| по main/IDREM
    drifts = [abs(m["cnt_jp"] - m["cnt_t"]) for m in meas_all
              if "cnt_jp" in m and m.get("inf_main") is not None]
    result["cnt_drift"] = {str(k): int(np.sum(np.array(drifts) == k)) for k in sorted(set(drifts))} if drifts else {}
    result["wall_per_forward"] = float(np.mean(walls)) if walls else None
    result["duration_s"] = time.time() - t_start
    result["device"] = str(device)
    result["model"] = args.model
    result["dtype"] = str(dtype)
    result["T_per_doc"] = {str(d): len(tk(texts[d], add_special_tokens=False)["input_ids"]) for d in docs}
    g6_ok = bool(result.get("g6_decay_ok", False))
    result["gates"] = {
        "G1_identity": True,  # assert в measure_doc (иначе raise)
        "G2_geometry": True,  # assert в measure_doc
        "G3_determinism": True,  # тот же N0-forward (ТЗ §6, NEW-MINOR-11)
        "G4_balance": "descriptor",  # числа в g4_balance_desc (не останавливает)
        "G5_resolution": (mde_global is not None and
                          mde_global <= min(K_FLOOR * float(v) for v in result["med_abs_inf"].values()
                                            if float(v) > 0)) if args.mode == "main" else None,
        "G6_decay": bool(g6_ok),
        "G7_provenance": "pending_end_check",
        "G8_order": True,
    }
    # G7 финальная проверка
    tz_sha_end = sha256_file(tz_path)
    g7_ok = (tz_sha_end == start_stamp["tz_sha256"])
    result["gates"]["G7_provenance"] = bool(g7_ok)
    result["start"] = start_stamp
    if not g7_ok:
        result["verdict"] = "SYSTEM_ERROR"
        result["verdict_reason"] = "G7: tz sha изменился между штампом и claim"

    # --- артефакты (ТЗ §7)
    from tools.artifact_io import dump_json_atomic
    os.makedirs(f"{args.repo_root}/results/S11", exist_ok=True)
    if args.mode == "pilot":
        claim_path = f"{args.repo_root}/results/S11/s11_v3_pilot_claim.json"
        claim = {k: v for k, v in result.items()}
        dump_json_atomic(claim_path, claim, allow_nan=False)
        log(f"pilot claim: {claim_path} (sha256_16 {sha256_file(claim_path)[:16]})")
    else:
        # profiles: все измерения (для reanalyze)
        prof_path = f"{args.repo_root}/results/S11/s11_v3_main_profiles.json"
        dump_json_atomic(prof_path, {"measurements": meas_all, "docs": docs,
                                     "t_grid": list(TGRID), "d_grid": list(DGRID),
                                     "seed": SEED, "pool_sha256": POOL_SHA}, allow_nan=False)
        log(f"profiles: {prof_path} (sha256_16 {sha256_file(prof_path)[:16]})")
        claim_path = f"{args.repo_root}/results/S11/s11_v3_main_claim.json"
        dump_json_atomic(claim_path, result, allow_nan=False)
        log(f"main claim: {claim_path} (sha256_16 {sha256_file(claim_path)[:16]})")

    log(f"verdict: {result['verdict']} ({result.get('verdict_reason', '')})")
    log(f"p_global={result['p_global']:.6f} S={result['S_obs']:.5f} med_delta={result['median_delta_all']:.5f}")
    log(f"rho_decay={result['rho_decay']:.4f} p_decay={result['p_decay']:.4f}")
    log(f"wall_per_forward={result['wall_per_forward']:.3f}s duration={result['duration_s']:.1f}s")
    log(f"S11_V3_{'PILOT' if args.mode == 'pilot' else 'MAIN'}_DONE")
    trackio_finish(tkio, time.time() - t_start, "ok")
    return result


def dump_early_stop(tkio, t_start, reason):
    try:
        trackio_finish(tkio, time.time() - t_start, f"interrupted_{reason}")
    except Exception as e:
        print(f"[trackio] early-stop finish failed: {e}", file=sys.stderr)


def AutoTokenizerSafe(model_key):
    from transformers import AutoTokenizer
    repo, _tag = REPOS[model_key]
    return AutoTokenizer.from_pretrained(repo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "main"], required=True)
    ap.add_argument("--model", choices=["gpt2", "smol"], default="gpt2")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--repo_root", default=os.getcwd())
    ap.add_argument("--log", default=None)
    ap.add_argument("--mde_global", type=float, default=None,
                    help="main: mde_global из пилот-claim (заморожено)")
    args = ap.parse_args()
    log_path = args.log or f"{args.repo_root}/logs/S11/s11_v3_{args.mode}_{args.model}_{args.dtype}.log"
    args.log = log_path
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    lf = open(log_path, "a", buffering=1)
    def log(msg):
        return (lf.write(f"{time.strftime('%H:%M:%S')} {msg}\n"), lf.flush())
    try:
        run(args, log)
        _status = "ok"
    except SystemExit:
        _status = "interrupted"
        raise
    except Exception as e:
        log(f"CRASH: {type(e).__name__}: {e}")
        _status = "crash"
        if getattr(args, "tkio", None) is not None:
            try:
                trackio_finish(args.tkio, 0.0, "crash")
            except Exception:
                pass
        raise
    finally:
        lf.close()


if __name__ == "__main__":
    main()

"""S11 v2 — зонд предпосылки: даёт ли контент-манипуляция при ТОЖДЕСТВЕННОЙ геометрии
измеримый сигнал в φ, если модель заменить нулём «мешок эмбеддингов» (0 форвардов).

Зачем: docs/dynamic/S11_INSTRUMENT_V2_DESIGN.md §2 ссылается на этот файл как на источник
чисел. Первый прогон зонда шёл ad-hoc из /tmp и утрачен — этот файл его ВОССТАНАВЛИВАЕТ
(числа в §2 дизайна, снятые с утраченного прогона, помечены как «перемерено» в §2.1).

Конструкция (модель-free нуль, геометрия фиксирована байт-в-байт между плечами):
  носитель 4 ключа, смещения {i-1, i-2, i-3, i-4} (как perm_w4 в r2c);
  h_i = Σ_a E[x_{i-a}]  — сумма эмбеддингов видимых слотов (attention нет вообще).
  S0    : фактические токены.
  S_perm: те же 4 токена переставлены между слотами → сумма инвариантна (коммутативность
          сложения) ⇒ Δφ ≡ 0 по построению: нуль-гейт для этого плеча вырожден.
  S_sw : контент слота i-2 заменён токеном с той же абсолютной позиции i-2 другого дока
          того же жанра (одна и та же геометрия, другой контент).
  S_rand: в слот i-2 подставлен случайный токен корпуса.
φ считается phi_lib.phi_of_hidden на строках начиная с ROWMIN (как в пилоте r2c).

Запуск: PRISM_KAGGLE_ROOT=/tmp/s11aud python experiments/_audit_checks/s11_v2_premise_probe.py
Стоимость: секунды (только эмбеддинг-таблица gpt2, без форвардов).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phi_lib  # noqa: E402  (импорт имеет side effect makedirs(OUT))

MAXLEN = phi_lib.MAXLEN
KMAX = 10
ROWMIN = 4                      # max(смещений) = 4
OFFSETS = (1, 2, 3, 4)          # носитель perm_w4
SW_SLOT = 2                     # какой слот подменяем (как в S_sw дизайна)
N_DOCS = 8


def bag(E, ids, offsets=OFFSETS):
    """h_i = Σ_{a∈offsets} E[x_{i-a}], i от max(offsets) до T-1. [T-|off|, D]"""
    T = len(ids)
    lo = max(offsets)
    idx = np.arange(lo, T)
    acc = np.zeros((len(idx), E.shape[1]), dtype=np.float32)
    for a in offsets:
        acc += E[ids[idx - a]]
    return acc


def bag_with_slot(E, ids, swap_ids, offsets=OFFSETS, slot=SW_SLOT):
    """То же, но контент слота `slot` берётся из swap_ids на той же абсолютной позиции."""
    T = len(ids)
    lo = max(offsets)
    idx = np.arange(lo, T)
    acc = np.zeros((len(idx), E.shape[1]), dtype=np.float32)
    for a in offsets:
        if a == slot:
            acc += E[swap_ids[idx - a]]
        else:
            acc += E[ids[idx - a]]
    return acc


def perm_slots(n_slots, rng):
    return rng.permutation(n_slots)


def bag_permuted(E, ids, order, offsets=OFFSETS):
    """Переставить контент слотов: слот j получает токен слота order[j]. Сумма та же."""
    T = len(ids)
    lo = max(offsets)
    idx = np.arange(lo, T)
    acc = np.zeros((len(idx), E.shape[1]), dtype=np.float32)
    per_slot = [E[ids[idx - a]] for a in offsets]
    for j, src in enumerate(order):
        acc += per_slot[src]
    return acc


def phi_tail(H):
    v = phi_lib.phi_of_hidden(H[ROWMIN:], kmax=KMAX)
    return v["phi"]


def main():
    model, tok = phi_lib.load_model("gpt2", dtype="float32", dev="cpu")
    E = model.get_input_embeddings().weight.detach().cpu().numpy().astype(np.float32)
    names = list(phi_lib.TEXTS)[:N_DOCS]
    texts = [phi_lib.TEXTS[n] for n in names]
    ids_all = [phi_lib.tokens_of(tok, t, MAXLEN) for t in texts]
    rng = np.random.default_rng(20261130)

    rows = []
    for k, nm in enumerate(names):
        ids = ids_all[k]
        ids_other = ids_all[(k + 1) % N_DOCS]
        # все плечи обязаны иметь ТЕ ЖЕ строки: обрезаем пару до общей длины
        n = min(len(ids), len(ids_other))
        ids, ids_other = ids[:n], ids_other[:n]
        T = n
        u = rng.integers(0, E.shape[0])            # случайный токен корпуса

        h0 = bag(E, ids)
        h_perm = bag_permuted(E, ids, perm_slots(len(OFFSETS), rng))
        h_sw = bag_with_slot(E, ids, ids_other)
        h_rand = bag_with_slot(E, ids, np.full_like(ids, u))

        p0, pp, ps, pr = phi_tail(h0), phi_tail(h_perm), phi_tail(h_sw), phi_tail(h_rand)
        rows.append({"doc": nm, "T": int(T), "phi_S0": p0, "phi_perm": pp,
                     "phi_sw": ps, "phi_rand": pr,
                     "d_perm": None if (p0 is None or pp is None) else pp - p0,
                     "d_sw": None if (p0 is None or ps is None) else ps - p0,
                     "d_rand": None if (p0 is None or pr is None) else pr - p0})

    def summ(key):
        v = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
        if v.size == 0:
            return {"n": 0}
        return {"n": int(v.size), "median": float(np.median(v)),
                "min": float(v.min()), "max": float(v.max()),
                "p80_abs": float(np.quantile(np.abs(v), 0.8))}

    out = {
        "probe": "s11_v2_premise", "date": "2026-11-30", "model": "gpt2",
        "device": "cpu", "forwards": 0, "maxlen": MAXLEN, "offsets": list(OFFSETS),
        "sw_slot": SW_SLOT, "rowmin": ROWMIN, "n_docs": N_DOCS,
        "summary": {"d_perm": summ("d_perm"), "d_sw": summ("d_sw"), "d_rand": summ("d_rand")},
        "per_doc": rows,
        "note": ("S_perm: сумма слотов инвариантна ⇒ Δφ=0 по построению (нуль-гейт вырожден). "
                 "S_sw: геометрия та же, контент другого дока — мера текстовой статистики, "
                 "не «использования контекста моделью»."),
    }
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))
    print(json.dumps(rows, ensure_ascii=False))
    with open(os.environ.get("S11_V2_PROBE_OUT", "/tmp/s11_v2_premise_probe.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("S11_V2_PREMISE_PROBE_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

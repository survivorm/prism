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

Запуск (штатный, через flock-обёртку AGENTS.md):
    ./run_one.sh s11_v2_premise_probe "python3 experiments/_audit_checks/s11_v2_premise_probe.py"
Стоимость: секунды (только эмбеддинг-таблица gpt2, без форвардов).

Артефакт/провенанс (ревью архитектора S11 v2, 02.12 — прогон 30.11 писал в /tmp):
  артефакт `results/local_probe/s11_v2_premise_probe.json` (env `S11_V2_PROBE_OUT`),
  лог      `logs/S11/s11_v2_premise_probe.log` (env `S11_V2_PROBE_LOG`), маркер `S11_V2_PREMISE_PROBE_DONE`,
  блок `provenance` + `bitcheck` — схема в `s11_v2_provenance.py` (сверка с r1 — env `S11_PROBE_REF`).
"""
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/s11aud")   # phi_lib делает makedirs(OUT) при импорте
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import phi_lib  # noqa: E402  (импорт имеет side effect makedirs(OUT))

from s11_v2_provenance import (PROBE_DIR, LOG_DIR, RunLog, abspath, bitcheck, disp,  # noqa: E402
                               build_provenance, load_ref_env, print_bitcheck, sha256_file)
from tools.artifact_io import dump_json_atomic  # noqa: E402

MAXLEN = phi_lib.MAXLEN
KMAX = 10
ROWMIN = 4                      # max(смещений) = 4
OFFSETS = (1, 2, 3, 4)          # носитель perm_w4
SW_SLOT = 2                     # какой слот подменяем (как в S_sw дизайна)
N_DOCS = 8
MODEL = "gpt2"
DEVICE = "cpu"
SEED = 20261130                 # rng: случайный токен + перестановка слотов (порядок вызовов не менять!)
OUT = os.environ.get("S11_V2_PROBE_OUT") or os.path.join(REPO, PROBE_DIR, "s11_v2_premise_probe.json")
LOG_PATH = os.environ.get("S11_V2_PROBE_LOG") or os.path.join(LOG_DIR, "s11_v2_premise_probe.log")
REQUIRED_FIELDS = ("summary.d_perm", "summary.d_sw", "summary.d_rand",
                   "per_doc[*].phi_S0", "per_doc[*].d_perm", "per_doc[*].d_sw", "per_doc[*].d_rand")
STARTED_WALL = time.time()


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
    log = RunLog(LOG_PATH)
    print(f"# s11_v2_premise probe r2 | model={MODEL} dev={DEVICE} docs={N_DOCS} "
          f"offsets={OFFSETS} sw_slot={SW_SLOT} rowmin={ROWMIN} seed={SEED} "
          f"out={disp(OUT)}", flush=True)
    model, tok = phi_lib.load_model(MODEL, dtype="float32", dev=DEVICE)
    E = model.get_input_embeddings().weight.detach().cpu().numpy().astype(np.float32)
    names = list(phi_lib.TEXTS)[:N_DOCS]
    texts = [phi_lib.TEXTS[n] for n in names]
    ids_all = [phi_lib.tokens_of(tok, t, MAXLEN) for t in texts]
    rng = np.random.default_rng(SEED)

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
        "probe": "s11_v2_premise", "probe_revision": "r2", "date": "2026-11-30",
        "model": MODEL,
        "device": DEVICE, "forwards": 0, "maxlen": MAXLEN, "offsets": list(OFFSETS),
        "sw_slot": SW_SLOT, "rowmin": ROWMIN, "n_docs": N_DOCS, "seed": SEED,
        "summary": {"d_perm": summ("d_perm"), "d_sw": summ("d_sw"), "d_rand": summ("d_rand")},
        "per_doc": rows,
        "note": ("S_perm: сумма слотов инвариантна ⇒ Δφ=0 по построению (нуль-гейт вырожден). "
                 "S_sw: геометрия та же, контент другого дока — мера текстовой статистики, "
                 "не «использования контекста моделью»."),
    }
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1), flush=True)
    print(json.dumps(rows, ensure_ascii=False), flush=True)

    ref = load_ref_env()
    bc = bitcheck(ref, out, REQUIRED_FIELDS)
    print_bitcheck(bc)
    out["bitcheck"] = bc
    log.freeze()                       # log_md5 считается по снимку до ARTIFACT/*_DONE
    out["provenance"] = build_provenance(__file__, log, STARTED_WALL, SEED,
                                         "rng = default_rng(SEED): random-токен + перестановка слотов",
                                         N_DOCS, MODEL, DEVICE)
    dump_json_atomic(out, abspath(OUT))
    log.post(f"ARTIFACT {disp(OUT)} bytes={os.path.getsize(abspath(OUT))} "
             f"sha256={sha256_file(abspath(OUT))}\n")
    log.post(f"LOG {out['provenance']['log']} md5={out['provenance']['log_md5']}\n")
    if bc.get("ran"):
        log.post(f"REQUIRED_BIT_IDENTICAL={bc.get('required_identical')}\n")
    log.post("S11_V2_PREMISE_PROBE_DONE\n")
    if bc.get("ran") and not bc.get("required_identical"):
        log.post("STOP: приёмка шага 1 (допуск 0) не пройдена — зонд недетерминирован\n")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""AT8_7-xmodel-calib — машина at8_7-xmodel-calib-r1, ревизия r1 (07.12).

Кросс-модельная проверка линии AT8_7 (вставка чинит ошибку в рассуждении)
на локальных малых моделях (PLAN.md «Запрос 18»). Стадия 1 = калибровка
уровня банка на каждой модели; условия (N0/N1-SC/N4) — стадия 2, отдельная
ревизия машины (at8_7-xmodel-conds-r1), только если калибровочный вердикт
= calibrated.

Модели и поверхности (фиксация ДО данных):
  lfm3_1_7b   /data/LiquidAI/LFM3-1.7B
              surface = чат-шаблон модели, enable_thinking=False (прямой
              ответ; thinking-ON опасен AnswerStop'ом внутри think-блока),
              user-сообщение = q + "\nAnswer:" (та же приглашательная строка,
              что в raw-линии).
              НОРМАЛИЗАЦИЯ ПОВЕРХНОСТИ: LFM3 пишет «**Answer:** 15» — markdown
              ломает общий ANS_DONE_RE/ANS_RE. Перед общим экстрактором и
              stop-критерием текст проходит text.replace("**", ""). Экстрактор
              (at8_7_feas) идентичен на обеих сторонах; в артефакт пишется
              RAW-текст модели, извлечение — на нормализованном.
              FIX ЗАГРУЗКИ (квест модели, верифицирован 09.11 E-75-аудит):
              Lfm3Config ремэпит 'conv'→'linear_attention' при загрузке, а
              create_masks_by_layer_type модели его не знает → KeyError на
              forward. Фикс = после загрузки layer_types:
              'linear_attention'→'conv' + fail-loud assert.
  qwen3_0_6b  /data/Qwen/Qwen3-0.6B
              surface = raw `q + "\nAnswer:"` — тот же протокол, что канон
              (Qwen3.5-0.8B, AT8_7_main). Нормализации нет.

Банк: n_bank=64, тот же, что канонический прогон AT8_7_main
(bank_fp = 09d30b0201062e27 — гейт fail-loud в main()).

Протокол (тот же, что линия): на задачу 1 greedy + K0=8 сэмплов
(T=0.7, top_p=0.95, сиды 6000+100*i+s), max_new=192, AnswerStop после
завершённого оператора ответа. Статистика PASS 1 (greedy_ok, q0 строгая =
доля сэмплов с ЯВНЫМ оператором ответа и ans==gold, q_var, n_same_pos,
usable) — формулы дословно из AT8_7_main.

Калибровочный вердикт (фиксация ДО прогона):
  calibrated        — ≥3 задач с greedy FAIL и 0 < q0 < 1 → стадия 2 допустима
  too_easy          — 0 задач с greedy FAIL (банк ниже уровня модели)
  mostly_too_hard   — задачи с greedy FAIL есть, но ни одной с 0<q0<1
  weak_calibration  — иначе (1-2 таких задачи)
no_answer_rate (доля генераций с via=="none" среди greedy+K0) > 0.5 =
протокол-несоответствие — фиксируется полем protocol_mismatch.

Общая машина at8_7_feas (ANS_DONE_RE/ANS_RE, classify/classify_chain,
position_key_chain, is_usable, AnswerStop, trackio) — дубли не пишутся.
Артефакт results/AT8/AT8_7_xmodel_calib_r2.json. Маркер XMODEL_CALIB_DONE.

РЕВИЗИЯ r2 (до полных данных — найдено смоком r1, 07.12): LFM3 завершает
genерацию EOS-ом СРАЗУ после ответа («**Answer:** 29» + EOS, замер: 83 токена,
last_tok == eos_token_id) → число ЗАВЕРШЕНО (модель сама закончила), но чтение
линии trust_tail=gstop трактует «ответ в конце текста» как «число могли
обррезать по бюджету» → answer-tail-ambiguous → no_answer (6/8 сэмплов
smoke-task-0). Обрезание числа посреди возможно ТОЛЬКО при исчерпании
max_new; EOS = текст полный. r2: trust_tail = gstop OR ended_eos (последний
сгенерированный токен == eos_token_id). Правило применяется идентично обеим
моделям (Qwen3-0.6B: AnswerStop fires на «The answer is 4.» с точкой —
чтение почти не меняется). Числа r2 — не переинтерпретация канона
(at8_7-main-r1), а числа машины r2.

Локально: .venv/bin/python experiments/at8/AT8_7_xmodel.py [--smoke N]
    [--models lfm3_1_7b,qwen3_0_6b] [--resume] [--k0 8] [--max-new 192]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, _HERE)

import at8_7_feas as M        # noqa: E402  (общая машина)
# AT8_7_main.py (имя с заглавными буквами — прямой import не сработает на Linux);
# нужен только канонический банк (bank_of(64)) и strict_ok — один источник данных.
import importlib.util as _ilu  # noqa: E402
_main_spec = _ilu.spec_from_file_location(
    "at8_7_main_mod", os.path.join(_HERE, "AT8_7_main.py"))
MAIN = _ilu.module_from_spec(_main_spec)
_main_spec.loader.exec_module(MAIN)

try:
    from prism.infra.explog import ExpLog  # noqa: E402
except ImportError:  # pragma: no cover — Kaggle-ветка не предполагается для этого скрипта
    class ExpLog:  # noqa: D401
        def __init__(self):
            self.lines = []

        def __call__(self, s=""):
            print(s, flush=True)
            self.lines.append(s)

        def write_to(self, path):
            with open(path, "w") as f:
                f.write("\n".join(self.lines) + "\n")

try:
    from tools.artifact_io import dump_json_atomic as dja  # noqa: E402
except ImportError:  # pragma: no cover
    dja = MAIN._dja_fallback

from transformers import StoppingCriteria, StoppingCriteriaList  # noqa: E402

MACHINE = "at8_7-xmodel-calib-r2"
OUT = os.path.join(ROOT, "results", "AT8", "AT8_7_xmodel_calib_r2.json")
LOGDIR = os.path.join(ROOT, "logs", "AT8")
BANK_FP_CANON = "09d30b0201062e27"  # AT8_7_main.json meta.bank_fp (канон)

MODELS = {
    "lfm3_1_7b": {
        "path": "/data/LiquidAI/LFM3-1.7B",
        "surface": "chat_template(enable_thinking=False), user = q + '\\nAnswer:'",
        "normalization": "text.replace('**', '') до общего экстрактора/стопа",
    },
    "qwen3_0_6b": {
        "path": "/data/Qwen/Qwen3-0.6B",
        "surface": "raw q + '\\nAnswer:' (протокол линии AT8_7_main)",
        "normalization": "none",
    },
}


def _norm_lfm3(text: str) -> str:
    """Нормализация поверхности LFM3 (фиксация в docstring + meta артефакта)."""
    return text.replace("**", "")


def _norm_none(text: str) -> str:
    return text


NORMS = {"lfm3_1_7b": _norm_lfm3, "qwen3_0_6b": _norm_none}


class XAnswerStop(StoppingCriteria):
    """Тот же семантик, что M.AnswerStop (стоп после ЗАВЕРШЁННОГО оператора
    ответа), но по тексту после нормализации поверхности модели. LFM3 пишет
    «**Answer:** 15» — без нормализации общий ANS_DONE_RE никогда не срабатывал
    (проверено двумя smoke-генерациями 07.12)."""

    def __init__(self, tok, prompt_len: int, normalize) -> None:
        self.tok, self.pl, self.norm = tok, prompt_len, normalize

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        txt = self.tok.decode(input_ids[0][self.pl:], skip_special_tokens=True)
        txt = self.norm(txt)
        m = M.ANS_DONE_RE.search(txt)
        # device=input_ids.device — урок nudge v1 на T4 (CPU-тензор в
        # StoppingCriteriaList = "found at least two devices").
        return torch.tensor([bool(m) and m.end() < len(txt)], device=input_ids.device)


def load_model(name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = MODELS[name]["path"]
    trc = (name == "lfm3_1_7b")
    tk = AutoTokenizer.from_pretrained(path, trust_remote_code=trc)
    t0 = time.time()
    mo = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, trust_remote_code=trc).eval()
    load_s = time.time() - t0
    if name == "lfm3_1_7b":
        # Fallback-ветка: если от какого-то ревизии HF конфиг больше не ремэпит,
        # assert ниже всё равно проходит (conv уже на месте) — поведение то же.
        mo.config.layer_types = [
            "conv" if lt == "linear_attention" else lt
            for lt in mo.config.layer_types]
        assert "conv" in mo.config.layer_types and \
            "linear_attention" not in mo.config.layer_types, \
            "LFM3 layer_types remap не применился"
    return tk, mo, load_s


def prompt_ids(name: str, tk, q: str):
    """(ids, prompt_text) — поверхность модели (фиксация в docstring)."""
    if name == "lfm3_1_7b":
        be = tk.apply_chat_template(
            [{"role": "user", "content": q + "\nAnswer:"}],
            add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
        ids = be["input_ids"].long()
        ptxt = tk.decode(ids[0], skip_special_tokens=False)
    else:
        ptxt = M.prompt_of(q, "raw")
        ids = tk(ptxt, return_tensors="pt").input_ids
    return ids, ptxt


def gen_one(name: str, tk, mo, ids, max_new: int, sample: bool,
            temp: float, seed: int):
    """(RAW-текст, gstop, ended_eos) — семантик M.gen_one, но ids предтокенизованы
    (поверхность модели) и stop по нормализованному тексту. ended_eos —
    генерация закончилась EOS-токеном (модель сама завершила — хвост текста
    доверен, r2)."""
    norm = NORMS[name]
    kw = dict(max_new_tokens=max_new, pad_token_id=tk.eos_token_id,
              stopping_criteria=StoppingCriteriaList(
                  [XAnswerStop(tk, ids.shape[1], norm)]))
    if sample:
        torch.manual_seed(seed)
        kw.update(do_sample=True, temperature=temp, top_p=0.95)
    else:
        kw.update(do_sample=False)
    with torch.no_grad():
        out = mo.generate(ids, **kw)
    new_ids = out[0][ids.shape[1]:]
    raw = tk.decode(new_ids, skip_special_tokens=True)
    ended_eos = bool(len(new_ids) > 0
                     and int(new_ids[-1]) == tk.eos_token_id)
    ntxt = norm(raw)
    m2 = M.ANS_DONE_RE.search(ntxt)
    return raw, bool(m2 and m2.end() < len(ntxt)), ended_eos


def calib_verdict(records: list[dict]) -> dict:
    """Калибровочный вердикт (фиксация ДО прогона — см. docstring)."""
    err, partial, always_wrong, always_right = [], [], [], []
    no_ans = tot = 0
    for r in records:
        if r["greedy"]["via"] == "none":
            no_ans += 1
        tot += 1
        for s in r["samples"]:
            if s["via"] == "none":
                no_ans += 1
            tot += 1
        if r["greedy"]["ok"]:
            if r["q0"] == 1.0:
                always_right.append(r["i"])
            continue
        err.append(r["i"])
        if 0 < r["q0"] < 1:
            partial.append(r["i"])
        elif r["q0"] == 0:
            always_wrong.append(r["i"])
    n_err = len(err)
    if n_err == 0:
        verdict = "too_easy"
    elif len(partial) >= 3:
        verdict = "calibrated"
    elif len(partial) == 0:
        verdict = "mostly_too_hard"
    else:
        verdict = "weak_calibration"
    return {
        "n_tasks": len(records),
        "greedy_ok_rate": round(1 - n_err / len(records), 4),
        "q0_mean": round(sum(r["q0"] for r in records) / len(records), 4),
        "no_answer_rate": round(no_ans / tot, 4),
        "protocol_mismatch": bool(no_ans / tot > 0.5),
        "n_error_tasks": n_err,
        "error_tasks": err,
        "partial_tasks": partial,       # greedy FAIL и 0<q0<1
        "always_wrong": always_wrong,   # greedy FAIL и q0==0
        "always_right": always_right,   # greedy OK и q0==1
        "verdict": verdict,
    }


def run_model(name: str, bank, golds, k0: int, max_new: int, temp: float,
              smoke: int, store: dict, logline, out: str) -> None:
    tk, mo, load_s = load_model(name)
    logline(f"[{name}] load {load_s:.0f}s threads={torch.get_num_threads()} "
            f"path={MODELS[name]['path']}")
    recs = store["models"][name]["records"]
    done = {r["i"] for r in recs if r.get("base_done")}
    n_gen = 0
    t_pass = time.time()
    for i, (q, e) in enumerate(bank):
        if smoke and i >= smoke:
            break
        if i in done:
            continue
        g = golds[i]
        ids, ptxt = prompt_ids(name, tk, q)
        gout_raw, gstop, geos = gen_one(name, tk, mo, ids, max_new, False, temp, 0)
        n_gen += 1
        gout = NORMS[name](gout_raw)
        gtrust = gstop or geos  # r2: EOS-окончание = хвост текста доверен
        gans, gcls, gvia = M.classify(gout, g, gtrust)
        _, gcls_c, _ = M.classify_chain(gout, g, gtrust)
        greedy_ok = (gans == g)
        samples, samples_out = [], {}
        for s in range(k0):
            seed = 6000 + 100 * i + s
            sraw, sstop, seos = gen_one(name, tk, mo, ids, max_new, True, temp, seed)
            n_gen += 1
            sout = NORMS[name](sraw)
            strust = sstop or seos
            sans, _, svia = M.classify(sout, g, strust)
            samples.append({"seed": seed, "ans": sans, "ok": sans == g, "via": svia,
                            "trust": strust,
                            "pos_key": M.position_key_chain(sout, strust)})
            samples_out[seed] = sraw
        gpos_key = M.position_key_chain(gout, gtrust)
        n_ok = sum(1 for s in samples if s["ok"])
        n_ok_strict = sum(1 for s in samples if MAIN.strict_ok(s["ans"], s["via"], g))
        q0 = round(n_ok_strict / k0, 4)
        q_var = round(sum(1 for s in samples if s["ans"] != gans) / k0, 4)
        n_same_pos = sum(1 for s in samples if s["pos_key"] == gpos_key)
        pos_rule, pos_char, _ = M.error_position_chain(gout, gtrust)
        usable = M.is_usable(n_ok, n_same_pos, k0)
        rec = {"i": i, "q": q, "gold_expr": e, "gold": g, "prompt": ptxt,
               "n_steps": M.n_steps(e),
               "greedy": {"out": gout_raw, "ans": gans, "via": gvia, "cls": gcls,
                          "cls_chain": gcls_c, "ok": greedy_ok,
                          "gstop": gstop, "ended_eos": geos, "trust": gtrust,
                          "pos_rule": pos_rule, "pos_char": pos_char},
               "samples": [{kk: s[kk] for kk in ("seed", "ans", "ok", "via", "trust")}
                           for s in samples],
               "samples_out": samples_out,
               "n_ok_samples": n_ok, "q0": q0, "q_var": q_var,
               "n_same_pos": n_same_pos, "usable": usable,
               "base_done": True}
        if i < len(recs):
            recs[i] = rec
        else:
            recs.append(rec)
        logline(f"[{name} base {i:2d}] gold={g:4d} ans={gans} {gcls}/{gcls_c} "
                f"pos={pos_rule} q0={q0} q_var={q_var} n_ok={n_ok}/{k0} "
                f"usable={usable}")
        dja(store, out)
    elapsed = time.time() - t_pass
    store["models"][name]["calib"] = calib_verdict(recs)
    c = store["models"][name]["calib"]
    logline(f"[{name}] PASS1 {n_gen} gen / {elapsed:.0f}s | "
            f"greedy_ok={c['greedy_ok_rate']} q0_mean={c['q0_mean']} "
            f"no_answer={c['no_answer_rate']} err={c['n_error_tasks']} "
            f"partial={len(c['partial_tasks'])} always_wrong={len(c['always_wrong'])} "
            f"=> {c['verdict']}")
    dja(store, out)


def main(smoke: int = 0, models_csv: str = "lfm3_1_7b,qwen3_0_6b",
         resume: bool = False, k0: int = 8, max_new: int = 192,
         temp: float = 0.7) -> int:
    out = OUT + (".smoke.json" if smoke else "")  # смоук не пачкает стор полного прогона
    t_start = time.time()
    models = [m.strip() for m in models_csv.split(",") if m.strip()]
    for m in models:
        assert m in MODELS, f"неизвестная модель {m}: есть {list(MODELS)}"

    bank = MAIN.bank_of(64)
    items_fp = hashlib.sha256(
        json.dumps(bank, ensure_ascii=False).encode()).hexdigest()[:16]
    assert items_fp == BANK_FP_CANON, \
        f"банк уехал: {items_fp} != {BANK_FP_CANON} (канон AT8_7)"
    golds = [M.gold_of(e) for _, e in bank]

    script_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    git_commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
        capture_output=True, text=True).stdout.strip()
    seed_rule = "base 6000+100*i+s (тот же, что линия AT8_7); T=0.7, top_p=0.95"

    _log = ExpLog()
    logline = _log
    os.makedirs(LOGDIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOGDIR, f"AT8_7_xmodel_calib_r1_{ts}.log")
    logline(f"# AT8_7_xmodel_calib {MACHINE} models={models} bank=64 k0={k0} "
            f"max_new={max_new} smoke={smoke} bank_fp={items_fp} "
            f"script_sha16={script_sha[:16]} git={git_commit}")

    tr = M.init_trackio({
        "device": "cpu", "models": models_csv, "log": log_path,
        "revision": "r2", "n_bank": 64, "k0": k0, "max_new": max_new,
        "temp": temp, "seed": seed_rule,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "script_sha": script_sha, "machine": MACHINE, "git_commit": git_commit,
    }, "expAT8_7_xmodel_calib_r2" + ("_smoke" if smoke else ""))

    store = {
        "kind": "AT8_7_xmodel_calib", "status": "partial",
        "machine": MACHINE, "revision": "r2", "device": "cpu",
        "seed_rule": seed_rule, "k0": k0, "max_new": max_new, "temp": temp,
        "n_bank": 64, "bank_fp": items_fp, "script_sha256": script_sha,
        "script": "experiments/at8/AT8_7_xmodel.py", "git_commit": git_commit,
        "meta": {
            "models": {mn: dict(MODELS[mn]) for mn in MODELS},
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "models": {mn: {"path": MODELS[mn]["path"],
                        "surface": MODELS[mn]["surface"],
                        "normalization": MODELS[mn]["normalization"],
                        "records": []}
                   for mn in MODELS},
    }

    # resume: только если meta стора совпадает (kind/rev/fp/sha/params)
    if resume and os.path.exists(out):
        prev = json.load(open(out))
        if (prev.get("kind") == "AT8_7_xmodel_calib"
                and prev.get("revision") == "r2"
                and prev.get("bank_fp") == items_fp
                and prev.get("script_sha256") == script_sha
                and prev.get("k0") == k0 and prev.get("max_new") == max_new
                and prev.get("temp") == temp):
            for mn in prev.get("models", {}):
                if mn in store["models"]:
                    store["models"][mn]["records"] = \
                        prev["models"][mn].get("records", [])
                    logline(f"# resume {mn}: {len(store['models'][mn]['records'])} записей")
        else:
            logline("# resume: стор не совпадает (kind/rev/fp/sha/params) — полный прогон")

    status = "crash"
    try:
        for name in models:
            t_stage = time.time()
            run_model(name, bank, golds, k0, max_new, temp, smoke, store, logline, out)
            M.tstage(tr, t_stage, f"calib_{name}",
                     n_gen=sum(1 for r in store["models"][name]["records"]),
                     verdict=store["models"][name]["calib"]["verdict"])
        store["status"] = "ok"
        status = "ok"
        dja(store, out)
    finally:
        store["status"] = status  # краш — не молча (AGENTS trackio п.2)
        M.finish_trackio(tr, t_start, status,
                         no_answer_rate={m: store["models"][m].get("calib", {}).get("no_answer_rate") for m in models})
        _log.write_to(log_path)
        store["meta"]["log"] = log_path
        store["meta"]["log_md5"] = hashlib.md5(
            open(log_path, "rb").read()).hexdigest()
        dja(store, out)
    logline("XMODEL_CALIB_DONE")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--models", default="lfm3_1_7b,qwen3_0_6b")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--k0", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--temp", type=float, default=0.7)
    a = ap.parse_args()
    raise SystemExit(main(smoke=a.smoke, models_csv=a.models, resume=a.resume,
                          k0=a.k0, max_new=a.max_new, temp=a.temp))

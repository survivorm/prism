#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.2
"""exp128-K — TB8 аллокация бит, Kaggle-порт (T4 readout-путь, остальное — CPU-код r2).

Машина и правила — docs/TZ_E16S_SB6_TB8.md: решающие правила r11 без изменений,
правило согласия устройств — r15 (labels_equal, пре-регистрировано до данных); порт
меняет только
исполнителя тяжёлого прохода: z=H@E^T и softmax-KL считаются на T4 (cuBLAS), всё
остальное (Σ, каналы, квант, bootstrap, анализ) — тот же CPU-код, что в
experiments/e16/sb6_tb8_alloc.py r2 (git-sha ниже). Device — ось D редундантности
(CPU ↔ Kaggle): этот прогон есть канал-D прогон полной пре-рег-машины; численное
отличие от локального CPU — последние ulp z (tile-order cuBLAS); устойчивость
ярлыков к этому НЕ постулируется: число флипов CPU↔GPU argmax и квантили маржи
top1−top2 замеряются ВНУТРИ прогона (канал c1_argmax_flips); сравнение C1map/MERGE
между устройствами — только при labels_equal (точное равенство множеств, пре-рег
TZ r15; каждое из двух сравнений решается по своему ключу словаря labels_equal).
Согласие вердиктов CPU↔T4 публикуется обоюдно (R-ПРАВИЛО, ось D).
Порт-авторизация: прямое указание владельца линии 08.12 («скинь эксперимент на kaggle»),
журнал TZ r13. Правки r3k-fix: внешнее ревью кода (docs/dynamic/SB6_TB8_K_CODE_REVIEW.md,
REVISE) — диспозиция docs/dynamic/SB6_TB8_K_DISPOSITION.md.
Правила Kaggle: trackio на kernel НЕ пишется (логи = источник чисел; backfill миграцией).
Провенанс: artifact.meta несёт sha ЭТОГО файла (recoverable: он в git), sha локального
скрипта-источника и git_commit сборки.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

LOCAL_SCRIPT = "experiments/e16/sb6_tb8_alloc.py"
SELF_PATH = "experiments/e16/sb6_tb8_alloc_k.py"
TZ_REF = ("docs/TZ_E16S_SB6_TB8.md: решающие правила r11, согласие устройств r15 "
          "(labels_equal), порт-авторизация r13")
# ЗАМЕР 11:34 (сессия ...-tb8-kaggle-t4, ERROR за 0.2 с): Kaggle НЕ применяет секцию
# "envs" из kernel-metadata.json — os.environ("TB8_BUILD_COMMIT") пуст, и G7 fail-fast
# честно уронил сессию. Мера: провенанс едет ВНУТРИ файла (строка ниже переписывается
#.tools/kaggle_tb8.sh при сборке), env остаётся запасным каналом.
# ЕДИНСТВЕННОЕ вхождение каждого маркера во всём файле (проверяется assert'ом обвязки).
# Правки 12:36: инжект = str.replace по всему тексту, и пока маркеры дублировались в
# _shas()/PROV_RECIPE, замена съедала их и там — де-инжект становился пустой операцией
# (git_sha == runtime_sha), т.е. провенанс выглядел заполненным, но был невосстановим.
# Поэтому канонический список маркеров СОБРАН из частей (литерала нет) — см. _markers().
K_BUILD_STAMP = {"commit": "@@COMMIT@@", "local_sha": "@@LOCAL_SHA@@",
                 "built_at": "@@BUILT@@"}   # метки заменяет tools/kaggle_tb8.sh


def _markers() -> dict[str, str]:
    """Канонические маркеры инжекта. Собираются как '@@' + ТЕГ + '@@', поэтому слитный
    литерал в файле НЕ встречается, а str.replace обвязки трогает только K_BUILD_STAMP.
    Теги заданы СЛОВАМИ, а не из ключей dict: у built_at тег BUILT (замер 12:46:
    f"@@{k.upper()}@@" давал @@BUILT_AT@@ — де-инжект становился мусорным sha, молча).
    Теги обязаны совпадать с tools/kaggle_tb8.sh (проверяется тестом
    tests/test_tb8_crash_dump.py::test_markers_match_wrapper_script)."""
    tags = {"commit": "COMMIT", "local_sha": "LOCAL_SHA", "built_at": "BUILT"}
    return {k: "@@" + t + "@@" for k, t in tags.items()}


def _stamp_val(key: str) -> str:
    """Единственный читатель метки сборки. Запасной env оставлен ОДНИМ проходом (ревью
    порта круга 2, п.4: прежние «мёртвые двойники» :47/:154 перечитывали env, который
    здесь уже прочитан). При заменённом маркере env не участвует."""
    v = K_BUILD_STAMP.get(key) or ""
    if v == _markers().get(key, "@@"):      # маркер не заменён (пуш мимо обвязки)
        v = ""
    if not v:
        v = os.environ.get("TB8_LOCAL_SHA" if key == "local_sha" else "TB8_BUILD_COMMIT", "")
    return v


# КЛЮЧИ ПРОВЕНАНСА (ревью порта круга 2, MAJOR п.1/п.2). В артефакте ДВА разных sha кода:
#   meta.script_sha        = sha ГИТОВОГО (неинжектнутого) файла — вот что проверяет G7
#                            (`git show <git_commit>:<script>` обязан совпасть);
#   meta.kernel_runtime_sha = sha ЗАЛИТЫХ байтов (= __file__ на Kaggle) — восстанавливается
#                            из гитового файла обратным заменением трёх меток (см. _shas()).
# Раньше script_sha = sha залитых байтов ⇒ G7 красный на ПЕРВОМ успешном артефакте,
# а P2 с `continue` выключал и P4-проверки (store/local sha не проверялись вовсе).
PROV_RECIPE = ("script_sha = sha git-блоба SELF_PATH на git_commit; kernel_runtime_sha = sha "
               "залитого файла = того же текста, где три маркера K_BUILD_STAMP заменены на "
               "значения; обратная замена значений на маркеры восстанавливает script_sha "
               "(маркеры встречаются в файле РОВНО по одному разу — см. _markers() и assert "
               "в tools/kaggle_tb8.sh); зеркало — logs/E16s/sb6_tb8_build_manifest_r3.txt")


def _shas() -> tuple[str, str]:
    """(sha залитых байтов, sha гитового файла). Второй получается ОБРАТИМЫМ снятием
    инжекта — если снять не удалось, возвращаем пустую строку (гейт сам покраснеет)."""
    try:
        with open(__file__, "rb") as fh:
            raw = fh.read()
    except OSError:
        return "", ""
    runtime = hashlib.sha256(raw).hexdigest()
    txt = raw.decode("utf-8")
    mk = _markers()
    for key in ("commit", "local_sha", "built_at"):
        marker = mk[key]
        val = str(K_BUILD_STAMP.get(key) or "")
        if val and val != marker:
            txt = txt.replace(val, marker)
    git_sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    # само-гейт: после обратного заменения ВСЕ маркеры обязаны вернуться (по одному разу)
    for marker in mk.values():
        if txt.count(marker) != 1:
            return runtime, ""
    return runtime, git_sha


# Коммит сборки: либо передан меткой (инжект tools/kaggle_tb8.sh), либо пусто и main()
# фейлится по G7. Резервной ветки на `git rev-parse HEAD` БОЛЬШЕ НЕТ (ревью порта круга 2,
# п.4): локальный/degraded-прогон подписал бы артефакт ТЕКУЩИМ HEAD, и это выглядело бы
# как коммит сборки; мёртвый дубль GIT_COMMIT_MAIN убран в том же коммите (пункт 9).
GIT_COMMIT_BUILD = _stamp_val("commit")


# КЛЮЧИ ПРОВЕНАНСА — ровно те имена, которые читает tools/gate_provenance.py
# (SHA_KEYS=("script_sha",...) , COMMIT_KEYS=("git_commit",...) — строки 52–54).
# Прежние имена git_commit_build/local_script_sha гейтом НЕ читались (ревью круга 3,
# Q2) ⇒ свежий артефакт получил бы P1_COMMIT_MISSING, а не-успешные дампы —
# P1_SHA_MISSING. Локальный git на Kaggle недоступен ⇒ commit берётся ТОЛЬКО из метки
# сборки; при пустой метке main() фейлится по G7 (резервная ветка на `git rev-parse HEAD`
# убрана: ревью порта круга 2, п.4 — локальный прогон подписал бы артефакт ТЕКУЩИМ HEAD).
# ЗАМЕР 11:55 (версия 2, wall 0.3 с, crash-дамп на месте): жёсткий путь
# /kaggle/input/prism-e16s-sb2-store/... дал FileNotFoundError — Kaggle монтирует
# датасет по дашфицированному ЗАГОЛОВКУ, а не по id, и имя каталога может отличаться.
# Мера: поиск по glob + обязательная сверка sha (целостность проверяется не именем,
# а байтами — assert ниже по STORE_SHA256/STORE_BYTES остаётся единственным судьёй).
STORE_CANDIDATES_GLOBS = ("/kaggle/input/datasets/*/*/sb2_store_b4.pt",
                          "/kaggle/input/*/*/sb2_store_b4.pt",
                          "/kaggle/input/*/*/*/sb2_store_b4.pt",
                          "/kaggle/input/*/sb2_store_b4.pt")


_STORE_CANDIDATES: tuple[str, ...] = ()


def resolve_store() -> str:
    """Поиск стора в монтировании Kaggle; ВСЕ кандидаты сохраняются в _STORE_CANDIDATES
    (ревью порта круга 2, п.3а: «мерили по копии из чужого датасета» обязано отличаться от
    «мерили по заявленному пути» чем-то, кроме веры в sha). Вызывается ИЗ main под try,
    чтобы отказ монтирования дал _crash.json с провенансом (п.3б)."""
    global _STORE_CANDIDATES
    import glob
    seen: list[str] = []
    for pat in STORE_CANDIDATES_GLOBS:
        for p in sorted(glob.glob(pat)):
            if p not in seen:
                seen.append(p)
    if not seen:
        for root, dirs, files in os.walk("/kaggle/input"):
            dirs[:] = [d for d in dirs if d not in (".ipynb_checkpoints",)]
            if "sb2_store_b4.pt" in files:
                seen.append(os.path.join(root, "sb2_store_b4.pt"))
    _STORE_CANDIDATES = tuple(seen)
    if not seen:
        # listing ДВУХ уровней (п.3в: прежний одноуровневый печатал то, что и так известно,
        # пока glob искал глубже)
        listing = sorted(set(glob.glob("/kaggle/input/*") + glob.glob("/kaggle/input/*/*")))[:40]
        raise FileNotFoundError(f"стор не найден (globs={STORE_CANDIDATES_GLOBS}); "
                                f"listing={listing}")
    return seen[0]


# ПУСТО на уровне модуля: путь определяется в main (п.3б). Пустая строка не может
# «молча подменить объект измерения» — любой open() на ней падает в дамп.
STORE = ""
# исходный домашний путь стора (отсюда залит датасет; sha считался здесь же)
LOCAL_STORE_ORIGINAL = "/data/e16s_sb2/sb2_store_b4.pt"
# sha стора — факт из /data/e16s_sb2/sb2_store_b4_manifest.json:store_sha256 (G7/прав.10)
STORE_SHA256 = "10a492ca61a4065ca9b57375d5c97ba5d2e7be99e9032cf0eeee5b6ec455d80a"
STORE_BYTES = 1589919356
OUT_DIR = os.environ.get("TB8_OUT", "/kaggle/working")
ART = os.path.join(OUT_DIR, "exp128_sb6_tb8_alloc_r3k.json")
RUN = "exp128_tb8_alloc_r3k"

N_BLK, BLK, HID, V = 64, 3880, 1024, 248320
TOPN = 16
SEED = 20261208
NBOOT = 10_000
CH = 64
GATE_PT = 1.82
Z_DEC, Z_DESC = 2.865, 1.959964
Q_C_MULT = 1.645
CHEAP_S = 446.0
P_EXACT = 1.0 / 21.0
ALPHA_FAM = 4.0 / 21.0
LR_TABLE = {"1.86": 0.5, "2.81": 0.8, "3.74": 0.95}
LR_PRE_REG = 3.05
N_SHUF = 20
GROUP = 128
BUDGET_S = 7 * 3600.0
T0 = time.time()
PART: dict = {"status": "starting"}   # частичный снапшот против потери прогона при крахе


def dump_json(o: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _provenance() -> dict:
    """Мета для ВСЕХ трёх дампов (штатный/_partial/_crash): тройка G7 в канонических
    именах. script_sha — ГИТОВЫЙ файл (то, что проверяет гейт), kernel_runtime_sha —
    залитые байты (ревью порта круга 2, п.1/п.2)."""
    runtime, git_sha = _shas()
    return {"script": SELF_PATH, "script_sha": git_sha,
            "kernel_runtime_sha": runtime,
            "git_commit": GIT_COMMIT_BUILD,
            "build_stamp": {k: str(K_BUILD_STAMP.get(k) or "") for k in
                            ("commit", "local_sha", "built_at")},
            "provenance_recipe": PROV_RECIPE,
            "run": RUN, "tz": TZ_REF,
            "local_source": {"script": LOCAL_SCRIPT,
                             "script_sha": _stamp_val("local_sha")},
            "store_candidates": list(_STORE_CANDIDATES),
            "wall_total_s": round(time.time() - T0, 1)}


def dump_failure(exc: BaseException, status: str) -> None:
    """Бюджет/крах: сохраняем накопленный D (часовой GPU-труд) — Q2A ревью круга 2.
    Любое исключение дампа печатается, но не подменяет оригинал (Q2E)."""
    meta = _provenance()
    meta["exp"] = "exp128-K"
    meta["status"] = status
    crash = {"meta": meta,
             "error": repr(exc)[:400],
             "partial_keys": sorted(PART.get("D", {}).keys()),
             "D": PART.get("D", {}),
             "partial": {k: v for k, v in PART.items() if k != "D"}}
    try:
        dump_json(crash, ART.replace(".json", "_crash.json"))
    except Exception as exc2:      # noqa: BLE001 — дамп не должен глушить оригинал
        print(f"TB8_CRASH_DUMP_FAILED {exc2!r}", flush=True)


def logline(msg: str) -> None:
    wall = round(time.time() - T0, 1)
    print(f"[tk][{wall:8.1f}s] {msg}", flush=True)


# ---------------- определения линии: ПОБЫТОВО из e16s_sb1/e16s_sb2 (r2) ----------------
def fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    """Симметричный RTN по группам вдоль входной размерности -> dequantized fp32."""
    assert w.dim() == 2, f"ожидался 2D вес, получено {tuple(w.shape)}"
    assert bits >= 2, f"bits={bits} designed-сценарий TB7b: нужен гейт, а не тихий делёж"
    out_f, in_f = w.shape
    qmax = float(2 ** (bits - 1) - 1)
    x = w.detach().to(torch.float32)
    if in_f % group == 0:
        g = in_f // group
        xr = x.reshape(out_f, g, group)
        scale = xr.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / qmax
        return ((xr / scale).round().clamp_(-qmax, qmax) * scale).reshape(out_f, in_f)
    scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return (x / scale).round().clamp_(-qmax, qmax) * scale


def readout_logits_gpu(H: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """[N,D] @ [V,D]^T -> [N,V] fp32 чанками (то же, что readout_logits, на DEV)."""
    outs = [H[i:i + CH] @ W.T for i in range(0, H.shape[0], CH)]
    return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]


def kl_shared(z_c: torch.Tensor, logpf: torch.Tensor) -> np.ndarray:
    p = torch.softmax(z_c.double(), dim=-1)
    m = p > 0
    kl = (p * (p.log().masked_fill(~m, 0.0) - logpf)).sum(1)
    return kl.cpu().numpy()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def fisher_ci_z(r: float, k: int, zq: float) -> tuple[float, float]:
    if not np.isfinite(r) or abs(r) >= 1.0 or k <= 3:
        return (float("nan"), float("nan"))
    se = 1.0 / math.sqrt(k - 3)
    zz = math.atanh(r)
    return (math.tanh(zz - zq * se), math.tanh(zz + zq * se))


def p_rank_exact(delta: float, rk: int, n_null: int = 20) -> float:
    from scipy.integrate import quad
    from scipy.stats import norm

    def f(x):
        cdf = float(norm.cdf(x))
        return float(norm.pdf(x - delta)) * math.comb(n_null, rk - 1) \
            * cdf ** (n_null - rk + 1) * (1.0 - cdf) ** (rk - 1)

    return float(quad(f, -12.0, 12.0, epsabs=1e-10)[0])


def p_rank_mc(delta: float, rk: int, n_null: int, nsim: int = 200_000,
              seed: int = 771) -> float:
    rr = np.random.default_rng(seed)
    alt = rr.normal(delta, 1.0, size=(nsim, 1))
    nul = rr.normal(0.0, 1.0, size=(nsim, n_null))
    rk_obs = (nul > alt).sum(1) + 1
    return float((rk_obs == rk).mean())


def main() -> int:
    global STORE
    assert torch.cuda.is_available(), "порт определён как T4-путь; GPU обязателен"
    assert GIT_COMMIT_BUILD and len(GIT_COMMIT_BUILD) >= 8, \
        "G7 fail-fast: commit сборки не передан (ни K_BUILD_STAMP, ни env)"
    loc_sha = _stamp_val("local_sha")
    assert len(loc_sha) == 64, \
        "G7 fail-fast: TB8_LOCAL_SHA (sha локального r2-скрипта) обязан прийти из метки сборки"
    runtime_sha, git_sha = _shas()
    assert git_sha, "G7 fail-fast: де-инжект не идемпотентен — sha гитового файла не восстановим"
    STORE = resolve_store()
    dev = torch.device("cuda")
    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(OUT_DIR, exist_ok=True)
    logline(f"start {RUN} git_sha={git_sha[:10]} runtime_sha={runtime_sha[:10]} "
            f"local_sha={loc_sha[:10]} build_commit={GIT_COMMIT_BUILD[:8]} "
            f"store={STORE} cands={len(_STORE_CANDIDATES)} "
            f"dev={torch.cuda.get_device_name(0)}")

    gate_fail: list[str] = []

    # ---------------- load (mmap, как r2) + идентичность стора (факт с assert) ----------------
    h = hashlib.sha256()
    with open(STORE, "rb") as f:
        nb = 0
        while True:
            buf = f.read(1 << 26)
            if not buf:
                break
            nb += len(buf)
            h.update(buf)
    store_sha = h.hexdigest()
    assert nb == STORE_BYTES and store_sha == STORE_SHA256, \
        f"идентичность стора: bytes={nb}/{STORE_BYTES} sha={store_sha[:16]}!={STORE_SHA256[:16]}"
    logline(f"store sha OK {store_sha[:16]} bytes={nb}")
    st = torch.load(STORE, map_location="cpu", weights_only=False, mmap=True)
    E = st["E_F"].float()
    hF = st["h_F"]
    T_d = np.asarray(st["T_d"], dtype=np.int64)
    assert tuple(E.shape) == (V, HID) and N_BLK * BLK == V
    rows = T_d - 2
    n_docs = int(T_d.size)
    pos_total = int(rows.sum())
    starts = np.concatenate([[0], np.cumsum(rows[:-1])])
    doc_of = np.repeat(np.arange(n_docs), rows)
    in_doc = np.arange(pos_total) - starts[doc_of]
    idx_main = np.nonzero(in_doc % 4 == 0)[0]
    idx_c4 = np.nonzero(in_doc % 8 == 0)[0]
    logline(f"store docs={n_docs} rows={pos_total} main={idx_main.size} c4={idx_c4.size}")

    E_GPU = E.to(dev)
    hF_GPU = hF.float().to(dev)

    # ---------------- Σ (CPU, как r2) + O1/O2/O5 ----------------
    tb = time.time()
    h64 = hF.double()
    SIG = (h64.T @ h64) / float(h64.shape[0])
    del h64
    o1_pre = float((SIG - SIG.T).abs().max().item())
    SIG = (SIG + SIG.T) * 0.5
    o1 = float((SIG - SIG.T).abs().max().item())
    ev, U = torch.linalg.eigh(SIG)
    min_ev = float(ev.min().item())
    ev = ev.clamp_min(0.0)
    S_half = (U * ev.sqrt()) @ U.T
    o2 = float((S_half @ S_half - SIG).abs().max().item()) / float(SIG.abs().max().item())
    t_sigma = round(time.time() - tb, 1)
    if o1 != 0.0:
        gate_fail.append(f"O1: Σ несимметрична после симметризации {o1:.3e}")
    if o2 > 1e-8:
        gate_fail.append(f"O2: Σ^½·Σ^½ != Σ rel={o2:.3e}")
    if min_ev < -1e-6:
        gate_fail.append(f"O5: min eig(Σ)={min_ev:.3e} < −1e-6")
    logline(f"Σ wall={t_sigma}s O1={o1:.1e}(pre {o1_pre:.1e}) O2={o2:.1e} "
            f"min_eig={min_ev:.3e}")

    # ---------------- каналы (CPU, как r2) ----------------
    def ch_c0():
        tb_ = time.time()
        v = np.array([float(E[b * BLK:(b + 1) * BLK].double().pow(2).sum().sqrt())
                      for b in range(N_BLK)])
        return v, round(time.time() - tb_, 1)

    def ch_de():
        tb_ = time.time()
        de = fake_quant(E, 4, GROUP) - E
        return de, round(time.time() - tb_, 1)

    c0, wall_c0 = ch_c0()
    dE, wall_de = ch_de()
    tb = time.time()
    c2 = np.array([float(dE[b * BLK:(b + 1) * BLK].double().pow(2).sum().sqrt())
                   for b in range(N_BLK)])
    wall_c2 = round(time.time() - tb, 1)
    c0p = c2 / c0
    tb = time.time()
    c3 = np.empty(N_BLK)
    for b in range(N_BLK):
        Db = dE[b * BLK:(b + 1) * BLK].double()
        w = torch.linalg.eigvalsh(Db.T @ Db).flip(0).clamp_min(0.0)
        tot = float(w.sum())
        c3[b] = float(w[:32].sum()) / tot if tot > 0 else 0.0
    wall_c3 = round(time.time() - tb, 1)
    tb = time.time()
    c5 = np.empty(N_BLK)
    for b in range(N_BLK):
        M = dE[b * BLK:(b + 1) * BLK].double() @ S_half
        c5[b] = float((M * M).sum())
    wall_c5core = round(time.time() - tb, 1)
    wall_c5 = round(wall_c5core + t_sigma + wall_de, 1)
    tb = time.time()
    Db0 = dE[:BLK].double()
    direct = 0.0
    h64b = hF.double()
    for i0 in range(0, h64b.shape[0], 1024):
        direct += float(((h64b[i0:i0 + 1024] @ Db0.T) ** 2).sum())
    direct /= float(h64b.shape[0])
    del h64b
    g_ident = abs(c5[0] - direct) / direct
    if g_ident >= 1e-9:
        gate_fail.append(f"G-C5-identity rel={g_ident:.3e}")
    logline(f"C5-ident={g_ident:.2e} стены: c0={wall_c0} de={wall_de} c2={wall_c2} "
            f"c3={wall_c3} c5={wall_c5}")

    # ---------------- C1 usage + G-a (GPU readout, определения те же)
    # + замер согласия устройств; ПРАВИЛО пре-регировано в TZ r15: сравнение
    # C1map/MERGE между устройствами допустимо только при точном равенстве меток ----------------
    tb = time.time()
    t_flip = 0.0
    usage = np.zeros(N_BLK)
    usage_cpu = np.zeros(N_BLK)
    flips = 0
    margins: list = []
    g_a = 0.0
    done = 0
    while done < idx_main.size:
        hi = min(idx_main.size, done + CH)
        hC = hF_GPU[torch.from_numpy(idx_main[done:hi]).to(dev)].contiguous()
        zF = readout_logits_gpu(hC, E_GPU)
        logpf = torch.softmax(zF.double(), dim=-1).clamp_min(1e-30).log()
        if done == 0:
            g_a = float(np.max(np.abs(kl_shared(zF[:64], logpf[:64]))))
            if not (g_a < 1e-20):        # TZ:149 G-a KL(fp,fp)<1e-20
                gate_fail.append(f"G-a: KL(fp,fp)={g_a:.3e} >= 1e-20")
        arg_gpu = zF.argmax(1)
        tf_ = time.time()
        arg_gpu_np = arg_gpu.cpu().numpy()
        tv, _ = torch.topk(zF, 2, dim=1)
        margins.append((tv[:, 0] - tv[:, 1]).cpu().numpy())
        arg_cpu = (hF[idx_main[done:hi]].float() @ E.T).argmax(1)
        flips += int((arg_gpu != arg_cpu.to(dev)).sum())
        t_flip += time.time() - tf_
        for a_ in arg_gpu_np:
            blk = int(a_) // BLK
            assert blk < N_BLK, f"argmax вне стора: {a_}"
            usage[blk] += 1
        for a_ in arg_cpu.numpy():
            blk_ = int(a_) // BLK
            assert blk_ < N_BLK, f"cpu-argmax вне стора: {a_}"
            usage_cpu[blk_] += 1
        del zF, logpf, arg_gpu, arg_cpu
        done = hi
    wall_c1 = round(time.time() - tb - t_flip, 1)   # чистая стена C1, зонд вычтен
    marg_arr = np.concatenate(margins)
    c1_flip = {"n_pos": int(idx_main.size), "n_flips": flips,
               "flip_rate": flips / float(idx_main.size),
               "margin_q": {f"q{int(q * 100):02d}": float(np.quantile(marg_arr, q))
                            for q in (0.01, 0.05, 0.10, 0.50)},
               "probe_wall_s": round(t_flip, 1)}
    c1 = usage * c0
    pt = np.random.default_rng(SEED).permutation(N_BLK)
    o4 = float(np.abs(np.sort(c5) - np.sort(c5[pt])).max())
    if o4 != 0.0:
        gate_fail.append(f"O4 Δ={o4:.1e}")
    logline(f"G-a={g_a:.3e} C1 wall={wall_c1}s (GPU-readout) "
            f"flips={flips}/{idx_main.size} margin_q01={c1_flip['margin_q']['q01']:.3f}")

    # ---------------- метки (как r2) ----------------
    def top16(score: np.ndarray, tie: np.ndarray | None = None) -> frozenset:
        order = sorted(range(N_BLK),
                       key=lambda b: (-float(score[b]),
                                      -float(tie[b]) if tie is not None else 0.0, b))
        return frozenset(order[:TOPN])

    labels: dict[str, frozenset] = {}
    rng = np.random.default_rng(SEED)
    shuf_names = []
    for i in range(N_SHUF):
        s = c5[rng.permutation(N_BLK)]
        assert sorted(s.tolist()) == sorted(c5.tolist())
        nm = f"shuf{i:02d}"
        labels[nm] = top16(s)
        shuf_names.append(nm)
    labels["C5map"] = top16(c5)
    labels["C0map"] = top16(c0)
    labels["C0pmap"] = top16(c0p)
    labels["C1map"] = top16(c1)
    labels["C2map"] = top16(c2)
    r5v = np.argsort(np.argsort(-c5)).astype(float) / (N_BLK - 1)
    r1v = np.argsort(np.argsort(-c1)).astype(float) / (N_BLK - 1)
    labels["MERGE"] = top16(r5v + r1v, tie=c5)
    # зеркало C1/MERGE по CPU-argmax того же прогона (правило TZ r15 — в c1_flip.note)
    c1_cpu = usage_cpu * c0
    labels["C1map_cpu"] = top16(c1_cpu)
    r1v_cpu = np.argsort(np.argsort(-c1_cpu)).astype(float) / (N_BLK - 1)
    labels["MERGE_cpu"] = top16(r5v + r1v_cpu, tie=c5)
    c1_flip["labels_equal"] = {"C1map": labels["C1map"] == labels["C1map_cpu"],
                               "MERGE": labels["MERGE"] == labels["MERGE_cpu"]}
    c1_flip["note"] = ("ПРАВИЛО (пре-рег TZ r15, ДО данных): сравнение C1map/MERGE между "
                       "устройствами допустимо только при labels_equal (точное равенство "
                       "множеств; каждое имя решается по своему ключу); иначе метки "
                       "публикуются только внутри устройства, а меж-устройственное "
                       "сравнение — по каналам C5/C0/C0p")
    for j in range(3):
        rr_ = np.random.default_rng(SEED + 500 + j)
        labels[f"S0b{j}"] = frozenset(int(x) for x in rr_.choice(N_BLK, TOPN, replace=False))
    rr_ = np.random.default_rng(SEED + 900)
    mass = (c0 ** 2) / float((c0 ** 2).sum())
    labels["S0d"] = frozenset(int(x) for x in rr_.choice(N_BLK, TOPN, replace=False, p=mass))
    perm_keys = ["C5map"] + shuf_names
    shas = [hashlib.sha256(",".join(str(x) for x in sorted(labels[k])).encode())
            .hexdigest() for k in perm_keys]
    if len(set(shas)) != len(perm_keys):
        gate_fail.append(f"G-shuffle unique={len(set(shas))}/{len(perm_keys)}")
    logline(f"меток {len(labels)}, perm-множеств различны {len(set(shas))}/{len(perm_keys)}")

    # ---------------- D-проходы (GPU readout) ----------------
    def pass_D(Ep_cpu: torch.Tensor, idx: np.ndarray) -> np.ndarray:
        assert tuple(Ep_cpu.shape) == tuple(E.shape), \
            f"Ep shape {tuple(Ep_cpu.shape)} != E {tuple(E.shape)}"
        Ep = Ep_cpu.to(dev)
        it = torch.from_numpy(idx).to(dev)
        per_pos = np.zeros(idx.size, dtype=np.float64)
        done = 0
        while done < idx.size:
            hi = min(idx.size, done + CH)
            hC = hF_GPU[it[done:hi]].contiguous()
            zF = readout_logits_gpu(hC, E_GPU)
            logpf = torch.softmax(zF.double(), dim=-1).clamp_min(1e-30).log()
            z = readout_logits_gpu(hC, Ep)
            per_pos[done:hi] = kl_shared(z, logpf)
            del zF, logpf, z
            done = hi
        del Ep
        d_ = doc_of[idx]
        cnt = np.bincount(d_, minlength=n_docs)
        pres = np.nonzero(cnt)[0]
        sums = np.bincount(d_, weights=per_pos, minlength=n_docs)
        return (sums[pres] / cnt[pres]).astype(np.float64)

    def quant_alloc(sel: frozenset) -> torch.Tensor:
        parts = [fake_quant(E[b * BLK:(b + 1) * BLK], 4 if b in sel else 2, GROUP)
                 for b in range(N_BLK)]
        Ep = torch.cat(parts, dim=0)
        del parts
        assert tuple(Ep.shape) == tuple(E.shape)
        return Ep

    sel_t = labels["C5map"]
    Ep_t = quant_alloc(sel_t)
    ok_bits = all(torch.equal(Ep_t[b * BLK:(b + 1) * BLK],
                              fake_quant(E[b * BLK:(b + 1) * BLK],
                                         4 if b in sel_t else 2, GROUP))
                  for b in range(N_BLK))
    row_ind = torch.equal(fake_quant(E, 4, GROUP)[2 * BLK:3 * BLK],
                          fake_quant(E[2 * BLK:3 * BLK], 4, GROUP))
    if not ok_bits or not row_ind:
        gate_fail.append(f"G-blocks bits={ok_bits} row={row_ind}")
    del Ep_t

    D: dict[str, np.ndarray] = {}
    wallp: dict[str, float] = {}

    def run_pass(nm: str, Ep: torch.Tensor) -> None:
        tb_ = time.time()
        D[nm] = pass_D(Ep, idx_main)
        wallp[nm] = round(time.time() - tb_, 1)
        PART.setdefault("D", {})[nm] = [float(x) for x in D[nm]]
        if not np.all(np.isfinite(D[nm])):
            gate_fail.append(f"G-nan {nm}")
        logline(f"pass {nm} D={float(D[nm].mean()):.6f} wall={wallp[nm]}s")
        if time.time() - T0 > BUDGET_S:
            raise SystemExit(f"TB8_K_BUDGET_EXCEEDED {round(time.time()-T0)}s")

    run_pass("S0a", fake_quant(E, 3, GROUP))
    pilot = [("S0b0", "S0b0"), ("C5map", "C5map"), ("S0b1", "S0b1")]
    for nm, lb in pilot:
        run_pass(nm, quant_alloc(labels[lb]))
    wall_to_pilot_end = round(time.time() - T0, 1)
    logline(f"PILOT {wall_to_pilot_end}s цены {list(wallp.values())}")
    for nm in shuf_names:
        run_pass(nm, quant_alloc(labels[nm]))
    for nm in ("S0b2", "S0d", "C0map", "C0pmap", "C1map", "C2map", "MERGE"):
        run_pass(nm, quant_alloc(labels[nm]))

    # ---------------- C4 (гейт бюджета в цикле — ценнейшая часть прогона) ----------------
    tb = time.time()
    d_base = pass_D(quant_alloc(frozenset()), idx_c4)
    dmg = np.zeros(N_BLK)
    for b in range(N_BLK):
        dd = pass_D(quant_alloc(frozenset({b})), idx_c4)
        dmg[b] = float((d_base - dd).mean())
        if b % 16 == 15:
            logline(f"C4 {b+1}/64 wall={round(time.time()-tb)}s")
        if time.time() - T0 > BUDGET_S:
            raise SystemExit(f"TB8_K_BUDGET_EXCEEDED в C4 {b+1}/64 {round(time.time()-T0)}s")
    wall_c4 = round(time.time() - tb, 1)
    labels["C4greedy"] = top16(dmg)
    run_pass("C4greedy", quant_alloc(labels["C4greedy"]))
    logline(f"C4 base={float(d_base.mean()):.6f} wall={wall_c4}s")
    # веховый частичный снапшот: весь GPU-труд (31 pass + 65×C4) сохранён до дешёвых этапов
    PART.update({"status": "after_c4", "dmg": [float(x) for x in dmg],
                 "c4_base": float(d_base.mean()),
                 "alloc": {k: sorted(int(x) for x in v) for k, v in labels.items()},
                 "c1_flip": c1_flip,
                 "wall_total_s": round(time.time() - T0, 1),
                 "meta": _provenance()})
    # NIT ревью круга 3: веха — ПОСЛЕ самого дорогого места; падение дампа из-за NaN
    # не имеет права убивать прогон с полным трудом — печатаем и живём дальше
    try:
        dump_json(PART, ART.replace(".json", "_partial.json"))
    except Exception as exc_p:      # noqa: BLE001
        print(f"TB8_PARTIAL_DUMP_FAILED {exc_p!r}", flush=True)

    # ---------------- Q-A ----------------
    channels = {"C0": c0, "C0p": c0p, "C1": c1, "C2": c2, "C3": c3, "C5": c5}
    qa: dict[str, dict] = {}
    for nm, sc in channels.items():
        r = spearman(sc, dmg)
        lcb, ucb = fisher_ci_z(r, N_BLK, Z_DEC)
        verdict = ("INVERSION" if ucb < -0.5 else "YES" if lcb > 0.5
                   else "NO" if ucb < 0.5 else "UNANSWERABLE")
        qa[nm] = {"rho": r, "ci_decisive": [lcb, ucb],
                  "ci_desc95": list(fisher_ci_z(r, N_BLK, Z_DESC)), "verdict": verdict}
        logline(f"Q-A {nm} ρ={r:.4f} [{lcb:.3f},{ucb:.3f}] => {verdict}")

    # ---------------- Q-B ----------------
    dvals = np.array([float(D[nm].mean()) for nm in perm_keys])
    order_lb = sorted(range(len(perm_keys)), key=lambda i: (dvals[i], perm_keys[i]))
    rank_map = 1 + order_lb.index(0)
    med_shuf = float(np.median(dvals[1:]))
    sd_shuf = float(np.std(dvals[1:], ddof=1))
    d_obs = (med_shuf - dvals[0]) / sd_shuf
    n_lbl = len(perm_keys)
    qb_branch = ("ANSWER_YES" if rank_map == 1 else "ANSWER_NEGATIVE" if rank_map == n_lbl
                 else "WEAK-YES" if rank_map == 2 else
                 "WEAK-NEG" if rank_map == n_lbl - 1 else "UNANSWERABLE")
    lr_pub = None
    if qb_branch == "WEAK-YES":
        p_ex = p_rank_exact(d_obs, 2, n_lbl - 1)
        p_mc = p_rank_mc(d_obs, 2, n_lbl - 1)
        lr_pub = {"target_rank": 2, "delta_obs": d_obs, "p_alt_exact": p_ex,
                  "p_alt_mc": p_mc, "p_null": P_EXACT, "LR": p_ex / P_EXACT,
                  "LR_mc_check": p_mc / P_EXACT, "pre_reg_LR_2p29sigma": LR_PRE_REG}
    elif qb_branch == "WEAK-NEG":
        p_ex = p_rank_exact(-d_obs, 2, n_lbl - 1)
        p_mc = p_rank_mc(-d_obs, 2, n_lbl - 1, seed=772)
        lr_pub = {"target_rank": n_lbl - 1, "delta_obs": d_obs, "p_alt_exact_mirror": p_ex,
                  "p_alt_mc_mirror": p_mc, "p_null": P_EXACT, "LR": p_ex / P_EXACT,
                  "LR_mc_check": p_mc / P_EXACT, "mirror_note": "LR(r=20|−Δ)=LR(r=2|+Δ)"}
    logline(f"Q-B r={rank_map}/{n_lbl} Δ_obs={d_obs:.2f}σ => {qb_branch}")

    # ---------------- bootstrap/Q-C/геометрия (numpy, идентично r2) ----------------
    A_shuf = np.stack([np.asarray(D[nm]) for nm in shuf_names])
    A_c5 = np.asarray(D["C5map"])
    A_c0 = np.asarray(D["C0map"])
    A_c0p = np.asarray(D["C0pmap"])
    rb = np.random.default_rng(SEED)
    IDX = rb.integers(0, n_docs, size=(NBOOT, n_docs), dtype=np.int32)
    dc0, dc0p = [], []
    for row in IDX:
        S = A_shuf[:, row].mean(1)
        sd_b = float(np.std(S, ddof=1))
        if sd_b <= 0:
            continue
        med_b = float(np.median(S))
        dc0.append((med_b - A_c5[row].mean()) / sd_b - (med_b - A_c0[row].mean()) / sd_b)
        dc0p.append((med_b - A_c5[row].mean()) / sd_b - (med_b - A_c0p[row].mean()) / sd_b)
    dc0, dc0p = np.array(dc0), np.array(dc0p)
    if dc0.size == 0 or dc0p.size == 0:
        gate_fail.append(f"n_boot=0 (dc0={dc0.size} dc0p={dc0p.size})")
    adv5 = (med_shuf - dvals[0]) / sd_shuf
    adv_c0 = (med_shuf - float(D["C0map"].mean())) / sd_shuf
    adv_c0p = (med_shuf - float(D["C0pmap"].mean())) / sd_shuf
    d_c0, d_c0p = adv5 - adv_c0, adv5 - adv_c0p
    o3a = abs(d_c0 - (float(D["C0map"].mean()) - dvals[0]) / sd_shuf)
    if o3a > 1e-12:
        gate_fail.append(f"O3 {o3a:.1e}")
    q_lo = float(np.quantile(dc0, 0.025)) if dc0.size else float("nan")
    qp_lo = float(np.quantile(dc0p, 0.025)) if dc0p.size else float("nan")
    g_c0 = bool(d_c0 >= GATE_PT and q_lo > 0.0)
    g_c0p = bool(d_c0p >= GATE_PT and qp_lo > 0.0)
    gates_pass = g_c0 and g_c0p
    logline(f"Gate C0 Δ={d_c0:.3f} lo={q_lo:.3f} => {g_c0} | C0′ Δ={d_c0p:.3f} "
            f"lo={qp_lo:.3f} => {g_c0p}")

    cost = {"C0map": wall_c0, "C0pmap": round(wall_de + wall_c2, 1), "C1map": wall_c1,
            "C2map": round(wall_de + wall_c2, 1), "C5map": wall_c5, "C4greedy": wall_c4,
            "MERGE": round(wall_c5 + wall_c1, 1), "S0a": 0.0, "S0d": 0.0,
            **{f"S0b{j}": 0.0 for j in range(3)}, **{nm: wall_c5 for nm in shuf_names}}
    pts = sorted(({"label": nm, "cost_s": float(cost.get(nm, wall_c5)),
                   "D": float(D[nm].mean())} for nm in D), key=lambda p: (p["cost_s"], p["D"]))
    front, dmin = [], float("inf")
    for p in pts:
        if p["D"] < dmin - 1e-15:
            front.append(p)
            dmin = p["D"]
    lab_b = min(pts, key=lambda p: p["D"])["label"]
    cheap_front = [p for p in front if p["cost_s"] < CHEAP_S]
    q_c: dict = {"pareto_front": front, "best_D_label": lab_b,
                 "best_D": float(D[lab_b].mean()), "cheap_bound_s": CHEAP_S,
                 "cheapest_pareto": None}
    if cheap_front:
        lab_c = min(cheap_front, key=lambda p: p["cost_s"])["label"]
        dd_vec = np.asarray(D[lab_c]) - np.asarray(D[lab_b])
        means = np.array([dd_vec[row].mean() for row in IDX])
        se_p = float(means.std(ddof=1))
        dD = float(D[lab_c].mean() - D[lab_b].mean())
        assert dD >= -1e-15, f"Q-C ΔD<0 ({dD:.3e})"
        q_c.update({"cheapest_pareto": lab_c, "delta_D": dD, "SE_paired": se_p,
                    "sufficient": bool(dD <= Q_C_MULT * se_p)})
    q_c["units_note"] = (
        "cost_s — стены ЭТОГО T4-прогона; граница дешёвого класса CHEAP_S=446 с — CPU-пре-рег "
        "(TZ §1, '(62 pass × 72 с)/10'), единицы не сравнимы; решение Q-C от этого не зависит: "
        "самый дешёвый Парето-пункт — нулевая по cost метка (S0a/S0b*/S0d), их порядок "
        "задаётся константой 0.0, а не измеренной стеной.")
    logline(f"Q-C best={lab_b} cheap={q_c.get('cheapest_pareto')} ΔD={q_c.get('delta_D')}")

    keys = ["C0", "C0p", "C1", "C2", "C3", "C5", "dmg"]
    M = {**channels, "dmg": dmg}
    rk_mat = np.stack([np.argsort(np.argsort(M[k])).astype(float) for k in keys])
    rho = np.corrcoef(rk_mat)
    evg = np.linalg.eigvalsh(rho)[::-1]
    pc1 = float(evg[0] / evg.sum())
    ci_pairs = {}
    for i in range(7):
        for j in range(i + 1, 7):
            dec = (keys[j] == "dmg" and keys[i] != "dmg")
            ci_pairs[f"{keys[i]}|{keys[j]}"] = {
                "rho": float(rho[i, j]),
                "ci": list(fisher_ci_z(float(rho[i, j]), N_BLK, Z_DEC if dec else Z_DESC)),
                "decisive": bool(dec)}
    jm = ("C0map", "C1map", "C2map", "C5map", "C4greedy")
    jac = [{"pair": f"{jm[i]}|{jm[j]}",
            "jaccard": float(len(labels[jm[i]] & labels[jm[j]])
                             / len(labels[jm[i]] | labels[jm[j]]))}
           for i in range(len(jm)) for j in range(i + 1, len(jm))]

    verified = not gate_fail
    qb_status = qb_branch if verified else "NOT_VERIFIED"
    # NO_CHEAP_FRONT — защитная ветка: zero-cost метки всегда во front (сортировка по
    # (cost,D), у S0a* cost=0), но при пустом D-словаре ветка достижима — не мёртвый код
    qc_status = ("NOT_VERIFIED" if not verified else "DESCRIPTIVE" if not gates_pass
                 else "NO_CHEAP_FRONT" if q_c.get("sufficient") is None
                 else "SUFFICIENT" if q_c["sufficient"] else "NOT_SUFFICIENT")

    obj = {
        "meta": {"exp": "exp128-K", "tz": TZ_REF,
                 "machine": "kaggle-t4 (readout/softmax GPU; Σ/каналы/квант/bootstrap CPU — код r2)",
                 "marker": "TB8_K_DONE",
                 **_provenance(),
                 "kernel_runtime_path": os.path.abspath(__file__),
                 "seed": SEED,
                 "device": torch.cuda.get_device_name(0), "store": STORE,
                 # sha стора — ДАННЫЕ, не код: ключ path рядом с *_sha256 уводит ключ в
                 # data-ветку гейта (gate_provenance :269-278), иначе _walk_provenance
                 # привязал бы store_sha256 к script этого же узла = ложный P4 (круг 4).
                 # Путь — домашний оригинал стора (откуда и считался sha в STORE_SHA256).
                 "store_sha256": store_sha, "path": LOCAL_STORE_ORIGINAL,
                 "strata": {"main": "in_doc%4==0", "c4": "in_doc%8==0",
                            "n_shuffle": N_SHUF},
                 "versions": {"torch": torch.__version__, "cuda": str(torch.version.cuda),
                              "numpy": np.__version__},
                 "n_docs": n_docs, "main_pos": int(idx_main.size),
                 "c4_pos": int(idx_c4.size), "n_boot": int(dc0.size),
                 "wall_total_s": round(time.time() - T0, 1)},
        "gates": {"gate_fail": gate_fail, "G_a": g_a, "G_C5_identity_rel": g_ident,
                  "O1": o1, "O1_pre_sym": o1_pre, "O2": o2, "O3": o3a, "O4": o4,
                  "min_eig_sigma": min_ev,
                  "G_shuffle_unique": [len(set(shas)), len(perm_keys)],
                  "G_blocks": [ok_bits, row_ind], "verified": verified},
        "claim": {
            "machine": "TB8 r11-машина на Kaggle T4 (ось D редундантности к CPU-прогону). "
                       "Исполняемые правила (самообъясняющий claim, прав.10): pool_rule — "
                       "paired bootstrap по документам, NBOOT=10^4, один пул IDX на все "
                       "сравнения; гейт C0/C0′ раздельно: точка Δ_X≥1.82·sd_null И нижняя "
                       "граница двустороннего 95% paired-CI(Δ_X)>0, med/sd внутри ресемпла; "
                       "Q-B: ранг C5map среди 21 метки (1→ANSWER_YES, 2→WEAK-YES с LR из "
                       "согласованной модели 3.05:1, 20→WEAK-NEG зеркалом, 21→ANSWER_NEGATIVE, "
                       "иначе UNANSWERABLE); Q-A: Spearman канал↔C4-ущерб, решающий CI z=2.865 "
                       "против 0.5; Q-C: только при пройденном гейте C0, ΔD самого дешёвого "
                       "Парето-пункта от best_D ≤1.645·SE_paired (тот же IDX) ⇒ SUFFICIENT; "
                       "D — readout z=H@Eᵀ и fp64 softmax-KL на T4, каналы — тот же CPU-код r2.",
            "tz": "docs/TZ_E16S_SB6_TB8.md §1/§9",
            "qa_verdicts": {k: v["verdict"] for k, v in qa.items()},
            "qb": qb_status, "qc": qc_status,
            "qc_note": "Q-C описателен без пройденного гейта C0 (DESCRIPTIVE); cost_s в qc — "
                       "стены T4-прогона, CHEAP_S=446 с — CPU-пре-рег, решение от единиц "
                       "стены не зависит (см. qc.units_note)",
            "c1_device_note": f"правило пре-рег TZ r15: сравнение C1map/MERGE между "
                              f"устройствами только при labels_equal; замерено: flips="
                              f"{flips}/{idx_main.size}, labels_equal={c1_flip['labels_equal']}",
            "gates_c0": {"C0": g_c0, "C0p": g_c0p}},
        "c1_argmax_flips": c1_flip,
        "qa": qa,
        "qb": {"labels": perm_keys, "D": [float(x) for x in dvals], "rank_map": rank_map,
               "p_exact": P_EXACT, "alpha_family": ALPHA_FAM, "med_shuf": med_shuf,
               "sd_shuf": sd_shuf, "delta_obs_sigma": d_obs, "power_prereg": LR_TABLE,
               "lr_publish": lr_pub, "branch": qb_branch},
        "gate_c0": {"adv": {"C5": adv5, "C0": adv_c0, "C0p": adv_c0p},
                    "delta": {"C0": d_c0, "C0p": d_c0p},
                    "ci_lo_95": {"C0": q_lo, "C0p": qp_lo},
                    "n_boot": int(dc0.size), "pass": {"C0": g_c0, "C0p": g_c0p}},
        "qc": q_c,
        "geometry": {"channels": keys, "rho": [[float(x) for x in r_] for r_ in rho],
                     "ci": ci_pairs, "pc1_share": pc1, "jaccard_top16": jac},
        "scores": {k: [float(x) for x in v] for k, v in channels.items()},
        "c1_usage": [float(x) for x in usage],
        "c4": {"dmg": [float(x) for x in dmg], "base_D": float(d_base.mean()),
               "wall_s": wall_c4, "n_pass": 65},
        "alloc": {k: sorted(int(x) for x in v) for k, v in labels.items()},
        "D_mean": {k: float(v.mean()) for k, v in D.items()},
        "D": {k: [float(x) for x in v] for k, v in D.items()},
        "walls": {"pass_s": wallp, "wall_to_pilot_end_s": wall_to_pilot_end,
                  "fp_c1_s": wall_c1,
                  "c0_s": wall_c0, "de_s": wall_de,
                  "c2_s": wall_c2, "c3_s": wall_c3, "c5_s": wall_c5, "sigma_s": t_sigma,
                  "c4_s": wall_c4},
        "sigma_seed_3draw": float(np.std([float(D[f"S0b{j}"].mean())
                                          for j in range(3)], ddof=1)),
    }
    dump_json(obj, ART)
    logline(f"ARTEFACT {ART} verified={verified} QB={qb_status} QC={qc_status} "
            f"wall={obj['meta']['wall_total_s']}s")
    print(f"TB8_K_DONE verified={verified} QB={qb_status} QC={qc_status} "
          f"rank={rank_map} gates_c0={g_c0}/{g_c0p}", flush=True)
    return 0 if verified else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):   # штатное завершение
            raise
        dump_failure(exc, "budget")                          # SystemExit(str) = бюджет
        print(f"TB8_K_INTERRUPTED {exc}", flush=True)
        raise
    except Exception as exc:                # noqa: BLE001 — крах не молчит
        dump_failure(exc, "crash")
        print(f"TB8_K_INTERRUPTED {exc}", flush=True)
        raise

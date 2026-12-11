#!/usr/bin/env python
"""E16s TB9-F TRUE: пере-сборка карты «важности размерностей» на ИСТИННОЙ кривизне KL.

Провенанс дефекта (числа из /tmp/true_hess.py, 09.12):
  diag G_опубл = Σ_i p_i E_i² (сырой 2-й момент, без вычитания среднего) → Σ=98651.2
  diag H_истин = Σ_i p_i(δ_ij−p_j)E_i² (дисперсия)                       → Σ=0.2629
  0.5δᵀHδ=0.2637 против измер KL/α²=0.236 (отношение 1.117) ⇒ H воспроизводит кривизну;
  0.5δᵀGδ=1.04e5 ⇒ опубликованная G завышена в 4.4e5 раз, r(diagG,H)=0.58.
Вопрос (пишется до данных): если ранжировать размерности по H, а не по G, — выигрывает ли
карта у случайного выбора того же размера при равном бюджете? (В tb9_dim_alloc_r1 на G —
проигрывала: Q1.)

Дизайн: руки = {mapH, mapG, rand} × budget ∈ {0.1,0.25,0.5}; метрика kld_sub (2609) +
flip_sub; массы возврата выравниваются свап-жадностью, разброс — в артефакт.
Гейт G1: S=all ⇒ kld=0 РОВНО. G2: rand-полоса (3 seed) обязана быть непустой.
"""
import hashlib, json, os, sys, time, traceback
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.artifact_io import dump_json_atomic  # noqa: E402

STORE = '/data/e16s_sb2/sb2_store_b4.pt'
OUT = ROOT / 'results/E16s/tb9_fisher_true_r1.json'
LOG = ROOT / 'logs/E16s/tb9_fisher_true_r1.log'
CHUNK = 512; SEED = 11; RUN_NAME = 'tb9_fisher_true_r1'
T0 = time.time()
FAILS: list[str] = []


def log(m: str) -> None:
    line = f'[{time.time()-T0:8.1f}s] {m}'
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def lsm(Z: np.ndarray) -> np.ndarray:
    # нормализация — копия проверенной из tb9_dim_alloc.py:120-122
    Z = Z - Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


def main() -> int:
    LOG.unlink(missing_ok=True)
    try:
        import trackio
        global RUN
        RUN = trackio.init(project='prism', name=RUN_NAME, group='CPU', config={
            'device': 'cpu', 'store': STORE, 'revision': 'r1', 'seed': SEED,
            'script_sha': sha256_file(Path(__file__)),
            'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'log': str(LOG)})
    except Exception as e:  # noqa: BLE001
        RUN = None
        log(f'trackio init FAILED: {type(e).__name__}: {e}')

    def stage(nm):
        if RUN is not None:
            try:
                RUN.log({'stage': nm, 'stage_s': time.time() - T0}, step=time.time() - T0)
            except Exception:  # noqa: BLE001
                pass

    avail = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_AVPHYS_PAGES') / 2**30
    log(f'start avail={avail:.1f}G')
    if RUN is not None:
        try:
            RUN.log({'t0': 0.0, 'avail_gb': round(avail, 1)}, step=0.0)
        except Exception:  # noqa: BLE001
            pass
    st = torch.load(STORE, map_location='cpu', weights_only=False)
    hF = st['h_F'].float().numpy(); hQ = st['h_Q'].float().numpy()
    rows = st['rows'].numpy(); Es = st['E_F'].float().numpy()[rows]; del st
    n, d = hF.shape
    E64 = np.ascontiguousarray(Es.astype(np.float64)); E2 = E64 * E64
    Esub = np.ascontiguousarray(E64.T)                       # (1024,2609)
    dQ = (hQ - hF).astype(np.float64)
    log(f'store: n={n} d={d} n_rows={Es.shape[0]}')
    stage('curvature')

    # --- 1. две карты на одинаковом проходе: G (сырой момент, как опубликовано) и H (дисперсия)
    H = np.zeros(d); Graw = np.zeros(d); tot_p = 0.0
    for s in range(0, n, CHUNK):
        Z = hF[s:s+CHUNK].astype(np.float64) @ E64.T
        p = np.exp(lsm(Z))
        m1 = p @ E64; m2 = p @ E2
        H += (m2 - m1 * m1).sum(0)
        Graw += m2.sum(0)
        tot_p += float(p.sum())
        del Z, p, m1, m2
    H /= n; Graw /= n
    if (H <= 0).any():
        FAILS.append(f'H неположительна: min={H.min():.3e}')
    r_gh = float(np.corrcoef(Graw, H)[0, 1])
    log(f'карты: ΣG={Graw.sum():.4g} ΣH={H.sum():.4g} отношение={Graw.sum()/H.sum():.3g} r={r_gh:.4f}')
    stage('arms')

    def kld_of(keep: np.ndarray) -> tuple[float, float]:
        kf = keep.astype(np.float64); tot = 0.0; fl = 0
        for s in range(0, n, CHUNK):
            e = min(n, s + CHUNK)
            Z = hF[s:e].astype(np.float64) @ Esub
            P = lsm(Z); p = np.exp(P)
            dZ = ((dQ[s:e] * (1.0 - kf))[None, :] @ Esub).astype(np.float64)
            t = Z.argmax(1)
            fl += int((t != (Z + dZ).argmax(1)).sum())
            tot += float((p * (P - lsm(P + dZ))).sum())
            del Z, P, p, dZ
        return tot / n, fl / n

    rng = np.random.default_rng(SEED)
    arms: dict[str, list] = {}

    def match_mass(sel: np.ndarray, ref_sum: float, w: np.ndarray) -> np.ndarray:
        """Свап-жадность в ОБЕ стороны: если массы не хватает — меняем самый дешёвый индекс
        внутри S на самый дорогий вне S, если избыток — наоборот. (Односторонний вариант,
        который я написала сначала, на rand-руке не выравнивал вовсе: само-аудит 09.12.)
        Размер sel не меняется."""
        sel = np.sort(sel.astype(np.int64)); cur = float(w[sel].sum())
        rel = abs(cur - ref_sum) / max(ref_sum, 1e-30)
        full = np.zeros(len(w), bool); full[sel] = True
        for _ in range(20 * len(sel)):
            rel = abs(cur - ref_sum) / max(ref_sum, 1e-30)
            if rel <= 0.005:
                return sel
            if cur < ref_sum:                       # добавить массы
                inn = int(sel[np.argmin(w[sel])]); ext = int(np.flatnonzero(~full)[np.argmax(w[~full])])
                gain = w[ext] - w[inn]
            else:                                   # убрать массы
                inn = int(sel[np.argmax(w[sel])]); ext = int(np.flatnonzero(~full)[np.argmin(w[~full])])
                gain = w[ext] - w[inn]
            if gain >= 0.0:
                return sel                          # дальше только хуже (упор в достижимый экстремум)
            full[inn] = False; full[ext] = True
            sel = np.flatnonzero(full); cur = float(w[sel].sum())
        log(f'  match_mass: не сошлась, |Δмассы|/ref={rel:.4f}')
        return sel

    results = {}
    unmatched: dict[str, float] = {}
    for fr in (0.10, 0.25, 0.50):
        k = int(round(fr * d))
        oh = np.argsort(-H); og = np.argsort(-Graw)
        ref = float(H[oh[:k]].sum())                 # все руки одного бюджета — на одну сумму по H
        selH = match_mass(oh[:k], ref, H)
        selG = match_mass(og[:k], ref, H)
        selR = match_mass(rng.choice(d, k, replace=False), ref, H)
        for nm, sel in (('mapH', selH), ('mapG', selG), ('rand', selR)):
            keep = np.zeros(d, bool); keep[sel] = True
            kk, ff = kld_of(keep)
            mass = float(H[sel].sum() / H.sum())
            unmatched[f'{nm}_f{fr:g}'] = abs(mass - ref / H.sum()) / (ref / H.sum())
            results[f'{nm}_f{fr:g}'] = [kk, ff, mass]
            log(f'  {nm}_f{fr:g}: KLD={kk:.5f} flip={ff:.4f} массаH={mass:.4f} k={k}')
            if RUN is not None:
                try:
                    RUN.log({'kld': kk, 'flip': ff, 'massH': mass,
                             'arm': f'{nm}_f{fr:g}'}, step=time.time() - T0)
                except Exception:  # noqa: BLE001
                    pass
        stage(f'budget_{fr}')

    # --- нулевая полоса rand: 3 seed на бюджете 0.25
    band = []
    for sd in (101, 202, 303):
        r2 = np.random.default_rng(sd)
        keep = np.zeros(d, bool); keep[r2.choice(d, 256, replace=False)] = True
        band.append(kld_of(keep)[0])
    spread = float(max(band) - min(band))
    log(f'нулевая полоса rand@0.25: {[round(b,5) for b in band]} spread={spread:.5f}')
    worst = max(unmatched.values())
    log(f'G4 выравнивание масс: max|Δмассы|/ref = {worst:.5f}')
    if worst > 0.01:
        FAILS.append(f'G4 массы не выровнены: max rel diff={worst:.4f} > 0.01 — сравнение невалидно')
    if not band or spread < 0:
        FAILS.append('G2 rand-полоса пуста')
    keep_all = np.ones(d, bool)
    k0, f0 = kld_of(keep_all)
    if abs(k0) > 1e-12 or f0 != 0:
        FAILS.append(f'G1 identity: kld={k0} flip={f0}')
    log(f'G1 identity: kld={k0:.3e} flip={f0}')

    mk = 'mapH_f0.25'; rk = 'rand_f0.25'; gk = 'mapG_f0.25'
    q1 = {'mapH_minus_rand': results[mk][0] - results[rk][0],
          'mapG_minus_rand': results[gk][0] - results[rk][0],
          'null_band_spread': spread,
          'verdict_H_better': bool(results[mk][0] < results[rk][0] - spread),
          'verdict_G_better': bool(results[gk][0] < results[rk][0] - spread)}
    log('Q1: ' + json.dumps(q1, ensure_ascii=False))
    art = {
        'meta': {'run': RUN_NAME, 'revision': 'r1', 'store': STORE, 'seed': SEED,
                 'object': 'прод-B: квантуется только h; S = размерности, возвращённые в fp32',
                 'map_H_def': 'diag Eᵀ(diag p − ppᵀ)E = Σ_i p_i(E_ij²) − (Σ_i p_i E_ij)², среднее по позициям (истинная дисперсия)',
                 'map_G_def': 'Σ_i p_i E_ij² (сырой 2-й момент) — ПОВТОР опубликованной tb9_dim_alloc карты',
                 'mass_match_target': 'сумма по H у всех рук одного бюджета, свап-жадность, порог 0.5 %',
                 'r_GH': r_gh, 'sumG': float(Graw.sum()), 'sumH': float(H.sum()),
                 'script': str(Path(__file__).resolve()), 'script_sha': sha256_file(Path(__file__)),
                 'git_commit': os.popen('git -C %s rev-parse HEAD' % ROOT).read().strip(),
                 'n_pos': int(n), 'd_hidden': int(d), 'n_rows': int(Es.shape[0]),
                 'wall_s': round(time.time() - T0, 1), 'avail_before_gb': round(avail, 1),
                 'gate_fails': FAILS},
        'arms': {k: {'kld': v[0], 'flip': v[1], 'massH': v[2]} for k, v in results.items()},
        'mass_match_residual_rel': unmatched,
        'null_band_rand_025': band, 'Q1': q1,
    }
    dump_json_atomic(OUT, art, allow_nan=False)
    log(f'артефакт {OUT} gate_fails={FAILS}')
    if RUN is not None:
        try:
            RUN.log({'status': 'ok' if not FAILS else 'gate_fail', 'duration': time.time() - T0,
                     'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S')}, step=time.time() - T0)
            RUN.finish()
        except Exception as e:  # noqa: BLE001
            print(f'trackio finish failed: {e}', file=sys.stderr)
    return 0 if not FAILS else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        try:
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG, 'a') as f:
                f.write('CRASH\n' + traceback.format_exc())
        except Exception:  # noqa: BLE001
            pass
        sys.exit(2)

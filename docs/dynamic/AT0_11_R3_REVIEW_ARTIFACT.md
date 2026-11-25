# Внешнее ревью артефактов: ревизии AT0_11 r3 + AT0_11de r2

Промпт: docs/dynamic/PROMPT_AT0_11_R3_REVIEW_ARTIFACT.md (sha 3d5b6f5c1e6a1653)
Ревьюируемые артефакты (до disk-only патча): at0_11_answer_path_r3.json d6bfb6fdf5a95ca9, at0_11de_decomp_r2.json bfc4188eb5df5b85 (после патча 49a872f4a2ed7ef6 / 892e9c682c5868b4)

```


1. OK Провенанс: все 7 ключей provenance_11 diff ≤1.89e-4 (≤1e-3), sign_match=22; provenance_11de ≤1.35e-4; пересчитанные diff совпадают с полями в точности (B_rho 9.0664e-05, D_null_p99_abs 1.8855e-04, E_r1 1.3490e-04).
2. OK Все вердикты вытекают из чисел по пре-рег правилам: A (0.5783>5.7e-6, ΔL23−L6>0), B (0.2580>0.0905, ρ=0.1594>0, p=0.0<0.05), C (0.04483>0.03810), d2 (0.28931>0.04695), d3 (p_correct=0/200<0.05), E (r2 p=0.0 значимо, r1 p=0.05 незначимо); D: sign_match=22, sign_gate_ok=false (22<24) → в verdicts ровно NO_LINK, WEAK_LINK только в exploratory_note как пометка.
3. OK published_prev (r2a: 313203051ed0d5a3 / r1: d920646ab90ee7c0) — sha совпадают с фактическими файлами и их verdicts; prev в verdicts_delta совпадает с published_prev.verdicts; оба старых вердикта сохранены.
4. OK observable_revision с причиной в обоих; опубликованы старая и новая ACF с нулями и вердиктами (C: 0.6146<0.6238→STATIONARY, 0.04483>0.03810→DYNAMIC; d2: 0.9875>0.9845, 0.28931>0.04695); series_note «mass128 ≠ t128» присутствует в block_C.
5. OK gates_revision в обоих объясняет правку после ABORT 20:52 (C1/C2 1e-4→1e-3, C3 — A выведен); A_L23 gated:false, ratio 4.14 (тяжелохвостый нуль, причина в поле); остальные 6 блоков 0.9404…1.0748 — все в [0.75,1.30].
6. FAIL status=ok, маркеры AT0_11_R3_DONE/AT0_11DE_R2_DONE, n_docs=32, S=128, B=200, seed=11, JSON без NaN, trackio.ok=false (ImportError httpx), стор существует (58KB, m23/d23/t128/mass128 [32,128]+docs[32]) — но в артефактах НЕТ поля sha256 стора: поле "store" только путь, фактический sha 863e8cf5b7398229 в JSON отсутствует (grep 0 совпадений).
ИТОГ_ART: REVISE
FIX: добавить в оба артефакта поле sha256 стора (store/at0_11_r3/series.npz = 863e8cf5b7398229…) disk-only реанализом без перепуска стора; проверенные sha артефактов: at0_11_r3 d6bfb6fdf5a95ca9, at0_11de_r2 bfc4188eb5df5b85.
AT0_11_R3_ART_REVIEW_DONE
SUBAGENT_RC=0
```



## Review

- Correct:
  - r2's declared crash class is actually fixed: every cross-doc pooling site is `np.concatenate` (axis-0, length-agnostic); the only `np.stack` calls are intra-doc (layers in `run_doc`) or over arrays already cropped to a uniform min (`Lt` in C4, `Lc` in OWN); traj row-count is structurally constant =24, so the crops are no-ops. Verified by exhaustive enumeration of all concatenate/stack/fft/norm sites in `/tmp/dig_r2b.py`.
  - Incremental save design (F.npz before hands, per-hand npz before analysis) means even the crash below loses no data.
  - Q3 math: D=c·X ⇒ fD=fX (c² cancels) ⇒ S1=1 and S4=1 exactly — S≥3 threshold is NOT inflated by D–X correlation; metric rises only when D's energy sits outside the calib top-64 basis / in dropped high-freq bins more than X's.
- Finding: **P0 — the 80-min eater that survived r2b**: C1 will crash at `fX = float(np.sum((Xtest @ V.T) ** 2) / ...)`. `Xcal_c` = concat of slF[14], slF[37] has shape (M,1024) with M = L14+L37 ≤ 2×256 = 512 < 1024 (calib_pins `max256` cap). `np.linalg.svd(Xcal_c, full_matrices=False)` on a **wide** matrix returns `vh` of shape (M,1024) → `V = vh.T[:64]` is (64,M) → `Xtest (Nt,1024) @ V.T (M,64)` has mismatched core dims → `ValueError`. The script dies in analysis after FP pass + both hands — same "died in analysis after the long pass" class as r2, one line deeper. Evidence: numpy reduced-SVD contract `vh:(K,N), K=min(M,N)`; r2 never reached this line (it died at `np.stack` before the SVD), so it was never exercised. Gate G5 tested SVD on the **square** `np.eye(1024)` — reduced==full there — so it actively masked the defect (p.11e: gate's object ≠ asserted object).
  - Smallest fix (offline recomputation script, NOT the running process): `V = np.linalg.svd(Xcal_c, full_matrices=True)[2][:64]` (rows of full `vh` = top-64 right singular vectors; no `.T`), plus `print Xcal_c.shape[0]` as the one-line confirmation.
- Finding: **P1 — two of the five gates are tautologies and never fail**: G1 `concatenate((3,4),(5,4)).shape==(8,4)` is mathematically always true; G3 `abs(1 - mean(full)/mean(full)) < 1e-12` is the identity 0 for any array. Neither simulates the declared defect (stack/concat over different-length docs). Verified symbolically — I have no python exec in this session, so this is deduction, not exec (flagged per p.2/p.11).
  - Proposed known-answer check on S quantities (offline from F.npz only, no model, no re-run): **identity hand D:=X ⇒ fD:=fX ⇒ S1 must equal 1.0000** (float64 eps); C4: Dt4:=Xt ⇒ removed_noise==removed_signal ⇒ S4=1.0000. This validates the S-formula arithmetic with an answer known before data.
- Finding: **P2 — recoverability gap (Q4)**: math is fully recomputable from `F.n

---
## ADDENDUM родителя — верификация и disposition (родитель перепроверил сам)
```
46b3a664c91c41b98825ed13cc730354362a3b5d77ca42d876e9ce64494ecbac  /tmp/dig_r2b.py
d60437932bfede52f1469e1a2afd2f410d164e162df1fc8e8cf4b21241873cf6  /tmp/dig_r2b_analyze.py
```
P0 ПОДТВЕРЖДЁН независимо: (1) гейт на широкой (8,1024) — ValueError, reduced vh=(M,N);
(2) НОВАЯ находка родителя: даже на КВАДРАТНОЙ .T[:64] берёт СТОЛБЦЫ vh (правые сингвекторы — СТРОКИ):
доля planted-энергии 1.0000 у vh[:64] против 0.1321 у vh.T[:64] (замер в сессии) — т.е. дефект глубже,
чем «upr-only wide»; (3) опубликованные числа DIG r1 НЕ затронуты (в r1 C1=FFT-полосы, C2=LS-fit,
svd только compute_uv=False) — вердикты в силе; (4) G5 на np.eye маскировал (п.11e принят).
Действие: идущий процесс НЕ трогается (п.7); сохранённые npz пересчитываются
/tmp/dig_r2b_analyze.py (V=full vh[:64]; гейты G1 planted-wide/G2 ортонорм/G3 старая конструкция обязана
падать/G4 S(D=cX)=1 — прогнаны ДО данных, GATES_OK; числа → /tmp/dig_r2b/results_fixed.json).
Долг в печать: базис из 2 calib-доков (M≈512 строк) — M-спаренный null в r3.
DIGR2B_REVIEW_DONE (закрыто родителем)

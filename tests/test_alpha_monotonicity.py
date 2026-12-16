"""Гейт монотонности по alpha: какое множество метрик имеет право на гейт.

Происхождение: ответ внешнему разбору `docs/e16_review_add.md` п.1
(sha256 `ecad0899b801edf8…`), диспозиция
`docs/dynamic/E16_REVIEW_ADD_DISPOSITION_R1.md`.

Внешняя модель утверждала: (а) на сферической ХОРДЕ гейт монотонности может сработать
вхолостую; (б) интерполяция ПОСЛЕ нормировки превращает монотонность в строгое тождество.
Оба проверяются на синтетике, модели не нужны.

Дизайн проб: вектор FP и вектор Q4 берутся с РАЗНЫМИ нормами (как у реальных состояний
квантованной и эталонной моделей) и с тяжёлым выбросом в 5 координатах (автограф
квантования). Нарушение монотонности = любой рост d(FP, mix(alpha)) по сетке alpha.

Смысл ассертов (порядок важности):
  1) euclid/sph/rms обязаны быть монотонны ВСЕГДА — иначе машина смешивания сломана;
  2) спектральный функционал обязан НЕ быть монотонным — это позитивный контроль того,
     что проб умеет ловить нарушение. Если он станет монотонным, проб тавтологичен
     и ничего не проверяет (AGENTS п.11d).
"""

import numpy as np

H = 1024
N_DOCS = 200
N_ALPHA = 41
EPS = 1e-12


def _rms(x):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)


def _sph(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + EPS)


def _cosd(a, b):
    return 1.0 - ((a * b).sum(-1) / (np.linalg.norm(a, axis=-1)
                                     * np.linalg.norm(b, axis=-1) + EPS))


def _violations(d_of_alpha):
    """1, если последовательность не убывает (строго, с допуском EPS)."""
    return int(np.any(np.diff(d_of_alpha) > 1e-12))


def _pairs(rng):
    """Пара (q4, fp) с разными нормами; каждый второй док — с тяжёлым выбросом."""
    fp = rng.normal(size=H)
    q4 = rng.normal(size=H) * rng.uniform(0.3, 3.0)
    if rng.random() < 0.5:
        q4[:5] += 8.0
    return q4, fp


def measure(seed=0, n=N_DOCS):
    """Таблица «метрика -> число нарушений монотонности по alpha»."""
    rng = np.random.default_rng(seed)
    alph = np.linspace(0.0, 1.0, N_ALPHA)
    keys = ("euclid", "sph_chord", "sph_chord_then_sph", "sph_slerp",
            "rms_chord_then_rms", "spectral_w1")
    viol = dict.fromkeys(keys, 0)
    for _ in range(n):
        q4, fp = _pairs(rng)
        mix = (1 - alph)[:, None] * q4[None, :] + alph[:, None] * fp[None, :]
        viol["euclid"] += _violations(np.linalg.norm(mix - fp[None, :], axis=-1))
        viol["sph_chord"] += _violations(_cosd(mix, fp[None, :]))
        viol["sph_chord_then_sph"] += _violations(
            np.linalg.norm(_sph(mix) - _sph(fp[None, :]), axis=-1))
        r, s = _sph(q4), _sph(fp)
        om = np.arccos(np.clip((r * s).sum(), -1 + 1e-12, 1 - 1e-12))
        geo = ((np.sin((1 - alph) * om) / np.sin(om))[:, None] * r[None, :]
               + (np.sin(alph * om) / np.sin(om))[:, None] * s[None, :])
        viol["sph_slerp"] += _violations(_cosd(geo, fp[None, :]))
        viol["rms_chord_then_rms"] += _violations(
            np.linalg.norm(_rms(mix) - _rms(fp[None, :]), axis=-1))
        # спектральный функционал: профиль сингулярных чисел (H//32, 32), топ-8, W1
        def sv(x):
            return np.linalg.svd(x.reshape(H // 32, 32), compute_uv=False)[:8]
        base = sv(fp)
        viol["spectral_w1"] += _violations(
            np.array([np.abs(sv(m) - base).sum() for m in mix]))
    return viol, n


def test_gated_metrics_are_monotone():
    viol, n = measure()
    for k in ("euclid", "sph_chord", "sph_chord_then_sph", "sph_slerp",
              "rms_chord_then_rms"):
        assert viol[k] == 0, f"{k}: {viol[k]}/{n} нарушений монотонности — смешивание сломано"


def test_spectral_metric_is_not_monotone():
    """Позитивный контроль: проб обязан видеть нарушение, иначе он тавтология."""
    viol, n = measure()
    assert viol["spectral_w1"] > 0, (
        f"спектральный функционал вышел монотонным ({viol['spectral_w1']}/{n}) — "
        "проб перестал различать классы метрик, доверять ему нельзя")


def test_probe_is_seed_stable():
    a, _ = measure(seed=1)
    b, _ = measure(seed=2)
    gated = ("euclid", "sph_chord", "sph_chord_then_sph", "sph_slerp",
             "rms_chord_then_rms")
    assert all(a[k] == b[k] == 0 for k in gated)
    assert a["spectral_w1"] > 0 and b["spectral_w1"] > 0


if __name__ == "__main__":
    v, n = measure()
    print(f"N={n} пар векторов, H={H}, alpha-сетка {N_ALPHA} точка (0..1)")
    for k, x in v.items():
        print(f"  {k:22s} нарушений монотонности: {x}/{n}")

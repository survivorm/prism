#!/usr/bin/env bash
# E16s SB5 r5: T4-GPU ОДНОСЕССИОННЫЙ прогон (TZ §8c.6: стадии S0–S5 внутри одного ядра).
# Один запуск = build → push (если не BUSY) → ожидание → pull → декод артефактов/чекпоинтов.
# Машина сама останавливается: BUDGET 3600 s (RC=2, SB5_BUDGET_EXCEEDED), backstop 7200 s,
# Kaggle-хардтайм — backstop'ами выше; сессионный луп r4 здесь не нужен (TZ §8c.4: r5 ≈ 10–15 мин
# на 512 доков + load; машинный BUDGET 3600 s — потолок).
#
#   ./tools/kaggle_sb5_r5.sh [--wait-only] [--docs 512]
#
# Выходы: 0 сессия COMPLETE с маркером; 3 на Kaggle уже идёт (не пушим); 1 ошибка (в т.ч.
# пустой харвест — потеря работы НЕ молчит).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python3}
REF=voroninmichael/prism-e16s-sb5-restore
KDIR=${KSB5R5_DIR:-/tmp/ksb5r5}
DOCS=${KSB5_DOCS:-512}
DEADLINE_S=${KSB5R5_DEADLINE:-9000}   # ожидание сессии, с (backstop 7200 + очередь/IO)
OUT=${KSB5R5_OUT:-/data/e16s_sb5_r5}
WAIT_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wait-only) WAIT_ONLY=1; shift ;;
    --docs) DOCS=$2; shift 2 ;;
    *) echo "неизвестный флаг $1"; exit 1 ;;
  esac
done
mkdir -p "$OUT"
status_of() { timeout 120 kaggle kernels status "$REF" 2>&1 | tail -1; }

if [[ $WAIT_ONLY -ne 1 ]]; then
  # 1. Сборка (внутри билдера: flat-import гейт + export-check с побитовой сверкой)
  "$PY" experiments/e16/sb5_kaggle_build_r5.py --dir "$KDIR" --docs "$DOCS" --session s1 \
    || { echo "SB5_R5_FAIL build"; exit 1; }
  # 2. BUSY-гейт: если ядро уже идёт — не пушим (flock-логика r4)
  R=$(status_of)
  case "$R" in
    *RUNNING*|*QUEUED*|*RUNNING_KERNEL*) echo "SB5_R5_BUSY: $R — не пушим; ждём через --wait-only"; exit 3 ;;
  esac
  # 3. Push
  timeout 300 kaggle kernels push -p "$KDIR" >/tmp/ksb5r5_push.log 2>&1 \
    || { echo "SB5_R5_FAIL push: $(tail -3 /tmp/ksb5r5_push.log)"; exit 1; }
  echo "push ok: $(tail -1 /tmp/ksb5r5_push.log)"
fi

# 4. Ожидание (по status, не по намерению)
DL=$(( $(date +%s) + DEADLINE_S )); LAST=""
while [[ $(date +%s) -lt $DL ]]; do
  ST=$(status_of); LAST=${ST##* }
  case "$ST" in
    *COMPLETE*) break ;;
    *ERROR*|*FAILED*|*CANCEL*) echo "SB5_R5_FAIL kernel: $ST"; exit 1 ;;
  esac
  sleep 120
done
[[ "$LAST" == *COMPLETE* ]] || { echo "SB5_R5_TIMEOUT ожидание $DEADLINE_S с (status=$LAST) — ждём дальше через --wait-only"; exit 1; }
echo "ядро COMPLETE"

# 5. Pull
rm -rf "$OUT/out"; mkdir -p "$OUT/out"
timeout 900 kaggle kernels output "$REF" -p "$OUT/out" >/tmp/ksb5r5_pull.log 2>&1 \
  || { echo "SB5_R5_FAIL pull: $(tail -3 /tmp/ksb5r5_pull.log)"; exit 1; }

# 6. Декод артефактов/чекпоинтов из лог-маркеров (Kaggle обрезает stdout — б64 в логе)
"$PY" - "$OUT" <<'PY'
import base64, json, pathlib, re, sys
out = pathlib.Path(sys.argv[1])
txt = "\n".join(p.read_text(errors="ignore") for p in out.rglob("*") if p.is_file())
ok = True
for mark, sub in (("SB5B64_ART", "artifacts"), ("SB5B64_CKPT", "ckpts")):
    pat = re.compile(mark + r"_BEGIN\s+([A-Za-z0-9+/=]+)\s+" + mark + r"_END")
    blobs = pat.findall(txt)
    for b in blobs:
        files = json.loads(base64.b64decode(b))
        for name, data in files.items():
            # ключ — relative-путь (results/E16s/sb5_*.json, sb5_parity_r5.json); гейт — по basename
            base = pathlib.PurePosixPath(name).name
            if not base.startswith("sb5_"):
                print("harvest: постороннее имя", name); continue
            p = out / sub / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(base64.b64decode(data))
            print(f"harvest {sub}: {name} {len(data)} B")
    if not blobs:
        print(f"HARVEST_EMPTY {mark}")
        ok = False
print("SB5_R5_HARVEST_OK" if ok else "SB5_R5_HARVEST_INCOMPLETE")
sys.exit(0 if ok else 1)
PY
[[ $? -eq 0 ]] || { echo "SB5_R5_FAIL harvest пуст"; exit 1; }

# 7. Маркер сессии + сводка стадий + машинный RC + вердикт-артефакт (M-2: ложный «зелёный» исключён)
MARKLOG=$(grep -rl "SB5_KAGGLE_SESSION_DONE" "$OUT/out" 2>/dev/null | head -1)
if [[ -z $MARKLOG ]]; then
  echo "SB5_R5_FAIL no_done_marker — ядро не дошло до конца (см. лог; RC стадий ниже)"
  grep -rah "SB5_R5_.*_RC=\|SB5_PARITY\|SB5_BUDGET\|SB5_FATAL" "$OUT/out" 2>/dev/null | tail -15
  exit 1
fi
echo "── сводка стадий ──"
grep -rah "SB5_R5_.*_RC=\|SB5_R5_PREAMBLE_OK\|SB5_R5_MEMINFO\|SB5_R5_TORCH\|SB5_PARITY\|E16S_SB5_DONE\|SB5_BUDGET\|SB5_HOLDOUT\|SB5_SESSION_BUDGET_HIT" "$MARKLOG" 2>/dev/null | tail -20

# M-2a: машинный TOTAL_RC обязан быть 0. SESSION_DONE означает «доехали до конца», НЕ «прогон
# удался» (бюджет/сессионный-потолок/провал стадии дают SESSION_DONE при TOTAL_RC!=0).
TOTAL_RC=$(grep -rah "SB5_R5_TOTAL_RC=" "$OUT/out" 2>/dev/null | tail -1 | sed 's/.*SB5_R5_TOTAL_RC=//;s/ t=.*//')
if [[ "$TOTAL_RC" != "0" ]]; then
  echo "SB5_R5_FAIL машинный TOTAL_RC=${TOTAL_RC:-отсутствует} != 0 — прогон не удался (сводка выше)"
  exit 1
fi

# M-2b: вердикт-артефакт обязан существовать (иначе «зелёный» без результата).
ART=$(find "$OUT/artifacts" -name "sb5_restore_r5.json" 2>/dev/null | head -1)
if [[ -z $ART ]]; then
  echo "SB5_R5_FAIL вердикт-артефакт sb5_restore_r5.json отсутствует после харвеста"
  find "$OUT/artifacts" -type f 2>/dev/null | head -20
  exit 1
fi
echo "SB5_R5_VERDICT_ART=$ART"
echo "SB5_R5_SESSION_COMPLETE out=$OUT (artifacts=$OUT/artifacts, ckpts=$OUT/ckpts)"

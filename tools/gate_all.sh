#!/usr/bin/env bash
# Агрегатор гейтов G1/G2/G6 (итерация 1) + G7 provenance (итерация 2, 2026.12.07) + G9 core-import (2026.12.16, AGENTS п.3). Бюджеты ТЗ §3.4 (пересмотрены 2026-11-30 по замеру:
# канон вырос до 677 файлов / 427.4 МБ, AST-гейт до 97 файлов): G1 <= 60 c, G2 <= 60 c, G6 <= 60 c,
# вместе <= 180 c. Исходные 30/20/120 стали НЕДОСТИЖИМЫ: гейты зелёные, а агрегатор отдавал rc=1
# по `timeout`, т.е. «не уложился в бюджет» было неотличимо от «гейт упал». Бюджеты здесь не только печатаются, но и ИСПОЛНЯЮТСЯ (`timeout`): ревью
# GATES_R1_CODE_REVIEW (B-1) нашло, что прежняя версия их только декларировала, а `TIMEOUT_S=120`
# на файл давал 840 с худшего случая у одного G1.
# Каждый гейт возвращает свой RC; агрегатор возвращает 1, если упал хотя бы один или вышел за бюджет.
# Ни сети, ни GPU, ни весов.
set -u
cd "$(dirname "$0")/.." || exit 2
PY_BIN="${PY_BIN:-.venv/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN=python3
BUDGET_COLLECT="${BUDGET_COLLECT:-60}"
BUDGET_PATHS="${BUDGET_PATHS:-60}"
BUDGET_ARTIFACTS="${BUDGET_ARTIFACTS:-60}"
BUDGET_PROVENANCE="${BUDGET_PROVENANCE:-60}"
BUDGET_COREIMPORT="${BUDGET_COREIMPORT:-60}"   # G9 замер 2026.12.16: 0.4s (бюджет 60s как у остальных)
BUDGET_TOTAL="${BUDGET_TOTAL:-180}"
start=$(date +%s)
rc=0
run_gate() {                       # run_gate <имя> <бюджет>
  local name="$1" budget="$2" t0 t1
  echo "--- gate_${name} (бюджет ${budget}s)"
  t0=$(date +%s)
  timeout "$budget" "$PY_BIN" "tools/gate_${name}.py"
  local g_rc=$?
  t1=$(date +%s)
  if [ "$g_rc" = 124 ]; then
    echo "GATE_TIMEOUT gate_${name}: >${budget}s (бюджет ТЗ §3.4)"
    rc=1
  elif [ "$g_rc" != 0 ]; then
    rc=1
  fi
  echo "--- gate_${name}: rc=${g_rc} t=$((t1 - t0))s"
}
run_gate collect "$BUDGET_COLLECT"
run_gate paths "$BUDGET_PATHS"
run_gate artifacts "$BUDGET_ARTIFACTS"
run_gate provenance "$BUDGET_PROVENANCE"
run_gate core_import "$BUDGET_COREIMPORT"
total=$(( $(date +%s) - start ))
if [ "$total" -gt "$BUDGET_TOTAL" ]; then
  echo "GATE_TIMEOUT gate_all: total=${total}s > ${BUDGET_TOTAL}s (бюджет ТЗ §3.4)"
  rc=1
fi
echo "gate_all: total=${total}s rc=$rc"
exit $rc

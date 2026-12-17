#!/usr/bin/env bash
# Агрегатор гейтов G1/G2/G6 (итерация 1) + G7 provenance (итерация 2, 2026.12.07) + G9 core-import (2026.12.16, AGENTS п.3)
# + G10 mixedscript / G11 review-integrity / G12 antipatterns / G13 artifact-fields / G15 trackio (17.12, Запрос 24).
# Бюджеты ТЗ §3.4 (пересмотрены 2026-11-30 по замеру:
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
BUDGET_MIXEDSCRIPT="${BUDGET_MIXEDSCRIPT:-30}"  # G10 (17.12): staged-скан, ~1s замерен
BUDGET_REVIEW="${BUDGET_REVIEW:-30}"           # G11 (17.12): VERDICT-скан ревью-файлов
BUDGET_ANTIPATTERNS="${BUDGET_ANTIPATTERNS:-30}" # G12 (17.12): антипаттерны (spec-файл)
BUDGET_ARTIFACTFIELDS="${BUDGET_ARTIFACTFIELDS:-30}" # G13 (17.12): поля новых артефактов (spec-файл)
BUDGET_TRACKIO="${BUDGET_TRACKIO:-30}"         # G15 (17.12): trackio в новых скриптах
BUDGET_REFEXPSTATUS="${BUDGET_REFEXPSTATUS:-30}" # G14 (17.12, Запрос 26): **Status:** в карточках ref-exp.md
BUDGET_TOTAL="${BUDGET_TOTAL:-360}"  # 180 (5 гейтов итераций 1+2) + 5x30 (G10–G15, 17.12) + 30 (G14)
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
run_gate mixedscript "$BUDGET_MIXEDSCRIPT"
run_gate review "$BUDGET_REVIEW"
run_gate antipatterns "$BUDGET_ANTIPATTERNS"
run_gate artifact_fields "$BUDGET_ARTIFACTFIELDS"
run_gate trackio "$BUDGET_TRACKIO"
run_gate refexp_status "$BUDGET_REFEXPSTATUS"
# G16 docs-hygiene (17.12, Запрос 25): НЕ-КРАСНОЕ напоминание в stdout —
# прогон find-свипа дословно из docs/RULES_GIT.md §docs-hygiene (разовые файлы
# REVIEW/answers/prompt без прикосновения >48ч). Никогда не влияет на rc:
# это напоминание, решение об удалении — за оператором.
echo "--- gate_docs_hygiene (G16, non-red reminder)"
G16_FILES=$(find docs/ \( -name "*REVIEW*" -o -name "*answers*" -o -name "*prompt*" \) ! -name "*TEMPLATE*" ! -newermt "-48 hours" 2>/dev/null || true)
if [ -n "$G16_FILES" ]; then
  echo "G16 docs-hygiene: разовые файлы без прикосновения >48ч (кандидаты на удаление, docs/RULES_GIT.md §docs-hygiene):"
  printf '%s\n' "$G16_FILES" | sed 's/^/  /'
else
  echo "G16 docs-hygiene: чисто (нет разовых файлов >48ч)"
fi
total=$(( $(date +%s) - start ))
if [ "$total" -gt "$BUDGET_TOTAL" ]; then
  echo "GATE_TIMEOUT gate_all: total=${total}s > ${BUDGET_TOTAL}s (бюджет ТЗ §3.4)"
  rc=1
fi
echo "gate_all: total=${total}s rc=$rc"
exit $rc

#!/usr/bin/env bash
# kaggle_chain.sh [--continue-on-fail] [стадии...] — последовательный прогон стадий phi.
#
# Дефолт: s1 s2 s3 s4 s5 s6 (по возрастанию ценности; при падении — идём дальше, если указан
# --continue-on-fail, иначе стоп). Пишет results/kaggle_out/CHAIN_STATUS.txt (его читать).
# flock: второй экземпляр не запустится (BUSY), это защита от двойного прожига квоты.
#
# Итог для дешёвой модели: строка SUMMARY + файл статуса. Ничего не перезапускать вручную.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/kaggle_out
exec 9>/tmp/prism_kaggle_chain.lock
if ! flock -n 9; then echo "BUSY: конвейер уже идёт (/tmp/prism_kaggle_chain.lock)"; exit 3; fi

CONT=0
if [[ "${1:-}" == "--continue-on-fail" ]]; then CONT=1; shift; fi
STAGES=("$@")
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=(s1 s2 s3 s4 s5 s6)

LOG=results/kaggle_out/chain.log
STATUS=results/kaggle_out/CHAIN_STATUS.txt
echo "=== chain старт $(date +%Y-%m-%dT%H:%M:%S): ${STAGES[*]}" >> "$LOG"
OK=(); SKIP=(); FAIL=()
for st in "${STAGES[@]}"; do
  echo "[$(date +%H:%M:%S)] --- $st" | tee -a "$LOG"
  bash tools/kaggle_stage.sh "$st" 2>&1 | tee -a "$LOG" | grep --line-buffered -E "STAGE_|state=|pushed |ERROR" 
  rc=${PIPESTATUS[0]}
  case $rc in
    0) OK+=("$st") ;;
    2|3) SKIP+=("$st"); [[ $rc -eq 3 ]] && echo "[$(date +%H:%M:%S)] $st: BUSY — стадия уже идёт на Kaggle, не дублирую" ;;
    *) FAIL+=("$st")
       if [[ $CONT -eq 0 ]]; then echo "[$(date +%H:%M:%S)] стоп на $st (rc=$rc)"; break; fi
       echo "[$(date +%H:%M:%S)] $st упала (rc=$rc) — иду дальше (--continue-on-fail)";;
  esac
done

SUM="SUMMARY ok=${OK[*]:-нет} already=${SKIP[*]:-нет} fail=${FAIL[*]:-нет}"
echo "$SUM" | tee -a "$LOG"
echo "$(date +%Y-%m-%dT%H:%M:%S) $SUM" >> "$STATUS"
echo "отчёт: python tools/phi_report.py"
[[ ${#FAIL[@]} -eq 0 ]]

#!/usr/bin/env bash
# Пушит kernel-at8-7-nudge, когда corr-кернел уйдёт из QUEUED/RUNNING (слот GPU свободен).
# COMPLETE/не-успех не трактуем — corr-лог читает человек; здесь только факт «слот освободился».
set -u
cd "$(dirname "$0")/.."
CORR="voroninmichael/prism-at8-7-correction-sc-vr"
LOG=/tmp/push_at8_7_nudge.log
PIDF=/tmp/push_at8_7_nudge.pid
if [[ -f $PIDF ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "[pusher] уже запущен (pid $(cat "$PIDF"))" >> "$LOG"; exit 0
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT
echo "[pusher] старт $(date '+%m-%d %H:%M:%S'), жду освобождения слота ($CORR)" >> "$LOG"
while :; do
  ST="$(timeout 60 /usr/bin/kaggle kernels status "$CORR" 2>&1 | tail -1)"
  case "$ST" in
    *RUNNING*|*QUEUED*|*PENDING*|*STARTING*) sleep 600 ;;
    *)
      echo "[pusher] $(date '+%m-%d %H:%M:%S') corr вышел: $ST" >> "$LOG"
      # пуш ТОЛЬКО если смоук nudge PASS: артефакт status=ok и маркер в свежем логе
      SMOKE=results/AT8/AT8_7_nudge_smoke1.json
      ST_OK="$(.venv/bin/python -c "import json;print(json.load(open('$SMOKE')).get('status'))" 2>/dev/null)"
      MK="$(grep -l AT8_7_NUDGE_SMOKE1_DONE logs/AT8/AT8_7_nudge_*_r1_*.log 2>/dev/null | tail -1)"
      if [[ $ST_OK != ok || -z $MK ]]; then
        echo "[pusher] СТОП: смоук не PASS (status='$ST_OK' marker='${MK:-нет}') — НЕ пушу" >> "$LOG"
        break
      fi
      echo "[pusher] смоук PASS ($MK) — пушу nudge" >> "$LOG"
      .venv/bin/python kaggle_kernel/push_all.py --exp at8_7_nudge >> "$LOG" 2>&1
      echo "[pusher] push rc=$?" >> "$LOG"
      break
      ;;
  esac
done
echo "PUSH_NUDGE_DONE" >> "$LOG"

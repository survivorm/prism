#!/usr/bin/env bash
# Ретраит пуш kernel-at8-7-nudge каждые 10 мин, пока Kaggle не примет (лимит 2 GPU-сессий).
# Успех = строка "successfully pushed" в выводе push_all. Условие PASS смока уже выполнено:
# results/AT8/AT8_7_nudge_smoke1.json status=ok + маркер AT8_7_NUDGE_SMOKE1_DONE.
set -u
cd "$(dirname "$0")/.."
LOG=/tmp/push_at8_7_nudge.log
PIDF=/tmp/push_at8_7_nudge.pid
if [[ -f $PIDF ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "[pusher] уже запущен (pid $(cat "$PIDF"))" >> "$LOG"; exit 0
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT
echo "[pusher-retry] старт $(date '+%m-%d %H:%M:%S')" >> "$LOG"
n=0
while :; do
  n=$((n + 1))
  OUT="$(timeout 600 .venv/bin/python kaggle_kernel/push_all.py --exp at8_7_nudge 2>&1)"
  RC=$?
  echo "$OUT" | tail -2 >> "$LOG"
  if [[ $RC -eq 0 ]] && echo "$OUT" | grep -q "successfully pushed"; then
    echo "[pusher-retry] $(date '+%m-%d %H:%M:%S') PUSH OK после $n попыток" >> "$LOG"
    echo "PUSH_NUDGE_DONE" >> "$LOG"
    break
  fi
  echo "[pusher-retry] $(date '+%m-%d %H:%M:%S') попытка $n rc=$RC — жду 600 с" >> "$LOG"
  sleep 600
done

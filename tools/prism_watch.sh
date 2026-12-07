#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# prism_watch.sh — watchdog памяти/нагрузки для прогонов prism.
# Причина существования: AGENTS и несколько ТЗ ссылаются на /tmp/prism_watch.log как на
# обязательную проверку ДО лонча, но сам watchdog нигде не был написан (замер 08.12:
# файла нет, процесса нет => правило врал). Соседи по машине съедают память между замерами
# (прецедент TZ_STRAYED_C7: 22:20 avail=0G, LA=27), поэтому нужен именно непрерывный след,
# а не один `free -g` перед запуском.
#
# Логирует одной строкой: время UTC + epoch, avail (ГБ), total, load average (1/5/15),
# сумму RSS топ-N процессов python (кто именно ест). Никаких решений не принимает —
# гейт avail>=10G остаётся в run_one.sh; здесь только наблюдаемая для «смотрел ДО лонча».
#
# Запуск (обязательно setsid+nohup, обычный nohup умирает с прерванной оболочкой):
#   setsid nohup tools/prism_watch.sh [интервал_сек] [число_итераций] >/dev/null 2>&1 < /dev/null &
# Остановка: kill $(cat /tmp/prism_watch.pid)   (не pkill!)
set -u

INTERVAL="${1:-60}"
ITERS="${2:-10080}"            # 10080 × 60 c = 7 суток
LOG="${PRISM_WATCH_LOG:-/tmp/prism_watch.log}"
PIDF="${PRISM_WATCH_PID:-/tmp/prism_watch.pid}"
TOPN="${PRISM_WATCH_TOPN:-3}"
AVAIL_WARN_GB="${PRISM_WATCH_AVAIL_GB:-10}"   # только пометка в строке, не остановка

# одиночный экземпляр
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
  echo "prism_watch уже запущен (pid $(cat "$PIDF"))"
  exit 0
fi
echo $$ > "$PIDF"

mem_total_kb=$(awk '/^MemTotal:/{print $2}' /proc/meminfo)
for ((i = 0; i < ITERS; i++)); do
  avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  avail_gb=$((avail_kb / 1048576))
  read -r la1 la5 la15 _ < /proc/loadavg
  # кто ест: сумма RSS (ГБ) по топ-N процессам с именем python*
  pygb=$(ps -eo rss=,comm= 2>/dev/null | awk '$2 ~ /^python/ {s += $1} END {printf "%.1f", s / 1048576}')
  top=$(ps -eo rss=,comm= 2>/dev/null | awk '$2 ~ /^python/ {printf "%.1f %s\n", $1 / 1048576, $2}' \
        | sort -rn | head -"$TOPN" | tr '\n' ' ' | sed 's/ *$//')
  flag=""
  [ "$avail_gb" -lt "$AVAIL_WARN_GB" ] && flag=" LOW_MEM_GATE"
  printf '%s epoch=%s avail=%sG/%skb LA=%s %s %s py_rss=%sG top=[%s]%s\n' \
    "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(date +%s)" "$avail_gb" "$mem_total_kb" \
    "$la1" "$la5" "$la15" "$pygb" "$top" "$flag" >> "$LOG"
  # логу не давать расти: держим последние 20000 строк
  if (( i % 240 == 0 )); then
    tail -n 20000 "$LOG" > "$LOG.tmp" 2>/dev/null && mv -f "$LOG.tmp" "$LOG"
  fi
  sleep "$INTERVAL"
done

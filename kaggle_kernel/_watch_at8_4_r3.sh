#!/usr/bin/env bash
# AT8_4 r3 retry (машина r1.5): ждём свободный бокс (LA15 < 4 и avail >= 12G),
# потом run_one.sh (full, без аргументов). flock против дубля;
# статус в /tmp/at8_4_r3_watch.log.
set -u
PRISM=/home/survivor/work/prism
WLOG=/tmp/at8_4_r3_watch.log
FLK=/tmp/at8_4_r3_watch.lock
exec 9>"$FLK"
flock -n 9 || { echo "already running" >> "$WLOG"; exit 0; }
while :; do
  LA=$(awk '{print $2}' /proc/loadavg)
  AV=$(free -g | awk 'NR==2 {print $7}')
  OKLA=$(awk -v l="$LA" 'BEGIN{print (l<4.0)?1:0}')
  OKAV=$(awk -v a="$AV" 'BEGIN{print (a>=12)?1:0}')
  if [ "$OKLA" = "1" ] && [ "$OKAV" = "1" ]; then
    echo "$(date -Is) LA=$LA avail=${AV}G — запуск r3 (full, машина r1.5)" >> "$WLOG"
    setsid nohup "$PRISM/run_one.sh" at8_4 "$PRISM/experiments/at8/AT8_4.sh" \
      >> /tmp/run_one_at8_4_r3.log 2>&1 &
    echo "$(date -Is) launched wrapper=$!" >> "$WLOG"
    exit 0
  fi
  echo "$(date -Is) LA=$LA avail=${AV}G — жду (нужно LA15<4, avail>=12G)" >> "$WLOG"
  sleep 1800
done

#!/usr/bin/env bash
# Толкатель VF r6-кернела: пересборка из репо -> инъекция HF_TOKEN из .env.hf (в git НЕ
# попадает: метаданные патчатся в tmp-копии) -> kaggle kernels push с ретраем (лимит
# GPU-сессий, паттерн AT8_7-nudge). Успех = "Successfully pushed kernel" в логе.
set -u
cd "$(dirname "$0")/.."
LOG=/tmp/push_vf_r6.log
PIDF=/tmp/push_vf_r6.pid
if [[ -f $PIDF ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "[pusher] уже запущен (pid $(cat "$PIDF"))" >> "$LOG"; exit 0
fi
setsid nohup bash -c '
  cd '"$PWD"'
  for i in $(seq 1 60); do
    python3 kaggle_kernel/build_vf_r6_kernel.py >> '"$LOG"' 2>&1 || { echo "BUILD_FAIL i=$i" >> '"$LOG"'; sleep 60; continue; }
    TMP=$(mktemp -d)
    cp -r kaggle_kernel/kernel-vf-r6 "$TMP/"
    TOK=$(cut -d= -f2 .env.hf)
    python3 - "$TMP/kernel-vf-r6/kernel-metadata.json" "$TOK" <<PYEOF
import json,sys
p,tok=sys.argv[1],sys.argv[2]
m=json.load(open(p))
for e in m["env"]:
    if e["key"]=="HF_TOKEN": e["value"]=tok
json.dump(m,open(p,"w"),indent=1)
PYEOF
    out=$(cd "$TMP/kernel-vf-r6" && kaggle kernels push 2>&1)
    echo "i=$i: $(echo "$out" | tail -1)" >> '"$LOG"'
    if echo "$out" | grep -q "successfully pushed\|Successfully pushed"; then echo "PUSH_OK i=$i" >> '"$LOG"'; rm -rf "$TMP"; break; fi
    rm -rf "$TMP"
    sleep 600
  done
  echo "PUSHER_DONE" >> '"$LOG"'
' >> "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"
echo "pusher поднят (pid $(cat $PIDF)), лог $LOG"

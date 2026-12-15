#!/bin/bash
# Очередь внешних ревью: провайдер молча отдаёт пустые ответы (тихий RC=0).
# Живём до первой OK-пробы, потом гоняем ревью ПОСПЛЕ (одна задача за раз), каждый — только
# если его файл-вердикт ещё не готов (маркер в файле = сделано). Логи: /tmp/review_queue.log
cd /home/survivor/work/prism
Q=/tmp/review_queue.log
declare -a PROMPTS=(docs/dynamic/PROMPT_TS2SMOKE_TZ_REVIEW2.md
                    docs/dynamic/PROMPT_VF_R6B_CODE_REVIEW.md
                    docs/dynamic/PROMPT_VF_R6_ARTIFACT_REVIEW.md)
declare -a MARKS=(TS2SMOKE_TZ_R2_DONE VF_R6B_CODE_R1_DONE VF_R6_ART_R1_DONE)
declare -a OUTS=(docs/dynamic/TS2SMOKE_TZ_REVIEW_r2.md
                 docs/dynamic/VF_R6B_CODE_REVIEW_r1.md
                 docs/dynamic/VF_R6_ARTIFACT_REVIEW_r1.md)
for i in $(seq 1 240); do
  echo "$(date +%H:%M) probe i=$i" >> "$Q"
  a=$(timeout -k 5 75 pi -p "answer with exactly: OK" 2>/dev/null | tr -d '[:space:]')
  echo "$(date +%H:%M) probe_answer=[$a]" >> "$Q"
  if [ -n "$a" ]; then
    for k in 0 1 2; do
      if grep -q "${MARKS[$k]}" "${OUTS[$k]}" 2>/dev/null; then
        echo "$(date +%H:%M) skip ${OUTS[$k]} (уже готово)" >> "$Q"; continue
      fi
      echo "$(date +%H:%M) RUN ${PROMPTS[$k]}" >> "$Q"
      pi -p --model obleth/qwen3.8-flash-next:low --no-session --no-mcp "$(cat ${PROMPTS[$k]})" >> "$Q" 2>&1
      echo "$(date +%H:%M) RC=$? ${OUTS[$k]}: $(grep -c . ${OUTS[$k]} 2>/dev/null) строк" >> "$Q"
    done
    echo QUEUE_DONE >> "$Q"
    break
  fi
  sleep 420
done

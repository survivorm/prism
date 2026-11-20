#!/usr/bin/env bash
# kaggle_stage.sh <stage> [--dry-run] — одна стадия конвейера phi.
#
# Собирает kernel из experiments/_audit_checks/phi_lib.py + phi_<stage>_*.py (одна ячейка),
# пушит, ждёт, тянет output, ПРОВЕРЯЕТ артефакт и маркер. Ничего не интерпретирует.
#
# Коды возврата: 0 = OK, 2 = уже сделано (артефакт есть), 1 = FAIL.
# Строки для дешёвой модели: ровно одна на стадию — STAGE_OK / STAGE_FAIL / STAGE_ALREADY.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PRISM_DIR=$PWD
STAGE=${1:?нужно имя стадии: s1 s2 s3 s4 s5 s6}
DRY=0
[[ "${2:-}" == "--dry-run" ]] && DRY=1

KUSER_DEFAULT="voroninmichael"
KUSER=${KAGGLE_USER:-$KUSER_DEFAULT}
SLUG="prism-phi-${STAGE}"
REF="${KUSER}/${SLUG}"
LIB=experiments/_audit_checks/phi_lib.py
STAGEFILE=$(ls experiments/_audit_checks/phi_${STAGE}_*.py 2>/dev/null | head -1)
OUTBASE=results/kaggle_out/phi-${STAGE}
STATUS=results/kaggle_out/CHAIN_STATUS.txt
mkdir -p results/kaggle_out
[[ -f "$LIB" ]] || { echo "нет $LIB"; exit 1; }
[[ -n "${STAGEFILE:-}" && -f "$STAGEFILE" ]] || { echo "нет файла стадии phi_${STAGE}_*.py"; exit 1; }
# провенанс: sha ВСЕЙ сборки (библиотека + стадия). Если lib поменялась —
# старый COMPLETE на Kaggle чужой, повторный пуш обязан состояться.
SHA=$(cat "$LIB" "$STAGEFILE" | sha256sum | cut -c1-16)

# has_data: артефакт «сделан», только если хотя бы одна модель содержит число.
# Сетка из одних null (модели упали поодиночке) — НЕ успех (дыра, съевшая s2/s4).
HAS_DATA() {
  "$PRISM_DIR/.venv/bin/python" - "$1" <<'PY'
import json, sys

def has_num(v):
    if isinstance(v, dict):
        return any(has_num(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return any(has_num(x) for x in v)
    return isinstance(v, (int, float)) and v == v

d = json.load(open(sys.argv[1]))
if "data_ok" in d:                      # стадия сама знает, что для неё «данные»
    print(int(bool(d["data_ok"])))
else:
    ms = d.get("models") or {}
    print(sum(1 for m in ms.values() if isinstance(m, dict) and has_num(m)))
PY
}

say() { echo "[$(date +%H:%M:%S)] $*"; }
log_status() { echo "$(date +%Y-%m-%dT%H:%M:%S) $STAGE $*" >> "$STATUS"; }

# --- 1. уже сделано? (идемпотентность: повторный запуск не жжёт квоту)
# условия: stage совпал И sha сборки совпал (или старая версия без lib-sha) И есть данные
JSON=$(ls "$OUTBASE"/results/theory_phi/${STAGE}.json 2>/dev/null | head -1)
if [[ -n "$JSON" ]]; then
  ARTSHA=$("$PRISM_DIR/.venv/bin/python" -c "import json;d=json.load(open('$JSON'));print(d.get('stage_sha256_16') or '')" 2>/dev/null)
  NDATA=$(HAS_DATA "$JSON" 2>/dev/null || echo 0)
  if [[ "$ARTSHA" == "$SHA" || "$ARTSHA" == "" ]] && [[ "${NDATA:-0}" -gt 0 ]]; then
    echo "STAGE_ALREADY $STAGE $(sha256sum "$JSON" | cut -c1-16) data_models=$NDATA"
    log_status "ALREADY $(sha256sum "$JSON" | cut -c1-16) data_models=$NDATA"
    exit 2
  fi
  echo "  локальный артефакт есть, но не подходит (sha_art=$ARTSHA sha_build=$SHA data_models=${NDATA:-0}) — пересборка"
fi

# --- 1b. remote-возобновление: не пушить заново, если на Kaggle уже есть артефакт ЭТОЙ сборки
REMOTE=$(timeout 120 kaggle kernels status "$REF" 2>&1 | tail -1)
RSTATE=$(echo "$REMOTE" | grep -oP 'KernelWorkerStatus\.\K[A-Z]+')
if [[ "$RSTATE" == "RUNNING" || "$RSTATE" == "QUEUED" ]] && [[ $DRY -eq 0 ]]; then
  echo "STAGE_BUSY $STAGE (на Kaggle уже идёт $RSTATE) — не пушу второй раз"
  log_status "BUSY $RSTATE"; exit 3
fi
if [[ "$RSTATE" == "COMPLETE" && -z "$JSON" && $DRY -eq 0 ]]; then
  TMP=$(mktemp -d)
  if timeout 600 kaggle kernels output "$REF" -p "$TMP" >/tmp/kphi_repull_${STAGE}.log 2>&1; then
    RJ=$(ls "$TMP"/results/theory_phi/${STAGE}.json 2>/dev/null | head -1)
    if [[ -n "$RJ" ]]; then
      RDATA=$(HAS_DATA "$RJ" 2>/dev/null || echo 0)
      RSHA=$("$PRISM_DIR/.venv/bin/python" -c "import json;d=json.load(open('$RJ'));print(d.get('stage_sha256_16') or '')" 2>/dev/null)
      if [[ "$RSHA" == "$SHA" || "$RSHA" == "" ]] && [[ "${RDATA:-0}" -gt 0 ]]; then
        mkdir -p "$OUTBASE"; cp -r "$TMP"/. "$OUTBASE"/; rm -rf "$TMP"
        echo "STAGE_ALREADY $STAGE $(sha256sum "$OUTBASE/results/theory_phi/${STAGE}.json" | cut -c1-16) repulled data_models=$RDATA"
        log_status "ALREADY repulled data_models=$RDATA"; exit 2
      fi
    fi
    echo "  на Kaggle есть COMPLETE, но артефакт чужой/пустой (sha=$RSHA data=${RDATA:-0}) — будет новый пуш"
  fi
  rm -rf "$TMP"
fi

# --- 2. сборка ячейки: библиотека + стадия (sha стадии уже посчитан выше)
KDIR=/tmp/kphi_${STAGE}
rm -rf "$KDIR"; mkdir -p "$KDIR"
"$PRISM_DIR/.venv/bin/python" - "$STAGE" "$LIB" "$STAGEFILE" "$KDIR" "$REF" "$SHA" <<'PY' || { echo "сборка не удалась"; exit 1; }
import json, sys
stage, lib, stagefile, kdir, ref, sha = sys.argv[1:7]
src = (f"import os\nos.environ.setdefault('PHI_STAGE_SHA', {sha!r})\n"
       + open(lib).read() + "\n\n# ---------------- стадия ----------------\n" + open(stagefile).read())
nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None,
                 "source": src.splitlines(keepends=True)}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "accelerator": "gpu", "dataSources": [],
                   "envVars": [{"key": "PRISM_KAGGLE_ROOT", "value": "/kaggle/working"}]},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(kdir + "/kernel.ipynb", "w"))
json.dump({"id": ref, "title": f"Prism: phi-{stage}", "code_file": "kernel.ipynb", "language": "python",
           "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "machine_shape": "NvidiaTeslaT4", "enable_internet": True,
           "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []},
          open(kdir + "/kernel-metadata.json", "w"))
print(f"собрано: {len(src.splitlines())} строк ячейки, sha стадии {sha}")
PY
[[ $? -ne 0 ]] && { log_status "FAIL build"; echo "STAGE_FAIL $STAGE build"; exit 1; }

CJKFILES=("$LIB")
grep -q "INTENTIONAL_CJK" "$STAGEFILE" || CJKFILES+=("$STAGEFILE")
CJK=$(grep -cP '[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]' "${CJKFILES[@]}" | awk -F: '{s+=$2} END{print s+0}')
if [[ "$CJK" != "0" ]]; then
  echo "STAGE_FAIL $STAGE cjk_chars=$CJK"; log_status "FAIL cjk=$CJK"; exit 1
fi
if [[ $DRY -eq 1 ]]; then
  say "dry-run: ячейка $KDIR/kernel.ipynb, ref=$REF"
  "$PRISM_DIR/.venv/bin/python" -c "import ast,sys; ast.parse(open('$STAGEFILE').read()); print('AST ok')"
  echo "STAGE_DRY_OK $STAGE"; exit 0
fi

# --- 3. push (максимум 2 попытки: сеть/квота)
PUSHED=0
for attempt in 1 2; do
  if timeout 300 kaggle kernels push -p "$KDIR" >/tmp/kphi_push_${STAGE}.log 2>&1; then PUSHED=1; break; fi
  say "push попытка $attempt не прошла: $(tail -2 /tmp/kphi_push_${STAGE}.log | tr '\n' ' ')"
  grep -qi "quota\|exceeded" /tmp/kphi_push_${STAGE}.log && { log_status "FAIL quota"; echo "STAGE_FAIL $STAGE quota"; exit 1; }
  sleep 60
done
[[ $PUSHED -eq 1 ]] || { log_status "FAIL push"; echo "STAGE_FAIL $STAGE push"; exit 1; }
say "pushed $REF (версия $(grep -o 'version [0-9]*' /tmp/kphi_push_${STAGE}.log | tail -1))"

# --- 4. ожидание: потолок = бюджет стадии + 20 мин
BUDGET=$(grep -oP "PHI_BUDGET_${STAGE^^}\", default_budget=\K[0-9]+" "$STAGEFILE" | head -1)
BUDGET=${BUDGET:-7200}
DEADLINE=$(( $(date +%s) + BUDGET + 1200 ))
STATE=""
while [[ $(date +%s) -lt $DEADLINE ]]; do
  ST=$(timeout 120 kaggle kernels status "$REF" 2>&1 | tail -1)
  NEW=$(echo "$ST" | grep -oP 'KernelWorkerStatus\.\K[A-Z]+')
  [[ -n "$NEW" && "$NEW" != "$STATE" ]] && { say "state=$NEW"; STATE=$NEW; }
  case "$NEW" in
    COMPLETE) break ;;
    ERROR|FAILED|CANCEL*) log_status "FAIL $NEW"; echo "STAGE_FAIL $STAGE $NEW"; exit 1 ;;
  esac
  sleep 90
done
[[ "$NEW" == "COMPLETE" ]] || { log_status "FAIL timeout"; echo "STAGE_FAIL $STAGE timeout"; exit 1; }

# --- 5. output (2 попытки: сеть роняет pull, см. s3 v1) + проверки
rm -rf "$OUTBASE"; mkdir -p "$OUTBASE"
PULLED=0
for attempt in 1 2; do
  if timeout 600 kaggle kernels output "$REF" -p "$OUTBASE" >/tmp/kphi_pull_${STAGE}.log 2>&1; then PULLED=1; break; fi
  say "pull попытка $attempt не прошла: $(tail -2 /tmp/kphi_pull_${STAGE}.log | tr '\n' ' ')"; sleep 60
done
[[ $PULLED -eq 1 ]] || { log_status "FAIL pull"; echo "STAGE_FAIL $STAGE pull"; exit 1; }
JSON=$(ls "$OUTBASE"/results/theory_phi/${STAGE}.json 2>/dev/null | head -1)
[[ -n "$JSON" ]] || { log_status "FAIL no_json"; echo "STAGE_FAIL $STAGE no_json"; exit 1; }
MARKER=$(grep -oP 'S[0-9]+_(DONE|FAIL)' "$OUTBASE"/*.log 2>/dev/null | tail -1 | cut -d: -f2)
CHK=$("$PRISM_DIR/.venv/bin/python" - "$JSON" "$STAGE" <<'PY'
import json, sys
p, st = sys.argv[1], sys.argv[2]
d = json.load(open(p))
ok = d.get("stage") == st
print(f"{'ok' if ok else 'bad'} duration={d.get('duration_s')} models={len(d.get('models') or {})} "
      f"errors={len(d.get('errors') or {})} truncated={d.get('truncated')}")
sys.exit(0 if ok else 1)
PY
) || { log_status "FAIL json_invalid"; echo "STAGE_FAIL $STAGE json_invalid"; exit 1; }
SHA_ART=$(sha256sum "$JSON" | cut -c1-16)
NDATA=$(HAS_DATA "$JSON" 2>/dev/null || echo 0)
if [[ "${NDATA:-0}" -eq 0 ]]; then
  log_status "FAIL no_data"; echo "STAGE_FAIL $STAGE no_data (все метрики null — баг, не результат)"; exit 1
fi
if [[ "$MARKER" != "${STAGE^^}_DONE" ]]; then
  log_status "FAIL marker=$MARKER"; echo "STAGE_FAIL $STAGE marker=$MARKER"; exit 1
fi
log_status "OK $SHA_ART $CHK data_models=$NDATA"
echo "STAGE_OK $STAGE sha16=$SHA_ART $CHK data_models=$NDATA"
exit 0

#!/usr/bin/env bash
# kaggle_pilot_s11_r2c.sh — пилот S11 r2c на T4/bf16 (TZ §4.2).
#
# Собирает 2-ячеечный kernel `voroninmichael/prism-phi-s11-r2c-pilot`:
#   cell 1 — доносит phi_lib.py + tools/artifact_io.py в /kaggle/working (base64, дословно)
#            и задаёт env: PRISM_DEV=cuda, PRISM_DTYPE=bf16, PHI_PILOT_OUT, PHI_STAGE_SHA;
#   cell 2 — experiments/_audit_checks/phi_s11_pilot_r2c.py ДОСЛОВНО (тот же файл, что CPU-пилот).
# Пушит, ждёт, тянет output, проверяет артефакт (platform, done_marker, данные) и копирует
# артефакт в results/local_probe/s11_pilot_r2c_t4.json. Ничего не интерпретирует.
#
# Коды возврата: 0 = OK, 2 = уже сделано, 1 = FAIL. Строки: PILOT_T4_OK / PILOT_T4_FAIL / PILOT_T4_ALREADY.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PRISM_DIR=$PWD
PY="$PRISM_DIR/.venv/bin/python"

KUSER=${KAGGLE_USER:-voroninmichael}
# slug = clean-url(заголовка): "Prism: phi-s11-r2c-pilot (T4/bf16)" -> prism-phi-s11-r2c-pilot-t4-bf16
# (проверено 30.11: id, не совпадающий со slug-ом заголовка, даёт ЧУЖОЙ slug и status-denied)
SLUG="prism-phi-s11-r2c-pilot-t4-bf16"
REF="${KUSER}/${SLUG}"
LIB=experiments/_audit_checks/phi_lib.py
AIO=tools/artifact_io.py
PILOT=experiments/_audit_checks/phi_s11_pilot_r2c.py
OUTBASE=results/kaggle_out/phi-s11-r2c-pilot
FINAL=results/local_probe/s11_pilot_r2c_t4.json
DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1

[[ -f "$LIB" && -f "$AIO" && -f "$PILOT" ]] || { echo "нет исходных файлов"; exit 1; }
SHA_PILOT=$(sha256sum "$PILOT" | cut -c1-16)

# --- 1. уже сделано?
if [[ -f "$FINAL" ]]; then
  ARTSHA=$($PY -c "import json;d=json.load(open('$FINAL'));print(d.get('stage_sha256_16') or '')" 2>/dev/null)
  PLAT=$($PY -c "import json;d=json.load(open('$FINAL'));print(d.get('platform') or '')" 2>/dev/null)
  MARK=$($PY -c "import json;d=json.load(open('$FINAL'));print(d.get('done_marker') or '')" 2>/dev/null)
  if [[ "$ARTSHA" == "$SHA_PILOT" && "$PLAT" == "cuda:bf16" && "$MARK" == "S11_PILOT_R2C_CUDA_DONE" ]]; then
    echo "PILOT_T4_ALREADY $(sha256sum "$FINAL" | cut -c1-16)"; exit 2
  fi
  echo "  локальный артефакт есть, но не подходит (sha_art=$ARTSHA sha_pilot=$SHA_PILOT plat=$PLAT mark=$MARK) — пересборка"
fi

# --- 1b. remote-возобновление: не пушить заново, если на Kaggle уже есть артефакт ЭТОЙ сборки
REMOTE=$(timeout 120 kaggle kernels status "$REF" 2>&1 | tail -1)
RSTATE=$(echo "$REMOTE" | grep -oP 'KernelWorkerStatus\.\K[A-Z]+')
if [[ "$RSTATE" == "RUNNING" || "$RSTATE" == "QUEUED" ]]; then
  echo "PILOT_T4_BUSY (на Kaggle уже идёт $RSTATE) — не пушу второй раз"; exit 3
fi
if [[ "$RSTATE" == "COMPLETE" && ! -f "$FINAL" ]]; then
  TMP=$(mktemp -d)
  if timeout 600 kaggle kernels output "$REF" -p "$TMP" >/tmp/kphi_pilot_t4_repull.log 2>&1; then
    RJ=$(ls "$TMP"/results/s11_pilot_r2c_t4.json 2>/dev/null | head -1)
    if [[ -n "$RJ" ]]; then
      cp "$RJ" "$FINAL"; rm -rf "$TMP"
      echo "PILOT_T4_ALREADY repulled $(sha256sum "$FINAL" | cut -c1-16)"; exit 2
    fi
    echo "  на Kaggle есть COMPLETE, но артефакта нет в output — будет новый пуш"; rm -rf "$TMP"
  else
    rm -rf "$TMP"; echo "  repull не прошёл — будет новый пуш"
  fi
fi

# --- 2. сборка ячейки
KDIR=/tmp/kphi_s11_r2c_pilot
rm -rf "$KDIR"; mkdir -p "$KDIR"
$PY - "$LIB" "$AIO" "$PILOT" "$KDIR" "$SHA_PILOT" "$REF" <<'PYEOF' || { echo "сборка не удалась"; exit 1; }
import base64, json, sys
lib, aio, pilot, kdir, sha_pilot, ref = sys.argv[1:7]
b64 = lambda p: base64.b64encode(open(p, "rb").read()).decode()
cell1 = (
    "import base64, os\n"
    "os.makedirs('/kaggle/working/tools', exist_ok=True)\n"
    "os.makedirs('/kaggle/working/results', exist_ok=True)\n"
    f"open('/kaggle/working/phi_lib.py', 'wb').write(base64.b64decode('{b64(lib)}'))\n"
    f"open('/kaggle/working/tools/artifact_io.py', 'wb').write(base64.b64decode('{b64(aio)}'))\n"
    "os.environ['PRISM_KAGGLE_ROOT'] = '/kaggle/working'\n"
    "os.environ['PRISM_DEV'] = 'cuda'\n"
    "os.environ['PRISM_DTYPE'] = 'bf16'\n"
    "os.environ['PHI_PILOT_OUT'] = '/kaggle/working/results/s11_pilot_r2c_t4.json'\n"
    f"os.environ['PHI_STAGE_SHA'] = '{sha_pilot}'\n"
    "print('PILOT_T4_HELPERS_OK')\n"
)
cell2 = open(pilot).read()
nb = {"cells": [
        {"cell_type": "code", "metadata": {}, "execution_count": None, "source": cell1.splitlines(keepends=True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "source": cell2.splitlines(keepends=True)},
      ],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "accelerator": "gpu", "dataSources": []},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(kdir + "/kernel.ipynb", "w"))
json.dump({"id": ref, "title": "Prism: phi-s11-r2c-pilot (T4/bf16)", "code_file": "kernel.ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "machine_shape": "NvidiaTeslaT4", "enable_internet": True,
           "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []},
          open(kdir + "/kernel-metadata.json", "w"))
print(f"собрано: cell1={len(cell1.splitlines())} строк, cell2={len(cell2.splitlines())} строк, sha пилота {sha_pilot}")
PYEOF
[[ $? -ne 0 ]] && { echo "PILOT_T4_FAIL build"; exit 1; }

# CJK-гейт по исходникам (ячейки = дословные файлы)
CJK=$(grep -cP '[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]' "$LIB" "$AIO" "$PILOT" | awk -F: '{s+=$2} END{print s+0}')
[[ "$CJK" != "0" ]] && { echo "PILOT_T4_FAIL cjk_chars=$CJK"; exit 1; }

if [[ $DRY -eq 1 ]]; then
  echo "dry-run: ячейка $KDIR/kernel.ipynb, ref=$REF"
  $PY -c "import ast; ast.parse(open('$PILOT').read()); print('AST ok')"
  echo "PILOT_T4_DRY_OK"; exit 0
fi

# --- 3. push (2 попытки)
PUSHED=0
for attempt in 1 2; do
  if timeout 300 kaggle kernels push -p "$KDIR" >/tmp/kphi_pilot_t4_push.log 2>&1; then PUSHED=1; break; fi
  echo "push попытка $attempt не прошла: $(tail -2 /tmp/kphi_pilot_t4_push.log | tr '\n' ' ')"
  grep -qi "quota\|exceeded" /tmp/kphi_pilot_t4_push.log && { echo "PILOT_T4_FAIL quota"; exit 1; }
  sleep 60
done
[[ $PUSHED -eq 1 ]] || { echo "PILOT_T4_FAIL push"; exit 1; }
echo "pushed $REF (версия $(grep -o 'version [0-9]*' /tmp/kphi_pilot_t4_push.log | tail -1))"

# --- 4. ожидание (потолок 2 ч)
DEADLINE=$(( $(date +%s) + 7200 ))
STATE=""
while [[ $(date +%s) -lt $DEADLINE ]]; do
  ST=$(timeout 120 kaggle kernels status "$REF" 2>&1 | tail -1)
  NEW=$(echo "$ST" | grep -oP 'KernelWorkerStatus\.\K[A-Z]+')
  [[ -n "$NEW" && "$NEW" != "$STATE" ]] && { echo "$(date +%H:%M:%S) state=$NEW"; STATE=$NEW; }
  case "$NEW" in
    COMPLETE) break ;;
    ERROR|FAILED|CANCEL*) echo "PILOT_T4_FAIL $NEW"; exit 1 ;;
  esac
  sleep 90
done
[[ "$NEW" == "COMPLETE" ]] || { echo "PILOT_T4_FAIL timeout"; exit 1; }

# --- 5. output + проверки
rm -rf "$OUTBASE"; mkdir -p "$OUTBASE"
PULLED=0
for attempt in 1 2; do
  if timeout 600 kaggle kernels output "$REF" -p "$OUTBASE" >/tmp/kphi_pilot_t4_pull.log 2>&1; then PULLED=1; break; fi
  echo "pull попытка $attempt не прошла: $(tail -2 /tmp/kphi_pilot_t4_pull.log | tr '\n' ' ')"; sleep 60
done
[[ $PULLED -eq 1 ]] || { echo "PILOT_T4_FAIL pull"; exit 1; }
JSON=$(ls "$OUTBASE"/results/s11_pilot_r2c_t4.json 2>/dev/null | head -1)
[[ -n "$JSON" ]] || { echo "PILOT_T4_FAIL no_json"; exit 1; }
CHK=$($PY - "$JSON" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
ok = (d.get("platform") == "cuda:bf16" and d.get("done_marker") == "S11_PILOT_R2C_CUDA_DONE"
      and d.get("smoke") is False and len(d.get("per_model") or {}) == 3
      and all(m.get("axis_a", {}).get("perm_w4", {}).get("d_med") is not None
              for m in d.get("per_model", {}).values()))
print(f"platform={d.get('platform')} marker={d.get('done_marker')} models={len(d.get('per_model') or {})} "
      f"stop1_id={d.get('stop_points', {}).get('stop1_identity_max')} duration={d.get('duration_s')}")
sys.exit(0 if ok else 1)
PYEOF
) || { echo "PILOT_T4_FAIL json_invalid: $CHK"; exit 1; }
cp "$JSON" "$FINAL"
echo "копировано в $FINAL ($(sha256sum "$FINAL" | cut -c1-16))"
echo "PILOT_T4_OK sha_pilot=$SHA_PILOT $CHK"
exit 0

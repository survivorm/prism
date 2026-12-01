#!/usr/bin/env bash
# kaggle_s11_r2c_full.sh — основной прогон S11 r2c на T4/bf16 (TZ §9).
#
# Собирает 2-ячеечный kernel `voroninmichael/prism-phi-s11-r2c-full`:
#   cell 1 — доносит phi_lib.py + tools/artifact_io.py в /kaggle/working (base64, дословно)
#            и задаёт env: PRISM_DEV=cuda, PRISM_DTYPE=bf16, S11_STAGE_NAME=s11r2c,
#            S11_R2C_MODE=full, S11_R2C_NMODEL (26/40/40), PHI_BUDGET_S11, PHI_STAGE_SHA;
#   cell 2 — CONCAT phi_lib.py + phi_s11_importance.py (та же сборка, что локальный
#            run_s11_local.py — stage_sha256_16 идентичен платформам).
# n_model: gpt2-124M=26, opt-125m=40, SmolLM2-1.7B=40 (TZ §5.4 из pилота r2c.3;
# dim-3 sd_max; TZ-ревизия TZ_S11_fix_r2c_r2.md §4).
# Пушит, ждёт (потолок 9.5 h), тянет output, проверяет артефакт
# (ok/data_ok=True, truncated=False, device=cuda, errors=0, 3 модели,
# n_docs_r2c == NM_*, stage_sha256_16 == SHA_STAGE) и хранит артефакт в
# results/kaggle_out/phi-s11r2c/results/theory_phi/s11r2c.json.
# done_marker S11_DONE — только в stdout (kernel log), в артефакте его НЕТ
# (phi_lib.run_stage, р7 NEW-MAJOR-2). Ничего не интерпретирует.
#
# S11_R2C_WAIT_ONLY=1 — режим ожидания БЕЗ пуша: если kernel уже в очереди/прогоне —
# только ждать и перетянуть; если remote COMPLETE без локального артефакта — перетянуть
# (resume); если статус не читается — ОТКАЗ (не пушить). Использовать при перезапуске
# после обрыва, чтобы не запустить второй 9-часовой прогон поверх живого.
#
# Коды возврата: 0 = OK, 2 = уже сделано, 3 = BUSY/неизвестный статус (не пушить), 1 = FAIL.
# Строки: S11R2C_T4_OK / S11R2C_T4_FAIL / S11R2C_T4_ALREADY / S11R2C_T4_BUSY /
# S11R2C_T4_WAIT / S11R2C_T4_WAIT_UNKNOWN / S11R2C_T4_RESUME / S11R2C_T4_DRY_OK.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PRISM_DIR=$PWD
PY="$PRISM_DIR/.venv/bin/python"

KUSER=${KAGGLE_USER:-voroninmichael}
SLUG="prism-phi-s11-r2c-full"
REF="${KUSER}/${SLUG}"
# Реальный slug: Kaggle slugирует title ("Prism: phi-s11-r2c-full (T4/bf16)" ->
# prism-phi-s11-r2c-full-t4-bf16); базовый REF не резолвится (status = Permission denied).
# При повторном запуске берём из URL push-лога (30.11: обёртка поллила неправильный
# slug, kernel был RUNNING — 9.5h-таймаут убил бы прогон). PLOG — только успешный push
# (push-redirect идёт в PUSHLOG, чтобы неудачная попытка не затирала URL — MAJOR-1 r5).
PLOG=/tmp/kphi_s11r2c_full_push.log
PUSHLOG=/tmp/kphi_s11r2c_full_last_push.log
if [[ -f "$PLOG" ]]; then
  AREF=$(grep -oP 'kaggle\.com/code/\K\S+' "$PLOG" | tail -1)
  [[ -n "$AREF" ]] && REF="$AREF"
fi
WAIT_ONLY=${S11_R2C_WAIT_ONLY:-0}
LIB=experiments/_audit_checks/phi_lib.py
AIO=tools/artifact_io.py
STAGE=experiments/_audit_checks/phi_s11_importance.py
OUTBASE=results/kaggle_out/phi-s11r2c
FINAL="$OUTBASE/results/theory_phi/s11r2c.json"
NM_GPT2=${S11_R2C_NMODEL_GPT2:-26}
NM_OPT=${S11_R2C_NMODEL_OPT:-40}
NM_SMOL=${S11_R2C_NMODEL_SMOL:-40}
BUDGET=${PHI_BUDGET_S11:-32400}   # 9 h
DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1

[[ -f "$LIB" && -f "$AIO" && -f "$STAGE" ]] || { echo "нет исходных файлов"; exit 1; }
# ok-check (р7 NEW-MAJOR-2): гейт по РЕАЛЬНЫМ полям артефакта стадии —
# ok/data_ok (phi_lib run_stage: finish), truncated, errors, device, models,
# n_docs_r2c, stage_sha256_16. done_marker/platform в артефакте НЕТ
# (маркер S11_DONE — stdout-only, kernel log).
artifact_ok() {
  $PY - "$1" "$2" "$3" "$4" "$5" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
nm_g, nm_o, nm_s = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ok_ok = d.get("ok") is True and d.get("data_ok") is True
trunc_ok = d.get("truncated") is False
errors_ok = (d.get("errors") in ({}, None))
dev_ok = d.get("device") == "cuda"
# р8 NEW-MINOR-5: bf16-половина платформы — по реальному полю models.<n>.dtype
# (ячейка захардкодила PRISM_DTYPE=bf16; fp32 на cuda — только намеренным PRISM_DTYPE)
dtype_ok = all(str((m or {}).get("dtype", "")).endswith("bfloat16")
               for m in (d.get("models") or {}).values())
models_ok = len(d.get("models") or {}) == 3
docs_ok = (d.get("models", {}).get("gpt2-124M", {}).get("r2c", {}).get("n_docs_r2c") == nm_g
           and d.get("models", {}).get("opt-125m", {}).get("r2c", {}).get("n_docs_r2c") == nm_o
           and d.get("models", {}).get("SmolLM2-1.7B", {}).get("r2c", {}).get("n_docs_r2c") == nm_s)
# NEW-MAJOR-1 (ревью r6): resume-ветка может перетянуть версию чужих исходников —
# сверяем stage_sha256_16 с локальным $SHA_STAGE (как ALREADY-ветка)
stage_ok = d.get("stage_sha256_16") == sys.argv[5]
ok = ok_ok and trunc_ok and errors_ok and dev_ok and dtype_ok and models_ok and docs_ok and stage_ok
mods = {n: (m.get("r2c") or {}).get("n_docs_r2c") for n, m in (d.get("models") or {}).items()}
dtypes = {n: (m or {}).get("dtype") for n, m in (d.get("models") or {}).items()}
print(f"ok={d.get('ok')} data_ok={d.get('data_ok')} truncated={d.get('truncated')} "
      f"device={d.get('device')} dtypes={dtypes} errors={d.get('errors')} r2c_docs={mods} "
      f"stage_sha={d.get('stage_sha256_16')} stage_ok={stage_ok} dtype_ok={dtype_ok}")
sys.exit(0 if ok else 1)
PYEOF
}

# SHA_STAGE — sha256 содержимого cell 2 (текст, UTF-8); ТОТ ЖЕ concat, что в
# run_s11_local.py ("\n\n# ---------------- стадия ----------------\n"), иначе
# stage_sha256_16 будет разным на платформах. Считаем ДО сборки (shell),
# сборщик проверяет совпадение (assert).
SHA_STAGE=$($PY - "$LIB" "$STAGE" <<'PYEOF'
import hashlib, sys
lib = open(sys.argv[1]).read()
stage = open(sys.argv[2]).read()
cell2 = lib + "\n\n# ---------------- стадия ----------------\n" + stage
print(hashlib.sha256(cell2.encode("utf-8")).hexdigest()[:16])
PYEOF
)
[[ -n "$SHA_STAGE" ]] || { echo "S11R2C_T4_FAIL no_sha_stage (compute)"; exit 1; }

# --- 1. уже сделано? (тот же гейт, что post-pull: artifact_ok по локальному FINAL;
# р7 NEW-MAJOR-2: done_marker/platform в артефакте стадии нет — только stdout)
if [[ -f "$FINAL" ]]; then
  if artifact_ok "$FINAL" "$NM_GPT2" "$NM_OPT" "$NM_SMOL" "$SHA_STAGE" >/dev/null 2>&1; then
    echo "S11R2C_T4_ALREADY $(sha256sum "$FINAL" | cut -c1-16)"; exit 2
  fi
  echo "  локальный артефакт есть, но не подходит (ok/поля/sha) — пересборка"
fi

# --- 1b. remote-статус: не пушить второй раз (MAJOR-1/2 r5, NEW-MAJOR-1/NEW-MINOR-3 r6)
REMOTE=$(timeout 120 kaggle kernels status "$REF" 2>&1 | tail -1)
RSTATE=$(echo "$REMOTE" | grep -oP 'KernelWorkerStatus\.\K[A-Z]+')
if [[ "$WAIT_ONLY" == "1" ]]; then
  # wait-only: allowlist — только известные состояния; любой другой (пустой/
  # ERROR/CANCELED/…) — отказ, не push (NEW-MINOR-3 r6)
  case "$RSTATE" in
    "")
      echo "S11R2C_T4_WAIT_UNKNOWN (статус не читается: ${REMOTE:0:120}) — wait-only: не пушу"; exit 3 ;;
    RUNNING|QUEUED)
      echo "S11R2C_T4_WAIT (на Kaggle уже $RSTATE, ref=$REF) — жду без ре-пуша"
      SKIP_PUSH=1 ;;
    COMPLETE)
      echo "S11R2C_T4_RESUME (remote COMPLETE, валидного локального артефакта нет, ref=$REF) — тяну без пуша"
      SKIP_PUSH=1; SKIP_WAIT=1 ;;
    *)
      echo "S11R2C_T4_WAIT_UNKNOWN (статус $RSTATE: ${REMOTE:0:120}) — wait-only: не пушу"; exit 3 ;;
  esac
fi
if [[ "$WAIT_ONLY" != "1" && ( "$RSTATE" == "RUNNING" || "$RSTATE" == "QUEUED" ) ]]; then
  echo "S11R2C_T4_BUSY (на Kaggle уже идёт $RSTATE, ref=$REF) — не пушу второй раз"; exit 3
fi

# --- 2. сборка ячейки (cell 2 = concat lib+stage, как run_s11_local.py)
KDIR=/tmp/kphi_s11_r2c_full
rm -rf "$KDIR"; mkdir -p "$KDIR"
$PY - "$LIB" "$AIO" "$STAGE" "$KDIR" "$SHA_STAGE" "$REF" "$NM_GPT2" "$NM_OPT" "$NM_SMOL" "$BUDGET" <<'PYEOF' || { echo "сборка не удалась"; exit 1; }
import base64, hashlib, json, sys
lib, aio, stage, kdir, sha_stage, ref, nm_g, nm_o, nm_s, budget = sys.argv[1:11]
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
    "os.environ['S11_STAGE_NAME'] = 's11r2c'\n"
    "os.environ['S11_R2C_MODE'] = 'full'\n"
    f"os.environ['S11_R2C_NMODEL'] = 'gpt2-124M={nm_g},opt-125m={nm_o},SmolLM2-1.7B={nm_s}'\n"
    f"os.environ['PHI_BUDGET_S11'] = '{budget}'\n"
    f"os.environ['PHI_STAGE_SHA'] = '{sha_stage}'\n"
    "print('S11R2C_T4_HELPERS_OK')\n"
)
# cell 2 — дословный concat (как локальный раннер run_s11_local.py): stage-код видит phi_lib в том же namespace
cell2 = open(lib).read() + "\n\n# ---------------- стадия ----------------\n" + open(stage).read()
cell2_sha = hashlib.sha256(cell2.encode("utf-8")).hexdigest()[:16]
assert cell2_sha == sha_stage, f"SHA_STAGE mismatch: builder={cell2_sha} shell={sha_stage}"
print(f"SHA_STAGE={cell2_sha}")
nb = {"cells": [
        {"cell_type": "code", "metadata": {}, "execution_count": None, "source": cell1.splitlines(keepends=True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "source": cell2.splitlines(keepends=True)},
      ],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "accelerator": "gpu", "dataSources": []},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(kdir + "/kernel.ipynb", "w"))
json.dump({"id": ref, "title": "Prism: phi-s11-r2c-full (T4/bf16)", "code_file": "kernel.ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "machine_shape": "NvidiaTeslaT4", "enable_internet": True,
           "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []},
          open(kdir + "/kernel-metadata.json", "w"))
print(f"собрано: cell1={len(cell1.splitlines())} строк, cell2={len(cell2.splitlines())} строк, sha_stage={sha_stage}")
PYEOF
[[ -n "$SHA_STAGE" ]] || { echo "S11R2C_T4_FAIL no_sha_stage"; exit 1; }

# CJK-гейт по исходникам (ячейки = дословные файлы)
CJK=$(grep -cP '[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]' "$LIB" "$AIO" "$STAGE" | awk -F: '{s+=$2} END{print s+0}')
[[ "$CJK" != "0" ]] && { echo "S11R2C_T4_FAIL cjk_chars=$CJK"; exit 1; }

if [[ $DRY -eq 1 ]]; then
  echo "dry-run: ячейка $KDIR/kernel.ipynb, ref=$REF"
  echo "S11R2C_T4_DRY_OK"; exit 0
fi

if [[ ${SKIP_PUSH:-0} == 1 ]]; then
  # MINOR-1 (ревью r5): сборка НЕ пропускается (выполняется выше как sanity-чек
  # shell<->builder); пропущен только push
  echo "wait-only: push пропущен (сборка выполнена как sanity-чек), kernel уже $RSTATE, ref=$REF"
else
# --- 3. push (2 попытки; redirect в PUSHLOG — неудачная попытка не затирает PLOG, MAJOR-1 r5)
PUSHED=0
for attempt in 1 2; do
  if timeout 300 kaggle kernels push -p "$KDIR" >"$PUSHLOG" 2>&1; then PUSHED=1; break; fi
  echo "push попытка $attempt не прошла: $(tail -2 "$PUSHLOG" | tr '\n' ' ')"
  grep -qi "quota\|exceeded" "$PUSHLOG" && { echo "S11R2C_T4_FAIL quota"; exit 1; }
  sleep 60
done
[[ $PUSHED -eq 1 ]] || { echo "S11R2C_T4_FAIL push"; exit 1; }
# PLOG — только по факту успешного пуша (источник реального slug при перезапусках)
cat "$PUSHLOG" > "$PLOG"
rm -rf "$KDIR.pushed"
cp -a "$KDIR" "$KDIR.pushed" 2>/dev/null || true   # снапшот того, что реально ушло (MINOR-2/NEW-MINOR-2 r5/r6)
# реальный slug — из URL push-лога (title slugируется Kaggle)
AREF=$(grep -oP 'kaggle\.com/code/\K\S+' "$PLOG" | tail -1)
[[ -n "$AREF" ]] && REF="$AREF"
echo "pushed $REF (версия $(grep -o 'version [0-9]*' "$PLOG" | tail -1))"
fi

# --- 4. ожидание (потолок 9.5 h)
if [[ ${SKIP_WAIT:-0} == 1 ]]; then
  NEW="COMPLETE"   # MAJOR-2 r5: resume-путь — remote уже COMPLETE
else
DEADLINE=$(( $(date +%s) + 34200 ))
STATE=""
while [[ $(date +%s) -lt $DEADLINE ]]; do
  ST=$(timeout 120 kaggle kernels status "$REF" 2>&1 | tail -1)
  NEW=$(echo "$ST" | grep -oP 'KernelWorkerStatus\.\K[A-Z]+')
  [[ -n "$NEW" && "$NEW" != "$STATE" ]] && { echo "$(date +%H:%M:%S) state=$NEW"; STATE=$NEW; }
  case "$NEW" in
    COMPLETE) break ;;
    ERROR|FAILED|CANCEL*) echo "S11R2C_T4_FAIL $NEW"; exit 1 ;;
  esac
  sleep 120
done
[[ "$NEW" == "COMPLETE" ]] || { echo "S11R2C_T4_FAIL timeout"; exit 1; }
fi

# --- 5. output + проверки
rm -rf "$OUTBASE"; mkdir -p "$OUTBASE"
PULLED=0
for attempt in 1 2; do
  if timeout 600 kaggle kernels output "$REF" -p "$OUTBASE" >/tmp/kphi_s11r2c_full_pull.log 2>&1; then PULLED=1; break; fi
  echo "pull попытка $attempt не прошла: $(tail -2 /tmp/kphi_s11r2c_full_pull.log | tr '\n' ' ')"; sleep 60
done
[[ $PULLED -eq 1 ]] || { echo "S11R2C_T4_FAIL pull"; exit 1; }
JSON=$(ls "$OUTBASE"/results/theory_phi/s11r2c.json 2>/dev/null | head -1)
[[ -n "$JSON" ]] || { echo "S11R2C_T4_FAIL no_json"; exit 1; }
CHK=$(artifact_ok "$JSON" "$NM_GPT2" "$NM_OPT" "$NM_SMOL" "$SHA_STAGE") \
  || { echo "S11R2C_T4_FAIL json_invalid: $CHK"; exit 1; }
# $JSON и $FINAL — один и тот же путь ($OUTBASE/results/theory_phi/s11r2c.json)
echo "копировано в $FINAL ($(sha256sum "$JSON" | cut -c1-16))"
echo "S11R2C_T4_OK sha_stage=$SHA_STAGE $CHK"
exit 0

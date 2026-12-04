#!/usr/bin/env bash
# E16s SB5: Kaggle CPU-сессии с resume. Один запуск = одна сессия ядра (чанк доков),
# дельта-чекпоинт забирается из лога/вывода ядра и вкладывается в следующую сессию.
#
#   ./tools/kaggle_sb5.sh --session s1 [--max-sessions 1] [--docs 40] [--wait-only] [--dry]
#
# Выходы: 0 сессия съедена; 2 всё посчитано (артефакт готов); 3 на Kaggle уже идёт (не пушим);
# 1 ошибка (в т.ч. харвест пуст — потеря работы НЕ молчит).
#
# Почему так: Kaggle режет ядро по хард-тайму; чекпоинт обязан пережить убийство, а stdout-лог
# обрезается, поэтому в лог печатается только дельта текущей сессии (сотни КБ), а накопленное
# состояние ездит внутри image ядра (sb5_export/store не трогаем).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python3}
REF=voroninmichael/prism-e16s-sb5-restore
KDIR=${KSB5_DIR:-/tmp/ksb5}
CKDIR=${KSB5_CK:-/data/e16s_sb5_ckpt}
CKDS=prism-e16s-sb5-ckpt
CKDS_DIR=${KSB5_CKDS_DIR:-/tmp/ksb5_ckpt_ds}
DOCS=${KSB5_DOCS:-40}
BUDGET=${KSB5_BUDGET:-2700}          # мягкий потолок СЕССИИ, с (должен быть < хард-тайма Kaggle)
SESSION=s1
MAXSESS=1
WAIT_ONLY=0
DRY=0
DEADLINE_S=${KSB5_DEADLINE:-14400}   # ожидание одной сессии, с
while [[ $# -gt 0 ]]; do
  case "$1" in
    --session) SESSION=$2; shift 2 ;;
    --max-sessions) MAXSESS=$2; shift 2 ;;
    --docs) DOCS=$2; shift 2 ;;
    --budget) BUDGET=$2; shift 2 ;;
    --wait-only) WAIT_ONLY=1; shift ;;
    --dry) DRY=1; shift ;;
    *) echo "неизвестный флаг $1"; exit 1 ;;
  esac
done
mkdir -p "$KDIR" "$CKDIR"
PUSHLOG=/tmp/ksb5_push.log

status_of() { timeout 120 kaggle kernels status "$REF" 2>&1 | tail -1; }

sync_ckpt_ds() {  # накопленные чекпоинты → датасет, который монтируется в ядро
  mkdir -p "$CKDS_DIR"
  # только ПОСЛЕДНИЙ самосодержательный набор (шапка + самая свежая кумулятивная дельта)
  local latest
  latest=$(ls -1t "$CKDIR"/sb5_ckpt_*.json 2>/dev/null | head -1)
  [[ -n $latest ]] || { echo "sync_ckpt_ds: чекпоинтов пока нет"; return 0; }
  rm -f "$CKDS_DIR"/sb5_ckpt_*.json
  for f in "$CKDIR"/sb5_ckpt_*.json; do
    [[ -f $f ]] || continue
    [[ $(stat -c%s "$f") -le 15000000 ]] || { echo "sync_ckpt_ds: $f >15МБ — стоп (разрасти чанк/дельту)"; return 1; }
    cp -f "$f" "$CKDS_DIR/"
  done
  [[ -f $CKDS_DIR/dataset-metadata.json ]] || printf '{"title":"Prism E16S SB5 checkpoints","id":"voroninmichael/%s","isPrivate":true,"licenses":[{"name":"CC0-1.0"}]}' "$CKDS" > "$CKDS_DIR/dataset-metadata.json"
  timeout 300 kaggle datasets version -p "$CKDS_DIR" -m "SB5 checkpoints ($(date -u +%FT%TZ))" >/tmp/ksb5_dsver.log 2>&1 \
    || { timeout 300 kaggle datasets create -p "$CKDS_DIR" >/tmp/ksb5_dsver.log 2>&1; } \
    || { echo "sync_ckpt_ds: пуш не прошёл: $(tail -2 /tmp/ksb5_dsver.log)"; return 1; }
  echo "sync_ckpt_ds: $(ls "$CKDS_DIR"/sb5_ckpt_*.json | wc -l) файлов, $(du -sh "$CKDS_DIR" | cut -f1)"
}

sb5_status() {  # что уже посчитано (без загрузки модели)
  SB5_CKPT="$CKDIR" $PY experiments/e16/e16s_sb5.py --status 2>/dev/null | grep -E "^SB5_STATUS" | tail -3
}

harvest() {  # $1 — каталог с логом/выводом ядра; раскодировать чекпоинты в CKDIR
  local src=$1 got=0 f
  for f in "$src"/*.json; do
    [[ -f $f ]] || continue
    case "$(basename "$f")" in sb5_ckpt_*.json) cp -f "$f" "$CKDIR/" && got=$((got + 1)) ;; esac
  done
  SB5_CKPT="$CKDIR" $PY - "$src" "$CKDIR" <<'PY' 2>&1 | tail -6
import base64, glob, json, os, re, sys, pathlib
src, ck = sys.argv[1], sys.argv[2]
pat = re.compile(r"SB5B64_CKPT_BEGIN\s+([A-Za-z0-9+/=]+)\s+SB5B64_CKPT_END")
blobs, n = set(), 0
for lf in glob.glob(src + "/**/*", recursive=True):
    p = pathlib.Path(lf)
    if not p.is_file():
        continue
    try:
        txt = p.read_text(errors="ignore")
    except Exception:
        continue
    for b in pat.findall(txt):
        blobs.add(b)
for b in blobs:
    try:
        files = json.loads(base64.b64decode(b))
    except Exception as e:
        print("harvest: blob не декодирован", e); continue
    for name, data in files.items():
        if not name.startswith("sb5_ckpt_"):
            print("harvest: постороннее имя", name); continue
        (pathlib.Path(ck) / name).write_bytes(base64.b64decode(data))
        print("harvest:", name, len(data), "B"); n += 1
print(f"HARVEST_OK файлов={n} blob={len(blobs)}" if n else "HARVEST_EMPTY")
PY
  return $got
}

for ((i = 1; i <= MAXSESS; i++)); do
  echo "=== сессия $i/$MAXSESS (session=$SESSION docs=$DOCS budget=$BUDGET) ==="
  sb5_status
  if SB5_CKPT="$CKDIR" $PY - <<'PYCHK'
import glob, json, os, sys
ck = os.environ["SB5_CKPT"]
if glob.glob(ck + "/sb5_restore_*.json"):
    sys.exit(0)                          # артефакт готов — делать нечего
for f in glob.glob(ck + "/sb5_ckpt_*.json"):
    d = json.loads(open(f).read()); sc = d.get("scope", {})
    n = int(sc.get("n_eval_docs") or 0)
    if n and len(d.get("done") or []) >= n:
        sys.exit(0)                      # посчитано всё, артефакт не дописан — разбор вручную
sys.exit(1)                              # есть незавершённый чекпоинт (или пусто) — продолжаем
PYCHK
  then echo "SB5_KAGGLE_ALREADY_DONE (артефакт или полный чекпоинт) — не пушу"; exit 2; fi

  if [[ $WAIT_ONLY -ne 1 ]]; then
    sync_ckpt_ds
    $PY experiments/e16/sb5_kaggle_build.py --dir "$KDIR" --docs "$DOCS" \
        --session "$SESSION" --session-budget "$BUDGET" || { echo "SB5_KAGGLE_FAIL build"; exit 1; }
    [[ $DRY -eq 1 ]] && { echo "SB5_KAGGLE_DRY_OK"; exit 0; }
    R=$(status_of)
    case "$R" in
      *RUNNING*|*QUEUED*|*RUNNING_KERNEL*) echo "SB5_KAGGLE_BUSY: $R"; exit 3 ;;
    esac
    timeout 300 kaggle kernels push -p "$KDIR" >"$PUSHLOG" 2>&1 \
      || { echo "SB5_KAGGLE_FAIL push: $(tail -3 "$PUSHLOG")"; exit 1; }
    echo "push ok: $(tail -1 "$PUSHLOG")"
  fi

  DL=$(( $(date +%s) + DEADLINE_S )); LAST=""
  while [[ $(date +%s) -lt $DL ]]; do
    ST=$(status_of); LAST=${ST##* }
    case "$ST" in
      *COMPLETE*) echo "сессия COMPLETE"; break ;;
      *ERROR*|*FAILED*|*CANCEL*) echo "SB5_KAGGLE_FAIL kernel: $ST"; exit 1 ;;
    esac
    sleep 120
  done
  [[ "$LAST" == *COMPLETE* ]] || { echo "SB5_KAGGLE_TIMEOUT ожидание $DEADLINE_S с (status=$LAST) — ждём дальше через --wait-only"; exit 1; }

  OUT=/tmp/ksb5_out_$SESSION; rm -rf "$OUT"; mkdir -p "$OUT"
  timeout 600 kaggle kernels output "$REF" -p "$OUT" >/tmp/ksb5_pull.log 2>&1 \
    || { echo "SB5_KAGGLE_FAIL pull: $(tail -3 /tmp/ksb5_pull.log)"; exit 1; }
  harvest "$OUT"
  SB5_CKPT="$CKDIR" $PY - "$OUT" <<'PY' || { echo "SB5_KAGGLE_FAIL no_done_marker"; exit 1; }
import glob, pathlib, sys
txt = "\n".join(p.read_text(errors="ignore") for p in pathlib.Path(sys.argv[1]).rglob("*") if p.is_file())
raise SystemExit(0 if "SB5_KAGGLE_SESSION_DONE" in txt else 1)
PY
  sb5_status
  case "$SESSION" in s[0-9]*) SESSION="s$(( ${SESSION#s} + 1 ))" ;;
    *) echo "SB5_KAGGLE_FAIL: имя сессии должно быть вида sN (получено $SESSION)"; exit 1 ;; esac
done
echo "SB5_KAGGLE_LOOP_DONE session_next=$SESSION ckdir=$CKDIR"

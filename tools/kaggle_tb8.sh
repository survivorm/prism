#!/usr/bin/env bash
# E16s TB8 → Kaggle T4: сборка kernel из ЗАКОММИЧЕННОГО файла, push, ожидание,
# харвест артефакта с проверками. Протокол: пуш только с чистым git (sha файла в
# артефакте обязан восстанавливаться из git — G7).
#
#   ./tools/kaggle_tb8.sh push     — собрать+пушнуть (требует: датасет готов, дерево чистое)
#   ./tools/kaggle_tb8.sh wait     — ждать сессию и забрать артефакт (можно --wait-only позже)
#   ./tools/kaggle_tb8.sh verify   — sha датасета и локального стора совпали (скачать и сверить)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
SELF=$(readlink -f "$0")   # NIT круга 4: exec "$0" ломался при относительном вызове
REF=voroninmichael/prism-exp128-tb8-kaggle-t4
# замер 09:40: id="...-tb8-k" не совпал с dashified-title => Kaggle завёл сессию по slug
# "...-kaggle-t4" (version 1); повторный push с новым id удвоил бы сессию на том же
# дереве кода, поэтому REF ретаргетнут на фактический slug (kernel.py не тронут)
KDIR=/tmp/ktb8
OUT=/tmp/ktb8out
LOCAL=experiments/e16/sb6_tb8_alloc.py
KERNEL=experiments/e16/sb6_tb8_alloc_k.py
STORE=/data/e16s_sb2/sb2_store_b4.pt
status_of() { timeout 120 kaggle kernels status "$REF" 2>&1 | tail -1; }

case "${1:-}" in
push)
  # G7: пуш только из чистого дерева по этим файлам (иначе sha в артефакте не восстановим)
  if ! git diff --quiet HEAD -- "$KERNEL" "$LOCAL" || [ -n "$(git status --porcelain -- "$KERNEL" "$LOCAL")" ]; then
    echo "PUSH_BLOCKED:working tree differs from HEAD for $KERNEL/$LOCAL — сначала коммит"; exit 1
  fi
  mkdir -p "$KDIR"
  cp "$KERNEL" "$KDIR/kernel.py"
  LOCAL_SHA=$(sha256sum "$LOCAL" | cut -d' ' -f1)
  COMMIT=$(git rev-parse HEAD)
  BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  # ЗАМЕР 11:44: 409 Conflict «title does not resolve to the specified id» — metadata id
  # обязан совпадать с REF (slug из заголовка), иначе Kaggle пытается завести ВТОРУЮ сессию;
  # Kaggle игнорирует "envs" из metadata (сессия умерла за 0.2 с на G7
  # fail-fast, дамп crash.json на месте) => провенанс вшивается ВНУТРЬ файла сборки.
  # sha в артефакте = sha ЗАПУЩЕННОГО файла; sha git-файла отдельно пишется в BUILD_MANIFEST
  # (иначе G7 нечем проверять).
  python3 - "$KDIR/kernel.py" "$COMMIT" "$LOCAL_SHA" "$BUILT" <<'PYINJ'
import sys
path, commit, lsha, built = sys.argv[1:5]
s = open(path, encoding="utf-8").read()
for k, v in (("@@COMMIT@@", commit), ("@@LOCAL_SHA@@", lsha), ("@@BUILT@@", built)):
    assert k in s, f"маркер {k} не найден в {path}"
    s = s.replace(k, v)
assert "@@" not in s.split("def ")[0], "не все метки заменены"
open(path, "w", encoding="utf-8").write(s)
print(f"injected commit={commit[:8]} built={built}")
PYINJ
  sha256sum "$KERNEL" "$LOCAL" "$KDIR/kernel.py" | awk 'BEGIN{
    lab[1]="  | git-file sha (до инжекта; восстановим из git)";
    lab[2]="  | local r2-script sha (= артефакт local_source.script_sha)";
    lab[3]="  | PUSHED kernel sha (= артефакт script_sha)"}
    {print $1, lab[NR]}' > "$KDIR/BUILD_MANIFEST"
  cat > "$KDIR/kernel-metadata.json" <<EOF
{
 "id": "voroninmichael/prism-exp128-tb8-kaggle-t4",
 "title": "Prism: exp128 Tb8 Kaggle T4",
 "code_file": "kernel.py",
 "language": "python",
 "kernel_type": "script",
 "is_private": true,
 "enable_gpu": true,
 "enable_internet": false,
 "dataset_sources": ["voroninmichael/prism-e16s-sb2-store"],
 "competition_sources": [], "kernel_sources": [], "model_sources": [],
 "envs": [
  {"id": "TB8_LOCAL_SHA", "key": "TB8_LOCAL_SHA", "value": "$LOCAL_SHA"},
  {"id": "TB8_BUILD_COMMIT", "key": "TB8_BUILD_COMMIT", "value": "$COMMIT"}
 ]
}
EOF
  echo "push: kernel_sha=$(sha256sum "$KDIR/kernel.py" | cut -c1-12) commit=${COMMIT:0:8}"
  # -q у kernels push нет в этом CLI (замер 09.36: "unrecognized arguments: -q");
  # форма как во всех прочих обвязках: timeout + -p + лог
  timeout 300 kaggle kernels push -p "$KDIR" >/tmp/ktb8_push.log 2>&1 || { tail -5 /tmp/ktb8_push.log; exit 1; }
  tail -2 /tmp/ktb8_push.log
  shift || true; exec bash "$SELF" wait   # bash-форма: файла без +x (замер 09:40 Permission denied)
  ;;
wait)
  # Q2B ревью круга 2: на ЛЮБОМ терминальном статусе сначала забираем output
  # (при красном гейте/крахе порт пишет _partial/_crash — это часовой GPU-труд),
  # вердикт разбираем уже по скачанному
  deadline=$(( $(date +%s) + ${TB8_DEADLINE:-32400} ))
  TERM=""; UNK=0
  while :; do
    S=$(status_of)
    echo "[$(date +%H:%M:%S)] $S"
    case "$S" in
      *RUNNING*|*QUEUED*|*STARTING*|*PENDING*) UNK=0 ;;
      *COMPLETE*) TERM="COMPLETE"; break ;;
      *FAILED*) TERM="FAILED"; break ;;
      *CANCEL*) TERM="CANCEL"; break ;;
      *ERROR*) TERM="ERROR"; break ;;
      # NIT круга 3: 403/429 у status API — поток, а не терминал; порог 2 поднят до 10
      # (~20 мин непрерывного мусора), иначе 9-часовое ожидание рвалось бы за ~4 мин
      *) UNK=$((UNK + 1)); [ "$UNK" -ge 10 ] && { TERM="OTHER:$S"; break; } ;;
    esac
    [ "$(date +%s)" -ge "$deadline" ] && { echo "WAIT_DEADLINE (сессия может идти — повторить wait)"; exit 3; }
    sleep 120
  done
  rm -rf "$OUT"; mkdir -p "$OUT"
  if ! timeout 600 kaggle kernels output "$REF" -p "$OUT"; then
    echo "HARVEST_OUTPUT_FAILED term=$TERM"; exit 1
  fi
  if ! grep -q "TB8_K_DONE" "$OUT"/*.log "$OUT"/*.json 2>/dev/null; then
    # аварийные артефакты — только когда маркера НЕТ (иначе не тащим серединный _partial
    # в results/, его потом не вычищает успешный wait — NIT круга 3)
    cp "$OUT"/exp128_sb6_tb8_alloc_r3k_partial.json results/E16s/ 2>/dev/null || true
    cp "$OUT"/exp128_sb6_tb8_alloc_r3k_crash.json results/E16s/ 2>/dev/null || true
    echo "HARVEST_NO_MARKER term=$TERM termfiles=$(ls "$OUT" | tr '\n' ' ')"; exit 1
  fi
  ARTF=$(ls "$OUT"/exp128_sb6_tb8_alloc_r3k.json 2>/dev/null | head -1)
  [ -z "$ARTF" ] && { echo "HARVEST_NO_ARTIFACT"; exit 1; }
  # красный гейт => порт вернёт rc=2 => сессия FAILED; это НЕ потеря: маркер и артефакт
  # на месте, NOT_VERIFIED публикуется по TZ §6
  [ "$TERM" != "COMPLETE" ] && echo "NOTE: term=$TERM, артефакт с маркером — вероятен NOT_VERIFIED"
  # CJK-гейт на забираемое (воркеры/Gate-правило 7)
  grep -qP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}\x{ac00}-\x{d7af}]" "$ARTF" && { echo "HARVEST_CJK"; exit 1; }
  # NIT круга 3: cp без гейта давал exit 0 + HARVEST_OK при пустом results/E16s/
  cp "$ARTF" results/E16s/ || { echo "HARVEST_COPY_FAILED $ARTF"; exit 1; }
  cp "$OUT"/*.log logs/E16s/sb6_tb8_alloc_r3k.log 2>/dev/null || true
  # NIT круга 4: успешный харвест вычищает аварийные файлы той же ревизии, оставшиеся
  # от предыдущего неудачного wait (иначе гейты видят устаревший _partial рядом с полным)
  rm -f results/E16s/exp128_sb6_tb8_alloc_r3k_partial.json \
        results/E16s/exp128_sb6_tb8_alloc_r3k_crash.json
  echo "HARVEST_OK $ARTF -> results/E16s/ (лог в logs/E16s/sb6_tb8_alloc_r3k.log)"
  ;;
verify)
  rm -rf /tmp/ksb2verify && mkdir -p /tmp/ksb2verify
  timeout 900 kaggle datasets download voroninmichael/prism-e16s-sb2-store -p /tmp/ksb2verify -q || exit 1
  cd /tmp/ksb2verify && unzip -o -q *.zip 2>/dev/null || true
  # NIT круга 3: ""/$OLDPWD несовместимы с абсолютным STORE (путь склеивался, b был
  # пустой, а два пустых хэша печатали ложный MATCH); теперь абсолютный путь + assert
  # непустоты обоих хэшей
  a=$(sha256sum sb2_store_b4.pt 2>/dev/null | cut -d' ' -f1)
  b=$(sha256sum "$STORE" 2>/dev/null | cut -d' ' -f1)
  [ -n "$a" ] && [ -n "$b" ] || { echo "VERIFY_HASH_EMPTY a=${a:0:12} b=${b:0:12}"; exit 1; }
  [ "$a" = "$b" ] && echo "STORE_SHA_MATCH $a" || { echo "STORE_SHA_MISMATCH kaggle=$a local=$b"; exit 1; }
  ;;
*) echo "использование: $0 push|wait|verify"; exit 1 ;;
esac

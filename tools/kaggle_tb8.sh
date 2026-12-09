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
  cp "$KERNEL" "$KDIR/kernel_orig.py"   # для reverse-проверки инжекта (удаляется после)
  LOCAL_SHA=$(sha256sum "$LOCAL" | cut -d' ' -f1)
  COMMIT=$(git rev-parse HEAD)
  BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  # ревью порта круга 2, п.4: раньше пустые COMMIT/LOCAL_SHA проходили сборку и падали
  # через 8 часов на assert порта (потраченный GPU-слот) — фейлим СРАЗУ
  [ ${#COMMIT} -ge 8 ] || { echo "BUILD_BLOCKED: пустой git commit"; exit 1; }
  [ ${#LOCAL_SHA} -eq 64 ] || { echo "BUILD_BLOCKED: пустой sha локального скрипта"; exit 1; }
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
    n = s.count(k)
    # ровно одно вхождение: при двух и более str.replace меняет и маркеры внутри
    # функции де-инжекта, и артефакт получает «заполненный», но невосстановимый
    # провенанс (замер 12:36)
    assert n == 1, f"маркер {k} встречается {n} раз (ожидался ровно 1) — не правь его в коде"
    s = s.replace(k, v)
for k in ("@@COMMIT@@", "@@LOCAL_SHA@@", "@@BUILT@@"):
    assert k not in s, f"маркер {k} остался"
# реверс-самопроверка: то же самое обратное заменением обязано вернуть исходный текст
import hashlib
orig = hashlib.sha256(open(path.replace("/kernel.py", "/kernel_orig.py"), "rb").read()).hexdigest()
back = s
for k, v in (("@@COMMIT@@", commit), ("@@LOCAL_SHA@@", lsha), ("@@BUILT@@", built)):
    back = back.replace(v, k)
assert hashlib.sha256(back.encode("utf-8")).hexdigest() == orig, \
    "де-инжект не воспроизводит гитовый файл — не пушить"
open(path, "w", encoding="utf-8").write(s)
print(f"injected commit={commit[:8]} built={built} reverse-check=OK")
PYINJ
  rm -f "$KDIR/kernel_orig.py"
  sha256sum "$KERNEL" "$LOCAL" "$KDIR/kernel.py" | awk 'BEGIN{
    lab[1]="  | git-file sha (до инжекта; восстановим из git)";
    lab[2]="  | local r2-script sha (= артефакт local_source.script_sha)";
    lab[3]="  | PUSHED kernel sha (= артефакт script_sha)"}
    {print $1, lab[NR]}' > "$KDIR/BUILD_MANIFEST"
  # ревью порта круга 2, MAJOR п.1: манифест «залитый sha ↔ гитовый sha» жил только в /tmp
  # и умирал вместе с ним — кладём его в logs/ (git), рядом с логом прогона
  mkdir -p logs/E16s
  { echo "# BUILD_MANIFEST exp128-K r3  built=$BUILT"
    echo "# ref=$REF"
    cat "$KDIR/BUILD_MANIFEST"; } > logs/E16s/sb6_tb8_build_manifest_r3.txt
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
  # Независимое подтверждение «залитый код == задеплоенный код» (ревью порта круга 2,
  # MAJOR п.2): раньше надо было ВЕРИТЬ, что art.script_sha — это то, что реально исполнилось.
  # Kaggle умеет отдавать исходник ядра (замер 12:50: kernels pull даёт байт-в-байт файл
  # сборки), поэтому сверяем его sha с артефактом и де-инжектим к гитовому blob.
  rm -rf /tmp/kpull; mkdir -p /tmp/kpull
  timeout 300 kaggle kernels pull "$REF" -p /tmp/kpull >/dev/null 2>&1 \
    || { echo "VERIFY_PULL_FAILED"; exit 1; }
  .venv/bin/python - results/E16s/$(basename "$ARTF") /tmp/kpull <<'PYV'
import hashlib, json, sys, glob, os
art_path, pull_dir = sys.argv[1], sys.argv[2]
src = glob.glob(os.path.join(pull_dir, "*.py"))
assert len(src) == 1, src
pushed = open(src[0], "rb").read()
art = json.load(open(art_path, encoding="utf-8"))
meta = art.get("meta", {}) or art.get("result", {}).get("meta", {})
bs = meta.get("build_stamp") or {}
rt, gs = meta.get("kernel_runtime_sha", ""), meta.get("script_sha", "")
sha_pushed = hashlib.sha256(pushed).hexdigest()
ok_runtime = sha_pushed == rt
txt = pushed.decode("utf-8")
for key, tag in (("commit", "COMMIT"), ("local_sha", "LOCAL_SHA"), ("built_at", "BUILT")):
    val = str(bs.get(key) or "")
    assert val and val != "@@%s@@" % tag, ("маркер не заменён", key)
    txt = txt.replace(val, "@@%s@@" % tag)
back = hashlib.sha256(txt.encode("utf-8")).hexdigest()
print(f"VERIFY kernel_runtime_sha: pushed={sha_pushed[:12]} art={rt[:12]} MATCH={ok_runtime}")
print(f"VERIFY де-инжект -> script_sha: {back[:12]} art={gs[:12]} "
      f"MATCH={back == gs} (с сверкой с git-блобом — отдельной командой)")
assert ok_runtime and back == gs, "провенанс залитого кода не подтверждён"
print("VERIFY_SOURCE_OK")
PYV
  # вторая нога: тот же sha против гитового blob'а закоммиченной ревизии
  GITSHA=$(git show "${COMMIT_PUSH:-HEAD}":"$KERNEL" 2>/dev/null | sha256sum | cut -d' ' -f1)
  echo "NOTE: гитовый blob $KERNEL = ${GITSHA:0:12} (совпадение со script_sha проверяет gate_provenance)"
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

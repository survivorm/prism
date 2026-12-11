#!/usr/bin/env bash
# Забрать вывод VF r6-кернела (json-лог запуска + артефакт) и уложить в репозиторий.
# source of truth чисел — артефакт/лог (trackio на Kaggle не пишем).
set -eu
cd "$(dirname "$0")/.."
OUT=/tmp/vf_r6_out
rm -rf "$OUT"; mkdir -p "$OUT"
kaggle kernels output voroninmichael/prism-vf-r6-t4-judge-bank-v3 -p "$OUT" >/dev/null
find "$OUT" -name 'vf_gen_r6_t4.json*' -o -name '*.json' | head
if [[ -f "$OUT/results/E16s/vf_gen_r6_smoke.json" ]]; then
  cp "$OUT/results/E16s/vf_gen_r6_smoke.json" results/E16s/vf_gen_r6_smoke.json
  echo "VF_R6_SMOKE_SAVED"
fi
if [[ -f "$OUT/results/E16s/vf_gen_r6_t4.json" ]]; then
  cp "$OUT/results/E16s/vf_gen_r6_t4.json" results/E16s/vf_gen_r6_t4.json
  echo "VF_R6_ARTIFACT_SAVED results/E16s/vf_gen_r6_t4.json"
else
  echo "FATAL: артефакт не найден в выводе; содержимое:"; find "$OUT" -type f | head -20; exit 1
fi
# stdout-лог кернела сохраняется вручную: kaggle kernels status + export через UI/CLI —
# при необходимости распечатать cells outputs из "$OUT"

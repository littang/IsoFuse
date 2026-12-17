#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=./isofuse_data/pdac_benchmark_20261123_v1
p="$r/envs/commot_pilot_v1/bin/python"
rs=./isofuse_env/envs/cci-spacci/bin/Rscript
"$p" -c 'import validate; v=validate.checked(); print("FROZEN_MODEL_VERIFIED",v["choices"]["TypeExpert"]["primary"])'
sha256sum MODEL_LOCK.json validate.py prepare_unseen.py > EVALUATION_CODE.sha256
mapfile -t donors < <("$p" -c 'import json; print(*[v["donor"] for v in json.load(open("external_sources/GSE202051_source.json"))["selected"]],sep="\n")')
test "${#donors[@]}" -eq 3
cases=()
for d in "${donors[@]}"; do
  seed=$((2026120700+${d#U}))
  cases+=("heldout_${d}_${seed}")
  "$p" prepare_unseen.py "$d" > "$d-design.log" 2>&1
  nohup "$rs" composition_native.R "${d}_cases.tsv" > "$d-compose.log" 2>&1 < /dev/null & 
  echo "$d composition=$!"
done
"$rs" spacci_registry.R
nohup "$p" native_validation.py "${cases[@]}" > external_native.log 2>&1 < /dev/null &
native=$!
echo "native=$native"
for ((i=0;i<240;i++)); do
  waiting=0
  for c in "${cases[@]}"; do
    for a in TypeExpert HVGStable AdRoit MuSiC; do
      root="native/$a/cases/$c/native"
      if test -s "$root/spacci/STATUS.json" && grep -q '"FAILED"' "$root/spacci/STATUS.json"; then
        echo "Failed: $root" >&2
        exit 3
      fi
      for f in commot/STATUS.json stlearn/STATUS.json spacci/STRUCTURAL_SUPPORT_AUDIT.json; do
        if ! test -s "$root/$f"; then
          waiting=$((waiting+1))
        elif grep -q '"FAILED"' "$root/$f"; then
          echo "Failed: $root/$f" >&2
          exit 3
        fi
      done
    done
  done
  if ((waiting==0)); then
    sha256sum -c --quiet EVALUATION_CODE.sha256
    "$p" validate.py "${cases[@]}"
    exit 0
  fi
  if ! kill -0 "$native" 2>/dev/null; then
    tail -30 external_native.log
    exit 6
  fi
  sleep 10
done
exit 5


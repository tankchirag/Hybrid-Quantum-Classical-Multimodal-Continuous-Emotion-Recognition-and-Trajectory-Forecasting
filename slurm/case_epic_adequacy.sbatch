#!/usr/bin/env bash
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --mem=18G
#SBATCH --cpus-per-task=4
set -euo pipefail
umask 077
cd "${1:?worktree}"
worker="${2:?interpreter}"
run="${3:?run directory}"
method="${4:?method}"
config=configs/case_epic_adequacy_v1.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
"$worker" -c 'import json,sys; print(*(" ".join(map(str,row)) for row in json.load(open(sys.argv[1]))["configurations"][sys.argv[2]]), sep="\n")' "$config" "$method" |
while read -r arm seed; do
    "$worker" -Bu -m training.case_epic_adequacy train --prepared "$run/development" --sparse "$run/prepared_f1" \
      --method "$method" --seed "$seed" --arm "$arm" --config "$config" --out "$run/dev_${method}_${arm}_$seed"
done

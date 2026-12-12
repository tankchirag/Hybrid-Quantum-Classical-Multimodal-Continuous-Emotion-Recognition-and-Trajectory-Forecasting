#!/usr/bin/env bash
#SBATCH --job-name=epic-four-method
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --mem=18G
#SBATCH --cpus-per-task=4
set -euo pipefail
umask 077
cd "${1:?worktree}"
python_worker="${2:?worker interpreter}"
run="${3:?persistent run root}"
stage="${4:?train or evaluate}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
expected_source="${CASE_EPIC_EXECUTION_SHA:?pinned execution source}"
printf '%s\n' "$expected_source"
for fold in 0 1 2 3 4; do
    prep="$run/prepared_f$fold"
    read -r -a inner <<< "$("$python_worker" -c 'import json,sys; print(*json.load(open(sys.argv[1])).get("inner_people",[1,7,16,24]))' "$prep/manifest.json")"
    for method in b1 b2 b3 qsal; do
        trained="$run/train_f${fold}_$method"
        output="$run/${stage}_f${fold}_$method"
        extra=()
        if [[ "$stage" == evaluate ]]; then
            extra=(--trained "$trained")
        elif [[ "$stage" != train ]]; then
            exit 2
        fi
        printf '%s fold=%s method=%s\n' "$stage" "$fold" "$method"
        "$python_worker" -Bu -m training.case_epic_official "$stage" --prepared "$prep" \
            --config configs/case_epic_four_method_v1.json --fold "$fold" --method "$method" \
            --inner-people "${inner[@]}" --out "$output" "${extra[@]}"
    done
done

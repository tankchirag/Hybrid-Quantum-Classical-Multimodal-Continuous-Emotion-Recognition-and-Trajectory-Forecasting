#!/usr/bin/env bash
#SBATCH --job-name=case_four_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=1-4%1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/case_four_eval_%A_%a.out
#SBATCH --error=slurm/case_four_eval_%A_%a.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

case "${SLURM_ARRAY_TASK_ID}" in
    1) METHOD=b1 ;;
    2) METHOD=b2 ;;
    3) METHOD=b3 ;;
    4) METHOD=qsal ;;
    *) exit 2 ;;
esac

ROOT="runs/case_four_method_cv"

case "$METHOD" in
    b1)
        RUN="$ROOT/b1/fold_01/20261127_224353_004272"
        ;;
    b2)
        RUN="$ROOT/b2/fold_01/20261128_121138_003033"
        ;;
    b3)
        RUN="$ROOT/b3/fold_01/20261129_155125_017826"
        ;;
    qsal)
        RUN="$ROOT/qsal/fold_01/20261129_161338_193989"
        ;;
esac

MODE="${EVAL_MODE:-smoke}"

case "$MODE" in
    smoke)
        SPLITS=(val)
        MAX_BATCHES=2
        ;;
    full)
        SPLITS=(train val)
        MAX_BATCHES=0
        ;;
    *)
        echo "Invalid EVAL_MODE: $MODE" >&2
        exit 2
        ;;
esac

OUTDIR="$ROOT/generalization"
mkdir -p "$OUTDIR"

OUTPUT="$OUTDIR/${METHOD}_fold01_${MODE}_${SLURM_JOB_ID}.json"

echo "METHOD=$METHOD"
echo "MODE=$MODE"
echo "RUN=$RUN"
echo "OUTPUT=$OUTPUT"

srun python -u \
    tools/diagnostics/evaluate_case_four_method_generalization.py \
    --method "$METHOD" \
    --run "$RUN" \
    --splits "${SPLITS[@]}" \
    --batch-size 8 \
    --max-batches "$MAX_BATCHES" \
    --device cuda \
    --output "$OUTPUT"

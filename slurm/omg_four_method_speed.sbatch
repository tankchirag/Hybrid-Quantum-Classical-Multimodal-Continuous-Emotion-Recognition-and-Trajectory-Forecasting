#!/usr/bin/env bash
#SBATCH --job-name=omg-speed
#SBATCH --partition=gpu
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/omg_speed_%A_%a.out
#SBATCH --error=logs/omg_speed_%A_%a.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/thesis-omg-phase2
DATA=/hpc/faststorage/chandrayan/thesis_omg_phase2/datasets
PYTHON=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/.venv/bin/python

METHODS=(b1 b2 b3 qsal)
METHOD="${METHODS[$SLURM_ARRAY_TASK_ID]}"

cd "$REPO"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

echo "=== OMG TRAINING SPEED BENCHMARK ==="
echo "Method: $METHOD"
echo "SLURM job: $SLURM_JOB_ID"
date -Is
echo "Git commit: ${OMG_GIT_COMMIT:-unavailable}"
nvidia-smi --query-gpu=name,memory.total --format=csv

srun "$PYTHON" -u -m tools.benchmark.benchmark_omg_training \
  --model "$METHOD" \
  --config "configs/omg_${METHOD}_full_dev.yaml" \
  --window-dir "$DATA/omg_native_va_windows_full_dev_candidate_v2" \
  --output "reports/benchmarks/omg_${METHOD}_speed.json" \
  --batch-size 8 \
  --warmup 1 \
  --repeats 5 \
  --val-repeats 3 \
  --project-epochs 20

echo "=== BENCHMARK COMPLETED ==="
date -Is

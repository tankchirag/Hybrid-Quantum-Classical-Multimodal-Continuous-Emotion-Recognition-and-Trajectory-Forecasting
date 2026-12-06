#!/usr/bin/env bash
#SBATCH --job-name=case_v2_b2_f1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/case_v2_b2_f1_%j.out
#SBATCH --error=slurm/case_v2_b2_f1_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
PYTHON=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/.venv/bin/python

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== CASE-V2 B2 FOLD 1 — FULL DATA PILOT ==="
date -Is
hostname
git rev-parse HEAD
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0))'

srun "$PYTHON" -u -m training.train_case_v2_b2_fold1 \
    --train \
    --root "$DATA" \
    --output-dir runs/case_v2 \
    --device cuda \
    --epochs 1 \
    --batch-size 4 \
    --lr 0.0001 \
    --weight-decay 0.0001 \
    --clip 0.5 \
    --seed 42

echo "=== CASE-V2 FULL DATA PILOT COMPLETED ==="
date -Is

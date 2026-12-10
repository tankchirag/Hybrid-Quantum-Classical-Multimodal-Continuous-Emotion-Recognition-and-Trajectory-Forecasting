#!/usr/bin/env bash
#SBATCH --job-name=b2_decoder2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=b2_decoder2_%j.out
#SBATCH --error=b2_decoder2_%j.err

set -Eeuo pipefail

cd "$HOME/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting"
source .venv/bin/activate

export PYTHONPATH="$PWD"
export PYTHONUNBUFFERED=1

srun python -u -m training.train_case_b2_decoder2 \
    --epochs 3 \
    --train-batches 0 \
    --val-batches 0 \
    --batch-size 8 \
    --lr 0.0001 \
    --clip 0.5 \
    --run-base runs/case_b2_decoder2_ablation

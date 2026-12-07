#!/usr/bin/env bash
#SBATCH --job-name=thesis-final-assembly
#SBATCH --partition=cpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
umask 077
cd "${1:?repository}"
python="${2:?environment}"
root="${3:?private experiment}"
out="$root/assembled"
mkdir -- "$out"
test -f "$root/omg_compute/complete.json"
test -f "$root/case/complete.json"
ln -s -- "$root/omg_summary" "$out/omg"
ln -s -- "$root/case_summary" "$out/case"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
"$python" -B -m tools.diagnostics.render_final_multiseed --results "$out" \
    --out "$out/Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md"

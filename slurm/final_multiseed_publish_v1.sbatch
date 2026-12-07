#!/usr/bin/env bash
#SBATCH --job-name=thesis-final-metrics
#SBATCH --partition=cpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
umask 077
cd "${1:?repo}"
python="${2:?python}"
private="${3:?private run}"
result="${4:?private aggregation destination}"
job="${5:?training job}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
"$python" -B -m tools.diagnostics.final_multiseed_results --private "$private" --out "$result"
export MPLCONFIGDIR="$result/.matplotlib"
"$python" -B -m tools.diagnostics.plot_final_multiseed "$result"
if ! sacct -j "$job" -P -o JobID,State,Elapsed,AllocTRES,TotalCPU,MaxRSS,ConsumedEnergy,TRESUsageInMax > "$result/resources.psv"; then
    printf "%s\n" "Scheduler accounting must be collected from the submission host." >&2
fi

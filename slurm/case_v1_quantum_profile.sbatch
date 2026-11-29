cat > slurm/case_v1_quantum_profile.sbatch <<'EOF'
#!/usr/bin/env bash
#
# CASE-V1 B3/QSAL bounded quantum runtime profile.
#
# Purpose:
#   Measure full temporal-length (T=120) quantum execution
#   without training, modifying datasets or accessing test subjects.
#
# Usage:
#   sbatch --export=ALL,METHOD=b3  slurm/case_v1_quantum_profile.sbatch
#   sbatch --export=ALL,METHOD=qsal slurm/case_v1_quantum_profile.sbatch
#
#SBATCH --job-name=case_qprofile
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=slurm/case_qprofile_%j.out
#SBATCH --error=slurm/case_qprofile_%j.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:?Missing SLURM submission directory}"
source .venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

METHOD="${METHOD:?Set METHOD=b3 or METHOD=qsal}"

case "$METHOD" in
    b3|qsal) ;;
    *) echo "ERROR: Invalid method: $METHOD" >&2; exit 2 ;;
esac

CONFIG="configs/case_${METHOD}.yaml"
OUTDIR="runs/case_four_method_cv/runtime_profile/${METHOD}"
OUTPUT="${OUTDIR}/profile_${SLURM_JOB_ID}.json"

mkdir -p "$OUTDIR"

echo "=== CASE-V1 QUANTUM PROFILE ==="
echo "Method: $METHOD"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Git commit: $(git rev-parse HEAD)"
echo "Configuration: $CONFIG"
echo "Temporal length: 120"
echo "Start UTC: $(date -u --iso-8601=seconds)"

nvidia-smi || true

# Bounded exploratory profile.
# Synthetic input, full temporal length, one measured run.
srun python -u -m tools.runtime_profiling.cli profile \
    --model "$METHOD" \
    --config "$CONFIG" \
    --temporal-length 120 \
    --warmup-runs 1 \
    --measurement-runs 1 \
    --output "$OUTPUT"

echo "=== PROFILE COMPLETE ==="
echo "Output: $OUTPUT"
echo "End UTC: $(date -u --iso-8601=seconds)"
EOF

chmod +x slurm/case_v1_quantum_profile.sbatch

bash -n slurm/case_v1_quantum_profile.sbatch
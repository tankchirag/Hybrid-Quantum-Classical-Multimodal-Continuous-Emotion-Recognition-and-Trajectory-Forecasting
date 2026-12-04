#!/bin/bash
#SBATCH --job-name=omg-native-va
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/omg_native_va_%j.out
#SBATCH --error=logs/omg_native_va_%j.err

set -euo pipefail

cd /hpc/home/chandrayan/projects/thesis-omg-phase2

source /hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/.venv/bin/activate

DATA=/hpc/faststorage/chandrayan/thesis_omg_phase2/datasets

python -m tools.preprocessing.build_omg_native_va_windows \
    --cache-manifest "$DATA/omg_feature_cache_full_dev_v1/pilot_cache_manifest.csv" \
    --source-split-candidate "$DATA/manifests/omg/candidate_v1/source_split_candidate.csv" \
    --enriched-csv "$DATA/metadata/omg_canonical_metadata_with_transcripts.csv" \
    --eligibility-csv "$DATA/metadata/omg_utterance_media_eligibility.csv" \
    --output-dir "$DATA/omg_native_va_windows_full_dev_candidate_v1" \
    --T 10 \
    --H 10 \
    --hz 2.0 \
    --stride 1 \
    --threshold 5

echo "OMG native-VA window generation completed."

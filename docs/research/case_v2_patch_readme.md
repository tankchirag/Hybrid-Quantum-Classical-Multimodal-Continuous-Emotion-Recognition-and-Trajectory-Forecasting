# CASE-V2 — guarded organization and data integrity patch

This patch **does not** regenerate physiology, retrain models, rewrite shared
CASE code, or touch subjects 26–30. It assumes the existing `case_v2_build.py`
completed participant 1–25 waveform export successfully and checks the outputs.

## Files added

- `tools/migrations/organize_case_v2.py`: guarded relocation of three previously created root scripts, using exact SHA-256 identity checks
- `tools/case_v2/inspect.py`: read-only V2 artifact audit
- `tools/case_v2/manifests.py`: indexed B2 Fold-1 train/validation manifests, retaining V1 targets
- `tests/test_case_v2_artifact_contract.py`: three synthetic tests (no raw data)

## Installation and verification (Windows PowerShell, CASE-V2 repo root)

```powershell
$zip = "$env:USERPROFILE\Downloads\case_v2_guarded_organization_patch.zip"
Expand-Archive -LiteralPath $zip -DestinationPath . -Force
python -m unittest discover -s tests -p test_case_v2_artifact_contract.py -v
python -m tools.migrations.organize_case_v2 --check-only
python -m tools.case_v2.inspect --check --fast
python -m tools.case_v2.manifests --check-only
```

All commands above are read-only (except extraction of the new patch files).

After verifying all checks pass:

```powershell
python -m tools.migrations.organize_case_v2
python -m tools.case_v2.manifests --write
```

The migration moves and updates repository-relative imports for the exporter
and archives earlier one-off pilot scripts. It does not duplicate their logic.
Data stays in `D:\Datasets\CASE\processed_v2` and is not included in Git.

## IMPORTANT: scope of what has been tested

The synthetic unit tests verify manifest indexing and artifact structural checks.
They do **not** certify your live data unless the Windows audit succeeds.
The existing exporter independently compared reconstructed V1 arrays and targets;
`inspect.py` verifies reports and array layout but does not re-run calibration.

The CSV manifests use **Windows absolute paths** and are intended as local
verification artifacts; they require path translation for HPC. A trainer/data
adapter is **not included** yet. Do not feed these CSVs to an unchanged V1
training runner and assume it knows how to load waveform sequences.

`CaseTrainingAdapter` currently consumes a full temporal window and slices
`X[:, 0:1]` etc. A future V2 storage backend must present per-modality
`(T,500)` tensors and load `label_history[v1_window_start]`,
`y[v1_window_start]` from the matched V1 source. B2 encoder changes come
later, after audit/manifest validation.

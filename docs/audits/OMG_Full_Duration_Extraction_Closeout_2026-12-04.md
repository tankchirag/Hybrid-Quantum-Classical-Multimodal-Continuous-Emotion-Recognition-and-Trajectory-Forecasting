# OMG Full-Duration Development Feature Cache — Closeout Checklist

**Recorded:** 2026-12-04  
**Artifact location:** `datasets/omg_feature_cache_full_dev_v1/`  
**Status:** Process no longer observed; **84 NPZ + manifest + JSON reported; NOT YET CERTIFIED**.

## Observed evidence

| Observation | Result |
|---|---|
| `max_steps_per_sequence` in `--plan-only` | `null` |
| Source selection | Candidate source-disjoint development train and internal-validation; local test intended excluded |
| `.npz` files | 84 |
| `.csv` files | 1 |
| `.json` files | 1 |
| `pilot_cache_manifest.csv` exists | True |
| Matching `build_omg_feature_cache` Windows Python process | None listed |
| Script exit code | Not recorded |
| Manifest row count / hash verification | Pending |
| Extracted sequence duration and actual masks | Pending |
| Wav2Vec2 pretrained weight restoration | Pending verification |

## Non-destructive read-only verification (run from repository root)

```powershell
$cache = 'datasets/omg_feature_cache_full_dev_v1'
$manifest = Join-Path $cache 'pilot_cache_manifest.csv'
$rows = Import-Csv $manifest
Write-Host "Manifest rows: $($rows.Count)"
Write-Host "NPZ files: $((Get-ChildItem $cache -Recurse -File -Filter '*.npz').Count)"
$rows | Group-Object partition | Select-Object Name,Count
$rows | Select-Object -First 2 | Format-List *
```

For checks of `cache_path`, sha256, source membership and per-modality arrays, use existing manifest schema and actual CSV columns rather than guessing path conventions. Record verification output and an explicit success/failure conclusion here when available.

## Handling warnings

- H.264 `mmco` warnings are not sufficient to diagnose a fatal processing error; check resulting validity masks and actual feature coverage.
- Wav2Vec2 `newly initialized` positional convolution parametrization warnings could compromise pretrained feature correctness if restoration did not happen. Validate restoration specifically against the run; do not discard this warning as harmless without evidence.
- Manifest presence confirms finalization activity, but a crash after manifest creation remains possible; seek original process exit status/log if available.

## Next artifact, after closeout

Create a separate `configs/experiments/omg_native_va_full_dev.yaml` pointing to the verified full cache manifest. Preserve `T=10, H=10, K_input=0, stride=1` as **provisional** and generate a new full-dev window directory via the existing window builder. Record train/validation eligible-window counts and contributing source groups; never use local test for tuning.

## Do not commit generated data

This audit is a source-controlled *report*. Cache NPZ, manifests containing local environment paths, raw media, generated features and weights remain local unless deliberately published through a separate approved data-artifact process.

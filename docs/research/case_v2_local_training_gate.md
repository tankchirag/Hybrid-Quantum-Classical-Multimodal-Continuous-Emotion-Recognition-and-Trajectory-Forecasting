# CASE-V2: bounded local B2 training gate

Purpose: validate **actual parameter updates and a separate validation forward pass** before HPC access. This is not a full epoch, held-out-participant result, or replacement for the verified CV runner.

## Install

Extract ZIP from CASE-V2 repository root after verifying the destination paths do not already exist. No existing files are replaced.

## Run (Windows PowerShell)

Use the **original thesis environment** with PyTorch if the CASE-V2 environment contains only preprocessing packages:

```powershell
$oldPython = 'D:\Study\master\THI AIAS\sem5\Thesis\Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting\.venv\Scripts\python.exe'
& $oldPython -m unittest discover -s tests -p test_case_v2_local_training_gate.py -v
& $oldPython -m tools.case_v2.local_training_gate --root 'D:\Datasets\CASE' --device cpu --train-steps 2 --val-steps 1 --batch-size 1
```

Optional CUDA is available only if supported by your installed PyTorch and laptop. Use `--device cuda` after verifying `torch.cuda.is_available()`.

## Guarantees and non-guarantees

This gate uses the existing CASE-V2 `CaseV2IndexedDataset`, `CaseV2B2`, no-history B2 configuration, AdamW factory, MSE multi-task loss and existing V1 supervision. It checks correct shapes and one or more **real weight updates**, then runs distinct Fold-1 validation samples without updating weights. No checkpoints are saved and no input data are modified. It does not evaluate participant-level generalization, calculate metrics over the full validation fold, or show whether forecasting is no longer flat.

The training and validation batches are deterministic *prefixes* used only as diagnostics. Any loss numbers are not suitable for thesis comparisons. Full HPC training should use a separate dedicated Fold-1 runner with complete validation and matched V1 eligible windows.

# CASE-V2 indexed loader + waveform-frame encoder preflight

This **additive patch** never modifies CASE-V1 classes, data, manifests, models, or training runner. It uses the previously generated Fold-1 manifests and original V1 NPZ labels. No waveform arrays or raw DAQ are included.

## Install in CASE-V2 worktree only

First ensure your repository has no conflicting destination files (the ZIP contains four new Python files, a test, and this README). Extract the ZIP to the repository root. Existing destination files should **not** be overwritten; inspect with `Test-Path` first.

For your new `.venv`, install CPU PyTorch only if needed for these local tests, or use a compatible existing Python environment. Do **not** inadvertently install CUDA builds or overwrite your OMG environment. For example, if you choose the new `.venv`: `python -m pip install torch` (may download a large package). Alternatively run tests later on HPC with the existing PyTorch stack.

Run:

```powershell
python -m unittest discover -s tests -p test_case_v2_loader_encoder.py -v
python -m tools.case_v2.preflight --root D:\Datasets\CASE --batch-size 2
git status --short
```

Expected data counts: 28,400 training windows, 7,100 validation windows. Model input per modality: `(B,120,500)`; waveform encoder output: `(B,120,128)`.

Important: `CaseV2IndexedDataset` uses Windows-manifest filenames but *relocates* paths to `case_root`. It works on HPC once processed V1 target NPZ and V2 waveform NPZ/CSV are copied under the same root. Existing original V1 training runner is **not wired to this new dataset/encoder yet**; integration must be guarded against the live model registry and runner source.

No test subjects 26–30 are read. The V1 sample at window 0 is intentionally ineligible to preserve causal frame alignment. The baseline uses V1 retrospective normalization and ground-truth VA history only as **targets**, not as model input.

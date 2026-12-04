# CASE-V2 portable HPC data handover

## Scope
Prepare 200 development-only waveform sequences, 200 verification reports, 2 Fold 1 manifests and the Fold 1 contract. Does not recreate waveforms or copy V1 supervision, which must already exist on HPC.

## Windows (from CASE-V2 Git worktree)

```powershell
python -m unittest discover -s tests -p test_case_v2_transfer_manifest.py -v
python -m tools.case_v2.prepare_transfer --root 'D:\Datasets\CASE' --check-only
python -m tools.case_v2.prepare_transfer --root 'D:\Datasets\CASE' --write --output 'D:\Datasets\CASE_V2_HPC_data.zip'
Get-FileHash 'D:\Datasets\CASE_V2_HPC_data.zip' -Algorithm SHA256
```

Share the hash with your HPC transfer log. Never commit the archive to Git.

## HPC prerequisites, after connection

1. Fetch/checkout commit `8f986eb` on a **separate** worktree, preserving the dirty research checkout.
2. Transfer `CASE_V2_HPC_data.zip` to an HPC data directory via an authorized transfer route. Verify its SHA-256, then extract in a new directory (avoid overwriting existing files).
3. V2 indexed loader needs a `case_root` containing BOTH `processed_v2/sequences/` and `processed/samples/` of V1. It resolves names independently of original Windows CSV paths. If V1 is under `datasets/case_processed/samples/`, create a *new standalone case_root* under your data area and symlink `case_root/processed` to the existing V1 data, `case_root/processed_v2` to the extracted V2 data. Do **not** rewrite or overwrite V1 files.
4. Check `python -m training.train_case_v2_b2_fold1 --root /path/to/case_root` and then `--smoke` with the appropriate GPU environment. Do **not** start `--train` until scheduler, path, runtime, capacity, and matched V1 comparison are checked.
5. The V1/V2 scientific comparison must use identical eligible start indices 1..N-1 per subject/video. Old V1 Fold 1 scores over 28,560/7,140 windows are *not directly paired* with V2's 28,400/7,100.

## Caution
The archive is made with ZIP_STORED to avoid long redundant compression of `.npz` files and contains SHA-256 records per file. The code only validates metadata, not waveform contents; run the existing deep CASE-V2 audit after extraction as resources permit. The attached `transfer_manifest.json` documents included files, not a model benchmark.

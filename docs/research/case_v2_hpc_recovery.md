# CASE-V2 rescue procedure for stalled packaging

The original transfer process was observed with a 0-byte `CASE_V2_HPC_data.zip.partial`, while the completed `.zip` was absent. **Do not run two packagers concurrently.**

## 1. Check for the old writer (read-only)

```powershell
Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match 'python' -and $_.CommandLine -match 'prepare_transfer'
} | Select-Object ProcessId, Name, CommandLine
Get-Item 'D:\Datasets\CASE_V2_HPC_data.zip*' -ErrorAction SilentlyContinue |
    Select-Object Name, Length, LastWriteTime
```

Stop the confirmed old transfer writer with Ctrl+C in its **original** terminal and wait for it to exit. If it cannot be interrupted, identify its precise PID and stop only that PID intentionally, not all Python processes. Confirm there is no writer left. Never delete an actively written file.

## 2. Remove *only* the old incomplete ZIP

```powershell
$partial = 'D:\Datasets\CASE_V2_HPC_data.zip.partial'
if (Test-Path 'D:\Datasets\CASE_V2_HPC_data.zip') { throw 'Final archive already exists; verify it, do not overwrite' }
# Only after all old writer processes have exited:
if (Test-Path $partial) { Remove-Item -LiteralPath $partial }
```

## 3. Test that the first source NPZ is accessible

```powershell
$source = 'D:\Datasets\CASE\processed_v2\sequences\sub_01_vid_01.npz'
Get-Item $source | Select-Object Name, Length, LastWriteTime
$oldTime = Get-Date
$stream = [System.IO.File]::OpenRead($source)
try { $buf = New-Object byte[] (1024*1024); $n = $stream.Read($buf,0,$buf.Length); "Read $n bytes in $((Get-Date)-$oldTime)" } finally { $stream.Dispose() }
```

If the read hangs or errors, stop and investigate the disk, filesystem/antivirus/lock before packaging; do not make competing archive attempts.

## 4. Run guarded streaming packager

```powershell
python -m unittest discover -s tests -p test_case_v2_transfer_rescue.py -v
python -u -m tools.case_v2.prepare_transfer_rescue --root 'D:\Datasets\CASE' --write --output 'D:\Datasets\CASE_V2_HPC_data.zip'
python -u -m tools.case_v2.prepare_transfer_rescue --verify --output 'D:\Datasets\CASE_V2_HPC_data.zip'
Get-FileHash 'D:\Datasets\CASE_V2_HPC_data.zip' -Algorithm SHA256
```

`--verify` requires precisely 404 ZIP members: 200 NPZ sequences, 200 reports, 3 manifests and one transfer manifest, validates CRC and all source-byte SHA-256 digests embedded in the archive. This may read the entire archive twice. V1 `processed/samples` targets are **not included** and must exist at the HPC data root.

If packaging still hangs at a `START_FILE` marker, stop and report that specific filename and process status; a packaging code change cannot solve an unreadable source file.

## 5. Git and HPC

Commit the new source/docs/tests after they pass. Check `git remote -v` and `git status --short` before pushing; then `git push -u <verified-remote> research/case-v2-waveforms`. A local commit is not a push. Never push raw physiological recordings, ZIP archives, keys or checkpoints.

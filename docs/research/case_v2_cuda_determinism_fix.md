# CASE-V2 B2 Fold-1: guarded CUDA determinism workaround

**Problem:** In PyTorch 2.1.0+cu121, CUDA backward for `adaptive_avg_pool2d` may lack a deterministic implementation. The existing seed helper enables `torch.use_deterministic_algorithms(True)`, causing the full B2 smoke to abort during backward.

**Minimal change:** The Fold-1 runner still calls the original `set_seed(...)`. When using CUDA, it then calls `torch.use_deterministic_algorithms(True, warn_only=True)` to warn instead of raising for operations without deterministic implementations. CPU behavior stays unchanged. The run configuration/protocol records `runtime.cuda_determinism_policy`. No model layers, data, losses, optimizer logic, random seed, or fold definitions change.

**Scientific caveat:** Warn-only mode does *not* guarantee strict bitwise reproducibility. The CUDA warning is expected; keep it in the experiment logs. For strong reproducibility, run repeated seeded experiments and report variability. Compare both V1 and V2 under a documented and preferably matched determinism policy.

**Guardrails:** The migration validates the SHA-256 of exactly the previously distributed `training/train_case_v2_b2_fold1.py` file. `--check-only` does not write anything; `--apply` creates `training/train_case_v2_b2_fold1.py.bak` before editing. The backup must remain local and should not be committed.

Test commands (Windows PowerShell from CASE-V2 worktree):

```powershell
python -m unittest discover -s tests -p test_case_v2_cuda_determinism_migration.py -v
python -m tools.migrations.allow_case_v2_cuda_pooling_warning --check-only
python -m tools.migrations.allow_case_v2_cuda_pooling_warning --apply
& $oldPython -m training.train_case_v2_b2_fold1 --root 'D:\Datasets\CASE' --smoke --device cuda --batch-size 2
```

If the source hash check fails, do **not** force the patch. Inspect source differences first.

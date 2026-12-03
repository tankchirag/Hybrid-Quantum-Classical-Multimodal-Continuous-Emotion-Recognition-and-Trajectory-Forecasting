# CASE-V2 B2 integration interface review

This patch **does not** change the existing model, training runner, CASE data, or model weights. It adds a read-only source collector for creating an integration patch based on the actual local working tree rather than old project-dump documentation.

Run from the CASE-V2 Git worktree root:

```powershell
python -m unittest discover -s tests -p test_case_v2_source_collector.py -v
python -m tools.case_v2.collect_b2_sources
```

The archive is created outside Git at `D:\Datasets\CASE_V2_B2_integration_source_review.zip`.

Inspect the archive's `review/inventory.json` and source files before uploading. It includes a subset of source code and config files from models/training/datasets/tools, plus Git branch/status metadata. It skips common secrets, recordings, model weights, and experiment output directories. It does NOT run the training model.

Next step after interface review: build and locally test a guarded B2 registration / batch integration patch while preserving the original V1 training runner.

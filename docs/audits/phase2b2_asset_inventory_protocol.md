# OMG-Emotion Phase 2B-2: Asset inventory protocol

**State:** Read-only inventory, before media recovery or decoding.

## Purpose

Establish which train, validation, and test metadata/transcript tables are physically present, record their schema and row counts, and distinguish nested annotation `.txt` files and `.mp4`-named *directories* from actual media files.

## Run

From the repository root:

```powershell
python -m unittest discover -s tests -p 'test_omg_asset_inventory.py' -v
python -m tools.audit.inspect_omg_assets `
  --dataset-root 'D:\Datasets\OMG' `
  --output 'reports/omg_asset_inventory.json'
```

## Provenance and constraints

The JSON records CSV/TSV header names, row counts, row-width inconsistencies, file sizes, and SHA256 input checksums. It records extension counts without reading transcript or detailed annotation content. It performs **no downloads, transcoding, media decoding, label interpolation, train/validation/test merging, or source-independent partition changes**.

Test files must not be interpreted as approved benchmark labels until their columns and the official protocol have been reviewed. Original OMG partitions must remain independently identified. Before audio/video encoding, obtain recoverable source video lawfully and validate mapping, timestamps, stream decodability, and license/terms. PCHIP VA reconstruction at 2 Hz can be built as a separate annotation-only pipeline with raw-anchor provenance and documented boundary handling.

The generated `reports/omg_asset_inventory.json` is a local discovery output. Check file provenance and repository ignore rules before committing.

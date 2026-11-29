"""CLI for read-only OMG asset discovery.

Run from the repository root:
    python -m tools.audit.inspect_omg_assets --dataset-root 'D:\\Datasets\\OMG'
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets.preprocessing.omg.asset_inventory import scan_assets, write_inventory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path,
                        default=Path('reports/omg_asset_inventory.json'))
    args = parser.parse_args()
    report = scan_assets(args.dataset_root)
    write_inventory(args.output, report)
    print(json.dumps({
        'output': str(args.output),
        'file_count': report['file_count'],
        'media_file_count': report['media_file_count'],
        'extensions': report['extensions'],
        'tables': {name: {'exists': t['exists'], 'rows': t.get('rows'),
                          'columns': t.get('columns'),
                          'row_width_mismatches': t.get('row_width_mismatches')}
                   for name, t in report['tables'].items()},
    }, indent=2))


if __name__ == '__main__':
    main()

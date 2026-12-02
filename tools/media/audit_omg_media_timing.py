"""Read-only Phase 2B-7 OMG A/V timing checks with the central dataset YAML."""
import argparse
import json
import math
from pathlib import Path

import yaml

from datasets.preprocessing.omg.media_temporal_integrity import audit_media_timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/datasets/omg.yaml'))
    parser.add_argument('--eligibility-csv', type=Path,
                        default=Path('reports/omg_utterance_media_eligibility.csv'))
    parser.add_argument('--reports-dir', type=Path, default=Path('reports'))
    parser.add_argument('--ffprobe', default='ffprobe')
    parser.add_argument('--ffmpeg', default='ffmpeg')
    args = parser.parse_args()
    with args.config.open(encoding='utf-8') as f:
        config = yaml.safe_load(f)
    section = config.get('media', {}).get('temporal_integrity', {})
    threshold = section.get('max_clock_offset_seconds', 0.5)
    count = section.get('samples_per_source', 3)
    seconds = section.get('decode_seconds', 0.5)
    result = audit_media_timing(args.eligibility_csv, args.reports_dir,
                                max_clock_offset_seconds=threshold,
                                samples_per_source=count, decode_seconds=seconds,
                                ffprobe=args.ffprobe, ffmpeg=args.ffmpeg)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

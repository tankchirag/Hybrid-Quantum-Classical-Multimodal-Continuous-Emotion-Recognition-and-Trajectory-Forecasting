"""Read-only full OMG cache integrity and source-disjoint audit.

Does not import pretrained models or mutate any data. Designed to fail closed on
unknown manifest/split schemas and unsafe paths. Prints JSON to stdout.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DIMENSIONS = {'video': 512, 'audio': 768, 'text': 384}
PARTITION_FIELDS = ('experimental_partition', 'assigned_partition', 'partition', 'split', 'split_name', 'source_split', 'candidate_partition')
SOURCE_FIELDS = ('source_id', 'source', 'youtube_id')
SPLIT_MAP = {'train': 'train', 'training': 'train', 'validation': 'validation', 'val': 'validation',
             'internal_validation': 'validation', 'internal_val': 'validation',
             'test': 'test', 'local_test': 'test', 'holdout': 'test', 'local_holdout': 'test',
             'excluded': 'excluded'}


def read_csv(path):
    with path.open('r', newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f'No CSV columns in {path}')
        rows = list(reader)
    return reader.fieldnames, rows


def field(columns, names):
    present = [name for name in names if name in columns]
    if len(present) != 1:
        raise ValueError(f'Ambiguous/unrecognized field {names}. Actual columns: {columns}')
    return present[0]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_cached_path(root, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not relative.strip():
        raise ValueError(f'Unsafe cache path: {relative}')
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()) or resolved.suffix.lower() != '.npz':
        raise ValueError(f'Invalid cache path: {relative}')
    return resolved


def split_assignments(path):
    columns, rows = read_csv(path)
    source_key = field(columns, SOURCE_FIELDS)
    part_key = field(columns, PARTITION_FIELDS)
    assignments = defaultdict(set)
    for row in rows:
        source = row[source_key].strip()
        raw = row[part_key].strip().lower().replace('-', '_').replace(' ', '_')
        if not source or raw not in SPLIT_MAP:
            raise ValueError(f'Unknown source/split candidate row: {row}')
        assignments[source].add(SPLIT_MAP[raw])
    conflicts = {key: sorted(v) for key, v in assignments.items() if len(v) > 1}
    if conflicts:
        raise ValueError(f'Candidate assigns sources to multiple splits: {list(conflicts.items())[:5]}')
    return {key: next(iter(value)) for key,value in assignments.items()}, {'source_field':source_key, 'partition_field':part_key}


def audit(root, candidate, *, max_reported_errors=15):
    root = Path(root)
    fields, rows = read_csv(root / 'pilot_cache_manifest.csv')
    required = {'partition', 'source_id', 'sequence_id', 'cache_path', 'cache_sha256',
                'time_start', 'time_end', 'time_steps', 'feature_dims_json', 'status'}
    if not required.issubset(fields):
        raise ValueError(f'Manifest missing {sorted(required-set(fields))}')
    assignments, candidate_schema = split_assignments(Path(candidate))
    problems = []
    observed_paths = set()
    identities = set()
    partition_sources = defaultdict(set)
    counts = Counter()
    total_steps = Counter()
    mask_keys = Counter()
    tensor_keys = Counter()
    mask_validity_counts = Counter()
    mask_total_counts = Counter()
    example_shapes = {}
    def issue(message):
        problems.append(str(message))

    for rownum, row in enumerate(rows, start=2):
        identity = (row['partition'], row['source_id'], row['sequence_id'])
        if identity in identities:
            issue(f'row {rownum}: duplicated identity {identity}')
        identities.add(identity)
        partition = row['partition'].strip().lower()
        source = row['source_id'].strip()
        if partition not in ('train', 'validation'):
            issue(f'row {rownum}: unexpected development partition {partition}')
        assigned = assignments.get(source)
        if assigned is None or assigned != partition:
            issue(f'row {rownum}: source {source} has candidate assignment {assigned!r}, manifest {partition!r}')
        partition_sources[partition].add(source)
        counts[partition] += 1
        try:
            path = safe_cached_path(root, row['cache_path'])
            if path in observed_paths:
                issue(f'row {rownum}: duplicate cache path {path.name}')
            observed_paths.add(path)
            if not path.is_file():
                issue(f'row {rownum}: cache missing {path}')
                continue
            actual_hash = sha256(path)
            if actual_hash.lower() != row['cache_sha256'].strip().lower():
                issue(f'row {rownum}: SHA256 mismatch {path.name}')
                continue
            dims = json.loads(row['feature_dims_json'])
            if dims != DIMENSIONS:
                issue(f'row {rownum}: feature dimensions {dims} != {DIMENSIONS}')
            n = int(row['time_steps'])
            start = float(row['time_start']); end = float(row['time_end'])
            if n < 1 or not np.isfinite([start,end]).all() or end < start:
                issue(f'row {rownum}: invalid time metadata')
            total_steps[partition] += n
            with np.load(path, allow_pickle=False) as data:
                # Validate *each file*, not just the union of keys across all files.
                present = set(data.files)
                for modality, dimension in DIMENSIONS.items():
                    feature_key = (f'{modality}_features' if f'{modality}_features' in present
                                   else modality if modality in present else None)
                    mask_key = f'{modality}_mask'
                    if feature_key is None:
                        issue(f'row {rownum}: missing {modality} feature array')
                    else:
                        feature = data[feature_key]
                        if feature.shape != (n, dimension) or feature.dtype.kind not in 'fc':
                            issue(f'row {rownum}: {feature_key} invalid shape/dtype {feature.shape}/{feature.dtype}')
                    if mask_key not in present:
                        issue(f'row {rownum}: missing {mask_key}')
                    else:
                        mask = data[mask_key]
                        if mask.shape != (n,) or mask.dtype.kind not in 'bui':
                            issue(f'row {rownum}: {mask_key} invalid shape/dtype {mask.shape}/{mask.dtype}')
                time_keys = present.intersection({'times','time','timestamps','time_seconds','time_grid','time_grid_seconds'})
                if len(time_keys) != 1:
                    issue(f'row {rownum}: expected exactly one recognized time vector, found {sorted(time_keys)}')
                else:
                    time_values = data[next(iter(time_keys))]
                    if time_values.shape == (n,) and np.isfinite(time_values).all():
                        if not np.isclose(time_values[0],start,atol=1e-4) or not np.isclose(time_values[-1],end,atol=1e-4):
                            issue(f'row {rownum}: time vector endpoints disagree with manifest')
                for key in data.files:
                    array = data[key]
                    tensor_keys[key] += 1
                    example_shapes.setdefault(key, {'shape':list(array.shape),'dtype':str(array.dtype)})
                    if array.dtype.kind in 'fc' and not np.isfinite(array).all():
                        issue(f'row {rownum}: nonfinite {key}')
                    if key in DIMENSIONS:
                        if array.shape != (n,DIMENSIONS[key]):
                            issue(f'row {rownum}: {key} shape {array.shape} != {(n,DIMENSIONS[key])}')
                    key_lower = key.lower()
                    if 'mask' in key_lower or 'valid' in key_lower:
                        mask_keys[key] += 1
                        if array.ndim == 1 and len(array) == n and array.dtype.kind in 'bui':
                            mask_validity_counts[key] += int(np.count_nonzero(array))
                            mask_total_counts[key] += n
                    if key_lower in ('time','timestamps','time_seconds','times','time_grid','time_grid_seconds') and array.ndim == 1:
                        if len(array) != n or not np.isfinite(array).all() or np.any(np.diff(array) <= 0):
                            issue(f'row {rownum}: nonmonotone/invalid {key}')
        except Exception as exc:
            issue(f'row {rownum}: {type(exc).__name__}: {exc}')
    overlap = partition_sources['train'] & partition_sources['validation']
    if overlap:
        issue(f'Source leakage train-vs-val: {sorted(overlap)}')
    on_disk = {p.resolve() for p in root.rglob('*.npz')}
    extra = on_disk - observed_paths
    if extra:
        issue(f'{len(extra)} NPZ files not referenced by manifest, example {next(iter(extra)).name}')
    missing = observed_paths - on_disk
    if missing:
        issue(f'{len(missing)} referenced NPZ files not found')
    # Refuse to certify unrecognized payload structure: all modalities and masks must be observed.
    if not all(tensor_keys.get(f'{m}_features',0) + tensor_keys.get(m,0) == len(rows) for m in DIMENSIONS):
        issue('Incomplete feature keys across manifest rows')
    if not all(mask_keys.get(f'{m}_mask',0) == len(rows) for m in DIMENSIONS):
        issue('Incomplete modality masks across manifest rows')
    return {
        'result':'PASS' if not problems else 'FAIL_OR_SCHEMA_REVIEW_REQUIRED',
        'manifest_rows':len(rows), 'npz_on_disk':len(on_disk),
        'rows_per_partition':dict(counts), 'unique_sources_per_partition':{k:len(v) for k,v in partition_sources.items()},
        'unique_sources_total':len(set().union(*partition_sources.values())),
        'source_overlap_count':len(overlap), 'total_steps_per_partition':dict(total_steps),
        'candidate_schema':candidate_schema, 'tensor_key_counts':dict(tensor_keys),
        'array_examples':example_shapes,
        'mask_counts':dict(mask_keys),
        'mask_valid_fraction':{k:mask_validity_counts[k]/mask_total_counts[k] for k in mask_total_counts},
        'sha256_verified_files':len(observed_paths) - sum('SHA256 mismatch' in x for x in problems),
        'problem_count':len(problems), 'problems':problems[:max_reported_errors],
        'note':'Read-only, no training or output artifacts. PASS does not verify pretrained checkpoint parameter restoration.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path('datasets/omg_feature_cache_full_dev_v1'))
    parser.add_argument('--source-split-candidate',type=Path,default=Path('datasets/manifests/omg/candidate_v1/source_split_candidate.csv'))
    args=parser.parse_args()
    output=audit(args.cache,args.source_split_candidate)
    print(json.dumps(output,indent=2))
    if output['result'] != 'PASS':
        raise SystemExit(2)

if __name__ == '__main__':
    main()

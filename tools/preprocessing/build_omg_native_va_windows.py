"""Build DEVELOPMENT-ONLY candidate OMG windows from verified offline feature caches.

No pretrained inference, no PCHIP, no original-validation/local-test data.
This is a pilot research artifact, NOT an approved benchmark training split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.audit.audit_omg_va_target_provenance import assigned_utterance_targets, load_va_labels

MODALITIES = ('video', 'audio', 'text')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def make_windows(sample, utterances, labels, *, T=10, H=10, hz=2., stride=1, threshold=5):
    """Return input features/masks and separate retrospective native VA targets.

    Past and future labels are targets ONLY; they cannot be accessed through inputs.
    Counts per history modality >= threshold; future modality features not inspected.
    """
    if min(T, H, stride) < 1 or hz <= 0 or threshold < 1 or threshold > T:
        raise ValueError('Invalid temporal parameters')
    t = np.asarray(sample['timestamps'], dtype=np.float64)
    if t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Invalid timestamps')
    if set(sample['modalities']) != set(MODALITIES) or set(sample['modality_masks']) != set(MODALITIES):
        raise ValueError('Expected exactly video/audio/text')
    modalities = {m: np.asarray(sample['modalities'][m]) for m in MODALITIES}
    masks = {m: np.asarray(sample['modality_masks'][m]) for m in MODALITIES}
    for m in MODALITIES:
        if modalities[m].ndim != 2 or modalities[m].shape[0] != len(t):
            raise ValueError('Feature length mismatch')
        if not np.isfinite(modalities[m]).all() or masks[m].shape != t.shape or masks[m].dtype != np.bool_:
            raise ValueError('Invalid features/masks')
    y, valid, ambiguous = assigned_utterance_targets(t, utterances, labels)
    indices = []
    for start in range(0, len(t) - T - H + 1, stride):
        mid, stop = start + T, start + T + H
        if not np.allclose(np.diff(t[start:stop]), 1. / hz, rtol=0., atol=1e-4):
            continue
        if not valid[start:stop].all() or ambiguous[start:stop].any():
            continue
        if not all(int(masks[m][start:mid].sum()) >= threshold for m in MODALITIES):
            continue
        indices.append(start)
    n = len(indices)
    arrays = {
        'history_timestamps': np.empty((n, T), dtype=np.float64),
        'future_timestamps': np.empty((n, H), dtype=np.float64),
        'recognition_targets': np.empty((n, T, 2), dtype=np.float32),
        'forecast_targets': np.empty((n, H, 2), dtype=np.float32),
        'cutoff_times': np.empty(n, dtype=np.float64),
        'start_indices': np.array(indices, dtype=np.int64),
    }
    for m in MODALITIES:
        arrays[f'{m}_history'] = np.empty((n, T, modalities[m].shape[1]), dtype=np.float32)
        arrays[f'{m}_mask'] = np.empty((n, T), dtype=np.bool_)
    for j, i in enumerate(indices):
        mid, stop = i + T, i + T + H
        arrays['history_timestamps'][j] = t[i:mid]
        arrays['future_timestamps'][j] = t[mid:stop]
        arrays['recognition_targets'][j] = y[i:mid]
        arrays['forecast_targets'][j] = y[mid:stop]
        arrays['cutoff_times'][j] = t[mid - 1]
        for m in MODALITIES:
            x = modalities[m][i:mid].astype(np.float32, copy=True)
            mask = masks[m][i:mid].copy()
            x[~mask] = 0.  # representation only; mask always retained
            arrays[f'{m}_history'][j] = x
            arrays[f'{m}_mask'][j] = mask
    return arrays


def run(cache_manifest, split_candidate, enriched_csv, eligibility_csv, output_dir, *,
        T=10, H=10, hz=2., stride=1, threshold=5):
    from datasets.loaders.cached_multimodal_feature_dataset import CachedMultimodalFeatureDataset
    from datasets.preprocessing.omg.offline_feature_cache import load_sequences
    from tools.audit.audit_omg_cached_mask_windows import (
        cache_partition_policy, split_map, validate_cached_assignment
    )
    if cache_partition_policy(cache_manifest, split_candidate) != 'candidate_source_disjoint_development_only':
        raise ValueError('Refuse legacy or test-containing cache')
    assignments = split_map(split_candidate)
    original = load_sequences(enriched_csv, eligibility_csv, policy='validation_priority', require_text=True)
    required_ids = {u['sample_id'] for key, us in original.items() if key[0] == 'train' for u in us}
    labels = load_va_labels(enriched_csv, required_ids=required_ids)
    ds = CachedMultimodalFeatureDataset(cache_manifest, return_tensors=False)
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(f'Output directory already exists: {out}')
    # Validate metadata and construct in memory BEFORE creating files.
    payloads, seen = [], set()
    per_partition = defaultdict(lambda: {'sequences': 0, 'sources': set(), 'windows': 0,
                                          'sequences_with_windows': 0})
    for sample in ds:
        meta = sample['metadata']
        source, seq = meta['source_id'], meta['sequence_id']
        part = validate_cached_assignment(meta, assignments, 'candidate_source_disjoint_development_only')
        if part not in ('train', 'validation'):
            raise ValueError('Refuse local test data')
        key = ('train', source, seq)
        if key not in original or (source, seq) in seen:
            raise ValueError('Unknown or duplicate original-training sequence')
        seen.add((source, seq))
        arrays = make_windows(sample, original[key], labels, T=T, H=H, hz=hz,
                              stride=stride, threshold=threshold)
        count = len(arrays['start_indices'])
        payloads.append((part, source, seq, arrays, meta['cache_sha256']))
        d = per_partition[part]
        d['sequences'] += 1
        d['sources'].add(source)
        d['windows'] += count
        d['sequences_with_windows'] += int(count > 0)
    if not payloads or not {'train', 'validation'}.issubset(per_partition):
        raise ValueError('Development cache requires train and internal-validation sequences')
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (part, source, seq, arrays, cache_hash) in enumerate(payloads):
        name = f'sequence_{i:04d}.npz'
        np.savez_compressed(out / name, **arrays)
        rows.append({'partition': part, 'source_id': source, 'sequence_id': seq,
                     'window_count': len(arrays['start_indices']), 'npz_path': name,
                     'npz_sha256': sha256(out / name), 'source_cache_sha256': cache_hash,
                     'status': 'PILOT_CANDIDATE_NOT_APPROVED_FOR_TRAINING'})
    with (out / 'window_manifest.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    report = {
        'status': 'PILOT_CANDIDATE_NOT_APPROVED_FOR_TRAINING',
        'schema_version': '1.0',
        'target_policy': 'retrospective_utterance_span_assignment_no_PCHIP',
        'input_policy': 'history_features_and_masks_only_no_VA_history_no_future_features',
        'parameters': {'T': T, 'H': H, 'hz': hz, 'stride': stride, 'threshold': threshold},
        'per_partition': {p: {**{k: v for k, v in d.items() if k != 'sources'},
                              'sources': len(d['sources'])} for p, d in per_partition.items()},
        'input_sha256': {k: sha256(v) for k, v in {
            'cache_manifest': cache_manifest, 'source_split_candidate': split_candidate,
            'enriched': enriched_csv, 'eligibility': eligibility_csv}.items()},
        'window_manifest_sha256': sha256(out / 'window_manifest.csv'),
        'limitations': ['PILOT 80-step truncated sequences, not full-corpus benchmark',
                        '2Hz labels repeat retrospective utterance annotations, not continuous framewise truth',
                        'Do not train benchmark or publish performance from these pilot windows',
                        'Missing-frame policy and full-length video preprocessing not frozen',
                        'No local-test sources accessed']
    }
    (out / 'summary.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cache-manifest', 'source-split-candidate', 'enriched-csv', 'eligibility-csv', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--T', type=int, default=10)
    p.add_argument('--H', type=int, default=10)
    p.add_argument('--hz', type=float, default=2.)
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--threshold', type=int, default=5)
    a = p.parse_args(argv)
    print(json.dumps(run(a.cache_manifest, a.source_split_candidate, a.enriched_csv,
                         a.eligibility_csv, a.output_dir, T=a.T, H=a.H, hz=a.hz,
                         stride=a.stride, threshold=a.threshold), indent=2))


if __name__ == '__main__':
    main()

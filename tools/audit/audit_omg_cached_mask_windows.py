"""Read-only cached-feature availability diagnostic; NOT a model-ready window builder.

Uses history masks exclusively; never reads labels or future features.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

MODALITIES = ('video', 'audio', 'text')

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def split_map(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    mapping = {}
    for r in rows:
        sid, partition = r['source_id'], r['assigned_partition']
        if sid in mapping:
            raise ValueError(f'duplicate source in candidate manifest: {sid}')
        mapping[sid] = partition
    return mapping

def count_windows(times, masks, *, T, H, hz, stride, thresholds):
    times = np.asarray(times, dtype=float)
    if T < 1 or H < 1 or stride < 1 or hz <= 0:
        raise ValueError('T/H/stride/hz must be positive')
    if set(masks) != set(MODALITIES):
        raise ValueError('three modalities required for three-modal pilot audit')
    arrays = {m: np.asarray(masks[m]) for m in MODALITIES}
    for m, arr in arrays.items():
        if arr.dtype != bool or arr.shape != times.shape:
            raise ValueError(f'invalid {m} mask')
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('invalid timestamps')
    if any(v < 1 or v > T for v in thresholds):
        raise ValueError('threshold must be within 1..T')
    result = {'continuous_grid_candidates': 0, 'at_least_one_each': 0,
              'complete_each': 0, 'threshold_counts': {str(v): 0 for v in thresholds},
              'history_valid_steps': {m: 0 for m in MODALITIES},
              'history_candidate_steps': 0}
    for start in range(0, len(times) - T - H + 1, stride):
        end = start + T + H
        if not np.allclose(np.diff(times[start:end]), 1.0 / hz, rtol=0, atol=1e-4):
            continue
        result['continuous_grid_candidates'] += 1
        counts = {m: int(arrays[m][start:start+T].sum()) for m in MODALITIES}
        result['history_candidate_steps'] += T
        for m in MODALITIES:
            result['history_valid_steps'][m] += counts[m]
        if all(counts[m] >= 1 for m in MODALITIES):
            result['at_least_one_each'] += 1
        if all(counts[m] == T for m in MODALITIES):
            result['complete_each'] += 1
        for threshold in thresholds:
            if all(counts[m] >= threshold for m in MODALITIES):
                result['threshold_counts'][str(threshold)] += 1
    return result

def cache_partition_policy(manifest, split_manifest):
    """Interpret the manifest partition using the cache builder's recorded policy.

    In split-aware caches, partition is EXPERIMENTAL, not the original OMG split.
    Verify the exact source assignment manifest hash before accepting its provenance.
    """
    summary_path = Path(manifest).parent / 'pilot_cache_summary.json'
    if not summary_path.is_file():
        # Legacy cache created before split-aware provenance was added.
        return 'original_partition_legacy'
    try:
        info = json.loads(summary_path.read_text(encoding='utf-8'))
    except (ValueError, UnicodeError) as e:
        raise ValueError(f'cache summary cannot be read: {summary_path}') from e
    policy = info.get('experimental_partition_policy')
    if policy == 'candidate_source_disjoint_development_only':
        expected = info.get('source_split_candidate_sha256')
        actual = sha256(split_manifest)
        if not isinstance(expected, str) or expected != actual:
            raise ValueError('split-aware cache source manifest SHA256 mismatch')
        return policy
    if policy in (None, 'original_partition_pilot_includes_original_validation'):
        if info.get('source_split_candidate_sha256') not in (None, ''):
            raise ValueError('original-partition cache has conflicting split provenance')
        return 'original_partition_legacy'
    raise ValueError(f'unknown cache experimental partition policy: {policy!r}')


def validate_cached_assignment(meta, assignment, policy):
    sid = meta['source_id']
    assigned = assignment.get(sid)
    observed = meta['partition']
    if assigned not in ('train', 'validation', 'test'):
        raise ValueError(f'pilot source not included in 3-way candidate: {sid} -> {assigned}')
    if observed not in ('train', 'validation'):
        raise ValueError(f'unexpected cache partition: {observed}')
    if policy == 'candidate_source_disjoint_development_only':
        # Cache partition is already the candidate EXPERIMENTAL partition.
        if assigned == 'test':
            raise ValueError('local test source included in development-only cache')
        if observed != assigned:
            raise ValueError('split-aware cache assignment mismatch')
    else:
        # Cache partition is the ORIGINAL dataset partition.
        if observed == 'validation' and assigned != 'test':
            raise ValueError('original validation cannot be moved into development')
        if observed == 'train' and assigned == 'test':
            raise ValueError('original train pilot mapped to test: quarantine mismatch')
    return assigned


def audit(manifest, split_manifest, output, *, T=10, H=10, hz=2.0, stride=1, thresholds=(1,3,5,8,10)):
    from datasets.loaders.cached_multimodal_feature_dataset import CachedMultimodalFeatureDataset
    assignment = split_map(split_manifest)
    policy = cache_partition_policy(manifest, split_manifest)
    ds = CachedMultimodalFeatureDataset(manifest, return_tensors=False)
    details=[]
    aggregate=defaultdict(lambda: {'sources':set(), 'sequences':0, 'continuous_grid_candidates':0,
                                   'at_least_one_each':0, 'complete_each':0,
                                   'threshold_counts':{str(v):0 for v in thresholds}})
    for sample in ds:
        meta = sample['metadata']
        sid = meta['source_id']
        exp_part = validate_cached_assignment(meta, assignment, policy)
        counts = count_windows(sample['timestamps'], sample['modality_masks'],
                               T=T,H=H,hz=hz,stride=stride,thresholds=thresholds)
        row={'cache_partition':meta['partition'], 'cache_partition_semantics':('experimental' if policy == 'candidate_source_disjoint_development_only' else 'original'), 'experimental_partition':exp_part,
             'source_id':sid,'sequence_id':meta['sequence_id'],**counts}
        details.append(row)
        a=aggregate[exp_part]
        a['sources'].add(sid)
        a['sequences']+=1
        for field in ('continuous_grid_candidates','at_least_one_each','complete_each'):
            a[field]+=counts[field]
        for k,v in counts['threshold_counts'].items():
            a['threshold_counts'][k]+=v
    totals = {p:{**{k:v for k,v in a.items() if k!='sources'}, 'sources':len(a['sources'])}
              for p,a in sorted(aggregate.items())}
    report={'schema_version':'1.1','cache_partition_policy':policy,'status':'PILOT_MASK_DIAGNOSTIC_NOT_TRAINING_APPROVED',
            'config':{'T':T,'H':H,'hz':hz,'stride':stride,'thresholds':list(thresholds)},
            'input_sha256':{'cache_manifest':sha256(manifest),'split_candidate':sha256(split_manifest)},
            'per_partition':totals,'sequences':details,
            'limitations':['Only pilot sequences are audited; this is NOT the full dataset.',
                           'Candidate windows are continuous in time only: annotation interval support and future target validity NOT checked.',
                           'History masks only; future features and all VA labels are never inspected.',
                           'Do not optimize modality thresholds using experimental test partition.',
                           'No causal VA target validation, temporal pooling verification or speaker disjointness.']}
    path=Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-manifest',required=True)
    p.add_argument('--source-split-candidate',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--T',type=int,default=10)
    p.add_argument('--H',type=int,default=10)
    p.add_argument('--hz',type=float,default=2)
    p.add_argument('--stride',type=int,default=1)
    args=p.parse_args()
    report=audit(args.cache_manifest,args.source_split_candidate,args.output,
                 T=args.T,H=args.H,hz=args.hz,stride=args.stride)
    print(json.dumps({'status':report['status'],'per_partition':report['per_partition'],
                      'output':args.output},indent=2))
if __name__=='__main__':
    main()

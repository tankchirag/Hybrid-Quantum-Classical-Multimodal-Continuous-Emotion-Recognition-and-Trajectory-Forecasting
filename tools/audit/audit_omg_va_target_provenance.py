"""Development-only OMG VA label provenance audit (read-only, NO model-ready windows).

Conservative utterance-span assignment @2 Hz, not continuous framewise truth.
Feature histories are the only model inputs; label values only describe supervised targets.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.audit.audit_omg_annotation_mask_support import count_joint_support

MODALITIES = ('video', 'audio', 'text')


def load_va_labels(path: Path, required_ids=None) -> dict:
    """Strictly load native utterance-level VA, keyed by sample_id."""
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'sample_id', 'valence', 'arousal', 'start_time', 'end_time'}
        if not required.issubset(set(reader.fieldnames or ())):
            raise ValueError(f'Native VA columns missing: {sorted(required - set(reader.fieldnames or ()))}')
        labels = {}
        for row in reader:
            ident = row['sample_id'].strip()
            if required_ids is not None and ident not in required_ids:
                continue
            if not ident or ident in labels:
                raise ValueError(f'Duplicate/blank sample_id: {ident}')
            try:
                v = float(row['valence']); a = float(row['arousal'])
                start = float(row['start_time']); end = float(row['end_time'])
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Invalid native VA/times: {ident}') from exc
            if not (math.isfinite(v) and math.isfinite(a) and math.isfinite(start) and math.isfinite(end)):
                raise ValueError(f'Nonfinite VA/time: {ident}')
            if not (-1.0 <= v <= 1.0 and 0.0 <= a <= 1.0 and 0.0 <= start < end):
                raise ValueError(f'VA/range/time out of bounds: {ident}')
            labels[ident] = (start, end, v, a)
    if required_ids is not None and set(required_ids) != set(labels):
        raise ValueError(f'Missing required native VA samples: {sorted(set(required_ids)-set(labels))[:4]}')
    return labels


def assigned_utterance_targets(times, utterances, va_by_id):
    """Assign labels only when EXACTLY one eligible utterance owns a token-end time.

    This is retrospective utterance-span assignment, NOT online observed VA.
    Ambiguous overlapping utterances and unannotated gaps are explicitly invalid.
    """
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Invalid token timestamps')
    targets = np.full((len(times), 2), np.nan, dtype=np.float64)
    valid = np.zeros(len(times), dtype=bool)
    ambiguous = np.zeros(len(times), dtype=bool)
    ids = set()
    for utt in utterances:
        ident = utt['sample_id']
        if ident in ids:
            raise ValueError(f'Duplicate utterance: {ident}')
        ids.add(ident)
        if ident not in va_by_id:
            raise ValueError(f'Missing VA label: {ident}')
        s, e, _, _ = va_by_id[ident]
        if abs(s - float(utt['start'])) > 1e-5 or abs(e - float(utt['end'])) > 1e-5:
            raise ValueError(f'Utterance interval mismatch: {ident}')
    for i, t in enumerate(times):
        # Half-open left endpoint and closed right endpoint: token END timestamp.
        owners = [u for u in utterances if float(u['start']) < t - 1e-9 and t <= float(u['end']) + 1e-9]
        # Avoid double assignment at exactly a shared boundary.
        if len(owners) == 1:
            _, _, v, a = va_by_id[owners[0]['sample_id']]
            targets[i] = (v, a)
            valid[i] = True
        elif len(owners) > 1:
            ambiguous[i] = True
    return targets, valid, ambiguous


def audit_target_windows(times, masks, label_valid, *, T=10, H=10, hz=2.0, stride=1, threshold=5):
    """Count fully supervised recognition+forecast windows without reading future modalities.

    A valid step in history requires a native utterance label FOR SUPERVISION ONLY.
    At no point do label values become neural-network inputs.
    """
    times = np.asarray(times, dtype=np.float64)
    label_valid = np.asarray(label_valid, dtype=bool)
    if threshold < 1 or threshold > T:
        raise ValueError('Invalid modality threshold')
    if label_valid.shape != times.shape:
        raise ValueError('Invalid target mask shape')
    summary = count_joint_support(times, masks, label_valid, T=T, H=H, hz=hz,
                                  stride=stride, thresholds=(threshold,))
    return {
        'continuous_candidates': summary['continuous_grid_candidates'],
        'native_utterance_label_supported_T_plus_H': summary['annotation_supported_T_plus_H'],
        'native_utterance_label_and_history_modality_supported':
            summary['both_supported_mask_threshold_counts'][str(threshold)],
    }


def run(cache_manifest, split_candidate, enriched_csv, eligibility_csv, output, *, T=10,H=10,hz=2.0,stride=1,threshold=5):
    from datasets.loaders.cached_multimodal_feature_dataset import CachedMultimodalFeatureDataset
    from datasets.preprocessing.omg.offline_feature_cache import load_sequences, sha256
    from tools.audit.audit_omg_cached_mask_windows import cache_partition_policy, split_map, validate_cached_assignment

    policy = cache_partition_policy(cache_manifest, split_candidate)
    if policy != 'candidate_source_disjoint_development_only':
        raise ValueError('Only split-aware development caches; no original validation/local test')
    groups = load_sequences(enriched_csv, eligibility_csv, policy='validation_priority', require_text=True)
    required_ids = {u['sample_id'] for key, utterances in groups.items() if key[0]=='train' for u in utterances}
    labels = load_va_labels(enriched_csv, required_ids=required_ids)
    assignments = split_map(split_candidate)
    dataset = CachedMultimodalFeatureDataset(cache_manifest, return_tensors=False)

    aggregates = defaultdict(lambda: {'sources':set(),'sequences':0,'continuous_candidates':0,
        'native_utterance_label_supported_T_plus_H':0,
        'native_utterance_label_and_history_modality_supported':0,
        'ambiguous_target_steps':0, 'unlabeled_target_steps':0})
    seen=set()
    for sample in dataset:
        meta = sample['metadata']
        source = meta['source_id']; seq = meta['sequence_id']
        part = validate_cached_assignment(meta, assignments, policy)
        if part not in ('train','validation'):
            raise ValueError('Local test in development audit')
        ident = ('train', source, seq)
        if ident not in groups or (source,seq) in seen:
            raise ValueError(f'Unknown or duplicate original-train sequence: {ident}')
        seen.add((source,seq))
        times = np.asarray(sample['timestamps'],dtype=np.float64)
        _, valid, ambiguous = assigned_utterance_targets(times,groups[ident],labels)
        result = audit_target_windows(times, sample['modality_masks'], valid,
                    T=T,H=H,hz=hz,stride=stride,threshold=threshold)
        agg=aggregates[part]; agg['sources'].add(source); agg['sequences']+=1
        for k,v in result.items(): agg[k]+=v
        agg['ambiguous_target_steps']+=int(ambiguous.sum())
        agg['unlabeled_target_steps']+=int((~valid & ~ambiguous).sum())
    if not seen: raise ValueError('No development sequences')
    partitions={p:{**{k:v for k,v in d.items() if k!='sources'},'source_groups':len(d['sources'])}
                for p,d in sorted(aggregates.items())}
    report={
      'schema_version':'1.0', 'status':'DIAGNOSTIC_ONLY_NOT_APPROVED_FOR_TRAINING',
      'stage':'phase2c_development_native_utterance_va_target_provenance',
      'target_policy':'retrospective_utterance_span_assignment_no_PCHIP',
      'label_type':'native_utterance_level_VA_repeated_only_inside_single_owner_utterance',
      'model_input_policy':'cached_observed_features_and_masks_only_no_ground_truth_VA_history',
      'split_policy':policy,'parameters':{'T':T,'H':H,'hz':hz,'stride':stride,'history_min_valid_per_modality':threshold},
      'per_partition':partitions,
      'input_sha256': {name:sha256(path) for name,path in {
          'cache_manifest':cache_manifest,'source_split_candidate':split_candidate,
          'enriched':enriched_csv,'eligibility':eligibility_csv}.items()},
      'approval_gates':{'native_utterance_target_provenance_checked':True,
          'true_continuous_framewise_ground_truth':False,'PCHIP_target_protocol_approved':False,
          'full_corpus_coverage':False,'final_split_approved':False},
      'limitations':[
          'Counts overlapping windows, not independent samples.',
          'Labels are retrospective utterance annotations; target repetition does not create observed continuous ground truth.',
          'Recognition labels at past times are supervised targets, NOT online causal affect history.',
          'No test-source samples used; test holdout never influences threshold or target-policy selection.',
          '80-step cache and one-frame/2Hz video extraction remain diagnostic; no model windows are written.',
          'This conservative policy deliberately masks target timestamps inside overlaps or gaps.',
          'PCHIP-based future-anchor interpolation is NOT evaluated or approved in this patch.'
      ]}
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists(): raise FileExistsError(f'Will not overwrite: {output}')
    output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-manifest',type=Path,required=True)
    p.add_argument('--source-split-candidate',type=Path,required=True)
    p.add_argument('--enriched-csv',type=Path,required=True)
    p.add_argument('--eligibility-csv',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--T',type=int,default=10)
    p.add_argument('--H',type=int,default=10)
    p.add_argument('--hz',type=float,default=2.)
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--threshold',type=int,default=5)
    a=p.parse_args(argv)
    result=run(a.cache_manifest,a.source_split_candidate,a.enriched_csv,a.eligibility_csv,a.output,
        T=a.T,H=a.H,hz=a.hz,stride=a.stride,threshold=a.threshold)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

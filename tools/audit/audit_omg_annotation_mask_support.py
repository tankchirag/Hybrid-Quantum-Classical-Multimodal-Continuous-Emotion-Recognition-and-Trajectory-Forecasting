"""Read-only development-only audit: annotation coverage AND real history masks.

Does NOT create VA targets, assign final windows, or access local-test caches.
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


def count_joint_support(times, modality_masks, annotation_mask, *, T=10, H=10,
                        hz=2.0, stride=1, thresholds=(1,3,5,8,10)):
    """Count candidates, strictly annotation-supported windows, and observed history.

    Future sensor masks/embeddings are deliberately never inspected.
    Annotation intervals are used only to establish time support, never VA values.
    """
    times = np.asarray(times, dtype=np.float64)
    annotation_mask = np.asarray(annotation_mask)
    if T < 1 or H < 1 or hz <= 0 or stride < 1:
        raise ValueError('T/H/hz/stride must be positive')
    if not thresholds or any((n < 1 or n > T) for n in thresholds):
        raise ValueError('invalid thresholds')
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('invalid timestamps')
    if annotation_mask.shape != times.shape or annotation_mask.dtype != bool:
        raise ValueError('invalid annotation mask')
    if set(modality_masks) != set(MODALITIES):
        raise ValueError('expected exactly video/audio/text masks')
    masks = {m:np.asarray(modality_masks[m]) for m in MODALITIES}
    for m in MODALITIES:
        if masks[m].shape != times.shape or masks[m].dtype != bool:
            raise ValueError(f'invalid {m} mask')
    result = {
        'continuous_grid_candidates':0,
        'annotation_supported_T_plus_H':0,
        'annotation_supported_history_T':0,
        'annotation_supported_future_H':0,
        'both_supported_mask_threshold_counts':{str(k):0 for k in thresholds},
        'history_mask_threshold_counts_without_target_check':{str(k):0 for k in thresholds},
        'annotation_supported_history_valid_steps':{m:0 for m in MODALITIES},
    }
    for begin in range(0, len(times) - T - H + 1, stride):
        mid, stop = begin+T, begin+T+H
        if not np.allclose(np.diff(times[begin:stop]),1/hz,rtol=0,atol=1e-4):
            continue
        result['continuous_grid_candidates'] += 1
        hist_ann = bool(annotation_mask[begin:mid].all())
        fut_ann = bool(annotation_mask[mid:stop].all())
        result['annotation_supported_history_T'] += int(hist_ann)
        result['annotation_supported_future_H'] += int(fut_ann)
        supported = hist_ann and fut_ann
        result['annotation_supported_T_plus_H'] += int(supported)
        observed = {m:int(masks[m][begin:mid].sum()) for m in MODALITIES}
        if supported:
            for m in MODALITIES:
                result['annotation_supported_history_valid_steps'][m] += observed[m]
        for k in thresholds:
            if all(observed[m]>=k for m in MODALITIES):
                result['history_mask_threshold_counts_without_target_check'][str(k)] += 1
                if supported:
                    result['both_supported_mask_threshold_counts'][str(k)] += 1
    return result


def audit(cache_manifest, split_manifest, enriched_csv, eligibility_csv, output,
          *, T=10, H=10, hz=2.0, stride=1, thresholds=(1,3,5,8,10)):
    from datasets.loaders.cached_multimodal_feature_dataset import CachedMultimodalFeatureDataset
    from datasets.preprocessing.omg.offline_feature_cache import active_mask, load_sequences, sha256
    from tools.audit.audit_omg_cached_mask_windows import (cache_partition_policy,split_map,validate_cached_assignment)
    policy = cache_partition_policy(cache_manifest, split_manifest)
    if policy != 'candidate_source_disjoint_development_only':
        raise ValueError('requires split-aware DEVELOPMENT cache, refuses legacy/test-containing pilot')
    assignments = split_map(split_manifest)
    original = load_sequences(enriched_csv, eligibility_csv,
                              policy='validation_priority', require_text=True)
    ds = CachedMultimodalFeatureDataset(cache_manifest, return_tensors=False)
    detail = []
    aggregates = defaultdict(lambda:dict(source_ids=set(),sequences=0,continuous_grid_candidates=0,
         annotation_supported_T_plus_H=0,
         both_supported_mask_threshold_counts={str(k):0 for k in thresholds}))
    seen=set()
    for sample in ds:
        meta = sample['metadata']
        source_id, seq_id = meta['source_id'],meta['sequence_id']
        part = validate_cached_assignment(meta, assignments, policy)
        if part not in ('train','validation'):
            raise ValueError('local test source in development audit')
        key = ('train',source_id,seq_id)
        if key not in original:
            raise ValueError(f'not an eligible original-train sequence: {key}')
        if (source_id,seq_id) in seen:
            raise ValueError('duplicate source/sequence in cache')
        seen.add((source_id,seq_id))
        utts=original[key]
        time=np.asarray(sample['timestamps'],dtype=np.float64)
        ann_mask=active_mask(time,utts)
        counts=count_joint_support(time,sample['modality_masks'],ann_mask,T=T,H=H,hz=hz,
                                   stride=stride,thresholds=thresholds)
        item={'source_id':source_id,'sequence_id':seq_id,'experimental_partition':part,
              'time_steps':len(time),'annotation_eligible_time_steps':int(ann_mask.sum()),**counts}
        detail.append(item)
        agg=aggregates[part]
        agg['source_ids'].add(source_id)
        agg['sequences']+=1
        for k in ('continuous_grid_candidates','annotation_supported_T_plus_H'):
            agg[k]+=counts[k]
        for k,val in counts['both_supported_mask_threshold_counts'].items():
            agg['both_supported_mask_threshold_counts'][k]+=val
    if not detail:
        raise ValueError('no cached sequences')
    out_parts={part:{**{k:v for k,v in agg.items() if k!='source_ids'},
                     'sources':len(agg['source_ids'])} for part,agg in sorted(aggregates.items())}
    if 'test' in out_parts:
        raise AssertionError('test accessed')
    result={'status':'DIAGNOSTIC_ONLY_NOT_APPROVED_FOR_TRAINING',
       'stage':'phase2c_development_annotation_and_sensor_window_support',
       'parameters':{'T':T,'H':H,'hz':hz,'stride':stride,'thresholds':list(thresholds)},
       'per_partition':out_parts,'per_sequence':detail,
       'input_sha256':{k:sha256(p) for k,p in {
           'cache_manifest':cache_manifest,'source_split_candidate':split_manifest,
           'enriched':enriched_csv,'eligibility':eligibility_csv}.items()},
       'approval_gates':{'actual_development_history_masks':True,
                         'annotation_interval_supported':True,
                         'future_va_target_values_validated':False,
                         'causal_label_history_verified':False,
                         'full_corpus_coverage':False,
                         'final_split_approved':False},
       'limitations':[
         'Interval support is inferred from eligible utterance spans; NOT continuous framewise VA ground truth.',
         'No future sensor features used; history masks checked up to prediction cutoff only.',
         'A fully supported future interval is not proof of correct retrospective/interpolated VA target construction.',
         'Pilot cache is truncated to 80 steps and uses single-frame DAN extraction.',
         'All counts are overlapping windows, not independent samples; source counts must also be reported.',
         'Original-validation/local-test source data is not accessed.'
       ]}
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(f'will not overwrite prior audit: {output}')
    output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-manifest',type=Path,required=True)
    p.add_argument('--source-split-candidate',type=Path,required=True)
    p.add_argument('--enriched-csv',type=Path,required=True)
    p.add_argument('--eligibility-csv',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--T',type=int,default=10)
    p.add_argument('--H',type=int,default=10)
    p.add_argument('--hz',type=float,default=2)
    p.add_argument('--stride',type=int,default=1)
    args=p.parse_args(argv)
    report=audit(args.cache_manifest,args.source_split_candidate,args.enriched_csv,
                 args.eligibility_csv,args.output,T=args.T,H=args.H,hz=args.hz,stride=args.stride)
    print(json.dumps({k:v for k,v in report.items() if k!='per_sequence'},indent=2))
    print(f'Per-sequence details written: {args.output}')

if __name__=='__main__':
    main()

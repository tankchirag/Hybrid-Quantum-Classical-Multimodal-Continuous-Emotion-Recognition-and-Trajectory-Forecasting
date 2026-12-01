"""Read-only source-disjoint policy and media/gap-aware OMG window audit.

No partition is rewritten. No training manifests are generated here.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


def _rows(path, required):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        return list(reader)


def _write(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def audit_sources(canonical_csv: Path, eligibility_csv: Path, frames_csv: Path,
                  reports_dir: Path, *, candidates: list[dict], policies: list[str],
                  frequency_hz: float) -> dict:
    if not isinstance(frequency_hz, (int, float)) or isinstance(frequency_hz, bool) or frequency_hz <= 0:
        raise ValueError('frequency_hz must be positive')
    allowed = {'validation_priority', 'train_priority'}
    if not policies or len(set(policies)) != len(policies) or set(policies) - allowed:
        raise ValueError('policies must be unique validation_priority/train_priority choices')
    for c in candidates:
        if set(c) != {'name','observation_steps','forecast_steps','stride_steps'} or not c['name']:
            raise ValueError('invalid window candidate schema')
        if any(type(c[k]) is not int or c[k] <= 0 for k in ('observation_steps','forecast_steps','stride_steps')):
            raise ValueError('candidate window dimensions must be positive integers')
    if len(set(c['name'] for c in candidates)) != len(candidates):
        raise ValueError('duplicate candidate names')

    raw = _rows(canonical_csv, {'partition','source_id','sequence_id','sample_id','start_time','end_time'})
    media = _rows(eligibility_csv, {'partition','source_id','sequence_id','sample_id','media_eligible_basic','media_duration_seconds'})
    frames = _rows(frames_csv, {'partition','source_id','sequence_id','frame_index','time_seconds','long_gap_flag'})
    if not raw or any(r['partition'] not in ('train','validation') for r in raw):
        raise ValueError('unsupported or empty official partition')
    sample_key = lambda r: (r['partition'],r['source_id'],r['sequence_id'],r['sample_id'])
    if len({sample_key(r) for r in raw}) != len(raw):
        raise ValueError('non-unique canonical utterance key')
    by_sample = {}
    for m in media:
        k = sample_key(m)
        if k in by_sample:
            raise ValueError(f'duplicate eligibility record {k}')
        by_sample[k] = m
    if set(by_sample) != {sample_key(r) for r in raw}:
        raise ValueError('canonical/media sample keys do not match exactly')
    source_parts = defaultdict(set)
    source_media = defaultdict(list)
    for r in raw:
        sid = r['source_id']
        if not sid:
            raise ValueError('blank source_id')
        source_parts[sid].add(r['partition'])
        m = by_sample[sample_key(r)]
        status = m['media_eligible_basic'].strip().lower()
        if status not in ('true','false'):
            raise ValueError(f'invalid media flag for {sample_key(r)}')
        if status == 'true':
            dur = float(m['media_duration_seconds'])
            if not (dur > 0):
                raise ValueError('eligible row without positive media duration')
            source_media[sid].append(dur)
    # One physical file per source: duration must agree for all its eligible rows.
    duration = {}
    for sid, ds in source_media.items():
        if max(ds)-min(ds) > 0.001:
            raise ValueError(f'conflicting media duration for {sid}')
        duration[sid] = min(ds)

    groups = defaultdict(list)
    for f in frames:
        k = (f['partition'],f['source_id'],f['sequence_id'])
        try:
            idx = int(f['frame_index'])
            t = float(f['time_seconds'])
            gap = int(f['long_gap_flag'])
        except (ValueError,TypeError) as e:
            raise ValueError(f'invalid frame fields {k}') from e
        if idx < 0 or abs(t-idx/frequency_hz) > 0.00101 or gap not in (0,1):
            raise ValueError(f'invalid frame clock/flag {k}')
        groups[k].append((idx,t,gap))
    raw_groups = {(r['partition'],r['source_id'],r['sequence_id']) for r in raw}
    if set(groups)-raw_groups:
        raise ValueError('frame group absent from canonical metadata')
    for k, fs in groups.items():
        fs.sort()
        if len({i for i,_,_ in fs}) != len(fs) or any(b[0]!=a[0]+1 for a,b in zip(fs,fs[1:])):
            raise ValueError(f'duplicate/discontinuous frame indices in {k}')

    overlap = {sid for sid, parts in source_parts.items() if len(parts)>1}
    # The report does NOT transfer any official-partition rows. Conflicts are quarantined.
    assignments=[]
    window_rows=[]
    policy_summary={}
    for policy in policies:
        preferred = 'validation' if policy=='validation_priority' else 'train'
        assign={sid:(preferred if sid in overlap else next(iter(parts))) for sid,parts in source_parts.items()}
        retained=[r for r in raw if r['partition']==assign[r['source_id']]]
        kept_media=sum(by_sample[sample_key(r)]['media_eligible_basic'].lower()=='true' for r in retained)
        for sid in sorted(source_parts):
            assignments.append({'policy':policy,'source_id':sid,'official_partitions':';'.join(sorted(source_parts[sid])),
                                'retained_partition':assign[sid], 'overlap':int(sid in overlap),
                                'eligible_source_media':int(sid in duration)})
        candidate_summary={}
        for c in candidates:
            t,h,stride=(c[k] for k in ('observation_steps','forecast_steps','stride_steps'))
            stats={'candidate':c['name'],'policy':policy,'train_windows':0,'validation_windows':0,
                   'train_sequences':set(),'validation_sequences':set(),
                   'strict_gap_windows_without_media':0}
            for k,fs in groups.items():
                partition,sid,_ = k
                if partition!=assign[sid]:
                    continue
                support=[gap==0 for _,_,gap in fs]
                valid_media=[sid in duration and (time+1/frequency_hz)<=duration[sid]+0.001 for _,time,_ in fs]
                for start in range(0,max(0,len(fs)-t-h+1),stride):
                    end=start+t+h
                    if not all(support[start:end]):
                        continue
                    stats['strict_gap_windows_without_media']+=1
                    if all(valid_media[start:end]):
                        stats[f'{partition}_windows']+=1
                        stats[f'{partition}_sequences'].add(k)
            window_rows.append({'policy':policy,'candidate':c['name'],
                                'train_windows':stats['train_windows'], 'validation_windows':stats['validation_windows'],
                                'train_sequences':len(stats['train_sequences']), 'validation_sequences':len(stats['validation_sequences']),
                                'strict_gap_windows_before_media':stats['strict_gap_windows_without_media']})
            candidate_summary[c['name']]={'train_windows':stats['train_windows'],'validation_windows':stats['validation_windows'],
                                          'train_sequences':len(stats['train_sequences']), 'validation_sequences':len(stats['validation_sequences'])}
        policy_summary[policy]={'retained_utterances':len(retained), 'quarantined_utterances':len(raw)-len(retained),
                                'retained_media_eligible_utterances':kept_media,
                                'retained_train_utterances':sum(r['partition']=='train' for r in retained),
                                'retained_validation_utterances':sum(r['partition']=='validation' for r in retained),
                                'candidate_windows':candidate_summary}
    reports_dir=Path(reports_dir)
    reports_dir.mkdir(parents=True,exist_ok=True)
    _write(reports_dir/'omg_source_policy_diagnostic.csv',list(assignments[0]),assignments)
    _write(reports_dir/'omg_source_media_candidate_feasibility.csv',list(window_rows[0]),window_rows)
    result={'schema_version':'1.0','canonical_utterances':len(raw),'source_count':len(source_parts),
            'cross_partition_sources':len(overlap),'cross_partition_utterances':sum(r['source_id'] in overlap for r in raw),
            'policies':policy_summary,'limitations':[
                'Read-only sensitivity analysis: no official partition metadata rewritten; no training manifests generated.',
                'Conflicting rows quarantined per policy; no source is transferred between official partitions.',
                'Media feasibility is ONLY basic source stream/decode and temporal-duration coverage, not verified audiovisual alignment.',
                'Transcript completeness and feature-extraction success are not audited.',
                '10-second gap threshold and candidate windows are diagnostic, not approved ground truth or final hyperparameters.',
                'PCHIP targets are retrospectively reconstructed; never feed future-anchored labels as causal history.',
                'Overlapping windows are not independent samples.',
            ]}
    (reports_dir/'omg_source_media_feasibility_summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    return result

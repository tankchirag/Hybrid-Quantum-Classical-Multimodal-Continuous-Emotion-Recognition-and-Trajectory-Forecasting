"""Frozen, timestamped OMG multimodal feature caches (Phase 2C pilot).

No emotion labels or retrospective PCHIP values are ever encoded into features.
All expensive pretrained inference happens offline, outside model training.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

MODALITIES = ('video', 'audio', 'text')
REQUIRED_TEXT = {'sample_id','partition','source_id','sequence_id','start_time','end_time','transcript'}
REQUIRED_MEDIA = {'sample_id','partition','source_id','sequence_id','media_eligible_basic','media_path'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv_unique(path, fields):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not fields.issubset(set(reader.fieldnames or [])):
            raise ValueError(f'{path}: missing {sorted(fields - set(reader.fieldnames or []))}')
        rows = list(reader)
    result = {}
    for r in rows:
        ident = r['sample_id'].strip()
        if not ident or ident in result:
            raise ValueError(f'{path}: missing/duplicate sample_id {ident!r}')
        result[ident] = r
    return result


def load_sequences(enriched_csv, eligibility_csv, policy='validation_priority', require_text=True):
    """Strict ID join, split quarantine and validation of annotated intervals."""
    if policy not in {'validation_priority','train_priority'}:
        raise ValueError('unsupported source-disjoint policy')
    text = read_csv_unique(enriched_csv, REQUIRED_TEXT)
    media = read_csv_unique(eligibility_csv, REQUIRED_MEDIA)
    if set(text) != set(media):
        raise ValueError('enriched and media sample identities mismatch')
    grouped = defaultdict(list)
    source_parts = defaultdict(set)
    for key in text:
        t, m = text[key], media[key]
        for field in ('partition','source_id','sequence_id'):
            if t[field].strip() != m[field].strip():
                raise ValueError(f'{key}: {field} mismatch')
        p = t['partition'].strip()
        if p not in {'train','validation'}:
            raise ValueError(f'{key}: unexpected partition {p!r}')
        source_parts[t['source_id'].strip()].add(p)
    quarantined = set()
    loser = 'train' if policy == 'validation_priority' else 'validation'
    for sid, parts in source_parts.items():
        if len(parts) > 1:
            quarantined.add((sid, loser))
    for key in sorted(text):
        t, m = text[key], media[key]
        sid, partition = t['source_id'].strip(), t['partition'].strip()
        if (sid, partition) in quarantined:
            continue
        status = (m['media_eligible_basic'] or '').strip().lower()
        if status not in {'true','false'}:
            raise ValueError(f'{key}: invalid media eligibility')
        if status != 'true':
            continue
        s, e = float(t['start_time']), float(t['end_time'])
        if not (math.isfinite(s) and math.isfinite(e) and 0 <= s < e):
            raise ValueError(f'{key}: invalid interval')
        transcript = (t['transcript'] or '').strip()
        if require_text and not transcript:
            continue
        path = (m['media_path'] or '').strip()
        if not path:
            raise ValueError(f'{key}: eligible media without path')
        grouped[(partition,sid,t['sequence_id'].strip())].append({
            'sample_id': key, 'start': s, 'end': e,
            'transcript': transcript, 'media_path': path,
            'source_id':sid,'partition':partition,'sequence_id':t['sequence_id'].strip(),
        })
    for k, utterances in grouped.items():
        paths = {r['media_path'] for r in utterances}
        if len(paths) != 1:
            raise ValueError(f'{k}: multiple media paths in one sequence')
        utterances.sort(key=lambda r: (r['start'],r['end'],r['sample_id']))
    src_train = {k[1] for k in grouped if k[0] == 'train'}
    src_val = {k[1] for k in grouped if k[0] == 'validation'}
    if src_train & src_val:
        raise AssertionError('source overlap after quarantine')
    return dict(sorted(grouped.items()))


def make_grid(utterances, hz, max_steps):
    """2-Hz token END timestamps within selected observed annotations, no extrapolation."""
    if hz <= 0 or (max_steps is not None and max_steps < 1):
        raise ValueError('positive hz and optional positive max_steps required')
    first = min(x['start'] for x in utterances)
    last = max(x['end'] for x in utterances)
    step = 1.0 / hz
    # Grid starts after first half-second, keeping token at/before available observations.
    n_steps = max(0, int(np.floor((last - first) * hz + 1e-8)))
    if max_steps is not None:
        n_steps = min(n_steps, max_steps)
    raw = first + step * np.arange(1, n_steps + 1, dtype=np.float64)
    return raw[raw <= last + 1e-8]


def active_mask(times, utterances):
    return np.array([any(u['start'] <= t <= u['end'] for u in utterances) for t in times], dtype=bool)


def text_availability(times, utterances):
    """At t, text is only the latest COMPLETE utterance (end <= t)."""
    completed = [(r['end'],r['sample_id'],r['transcript']) for r in utterances if r['transcript']]
    completed.sort()
    return [next((item for item in reversed(completed) if item[0] <= t + 1e-9), None)
            for t in times]


def validate_cache(arrays, dims, max_time_gap=None):
    times = np.asarray(arrays['times'], dtype=np.float64)
    if times.ndim != 1 or len(times) == 0 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError('times must be finite strictly increasing')
    if max_time_gap is not None and np.max(np.diff(times), initial=0) > max_time_gap:
        raise ValueError('unexpected gaps in token grid')
    for mod, dim in dims.items():
        x = np.asarray(arrays[f'{mod}_features'])
        mask = np.asarray(arrays[f'{mod}_mask'])
        if x.shape != (len(times),dim) or mask.shape != (len(times),):
            raise ValueError(f'{mod}: feature or mask shape mismatch')
        if mask.dtype != np.dtype('bool') or x.dtype != np.dtype('float32'):
            raise ValueError(f'{mod}: invalid dtype')
        if not np.isfinite(x).all() or np.any(x[~mask] != 0):
            raise ValueError(f'{mod}: NaN/Inf or nonzero missing rows')
    return True


def atomic_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.partial_', suffix='.npz', dir=path.parent)
    os.close(fd)
    try:
        np.savez(temp, **arrays)
        with np.load(temp, allow_pickle=False) as c:
            if set(c.files) != set(arrays):
                raise ValueError('cache verification failed')
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):
            os.remove(temp)


def _atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    try:
        tmp.write_text(json.dumps(obj,indent=2,sort_keys=True) + '\n',encoding='utf-8')
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


# Keep dataset-specific orchestration here; neural inference is shared.
from models.encoders.pretrained import FrozenBackbones


def decode_audio_segment(path, start, end, rate=16000, ffmpeg='ffmpeg'):
    """Decode only requested source-clock interval; no partial-result suppression."""
    if not (0 <= start < end):
        raise ValueError('invalid audio interval')
    cmd = [ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-ss',str(start),
           '-i',str(path),'-t',str(end-start),'-vn','-ac','1','-ar',str(rate),
           '-f','f32le','pipe:1']
    p = subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    if p.returncode != 0:
        raise RuntimeError(f'audio decode failed: {p.stderr.decode(errors="replace")[:300]}')
    samples = np.frombuffer(p.stdout,dtype='<f4').copy()
    if not len(samples) or not np.isfinite(samples).all():
        raise RuntimeError('missing or invalid decoded audio')
    return samples


def build_features(utterances, backbone, hz, max_steps, audio_context_seconds=2.0):
    """Materialize feature arrays in memory for one sequence, no training labels."""
    import cv2
    grid = make_grid(utterances,hz,max_steps)
    if len(grid) == 0:
        raise ValueError('sequence has no complete temporal tokens')
    media_path = Path(utterances[0]['media_path'])
    if not media_path.is_file():
        raise FileNotFoundError(media_path)
    dims = backbone.dims
    features = {m:np.zeros((len(grid),dims[m]),dtype=np.float32) for m in dims}
    masks = {m:np.zeros(len(grid),dtype=bool) for m in dims}
    occupied = active_mask(grid,utterances)
    texts = text_availability(grid,utterances)
    cap = cv2.VideoCapture(str(media_path)) if 'video' in dims else None
    try:
        if cap is not None and not cap.isOpened():
            raise RuntimeError(f'video open failed: {media_path}')
        cache_text = {}
        for idx,t in enumerate(grid):
            if occupied[idx]:
                if 'video' in dims:
                    cap.set(cv2.CAP_PROP_POS_MSEC,float(t * 1000))
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                        encoded = backbone.encode_video(rgb)
                        if encoded is not None:
                            features['video'][idx] = encoded
                            masks['video'][idx] = True
                if 'audio' in dims:
                    audio_start = max(0.,float(t - audio_context_seconds))
                    if float(t) > audio_start:
                        try:
                            wav = decode_audio_segment(media_path,audio_start,float(t))
                            features['audio'][idx] = backbone.encode_audio(wav,16000)
                            masks['audio'][idx] = True
                        except RuntimeError:
                            # Preserve missing-data mask, never replace with fabricated feature.
                            pass
            if 'text' in dims and texts[idx] is not None:
                sample_id = texts[idx][1]
                if sample_id not in cache_text:
                    cache_text[sample_id] = backbone.encode_text(texts[idx][2])
                features['text'][idx] = cache_text[sample_id]
                masks['text'][idx] = True
    finally:
        if cap is not None:
            cap.release()
    arrays = {'times':grid.astype(np.float64)}
    for m in dims:
        arrays[f'{m}_features'] = features[m]
        arrays[f'{m}_mask'] = masks[m]
    validate_cache(arrays,dims)
    return arrays


def read_candidate_source_assignments(path):
    """Strictly load the candidate's source partition; never infer from original label."""
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'source_id', 'assigned_partition'}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f'candidate source manifest missing {sorted(required)}')
        result = {}
        for row in reader:
            sid = (row['source_id'] or '').strip()
            part = (row['assigned_partition'] or '').strip()
            if not sid or sid in result:
                raise ValueError(f'missing or duplicate candidate source_id {sid!r}')
            if part not in {'train', 'validation', 'test', 'excluded'}:
                raise ValueError(f'unrecognized candidate assignment for {sid}: {part}')
            result[sid] = part
    if not result:
        raise ValueError('empty source candidate manifest')
    return result


def development_sequences(groups, source_candidate):
    """Select ONLY original-train media assigned to train/internal validation.

    Original official-validation sources are never admitted to development,
    even if a corrupt candidate manifest assigns them to train/validation.
    """
    assignments = read_candidate_source_assignments(source_candidate)
    selected = {}
    for (original_part, sid, seq_id), utts in groups.items():
        if sid not in assignments:
            raise ValueError(f'eligible source absent from candidate manifest: {sid}')
        part = assignments[sid]
        if original_part == 'validation':
            if part != 'test':
                raise ValueError(f'official validation source {sid} not sealed as test')
            continue
        if part == 'test':
            raise ValueError(f'official train source {sid} improperly assigned to test')
        if part == 'excluded':
            continue
        if part not in ('train', 'validation'):
            raise ValueError('unrecognized development assignment')
        selected[(part, sid, seq_id)] = utts
    if {key[1] for key in selected if key[0]=='train'} & {key[1] for key in selected if key[0]=='validation'}:
        raise AssertionError('candidate source reused across development partitions')
    return dict(sorted(selected.items()))

def pilot_plan(enriched_csv, eligibility_csv, cfg, source_split_candidate=None):
    """Check real input joining/selection without importing any pretrained dependencies."""
    spec = cfg['offline_features']
    policy = spec['source_policy']
    enabled = tuple(k for k in MODALITIES if cfg['modalities'].get(k,False))
    if not enabled:
        raise ValueError('at least one active OMG modality is required')
    count = int(spec['pilot_sequences_per_partition'])
    raw_steps = spec['pilot_max_steps_per_sequence']
    steps = None if raw_steps is None else int(raw_steps)
    if count < 1 or (steps is not None and steps < 1):
        raise ValueError('pilot limits must be positive')
    groups = load_sequences(enriched_csv, eligibility_csv, policy, require_text='text' in enabled)
    if source_split_candidate is not None:
        groups = development_sequences(groups, source_split_candidate)
    selected = []
    for p in ('train','validation'):
        candidates = [(k, rows) for k, rows in groups.items()
                      if k[0] == p and Path(rows[0]['media_path']).is_file()]
        candidates.sort(key=lambda pair: (-len(pair[1]),pair[0]))
        selected.extend(candidates[:count])
    if not selected:
        raise ValueError('no eligible local source media for pilot')
    return selected, {'source_policy':policy, 'experimental_partition_policy': (
                          'candidate_source_disjoint_development_only' if source_split_candidate is not None
                          else 'original_partition_pilot_includes_original_validation'),
                      'source_split_candidate_sha256': (sha256(source_split_candidate) if source_split_candidate is not None else None),
                      'enabled_modalities':list(enabled),
                      'max_steps_per_sequence':steps,
                      'sequences':[{'partition':key[0],'source_id':key[1],
                                    'sequence_id':key[2],'eligible_utterances':len(rows),
                                    'media_file_exists':True} for key,rows in selected],
                      'provenance_sha256':{'enriched':sha256(enriched_csv),
                                           'media_eligibility':sha256(eligibility_csv)}}


def cache_pilot(enriched_csv, eligibility_csv, output_dir, cfg, backbone_factory=None, source_split_candidate=None):
    """Build a few actual sequence caches; input rows are never modified."""
    spec = cfg['offline_features']
    chosen, plan = pilot_plan(enriched_csv, eligibility_csv, cfg, source_split_candidate=source_split_candidate)
    policy = plan['source_policy']
    enabled = tuple(plan['enabled_modalities'])
    hz = float(cfg['temporal']['frequency_hz'])
    raw_max_steps = spec['pilot_max_steps_per_sequence']
    max_steps = None if raw_max_steps is None else int(raw_max_steps)
    if not chosen:
        raise ValueError('no eligible local source media for pilot')
    backbone = backbone_factory(spec['models'],spec['device'],enabled) if backbone_factory else FrozenBackbones(spec['models'],spec['device'],enabled)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for (partition, source_id, seq_id), utts in chosen:
        # Avoid any filesystem path dependence on source names and slashes.
        identifier = hashlib.sha256(f'{partition}|{source_id}|{seq_id}'.encode()).hexdigest()[:20]
        rel = f'{partition}/{identifier}.npz'
        path = out / rel
        if path.exists():
            raise FileExistsError(f'Existing cache not overwritten: {path}')
        arrays = build_features(utts,backbone,hz,max_steps,float(spec['audio_context_seconds']))
        atomic_npz(path,arrays)
        manifest.append({
            'dataset':'omg_emotion','partition':partition,'source_id':source_id,'sequence_id':seq_id,
            'cache_path':rel,'cache_sha256':sha256(path),
            'time_start':str(float(arrays['times'][0])),'time_end':str(float(arrays['times'][-1])),
            'time_steps':str(len(arrays['times'])),'utterance_count':str(len(utts)),
            'utterance_sample_ids':';'.join(u['sample_id'] for u in utts),
            'feature_dims_json':json.dumps(backbone.dims,sort_keys=True),
            'status':'feature_cache_pilot_not_training_manifest'
        })
    cols = list(manifest[0]); manifest_path = out/'pilot_cache_manifest.csv'
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    with manifest_path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n'); w.writeheader(); w.writerows(manifest)
    summary = {
        'schema_version':'1.0','stage':'phase2c_offline_feature_cache_pilot',
        'status':'feature_cache_only_no_training_windows',
        'source_policy':policy,'experimental_partition_policy':plan['experimental_partition_policy'],
        'source_split_candidate_sha256':plan['source_split_candidate_sha256'],
        'enabled_modalities':list(enabled),
        'excluded_modalities':[m for m in MODALITIES if m not in enabled],
        'model_ids':backbone.models,'feature_dims':backbone.dims,
        'sampling_frequency_hz':hz,'sequences':len(manifest),
        'by_partition':{p:sum(r['partition']==p for r in manifest) for p in ('train','validation')},
        'input_sha256':{'enriched':sha256(enriched_csv),'media_eligibility':sha256(eligibility_csv)},
        'manifest_sha256':sha256(manifest_path),
        'visual_extractor_provenance': (
            {'checkpoint_sha256': backbone.extractors['video'].checkpoint_sha256,
             'preprocessing': backbone.extractors['video'].preprocessing,
             'temporal_policy': 'single_frame_at_each_2hz_token_not_final_pooled_frames'}
            if 'video' in enabled and hasattr(backbone, 'extractors') else None
        ),
        'warnings':['Full-utterance text only becomes available at its end timestamp.',
                    'If video is excluded, cache is a TWO-modality engineering pilot, not the final three-modality benchmark.'
                    if 'video' not in enabled else
                    'DAN visual cache is a SINGLE-FRAME 2Hz ENGINEERING PILOT; multi-frame pooling and detector coverage are not validated.',
                    'Face detection misses are masked; do not assume all frames contain usable faces.',
                    'Feature masks describe extraction success and causal availability, not human-verified content alignment.',
                    'No labels, retrospective PCHIP interpolation or model training occur here.',
                    'Pilot feature caches are NOT final model-ready windows.']
    }
    _atomic_json(out/'pilot_cache_summary.json',summary)
    return summary

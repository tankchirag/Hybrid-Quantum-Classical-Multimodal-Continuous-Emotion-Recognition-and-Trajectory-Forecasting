"""Generate and score advancing guarded CASE inference from authenticated sources."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np

from tools.visualization.case_evaluation_videos import METHODS, ccc, load_replay, select_examples, sha256

LEADS = 500 * np.arange(1, 21)


def aligned_trial(root, meta, key, stride):
    from tools.diagnostics.case_raw_representation import OFFSET, SCALE, allowed_raw, sequence_boundaries
    from training.case_guarded_waveform import support

    subject, clip, anchor = key
    order, duration = (root / 'metadata' / n for n in ('seqs_order.txt', 'videos_duration.txt'))
    daq_file, va_file = (allowed_raw(root, subject, stream) for stream in ('physiological', 'annotations'))
    for path in (order, duration, daq_file, va_file):
        if sha256(path) != meta['sources_sha256'][path.name]:
            raise ValueError(f'Source hash differs: {path.name}')
    sequence = np.loadtxt(order, delimiter='\t', quotechar='"', skiprows=1, usecols=(subject-1,), dtype=str)
    with duration.open() as stream:
        durations = {r['video_name']: float(r['video_duration']) for r in csv.DictReader(stream, delimiter='\t')}
    nominal = []
    for offset in (1, 50):
        nominal.append(next((lo, hi) for name, lo, hi in sequence_boundaries(sequence, durations, offset)
                            if name == clip and lo <= anchor <= hi))
    guard = meta['config']['guard_ms']
    lower = max(x[0] for x in nominal) + guard
    upper = min(x[1] for x in nominal) - guard
    daq, va = (np.loadtxt(path, ndmin=2) for path in (daq_file, va_file))
    for stream in (daq, va):
        stream[:, 0] *= 1000
        if not np.isfinite(stream).all() or not (np.diff(stream[:, 0]) > 0).all():
            raise ValueError('Invalid acquisition stream')
    cutoffs = np.unique(np.r_[anchor + np.arange(-8, 9, stride)*500, anchor])
    ticks = np.arange(cutoffs.min()-119*500, cutoffs.max()+10500, 500)
    sensor, valid = support(daq[:, 0], ticks, lower)
    label = np.searchsorted(va[:, 0], ticks, side='right') - 1
    available = (label >= 0) & (va[label, 0] >= lower) & (ticks-va[label, 0] <= 250)
    rows = []
    for cutoff in cutoffs:
        i = int(np.searchsorted(ticks, cutoff))
        if cutoff+10000 > upper or not valid[i-119:i+1].all() or not available[i:i+21].all():
            continue
        indices = sensor[i-119:i+1]
        waveform = (daq[indices, 1:]*SCALE+OFFSET).astype(np.float32)
        truncated = daq[daq[:, 0] <= cutoff]
        prefix, accepted = support(truncated[:, 0], ticks[i-119:i+1], lower)
        if not accepted.all() or not np.array_equal(indices, prefix):
            raise ValueError('Post-cutoff physiology affected the lawful prefix')
        rows.append((cutoff, waveform, (va[label[i:i+21], 1:]/26225).astype(np.float32),
                     float(cutoff - daq[indices[-1,-1], 0])))
    if len(rows) < 2 or not any(r[0] == anchor for r in rows):
        raise ValueError(f'Unsupported advancing replay around {key}')
    return rows


def metrics(prediction, truth):
    error = prediction-truth
    return dict(rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(abs(error))),
                ccc=value(ccc(prediction, truth)), prediction_variance=float(np.var(prediction)))


def value(number):
    return float(number) if np.isfinite(number) else None


def reveal(times, clock):
    """Targets appear on the simulated clock at their authenticated grid timestamp."""
    return np.asarray(times) <= clock


def score(rec, forecast, truth):
    result = {}
    for j, channel in enumerate(('valence', 'arousal')):
        now, target = truth[:,0,j], truth[:,1:,j]
        pred, cur = forecast[:,:,j], rec[:,j]
        hold = np.broadcast_to(cur[:,None], pred.shape)
        change = target-now[:,None]
        change_mse = np.mean(((pred-hold)-change)**2)
        zero_mse = np.mean(change**2)
        result[channel] = dict(recognition=metrics(cur, now), forecast=metrics(pred, target),
            forecast_leads={str(k/2): metrics(pred[:,k-1], target[:,k-1]) for k in (5,10,20)},
            own_hold=metrics(hold, target), hold_mse_delta=float(np.mean((pred-target)**2-(hold-target)**2)),
            displacement_skill=float(1-change_mse/zero_mse) if zero_mse else None)
    return result


def run(settings, output):
    import torch
    from training.case_v2_causal_h0_h2 import build, infer_calibrated_window
    from tools.visualization.case_replay_render_v2 import render

    torch.set_num_threads(1)
    output.mkdir(mode=0o700, exist_ok=False)
    prepared, raw, replay_dir = (Path(os.path.expandvars(settings[k])) for k in ('prepared', 'raw', 'replay'))
    meta = json.loads((prepared/'provenance.json').read_text())
    reference = load_replay(replay_dir)
    keys = [tuple(meta['keys'][i]) for i in reference['b1']['indices']]
    checkpoints = json.loads(Path(settings['manifest']).read_text())
    models, locks = {}, {}
    seed = settings['seed']
    for method in METHODS:
        lock = next(x for x in checkpoints if x['method'] == method and x['seed'] == seed)
        checkpoint = Path(lock['path'])
        if sha256(checkpoint) != lock['checkpoint_sha256']:
            raise ValueError(f'Checkpoint hash mismatch for {method}')
        model, _, _ = build(seed, 'case', method, None, torch.device('cpu'), None)
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu')['model'], strict=True)
        models[method], locks[method] = model, lock

    report = dict(checkpoints=locks, prepared_provenance_sha256=sha256(prepared/'provenance.json'),
                  historical_replay_sha256={n:sha256(replay_dir/f'{n}.npz') for n in METHODS}, media='plot-only; independent playback offset unavailable', clips=[])
    stride = settings['stride_frames']
    if not isinstance(stride, int) or stride < 1 or settings['fps'] <= 0:
        raise ValueError('Stride must be a positive number of frames and fps must be positive')
    examples = select_examples(reference, keys)[:4]
    for category, selection in examples:
        key = selection['key']
        if key[0] not in settings['participants'] or key[1] not in settings['stimuli']:
            continue
        rows = aligned_trial(raw, meta, key, stride)
        times, waveform, truth, ages = zip(*rows, strict=True)
        cutoffs, truth = np.asarray(times), np.stack(truth)
        anchor = int(np.flatnonzero(cutoffs == key[2])[0])
        historical = selection['row']
        np.testing.assert_array_equal(truth[anchor,0], reference['b1']['now'][historical])
        np.testing.assert_array_equal(truth[anchor,1:], reference['b1']['target'][historical])
        data = dict(cutoffs_ms=cutoffs, truth=truth, lead_ms=LEADS,
                    target_ms=cutoffs[:,None]+np.r_[0, LEADS])
        results = {}
        for method, model in models.items():
            start = time.monotonic()
            pred = [infer_calibrated_window(model, w, meta['scale']) for w in waveform]
            latency = (time.monotonic()-start)/len(waveform)
            rec, future = map(np.stack, zip(*pred, strict=True))
            repeat = infer_calibrated_window(model, waveform[anchor], meta['scale'])
            for got, again in zip(pred[anchor], repeat, strict=True):
                np.testing.assert_array_equal(got, again)
            err = max(float(np.max(abs(rec[anchor]-reference[method]['rec'][historical]))),
                      float(np.max(abs(future[anchor]-reference[method]['future'][historical]))))
            if err > 1e-4:
                raise ValueError(f'Historical replay failed for {method}: {err}')
            data.update({method+'_rec':rec, method+'_future':future})
            results[method] = dict(anchor_max_error=err, mean_cpu_seconds=latency,
                                  metrics=score(rec, future, truth))
        np.savez_compressed(output/f'{category}.npz', **data)
        render(output, category, key, data, settings['modes'], settings['fps'])
        report['clips'].append(dict(category=category, key=key, count=len(rows),
                                    max_latest_source_age_ms=max(ages), methods=results))
        print(category, len(rows), flush=True)
    if not report['clips']:
        raise ValueError('No selected examples match the configured filter')
    report['sha256'] = {p.name:sha256(p) for p in sorted(output.iterdir())}
    (output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.out)

"""One fixed-traversal guarded H0 width pilot and paired inner-key replay."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from training import case_v2_causal_h0_h2 as h
from training import case_guarded_waveform as g
from training import convergence_pilot as p
from training.final_multiseed import detailed_metrics


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(width, seed, device):
    cfg = g.build_configuration('qsal', {'fold_root': 'raw_in_memory'}, SimpleNamespace(
        batch_size=8, epochs=3, clip=.5, lr=.0001, weight_decay=.0001, seed=seed, fold=1))
    cfg['qsal']['num_qubits'] = width
    model = g.make_waveform_model('qsal', g.to_namespace(cfg)).to(device)
    model.extractors.encoders['ecg'] = h.HistoryWaveformEncoder(
        model.extractors.encoders['ecg'], int(model.embedding_dim)).to(device)
    assert len(model.temporal_model.decoder.layers) == 4 and not model.history_enabled
    assert all(len(q.dev.wires) == width for q in (model.fusion.q_pqc, model.fusion.k_pqc, model.fusion.v_pqc))
    return model, torch.optim.AdamW(model.parameters(), lr=.0001, weight_decay=.0001), .5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    meta = json.loads((args.prepared / 'provenance.json').read_text())
    for name, ext in [('waveforms', 'npy'), ('supervision', 'npz')]:
        assert digest(args.prepared / f'{name}.{ext}') == meta[name + '_sha256']
    keys = meta['keys']
    assert len(set(map(tuple, keys))) == len(keys) == 800
    sup = dict(np.load(args.prepared / 'supervision.npz', allow_pickle=False))
    groups = sup['groups']
    assert np.array_equal(groups, [k[0] for k in keys]) and set(groups) == set(range(1, 26))
    fit = np.flatnonzero(groups >= 11)
    inner = np.flatnonzero((groups >= 6) & (groups <= 10))
    assert len(fit) == 480 and len(inner) == 160
    view = h.View(np.load(args.prepared / 'waveforms.npy', mmap_mode='r'), sup, meta['scale'], False)
    batch = p.to_device(next(iter(p.batches(view, fit[:8], 'case'))), p.DEVICE)
    for width in (4, 6, 8):
        model, opt, _ = build(width, 42, p.DEVICE)
        p.assert_optimizer_complete(model, opt)
        pred = p.predict(model, batch)
        sum(t.square().mean() for t in pred).backward()
        norms = {n: float(t.grad.norm()) for n, t in model.named_parameters()
                 if n.endswith(('.theta', '.phi'))}
        assert len(norms) == 6 and all(np.isfinite(v) and v > 0 for v in norms.values())
        sizes = {n: sum(t.numel() for t in m.parameters() if t.requires_grad)
                 for n, m in model.named_children()}
        h.json_out(args.out / f'smoke_{width}.json', dict(gradient_norms=norms, parameters=sizes))
        del model, opt, pred
    p.fit('case', 'qsal', 'direct', view, view, fit, inner, groups[fit], groups[inner], 1,
          args.out / '6q', seed=42, deadline=time.monotonic()+900, metric_fn=detailed_metrics,
          model_optimizer_fn=lambda domain, method, batch, device, info: build(6, 42, device))
    manifest = json.loads(Path('reports/case_v2_causal_h0_h2_v1/checkpoint_manifest.json').read_text())
    paths = {}
    for row in manifest:
        if row['condition'] == 'h0' and row['seed'] == 42:
            path = Path(row['path'])
            assert digest(path) == row['checkpoint_sha256']
            if row['method'] == 'qsal':
                assert row['epoch'] == 1
            paths[row['method']] = path
    paths['qsal6'] = args.out / '6q/best.pt'
    for name, path in paths.items():
        model = (build(6, 42, p.DEVICE) if name == 'qsal6' else
                 h.build(42, 'case', name, None, p.DEVICE, None))[0]
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
        start = time.monotonic()
        pred, truth = p.collect(view, inner, 'case', model)
        np.savez(args.out / f'{name}.npz', rec=pred[0], future=pred[1], now=truth[0],
                 target=truth[1], groups=groups[inner], indices=inner, seconds=time.monotonic()-start)


if __name__ == '__main__':
    main()

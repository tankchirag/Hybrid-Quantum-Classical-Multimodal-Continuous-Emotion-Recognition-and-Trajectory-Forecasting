"""Summarize paired inner predictions with participant-level resampling."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def measures(pred, truth):
    p, y = pred.astype(float), truth.astype(float)
    mse = np.mean((p-y)**2)
    denom = p.var()+y.var()+(p.mean()-y.mean())**2
    return np.sqrt(mse), 2*np.mean((p-p.mean())*(y-y.mean()))/denom if denom else np.nan


def summarize(run, prepared, output):
    output.mkdir(exist_ok=False)
    data = {n: dict(np.load(run / f'{n}.npz')) for n in ('b1', 'b2', 'b3', 'qsal', 'qsal6')}
    base = data['qsal']
    groups = base['groups']
    keys = json.loads((prepared / 'provenance.json').read_text())['keys']
    movement = np.sqrt(((base['target']-base['now'][:, None])**2).mean((1, 2)))
    order = np.argsort(movement, kind='stable')
    examples = [order[(len(order)-1)//2], order[-1]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    colors = ['#666666', '#af5900', '#4b8283', '#694299', '#ba386a']
    rows = []
    errors = {}
    for (name, d), color in zip(data.items(), colors, strict=True):
        assert all(np.array_equal(d[k], base[k]) for k in ('indices', 'now', 'target', 'groups'))
        rec, fut = d['rec'], d['future']
        level = (fut-d['target'])**2
        recerr = (rec-d['now'])**2
        errors[name] = np.array([recerr[groups==g].mean(0).sum()+level[groups==g].mean((0,1)).sum()
                                 for g in np.unique(groups)])
        for j, channel in enumerate(('valence', 'arousal')):
            for step in range(21):
                p = fut[:, step-1, j] if step else rec[:, j]
                y = d['target'][:, step-1, j] if step else d['now'][:, j]
                rmse, ccc = measures(p, y)
                hold_delta = np.mean((p-y)**2-(rec[:,j]-y)**2) if step else 0
                rows.append([name, channel, step/2, rmse, ccc, rmse*26225, hold_delta])
            for i, index in enumerate(examples):
                ax = axes[j, i]
                t = np.arange(21)/2
                if name == 'b1':
                    ax.plot(t, np.r_[d['now'][index,j], d['target'][index,:,j]], 'k.-', label='Observed')
                    ax.axvline(0, color='black', ls=':')
                    ax.axhline(base['rec'][index,j], color='#694299', ls=':', label='4Q hold')
                    key = keys[int(d['indices'][index])]
                    ax.set_title(f'{"Median" if i==0 else "Maximum"} motion · P{key[0]} {key[1]} · {key[2]} ms')
                    ax.set_ylabel(channel.capitalize())
                    ax.set_xlabel('Seconds from cutoff (past input 60 s)')
                ax.plot(t, np.r_[rec[index,j],fut[index,:,j]], color=color, label=name.upper(), lw=1.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='lower center', ncol=7)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(output / 'inner_trajectories.png', dpi=160)
    with (output / 'inner_leads.csv').open('x') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['method','channel','seconds','rmse','ccc','raw_joystick_rmse','mse_minus_own_hold'])
        writer.writerows(rows)
    diff = errors['qsal6']-errors['qsal']
    boot = np.random.default_rng(42).choice(diff, (10000,len(diff))).mean(1)
    result = dict(mean=float(diff.mean()), participants=diff.tolist(), interval=np.quantile(boot,[.025,.975]).tolist(),
                  example_keys=[keys[int(base['indices'][i])] for i in examples],
                  inference_seconds_for_160={n:float(d['seconds']) for n,d in data.items()})
    (output/'paired_width.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','prepared','output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summarize(args.run, args.prepared, args.output)

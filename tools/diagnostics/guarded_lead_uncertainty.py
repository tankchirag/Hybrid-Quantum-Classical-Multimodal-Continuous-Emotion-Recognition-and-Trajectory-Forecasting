"""Paired participant bootstrap for inner lead, displacement and own-hold errors."""
import argparse
import csv
from pathlib import Path
import numpy as np


def write(run, destination):
    reference = Path('reports/case_v2_causal_h0_h2_v1')
    old = {}
    for file in ('recognition_metrics.csv','forecast_horizons.csv'):
        for row in csv.DictReader((reference / file).open()):
            if (row['seed'],row['condition'],row['split'],row['evaluation']) == ('42','h0','inner','metrics'):
                old[row['method'],row['channel'],float(row.get('seconds',0))] = float(row['rmse'])
    draws = np.random.default_rng(42).integers(0,5,(10000,5))
    with destination.open('x') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['method','channel','seconds','rmse','rmse_lo','rmse_hi','ccc','ccc_lo','ccc_hi',
                         'own_hold_mse_delta','hold_delta_lo','hold_delta_hi','displacement_skill'])
        for name in ('b1','b2','b3','qsal','qsal6'):
            data = dict(np.load(run / f'{name}.npz'))
            ids = [np.flatnonzero(data['groups']==g) for g in np.unique(data['groups'])]
            assert len(ids)==5 and all(len(i)==32 for i in ids)
            for j,c in enumerate(('valence','arousal')):
                for k in range(21):
                    p = (data['future'][:,k-1,j] if k else data['rec'][:,j]).astype(float)
                    y = (data['target'][:,k-1,j] if k else data['now'][:,j]).astype(float)
                    rec,now = data['rec'][:,j],data['now'][:,j]
                    err = (p-y)**2
                    hold = err-(rec-y)**2
                    change = y-now
                    skill = 1-((p-rec-change)**2).mean()/(change**2).mean() if k else ''
                    stats = np.array([[x[idx].mean() for x in (err,hold,p,y,p*p,y*y,p*y)]
                                      for idx in ids])
                    def scores(a):
                        e,h,px,py,px2,py2,pxy = a.T
                        return np.sqrt(e),2*(pxy-px*py)/(px2+py2-2*px*py),h
                    point = scores(stats.mean(0))
                    boot = scores(stats[draws].mean(1))
                    if name!='qsal6':
                        assert abs(point[0]-old[name,c,k/2]) < 1e-4, (name,c,k,point[0])
                    writer.writerow([name,c,k/2,*[v for estimate, samples in zip(point,boot)
                                                  for v in (estimate,*np.quantile(samples,[.025,.975]))],skill])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write(args.run, args.output)

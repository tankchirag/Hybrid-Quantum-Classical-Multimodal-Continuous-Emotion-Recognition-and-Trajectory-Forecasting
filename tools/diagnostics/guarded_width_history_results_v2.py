"""Summarize paired exposed-inner evaluations; persist aggregate measures only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def write_csv(path, rows):
    with path.open('x') as stream:
        writer=csv.DictWriter(stream,rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def numbers(p,y):
    p,y=p.astype(float).ravel(),y.astype(float).ravel()
    cov=np.mean((p-p.mean())*(y-y.mean()))
    return dict(rmse=float(np.sqrt(np.mean((p-y)**2))),ccc=float(2*cov/(p.var()+y.var()+(p.mean()-y.mean())**2)),
                mae=float(abs(p-y).mean()),pearson=float(cov/(p.std()*y.std())) if p.std()*y.std()>0 else None)


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def summarize(root,out):
    out.mkdir(exist_ok=False)
    ledger,curves,metrics,aggregate=[],[],[],[]
    scores={}
    truth=None
    for folder in sorted([*root.glob('v2w*_*'),*root.glob('h_*_*_*')]):
        if not folder.is_dir():continue
        row=json.loads((folder/'receipt.json').read_text())
        sel=json.loads((folder/'selection.json').read_text())
        assert digest(folder/'best.pt')==sel['checkpoint_sha256']==row['sha256']
        assert sel['optimizer_registration']['complete']
        arm=row['arm']+str(row['factor'])
        seed=row['seed']
        data=dict(np.load(folder/'inner.npz'))
        ids=data['ids']
        groups=data['groups']
        targets=[data[k] for k in ('ids','groups','now','future')]
        if truth is None:truth=targets
        assert all(np.array_equal(a,b) for a,b in zip(targets,truth,strict=True))
        assert set(groups)==set(range(6,11)) and len(ids)==160
        ep=[json.loads((folder/f'epoch_{i:02}.json').read_text()) for i in range(4)]
        assert [len(r['steps']) for r in ep]==[0,60,60,60]
        for r in ep:
            e=r['evaluation']
            total=lambda s:sum(e[s][task][c]['mse'] for task in ('recognition','forecast') for c in ('valence','arousal'))
            curves.append(dict(arm=arm,seed=seed,epoch=r['epoch'],train_joint=total('train'),
                 inner_joint=total('held'),mean_batch_loss=np.mean([v['objective'] for v in r['steps']]) if r['steps'] else None,
                 seconds=r['seconds']))
        circuits=[v['update_to_weight'] for r in ep[1:] for k,v in r['components_first_update'].items()
                  if k in ('fusion.q_pqc','fusion.k_pqc','fusion.v_pqc')]
        if row['arm']=='width':assert len(circuits)==9 and min(circuits)>0
        ledger.append(dict(arm=arm,seed=seed,epoch=sel['epoch'],selected=sel['criterion'],final=ep[-1]['criterion'],
                      train_final=curves[-1]['train_joint'],updates=180,parameters=sel['parameter_count'],
                      module_parameters=row['parameters'],min_circuit_update_ratio=min(circuits) if circuits else None,
                      gpu=row['gpu'],peak_bytes=sel['gpu_peak_bytes'],epoch_seconds=sum(r['seconds'] for r in ep[1:]),
                      inference_seconds_160=row['seconds_160'],folder=folder.name,checkpoint=row['sha256'],
                      final_checkpoint_sha256=digest(folder/'model_03.pt')))
        now,future=data['now'],data['future']
        rec,forecast=data['rec'],data['forecast']
        recerr=(rec-now)**2
        ferr=(forecast-future)**2
        hold=(rec[:,None]-future)**2
        disp=(forecast-rec[:,None]-(future-now[:,None]))**2
        zero=(future-now[:,None])**2
        scores[arm,seed]=np.array([recerr[groups==g].mean(0).sum()+ferr[groups==g].mean((0,1)).sum() for g in range(6,11)])
        for j,c in enumerate(('V','A')):
            for k in range(21):
                p,y=(rec[:,j],now[:,j]) if not k else (forecast[:,k-1,j],future[:,k-1,j])
                metrics.append(dict(arm=arm,seed=seed,channel=c,seconds=k/2,**numbers(p,y),
                    own_hold_delta=(ferr[:,k-1,j]-hold[:,k-1,j]).mean() if k else None,
                    displacement_skill=1-disp[:,k-1,j].mean()/zero[:,k-1,j].mean() if k else None))
            aggregate.append(dict(arm=arm,seed=seed,channel=c,
                rec_rmse=numbers(rec[:,j],now[:,j])['rmse'],rec_ccc=numbers(rec[:,j],now[:,j])['ccc'],
                future_rmse=numbers(forecast[:,:,j],future[:,:,j])['rmse'],
                future_ccc=numbers(forecast[:,:,j],future[:,:,j])['ccc'],
                own_hold_delta=(ferr[:,:,j]-hold[:,:,j]).mean(),
                displacement_skill=1-disp[:,:,j].mean()/zero[:,:,j].mean(),
                zero_history_minus_active_joint=((data['zero_rec'][:,j]-now[:,j])**2-recerr[:,j]).mean()+
                    ((data['zero_forecast'][:,:,j]-future[:,:,j])**2-ferr[:,:,j]).mean()))
    assert len(ledger)==19
    draws=np.random.default_rng(42).integers(0,5,(10000,5))
    contrasts=[]
    for arm,base in [('width6','width4'),('width8','width4'),('width8','width6'),
                     ('ridge2','h00'),('ridge4','h00'),('ridge8','h00'),('neural4','h00'),
                     ('ridge2','ridge4'),('ridge8','ridge4'),('neural4','ridge4')]:
        seeds=sorted(s for a,s in scores if a==arm)
        diffs=np.stack([scores[arm,s]-scores[base,s] for s in seeds])
        pair=diffs.mean(0)
        lo,hi=np.quantile(pair[draws].mean(1),[.025,.975])
        contrasts.append(dict(arm=arm,base=base,mean=float(pair.mean()),lo=lo,hi=hi,
             seed_differences=diffs.mean(1).tolist(),participant_differences=pair.tolist()))
    for name,value in [('ledger',ledger),('paired',contrasts)]:
        (out/f'{name}.json').write_text(json.dumps(value,indent=2)+'\n')
    for name,rows in [('curves',curves),('leads',metrics),('aggregate',aggregate)]:
        write_csv(out/f'{name}.csv',rows)
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for arm in ('width4','width6','width8'):
        for ax,c in zip(axes[0],('V','A')):
            ax.plot(np.arange(1,21)/2,[np.mean([r['rmse'] for r in metrics if r['arm']==arm and
                r['channel']==c and r['seconds']==k/2]) for k in range(1,21)],label=arm)
            ax.set(xlabel='Forecast lead (s)',ylabel='Normalized RMSE',title={'V':'Valence','A':'Arousal'}[c])
        vals=[r for r in ledger if r['arm']==arm]
        axes[1,0].bar(arm,np.mean([v['epoch_seconds']/3 for v in vals]))
        axes[1,1].bar(arm,np.mean([v['peak_bytes']/2**30 for v in vals]))
    axes[0,0].legend()
    axes[1,0].set_ylabel('Mean epoch wall time (s), including scoring')
    axes[1,1].set_ylabel('Mean peak allocated GPU memory (GiB)')
    fig.savefig(out/'width_leads_cost.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    summarize(args.root,args.out)

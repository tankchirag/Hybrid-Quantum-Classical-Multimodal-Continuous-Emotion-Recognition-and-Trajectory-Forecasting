"""Render selected checkpoints on the two frozen GCA-10 inner examples."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(root,prepared,out):
    keys=json.loads((prepared/'provenance.json').read_text())['keys']
    examples=json.loads(Path('reports/guarded_width_v1/paired_width.json').read_text())['example_keys']
    fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    t=np.arange(21)/2
    for name in ('v2w4_42','v2w6_42','v2w8_42','h_h0_0_42','h_ridge_4_42','h_neural_4_42'):
        d=dict(np.load(root/name/'inner.npz'))
        for col,key in enumerate(examples):
            i=list(d['ids']).index(keys.index(key))
            for j,channel in enumerate(('Valence','Arousal')):
                ax=axes[j,col]
                if name=='v2w4_42':
                    ax.plot(t,np.r_[d['now'][i,j],d['future'][i,:,j]],'k.-',label='Observed')
                    ax.axhline(d['rec'][i,j],ls=':',label='4Q hold',color='gray')
                    ax.axvline(0,ls=':',color='gray')
                label={'v2w4_42':'4Q','v2w6_42':'6Q','v2w8_42':'8Q','h_h0_0_42':'B2 H0',
                       'h_ridge_4_42':'B2 ridge R4','h_neural_4_42':'B2 neural R4'}[name]
                ax.plot(t,np.r_[d['rec'][i,j],d['forecast'][i,:,j]],label=label)
                ax.set(xlabel='Seconds from cutoff',ylabel=channel,title=f'P{key[0]} {key[1]} · {key[2]} ms')
    axes[0,0].legend(fontsize=7,ncol=2)
    fig.savefig(out,dpi=150)


if __name__=='__main__':plot(*map(Path,sys.argv[1:]))

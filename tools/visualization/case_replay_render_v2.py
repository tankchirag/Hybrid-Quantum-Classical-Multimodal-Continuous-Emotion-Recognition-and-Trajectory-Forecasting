"""Render retrospective and advancing playback with distinct observation clocks."""
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

from tools.visualization.case_replay_v2 import COLORS, METHODS, reveal


def observations(times, truth):
    unique, index = np.unique(times, return_index=True)
    first = truth.reshape(-1, 2)[index]
    np.testing.assert_array_equal(first[np.searchsorted(unique,times)], truth)
    return unique, first


def render(output, category, key, data, modes, fps):
    cutoffs, truth = data['cutoffs_ms'], data['truth']
    observed, labels = observations(data['target_ms'], truth)
    anchor = int(np.flatnonzero(cutoffs == key[2])[0])
    offset = key[2]
    all_values = np.concatenate([labels, *[data[n+'_future'].reshape(-1,2) for n in METHODS],
                                 *[data[n+'_rec'] for n in METHODS]])
    limits = list(zip(all_values.min(0)-.025, all_values.max(0)+.025, strict=True))
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 7.2), dpi=100, layout='constrained')
    def draw(clock, row, retrospective):
        visible = np.ones(len(observed), bool) if retrospective else reveal(observed, clock)
        x = lambda t: (t-offset)/1000
        title = 'Retrospective evaluation' if retrospective else 'Causal replay · simulated time'
        fig.suptitle(f'{title}  |  {category.replace("_"," ")}  |  P{key[0]} · {key[1]}\n'
                     f'Acquisition cutoff {cutoffs[row]/1000:.3f} s  ·  60 s physiology prefix  ·  plot-only')
        for j, (ax, name) in enumerate(zip(axes, ('Valence','Arousal'), strict=True)):
            ax.clear()
            ax.axvspan(x(cutoffs[row]), x(cutoffs[row]+10000), color='#eff3f7')
            ax.axvline(x(cutoffs[row]), color='#444444', label='Current cutoff')
            ax.scatter(x(observed[visible]),labels[visible,j],s=13,color='black',zorder=4,label='Observed VA')
            future_x = x(data['target_ms'][row,1:])
            for method in METHODS:
                rec = data[method+'_rec'][row,j]
                color = COLORS[method]
                ax.scatter(x(cutoffs[row]),rec,color=color,s=32,zorder=5)
                ax.plot(future_x,data[method+'_future'][row,:,j],color=color,label=method.upper())
                ax.plot(future_x,np.full(20,rec),color=color,ls=':',alpha=.65,
                        label='Own-current hold (dotted)' if method=='b1' else None)
            ax.set(xlim=(x(observed.min())-.25,x(observed.max())+.25),ylim=limits[j],
                   ylabel=name+' (normalized)',xlabel='Seconds from example anchor')
            ax.grid(alpha=.22)
        axes[0].legend(loc='upper center', bbox_to_anchor=(.5,1.20),ncol=7,fontsize=8)
        fig.canvas.draw()

    draw(cutoffs[anchor], anchor, True)
    for extension in ('png','pdf'):
        fig.savefig(output/f'{category}.{extension}')
    for mode in modes:
        if mode not in ('causal','retrospective'):
            raise ValueError(f'Unknown mode {mode}')
        clocks = np.arange(cutoffs[0], observed[-1]+500,500) if mode=='causal' else cutoffs
        with imageio.get_writer(output/f'{category}_{mode}.mp4',fps=fps,codec='libx264',pixelformat='yuv420p') as writer:
            for clock in clocks:
                row = int(np.searchsorted(cutoffs,clock,side='right')-1)
                draw(clock,row,mode=='retrospective')
                writer.append_data(np.asarray(fig.canvas.buffer_rgba())[...,:3])
    plt.close(fig)

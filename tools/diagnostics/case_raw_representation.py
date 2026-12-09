"""Development-only CASE raw-clock audit and matched causal frame probes."""
import argparse
import csv
from pathlib import Path

import numpy as np

from tools.diagnostics.omg_expressive_information import json_out, ridge, sha
from tools.diagnostics.final_multiseed_results import aggregate_group_effects
from tools.diagnostics.omg_signal_probe import transition_errors
from training.final_multiseed import detailed_metrics

DEVELOPMENT = tuple(range(1,26))
MAIN = {f"{emotion}-{i}" for emotion in ("amusing","boring","relaxed","scary") for i in (1,2)}
SCALE = np.array([20,58.962,24,58.923,21.341,250,250,250])
OFFSET = np.array([-56,-115.09,-49.2,-115.01,-32.085,-500,-500,-500])


def allowed_raw(root, subject, stream):
    if subject not in DEVELOPMENT or type(subject) is not int:
        raise ValueError("Only development subjects 1–25 are allowed")
    paths = {"physiological":f"sub{subject}_DAQ.txt","annotations":f"sub{subject}_joystick.txt"}
    expected = root/"data"/"raw"/stream/paths[stream]
    actual = expected.resolve(strict=True)
    if actual != expected:
        raise ValueError("Raw alias is outside the canonical layout")
    return actual


def sequence_boundaries(order, durations, grid_ms):
    """Match f_labelData on the released regular grid, including endpoint rounding."""
    end = 0.
    for index,name in enumerate(order):
        start = 0. if index==0 else end+grid_ms
        expected = (end+durations[name])/grid_ms
        end = grid_ms*np.ceil(expected-.5)
        yield name,start,end


def frame_features(daq, ticks, start, max_age=10.):
    """Sample ends and native waveform descriptors over (tick−500 ms, tick]."""
    times = daq[:,0]
    starts = np.searchsorted(times,ticks-500,side="right")
    ends = np.searchsorted(times,ticks,side="right")
    scalar,wave,valid = [],[],[]
    for tick,left,right in zip(ticks,starts,ends,strict=True):
        ok = (right>left and tick-500>=start and times[left]>=start
              and 475<=right-left<=525 and tick-times[right-1]<=max_age
              and times[left]-(tick-500)<=max_age
              and np.diff(times[left:right]).max()<=max_age)
        valid.append(ok)
        if ok:
            x = daq[left:right,1:]*SCALE + OFFSET
            scalar.append(x[-1])
            wave.append(np.concatenate([x.mean(0),x.std(0),np.abs(np.diff(x,axis=0)).mean(0)]))
        else:
            scalar.append(np.zeros(8))
            wave.append(np.zeros(24))
    return np.array(scalar),np.array(wave),np.array(valid)


def history(x, *, centered=False):
    if centered:
        x = x - x[:20].mean(0)
    return np.concatenate([x[-1],x.mean(0),x[-20:].mean(0),x[-20:].std(0),
                           x[-10:].mean(0)-x[-20:-10].mean(0)])


def subject_data(root,subject,order,durations,guard=1000):
    paths = [allowed_raw(root,subject,s) for s in ("physiological","annotations")]
    daq, js = [np.loadtxt(p,ndmin=2) for p in paths]
    daq[:,0] *= 1000
    js[:,0] *= 1000
    for data,cols in ((daq,9),(js,3)):
        if data.shape[1]!=cols or not np.isfinite(data).all() or np.any(np.diff(data[:,0])<0):
            raise ValueError(f"Invalid CASE raw stream for development subject {subject}")
    phys_spans=list(sequence_boundaries(order,durations,1))
    js_spans=list(sequence_boundaries(order,durations,50))
    if [v for v,_,_ in phys_spans]!=order or set(order)&MAIN!=MAIN:
        raise ValueError("Incomplete nominal video schedule")
    rows=[]
    for (video,pstart,pend),(_,jstart,jend) in zip(phys_spans,js_spans,strict=True):
        if video not in MAIN:
            continue
        lo=max(pstart,jstart)+guard
        hi=min(pend,jend)-guard
        ticks=np.arange(np.ceil((lo+500)/500)*500,hi+1,500)
        scalar,wave,valid=frame_features(daq,ticks,lo)
        ji=np.searchsorted(js[:,0],ticks,side="right")-1
        label_valid=(ji>=0)&(js[ji,0]>=lo)&(ticks-js[ji,0]<=250)
        labels=js[ji,1:]/26225.
        for i in range(124,len(ticks)-20,10):
            if valid[i-124:i+1].all() and label_valid[i:i+21].all():
                rows.append(dict(group=subject,video=video,cutoff=int(ticks[i]),
                                 scalar=history(scalar[i-119:i+1]),wave=history(wave[i-119:i+1]),
                                 centered_scalar=history(scalar[i-119:i+1],centered=True),
                                 centered_wave=history(wave[i-119:i+1],centered=True),
                                 phase=(ticks[i]-pstart)/1000,
                                 early_scalar=history(scalar[i-124:i-4]),
                                 now=labels[i],future=labels[i+1:i+21]))
    pd, jd = np.diff(daq[:,0]), np.diff(js[:,0])
    aligned=[abs(a-b) for (_,_,a),(_,_,b) in zip(phys_spans,js_spans,strict=True)]
    audit={"participant":subject,"files_sha256":{p.name:sha(p) for p in paths},
           "counts":[len(daq),len(js)],"first_ms":[daq[0,0],js[0,0]],"last_ms":[daq[-1,0],js[-1,0]],
           "median_spacing_ms":[float(np.median(pd)),float(np.median(jd))],
           "max_gap_ms":[float(pd.max()),float(jd.max())],
           "nonpositive_intervals":[int((pd<=0).sum()),int((jd<=0).sum())],
           "max_nominal_grid_boundary_difference_ms":max(aligned),
           "daq_voltage_mean":daq[:,1:].mean(0).tolist(),"daq_voltage_sd":daq[:,1:].std(0).tolist(),
           "raw_joystick_bounds":[js[:,1:].min(0).tolist(),js[:,1:].max(0).tolist()],
           "diagnostic_windows":len(rows)}
    return rows,audit


def evaluate(rows,held_ids):
    group=np.array([r["group"] for r in rows])
    held=np.isin(group,held_ids)
    def block(k):
        return np.stack([r[k] for r in rows])
    now,future=block("now"),block("future")
    target=now[held],future[held]
    x,wave=block("scalar"),block("wave")
    def fit(x,z,y):
        return ridge(x[~held],y[~held],z[held],group[~held],alpha=100.)
    rec=fit(x,x,now)
    earlier=fit(x,block("early_scalar"),now)
    h=np.arange(1,21)[None,:,None]*.5
    basis=np.eye(len(MAIN))[np.array([sorted(MAIN).index(r["video"]) for r in rows])]
    phase=block("phase")[:,None]/120.
    phase=np.concatenate([basis,basis*phase,basis*phase**2],axis=1)
    augmented=np.concatenate([x,wave],axis=1)
    centered=block("centered_scalar")
    centered_augmented=np.column_stack([centered,block("centered_wave")])
    pred={"mean":(np.broadcast_to(now[~held].mean(0),target[0].shape),
                  np.broadcast_to(future[~held].mean((0,1)),target[1].shape)),
          "scalar":(rec,fit(x,x,future)),
          "wave_augmented":(fit(augmented,augmented,now),fit(augmented,augmented,future)),
          "centered_scalar":(fit(centered,centered,now),fit(centered,centered,future)),
          "centered_wave_augmented":(fit(centered_augmented,centered_augmented,now),
                                      fit(centered_augmented,centered_augmented,future)),
          "stimulus_phase":(fit(phase,phase,now),fit(phase,phase,future)),
          "predicted_current_persistence":(rec,np.broadcast_to(rec[:,None],target[1].shape)),
          "predicted_history_trend":(rec,np.clip(rec[:,None]+(rec-earlier)[:,None]*h/2.5,-1,1))}
    measures={k:detailed_metrics(v,target,group[held]) for k,v in pred.items()}
    paired={}
    for task in ("recognition","forecast","first_future_displacement"):
        paired[task]={ch:aggregate_group_effects(
            [measures["wave_augmented"][task][ch]["anonymous_group_mse"]],
            [measures["scalar"][task][ch]["anonymous_group_mse"]]) for ch in ("valence","arousal")}
    centered_pair={}
    for task in ("recognition","forecast","first_future_displacement"):
        centered_pair[task]={ch:aggregate_group_effects(
            [measures["centered_scalar"][task][ch]["anonymous_group_mse"]],
            [measures["scalar"][task][ch]["anonymous_group_mse"]]) for ch in ("valence","arousal")}
    return {"paired_centered_minus_raw_scalar":centered_pair,
            "fit_windows":int((~held).sum()),"held_windows":int(held.sum()),
            "held_ids":list(held_ids),"constant_future":int((target[1]==target[1][:,:1]).all((1,2)).sum()),
            "target_mean_fit_held":[now[~held].mean(0).tolist(),now[held].mean(0).tolist()],
            "target_sd_fit_held":[now[~held].std(0).tolist(),now[held].std(0).tolist()],
            "metrics":measures,"paired_wave_minus_scalar":paired,
            "direction_strata":{k:transition_errors(v,target) for k,v in pred.items()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve(strict=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    order=root/"metadata/seqs_order.txt"
    duration=root/"metadata/videos_duration.txt"
    seq=np.loadtxt(order,delimiter="\t",quotechar='"',skiprows=1,usecols=range(25),dtype=str)
    with duration.open(newline="") as stream:
        values={r["video_name"]:float(r["video_duration"]) for r in csv.DictReader(stream,delimiter="\t")}
    rows,audits=[],[]
    for subject in DEVELOPMENT:
        samples,audit=subject_data(root,subject,list(seq[:,subject-1]),values)
        print(subject,audit["diagnostic_windows"],flush=True)
        rows+=samples
        audits.append(audit)
    json_out(args.out,{"scope":"nominal alignment sensitivity, no independent onset markers",
                      "guard_ms":1000,"stride_ms":5000,"target_scale":"raw divided by 26225; past joystick sample",
                      "schedule_sha256":{p.name:sha(p) for p in (order,duration,*sorted((root/"scripts").glob("*.m")))},
                      "raw_audit":audits,
                      "fold1":evaluate(rows,range(1,6)),"second_fold":evaluate(rows,range(6,11))})


if __name__=="__main__":
    main()

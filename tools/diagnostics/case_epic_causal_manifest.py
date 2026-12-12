"""Audit recognition-only waveform eligibility for development CASE participants."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.diagnostics.case_raw_representation import DEVELOPMENT, MAIN, allowed_raw, sequence_boundaries
from training.case_guarded_waveform import support


def audit(root,out):
    out.mkdir()
    order=root/"metadata/seqs_order.txt"
    duration=root/"metadata/videos_duration.txt"
    with order.open() as stream:
        raw_header=stream.readline().split("\t",25)[:25]
        if [x.strip().strip('"') for x in raw_header]!=[f"seq_sub{i}" for i in DEVELOPMENT]:
            raise ValueError("Unexpected CASE schedule ordering")
    seq=np.loadtxt(order,delimiter="\t",quotechar='"',skiprows=1,usecols=range(25),dtype=str)
    with duration.open() as stream:
        durations={r["video_name"]:float(r["video_duration"]) for r in csv.DictReader(stream,delimiter="\t")}
    rows=[]
    checks=0
    digest=hashlib.sha256()
    for person in DEVELOPMENT:
        physiological=allowed_raw(root,person,"physiological")
        labels=allowed_raw(root,person,"annotations")
        phys=np.loadtxt(physiological)
        annotation=np.loadtxt(labels)
        if phys.shape[1]!=9 or annotation.shape[1]!=3 or not np.isfinite(phys).all():
            raise ValueError("Invalid CASE development stream")
        time, target=phys[:,0]*1000, annotation[:,0]*1000
        if not (np.all(np.diff(time)>0) and np.all(np.diff(target)>0)):
            raise ValueError("Unsorted CASE clocks")
        a=sequence_boundaries(seq[:,person-1],durations,1)
        b=sequence_boundaries(seq[:,person-1],durations,50)
        for (video,start,end),(label_video,ls,le) in zip(a,b,strict=True):
            if video!=label_video:
                raise ValueError("Inconsistent nominal clock schedule")
            if video not in MAIN:
                continue
            lo,hi=max(start,ls)+5000,min(end,le)-5000
            ticks=np.arange(np.ceil((lo+500)/500)*500,hi+1,500)
            idx,valid=support(time,ticks,lo)
            history_valid=np.r_[np.zeros(119,dtype=bool),
                                np.lib.stride_tricks.sliding_window_view(valid,120).all(1)]
            jj=np.searchsorted(target,ticks,side="right")-1
            label_valid=(jj>=0)&(target[jj]>=lo)&(ticks-target[jj]<=50)&np.isfinite(annotation[jj,1:]).all(1)
            eligible=np.flatnonzero(history_valid&label_valid)
            if person in (1,10,25):
                for i in (eligible[0],eligible[-1]):
                    end_index=np.searchsorted(time,ticks[i],side="right")
                    a_idx,a_valid=support(time[:end_index],ticks[i-119:i+1],lo)
                    assert a_valid.all() and np.array_equal(a_idx,idx[i-119:i+1])
                    assert target[jj[i]]<=ticks[i]
                    checks+=1
            for i in eligible:
                digest.update(f"{person},{video},{int(ticks[i])},{jj[i]}\n".encode())
            rows.append(dict(participant=person,clip=str(video),guarded_ticks=len(ticks),
                accepted=len(eligible),without_complete_past=int((~history_valid).sum()),
                rejected_label_after_history=int((history_valid&~label_valid).sum())))
        print("Audited development participant",person,flush=True)
    (out/"causal_audit_summary.json").write_text(json.dumps(dict(clips=rows,
        prefix_checks=checks,recognition_key_sha256=digest.hexdigest(),
        participants=list(DEVELOPMENT),emitted_tick_ms=500,maximum_label_age_ms=50,
        timing="nominal guard; no playback certification"),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    audit(args.raw.resolve(strict=True),args.out)

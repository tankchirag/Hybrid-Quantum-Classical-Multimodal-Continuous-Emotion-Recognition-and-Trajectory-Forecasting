"""Generate out-of-participant B2 recognition histories, without student labels at issue time."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from training.guarded_width_history_v2 import delayed, digest, h, load, p


def recognition(model, raw, center, sd):
    data = torch.from_numpy((raw-center)/sd).to(p.DEVICE)
    signals = {name:data[...,j] for j,name in enumerate(h.CHANNELS)}
    ecg = signals['ecg']
    signals['ecg'] = torch.cat((ecg,ecg.new_zeros((*ecg.shape[:-1],2))),dim=-1)
    output = model({'modalities':signals})
    return h.va_pair(output)[0]


def issue(model, windows, center, sd):
    # Disjoint ten-frame blocks. Last issue at frame 119 is scored as current only.
    shape = windows.shape
    blocks = windows.reshape(-1,10,500,8)
    with torch.inference_mode():
        current = torch.cat([recognition(model,b,center,sd).cpu() for b in np.array_split(
            blocks, max(1,(len(blocks)+31)//32))]).numpy().reshape(shape[0],12,2)
    return delayed(current[:,:11]),current[:,-1]


def main(args):
    meta,wave,sup,fit,inner = load(args.prepared)
    groups = sup['groups']
    args.out.mkdir(exist_ok=False)
    history = np.zeros((len(groups),120,2),np.float32)
    current = np.zeros((len(groups),2),np.float32)
    assigned = np.zeros(len(groups),int)
    records = []
    ridge_models = json.loads((args.prepared/'teacher_models.json').read_text())
    for fold,excluded in enumerate([*np.array_split(np.arange(11,26),5),np.arange(6,11)]):
        train = fit[~np.isin(groups[fit],excluded)]
        score = np.flatnonzero(np.isin(groups,excluded))
        assert not set(groups[train]) & set(groups[score])
        assert set(ridge_models[fold]['fit_groups'])==set(groups[train])
        assert np.all(sup['teacher_ids'][score]==fold)
        endpoint = np.stack([wave[i,-10:,-1,:] for i in train])
        center = endpoint.mean((0,1),dtype=np.float64).astype(np.float32)
        sd = endpoint.std((0,1),dtype=np.float64).clip(1e-6).astype(np.float32)
        torch.manual_seed(42)
        model,opt,clip = h.build(42,'case','b2',None,p.DEVICE,None)
        losses=[]
        for epoch in range(2):
            model.train()
            ids = np.random.default_rng(42+epoch).permutation(train)
            loss_sum=0.
            for start in range(0,len(ids),8):
                idx = ids[start:start+8]
                pred = recognition(model,wave[idx,-10:],center,sd)
                target = torch.from_numpy(sup['now'][idx]).to(p.DEVICE)
                assert pred.shape==target.shape
                loss=(pred-target).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
                opt.step()
                loss_sum+=loss.item()*len(idx)
            losses.append(loss_sum/len(ids))
        path=args.out/f'fold_{fold}.pt'
        torch.save(dict(model=model.state_dict(),center=center.tolist(),sd=sd.tolist()),path)
        model.eval()
        for start in range(0,len(score),8):
            idx=score[start:start+8]
            history[idx],current[idx]=issue(model,wave[idx],center,sd)
        assigned[score]+=1
        idx=score[0]
        changed=wave[idx:idx+1].copy()
        changed[:,60:]+=100
        alt,_=issue(model,changed,center,sd)
        np.testing.assert_allclose(alt[0,:70],history[idx,:70],atol=2e-5,rtol=1e-4)
        # Reconstruct the historical ridge independently from calibrated samples.
        rm=ridge_models[fold]
        features=h.waveform_features(wave[idx],10)
        values=features@np.asarray(rm['coefficients'])+rm['intercept']
        replay=delayed(values[0:110:10])
        np.testing.assert_allclose(replay,delayed(sup['predicted'][idx,10::10]),atol=3e-4,rtol=1e-3)
        records.append(dict(fold=fold,fit=sorted(map(int,set(groups[train]))),score=excluded.tolist(),
                     updates=2*len(train)//8,recognition_train_mse=losses,
                     checkpoint_sha256=digest(path),prefix_max_difference=float(abs(alt[0,:70]-history[idx,:70]).max())))
    assert np.all(assigned[np.r_[fit,inner]]==1) and not assigned[groups<=5].any()
    cache=args.out/'histories.npz'
    np.savez(cache,history=history,current=current,assigned=assigned)
    h.json_out(args.out/'receipt.json',dict(sha256=digest(cache),folds=records,
        inner={family:{c:h.metric(pred[inner,j],sup['now'][inner,j]) for j,c in enumerate(('valence','arousal'))}
               for family,pred in [('ridge',sup['teacher_current']),('b2',current)]}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('out','prepared'):
        parser.add_argument('--'+name,required=True,type=Path)
    torch.set_num_threads(1)
    main(parser.parse_args())

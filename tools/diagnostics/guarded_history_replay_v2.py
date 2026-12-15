"""Reissue held histories directly from measured physiology and checkpoint weights."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from training.guarded_width_history_v2 import delayed,digest,h,load,p,student
from training.guarded_b2_teacher_v2 import issue


def verify(root,prepared):
    meta,wave,sup,_,inner=load(prepared)
    p.DEVICE=torch.device('cpu')
    torch.set_num_threads(1)
    teacher_dir=root/'teachers'
    tr=json.loads((teacher_dir/'receipt.json').read_text())
    assert digest(teacher_dir/'fold_5.pt')==tr['folds'][5]['checkpoint_sha256']
    ck=torch.load(teacher_dir/'fold_5.pt',weights_only=True,map_location='cpu')
    teacher=h.build(42,'case','b2',None,p.DEVICE,None)[0]
    teacher.load_state_dict(ck['model'])
    teacher.eval()
    ridge=json.loads((prepared/'teacher_models.json').read_text())[-1]
    neural=np.load(teacher_dir/'histories.npz')['history']
    examples=inner[::32]
    assert len(set(sup['groups'][examples]))==5
    output=[]
    for arm in sorted(root.glob('h_*')):
        if not arm.is_dir():continue
        row=json.loads((arm/'receipt.json').read_text())
        if row['arm']=='h0':continue
        model=student('b2',row['seed'],row['factor'],p.DEVICE)[0]
        assert digest(arm/'best.pt')==row['sha256']
        model.load_state_dict(torch.load(arm/'best.pt',weights_only=True,map_location='cpu')['model'])
        model.eval()
        saved=np.load(arm/'inner.npz')
        e=[]
        for i in examples:
            if row['arm']=='ridge':
                features=h.waveform_features(wave[i],10)
                values=features@np.asarray(ridge['coefficients'])+ridge['intercept']
                history=delayed(values[:110:10])
                cached=delayed(sup['predicted'][i,10::10])
            else:
                history=issue(teacher,wave[i:i+1],np.asarray(ck['center'],np.float32),
                              np.asarray(ck['sd'],np.float32))[0][0]
                cached=neural[i]
            np.testing.assert_allclose(history,cached,atol=.0003,rtol=.001)
            signals=h.signal_tensors(wave[i],*map(lambda a:np.asarray(a,np.float32),meta['scale']),history)
            with torch.inference_mode():
                pred=h.va_pair(model({'modalities':{k:v[None] for k,v in signals.items()}}))
            j=list(saved['ids']).index(i)
            err=max(float(abs(t.numpy()[0]-saved[k][j]).max()) for t,k in zip(pred,('rec','forecast')))
            assert err<.0005,(arm,i,err)
            e.append(err)
        output.append(dict(arm=arm.name,keys=len(e),max_prediction_error=max(e)))
    assert len(output)==8
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prepared','out'):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    h.json_out(args.out,verify(args.root,args.prepared))

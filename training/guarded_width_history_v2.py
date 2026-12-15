"""Matched guarded H0 width and causal B2 history development experiments."""
import argparse
import json
from pathlib import Path
import time
from types import MethodType

import numpy as np
import torch
from torch import nn

from models.history.encoder import HistoryEncoder
from tools.diagnostics.guarded_width_pilot import build, digest, h, p
from training.final_multiseed import detailed_metrics


def accelerated(self, angles):
    # Wire zero is the most significant computational basis bit.
    q = self.num_qubits
    flat = angles.reshape(-1,q)
    n = len(flat)
    basis = torch.arange(2**q,device=flat.device)
    state = (basis==0).to(torch.complex64).expand(n,-1)
    def rotate(state,wire,angle,axis):
        pair=state.reshape(n,-1,2,2**(q-wire-1))
        a,b=pair.unbind(2)
        half=angle.reshape(-1,1,1)*.5
        if axis=='y':
            c,s=half.cos(),half.sin()
            out=torch.stack((c*a-s*b,s*a+c*b),2)
        else:
            phase=torch.polar(torch.ones_like(half),half)
            out=torch.stack((phase.conj()*a,phase*b),2)
        return out.reshape(n,-1)
    perm=basis
    for wire in reversed(range(q)):
        target=(wire+1)%q
        perm=perm^(((perm>>(q-wire-1))&1)<<(q-target-1))
    for wire in range(q):
        state=rotate(state,wire,flat[:,wire],'y')
    for layer in range(self.depth):
        for wire in range(q):
            state=rotate(state,wire,flat[:,wire],'y')
            state=rotate(state,wire,self.phi[layer,wire],'z')
            state=rotate(state,wire,self.theta[layer,wire],'y')
        state=state[:,perm]
    signs=torch.stack([1-2*((basis>>(q-wire-1))&1) for wire in range(q)],1)
    return (state.abs().square()@signs.to(flat.dtype)).reshape_as(angles)


def width_model(q, seed, device):
    torch.manual_seed(seed)
    anchor = build(4, seed, device)[0]
    torch.manual_seed(seed)
    model, opt, clip = build(q, seed, device)
    source = dict(anchor.named_parameters())
    with torch.no_grad():
        for name, value in model.named_parameters():
            if source[name].shape == value.shape:
                value.copy_(source[name])
                assert torch.equal(value, source[name])
    for circuit in (model.fusion.q_pqc, model.fusion.k_pqc, model.fusion.v_pqc):
        x = torch.linspace(-1, 1, 3*q, device=device).reshape(3,1,q).requires_grad_()
        expected = circuit(x)
        actual = accelerated(circuit,x)
        grads = (x,circuit.theta,circuit.phi)
        for a,b in zip((expected,*torch.autograd.grad(expected.sum(),grads)),
                       (actual,*torch.autograd.grad(actual.sum(),grads)),strict=True):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-5)
        circuit.forward = MethodType(accelerated,circuit)
    return model,opt,clip


class RecurrentHistory(nn.Module):
    def __init__(self, encoder, width, embedding):
        super().__init__()
        self.waveform = encoder
        self.project = nn.Linear(2,width,bias=False)
        self.history_encoder = HistoryEncoder(width,2,dropout=0,history_dropout=0)
        self.output = nn.Linear(width,embedding,bias=False)

    def forward(self,x):
        waveform = self.waveform(x[..., :500])
        state = self.history_encoder(self.project(x[..., 500:]))
        return waveform + self.output(state)[:,None]


def student(method, seed, ratio, device):
    torch.manual_seed(seed)
    model,opt,clip = h.build(seed,'case',method,None,device,None)
    if ratio:
        module = model.extractors.encoders['ecg']
        model.extractors.encoders['ecg'] = RecurrentHistory(
            module.waveform,256//ratio,model.embedding_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
    return model,opt,clip


def delayed(values):
    """Issue at ends of frames 9,19,...,109 and deliver in the following frame."""
    assert values.shape[-2:] == (11,2)
    result = np.zeros((*values.shape[:-2],120,2),np.float32)
    result[...,10:,:] = np.repeat(values,10,axis=-2)
    return result


def load(prepared):
    meta = json.loads((prepared/'provenance.json').read_text())
    for name,ext in [('waveforms','npy'),('supervision','npz'),('teacher','json')]:
        path = prepared/('teacher_models.json' if name=='teacher' else f'{name}.{ext}')
        assert digest(path)==meta[name+'_sha256']
    wave = np.load(prepared/'waveforms.npy',mmap_mode='r')
    sup = dict(np.load(prepared/'supervision.npz',allow_pickle=False))
    groups = sup['groups']
    assert np.array_equal(groups,[k[0] for k in meta['keys']])
    assert len(set(map(tuple,meta['keys'])))==800 and set(groups)==set(range(1,26))
    return meta,wave,sup,np.flatnonzero(groups>=11),np.flatnonzero((groups>=6)&(groups<=10))


def fit(args):
    meta,wave,sup,fit_ids,inner = load(args.prepared)
    seed,arm = args.seed,args.arm
    use_history = arm in ('ridge','neural')
    if arm=='ridge':
        sup['predicted'] = delayed(sup['predicted'][:,10::10])
    if arm=='neural':
        cache = args.teacher/'histories.npz'
        assert digest(cache)==json.loads((args.teacher/'receipt.json').read_text())['sha256']
        sup['predicted'] = np.load(cache)['history']
    view = h.View(wave,sup,meta['scale'],use_history)
    def factory(domain,method,batch,device,info):
        if arm=='width':
            return width_model(args.factor,seed,device)
        return student('b2',seed,args.factor if use_history else 0,device)
    groups = sup['groups']
    method = 'qsal' if arm=='width' else 'b2'
    p.fit('case',method,'direct',view,view,fit_ids,inner,groups[fit_ids],groups[inner],3,
          args.out,seed=seed,deadline=time.monotonic()+3450,metric_fn=detailed_metrics,
          model_optimizer_fn=factory,archive_epoch_weights={3})
    model = factory(None,None,None,p.DEVICE,None)[0]
    ckpt = args.out/'best.pt'
    assert digest(ckpt)==json.loads((args.out/'selection.json').read_text())['checkpoint_sha256']
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['model'])
    started = time.monotonic()
    pred,truth = p.collect(view,inner,'case',model)
    seconds = time.monotonic()-started
    blocked = p.collect(h.View(wave,sup,meta['scale'],False),inner,'case',model)[0] if use_history else pred
    np.savez(args.out/'inner.npz',rec=pred[0],forecast=pred[1],now=truth[0],future=truth[1],
             zero_rec=blocked[0],zero_forecast=blocked[1],ids=inner,groups=groups[inner])
    h.json_out(args.out/'receipt.json',dict(arm=arm,factor=args.factor,seed=seed,
        sha256=digest(ckpt),seconds_160=seconds,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        parameters={n:sum(t.numel() for t in m.parameters()) for n,m in model.named_children()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ('prepared','out','teacher'):
        parser.add_argument('--'+n,type=Path,required=n!='teacher')
    parser.add_argument('--arm',choices=('width','h0','ridge','neural'),required=True)
    parser.add_argument('--factor',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True)
    torch.set_num_threads(1)
    fit(parser.parse_args())

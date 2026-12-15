"""Count executed Linear and Conv1d MACs for one synthetic H0 input."""
import json
from pathlib import Path
import sys
import time

import torch
from tools.diagnostics.guarded_width_pilot import build, h, p


def measure(name):
    model = (build(int(name),42,'cpu') if name.isdigit() else h.build(42,'case',name,None,'cpu',None))[0]
    model.eval()
    counts = {}
    hooks = []
    def hook(module, inputs, output):
        width = module.weight[0].numel()
        counts[type(module).__name__] = counts.get(type(module).__name__, 0) + output.numel()*width
    for module in model.modules():
        if isinstance(module,(torch.nn.Linear,torch.nn.Conv1d)):
            hooks.append(module.register_forward_hook(hook))
    data = {n:torch.zeros(1,120,502 if n=='ecg' else 500) for n in h.CHANNELS}
    with torch.no_grad():
        start = time.monotonic()
        model({'modalities':data,'continuous_labels':{},'discrete_labels':{}})
        elapsed = time.monotonic()-start
    for handle in hooks:
        handle.remove()
    return dict(parameters={n:sum(t.numel() for t in m.parameters() if t.requires_grad)
                            for n,m in model.named_children()}, partial_macs=counts,
                single_cpu_forward_seconds=elapsed)


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = {n:measure(n) for n in ('b1','b2','b3','4','6','8')}
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')

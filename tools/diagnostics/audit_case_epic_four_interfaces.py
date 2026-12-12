"""Measure shared and method-specific structure before CASE training."""
import argparse
import json
from pathlib import Path

import torch

from training.case_guarded_waveform import build
from training.train_case_four_method_cv import check_registration


def summarize():
    record={}
    for method in ("b1","b2","b3","qsal"):
        torch.manual_seed(42)
        model,opt,_=build(42,"case",method,None,torch.device("cpu"),None)
        current={}
        for name,sub in (("waveform_encoders",model.extractors.encoders),
                         ("temporal_core",model.temporal_model),
                         ("recognition_head",model.recognition_head),
                         ("fusion",model.fusion)):
            current[name]={"module":type(sub).__name__,"weights":{n:list(p.shape) for n,p in sub.named_parameters()},
                           "parameter_count":sum(p.numel() for p in sub.parameters())}
        current["registered_tensors"]=check_registration(model,opt)
        current["tokenizer"]=type(getattr(model,"tokenizer",None)).__name__
        current["total_parameters"]=sum(p.numel() for p in model.parameters())
        record[method]=current
    for name in ("waveform_encoders","recognition_head"):
        assert all(record[m][name]==record["b2"][name] for m in record),name
    return record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    with args.out.open("x") as stream:
        json.dump(summarize(),stream,indent=2)
        stream.write("\n")

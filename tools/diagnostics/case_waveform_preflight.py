"""Read-only production wrapper smoke on historical CASE-V2 development windows."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from datasets.loaders.collate import collate
from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset
from models.wrappers.case_waveform_interface import make_waveform_model
from tools.diagnostics.omg_expressive_information import json_out, sha
from training.base_training_script import to_namespace
from training.convergence_smoke import model_inputs
from training.omg_optimizer_safety import assert_optimizer_complete
from training.train_case_four_method_cv import build_configuration, validate_batch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    examples={}
    for split in ("train","validation"):
        ds=CaseV2IndexedDataset(args.root,split)
        example=collate([ds[0]])
        examples[split]=example
    config=SimpleNamespace(batch_size=1,epochs=3,clip=.5,lr=.0001,weight_decay=.0001,seed=42,fold=1)
    results={}
    for method in ("b1","b2","b3","qsal"):
        torch.manual_seed(42)
        model=make_waveform_model(method,to_namespace(build_configuration(method,{"fold_root":"unused"},config)))
        model.eval()
        opt=torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
        with torch.inference_mode():
            for batch in examples.values():
                validate_batch(batch,model(model_inputs(batch)),torch)
        results[method]={"parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
                         "optimizer":assert_optimizer_complete(model,opt)}
    json_out(args.out,{"representation":"historical retrospective B,T,500 per channel",
                       "window_counts_checked":{"train":1,"validation":1},"models":results,
                       "manifests":{p.name:sha(p) for p in (
                         args.root/"processed_v2/manifests/fold1_train.csv",
                         args.root/"processed_v2/manifests/fold1_validation.csv")}})


if __name__=="__main__":
    main()

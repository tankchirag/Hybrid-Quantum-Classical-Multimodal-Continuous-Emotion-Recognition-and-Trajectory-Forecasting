"""Small CPU integration checks with strictly training-partition windows."""
import argparse
import io
from pathlib import Path

import torch
import yaml

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from evaluation.evaluate_omg_checkpoints import MODELS
from tools.diagnostics.omg_expressive_information import MODS, json_out
from training.omg_production_remediation import config_for, forward, make_loader, materialize


def contracts(method,cfg,batch,arm):
    model, _, _ = materialize(method,cfg,batch,arm)
    model.eval()
    observed = dict(batch)
    observed["modality_masks"] = {m:batch["modality_masks"][m].clone() for m in MODS}
    for i,m in enumerate(MODS):
        # Exercise every branch even when the real batch has 100% observed audio.
        observed["modality_masks"][m][:,i] = False
    perturbed = dict(observed)
    perturbed["modalities"] = {m:torch.where(observed["modality_masks"][m][...,None],batch["modalities"][m],
                                             torch.full_like(batch["modalities"][m],99.)) for m in MODS}
    buffer = io.BytesIO()
    torch.save({"model":model.state_dict()},buffer)
    buffer.seek(0)
    clone, _, _ = materialize(method,cfg,batch,arm)
    clone.load_state_dict(torch.load(buffer,map_location="cpu",weights_only=True)["model"],strict=True)
    clone.eval()
    with torch.inference_mode():
        pred = forward(model,observed)
        for actual, expected, restored in zip(forward(model,perturbed),pred,forward(clone,observed),strict=True):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            torch.testing.assert_close(restored,expected,rtol=0,atol=0)
        if arm == "residual":
            torch.testing.assert_close(pred[1],pred[0][:,None].expand_as(pred[1]),rtol=0,atol=0)
    return {"architecture":method,"arm":arm,"forced_missing_per_modality":True,
            "masked_value_invariance":True,"strict_weights_only_in_memory_round_trip":True,
            "residual_initial_equals_recognition_hold":True if arm == "residual" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config-root","window-dir","recipe","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ds = OMGNativeVAWindowDataset(args.window_dir,"train",verify_other_development_payloads=False)
    batch = next(iter(make_loader(ds,[0,1],2)))
    recipe = yaml.safe_load(args.recipe.read_text())
    rows = []
    for method,arm in [(m,"direct") for m in MODELS]+[("b2","residual"),("b2","zero_mask")]:
        torch.manual_seed(recipe["seed"])
        cfg,_ = config_for(args.config_root,method,arm,recipe)
        rows.append(contracts(method,cfg,batch,arm))
    json_out(args.output,rows)


if __name__ == "__main__":
    main()

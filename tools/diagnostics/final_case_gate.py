"""Require a complete, verified OMG execution before the authorized CASE Fold 1 stage."""
import argparse
from pathlib import Path

from tools.diagnostics.omg_expressive_information import json_out, read_json
from training.convergence_pilot import METHODS


def verify(private):
    inputs=read_json(private/"inputs.json")
    if inputs["domain"]!="omg" or read_json(private/"complete.json")!={"runs":12}:
        raise ValueError("OMG stage did not finish")
    counts={"b1":7844804,"b2":7860804,"b3":7729680,"qsal":7788497}
    for seed in (42,43,44):
        for method in METHODS:
            arm=private/f"omg_{method}_direct_{seed}"
            data=read_json(arm/"selection.json")
            if data["parameter_count"]!=counts[method] or not data["optimizer_registration"]["complete"]:
                raise ValueError(f"{arm.name}: production parameter or optimizer mismatch")
            if not (arm/"best.pt").is_file() or data["gpu_peak_bytes"]>=20*2**30:
                raise ValueError(f"{arm.name}: checkpoint or memory gate failed")
            if not (arm/"epoch_12.json").is_file():
                raise ValueError(f"{arm.name}: sustained epoch budget incomplete")
    return {"omg_completed":12,"parameter_counts":counts,"case_fold":1}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("omg",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    json_out(args.out,verify(args.omg))


if __name__=="__main__":
    main()

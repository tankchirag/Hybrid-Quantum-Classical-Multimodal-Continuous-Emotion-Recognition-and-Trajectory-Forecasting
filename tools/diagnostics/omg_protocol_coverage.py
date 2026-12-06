"""Native ownership for training-source pilots and PCHIP coverage-only sensitivity."""
import argparse
from pathlib import Path

import numpy as np

from datasets.preprocessing.omg.matched_pchip_protocol import reconstruct
from tools.diagnostics.omg_expressive_information import (
    json_out, load_data, read_json, read_rows, safe_path, sha, utterance_owners, verify_partitions,
)


def metadata_inputs(root, windows):
    summary = read_json(windows / "summary.json")
    config = read_json(windows / "effective_config.json")["effective_configuration"]
    manifest = windows / "window_manifest.csv"
    paths = {k:safe_path(root,v) for k,v in config["inputs"].items()}
    keys = {"cache_manifest":"cache_manifest", "source_split_candidate":"source_split_candidate",
            "eligibility_csv":"eligibility", "enriched_csv":"enriched"}
    hashes = {keys[k]:sha(p) for k,p in paths.items()}
    manifest_hash = sha(manifest)
    if hashes != summary["input_sha256"] or manifest_hash != summary["window_manifest_sha256"]:
        raise ValueError("Frozen OMG target/cache provenance mismatch")
    rows = read_rows(manifest)
    verify_partitions(rows)
    cache_rows = read_rows(paths["cache_manifest"])
    verify_partitions(cache_rows)
    cache = {(r["source_id"],r["sequence_id"]):r for r in cache_rows}
    spans = {}
    for row in read_rows(paths["enriched_csv"]):
        if row["partition"] not in ("train", "validation"):
            raise ValueError("Unexpected official/held-out metadata partition")
        if row["partition"] == "train":
            pair = row["source_id"],row["sequence_id"]
            spans.setdefault(pair,[]).append({
                "sample_id":row["sample_id"], "start":float(row["start_time"]), "end":float(row["end_time"]),
                "source_id":pair[0], "sequence_id":pair[1],
            })
    return rows, cache, spans, {"input_sha256":hashes,"window_manifest_sha256":manifest_hash,
                               "targets":"native 2 Hz retrospective utterance EWE", "history_steps":10,
                               "forecast_steps":10,"seconds_per_step":.5}


def native_owners(root, windows):
    """Build evaluation labels for the training partition only; do not dereference outer shards."""
    rows,cache,grouped,provenance = metadata_inputs(root,windows)
    result = {}
    for row in rows:
        if row["partition"] != "train":
            continue
        pair = row["source_id"],row["sequence_id"]
        matching = cache[pair]
        if matching["partition"] != "train" or matching["cache_sha256"] != row["source_cache_sha256"]:
            raise ValueError("Training sequence does not match frozen cache")
        included = set(matching["utterance_sample_ids"].split(";"))
        spans = [u for u in grouped[pair] if u["sample_id"] in included]
        if len(spans) != len(included):
            raise ValueError("Incomplete utterance membership")
        path = safe_path(windows,row["npz_path"])
        if sha(path) != row["npz_sha256"]:
            raise ValueError("Unexpected training window bytes")
        with np.load(path,allow_pickle=False) as d:
            clock = np.concatenate([d["history_timestamps"],d["future_timestamps"]],1)
            owners = utterance_owners(clock,spans)
            for i,(start,cutoff) in enumerate(zip(d["start_indices"],d["cutoff_times"],strict=True)):
                key = (*pair,int(start),float(cutoff))
                if key in result:
                    raise ValueError("Duplicate training window identity")
                result[key] = owners[i]
    return result,provenance


def scored_support(t, utterances, values, valid):
    """Count support within one reconstruction segment without spanning barriers."""
    start = np.array([u["start"] for u in utterances])
    end = np.array([u["end"] for u in utterances])
    gaps = start[1:] - end[:-1]
    barriers = (gaps > .5+1e-9) | (gaps < -1e-9) | ~valid[:-1] | ~valid[1:]
    same = np.zeros(len(t),bool)
    for indices in np.split(np.arange(len(start)),np.flatnonzero(barriers)+1):
        if len(indices) >= 2:
            mid = (start[indices]+end[indices])/2
            same |= (t[:, 9] >= mid[0]) & (t[:, -1] <= mid[-1])
    y = reconstruct(t,utterances,values,valid=valid).values
    strict = np.isfinite(y).all((1,2))
    score_only = same & np.isfinite(y[:,9:]).all((1,2))
    return y,strict,score_only


def audit(root, windows):
    _,_,grouped,provenance = metadata_inputs(root,windows)
    totals = {s:{"native":[0,set(),[]],"whole_window":[0,set(),[]],"scored_ticks_only":[0,set(),[]]}
              for s in ("train","validation")}
    def observe(part,pair,t,utterances,labels,archive):
        included = {u["sample_id"] for u in utterances}
        all_spans = sorted(grouped[pair],key=lambda u:(u["start"],u["end"],u["sample_id"]))
        valid = np.array([u["sample_id"] in included for u in all_spans])
        values = [labels[u["sample_id"]][2:] if keep else [np.nan,np.nan]
                  for u,keep in zip(all_spans,valid,strict=True)]
        y,strict,score_only = scored_support(t,all_spans,values,valid)
        for key,mask,trajectory in (
            ("native", np.ones(len(t),bool), archive["forecast_targets"]),
            ("whole_window",strict,y[:,10:]), ("scored_ticks_only",score_only,y[:,10:])):
            entry = totals[part][key]
            entry[0] += int(mask.sum())
            if mask.any():
                entry[1].add(pair[0])
                entry[2].append(np.abs(np.diff(trajectory[mask],axis=1)))
    load_data(root,windows,observe=observe)
    summary = {part:{policy:{"windows":n,"sources":len(sources),
                            "mean_abs_adjacent_change_va":np.concatenate(motion).mean((0,1)).tolist() if motion else None}
                     for policy,(n,sources,motion) in results.items()} for part,results in totals.items()}
    return {**provenance,"maximum_pause_seconds":.5,
            "scored_ticks_only":"cutoff recognition plus ten future ticks in one valid midpoint segment; no history supervision is used",
            "coverage":summary,"used_for_model_comparisons":False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root","window-dir","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    json_out(args.out,audit(args.dataset_root,args.window_dir))


if __name__ == "__main__":
    main()

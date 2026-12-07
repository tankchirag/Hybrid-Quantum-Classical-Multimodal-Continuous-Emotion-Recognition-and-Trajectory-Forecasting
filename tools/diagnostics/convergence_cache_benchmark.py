"""Measure bounded decoded caching on identical native development rows."""
import argparse
import hashlib
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from tools.diagnostics.omg_expressive_information import json_out


def trial(dataset, rows):
    digest = hashlib.sha256()
    start = time.perf_counter()
    with patch("numpy.load",wraps=np.load) as load:
        for i in rows:
            item = dataset[int(i)]
            digest.update(repr(sorted(item["metadata"].items())).encode())
            for block in ("inputs","targets"):
                for key,value in sorted(item[block].items()):
                    digest.update(key.encode())
                    digest.update(value.numpy().tobytes())
        decoded = load.call_count
    return {"wall_seconds":time.perf_counter()-start,"decoded_shard_reads":decoded,
            "resident_decoded_shards":len(dataset._file_cache),
            "resident_numpy_bytes":sum(value.nbytes for shard in dataset._file_cache.values() for value in shard.values()),
            "ordered_item_fingerprint_sha256":digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = {}
    for cap in (1,64):
        ds = OMGNativeVAWindowDataset(args.windows,"train",verify_other_development_payloads=False,
                                      decoded_cache_shards=cap)
        rows = np.random.default_rng(42).choice(len(ds),size=160,replace=False)
        # Revisit the actual same windows after the first pass, without changing sample order.
        results[str(cap)] = [trial(ds,rows),trial(ds,rows)]
    digests = {item["ordered_item_fingerprint_sha256"] for runs in results.values() for item in runs}
    if len(digests)!=1:
        raise ValueError("Cache capacity altered returned sample values or metadata")
    json_out(args.out,{"rows_per_pass":160,"passes":2,"scope":"CPU loader only, development train",
                       "same_items_in_all_runs":True,"capacities":results})


if __name__ == "__main__":
    main()

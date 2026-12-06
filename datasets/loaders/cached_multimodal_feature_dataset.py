"""Generic, inference-free disk reader for cached multimodal feature sequences.

This is a CACHE LOADER, not a window/target adapter. No raw media libraries here.
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def _hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


class CachedMultimodalFeatureDataset:
    def __init__(self, manifest, *, partition=None, verify_hashes=True, return_tensors=True):
        self.manifest=Path(manifest)
        self.root=self.manifest.parent.resolve()
        self.verify_hashes=verify_hashes
        self.return_tensors=return_tensors
        with self.manifest.open(encoding='utf-8-sig',newline='') as f:
            self.rows=list(csv.DictReader(f))
        if partition:
            self.rows=[r for r in self.rows if r['partition']==partition]
        if not self.rows:
            raise ValueError('empty cache manifest / partition')
        seen=set()
        for row in self.rows:
            key=(row['partition'],row['source_id'],row['sequence_id'])
            if key in seen:
                raise ValueError('duplicate partition/source/sequence')
            seen.add(key)
            if row.get('status')!='feature_cache_pilot_not_training_manifest':
                raise ValueError('cache manifest protocol mismatch')
            path=(self.root/row['cache_path']).resolve()
            if not path.is_relative_to(self.root) or path.suffix!='.npz':
                raise ValueError('invalid cache path (escape or extension)')
        src={p:{r['source_id'] for r in self.rows if r['partition']==p} for p in ('train','validation')}
        if src['train'] & src['validation']:
            raise ValueError('train/validation source contamination')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,idx):
        row=self.rows[idx]
        path=(self.root/row['cache_path']).resolve()
        if self.verify_hashes and _hash(path)!=row['cache_sha256']:
            raise ValueError(f'cache SHA256 changed: {path}')
        with np.load(path,allow_pickle=False) as data:
            times=data['times'].copy()
            modalities={}
            masks={}
            dims=json.loads(row['feature_dims_json'])
            for name,dim in dims.items():
                f=data[f'{name}_features'].copy()
                mask=data[f'{name}_mask'].copy()
                if f.shape!=(len(times),dim) or mask.shape!=(len(times),):
                    raise ValueError(f'{path}: wrong shape for {name}')
                if not np.isfinite(f).all() or mask.dtype!=np.dtype('bool'):
                    raise ValueError(f'{path}: invalid feature values or masks')
                modalities[name]=f
                masks[name]=mask
        if len(times)<1 or not np.isfinite(times).all() or not (np.diff(times)>0).all():
            raise ValueError('invalid cached timestamps')
        if self.return_tensors:
            import torch
            modalities={k:torch.from_numpy(v) for k,v in modalities.items()}
            masks={k:torch.from_numpy(v) for k,v in masks.items()}
            times=torch.from_numpy(times)
        return {'modalities':modalities,'modality_masks':masks,'timestamps':times,
                'metadata':{'dataset':row['dataset'],'partition':row['partition'],
                            'source_id':row['source_id'],'sequence_id':row['sequence_id'],
                            'utterance_sample_ids':row['utterance_sample_ids'].split(';'),
                            'cache_sha256':row['cache_sha256']},
                'target_status':'not_generated'}

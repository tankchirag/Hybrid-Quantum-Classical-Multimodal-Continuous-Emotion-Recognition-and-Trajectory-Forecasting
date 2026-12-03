"""Indexed CASE-V2 waveform windows, retaining unchanged V1 supervision.

No preprocessing, no signal copies per sliding window, no test-cohort access.
Pass `case_root` containing processed/ and processed_v2/; HPC paths are resolved
by filename, never taken from Windows-specific manifest paths.
"""
from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.adapters.case_training_adapter import CaseTrainingAdapter

CHANNELS = ('ecg', 'bvp', 'gsr', 'rsp', 'skt', 'emg_zygo', 'emg_coru', 'emg_trap')


class CaseV2IndexedDataset(Dataset):
    def __init__(self, case_root: str | Path, split: str = 'train', cache_size: int = 2):
        self.root = Path(case_root)
        self.split = {'val': 'validation', 'valid': 'validation'}.get(split, split)
        if self.split not in {'train', 'validation'}:
            raise ValueError('Only development train / validation splits allowed')
        if cache_size < 0:
            raise ValueError('cache_size must be nonnegative')
        self.cache_size = cache_size
        self._cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self.adapter = CaseTrainingAdapter()
        manifest = self.root / 'processed_v2' / 'manifests' / f'fold1_{self.split}.csv'
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        self.rows: list[tuple[Path, Path, int, int, int, int]] = []
        with manifest.open(newline='', encoding='utf-8-sig') as file:
            for row in csv.DictReader(file):
                subject, video = int(row['subject_id']), int(row['video_id'])
                if not (1 <= subject <= 25 and 1 <= video <= 8):
                    raise ValueError('Sealed/invalid subject or video in manifest')
                if self.split == 'train' and subject < 6 or self.split == 'validation' and subject > 5:
                    raise ValueError('Fold 1 participant leakage / incorrect split')
                if row['split'] != self.split:
                    raise ValueError('Manifest split inconsistent')
                start = int(row['v1_window_start'])
                offset = int(row['frame_start'])
                if start < 1 or offset != start - 1:
                    raise ValueError('Noncausal or inconsistent window offset')
                if (int(row['observation_steps']), int(row['forecast_steps'])) != (120, 20):
                    raise ValueError('Temporal contract mismatch')
                stem = f'sub_{subject:02d}_vid_{video:02d}.npz'
                # Relocation-safe: do not use literal Windows paths embedded in CSV.
                if Path(row['sequence_path'].replace('\\', '/')).name != stem:
                    raise ValueError('Sequence filename does not match subject/video')
                if Path(row['v1_target_path'].replace('\\', '/')).name != stem:
                    raise ValueError('Target filename does not match subject/video')
                seq = self.root / 'processed_v2' / 'sequences' / stem
                target = self.root / 'processed' / 'samples' / stem
                if not seq.is_file() or not target.is_file():
                    raise FileNotFoundError(f'Missing V2 sequence or V1 targets: {stem}')
                self.rows.append((seq, target, offset, start, subject, video))
        if not self.rows:
            raise ValueError('Empty manifest')

    def __len__(self):
        return len(self.rows)

    def _load(self, path: Path, fields: tuple[str, ...]) -> dict[str, np.ndarray]:
        key = str(path)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        with np.load(path, allow_pickle=False) as archive:
            arrays = {f: archive[f] for f in fields}
        if self.cache_size:
            self._cache[key] = arrays
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return arrays

    def __getitem__(self, index: int):
        seq, target, offset, start, subject, video = self.rows[index]
        waveform = self._load(seq, ('physiology', 'v1_frame_index_offset', 'channel_names'))
        v1 = self._load(target, ('label_history', 'y'))
        if int(waveform['v1_frame_index_offset']) != 1:
            raise ValueError('Unexpected waveform index convention')
        if tuple(waveform['channel_names'].tolist()) != CHANNELS:
            raise ValueError('Wrong physiological channel order')
        x = waveform['physiology'][offset:offset + 120]
        if x.shape != (120, 8, 500) or not np.isfinite(x).all():
            raise ValueError(f'Bad waveform sample {subject}/{video}/{start}: {x.shape}')
        if start >= len(v1['y']) or start >= len(v1['label_history']):
            raise IndexError('Window exceeds V1 target file')
        # Reuse the original CASE adapter and actual source targets.
        # Adapter expects (T, 8); we only use it for label contracts below.
        history = v1['label_history'][start]
        future = v1['y'][start]
        if history.shape != (120, 2) or future.shape != (20, 2):
            raise ValueError('V1 target shape mismatch')
        if not np.isfinite(history).all() or not np.isfinite(future).all():
            raise ValueError('Nonfinite target values')
        # Passing zero scalar inputs through the existing adapter reuses its
        # recognition/forecast mapping without copying any adapter code.
        result = self.adapter({'X': np.zeros((120, 8), dtype=np.float32),
                               'label_history': history, 'y': future,
                               'target_names': ('valence', 'arousal'),
                               'metadata': {'subject_id': subject, 'video_id': video,
                                            'v1_window_start': start}})
        values = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        result['modalities'] = {name: values[:, i, :] for i, name in enumerate(CHANNELS)}
        return result

"""Read-only validation or portable archive of CASE-V2 development artifacts.

Usage:
 python -m tools.case_v2.prepare_transfer --root 'D:\\Datasets\\CASE' --check-only
 python -m tools.case_v2.prepare_transfer --root 'D:\\Datasets\\CASE' --write --output 'D:\\Datasets\\CASE_V2_HPC_data.zip'

Uses Python standard library. Excludes raw recordings, sealed subjects and V1 NPZ.
HPC must already have V1 processed target files in matching names.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

STEMS = tuple(f'sub_{s:02d}_vid_{v:02d}' for s in range(1,26) for v in range(1,9))


def expected_files(root: Path):
    v2 = root / 'processed_v2'
    files = [v2 / 'sequences' / f'{stem}.npz' for stem in STEMS]
    files += [v2 / 'reports' / f'{stem}.json' for stem in STEMS]
    files += [v2 / 'manifests' / n for n in ('fold1_train.csv','fold1_validation.csv','fold1_contract.json')]
    return files


def check(root: Path):
    files = expected_files(root)
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing expected development artifacts: '+repr(missing[:8]))
    actual = sorted(p.name for p in (root/'processed_v2'/'sequences').glob('*.npz'))
    expect = sorted(f'{s}.npz' for s in STEMS)
    if actual != expect:
        raise ValueError('Unexpected/missing sequence files; sealed or extra files may be present')
    counts = {}
    for split, expected_count, allowed in [('train',28400,set(range(6,26))), ('validation',7100,set(range(1,6)))]:
        path = root/'processed_v2'/'manifests'/f'fold1_{split}.csv'
        with path.open(newline='',encoding='utf-8-sig') as f:
            rows = csv.DictReader(f)
            if not {'subject_id','video_id','v1_window_start','frame_start','split','sequence_path','v1_target_path'}.issubset(rows.fieldnames or []):
                raise ValueError('Missing manifest columns in '+split)
            count=0
            for row in rows:
                s,v=int(row['subject_id']),int(row['video_id'])
                if s not in allowed or not 1<=v<=8 or row['split']!=split or int(row['frame_start'])!=int(row['v1_window_start'])-1 or int(row['v1_window_start'])<1:
                    raise ValueError(f'Invalid manifest row in {split}, row {count+1}')
                stem=f'sub_{s:02d}_vid_{v:02d}.npz'
                for key in ('sequence_path','v1_target_path'):
                    if row[key].replace('\\','/').split('/')[-1] != stem:
                        raise ValueError(f'Manifest filename mismatch {key}: {row[key]}')
                count+=1
            if count!=expected_count: raise ValueError(f'{split} row count {count} != {expected_count}')
            counts[split]=count
    return files,counts


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),''):
            h.update(chunk)
    return h.hexdigest()


def write(root: Path, output: Path, files: list[Path], counts: dict):
    if output.exists(): raise FileExistsError(f'Refusing to overwrite {output}')
    output.parent.mkdir(parents=True,exist_ok=True)
    manifest={'dataset':'CASE-V2-waveform','subjects':'1-25 only','expected_v1_target_source':'processed/samples/sub_XX_vid_YY.npz (NOT included)', 'fold1_windows':counts,'files':{}}
    temp=output.with_suffix(output.suffix+'.partial')
    try:
        with ZipFile(temp,'w',compression=ZIP_STORED,allowZip64=True) as z:
            for i,path in enumerate(files,1):
                rel=path.relative_to(root).as_posix()
                if not rel.startswith('processed_v2/') or any(f'sub_{s:02d}_' in rel for s in range(26,31)):
                    raise RuntimeError(f'Unexpected path {rel}')
                manifest['files'][rel]={'size_bytes':path.stat().st_size,'sha256':sha256(path)}
                z.write(path,arcname=rel)
                if i%50==0:print(f'Packed {i}/{len(files)} artifacts',flush=True)
            z.writestr('transfer_manifest.json',json.dumps(manifest,indent=2)+'\n')
        temp.replace(output)
    except BaseException:
        if temp.exists(): temp.unlink()
        raise
    print('CREATED:',output,'size_GiB:',round(output.stat().st_size/1024**3,3))
    print('No raw DAQ, sealed subjects, or V1 targets are included.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check-only',action='store_true')
    modes.add_argument('--write',action='store_true')
    p.add_argument('--output',type=Path,default=None)
    a=p.parse_args(argv)
    files,counts=check(a.root)
    size=sum(p.stat().st_size for p in files)
    print(f'PASS: {len(STEMS)} development sequences, train={counts["train"]}, validation={counts["validation"]}, total={size/1024**3:.3f} GiB')
    if a.write:
        if a.output is None: p.error('--output is required with --write')
        write(a.root,a.output,files,counts)
    else: print('CHECK-ONLY: no files written')

if __name__=='__main__':main()

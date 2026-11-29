#!/usr/bin/env python3
"""Read-only readiness audit for CASE B1/B2/B3/QSAL; no model execution or data loading.
Run from repository root: python tools/audit/audit_case_four_methods.py
Writes only reports to runs/case_four_method_audit/<timestamp>/.
"""
from __future__ import annotations
import argparse, ast, datetime, hashlib, json, pathlib, re, sys
ROOT = pathlib.Path.cwd()
MODELS = {'b1':'training/train_case_b1.py','b2':'training/train_case_b2.py','b3':'training/train_case_b3.py','qsal':'training/train_case_qsal.py'}
CONFIGS = {k:f'configs/case_{k}.yaml' for k in MODELS}
SHARED = ['training/base_training_script.py','training/trainer.py','training/losses.py','training/metrics.py','training/optimizer.py','training/scheduler.py','training/benchmark_adapter.py','datasets/wrappers/case_training_dataset.py']
EXTRA = ['training/train_case_b2_grouped_cv.py','training/train_case_b2_fixed_no_history.py','training/train_case_b2_fixed_mse_safe.py']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return p.read_text(encoding='utf-8', errors='replace')
def parse_yaml(s):
    try:
        import yaml
        return yaml.safe_load(s), None
    except ImportError: return None, 'PyYAML unavailable; static text checks only'
    except Exception as e: return None, f'YAML parse error: {e}'
def flatten(o,prefix=''):
    if isinstance(o,dict):
        z={}
        for k,v in o.items(): z.update(flatten(v, f'{prefix}.{k}' if prefix else str(k)))
        return z
    if isinstance(o,list): return {prefix: o}
    return {prefix:o}
def imports_and_calls(text):
    try:
        t=ast.parse(text)
    except SyntaxError as e: return [],[],f'AST syntax error: {e}'
    imports=[]; calls=[]
    for n in ast.walk(t):
        if isinstance(n,ast.ImportFrom): imports.append(f'{n.module}: '+', '.join(x.name for x in n.names))
        elif isinstance(n,ast.Import): imports += [x.name for x in n.names]
        elif isinstance(n,ast.Call):
            try: calls.append(ast.unparse(n.func))
            except Exception: pass
    return sorted(set(imports)),sorted(set(calls)),None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output-dir',type=pathlib.Path); args=ap.parse_args()
    out=args.output_dir or pathlib.Path('runs/case_four_method_audit')/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out.mkdir(parents=True,exist_ok=False)
    issues=[]; items={}; configs={}; flats={}
    paths={**MODELS, **{f'config_{k}':v for k,v in CONFIGS.items()}, **{f'shared_{i}':p for i,p in enumerate(SHARED)}, **{f'extra_{i}':p for i,p in enumerate(EXTRA)}}
    for key,rel in paths.items():
        p=ROOT/rel; entry={'path':rel,'exists':p.is_file()}
        if p.is_file():
            entry.update({'bytes':p.stat().st_size,'sha256':sha(p)})
            if p.suffix=='.py':
                im, ca, error=imports_and_calls(read(p)); entry.update({'imports':im, 'calls':ca, 'syntax_error':error})
                if error: issues.append({'severity':'BLOCK','area':key,'detail':error})
        else: issues.append({'severity':'BLOCK','area':key,'detail':f'Missing {rel}'})
        items[key]=entry
    for k,rel in CONFIGS.items():
        p=ROOT/rel
        if p.is_file():
            data,err=parse_yaml(read(p)); configs[k]={'config':data,'parse_issue':err}; flats[k]=flatten(data) if isinstance(data,dict) else {}
            if err: issues.append({'severity':'CHECK','area':k,'detail':err})
    # Syntactic wiring only: deliberately does not infer clinical/scientific equivalence.
    wiring={}
    for k,rel in MODELS.items():
        p=ROOT/rel; source=read(p) if p.is_file() else ''
        im,ca,_=imports_and_calls(source) if source else ([],[],None)
        wiring[k]={'entrypoint':rel,'has_run_training_call':any(c.endswith('run_training') for c in ca),
                   'references_own_config':f'case_{k}.yaml' in source,
                   'references_shared_base':'training.base_training_script' in source,
                   'imports':im}
        for key in ('has_run_training_call','references_own_config'):
            if not wiring[k][key]: issues.append({'severity':'CHECK','area':k,'detail':f'{key}=False; inspect entrypoint'})
    # Record all differing values, never assume differences are bugs.
    common=set.intersection(*(set(f) for f in flats.values())) if len(flats)==4 else set()
    differing=[]
    for key in sorted(common):
        values={m:flats[m][key] for m in MODELS}
        if len({json.dumps(v,sort_keys=True,default=str) for v in values.values()})>1:
            differing.append({'key':key,'values':values})
    for k in MODELS:
        only=sorted(set(flats.get(k,{}))-common)
        if only: issues.append({'severity':'REVIEW','area':k,'detail':f'{len(only)} keys not common to all configs'})
    # Separate B2 fixed pipeline from standard B2 pipeline explicitly.
    b2standard=read(ROOT/MODELS['b2']) if (ROOT/MODELS['b2']).is_file() else ''
    b2cv=read(ROOT/EXTRA[0]) if (ROOT/EXTRA[0]).is_file() else ''
    if 'FixedNoHistoryB2' in b2cv and 'FixedNoHistoryB2' not in b2standard:
        issues.append({'severity':'BLOCK','area':'method_comparability','detail':'Verified B2 CV uses FixedNoHistoryB2 while standard B2 entrypoint does not explicitly reference that class; equivalence unproven.'})
    # Historical fold validation from manifest; sealed subjects only by direct positive scan.
    manifests=sorted((ROOT/'runs/case_b2_cv_folds/20261126').glob('fold_manifest.json'))
    manifest_check={'path':str(manifests[0].relative_to(ROOT)) if manifests else None,'exists':bool(manifests)}
    if manifests:
        try:
            obj=json.loads(manifests[0].read_text()); folds=obj.get('folds',[]); manifest_check['fold_count']=len(folds)
            manifest_check['test_set_accessed']=obj.get('test_set_accessed')
            vsets=[]
            for i,f in enumerate(folds):
                train=set(f.get('training_subject_ids',f.get('train_subject_ids',[])))
                val=set(f.get('validation_subject_ids',[]))
                vsets.append(val)
                if train and (train & val): issues.append({'severity':'BLOCK','area':f'fold_{i+1}','detail':'Train/validation subject overlap'})
                if 26 in train|val or any(x in train|val for x in range(27,31)):
                    issues.append({'severity':'BLOCK','area':f'fold_{i+1}','detail':'Sealed test subject appears in development split'})
            if len(folds)!=5 or set.union(*vsets) != set(range(1,26)) or sum(len(x) for x in vsets)!=25:
                issues.append({'severity':'BLOCK','area':'fold_manifest','detail':'Validation groups do not form exact partition 1..25'})
            else: manifest_check['dev_partition_valid']=True
        except Exception as e: issues.append({'severity':'BLOCK','area':'fold_manifest','detail':str(e)})
    else: issues.append({'severity':'BLOCK','area':'fold_manifest','detail':'Cannot verify development fold manifest'})
    # Original baseline CV exists and how many fold histories have finite measurements
    cv=[]
    for fold in range(1,6):
        histories=sorted((ROOT/f'runs/case_b2_grouped_cv/20261126/fold_{fold:02d}').glob('*/history.json'))
        ent={'fold':fold,'history_files':[str(p.relative_to(ROOT)) for p in histories]}
        if len(histories)==1:
            try:
                hist=json.loads(histories[0].read_text()); ent['epochs']=[{'epoch':e.get('epoch'),'train_loss':e.get('train',{}).get('loss'),'validation_loss':e.get('val',{}).get('loss')} for e in hist]
                ent['best_validation_epoch']=min(ent['epochs'],key=lambda x:x['validation_loss'])['epoch']
            except Exception as e: ent['error']=str(e)
        else: issues.append({'severity':'CHECK','area':f'baseline_fold_{fold}','detail':f'Expected exactly one history, found {len(histories)}'})
        cv.append(ent)
    # Explicit unresolved experiment contract
    for reason in [
        'Equivalent B1/B2/B3/QSAL physiological preprocessing and participant splits not established by file presence.',
        'Equivalent recognition/forecast horizons and no-ground-truth-history protocol not established.',
        'Shared full-validation aggregation, CCC and checkpoint-selection semantics not established.',
        'PQC/QSAL differentiability, circuit resource estimates and numerical stability require separate smoke testing.',
        'Single-seed validation tuning cannot demonstrate causal resolution of participant generalization.'
    ]: issues.append({'severity':'REVIEW','area':'required_scientific_checks','detail':reason})
    payload={'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root':str(ROOT),'audit_mode':'READ_ONLY_NO_TRAINING',
      'files':items,'wiring':wiring,'config_differences':differing,'config_parsing':{k:v['parse_issue'] for k,v in configs.items()},
      'fold_manifest':manifest_check,'baseline_cv_history':cv,'issues':issues,
      'decision':'NOT CLEARED FOR FOUR-METHOD FULL TRAINING (until substantive parity and smoke tests pass)'}
    (out/'audit.json').write_text(json.dumps(payload,indent=2,default=str)+'\n')
    lines=['# CASE four-method readiness audit','',f'Generated: {payload["generated_utc"]}','',
      '**Decision: NOT CLEARED for comparable full four-method training yet.** This audit is static and read-only; code imports and filenames do not prove functional parity.','',
      '## Entrypoint wiring','','| Method | File | Own config | Shared training call | Shared base reference |','|---|---|---|---|---|']
    for k,v in wiring.items(): lines.append(f'| {k.upper()} | `{v["entrypoint"]}` | {v["references_own_config"]} | {v["has_run_training_call"]} | {v["references_shared_base"]} |')
    lines += ['','## Config differences requiring review',f'{len(differing)} common config keys differ across methods. Full values in `audit.json`.','']
    for d in differing: lines.append(f'- `{d["key"]}`: '+', '.join(f'{k}={str(v)[:100]}' for k,v in d['values'].items()))
    lines += ['','## Original B2 CV history','','| Fold | Epochs (train / validation MSE) | Selected epoch |','|---|---|---|']
    for row in cv:
        epochs=row.get('epochs',[]); texts=[f'E{e["epoch"]}: {e["train_loss"]:.4f}/{e["validation_loss"]:.4f}' for e in epochs if isinstance(e['train_loss'],(int,float)) and isinstance(e['validation_loss'],(int,float))]
        lines.append(f'| {row["fold"]} | {"; ".join(texts) or "not available"} | {row.get("best_validation_epoch", "?")} |')
    lines += ['','## Actionable flags','']
    for issue in issues: lines.append(f'- **{issue["severity"]}** `{issue["area"]}`: {issue["detail"]}')
    lines += ['','## Required gates before launching all methods','','1. Exact parity of CASE development folds and sealed test participants.','2. Same no-emotion-history recognition/forecasting task, horizons and data window.','3. Same primary loss, aggregation, best-checkpoint selection and metrics.','4. Same random seeds/training budget or explicit compute-matched comparison.','5. GPU smoke test of B1/B2/B3/QSAL forward, backward and full validation, with nonfinite checks.','6. Model-specific differences and quantum circuit runtime recorded.','',
      'Do not modify existing checkpoints or run directories. Keep delta-loss as a separate B2 ablation.']
    (out/'audit.md').write_text('\n'.join(lines)+'\n')
    print('AUDIT COMPLETE:',out)
    print('Entrypoints:',', '.join(f'{k}={v["has_run_training_call"]}' for k,v in wiring.items()))
    print('Differing config keys:',len(differing),'| Flags:',len(issues))
    for x in issues:
        if x['severity']=='BLOCK': print('BLOCK:',x['area'],x['detail'])
    print('REPORT:',out/'audit.md')
    print('JSON:',out/'audit.json')
    print('READ-ONLY SOURCE AND DATA; NO GPU JOB, NO TRAINING')

if __name__=='__main__': main()

"""Run frozen pretrained OMG feature extraction ONCE, never in the training loop.

Usage: python -m tools.preprocessing.build_omg_feature_cache --config configs/datasets/omg.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from copy import deepcopy

from datasets.preprocessing.omg.offline_feature_cache import cache_pilot, pilot_plan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/datasets/omg.yaml'))
    p.add_argument('--enriched-csv',type=Path,default=Path('reports/omg_canonical_metadata_with_transcripts.csv'))
    p.add_argument('--eligibility-csv',type=Path,default=Path('reports/omg_utterance_media_eligibility.csv'))
    p.add_argument('--output-dir',type=Path,default=Path('datasets/omg_feature_cache_pilot'))
    p.add_argument('--pilot-modalities', choices=['audio,text'], default=None,
                   help='Controlled TWO-MODALITY audio/text pilot only. Never the final OMG benchmark.')
    p.add_argument('--plan-only',action='store_true',help='Validate and list actual selected sequences without downloading weights or writing files')
    args = p.parse_args(argv)
    import yaml
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8-sig'))
    if not isinstance(cfg,dict) or 'offline_features' not in cfg:
        raise ValueError('Missing offline_features section in central OMG YAML')
    if args.pilot_modalities == 'audio,text':
        cfg = deepcopy(cfg)
        if not (cfg.get('modalities', {}).get('audio') and cfg.get('modalities', {}).get('text')):
            raise ValueError('Both audio and text must be enabled in the central OMG config')
        cfg['modalities'] = {**cfg['modalities'], 'video': False}
        if not args.plan_only and args.output_dir == Path('datasets/omg_feature_cache_pilot'):
            raise ValueError('Two-modality pilot requires a distinct --output-dir for provenance')
    if args.plan_only:
        _, result = pilot_plan(args.enriched_csv,args.eligibility_csv,cfg)
    else:
        result=cache_pilot(args.enriched_csv,args.eligibility_csv,args.output_dir,cfg)
    if args.pilot_modalities == 'audio,text':
        result['pilot_scope'] = 'audio_text_only_video_unvalidated'
        result['approved_final_three_modality_benchmark'] = False
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()

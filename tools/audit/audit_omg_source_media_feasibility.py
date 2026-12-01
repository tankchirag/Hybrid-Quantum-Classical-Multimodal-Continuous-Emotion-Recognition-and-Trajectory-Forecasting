"""CLI: source-isolated media-aware OMG feasibility diagnostics."""
import argparse
import json
from pathlib import Path
import yaml
from datasets.audit.omg_source_media_feasibility import audit_sources, audit_multimodal_coverage


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/datasets/omg.yaml'))
    p.add_argument('--canonical-csv',type=Path,default=Path('reports/omg_canonical_metadata.csv'))
    p.add_argument('--eligibility-csv',type=Path,default=Path('reports/omg_utterance_media_eligibility.csv'))
    p.add_argument('--quality-frames-csv',type=Path,default=Path('reports/omg_trajectory_quality_frames.csv'))
    p.add_argument('--reports-dir',type=Path,default=Path('reports'))
    p.add_argument('--enriched-transcripts-csv', type=Path, default=None,
                   help='Optional: existing sample_id-matched canonical metadata with transcripts; writes availability audit')
    args=p.parse_args()
    cfg=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if not isinstance(cfg,dict):
        p.error('OMG configuration must be a mapping')
    print(json.dumps(audit_sources(args.canonical_csv,args.eligibility_csv,args.quality_frames_csv,
                                   args.reports_dir,
                                   frequency_hz=cfg['temporal']['frequency_hz'],
                                   candidates=cfg['trajectory_audit']['diagnostic_candidates'],
                                   policies=cfg['splits']['diagnostic_source_policies']),indent=2))
    if args.enriched_transcripts_csv is not None:
        print(json.dumps(audit_multimodal_coverage(
            args.canonical_csv, args.enriched_transcripts_csv, args.eligibility_csv,
            args.reports_dir, policies=cfg['splits']['diagnostic_source_policies']), indent=2))

if __name__=='__main__':
    main()

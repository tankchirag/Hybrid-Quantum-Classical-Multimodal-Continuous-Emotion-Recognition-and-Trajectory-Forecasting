"""Synthetic, standalone contract tests for the saved CASE-V2 summary utility."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from tools.diagnostics.summarize_case_v2_b2_diagnostics import summarize, render_markdown, unique_row


class SummaryTests(unittest.TestCase):
    def test_requires_unique_row(self):
        rows = [{'split':'validation','subject':'1'}, {'split':'validation','subject':'1'}]
        with self.assertRaises(ValueError):
            unique_row(rows, split='validation', subject=1)

    def test_complete_synthetic_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits = {}
            for split, windows in (('train',28400),('validation',7100)):
                splits[split] = {
                    'windows':windows, 'partial':False,
                    'subjects':list(range(6,26)) if split=='train' else list(range(1,6)),
                    'within_horizon_change':{label:{'ccc':0.0,'pcc':0.0,'prediction_std':0.0001,'target_std':0.08} for label in ('valence','arousal')},
                    'per_window_trajectory_variation':{label:{'within_window_sd_ratio':0.002} for label in ('valence','arousal')},
                    'recognition_hold_comparison':{label:{'forecast_minus_hold_mse':0.001} for label in ('valence','arousal')},
                }
            (root/'diagnostics.json').write_text(json.dumps({'sealed_test_accessed':False,'splits':splits,'generalisation_gap':{'train_inference_mse':0.1,'validation_inference_mse':0.8,'validation_minus_train_mse':0.7,'validation_divided_by_train':8.0},'source_commit':'test','checkpoint_sha256':'test','checkpoint_epoch':1}))
            with (root/'by_subject.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['split','subject','task','label','mse','ccc']);writer.writeheader()
                for label in ('valence','arousal'):
                    for sid in range(1,6):
                        for task in ('forecasting','recognition_hold'):
                            writer.writerow({'split':'validation','subject':sid,'task':task,'label':label,'mse':0.2 if task=='forecasting' else 0.1,'ccc':0.5})
            with (root/'by_horizon.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['split','label','horizon_step','seconds','mse','ccc','prediction_std','target_std']);writer.writeheader()
                for split in ('train','validation'):
                    for label in ('valence','arousal'):
                        for step in range(1,21):
                            writer.writerow({'split':split,'label':label,'horizon_step':step,'seconds':step/2,'mse':0.2,'ccc':0.5,'prediction_std':0.3,'target_std':0.5})
            summary=summarize(root)
            self.assertEqual(len(summary['forecast_horizon_endpoints']['valence']),5)
            self.assertAlmostEqual(summary['forecast_vs_recognition_hold_by_subject']['valence'][0]['forecast_minus_hold_mse'],0.1)
            self.assertIn('8.000x',render_markdown(summary))
            splits['validation']['partial']=True
            (root/'diagnostics.json').write_text(json.dumps({'sealed_test_accessed':False,'splits':splits,'generalisation_gap':{}}))
            with self.assertRaises(ValueError):
                summarize(root)

if __name__=='__main__': unittest.main()

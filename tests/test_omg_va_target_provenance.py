import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from tools.audit.audit_omg_va_target_provenance import assigned_utterance_targets, audit_target_windows, load_va_labels

class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.times=np.arange(1,21,dtype=float)*.5
        self.u=[{'sample_id':'a','start':0.,'end':10.}]
        self.labels={'a':(0.,10.,0.25,0.6)}
        self.masks={n:np.ones(20,dtype=bool) for n in ('video','audio','text')}
    def test_native_utterance_targets_and_valid_full_window(self):
        targets,valid,amb=assigned_utterance_targets(self.times,self.u,self.labels)
        self.assertTrue(valid.all());self.assertFalse(amb.any());self.assertTrue(np.all(targets==[.25,.6]))
        report=audit_target_windows(self.times,self.masks,valid,T=10,H=10,threshold=5)
        self.assertEqual(report['native_utterance_label_and_history_modality_supported'],1)
    def test_target_gap_blocks_forecast(self):
        valid=np.ones(20,dtype=bool);valid[-1]=False
        self.assertEqual(audit_target_windows(self.times,self.masks,valid)['native_utterance_label_and_history_modality_supported'],0)
    def test_future_sensor_masks_not_required(self):
        for k in self.masks:self.masks[k][10:]=False
        self.assertEqual(audit_target_windows(self.times,self.masks,np.ones(20,dtype=bool))['native_utterance_label_and_history_modality_supported'],1)
    def test_overlap_ambiguity_fails_closed(self):
        utt=self.u+[{'sample_id':'b','start':5.,'end':10.}]
        labs={**self.labels,'b':(5.,10.,-.3,.2)}
        _,valid,amb=assigned_utterance_targets(self.times,utt,labs)
        self.assertEqual(int(amb.sum()),10)
        self.assertEqual(int(valid.sum()),10)
    def test_missing_label_rejected(self):
        with self.assertRaises(ValueError):assigned_utterance_targets(self.times,self.u,{})
    def test_invalid_va_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'labels.csv'
            with p.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f);w.writerow(['sample_id','valence','arousal','start_time','end_time'])
                w.writerow(['a','0.2','1.3','0','10'])
            with self.assertRaises(ValueError):load_va_labels(p)

if __name__=='__main__': unittest.main()

import csv
import tempfile
import unittest
from pathlib import Path
from datasets.audit.omg_source_media_feasibility import audit_sources


def write(path, fields, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

class SourceMediaFeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        raw=[];media=[];frames=[]
        for part,sid,seq,dur in [('train','shared','a',5),('validation','shared','b',5),('train','only_train','c',5),('validation','only_val','d',5)]:
            r=dict(partition=part,source_id=sid,sequence_id=seq,sample_id=f'{part}-{seq}',start_time=1,end_time=2)
            raw.append(r)
            media.append({**r,'media_eligible_basic':'true','media_duration_seconds':dur})
            for i in range(2,10):
                frames.append(dict(partition=part,source_id=sid,sequence_id=seq,frame_index=i,time_seconds=i*0.5,long_gap_flag=0))
        self.raw=self.root/'raw.csv';self.media=self.root/'media.csv';self.frames=self.root/'frames.csv'
        write(self.raw,list(raw[0]),raw);write(self.media,list(media[0]),media);write(self.frames,list(frames[0]),frames)
        self.candidates=[dict(name='trial',observation_steps=4,forecast_steps=2,stride_steps=1)]

    def run_audit(self):
        return audit_sources(self.raw,self.media,self.frames,self.root,frequency_hz=2,
                             candidates=self.candidates,policies=['validation_priority','train_priority'])
    def test_overlap_quarantines_only_conflicting_partition(self):
        out=self.run_audit()
        self.assertEqual(out['cross_partition_sources'],1)
        self.assertEqual(out['cross_partition_utterances'],2)
        self.assertEqual(out['policies']['validation_priority']['retained_train_utterances'],1)
        self.assertEqual(out['policies']['validation_priority']['retained_validation_utterances'],2)
        self.assertEqual(out['policies']['train_priority']['retained_train_utterances'],2)
        self.assertEqual(out['policies']['train_priority']['retained_validation_utterances'],1)
    def test_media_and_gap_filter(self):
        out=self.run_audit()
        self.assertEqual(out['policies']['validation_priority']['candidate_windows']['trial']['train_windows'],3)
        with self.frames.open() as f:
            rows=list(csv.DictReader(f));columns=list(rows[0])
        rows[0]['long_gap_flag']='1'
        write(self.frames,columns,rows)
        out2=self.run_audit()
        self.assertLess(out2['policies']['train_priority']['candidate_windows']['trial']['train_windows'],
                        out['policies']['train_priority']['candidate_windows']['trial']['train_windows'])
    def test_mismatch_fails_closed(self):
        with self.media.open() as f: rows=list(csv.DictReader(f));columns=list(rows[0])
        write(self.media,columns,rows[:-1])
        with self.assertRaisesRegex(ValueError,'do not match'):
            self.run_audit()
    def test_invalid_policy_rejected(self):
        with self.assertRaisesRegex(ValueError,'policies'):
            audit_sources(self.raw,self.media,self.frames,self.root,frequency_hz=2,
                          candidates=self.candidates,policies=['random'])

if __name__=='__main__':unittest.main()

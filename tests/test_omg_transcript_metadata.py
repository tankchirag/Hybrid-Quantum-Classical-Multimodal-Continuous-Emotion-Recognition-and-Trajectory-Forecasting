"""Identity-safe OMG transcript joining tests using synthetic input only."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from datasets.preprocessing.omg.transcripts import enrich_transcripts


class TranscriptJoinTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.dataset = root / 'data'
        self.reports = root / 'reports'
        self.dataset.mkdir()
        self.reports.mkdir()

    def write(self, path, headers, rows):
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)

    def fixture(self, duplicate=False, missing=False):
        h = ['partition','source_id','sequence_id','utterance_id','sample_id','transcript','transcript_status']
        rows = [
            dict(partition='train',source_id='abc',sequence_id='seq1',utterance_id='utterance_1.mp4',sample_id='1',transcript='',transcript_status='not_in_metadata'),
            dict(partition='validation',source_id='def',sequence_id='seq1',utterance_id='utterance_1.mp4',sample_id='2',transcript='',transcript_status='not_in_metadata'),
        ]
        self.write(self.reports/'omg_canonical_metadata.csv',h,rows)
        th=['link','video','utterance','transcript']
        train=[dict(link='https://www.youtube.com/watch?v=abc',video='seq1',utterance='utterance_1.mp4',transcript='hello, world')]
        if duplicate: train.append(dict(train[0]))
        val=[dict(link='https://www.youtube.com/watch?v=def',video='seq1',utterance='utterance_1.mp4',transcript='   '),
             dict(link='https://www.youtube.com/watch?v=def',video='other',utterance='utterance_2.mp4',transcript='extra')]
        if missing: val=val[1:]
        self.write(self.dataset/'omg_TrainTranscripts.csv',th,train)
        self.write(self.dataset/'omg_ValidationTranscripts.csv',th,val)

    def execute(self):
        return enrich_transcripts(self.reports/'omg_canonical_metadata.csv',self.dataset,
                                  self.reports/'out.csv',self.reports/'summary.json')

    def test_join_counts_stable_output_and_empty(self):
        self.fixture()
        summary=self.execute()
        self.assertEqual(summary['output_rows'],2)
        self.assertEqual(summary['total_extra_transcript_keys'],1)
        self.assertEqual(summary['rows_by_partition']['validation']['empty'],1)
        first=(self.reports/'out.csv').read_bytes()
        second=self.execute()
        self.assertEqual(first,(self.reports/'out.csv').read_bytes())
        self.assertEqual(summary,second)
        with (self.reports/'out.csv').open(newline='',encoding='utf-8') as f:
            entries=list(csv.DictReader(f))
        self.assertEqual(entries[0]['transcript'],'hello, world')
        self.assertEqual(entries[1]['transcript_status'],'empty')

    def test_duplicate_transcript_keys_fail(self):
        self.fixture(duplicate=True)
        with self.assertRaisesRegex(ValueError,'duplicate transcript key'):
            self.execute()

    def test_missing_annotation_transcript_fails(self):
        self.fixture(missing=True)
        with self.assertRaisesRegex(ValueError,'No transcript record'):
            self.execute()


if __name__ == '__main__':
    unittest.main()

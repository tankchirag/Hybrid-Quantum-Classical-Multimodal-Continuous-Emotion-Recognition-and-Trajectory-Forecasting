"""Run with python -m unittest discover -s tests -p test_omg_canonical_metadata.py -v."""
import csv
import tempfile
import unittest
from pathlib import Path
from datasets.preprocessing.omg.identity import source_id,sample_id
from tools.build_omg_canonical_metadata import run
from datasets.preprocessing.omg.crossover import source_partition_crossover

class CanonicalTests(unittest.TestCase):
    def test_url_normalization(self):
        self.assertEqual(source_id('https://youtu.be/abc123?t=1'),'abc123')
        self.assertEqual(source_id('https://www.youtube.com/watch?v=abc123&list=z'),'abc123')
        self.assertEqual(source_id('https://invalid.test/watch?v=abc123'),'')

    def test_crossover_disjoint_times(self):
        rows = [
            {'source_id':'same', 'partition':'train', 'sequence_id':'a', 'start_time':'0', 'end_time':'2'},
            {'source_id':'same', 'partition':'validation', 'sequence_id':'b', 'start_time':'2', 'end_time':'4'},
        ]
        result = source_partition_crossover(rows)
        self.assertEqual(result[0]['cross_partition_interval_pairs_overlapping'], 0)

    def test_deterministic_and_cross_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'data'; root.mkdir()
            reports=Path(tmp)/'reports'; reports.mkdir()
            fieldnames=['link','start','end','video','utterance','arousal','valence','EmotionMaxVote']
            link='https://www.youtube.com/watch?v=someVideoID'
            for partition,name,video in [('train','omg_TrainVideos.csv','v1'),('validation','omg_ValidationVideos.csv','v2')]:
                with (root/name).open('w',encoding='utf-8',newline='') as file:
                    writer=csv.DictWriter(file,fieldnames=fieldnames)
                    writer.writeheader()
                    for i in range(2):
                        writer.writerow(dict(link=link,start=i*5,end=i*5+4,video=video,
                          utterance=f'utterance_{i}.mp4',arousal='.5',valence='-.2',EmotionMaxVote='4'))
            a=run(root,reports)
            names = ['omg_canonical_metadata.csv', 'omg_canonicalization_summary.json',
                     'omg_sequence_summary.csv', 'omg_validation_issues.csv',
                     'omg_source_partition_crossover.csv', 'omg_largest_source_summary.json']
            first = {name: (reports/name).read_bytes() for name in names}
            b=run(root,reports)
            second = {name: (reports/name).read_bytes() for name in names}
            self.assertEqual(first,second)
            self.assertEqual(a,b)
            self.assertEqual(a['cross_partition_source_count'],1)
            self.assertEqual(a['unique_sequences'],2)
            self.assertEqual(a['error_count'],0)
            self.assertEqual(a['rows'],4)
            self.assertEqual(a['cross_partition_sources_with_interval_overlap'], 1)
            with (reports/'omg_source_partition_crossover.csv').open(encoding='utf-8', newline='') as f:
                crossover = list(csv.DictReader(f))
            self.assertEqual(len(crossover), 1)
            self.assertEqual(crossover[0]['train_sequence_ids'], 'v1')
            self.assertEqual(crossover[0]['validation_sequence_ids'], 'v2')
            self.assertEqual(crossover[0]['shared_sequence_ids'], '')
            self.assertEqual(crossover[0]['cross_partition_interval_pairs_overlapping'], '2')

if __name__ == '__main__':unittest.main()

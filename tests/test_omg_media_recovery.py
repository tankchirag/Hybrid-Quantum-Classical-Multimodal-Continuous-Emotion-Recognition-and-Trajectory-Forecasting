"""No network access is required to run these tests."""
import csv
import tempfile
import unittest
from pathlib import Path
from datasets.preprocessing.omg.media_recovery import read_sources, run


class MediaRecoveryTests(unittest.TestCase):
    def test_deduplicated_sources_and_partition_crossover(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / 'canonical.csv'
            with path.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['source_url','source_id','partition','sequence_id'])
                writer.writeheader()
                for partition, sequence in [('train','seq1'), ('train','seq2'), ('validation','seq3')]:
                    writer.writerow(dict(source_url='https://www.youtube.com/watch?v=CROcsl0lIec', source_id='CROcsl0lIec', partition=partition, sequence_id=sequence))
            sources = read_sources(path)
            self.assertEqual(len(sources), 1)
            self.assertEqual(sources[0]['sequence_count'], '3')
            self.assertEqual(sources[0]['cross_partition_source'], 'true')
            self.assertEqual(run(path, root/'media', root/'reports')['unique_source_count'], 1)
            self.assertEqual(run(path, root/'media', root/'reports')['status_counts'], {'not_attempted': 1})

    def test_invalid_url_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'canonical.csv'
            p.write_text('source_url,source_id,partition,sequence_id\nhttps://example.com/x,CROcsl0lIec,train,s1\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_sources(p)


if __name__ == '__main__':
    unittest.main()

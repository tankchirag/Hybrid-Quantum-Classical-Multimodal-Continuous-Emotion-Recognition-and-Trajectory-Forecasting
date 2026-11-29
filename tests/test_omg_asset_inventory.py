"""Isolated tests for OMG read-only asset discovery."""
import tempfile
import unittest
from pathlib import Path

from datasets.preprocessing.omg.asset_inventory import scan_assets, write_inventory


class AssetInventoryTests(unittest.TestCase):
    def test_schema_and_media_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'omg_TrainVideos.csv').write_text('link,video,start,end\na,b,1,2\n',encoding='utf-8')
            (root / 'omg_TestTranscripts.tsv').write_text('video\ttext\na\twords\n',encoding='utf-8')
            nested = root / 'DetailedAnnotation' / 'train' / 'sequence' / 'utterance_1.mp4'
            nested.mkdir(parents=True)
            (nested / '0.txt').write_text('1', encoding='utf-8')
            report = scan_assets(root)
            self.assertEqual(report['media_file_count'], 0)
            self.assertEqual(report['tables']['omg_TrainVideos.csv']['rows'], 1)
            self.assertEqual(report['tables']['omg_TestTranscripts.tsv']['columns'], ['video','text'])
            self.assertEqual(report['extensions']['.txt'], 1)
            output = root.parent / 'asset_test_report.json'
            try:
                write_inventory(output, report)
                self.assertTrue(output.exists())
            finally:
                output.unlink(missing_ok=True)

    def test_inconsistent_csv_width_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'omg_TrainVideos.csv').write_text('a,b\n1,2\n3\n',encoding='utf-8')
            self.assertEqual(scan_assets(root)['tables']['omg_TrainVideos.csv']['row_width_mismatches'], 1)


if __name__ == '__main__':
    unittest.main()

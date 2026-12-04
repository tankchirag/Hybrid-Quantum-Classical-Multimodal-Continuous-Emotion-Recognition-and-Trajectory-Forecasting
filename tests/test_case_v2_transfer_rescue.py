"""Synthetic tests of single-pass streaming ZIP and integrity verification."""
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from tools.case_v2.prepare_transfer_rescue import package


class CaseV2RescueTests(unittest.TestCase):
    def test_refuses_partial_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / 'out.zip'
            (root / 'out.zip.partial').touch()
            with self.assertRaises(FileExistsError):
                package(root, p, [], {'train': 28400, 'validation': 7100})

    def test_streaming_archive_keeps_source_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = root / 'processed_v2' / 'sequences' / 'sub_01_vid_01.npz'
            f.parent.mkdir(parents=True)
            f.write_bytes(b'fake waveform bytes' * 100)
            output = root / 'out.zip'
            package(root, output, [f], {'train': 28400, 'validation': 7100})
            with ZipFile(output) as z:
                self.assertEqual(z.testzip(), None)
                self.assertEqual(z.read('processed_v2/sequences/sub_01_vid_01.npz'), f.read_bytes())
                m = json.loads(z.read('transfer_manifest.json'))
                self.assertEqual(m['files']['processed_v2/sequences/sub_01_vid_01.npz']['size_bytes'], f.stat().st_size)
            self.assertFalse((root / 'out.zip.partial').exists())


if __name__ == '__main__':
    unittest.main()

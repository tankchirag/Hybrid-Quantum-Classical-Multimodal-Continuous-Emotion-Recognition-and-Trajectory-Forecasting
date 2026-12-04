import tempfile
import unittest
from pathlib import Path
from tools.case_v2.prepare_transfer import STEMS,expected_files

class TransferManifestTests(unittest.TestCase):
    def test_only_development_subjects(self):
        self.assertEqual(len(STEMS),200)
        self.assertEqual(STEMS[0],'sub_01_vid_01')
        self.assertEqual(STEMS[-1],'sub_25_vid_08')
    def test_expected_artifact_names(self):
        names=[p.as_posix() for p in expected_files(Path('CASE'))]
        self.assertEqual(len(names),403)
        self.assertFalse(any('sub_26_' in x for x in names))
        self.assertTrue(any(x.endswith('fold1_contract.json') for x in names))
if __name__=='__main__':unittest.main()

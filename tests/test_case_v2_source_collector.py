import tempfile
import unittest
import zipfile
from pathlib import Path
from tools.case_v2.collect_b2_sources import build

class SourceCollectorTests(unittest.TestCase):
    def test_selects_source_not_data(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)/'repo'
            (root/'models'/'encoders').mkdir(parents=True)
            (root/'datasets'/'wrappers').mkdir(parents=True)
            (root/'training').mkdir(parents=True)
            (root/'models'/'encoders'/'a.py').write_text('pass\n')
            (root/'training'/'x.py').write_text('pass\n')
            (root/'datasets'/'wrappers'/'a.py').write_text('pass\n')
            (root/'training'/'credentials.json').write_text('{"secret":"hello"}')
            (root/'training'/'runs').mkdir()
            (root/'training'/'runs'/'run.py').write_text('pass\n')
            dest=Path(td)/'out.zip'
            meta=build(root,dest)
            self.assertEqual(meta['included_files'],3)
            with zipfile.ZipFile(dest) as z:
                names=z.namelist()
                self.assertIn('repository/models/encoders/a.py',names)
                self.assertNotIn('repository/training/credentials.json', names)
                self.assertNotIn('repository/training/runs/run.py', names)

if __name__=='__main__':
    unittest.main()

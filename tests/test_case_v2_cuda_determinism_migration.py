"""Isolated migration contract tests; never touch repository runner."""
import hashlib
import unittest
from tools.migrations.allow_case_v2_cuda_pooling_warning import audit, OLD, NEW, EXPECTED_SHA256

class CaseV2CudaMigrationTests(unittest.TestCase):
    def test_patch_signature_unique(self):
        self.assertIn('torch.use_deterministic_algorithms(True, warn_only=True)', NEW)
        self.assertIn('cuda_determinism_policy', NEW)
    def test_rejects_unexpected_source(self):
        with self.assertRaises(RuntimeError):
            audit('altered source', hashlib.sha256(b'altered source').hexdigest())
    def test_expected_source_digest_shape(self):
        self.assertEqual(len(EXPECTED_SHA256),64)
        self.assertEqual(OLD.count('set_seed('),1)

if __name__ == '__main__':
    unittest.main()

import unittest

from tools.diagnostics.audit_case_v2_signal_contract import (
    aliasing_demonstration,
    source_contract,
)
from pathlib import Path


class SignalContractTests(unittest.TestCase):

    def test_source_contract(self):
        result = source_contract(Path("."))
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(
            result["harmonizer_explicit_filter_calls"], []
        )

    def test_aliasing_demonstration(self):
        result = aliasing_demonstration()
        self.assertTrue(result["synthetic_only"])
        self.assertAlmostEqual(result["new_nyquist_hz"], 1.0)
        self.assertGreater(
            result["aliased_pair_absolute_correlation"], 0.999
        )


if __name__ == "__main__":
    unittest.main()

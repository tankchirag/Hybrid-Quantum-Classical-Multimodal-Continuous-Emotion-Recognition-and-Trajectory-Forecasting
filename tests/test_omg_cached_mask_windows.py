import unittest
import numpy as np
from tools.audit.audit_omg_cached_mask_windows import count_windows

class WindowMaskTests(unittest.TestCase):
    def test_exact_fully_observed(self):
        times=np.arange(1,21)*0.5
        mask=np.ones(20,dtype=bool)
        report=count_windows(times,{m:mask for m in ('video','audio','text')},T=10,H=10,hz=2,stride=1,thresholds=(1,5,10))
        self.assertEqual(report['continuous_grid_candidates'],1)
        self.assertEqual(report['complete_each'],1)
        self.assertEqual(report['threshold_counts'],{'1':1,'5':1,'10':1})
    def test_future_observations_do_not_count(self):
        times=np.arange(1,21)*0.5
        mask=np.zeros(20,dtype=bool)
        mask[10:]=True
        report=count_windows(times,{m:mask for m in ('video','audio','text')},T=10,H=10,hz=2,stride=1,thresholds=(1,10))
        self.assertEqual(report['at_least_one_each'],0)
        self.assertEqual(report['threshold_counts']['1'],0)
    def test_gap_refused(self):
        times=np.arange(1,21)*0.5
        times[10:]+=3
        mask=np.ones(20,dtype=bool)
        report=count_windows(times,{m:mask for m in ('video','audio','text')},T=10,H=10,hz=2,stride=1,thresholds=(1,))
        self.assertEqual(report['continuous_grid_candidates'],0)
    def test_partial_threshold(self):
        times=np.arange(1,21)*0.5
        masks={m:np.ones(20,dtype=bool) for m in ('video','audio','text')}
        masks['text'][:7]=False
        r=count_windows(times,masks,T=10,H=10,hz=2,stride=1,thresholds=(1,3,5,10))
        self.assertEqual(r['threshold_counts'],{'1':1,'3':1,'5':0,'10':0})

if __name__=='__main__': unittest.main()

# Additional tests for split-aware cache partition provenance.
import csv
import json
import tempfile
from pathlib import Path
from tools.audit.audit_omg_cached_mask_windows import (
    cache_partition_policy, validate_cached_assignment, sha256,
)


class SplitAwarePartitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / 'pilot_cache_manifest.csv'
        self.cache.write_text('partition,source_id\nvalidation,dev_source\n', encoding='utf-8')
        self.assignment = self.root / 'source_split_candidate.csv'
        self.assignment.write_text('source_id,assigned_partition\ndev_source,validation\n', encoding='utf-8')

    def write_summary(self, policy='candidate_source_disjoint_development_only', digest=None):
        (self.root / 'pilot_cache_summary.json').write_text(json.dumps({
            'experimental_partition_policy': policy,
            'source_split_candidate_sha256': digest if digest is not None else sha256(self.assignment),
        }), encoding='utf-8')

    def test_internal_validation_is_not_official_validation(self):
        self.write_summary()
        policy = cache_partition_policy(self.cache, self.assignment)
        self.assertEqual(validate_cached_assignment(
            {'partition': 'validation', 'source_id': 'dev_source'},
            {'dev_source': 'validation'}, policy), 'validation')

    def test_mismatch_digest_rejected(self):
        self.write_summary(digest='0' * 64)
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            cache_partition_policy(self.cache, self.assignment)

    def test_test_source_rejected_in_development_cache(self):
        self.write_summary()
        policy = cache_partition_policy(self.cache, self.assignment)
        with self.assertRaisesRegex(ValueError, 'local test source'):
            validate_cached_assignment({'partition': 'validation', 'source_id': 'x'},
                                       {'x': 'test'}, policy)

    def test_old_cache_official_validation_still_protected(self):
        policy = cache_partition_policy(self.cache, self.assignment)
        self.assertEqual(policy, 'original_partition_legacy')
        with self.assertRaisesRegex(ValueError, 'original validation'):
            validate_cached_assignment({'partition': 'validation', 'source_id': 'dev_source'},
                                       {'dev_source': 'validation'}, policy)

    def test_wrong_cached_assignment_rejected(self):
        self.write_summary()
        policy = cache_partition_policy(self.cache, self.assignment)
        with self.assertRaisesRegex(ValueError, 'assignment mismatch'):
            validate_cached_assignment({'partition': 'train', 'source_id': 'dev_source'},
                                       {'dev_source': 'validation'}, policy)

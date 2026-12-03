"""No dataset and no CUDA required for contract/sampler tests."""
import unittest
from training.train_case_v2_b2_fold1 import partition_batches, GroupedWindowBatchSampler

class Dummy:
    rows=[(None,None,0,1,6,1)]*5+[(None,None,0,1,7,2)]*4
    def __len__(self): return len(self.rows)

class RunnerTests(unittest.TestCase):
    def test_grouped_batch_sampler(self):
        ds=Dummy(); s=GroupedWindowBatchSampler(ds,2,42)
        first=list(iter(s)); second=list(iter(s))
        self.assertEqual(len(first),len(s))
        self.assertEqual(sorted(i for batch in first for i in batch),list(range(9)))
        for batch in first:
            self.assertLessEqual(len(batch),2)
            self.assertEqual(len({(ds.rows[i][4],ds.rows[i][5]) for i in batch}),1)
        self.assertNotEqual(first,second)
    def test_determinism(self):
        self.assertEqual(partition_batches(Dummy.rows,2,42),partition_batches(Dummy.rows,2,42))
if __name__=='__main__': unittest.main()

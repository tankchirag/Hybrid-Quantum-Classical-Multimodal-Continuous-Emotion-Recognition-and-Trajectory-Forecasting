import unittest
import numpy as np
from tools.audit.audit_omg_annotation_mask_support import count_joint_support

class JointSupportTests(unittest.TestCase):
    def setUp(self):
        self.times=np.arange(1,21,dtype=float)*.5
        self.masks={m:np.ones(20,dtype=bool) for m in ('video','audio','text')}
    def test_complete_annotation_supported(self):
        a=np.ones(20,dtype=bool)
        r=count_joint_support(self.times,self.masks,a,T=10,H=10,thresholds=(5,10))
        self.assertEqual(r['annotation_supported_T_plus_H'],1)
        self.assertEqual(r['both_supported_mask_threshold_counts']['10'],1)
    def test_future_annotation_gap_blocks_all_thresholds(self):
        a=np.ones(20,dtype=bool); a[12]=False
        r=count_joint_support(self.times,self.masks,a,T=10,H=10,thresholds=(5,10))
        self.assertEqual(r['annotation_supported_history_T'],1)
        self.assertEqual(r['annotation_supported_future_H'],0)
        self.assertEqual(r['both_supported_mask_threshold_counts']['5'],0)
        self.assertEqual(r['history_mask_threshold_counts_without_target_check']['10'],1)
    def test_future_sensor_masks_ignored(self):
        a=np.ones(20,dtype=bool)
        for m in self.masks: self.masks[m][10:]=False
        r=count_joint_support(self.times,self.masks,a,T=10,H=10,thresholds=(10,))
        self.assertEqual(r['both_supported_mask_threshold_counts']['10'],1)
    def test_missing_history_video_threshold(self):
        a=np.ones(20,dtype=bool)
        self.masks['video'][:10]=False; self.masks['video'][:4]=True
        r=count_joint_support(self.times,self.masks,a,T=10,H=10,thresholds=(3,5))
        self.assertEqual(r['both_supported_mask_threshold_counts']['3'],1)
        self.assertEqual(r['both_supported_mask_threshold_counts']['5'],0)
    def test_grid_gap_not_counted(self):
        t=self.times.copy(); t[10:]+=1
        a=np.ones(20,dtype=bool)
        r=count_joint_support(t,self.masks,a,T=10,H=10,thresholds=(5,))
        self.assertEqual(r['continuous_grid_candidates'],0)
    def test_invalid_mask_shape_refused(self):
        a=np.ones(20,dtype=bool)
        self.masks['text']=self.masks['text'][:-1]
        with self.assertRaises(ValueError):
            count_joint_support(self.times,self.masks,a)

if __name__=='__main__': unittest.main()

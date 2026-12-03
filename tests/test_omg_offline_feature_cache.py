"""Synthetic, no-media/no-model tests for Phase 2C cache pilot contracts."""
from __future__ import annotations
import csv
import json
import tempfile
import unittest
import sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np

from datasets.preprocessing.omg.offline_feature_cache import (
    load_sequences, make_grid, text_availability, validate_cache, atomic_npz, sha256,
)
from datasets.loaders.cached_multimodal_feature_dataset import CachedMultimodalFeatureDataset


def write(path, records):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.text=self.root/'enriched.csv'; self.media=self.root/'media.csv'
        self.base=[
            {'sample_id':'a','partition':'train','source_id':'shared','sequence_id':'s1','start_time':'0','end_time':'1','transcript':'alpha'},
            {'sample_id':'b','partition':'validation','source_id':'shared','sequence_id':'s2','start_time':'0','end_time':'2','transcript':'beta'},
            {'sample_id':'c','partition':'train','source_id':'private','sequence_id':'s3','start_time':'0','end_time':'2','transcript':'gamma'},
        ]
        self.media_rows=[{k:v for k,v in r.items() if k in ('sample_id','partition','source_id','sequence_id')} | {'media_eligible_basic':'true','media_path':'/missing/video.mkv'} for r in self.base]
        write(self.text,self.base);write(self.media,self.media_rows)

    def test_strict_source_quarantine(self):
        groups=load_sequences(self.text,self.media,'validation_priority')
        self.assertEqual({k[1] for k in groups if k[0]=='train'},{'private'})
        self.assertEqual({k[1] for k in groups if k[0]=='validation'},{'shared'})
        self.assertEqual(sum(map(len,groups.values())),2)

    def test_mismatched_join_fails_closed(self):
        wrong=[dict(r) for r in self.media_rows];wrong[0]['sequence_id']='wrong'
        write(self.media,wrong)
        with self.assertRaisesRegex(ValueError,'mismatch'):
            load_sequences(self.text,self.media)

    def test_duplicate_identity_fails_closed(self):
        write(self.media,self.media_rows+[self.media_rows[0]])
        with self.assertRaisesRegex(ValueError,'duplicate'):
            load_sequences(self.text,self.media)

    def test_transcript_causal_release(self):
        rows=[{'start':0.,'end':1.,'sample_id':'a','transcript':'first'},
              {'start':1.5,'end':2.5,'sample_id':'b','transcript':'second'}]
        ts=np.array([.5,1.,1.5,2.,2.5,3.])
        self.assertEqual([x[1] if x else None for x in text_availability(ts,rows)],
                         [None,'a','a','a','b','b'])
        self.assertEqual(make_grid(rows,2,20).tolist(),[.5,1.,1.5,2.,2.5])

    def test_no_nan_or_fake_missing_features(self):
        arrays={'times':np.array([.5,1.]),'audio_features':np.array([[1.,0.],[0.,0.]],dtype='float32'),
                'audio_mask':np.array([True,False])}
        self.assertTrue(validate_cache(arrays,{'audio':2}))
        arrays['audio_features'][1,0]=2.
        with self.assertRaisesRegex(ValueError,'nonzero missing'):
            validate_cache(arrays,{'audio':2})

    def test_loader_hash_and_modalities_no_encoder_inference(self):
        folder=self.root/'cache';(folder/'train').mkdir(parents=True)
        arr={'times':np.array([.5,1.],dtype='float64')}
        for mod in ('video','audio','text'):
            arr[f'{mod}_features']=np.ones((2,3),dtype='float32')
            arr[f'{mod}_mask']=np.ones(2,dtype=bool)
        cache=folder/'train'/'sample.npz';atomic_npz(cache,arr)
        rows=[{'dataset':'omg_emotion','partition':'train','source_id':'source1','sequence_id':'seq1',
               'cache_path':'train/sample.npz','cache_sha256':sha256(cache),'time_start':'.5','time_end':'1',
               'time_steps':'2','utterance_count':'1','utterance_sample_ids':'a',
               'feature_dims_json':json.dumps({m:3 for m in ('video','audio','text')}),
               'status':'feature_cache_pilot_not_training_manifest'}]
        manifest=folder/'pilot_cache_manifest.csv';write(manifest,rows)
        dataset=CachedMultimodalFeatureDataset(manifest,return_tensors=False)
        item=dataset[0]
        self.assertEqual(item['modalities']['video'].shape,(2,3))
        self.assertEqual(item['target_status'],'not_generated')
        cache.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'SHA256'):
            dataset[0]

    def test_path_escape_rejected(self):
        folder=self.root/'cache';folder.mkdir()
        rows=[{'dataset':'omg_emotion','partition':'train','source_id':'a','sequence_id':'b',
               'cache_path':'../../outside.npz','cache_sha256':'unused',
               'feature_dims_json':'{}','status':'feature_cache_pilot_not_training_manifest'}]
        manifest=folder/'pilot_cache_manifest.csv';write(manifest,rows)
        with self.assertRaisesRegex(ValueError,'invalid cache path'):
            CachedMultimodalFeatureDataset(manifest)

    def test_pilot_end_to_end_fake_backbones_no_raw_inference(self):
        from unittest.mock import patch
        from datasets.preprocessing.omg.offline_feature_cache import cache_pilot, pilot_plan
        fake_media=self.root/'exists.mkv'
        fake_media.write_bytes(b'placeholder-only')
        rows=[dict(r) for r in self.media_rows]
        for r in rows:
            r['media_path']=str(fake_media)
        write(self.media,rows)
        cfg={'temporal':{'frequency_hz':2.0}, 'modalities':{'video':True,'audio':True,'text':True},
             'offline_features':{'source_policy':'validation_priority','device':'cpu',
                 'pilot_sequences_per_partition':1,'pilot_max_steps_per_sequence':4,
                 'audio_context_seconds':2.0,'models':{'video':'mock','audio':'mock','text':'mock'}}}
        selected, plan=pilot_plan(self.text,self.media,cfg)
        self.assertEqual(len(selected),2)
        class FakeCapture:
            def isOpened(self):return True
            def set(self,*args):return True
            def read(self):return True,np.zeros((3,3,3),dtype='uint8')
            def release(self):pass
        class FakeBackbone:
            models={'video':'mock','audio':'mock','text':'mock'}
            dims={'video':2,'audio':2,'text':2}
            def encode_video(self,frame):return np.array([1.,2.],dtype='float32')
            def encode_audio(self,wav,sr):return np.array([3.,4.],dtype='float32')
            def encode_text(self,text):return np.array([5.,6.],dtype='float32')
        def factory(models,device,enabled):return FakeBackbone()
        # Fake the OpenCV interface: a pure unit test must not require cv2 installed.
        fake_cv2=SimpleNamespace(VideoCapture=lambda path: FakeCapture(),
                                 CAP_PROP_POS_MSEC=0, COLOR_BGR2RGB=1,
                                 cvtColor=lambda frame, code: frame[:, :, ::-1])
        with patch.dict(sys.modules, {'cv2':fake_cv2}), patch(
            'datasets.preprocessing.omg.offline_feature_cache.decode_audio_segment',
            return_value=np.ones(1600,dtype='float32')):
            result=cache_pilot(self.text,self.media,self.root/'cache',cfg,backbone_factory=factory)
        self.assertEqual(result['by_partition'],{'train':1,'validation':1})
        ds=CachedMultimodalFeatureDataset(self.root/'cache'/'pilot_cache_manifest.csv',return_tensors=False)
        self.assertEqual(len(ds),2)
        first=ds[0]
        self.assertFalse(first['modality_masks']['text'][0])
        self.assertTrue(first['modality_masks']['text'][-1])
        with self.assertRaises(FileExistsError):
            with patch.dict(sys.modules, {'cv2':fake_cv2}):
                cache_pilot(self.text,self.media,self.root/'cache',cfg,backbone_factory=factory)

if __name__=='__main__':unittest.main()

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from tools.audit.audit_omg_full_cache import audit, safe_cached_path

class CacheAuditTests(unittest.TestCase):
    def _fixture(self, root):
        cache=root/'cache'; (cache/'train').mkdir(parents=True)
        npz=cache/'train'/'sample.npz'
        kwargs={k:np.ones((4,dim),dtype=np.float32) for k,dim in {'video':512,'audio':768,'text':384}.items()}
        kwargs.update({f'{m}_mask':np.ones(4,dtype=np.bool_) for m in ('video','audio','text')})
        kwargs['timestamps']=np.arange(4,dtype=np.float32)/2
        np.savez_compressed(npz,**kwargs)
        manifest=cache/'pilot_cache_manifest.csv'
        cols=['partition','source_id','sequence_id','cache_path','cache_sha256','time_start','time_end','time_steps','feature_dims_json','status']
        with manifest.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerow(dict(partition='train',source_id='src',sequence_id='seq',cache_path='train/sample.npz',cache_sha256=hashlib.sha256(npz.read_bytes()).hexdigest(),time_start='0',time_end='1.5',time_steps='4',feature_dims_json=json.dumps({'video':512,'audio':768,'text':384}),status='feature_cache_pilot_not_training_manifest'))
        split=root/'candidate.csv'
        split.write_text('source_id,experimental_partition\nsrc,train\n')
        return cache,split,npz

    def test_hash_and_schema(self):
        with TemporaryDirectory() as d:
            cache,split,_=self._fixture(Path(d))
            self.assertEqual(audit(cache,split)['result'],'PASS')

    def test_actual_cache_npz_schema_passes(self):
        with TemporaryDirectory() as d:
            cache, split, npz = self._fixture(Path(d))
            with np.load(npz, allow_pickle=False) as data:
                values = {k: data[k] for k in data.files}
            values['times'] = values.pop('timestamps')
            values = {k.replace('video', 'video').replace('audio', 'audio'): v for k,v in values.items()}
            for m in ('video','audio','text'):
                values[f'{m}_features'] = values.pop(m)
            np.savez_compressed(npz,**values)
            self._update_hash(cache,npz)
            self.assertEqual(audit(cache,split)['result'],'PASS')

    def _update_hash(self, cache, npz):
        manifest = cache/'pilot_cache_manifest.csv'
        with manifest.open(newline='') as f:
            reader=csv.DictReader(f); cols=reader.fieldnames; rows=list(reader)
        rows[0]['cache_sha256']=hashlib.sha256(npz.read_bytes()).hexdigest()
        with manifest.open('w',newline='') as f:
            writer=csv.DictWriter(f, fieldnames=cols); writer.writeheader(); writer.writerows(rows)

    def test_missing_one_modality_mask_fails(self):
        with TemporaryDirectory() as d:
            cache,split,npz=self._fixture(Path(d))
            with np.load(npz,allow_pickle=False) as data:
                values={k:data[k] for k in data.files if k!='text_mask'}
            np.savez_compressed(npz,**values)
            self._update_hash(cache,npz)
            result=audit(cache,split)
            self.assertNotEqual(result['result'],'PASS')
            self.assertTrue(any('missing text_mask' in x for x in result['problems']))

    def test_wrong_feature_dimension_fails(self):
        with TemporaryDirectory() as d:
            cache,split,npz=self._fixture(Path(d))
            with np.load(npz,allow_pickle=False) as data:
                values={k:data[k] for k in data.files}
            values['audio']=np.zeros((4,384),dtype=np.float32)
            np.savez_compressed(npz,**values)
            self._update_hash(cache,npz)
            result=audit(cache,split)
            self.assertNotEqual(result['result'],'PASS')
            self.assertTrue(any('audio invalid shape' in x for x in result['problems']))

    def test_corruption_detected(self):
        with TemporaryDirectory() as d:
            cache,split,npz=self._fixture(Path(d))
            with npz.open('ab') as f:f.write(b'corrupted')
            self.assertNotEqual(audit(cache,split)['result'],'PASS')

    def test_source_leak_detected(self):
        with TemporaryDirectory() as d:
            cache,split,_=self._fixture(Path(d))
            split.write_text('source_id,experimental_partition\nsrc,local_test\n')
            self.assertNotEqual(audit(cache,split)['result'],'PASS')

    def test_unrelated_excluded_candidate_is_accepted(self):
        # Excluded rows are part of the actual source-split candidate schema.
        with TemporaryDirectory() as d:
            cache, split, _ = self._fixture(Path(d))
            split.write_text('source_id,assigned_partition,original_partitions,excluded_reason\n'
                             'src,train,train,\n'
                             'quarantined,excluded,train;validation,quarantined_cross_partition_without_eligible_validation\n')
            result = audit(cache, split)
            self.assertEqual(result['result'], 'PASS')

    def test_excluded_source_cannot_appear_in_cache(self):
        with TemporaryDirectory() as d:
            cache, split, _ = self._fixture(Path(d))
            split.write_text('source_id,assigned_partition\nsrc,excluded\n')
            result = audit(cache, split)
            self.assertNotEqual(result['result'], 'PASS')
            self.assertTrue(any('candidate assignment' in x for x in result['problems']))

    def test_conflicting_candidate_assignment_is_rejected(self):
        with TemporaryDirectory() as d:
            cache, split, _ = self._fixture(Path(d))
            split.write_text('source_id,assigned_partition\nsrc,train\nsrc,excluded\n')
            with self.assertRaises(ValueError):
                audit(cache, split)

    def test_path_escape_rejected(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                safe_cached_path(Path(d),'../other.npz')

if __name__ == '__main__': unittest.main()

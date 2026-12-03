"""Scope tests for safe real audio/text pilot."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import yaml
from tools.preprocessing.build_omg_feature_cache import main

class PilotScopeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.config=self.root/'omg.yaml'
        self.config.write_text(yaml.safe_dump({'modalities': {'video': True, 'audio': True, 'text': True}, 'offline_features': {'models': {'video':'AffectNet-checkpoint-pending','audio':'w2v','text':'MiniLM'}}}),encoding='utf-8')

    def test_audio_text_override_does_not_change_config_file(self):
        before=self.config.read_bytes()
        def plan(a,b,c):
            self.assertEqual(c['modalities'], {'video':False,'audio':True,'text':True})
            return [],{'enabled_modalities':['audio','text']}
        output=io.StringIO()
        with patch('tools.preprocessing.build_omg_feature_cache.pilot_plan', side_effect=plan):
            with contextlib.redirect_stdout(output):
                main(['--config',str(self.config),'--pilot-modalities','audio,text','--plan-only'])
        self.assertEqual(before,self.config.read_bytes())
        result=json.loads(output.getvalue())
        self.assertFalse(result['approved_final_three_modality_benchmark'])
        self.assertEqual(result['pilot_scope'],'audio_text_only_video_unvalidated')

    def test_two_modality_cache_rejects_default_output_path(self):
        with self.assertRaisesRegex(ValueError,'distinct --output-dir'):
            main(['--config',str(self.config),'--pilot-modalities','audio,text'])

    def test_original_three_modality_behavior_unchanged(self):
        def plan(a,b,c):
            self.assertTrue(c['modalities']['video'])
            return [], {'enabled_modalities':['video','audio','text']}
        with patch('tools.preprocessing.build_omg_feature_cache.pilot_plan', side_effect=plan):
            with contextlib.redirect_stdout(io.StringIO()):
                main(['--config',str(self.config),'--plan-only'])

if __name__=='__main__': unittest.main()

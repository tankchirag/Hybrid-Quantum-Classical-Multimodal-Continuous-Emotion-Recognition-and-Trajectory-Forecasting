"""Small offline tests; no Hugging Face model downloads."""
import unittest
import torch
from models.encoders.pretrained.wav2vec2_extractor import verify_position_conv_from_checkpoint
from models.encoders.pretrained import FrozenBackbones


class ConvWithParam(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(2, 4, kernel_size=3, groups=1)
        torch.nn.utils.parametrizations.weight_norm(self.conv, name='weight', dim=2)


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Module()
        self.encoder.pos_conv_embed = ConvWithParam()


class TestWeights(unittest.TestCase):
    def test_import_and_existing_modality_names(self):
        from models.encoders.pretrained import Wav2Vec2Extractor, MiniLMExtractor
        self.assertEqual(Wav2Vec2Extractor.modality, 'audio')
        self.assertEqual(MiniLMExtractor.modality, 'text')

    def test_video_fails_closed_before_download(self):
        with self.assertRaisesRegex(RuntimeError, 'AffectNet'):
            FrozenBackbones({'video': 'pending'}, device='cpu', enabled=('video',))

    def test_legacy_weight_norm_exact_restore(self):
        m = FakeModel()
        sd = m.encoder.pos_conv_embed.conv.state_dict()
        g, v = sd['parametrizations.weight.original0'], sd['parametrizations.weight.original1']
        ckpt = {
          'wav2vec2.encoder.pos_conv_embed.conv.weight_g': torch.ones_like(g) * 2,
          'wav2vec2.encoder.pos_conv_embed.conv.weight_v': torch.ones_like(v) * 3,
        }
        out = verify_position_conv_from_checkpoint(m, ckpt)
        self.assertTrue(out['legacy_position_conv_verified'])
        after = m.encoder.pos_conv_embed.conv.state_dict()
        self.assertTrue(torch.equal(after['parametrizations.weight.original0'], ckpt['wav2vec2.encoder.pos_conv_embed.conv.weight_g']))
        self.assertTrue(torch.equal(after['parametrizations.weight.original1'], ckpt['wav2vec2.encoder.pos_conv_embed.conv.weight_v']))

    def test_checkpoint_mismatch_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, 'lacks'):
            verify_position_conv_from_checkpoint(FakeModel(), {})

if __name__ == '__main__':
    unittest.main()

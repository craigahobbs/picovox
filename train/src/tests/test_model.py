# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import os
import tempfile
import unittest

import torch

from picovox_train import model, params

from .helpers import tiny_config


# A batch of two token sequences (the second padded) and their durations (10 ms frames)
def token_batch():
    tokens = torch.tensor([[model.BOS, 20, 30, model.WORD, 25, 5], [model.BOS, 40, 41, 5, model.PAD, model.PAD]])
    durations = torch.tensor([[1, 3, 4, 0, 2, 3], [0, 2, 2, 1, 0, 0]])
    return tokens, durations


class TestModel(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)

    def test_is_boundary(self):
        tokens = torch.tensor([model.PAD, model.BOS, model.WORD, 4, 8, model.FIRST_PHONE])
        self.assertEqual(model.is_boundary(tokens).tolist(), [False, False, True, True, True, False])

    def test_layers(self):
        mask = torch.ones(2, 5, 1)
        x = torch.randn(2, 5, 8)
        self.assertEqual(model.DepthwiseConv(8, 3)(x).shape, (2, 5, 8))
        attention = model.SelfAttention(8, 2, 0.0)
        # A padded key changes nothing for the others
        padded = torch.cat([x, torch.randn(2, 1, 8)], dim=1)
        padded_mask = torch.cat([mask, torch.zeros(2, 1, 1)], dim=1)
        self.assertTrue(torch.allclose(attention(padded, padded_mask)[:, :5], attention(x, mask), atol=1e-6))

    def test_film(self):
        block = model.FiLMConvFFN(8, 16, 3, 0.0, 4)
        x = torch.randn(1, 5, 8)
        mask = torch.ones(1, 5, 1)
        # Zero at initialization - unconditioned
        output = block(x, mask, torch.randn(1, 1, 4))
        self.assertEqual(output.shape, (1, 5, 8))
        self.assertTrue(torch.allclose(output, block(x, mask, torch.randn(1, 1, 4))))
        hidden = torch.nn.functional.silu(block.conv(torch.nn.functional.silu(block.inner(block.norm(x)))))
        self.assertTrue(torch.allclose(output, x + block.outer(hidden)))

    def test_parameter_count(self):
        self.assertEqual(model.parameter_count(torch.nn.Linear(3, 2)), 8)
        network = model.MultiModel(tiny_config(speakers=4))
        self.assertEqual(model.core_parameter_count(network),
                         model.parameter_count(network) - 4 * network.config['speakerDim'] - 4 * params.EQ_BAND_COUNT)

    def test_save_checkpoint(self):
        # Written beside its path, then moved there - replacing the last
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'last.pt')
            model.save_checkpoint({'step': 1}, path)
            model.save_checkpoint({'step': 2}, path)
            self.assertEqual(torch.load(path, weights_only=False), {'step': 2})
            self.assertEqual(os.listdir(directory), ['last.pt'])

    def test_multi_model(self):
        network = model.MultiModel(tiny_config(), priors={'f0': 150})
        self.assertEqual(network.config['dim'], 16)
        self.assertEqual(network.config['kind'], 'multi')
        # The head starts at the priors
        frames = network.parameters_from_unit(torch.sigmoid(network.head.bias[:params.COUNT])[None, None]).detach()
        self.assertAlmostEqual(float(frames[0, 0, params.INDEX['f0']]), 150, delta=1)
        self.assertAlmostEqual(float(frames[0, 0, params.INDEX['jitter']]), 0.005, places=6)
        self.assertAlmostEqual(float(frames[0, 0, params.INDEX['shimmer']]), 0.02, places=6)
        # The default config
        self.assertEqual(model.MultiModel().config['dim'], 128)

    def test_forward(self):
        network = model.MultiModel(tiny_config()).eval()
        tokens, durations = token_batch()
        outputs = network(tokens, durations, torch.tensor([0, 0]))
        self.assertEqual(outputs['duration'].shape, (2, 6, 3))
        self.assertEqual(outputs['unit'].shape, (2, 26, params.COUNT))
        self.assertEqual(outputs['frameMask'].shape, (2, 13, 1))
        self.assertEqual(outputs['frameMask'][1, :, 0].sum().item(), 5)
        self.assertTrue(((outputs['unit'] > 0) & (outputs['unit'] < 1)).all())
        # Each frame's token and its position within it (0 past the durations)
        self.assertEqual(outputs['tokenIndex'][1].tolist(), [1, 1, 2, 2, 3] + [5] * 8)
        self.assertEqual(outputs['position'][1, :5].tolist(), [0.25, 0.75, 0.25, 0.75, 0.5])
        self.assertEqual(outputs['position'][1, 5:].tolist(), [0.0] * 8)
        # A known frame count, the speaker, and a speaker vector
        speaker = torch.tensor([1, 0])
        spoken = network(tokens, durations, speaker, frame_count=16)
        self.assertEqual(spoken['unit'].shape, (2, 32, params.COUNT))
        vector = network(tokens, durations, torch.tensor([0, 0]), speaker_vector=network.speaker(speaker), frame_count=16)
        self.assertTrue(torch.allclose(vector['unit'], spoken['unit']))

    def test_condition(self):
        network = model.MultiModel(tiny_config())
        speaker = torch.tensor([1, 0])
        # The speaker's row, or a given vector
        condition = network.condition(speaker)
        self.assertEqual(condition.shape, (2, 1, 4))
        self.assertTrue(torch.equal(condition[:, 0], network.speaker.weight[speaker]))
        vector = torch.ones(2, 4)
        self.assertTrue(torch.equal(network.condition(speaker, vector)[:, 0], vector))
        # The equalizer of ids
        with torch.no_grad():
            network.eq_free.normal_()
        table = params.EQ_RANGE_DB * torch.tanh(network.eq_free)
        self.assertTrue(torch.allclose(network.eq(speaker), table[speaker]))

    def test_predicted_durations(self):
        tokens = torch.tensor([[model.BOS, 20, model.WORD, 21, 5, model.PAD]])
        outputs = torch.zeros(1, 6, 3)
        outputs[..., 0] = torch.log1p(torch.tensor([2.0, 2.4, 9.0, 0.2, 3.0, 7.0]))
        outputs[..., 1] = torch.tensor([5.0, 0.0, -5.0, 0.0, 5.0, 0.0])
        outputs[..., 2] = torch.log1p(torch.tensor([4.0, 0.0, 6.0, 0.0, 2.6, 0.0]))
        durations = model.MultiModel.predicted_durations(outputs, tokens)
        # <bos> paused (4), the phone 2.4, the word boundary unpaused, a phone clamped to 1, the period paused (2.6), padding 0
        self.assertEqual(durations.tolist(), [[4, 2, 0, 1, 3, 0]])
        self.assertEqual(durations.dtype, torch.long)

    def test_regulate(self):
        features = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
        durations = torch.tensor([[2, 0, 3]])
        regulated, positions, mask, token_index = model.MultiModel.regulate(features, durations)
        self.assertEqual(regulated[0, :, 0].tolist(), [0.0, 0.0, 4.0, 4.0, 4.0])
        self.assertEqual(token_index.tolist(), [[0, 0, 2, 2, 2]])
        self.assertTrue(torch.allclose(positions[0, :, 0], torch.tensor([0.25, 0.75, 0.5 / 3, 1.5 / 3, 2.5 / 3])))
        self.assertEqual(positions.shape, (1, 5, 5))
        self.assertAlmostEqual(float(positions[0, 0, 0]), 0.25)
        self.assertAlmostEqual(float(positions[0, 4, 1]), 1 - 2.5 / 3, places=6)
        self.assertEqual(mask[0, :, 0].tolist(), [1.0] * 5)
        # A longer frame count is masked past the durations
        regulated, _, mask, _ = model.MultiModel.regulate(features, durations, frame_count=7)
        self.assertEqual(mask[0, :, 0].tolist(), [1.0] * 5 + [0.0] * 2)
        self.assertEqual(regulated[0, 6].tolist(), [0.0, 0.0])
        # All-zero durations give one frame
        _, _, mask, _ = model.MultiModel.regulate(features, torch.zeros(1, 3, dtype=torch.long))
        self.assertEqual(mask.shape, (1, 1, 1))

    def test_interpolate(self):
        # The head speaks one frame a decoder frame - the sub-frame after it is halfway to the next frame's, and the
        # last frame's (of each utterance, whatever the batch's padding) its own
        network = model.MultiModel(tiny_config(interpolate=True), priors={'f0': 150}).eval()
        self.assertEqual(network.head.weight.shape, (params.COUNT, network.config['decoderDim']))
        self.assertEqual(model.MultiModel(tiny_config()).head.weight.shape[0], 2 * params.COUNT)
        tokens, durations = token_batch()
        unit = network(tokens, durations, torch.tensor([0, 0]))['unit'].detach()
        self.assertEqual(unit.shape, (2, 26, params.COUNT))
        self.assertTrue(torch.allclose(unit[0, 1:24:2], 0.5 * (unit[0, 0:23:2] + unit[0, 2:25:2]), atol=1e-6))
        self.assertTrue(torch.equal(unit[0, 25], unit[0, 24]))
        self.assertTrue(torch.allclose(unit[1, 1:8:2], 0.5 * (unit[1, 0:7:2] + unit[1, 2:9:2]), atol=1e-6))
        self.assertTrue(torch.equal(unit[1, 9], unit[1, 8]))
        self.assertFalse(torch.allclose(unit[0, 0], unit[0, 2]))
        frames = network.infer(tokens, torch.tensor([0, 0]))['values']
        self.assertEqual(frames.shape[1] % 2, 1)
        self.assertTrue(torch.equal(frames[:, -1], frames[:, -2]))

    def test_infer(self):
        network = model.MultiModel(tiny_config()).eval()
        tokens, _ = token_batch()
        result = network.infer(tokens, torch.tensor([0, 0]))
        self.assertEqual(result['durations'].shape, (2, 6))
        frame_count = result['values'].shape[1]
        self.assertEqual(frame_count, 2 * int(result['durations'].sum(dim=1).max().clamp(min=1)) + 1)
        self.assertEqual(result['frames'].tolist(), (result['durations'].sum(dim=1) * 2 + 1).tolist())
        self.assertTrue(torch.equal(result['values'][:, -1], result['values'][:, -2]))
        self.assertFalse(result['values'].requires_grad)
        spoken = network.infer(tokens, speaker=torch.tensor([1, 1]))
        self.assertEqual(spoken['values'].shape[-1], params.COUNT)

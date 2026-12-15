# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import math
import unittest

import numpy
import torch

from picovox_train import losses, model, params, spectral

from .helpers import tiny_config


class TestLosses(unittest.TestCase):

    def test_priors(self):
        self.assertEqual(set(losses.PRIORS['female']), set(losses.PRIORS['male']))
        self.assertEqual(losses.F_INDEX, [params.INDEX[f'f{number}'] for number in range(1, 7)])

    def test_f0_track(self):
        f0 = numpy.array([0.0, 100.0, 0.0, 200.0, 0.0])
        voiced = numpy.array([False, True, False, True, False])
        track = losses.f0_track(f0, voiced, 5, 50.0, 400.0)
        self.assertEqual(track.dtype, numpy.float32)
        self.assertEqual(len(track), 11)
        # Held at the ends, log-interpolated between
        self.assertAlmostEqual(float(track[0]), 100.0, places=3)
        self.assertAlmostEqual(float(track[-1]), 200.0, places=3)
        self.assertAlmostEqual(float(track[5]), math.sqrt(100 * 200), places=2)
        # Within the speaker's range
        self.assertEqual(float(losses.f0_track(f0, voiced, 5, 150.0, 180.0).min()), 150.0)
        # Too few voiced frames - the range's geometric middle
        flat = losses.f0_track(f0, numpy.zeros(5, dtype=bool), 5, 100.0, 400.0)
        self.assertTrue(numpy.allclose(flat, 200.0))

    def test_spectral_loss(self):
        generator = torch.Generator().manual_seed(0)
        target = torch.randn(2, 4096, generator=generator)
        predicted = target + 0.1 * torch.randn(2, 4096, generator=generator)
        same = losses.spectral_loss(target, target, 16000, 7000.0)
        self.assertLess(float(same), 1e-3)
        loss = losses.spectral_loss(predicted, target, 16000, 7000.0)
        self.assertGreater(float(loss), float(same))
        # (a zero magnitude has a finite gradient in the log-mel terms - their epsilon)
        silent = torch.zeros(1, 4096, requires_grad=True)
        losses.spectral_loss(silent, target[:1], 16000, 7000.0).backward()
        self.assertTrue(torch.isfinite(silent.grad).all())
        # The mel banks are cached per rate, size, band, and device
        self.assertIs(losses.mel_bank(16000, 1024, 7000.0, 'cpu'), losses.mel_bank(16000, 1024, 7000.0, 'cpu'))
        self.assertEqual(losses.mel_bank(16000, 256, 7000.0, 'cpu').shape, (32, 129))
        # The loss's constants made ahead of its compiled calls - the windows and mel banks it reads
        losses.spectral_loss_constants(16000, 6000.0, torch.device('cpu'))
        self.assertIs(losses.mel_bank(16000, 1024, 6000.0, 'cpu'), losses.mel_bank(16000, 1024, 6000.0, torch.device('cpu')))
        self.assertIs(spectral.hann(2048, 'cpu'), spectral.hann(2048, torch.device('cpu')))

    def test_duration_loss(self):
        tokens = torch.tensor([[model.BOS, 20, model.WORD, 21, 5, model.PAD]])
        durations = torch.tensor([[2, 3, 0, 4, 5, 0]])
        target = torch.log1p(durations.float())
        outputs = torch.stack([target, torch.where(durations > 0, 20.0, -20.0), target], dim=-1)
        phone, pause, paused = losses.duration_loss(outputs, tokens, durations)
        self.assertLess(float(phone), 1e-9)
        self.assertLess(float(pause), 1e-6)
        self.assertLess(float(paused), 1e-9)
        wrong = torch.zeros_like(outputs)
        phone, pause, paused = losses.duration_loss(wrong, tokens, durations, edge_weight=1.0)
        self.assertAlmostEqual(float(phone), float((target[0, [1, 3]] ** 2).mean()), places=6)
        self.assertAlmostEqual(float(pause), math.log(2), places=5)
        self.assertAlmostEqual(float(paused), float((target[0, [0, 4]] ** 2).mean()), places=5)

    def test_duration_loss_mean(self):
        # The gamma deviance - none at the durations, and least at their mean (the MSE of logs, at their geometric mean)
        tokens = torch.tensor([[model.BOS, 20, model.WORD, 21, 5, model.PAD]])
        durations = torch.tensor([[2, 3, 0, 4, 5, 0]])
        target = torch.log1p(durations.float())
        outputs = torch.stack([target, torch.where(durations > 0, 20.0, -20.0), target], dim=-1)
        phone, pause, paused = losses.duration_loss(outputs, tokens, durations, mean=True)
        self.assertLess(float(phone), 1e-9)
        self.assertLess(float(pause), 1e-6)
        self.assertLess(float(paused), 1e-9)
        tokens = torch.tensor([[20, 21, 22, 23]])
        durations = torch.tensor([[1, 3, 7, 31]])

        def least(mean):
            guesses = torch.linspace(0.5, 3.5, 3001)
            values = [float(losses.duration_loss(torch.full((1, 4, 3), float(guess)), tokens, durations, edge_weight=1.0, mean=mean)[0])
                      for guess in guesses]
            return float(torch.exp(guesses[values.index(min(values))]))
        self.assertAlmostEqual(least(True), (2 + 4 + 8 + 32) / 4, delta=0.02)
        self.assertAlmostEqual(least(False), (2 * 4 * 8 * 32) ** 0.25, delta=0.02)

    def test_f0_spread_loss(self):
        # Each clip's voiced frames' spread, the predicted against the recording's; a clip of few voiced frames isn't counted
        torch.manual_seed(1)
        target = 5 + 0.2 * torch.randn(3, 200)
        voiced = torch.ones(3, 200)
        voiced[1, 100:] = 0
        voiced[2, 10:] = 0
        self.assertLess(float(losses.f0_spread_loss(target, target, voiced)), 1e-6)
        flat = 5 + 0.5 * (target - 5)
        expected = (0.5 * target[0].std(unbiased=False) + 0.5 * target[1, :100].std(unbiased=False)) / 2
        self.assertAlmostEqual(float(losses.f0_spread_loss(flat, target, voiced)), float(expected), places=5)
        # (a shifted pitch - the same spread; the unvoiced frames' pitch - not counted)
        moved = flat + 1.0
        moved[1, 100:] = 9.0
        self.assertAlmostEqual(float(losses.f0_spread_loss(moved, target, voiced)), float(expected), places=5)
        # (no clip with enough voiced frames - no loss)
        self.assertEqual(float(losses.f0_spread_loss(flat, target, voiced, min_frames=500)), 0.0)

    def test_silence(self):
        silence, mask = losses._silence('cpu')  # pylint: disable=protected-access
        self.assertEqual(float(silence[params.INDEX['av']]), params.FLOOR_DB)
        self.assertIs(losses._silence('cpu')[0], silence)  # pylint: disable=protected-access
        self.assertEqual(float(mask.sum()), 3)

    def test_render_values(self):
        torch.manual_seed(0)
        network = model.MultiModel(tiny_config())
        unit = torch.rand(2, 6, params.COUNT)
        f0 = torch.full((2, 7), 123.0)
        batch = {'frameCounts': [3, 2], 'f0': f0}
        values = losses.render_values(network, unit, batch)
        self.assertEqual(values.shape, (2, 7, params.COUNT))
        # The end frame, silence past each utterance, the recorded F0
        self.assertTrue(torch.equal(values[0, 6, params.INDEX['f1']], values[0, 5, params.INDEX['f1']]))
        self.assertEqual(float(values[1, 5, params.INDEX['av']]), params.FLOOR_DB)
        self.assertNotEqual(float(values[1, 4, params.INDEX['av']]), params.FLOOR_DB)
        self.assertTrue(torch.all(values[..., params.INDEX['f0']] == 123.0))
        # The batch's render counts on the device
        counted = losses.render_values(network, unit, {**batch, 'renderCounts': torch.tensor([6, 4])})
        self.assertTrue(torch.equal(counted, values))

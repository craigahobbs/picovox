# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import argparse
import contextlib
import json
import os
import tempfile
import unittest
import unittest.mock

import torch

from picovox_train import dsynth, fit, params, quality, trainmulti
from picovox_train.model import MultiModel
from picovox_train.wav import read_wav
from tests import helpers
from tests.test_quality import FakeFeatures
from tests.test_trainmulti import fake_perceptual_loss


# A tiny training speech and a tiny network's checkpoint - yields (the data's directory, the checkpoint's path), the
# data's directory, the gate's lengths, the recognizer, and the perceptual loss patched; crop - the trainer's crop (s)
@contextlib.contextmanager
def fixtures(crop=0.1):
    with tempfile.TemporaryDirectory() as directory:
        helpers.write_corpus(os.path.join(directory, 'data', 'tts'), count=9)
        torch.manual_seed(1)
        model = MultiModel(helpers.tiny_config(), priors=trainmulti.MULTI_PRIORS)
        checkpoint = os.path.join(directory, 'last.pt')
        torch.save({'config': model.config, 'model': model.state_dict()}, checkpoint)
        default_settings = trainmulti.default_settings

        def settings(**overrides):
            return default_settings(**overrides, crop=crop)
        with unittest.mock.patch.object(trainmulti, 'DATA_DIR', os.path.join(directory, 'data')), \
                unittest.mock.patch.object(trainmulti, 'default_settings', side_effect=settings), \
                unittest.mock.patch.object(quality, 'GAP_SECONDS', (0.0, 60.0)), \
                unittest.mock.patch('picovox_train.ctc.load_ctc', return_value=(FakeFeatures(), {}, 'cpu')), \
                unittest.mock.patch.object(trainmulti.perceptual, 'PerceptualLoss', return_value=fake_perceptual_loss), \
                unittest.mock.patch.dict(trainmulti.PERCEPTUAL, clear=True):
            yield directory, checkpoint


class TestFit(unittest.TestCase):

    def test_fit(self):
        # The network's frames fitted to the gate's clips - the fitted frames' losses lower; both renderings and the
        # source clips written, each measured against the source
        with fixtures() as (directory, checkpoint), helpers.captured() as (stdout, stderr):
            out = os.path.join(directory, 'fit')
            self.assertEqual(fit.main([checkpoint, '--out', out, '--per-voice', '2', '--steps', '6', '--batch', '3', '--device', 'cpu']), 0)
            with open(os.path.join(out, 'fit.json'), encoding='utf-8') as file:
                result = json.load(file)
            names = {name: sorted(os.listdir(os.path.join(out, name))) for name in ('network', 'fit', 'source')}
            corpus = trainmulti.Corpus('tts', 'test')
            samples, rate = read_wav(os.path.join(out, 'fit', names['fit'][0]))
        self.assertEqual([result[name] for name in ('checkpoint', 'perVoice', 'clips', 'steps', 'wiggle', 'quietSonorants')],
                         [checkpoint, 2, 4, 6, 0.0, False])
        self.assertEqual(names['network'], ['female-0003.wav', 'female-0007.wav', 'male-0003.wav', 'male-0007.wav'])
        self.assertEqual(names['fit'], names['network'])
        self.assertEqual(names['source'], names['network'])
        item = next(item for item in corpus.items if item['id'] == 'female/0003')
        self.assertEqual((rate, len(samples)), (24000, item['sampleCount']))
        self.assertEqual(sorted(result['losses']), ['perceptual', 'spectral', 'wiggle'])
        for name in ('spectral', 'perceptual'):
            before, after = result['losses'][name]
            self.assertLess(after, before, name)
        self.assertEqual([entry['name'] for entry in result['results']], ['network', 'fit'])
        for entry in result['results']:
            self.assertEqual(sorted(entry['voices']), ['female', 'male'])
            self.assertGreater(entry['fdL12'], 0)
            self.assertAlmostEqual(entry['fdL12'], (entry['voices']['male']['fdL12'] + entry['voices']['female']['fdL12']) / 2)
            self.assertAlmostEqual(entry['duration'], 1.0, places=2)
        output = stdout.getvalue()
        self.assertIn('fit: 4 clips, 6 steps', output)
        self.assertRegex(output, r"losses, the network's frames to the fitted: spectral [\d.e+-]+ to [\d.e+-]+, perceptual ")
        self.assertRegex(output, r'frames\s+fdL12\s+fdL6\s+steady\s+presence\s+balance\nnetwork\s+[\d.e+-]+')
        self.assertIn('fit: 4/4 clips', stderr.getvalue())

    def test_fit_constraints(self):
        # The wiggle's weight straightens the frames; quiet sonorants have no noise in their voiced frames; without a
        # perceptual weight, no perceptual loss
        with fixtures() as (directory, checkpoint), helpers.captured():
            corpus = trainmulti.Corpus('tts', 'test')
            batch = trainmulti.collate(corpus, [0, 1], 'cpu')
            state = torch.load(checkpoint, weights_only=False)
            model = MultiModel(state['config'], priors=trainmulti.MULTI_PRIORS, dropout=0.0)
            model.load_state_dict(state['model'])
            model.eval()
            synth = dsynth.DSynth(24000)
            settings = trainmulti.default_settings(perceptual_weight=0.0)
            options = argparse.Namespace(steps=8, lr=0.05, wiggle=0.0)
            free = fit.fit_batch(model, synth, batch, settings, options)
            straight = fit.fit_batch(model, synth, batch, settings, argparse.Namespace(steps=8, lr=0.05, wiggle=50.0))
            quiet = torch.zeros(free[0].shape[:2])
            quiet[:, ::2] = 1
            hushed = fit.fit_batch(model, synth, batch, settings, options, quiet)
            # (no steps - the network's frames)
            none = fit.fit_batch(model, synth, batch, settings, argparse.Namespace(steps=0, lr=0.05, wiggle=0.0))
            # (the command's quiet sonorants - the sonorant tokens' voiced frames)
            masks = []
            fit_batch = fit.fit_batch

            def spy(model, synth, batch, settings, options, quiet=None):
                masks.append((quiet, batch))
                return fit_batch(model, synth, batch, settings, options, quiet)
            with unittest.mock.patch.object(fit, 'fit_batch', side_effect=spy):
                options = argparse.Namespace(steps=1, lr=0.02, wiggle=0.0, per_voice=1, batch=8, quiet_sonorants=True, device='cpu')
                result = fit.fit(checkpoint, os.path.join(directory, 'quiet'), options)
        self.assertEqual(sorted(free[2]), ['spectral', 'wiggle'])
        self.assertLess(straight[2]['wiggle'][1], free[2]['wiggle'][1])
        self.assertEqual(free[2]['wiggle'][0], straight[2]['wiggle'][0])
        for name in ('ah', 'af'):
            self.assertEqual(float(hushed[1][:, ::2, params.INDEX[name]].abs().max()), 0)
            self.assertGreater(float(hushed[1][:, 1::2, params.INDEX[name]].min()), 0)
            self.assertGreater(float(free[1][:, ::2, params.INDEX[name]].min()), 0)
        self.assertLess(float((none[1] - none[0]).abs().max()), 1e-3)
        self.assertEqual(result['quietSonorants'], True)
        quiet, batch = masks[0]
        self.assertEqual(tuple(quiet.shape), (2, 2 * max(item['frameCount'] for item in batch['items'])))
        self.assertTrue(0 < float(quiet.mean()) < 1)
        self.assertEqual(float((quiet * (batch['voiced'][:, :quiet.shape[1]] <= 0.5)).sum()), 0)

    def test_main(self):
        code, _, stderr = helpers.run_module('picovox_train.fit')
        self.assertEqual(code, 2)
        self.assertIn('the following arguments are required: checkpoint', stderr)

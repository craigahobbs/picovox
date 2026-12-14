# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import argparse
import json
import os
import tempfile
import types
import unittest
import unittest.mock

import numpy
import torch

from picovox_train import quality, tts
from picovox_train.wav import read_wav
from tests import ctc_fixtures, helpers
from tests.helpers import write_wav


class FakeFeatures:
    """A fake wav2vec2 recognizer's features - each 20 ms frame's level statistics, a layer's a different mix of them"""

    def __init__(self):
        self.wav2vec2 = self

    def __call__(self, inputs, output_hidden_states):
        assert output_hidden_states
        frames = inputs[0, :inputs.shape[1] // 320 * 320].reshape(-1, 320)
        base = torch.stack([frames.mean(1), frames.std(1), frames.abs().max(1).values, (frames ** 2).mean(1)], dim=1)[None]
        return types.SimpleNamespace(hidden_states=tuple(base * (index + 1) + index for index in range(25)))


# A buzz with an upper band - harmonics to 4.5 kHz and a little noise
def bright(seconds, rate, f0=150.0):
    times = numpy.arange(int(seconds * rate)) / rate
    signal = sum(numpy.sin(2 * numpy.pi * f0 * harmonic * times) / harmonic for harmonic in range(1, 31))
    return 0.15 * signal + 0.002 * numpy.random.default_rng(1).standard_normal(len(times))


class TestRender(unittest.TestCase):

    def test_render(self):
        # Each group of jobs to a Node renderer (a process per non-empty group); a failed renderer raises
        children = []
        status = {'code': 0}

        def popen(command, **kwargs):
            child = unittest.mock.Mock()
            child.wait.return_value = status['code']
            children.append((command, kwargs, child))
            return child
        jobs = [{'text': 'a', 'wav': 'a.wav'}, {'text': 'b', 'wav': 'b.wav'}]
        with unittest.mock.patch('subprocess.Popen', side_effect=popen):
            quality.render(jobs, 3)
            self.assertEqual(len(children), 2)
            self.assertEqual(children[0][0], ['node', os.path.join('tools', 'renderLines.js')])
            self.assertEqual(children[0][1]['cwd'], quality.ROOT)
            self.assertEqual(children[0][2].stdin.write.call_args.args[0], json.dumps(jobs[0]) + '\n')
            # (another voice model module - its absolute path)
            quality.render(jobs[:1], 1, 'build/train/voiceModel.js')
            self.assertEqual(children[2][0], ['node', os.path.join('tools', 'renderLines.js'),
                                              os.path.abspath('build/train/voiceModel.js')])
            status['code'] = 1
            with self.assertRaisesRegex(RuntimeError, 'renderLines.js failed'):
                quality.render(jobs, 1)


class TestGap(unittest.TestCase):

    def test_gap(self):
        # The test split's clips (a training clip left out, the longest outside the clips' durations, per_voice a voice),
        # synthesized (a copy of the source - its distances 0 - but one voice's, a louder tone), against their sources;
        # the renderings removed after
        texts = [('male', 'Hello there.', 'test'), ('male', 'Good night to you all.', 'test'), ('male', 'Not this one.', 'train'),
                 ('male', 'Call me Ishmael, said the stranger at the door of the inn.', 'test'),
                 ('female', 'Call me Ishmael.', 'test'), ('female', 'It was the best of times.', 'test')]
        with ctc_fixtures.tts_corpus(texts) as (directory, _, clips):
            seconds = {clip['text']: len(read_wav(tts.wav_path(directory, clip))[0]) / 24000 for clip in clips}
            limit = (seconds['Good night to you all.'] + seconds['Call me Ishmael, said the stranger at the door of the inn.']) / 2
            renders = []

            def render(jobs, processes, model):
                renders.append((processes, model))
                for job in jobs:
                    source = next(clip for clip in clips if clip['text'] == job['text'] and clip['key'] == job['voice'])
                    samples = read_wav(tts.wav_path(directory, source))[0][:, 0]
                    write_wav(job['wav'], samples if job['voice'] == 'male' else bright(len(samples) / 24000, 24000), 24000)
            out = os.path.join(directory, 'quality')
            args = argparse.Namespace(out=out, per_voice=3, model='m.js', jobs=2)
            with unittest.mock.patch.object(quality, 'render', side_effect=render), \
                    unittest.mock.patch.object(quality, 'GAP_SECONDS', (0.0, limit)), \
                    unittest.mock.patch('picovox_train.ctc.load_ctc', return_value=(FakeFeatures(), {}, 'cpu')), \
                    helpers.captured() as (stdout, _):
                self.assertEqual(quality.gap_command(args), 0)
            with open(os.path.join(out, 'gap.json'), encoding='utf-8') as file:
                result = json.load(file)
            self.assertEqual(os.listdir(os.path.join(out, 'gap')), [])
        self.assertEqual(renders, [(2, 'm.js')])
        self.assertEqual((result['model'], result['perVoice'], result['clips']), ('m.js', 3, 4))
        self.assertEqual(sorted(result['voices']), ['female', 'male'])
        for name in quality.GAP_MEASURES:
            self.assertAlmostEqual(result['voices']['male'][name], 0.0, places=6)
            self.assertGreater(result['voices']['female'][name], 1e-6)
            self.assertAlmostEqual(result[name], result['voices']['female'][name] / 2)
        # (the plain measures - the copy's none, the louder tone's upper band brighter; the voices' means)
        male, female = result['voices']['male'], result['voices']['female']
        self.assertEqual([male[name] for name in quality.PLAIN_MEASURES], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        self.assertEqual(male['bands'], [0.0] * 21)
        self.assertEqual(male['steadyBands'], [0.0] * 4)
        self.assertGreater(female['presence'], 3)
        self.assertAlmostEqual(female['pitch'], 1.0, places=2)
        self.assertAlmostEqual(result['presence'], female['presence'] / 2)
        output = stdout.getvalue()
        self.assertIn('quality gap: 4 clips', output)
        self.assertRegex(output, r'voice\s+fdL12\s+fdL6\s+balance\s+presence\s+steady\s+pitchSpread\s+pitch\s+duration\n')
        self.assertRegex(output, r'mean\s+[\d.e+-]+')

    def test_gap_unvoiced(self):
        # Voices without a voiced frame - the voiced frames' measures None, a voice's and the voices' mean
        texts = [('male', 'Hello there.', 'test'), ('female', 'Call me Ishmael.', 'test')]
        with ctc_fixtures.tts_corpus(texts) as (directory, _, _):
            def render(jobs, _processes, _model):
                for job in jobs:
                    write_wav(job['wav'], 0.1 * numpy.random.default_rng(2).standard_normal(24000), 24000)
            with unittest.mock.patch.object(quality, 'render', side_effect=render), \
                    unittest.mock.patch.object(quality, 'GAP_SECONDS', (0.0, 60.0)), \
                    unittest.mock.patch('picovox_train.ctc.load_ctc', return_value=(FakeFeatures(), {}, 'cpu')):
                result = quality.gap(None, os.path.join(directory, 'gap'), 3, 1)
        for values in [result, *result['voices'].values()]:
            self.assertEqual([values[name] is None for name in quality.PLAIN_MEASURES], [False, False, True, True, True, False])
        self.assertIsNone(result['voices']['male']['steadyBands'])
        self.assertEqual(quality.gap_lines(result)[-1].split()[3:], [f'{result["balance"]:.4g}', f'{result["presence"]:.4g}', '-', '-', '-',
                                                                    f'{result["duration"]:.4g}'])

    def test_trim(self):
        # Leading and trailing silence trimmed (50 ms kept), the loud middle whole
        samples = numpy.concatenate([numpy.zeros(4800), numpy.full(4800, 0.5), numpy.zeros(4800)])
        trimmed = quality.trim(samples, 24000)
        self.assertEqual(len(trimmed), 4800 + 2 * 1200)
        self.assertEqual(float(trimmed.max()), 0.5)

    def test_frechet(self):
        # Two sets of one distribution - near 0; a shifted set - the shift's square
        rng = numpy.random.default_rng(1)
        frames = rng.normal(size=(4000, 3))
        self.assertAlmostEqual(quality.frechet(frames, frames), 0.0, places=6)
        self.assertAlmostEqual(quality.frechet(frames + 2.0, frames), 12.0, places=6)

    def test_gap_lines(self):
        measures = {'fdL12': 2051.26, 'fdL6': 1500.0, 'balance': 1.3, 'presence': -2.61, 'steady': -2.3, 'pitchSpread': 0.79,
                    'pitch': 0.98, 'duration': 1.02}
        lines = quality.gap_lines({'voices': {'male': measures}, **measures})
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[1].split(), ['male', '2051', '1500', '1.3', '-2.61', '-2.3', '0.79', '0.98', '1.02'])
        self.assertEqual(lines[2].split(), ['mean', '2051', '1500', '1.3', '-2.61', '-2.3', '0.79', '0.98', '1.02'])

    def test_plain_line(self):
        self.assertEqual(quality.plain_line({'presence': -2.61, 'steady': 0.42, 'pitchSpread': 0.789}),
                         'presence -2.6 dB, steady +0.4 dB, pitch spread 79%')
        self.assertEqual(quality.plain_line({'presence': 0.0, 'steady': None}), 'presence +0.0 dB, steady n/a, pitch spread n/a')


# A voice-like sound - a pulse train's harmonics to 9 kHz (6 dB an octave down), the pitch moving spread semitones each
# way twice a second about f0, with noise above 2 kHz (its level, of the harmonics'), and the level above 1.5 kHz
def voice(seconds=2.0, f0=120.0, spread=2.0, noise=0.0, upper=1.0, seed=1):
    rate = quality.PLAIN_RATE
    times = numpy.arange(int(seconds * rate)) / rate
    phase = 2 * numpy.pi * numpy.cumsum(f0 * 2 ** (spread * numpy.sin(2 * numpy.pi * 2 * times) / 12)) / rate
    signal = sum(numpy.sin(harmonic * phase) / harmonic for harmonic in range(1, int(9000 / (f0 * 1.2))))
    hiss = numpy.random.default_rng(seed).standard_normal(len(times))
    high = quality.band_signals(signal, [(1500, 11000)])[0]
    return 0.1 * (signal + (upper - 1) * high + noise * quality.band_signals(hiss, [(2000, 11000)])[0])


class TestPlain(unittest.TestCase):

    def test_band_signals(self):
        # A band's tone kept whole, another's removed
        times = numpy.arange(12000) / 24000
        bands = quality.band_signals(numpy.sin(2 * numpy.pi * 500 * times), [(300, 1000), (2000, 4000)])
        low, high = bands[0], bands[1]
        self.assertAlmostEqual(float(numpy.sqrt((low ** 2).mean())), numpy.sqrt(0.5), places=2)
        self.assertLess(float(numpy.sqrt((high ** 2).mean())), 0.01)
        self.assertEqual(len(low), 12000)

    def test_voiced_frames(self):
        # A voice's frames - its pitch period, to the sample; noise, a short clip, and silence have none
        low = quality.band_signals(voice(1.0, f0=120.0, spread=0.0), [quality.PITCH_BAND])[0]
        starts, periods = quality.voiced_frames(low)
        self.assertGreater(len(starts), 20)
        self.assertLessEqual(set(periods.tolist()), {199, 200, 201})
        self.assertEqual(sorted(set(numpy.diff(starts).tolist())), [quality.VOICED_HOP])
        for unvoiced in (numpy.random.default_rng(1).standard_normal(24000), numpy.zeros(24000), numpy.zeros(100)):
            self.assertEqual([len(values) for values in quality.voiced_frames(unvoiced)], [0, 0])

    def test_clip_measures(self):
        # The pitch and its spread; the bands steady without noise, less so with it - where it is
        clean = quality.clip_measures([voice(), voice(1.0)])
        self.assertAlmostEqual(clean['pitch'], 120.0, delta=2.0)
        self.assertAlmostEqual(clean['pitchSpread'], 2.0 / numpy.sqrt(2), delta=0.2)
        self.assertEqual(clean['seconds'], 3.0)
        self.assertEqual(clean['bands'].shape, (21,))
        self.assertAlmostEqual(float((10 ** (clean['bands'] / 10)).sum()), 1.0)
        steady, noisy = quality.clip_measures([voice(spread=0.3)]), quality.clip_measures([voice(spread=0.3, noise=0.1)])
        self.assertLess(abs(noisy['steady'][0] - steady['steady'][0]), 1.0)
        for band in (2, 3):
            self.assertGreater(steady['steady'][band], 10)
            self.assertLess(noisy['steady'][band], steady['steady'][band] - 6)
        # (a moving pitch is less steady too - the measure compares voices of a like movement)
        self.assertLess(clean['steady'][3], steady['steady'][3] - 6)
        # (without a voiced frame - the spectrum alone)
        silent = quality.clip_measures([numpy.zeros(24000)])
        self.assertEqual([silent['steady'], silent['pitchSpread'], silent['pitch']], [None, None, None])

    def test_plain_measures(self):
        # A voice against its source: 3 dB under it above 1.5 kHz (the bands' levels are of their sum - a little less), its
        # pitch half as spread and 10% higher
        source = [voice(), voice(1.0)]
        dark = 10 ** (-3 / 20)
        measures = quality.plain_measures([voice(upper=dark, spread=1.0, f0=132.0), voice(1.0, upper=dark, spread=1.0, f0=132.0)], source)
        self.assertEqual(set(measures), {'bands', 'steadyBands', *quality.PLAIN_MEASURES})
        self.assertAlmostEqual(measures['presence'], -2.5, delta=0.5)
        self.assertGreater(measures['balance'], 1.0)
        self.assertAlmostEqual(measures['pitchSpread'], 0.5, delta=0.05)
        self.assertAlmostEqual(measures['pitch'], 1.1, delta=0.02)
        self.assertEqual(measures['duration'], 1.0)
        # (a noisier voice - less steady above 1 kHz, where its noise is)
        noisy = quality.plain_measures([voice(spread=0.3, noise=0.1)], [voice(spread=0.3)])
        self.assertLess(noisy['steady'], -3.0)
        self.assertEqual(len(noisy['steadyBands']), 4)
        self.assertLess(abs(noisy['steadyBands'][0]), 1.0)
        # (itself - nothing)
        same = quality.plain_measures(source, source)
        self.assertEqual([same[name] for name in quality.PLAIN_MEASURES], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        # (a voice without a voiced frame - its voiced frames' measures None)
        unvoiced = quality.plain_measures([numpy.random.default_rng(1).standard_normal(24000)], source)
        self.assertEqual([unvoiced[name] for name in ('steadyBands', 'steady', 'pitchSpread', 'pitch')], [None] * 4)
        self.assertAlmostEqual(unvoiced['duration'], 1 / 3)

    def test_plain_clip(self):
        # A WAV file's samples, mono, trimmed
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'clip.wav')
            write_wav(path, numpy.concatenate([numpy.zeros(4800), numpy.full(4800, 0.5), numpy.zeros(4800)]), 24000)
            samples = quality.plain_clip(path)
        self.assertEqual((samples.dtype, samples.ndim, len(samples)), (numpy.float64, 1, 4800 + 2 * 1200))

    def test_main(self):
        with unittest.mock.patch.object(quality, 'gap_command', return_value=0) as gap:
            self.assertEqual(quality.main(['gap', '--out', 'x', '--per-voice', '5', '--model', 'm.js', '-j', '2']), 0)
        self.assertEqual({key: value for key, value in vars(gap.call_args.args[0]).items() if key != 'func'},
                         {'command': 'gap', 'out': 'x', 'per_voice': 5, 'model': 'm.js', 'jobs': 2})
        code, _, stderr = helpers.run_module('picovox_train.quality')
        self.assertEqual(code, 2)
        self.assertIn('the following arguments are required', stderr)
        with tempfile.TemporaryDirectory() as directory:
            with unittest.mock.patch.object(quality, 'gap_command', return_value=0):
                self.assertEqual(quality.main(['gap', '--out', directory]), 0)

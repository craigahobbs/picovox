# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import contextlib
import json
import os
import tempfile
import unittest
import unittest.mock

import numpy

from picovox_train import probe, quality, trainmulti, tts
from picovox_train.wav import read_wav, write_wav
from tests import ctc_fixtures, helpers
from tests.test_quality import FakeFeatures, voice


# The gate's clips of a tiny training speech, its test clips voice-like sounds - yields (the directory, the clips)
@contextlib.contextmanager
def voiced_corpus():
    texts = [('male', 'Hello there.', 'test'), ('male', 'Good night to you all.', 'test'), ('female', 'Call me Ishmael.', 'test')]
    with ctc_fixtures.tts_corpus(texts) as (directory, _, clips):
        for number, clip in enumerate(clips):
            write_wav(tts.wav_path(directory, clip), voice(1.0, 120.0 if clip['key'] == 'male' else 200.0, seed=number), quality.PLAIN_RATE)
        yield directory, clips


class TestChanges(unittest.TestCase):

    def test_upper_band(self):
        # A tone under the band is gone, a tone over it is kept
        times = numpy.arange(24000) / 24000
        low, high = numpy.sin(2 * numpy.pi * 300 * times), numpy.sin(2 * numpy.pi * 3000 * times)
        upper = probe.upper_band(low + high, 24000)
        self.assertLess(numpy.abs(upper - high).max(), 1e-9)

    def test_add_noise(self):
        # Noise above the band at a level of the samples' own there - 12 dB more is four times the added signal; little
        # under the band
        samples = voice(1.0)
        added = [probe.add_noise(samples, quality.PLAIN_RATE, level, numpy.random.default_rng(1)) - samples for level in (-18, -6)]
        self.assertAlmostEqual(numpy.sqrt(numpy.mean(added[1] ** 2) / numpy.mean(added[0] ** 2)), 10 ** (12 / 20), places=6)
        upper = probe.upper_band(samples, quality.PLAIN_RATE)
        self.assertAlmostEqual(10 * numpy.log10(numpy.mean(added[1] ** 2) / numpy.mean(upper ** 2)), -6, places=6)
        # (silence - none)
        self.assertEqual(numpy.abs(probe.add_noise(numpy.zeros(4800), quality.PLAIN_RATE, -6, numpy.random.default_rng(1))).max(), 0)
        self.assertLess(numpy.mean(quality.band_signals(added[1], [(100, 600)])[0] ** 2), 1e-3 * numpy.mean(added[1] ** 2))

    def test_add_flutter(self):
        # The band above swings by the level every 10 ms - none, the samples; a tone's level at the swing's peak and trough
        times = numpy.arange(24000) / 24000
        tone = numpy.sin(2 * numpy.pi * 3000 * times)
        self.assertLess(numpy.abs(probe.add_flutter(tone, 24000, 0, None) - tone).max(), 1e-9)
        fluttered = probe.add_flutter(tone, 24000, 6, None)
        peak, trough = fluttered[6000 + 60 - 4:6000 + 60 + 4], fluttered[6000 + 180 - 4:6000 + 180 + 4]
        self.assertAlmostEqual(20 * numpy.log10(numpy.abs(peak).max() / numpy.abs(trough).max()), 6, delta=0.2)
        low = numpy.sin(2 * numpy.pi * 300 * times)
        self.assertLess(numpy.abs(probe.add_flutter(low, 24000, 6, None) - low).max(), 1e-9)


class TestTables(unittest.TestCase):

    def test_means(self):
        voices = {'a': {'x': 1.0, 'bands': [1.0, 2.0], 'y': None}, 'b': {'x': 3.0, 'bands': [3.0, 6.0], 'y': None}, 'c': {'x': None}}
        self.assertEqual(probe.means(voices, ['x', 'bands', 'y']), {'x': 2.0, 'bands': [2.0, 4.0], 'y': None})

    def test_table_lines(self):
        lines = probe.table_lines('run', ['wer', 'change', 'steady'], [('first', {'wer': 1.23456, 'steady': None}),
                                                                      ('second', {'wer': 2.0, 'change': '+1.0%', 'steady': -0.5})])
        self.assertEqual([line.split() for line in lines], [['run', 'wer', 'change', 'steady'], ['first', '1.235', '-', '-'],
                                                            ['second', '2', '+1.0%', '-0.5']])


class TestSource(unittest.TestCase):

    def test_source(self):
        # The source's clips with noise, against the clean clips - the louder noise farther by the gap and less steady,
        # its price the gap's points a dB of steadiness; the changed clips removed
        with voiced_corpus(), tempfile.TemporaryDirectory() as out, \
                unittest.mock.patch.object(quality, 'GAP_SECONDS', (0.0, 60.0)), \
                unittest.mock.patch('picovox_train.ctc.load_ctc', return_value=(FakeFeatures(), {}, 'cpu')), \
                helpers.captured() as (stdout, _):
            self.assertEqual(probe.main(['--out', out, 'source', 'noise', '-24', '-6', '--per-voice', '2']), 0)
            with open(os.path.join(out, 'source-noise.json'), encoding='utf-8') as file:
                result = json.load(file)
            self.assertEqual(os.listdir(os.path.join(out, 'source')), [])
            # (flutter - none of it changes nothing, and has no price; the default levels)
            still = probe.source('flutter', [0.0, 8.0], os.path.join(out, 'flutter'), 1)
            with unittest.mock.patch.object(probe, 'source', return_value={'results': []}) as source:
                self.assertEqual(probe.main(['--out', out, 'source', 'flutter']), 0)
        self.assertEqual((result['change'], result['levels'], result['perVoice']), ('noise', [-24.0, -6.0], 2))
        quiet, loud = result['results']
        self.assertEqual(sorted(loud['voices']), ['female', 'male'])
        self.assertGreater(loud['fdL12'], quiet['fdL12'])
        self.assertGreater(quiet['fdL12'], 0)
        self.assertLess(loud['steady'], quiet['steady'])
        self.assertLess(quiet['steady'], 0)
        self.assertAlmostEqual(loud['price'], -loud['fdL12'] / loud['steady'])
        self.assertAlmostEqual(loud['steady'], (loud['voices']['male']['steady'] + loud['voices']['female']['steady']) / 2)
        output = stdout.getvalue()
        self.assertIn("probe source: noise added to the source's clips (2 a voice)", output)
        self.assertRegex(output, r'noise \(dB\)\s+fdL12\s+fdL6\s+steady\s+presence\s+balance\s+price\n-24\s')
        self.assertAlmostEqual(still['results'][0]['fdL12'], 0.0, places=6)
        self.assertIsNone(still['results'][0]['price'])
        self.assertGreater(still['results'][1]['fdL12'], 1e-6)
        self.assertEqual(source.call_args.args[:2], ('flutter', [1.0, 2.0, 4.0, 8.0]))


class TestFrames(unittest.TestCase):

    def test_frames(self):
        # The package's speech with its frames edited, against the source - the unedited speech first (here the source's
        # own clips: no distance), a variant's edits to the renderer (here noisier); the renderings removed
        jobs_seen = []
        source = {}

        def render(jobs, processes, model):
            jobs_seen.append((jobs, processes, model))
            for job in jobs:
                samples = read_wav(source[job['voice'], job['text']])[0][:, 0]
                if 'edits' in job:
                    samples = probe.add_noise(samples, quality.PLAIN_RATE, -6, numpy.random.default_rng(1))
                write_wav(job['wav'], samples, quality.PLAIN_RATE)
        with voiced_corpus() as (directory, clips), tempfile.TemporaryDirectory() as out, \
                unittest.mock.patch.object(quality, 'render', side_effect=render), \
                unittest.mock.patch.object(quality, 'GAP_SECONDS', (0.0, 60.0)), \
                unittest.mock.patch('picovox_train.ctc.load_ctc', return_value=(FakeFeatures(), {}, 'cpu')), \
                helpers.captured() as (stdout, _):
            source.update({(clip['key'], clip['text']): tts.wav_path(directory, clip) for clip in clips})
            self.assertEqual(probe.main(['--out', out, 'frames', 'breath up={"add": {"ah": 6}}', 'hiss 6={"hiss": 6}',
                                         'both={"hiss": 3, "scale": {"jitter": 0}}', '--gap', '--model', 'm.js',
                                         '--per-voice', '2', '-j', '3']), 0)
            with open(os.path.join(out, 'frames.json'), encoding='utf-8') as file:
                result = json.load(file)
            self.assertEqual(os.listdir(os.path.join(out, 'frames')), [])
            # (without the gap - the plain measures alone, no recognizer)
            with unittest.mock.patch.object(probe, 'load_recognizer') as load_recognizer:
                plain = probe.frames({}, os.path.join(out, 'plain'), 1, 1)
            load_recognizer.assert_not_called()
        self.assertEqual((result['model'], result['perVoice']), ('m.js', 2))
        spoken, edited, hiss, both = result['results']
        # (a variant's hiss - the voices' hiss depth, the renderer's job's; its other edits the frames')
        self.assertEqual((hiss['name'], hiss['edits'], both['edits']), ('hiss 6', {'hiss': 6}, {'hiss': 3, 'scale': {'jitter': 0}}))
        self.assertEqual(({name: value for name, value in jobs_seen[2][0][0].items() if name in ('edits', 'hiss')},
                          {name: value for name, value in jobs_seen[3][0][0].items() if name in ('edits', 'hiss')}),
                         ({'hiss': 6}, {'hiss': 3, 'edits': {'scale': {'jitter': 0}}}))
        self.assertNotIn('hiss', jobs_seen[1][0][0])
        self.assertEqual((spoken['name'], spoken['edits'], edited['name'], edited['edits']),
                         ('as spoken', {}, 'breath up', {'add': {'ah': 6}}))
        self.assertEqual([(len(jobs), processes, model) for jobs, processes, model in jobs_seen[:2]], [(3, 3, 'm.js'), (3, 3, 'm.js')])
        self.assertNotIn('edits', jobs_seen[0][0][0])
        self.assertEqual(jobs_seen[1][0][0]['edits'], {'add': {'ah': 6}})
        self.assertAlmostEqual(spoken['fdL12'], 0.0, places=6)
        self.assertEqual((spoken['steady'], spoken['duration']), (0.0, 1.0))
        self.assertGreater(edited['fdL12'], 1e-6)
        self.assertLess(edited['steady'], -1)
        self.assertEqual(len(edited['steadyBands']), 4)
        output = stdout.getvalue()
        self.assertIn("probe frames: the package's speech with its frames edited (2 clips a voice)", output)
        self.assertEqual(output.splitlines()[1].split(), ['frames', 'fdL12', 'fdL6', 'steady', '0.3-1k', '1-2k', '2-4k', '4-8k', 'presence',
                                                          'balance', 'pitchSpread', 'duration'])
        self.assertRegex(output, r'\nbreath up\s+[\d.e+-]+')
        self.assertEqual([variant['name'] for variant in plain['results']], ['as spoken'])
        self.assertNotIn('fdL12', plain['results'][0])
        self.assertEqual(plain['results'][0]['steady'], 0.0)

    def test_frames_unvoiced(self):
        # Speech without a voiced frame - no steadiness, its bands' columns empty
        def render(jobs, _processes, _model):
            for job in jobs:
                write_wav(job['wav'], 0.1 * numpy.random.default_rng(2).standard_normal(24000), 24000)
        with voiced_corpus(), tempfile.TemporaryDirectory() as out, \
                unittest.mock.patch.object(quality, 'render', side_effect=render), \
                unittest.mock.patch.object(quality, 'GAP_SECONDS', (0.0, 60.0)), \
                helpers.captured() as (stdout, _):
            self.assertEqual(probe.main(['--out', out, 'frames', 'quiet={"scale": {"av": 0}}', '--per-voice', '1']), 0)
        lines = stdout.getvalue().splitlines()
        self.assertEqual(lines[1].split(), ['frames', 'steady', '0.3-1k', '1-2k', '2-4k', '4-8k', 'presence', 'balance', 'pitchSpread',
                                            'duration'])
        self.assertEqual(lines[3].split()[:6], ['quiet', '-', '-', '-', '-', '-'])


class TestTracks(unittest.TestCase):

    def test_tracks(self):
        # The corpus's pitch tracks against the measured pitch - a voice's tracks the audio's pitch, a voice's an octave
        # low (the measure an octave over), a voice's an octave high, and a voice whose track is unvoiced left out;
        # per_voice clips of the gate's lengths a voice
        speakers = {key: {'sex': sex, 'index': index} for index, (key, sex) in
                    enumerate([('male', 'male'), ('female', 'female'), ('low', 'male'), ('high', 'female'), ('silent', 'male')])}
        with tempfile.TemporaryDirectory() as directory:
            helpers.write_corpus(os.path.join(directory, 'tts'), speakers, count=8, frames_per_token=8)
            with unittest.mock.patch.object(trainmulti, 'DATA_DIR', directory), \
                    unittest.mock.patch.object(quality, 'GAP_SECONDS', (0.0, 60.0)):
                corpus = trainmulti.Corpus('tts', 'test')
                for item in corpus.items:
                    if item['speaker'] == 2:
                        item['f0'] = item['f0'] / 2
                    elif item['speaker'] == 3:
                        item['f0'] = item['f0'] * 2
                    elif item['speaker'] == 4:
                        item['voiced'][:] = False
                result = probe.tracks(corpus, 1)
                # (the command - the built data's test split; a clip outside the gate's lengths isn't one)
                with unittest.mock.patch.object(trainmulti, 'Corpus', return_value=corpus) as corpus_class, \
                        tempfile.TemporaryDirectory() as out, helpers.captured() as (stdout, _):
                    self.assertEqual(probe.main(['--out', out, 'tracks', '--per-voice', '3']), 0)
                    self.assertTrue(os.path.exists(os.path.join(out, 'tracks.json')))
                with unittest.mock.patch.object(quality, 'GAP_SECONDS', (0.0, 0.1)):
                    self.assertEqual(probe.tracks(corpus, 1),
                                     {'perVoice': 1, 'voices': {}, **{name: None for name in probe.TRACK_MEASURES}})
        corpus_class.assert_called_once_with('tts', 'test')
        self.assertEqual(sorted(result['voices']), ['female', 'high', 'low', 'male'])
        for key, over, under in (('male', 0.0, 0.0), ('female', 0.0, 0.0), ('low', 1.0, 0.0), ('high', 0.0, 1.0)):
            values = result['voices'][key]
            self.assertEqual((values['over'], values['under']), (over, under), key)
            self.assertGreater(values['frames'], 3)
            # (a frame in seven of the tracks is unvoiced)
            self.assertTrue(0 < values['unvoiced'] < 0.5, values['unvoiced'])
        self.assertEqual((result['voices']['male']['apart'], result['voices']['low']['apart']), (0.0, 1.0))
        self.assertEqual((result['over'], result['under'], result['perVoice']), (0.25, 0.25, 1))
        output = stdout.getvalue()
        self.assertIn("probe tracks: the training's pitch tracks against the measured pitch (3 clips a voice)", output)
        self.assertRegex(output, r'voice\s+frames\s+unvoiced\s+over\s+under\s+apart\s+spread\n')
        self.assertRegex(output, r'\nmean\s+[\d.e+-]+')


class TestRuns(unittest.TestCase):

    def test_runs(self):
        # Runs' evaluated voices in a table - against the first: the gap's change, the voices closer by the gap and
        # steadier (nearer the source's steadiness; a voice without one isn't counted); a run without a voice raises
        def write_result(directory, wer, gaps, steady):
            os.makedirs(os.path.join(directory, 'eval', 'voice'))
            voices = {key: {'fdL12': gap, 'steady': steady.get(key)} for key, gap in gaps.items()}
            gap = {'voices': voices, 'fdL12': sum(gaps.values()) / len(gaps), 'fdL6': 10.0, 'balance': 0.5, 'presence': -0.5,
                   'steady': -0.9, 'pitchSpread': 0.91, 'pitch': 1.0, 'duration': 1.0}
            with open(os.path.join(directory, 'eval', 'voice', 'result.json'), 'w', encoding='utf-8') as file:
                json.dump({'panel': {'wer': wer}, 'gap': gap}, file)
        with tempfile.TemporaryDirectory() as directory:
            first, second, empty = (os.path.join(directory, name) for name in ('first', 'second', 'empty'))
            write_result(first, 1.0, {'male': 2000.0, 'female': 2200.0, 'amy': 2100.0}, {'male': -1.0, 'female': -0.8, 'amy': None})
            write_result(second, 1.25, {'male': 1900.0, 'female': 2300.0, 'amy': 2000.0, 'new': 1.0},
                         {'male': -0.5, 'female': 0.9, 'amy': -0.1})
            rows = probe.runs([first, second + os.sep])
            with helpers.captured() as (stdout, _):
                self.assertEqual(probe.main(['runs', first, second]), 0)
            os.makedirs(empty)
            with self.assertRaisesRegex(ValueError, 'no evaluated voice in .*empty'):
                probe.runs([first, empty])
        self.assertEqual((rows[0]['name'], rows[0]['wer'], rows[0]['fdL12'], rows[0]['pitchSpread']), ('first', 1.0, 2100.0, 0.91))
        self.assertNotIn('change', rows[0])
        self.assertEqual((rows[1]['name'], rows[1]['voices'], rows[1]['closer'], rows[1]['steadier']), ('second', 3, '2/3', '1/2'))
        self.assertEqual(rows[1]['change'], f'{1550.25 / 2100 - 1:+.1%}')
        lines = stdout.getvalue().splitlines()
        self.assertEqual(lines[0].split(), ['run', 'wer', 'fdL12', 'change', 'closer', 'presence', 'steady', 'steadier', 'pitchSpread',
                                            'duration'])
        self.assertEqual(lines[1].split(), ['first', '1', '2100', '-', '-', '-0.5', '-0.9', '-', '0.91', '1'])
        self.assertEqual(lines[2].split()[:5], ['second', '1.25', '1550', rows[1]['change'], '2/3'])


class TestMain(unittest.TestCase):

    def test_main(self):
        code, _, stderr = helpers.run_module('picovox_train.probe')
        self.assertEqual(code, 2)
        self.assertIn('the following arguments are required', stderr)

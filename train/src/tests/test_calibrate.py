# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import json
import os
import tempfile
import unittest
import unittest.mock

import numpy

from picovox_train import calibrate, quality, tts
from picovox_train.wav import read_wav, write_wav
from tests import ctc_fixtures, helpers
from tests.test_quality import voice


SETTINGS = {'perVoice': 2, 'depths': [0, 3, 6, 9]}


class TestCalibrate(unittest.TestCase):

    def test_load_settings(self):
        # The recipe's voice hiss, without its description; a recipe without it - none
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'train.json')
            with open(path, 'w', encoding='utf-8') as file:
                json.dump({'voice': {'hiss': {'description': 'the calibration', **SETTINGS}}}, file)
            self.assertEqual(calibrate.load_settings(path), SETTINGS)
            for recipe in ({'voice': {}}, {}):
                with open(path, 'w', encoding='utf-8') as file:
                    json.dump(recipe, file)
                self.assertIsNone(calibrate.load_settings(path))
        settings = calibrate.load_settings()
        self.assertEqual(sorted(settings), ['depths', 'perVoice'])
        self.assertEqual(settings['depths'][0], 0)
        self.assertEqual(settings['depths'], sorted(settings['depths']))

    def test_voice_depth(self):
        # The first depth at which the voice is as steady as its source - between two trial depths in proportion; as
        # trained, none; never, the deepest
        depths = [0, 3, 6, 9]
        self.assertEqual(calibrate.voice_depth(depths, [-0.9, -0.45, -0.02, 0.41]), 6.1)
        self.assertEqual(calibrate.voice_depth(depths, [-0.5, 0.5, 1.0, 1.2]), 1.5)
        self.assertEqual(calibrate.voice_depth(depths, [-0.5, 0.0, 1.0, 1.2]), 3.0)
        self.assertEqual(calibrate.voice_depth(depths, [0.0, 0.5, 1.0, 1.2]), 0.0)
        self.assertEqual(calibrate.voice_depth(depths, [0.3, 0.5, 1.0, 1.2]), 0.0)
        self.assertEqual(calibrate.voice_depth(depths, [-2.0, -1.6, -1.3, -1.0]), 9.0)

    # A tiny training speech - the male voice's validation clips voice-like sounds, the female's noise (no voiced
    # frame), and clips of other splits - yields (the directory, the clips)
    def corpus(self):
        texts = [('male', 'Hello there.', 'val'), ('male', 'Good night to you all.', 'val'), ('male', 'Call me Ishmael.', 'val'),
                 ('male', 'Not this one.', 'test'), ('male', 'Nor this.', 'train'), ('female', 'It was the best of times.', 'val')]
        directory, _, clips = self.enterContext(ctc_fixtures.tts_corpus(texts))
        for number, clip in enumerate(clips):
            samples = voice(1.0, 120.0, seed=number) if clip['key'] == 'male' else \
                0.05 * numpy.random.default_rng(number).standard_normal(24000)
            write_wav(tts.wav_path(directory, clip), samples, quality.PLAIN_RATE)
        patch = unittest.mock.patch.object(quality, 'GAP_SECONDS', (0.0, 60.0))
        patch.start()
        self.addCleanup(patch.stop)
        return directory, clips

    # The package's speech of the jobs - the source clip with a hiss, less of it the deeper the job's depth (none from
    # 6 dB); the calls recorded
    def render(self, directory, clips, calls):
        def render(jobs, processes, model):
            calls.append((sorted({job['hiss'] for job in jobs}), sorted({job['text'] for job in jobs}), processes, model))
            for job in jobs:
                source = next(clip for clip in clips if clip['text'] == job['text'] and clip['key'] == job['voice'])
                samples = read_wav(tts.wav_path(directory, source))[0][:, 0]
                hiss = quality.band_signals(numpy.random.default_rng(len(job['text'])).standard_normal(len(samples)), [(2000, 11000)])[0]
                write_wav(job['wav'], samples + 0.02 * max(0, 6 - job['hiss']) / 6 * hiss, quality.PLAIN_RATE)
        return render

    def test_calibrate(self):
        # The validation split's clips (per voice) spoken at each trial depth and measured against the source: the
        # voice's depth where it is as steady as its source; a voice without a voiced frame has none; the renderings
        # removed
        directory, clips = self.corpus()
        calls = []
        out = os.path.join(directory, 'calibrate')
        with unittest.mock.patch.object(quality, 'render', side_effect=self.render(directory, clips, calls)):
            result = calibrate.calibrate('m.js', out, SETTINGS, 3)
        validation = [clip for clip in sorted(clips, key=lambda clip: clip['id']) if clip['split'] == 'val' and clip['key'] == 'male']
        chosen = [clip['text'] for clip in validation[:2]]
        self.assertEqual(calls, [([0, 3, 6, 9], sorted([*chosen, 'It was the best of times.']), 3, 'm.js')])
        self.assertFalse(os.path.exists(out))
        self.assertEqual((result['perVoice'], result['depths']), (2, [0, 3, 6, 9]))
        self.assertEqual(sorted(result['voices']), ['female', 'male'])
        male = result['voices']['male']
        self.assertLess(male['steady'][0], male['steady'][1])
        self.assertLess(male['steady'][1], -0.1)
        self.assertEqual(male['steady'][2:], [0.0, 0.0])
        self.assertEqual(male['hiss'], calibrate.voice_depth(SETTINGS['depths'], male['steady']))
        self.assertTrue(3 < male['hiss'] <= 6)
        self.assertEqual(result['voices']['female'], {'hiss': 0.0, 'steady': [None] * 4})
        self.assertEqual(calibrate.calibration_lines(result)[0], 'voice         hiss  steady at 0, 3, 6, 9 dB')
        self.assertRegex(calibrate.calibration_lines(result)[1], r'^male +[\d.]+  -[\d.]+  -[\d.]+  \+0\.00  \+0\.00$')
        self.assertEqual(calibrate.calibration_lines(result)[2], 'female         0.0  -  -  -  -')

    def test_main(self):
        # The command - a module's voices' depths printed, and written (hiss.json - export.py --hiss's - and the
        # calibration's result)
        directory, clips = self.corpus()
        out = os.path.join(directory, 'out')
        config = os.path.join(directory, 'train.json')
        with open(config, 'w', encoding='utf-8') as file:
            json.dump({'voice': {'hiss': SETTINGS}}, file)
        calls = []
        with unittest.mock.patch.object(quality, 'render', side_effect=self.render(directory, clips, calls)), \
                helpers.captured() as (stdout, _):
            self.assertEqual(calibrate.main(['m.js', '--out', out, '--config', config, '-j', '2']), 0)
        self.assertEqual([(call[2], call[3]) for call in calls], [(2, 'm.js')])
        with open(os.path.join(out, 'hiss.json'), encoding='utf-8') as file:
            hiss = json.load(file)
        with open(os.path.join(out, 'calibrate.json'), encoding='utf-8') as file:
            result = json.load(file)
        self.assertEqual(hiss, {key: voice['hiss'] for key, voice in result['voices'].items()})
        self.assertEqual(sorted(os.listdir(out)), ['calibrate.json', 'hiss.json'])
        output = stdout.getvalue()
        self.assertIn(f'calibrate: 2 clips a voice at 4 depths - {os.path.join(out, "hiss.json")}', output)
        self.assertIn('voice         hiss  steady at 0, 3, 6, 9 dB', output)

    def test_module_main(self):
        code, _, stderr = helpers.run_module('picovox_train.calibrate')
        self.assertEqual(code, 2)
        self.assertIn('the following arguments are required: module', stderr)

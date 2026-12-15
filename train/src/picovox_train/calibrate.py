# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
The voices' hiss depths - a trained voice calibrated against its source, after its training:

    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.calibrate build/train/eval/voice/voiceModel.js \\
        [--out build/calibrate] [-j 8]

A trained network speaks a hiss under its vowels and other sonorants that its source doesn't have - frication noise
between the harmonics, which the training's losses reward (it fills the valleys of a spectrum) and a listener hears as
a fuzz on the voice: voiced sound less alike from one pitch period to the next than the source's (quality.py's steady).
How much differs by voice, and a cap in the training moves it elsewhere (the paper's Section 13.13). So it is measured
out after the training, a number a voice: the package lowers the frication noise of the sonorant tokens' frames by a
speaker's hiss depth (lib/model.js - the manifest's speakers' hiss, dB, and its sonorants; export.py writes them), and
a voice's depth is the first at which the voice is as steady as its source - the package speaking the validation
split's clips (never the gate's - the test split's) at each of the recipe's trial depths (train/data/train.json voice
hiss: perVoice clips a voice, depths - the first 0, as trained; the last the limit), each measured against the source's
clips (steady - the voice's less the source's, dB), the depth between two trial depths in proportion. A voice as
steady as trained has none; a voice that never is has the limit - past it a dB of steadiness costs more of the gap
than a dB costs the source's own clips (probe.py source noise).

- voice_depth - a voice's depth from its trial depths' steadiness
- calibrate - a module's voices' depths (panel.py's evaluation calibrates a checkpoint's export with it, then sets the
  depths - export.set_hiss; the command prints a module's, and writes them - hiss.json, export.py --hiss's)
"""

import argparse
import json
import os
import shutil
import sys

from . import RECIPE_PATH, ROOT, quality, read_json


# The calibration's settings - the recipe's voice hiss ({perVoice, depths}; None - a recipe without it: no calibration)
def load_settings(path=RECIPE_PATH):
    settings = read_json(path).get('voice', {}).get('hiss')
    return settings and {key: value for key, value in settings.items() if key != 'description'}


# A voice's hiss depth (dB) - the first of the trial depths at which the voice is as steady as its source (steady - each
# trial depth's steadiness, the voice's less the source's, dB), between two trial depths in proportion; the deepest when
# it never is
def voice_depth(depths, steady):
    for index, value in enumerate(steady):
        if value >= 0:
            if index == 0:
                return float(depths[0])
            before = steady[index - 1]
            return round(depths[index - 1] + (depths[index] - depths[index - 1]) * -before / (value - before), 1)
    return float(depths[-1])


def calibrate(module, out_dir, settings, jobs):
    """A voice model module's voices' hiss depths (the module's manifest lists its sonorants) - {perVoice, depths,
    voices: {key: {hiss - the depth, dB; steady - each trial depth's steadiness against the source, dB}}}: the
    validation split's clips (settings perVoice a voice) spoken at each of settings depths into out_dir (jobs Node
    renderers; the renderings removed after). A voice without a voiced frame has no depth (0)."""
    clips = quality.gap_clips(settings['perVoice'], 'val')
    os.makedirs(out_dir, exist_ok=True)

    # (a voice's clip's rendering at a trial depth)
    def synth_path(key, clip, depth):
        return os.path.join(out_dir, f'{key}-{clip["id"]}-{depth:g}.wav')
    quality.render([{'text': clip['text'], 'voice': key, 'hiss': depth, 'wav': synth_path(key, clip, depth)}
                    for depth in settings['depths'] for key, voice_clips in clips.items() for clip in voice_clips], jobs, module)
    voices = {}
    for key, voice_clips in clips.items():
        source = [quality.plain_clip(clip['wav']) for clip in voice_clips]
        steady = [quality.plain_measures([quality.plain_clip(synth_path(key, clip, depth)) for clip in voice_clips], source)['steady']
                  for depth in settings['depths']]
        voices[key] = {'hiss': 0.0 if None in steady else voice_depth(settings['depths'], steady), 'steady': steady}
    shutil.rmtree(out_dir)
    return {'perVoice': settings['perVoice'], 'depths': settings['depths'], 'voices': voices}


# The calibration's lines - each voice's depth and its trial depths' steadiness
def calibration_lines(result):
    lines = [f'{"voice":<10}{"hiss":>8}  steady at ' + ', '.join(f'{depth:g}' for depth in result['depths']) + ' dB']
    for key, voice in result['voices'].items():
        steady = '  '.join('-' if value is None else f'{value:+.2f}' for value in voice['steady'])
        lines.append(f'{key:<10}{voice["hiss"]:>8.1f}  {steady}')
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(prog='picovox_train.calibrate', description="The voices' hiss depths")
    parser.add_argument('module', help="a voice model module (its manifest lists its sonorants - an export's with --hiss)")
    parser.add_argument('--out', default=os.path.join(ROOT, 'build', 'calibrate'), help='the output directory')
    parser.add_argument('--config', default=RECIPE_PATH, help='the recipe (its voice hiss)')
    parser.add_argument('-j', '--jobs', type=int, default=8, help='the Node renderers')
    args = parser.parse_args(argv)
    result = calibrate(args.module, os.path.join(args.out, 'clips'), load_settings(args.config), args.jobs)
    path = os.path.join(args.out, 'hiss.json')
    with open(path, 'w', encoding='utf-8') as file:
        json.dump({key: voice['hiss'] for key, voice in result['voices'].items()}, file, indent=1)
    with open(os.path.join(args.out, 'calibrate.json'), 'w', encoding='utf-8') as file:
        json.dump(result, file, indent=1)
    print(f'calibrate: {result["perVoice"]} clips a voice at {len(result["depths"])} depths - {path}')
    print('\n'.join(calibration_lines(result)))
    return 0


if __name__ == '__main__':
    sys.exit(main())

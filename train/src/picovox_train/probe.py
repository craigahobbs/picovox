# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
The voice's probes - what a measure is made of, found before a training is spent on it (train/RUNBOOK-VOICE.md, the
paper's Sections 13.12 and 13.13): a known change made to the source's own clips, or to the frames the package speaks,
measured as the gate measures a voice (quality.py); the training's pitch tracks checked against the measured pitch;
and the experiments' runs in one table.

    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.probe source noise [LEVEL ...]
    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.probe source flutter [LEVEL ...]
    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.probe frames NAME=EDITS ... [--gap] [--model M]
    NN_DATA_DIR=build/train/data PYTHONPATH=... -m picovox_train.probe tracks
    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.probe runs build/train build/exp/NAME ...

- source - a measure's known cases: the source's own clips (the gate's - quality.gap_clips) with a change of a known
  size, measured against the clean clips as a voice is - what the change costs in the gap, and what it moves in the
  plain measures (the gap's points for a dB of steadiness: the price that says whether the recognizer and the direct
  measure agree about a change). The changes, above 1 kHz: noise - the voice's own spectrum and level at each moment
  with random phases, LEVEL dB of the voice there (a fuzz); flutter - the band's level swinging LEVEL dB, trough to
  peak, every 10 ms (what a head of two frames a decoder frame learned - model.py's interpolate).
- frames - the package's own speech with its frames edited (tools/renderLines.js's edits - {"scale": {name: factor},
  "add": {name: value}, "smooth": {name: ms}}; and "hiss": dB - every voice's hiss depth, calibrate.py's, in a module
  that lists its sonorants), each variant's plain measures against the source (--gap: the gap's too) beside the
  unedited speech's: which parameter a difference from the source is made of, in minutes -
  frames 'no jitter={"scale": {"jitter": 0}}' 'breath -6={"add": {"ah": -6}}' 'hiss 6={"hiss": 6}'
- tracks - the training's pitch tracks (the built data's - NN_DATA_DIR - which the trainer renders with and teaches)
  against the plain measure's pitch of the same audio, at the measure's voiced frames: the frames the measure hears an
  octave over the track (a pitch over the voice's ceiling is tracked an octave low - tts.pitch_range) and under it,
  the frames over a semitone apart, and the track's spread over the measure's
- runs - make train-voice's runs (their directories - TRAIN_DIR), each evaluated voice's word error rate, gap, and
  plain measures, and against the first: the gap's change, and the voices closer to the source by the gap and steadier
"""

import argparse
import json
import os
import shutil
import sys

import numpy
import torch

from . import ROOT, params, quality
from .wav import read_wav, write_wav


# The source's changes' band (Hz - a raised cosine from the first to the second), the noise's window (samples), and
# the flutter's rate (Hz - two 5 ms frames)
CHANGE_BAND = (800, 1200)
NOISE_WINDOW = 512
FLUTTER_HZ = 100

# The pitch tracks' check - its measures, and an octave apart and apart (semitones)
TRACK_MEASURES = ['frames', 'unvoiced', 'over', 'under', 'apart', 'spread']
OCTAVE_APART = 6
APART = 1


# A signal's part above CHANGE_BAND
def upper_band(samples, rate):
    frequency = numpy.fft.rfftfreq(len(samples), 1 / rate)
    edge = numpy.clip((frequency - CHANGE_BAND[0]) / (CHANGE_BAND[1] - CHANGE_BAND[0]), 0, 1)
    return numpy.fft.irfft(numpy.fft.rfft(samples) * (0.5 - 0.5 * numpy.cos(numpy.pi * edge)), len(samples))


# Samples with noise above CHANGE_BAND - the samples' own short-time spectrum there with random phases, at level dB of
# the samples' level there
def add_noise(samples, rate, level, rng):
    upper = upper_band(samples, rate)
    window = torch.hann_window(NOISE_WINDOW, dtype=torch.float64)
    spectrum = torch.stft(torch.from_numpy(upper), NOISE_WINDOW, NOISE_WINDOW // 4, window=window, return_complex=True)
    phases = torch.from_numpy(rng.uniform(-numpy.pi, numpy.pi, tuple(spectrum.shape)))
    noise = torch.istft(torch.polar(spectrum.abs(), phases), NOISE_WINDOW, NOISE_WINDOW // 4, window=window, length=len(samples)).numpy()
    return samples + 10 ** (level / 20) * numpy.sqrt(numpy.mean(upper ** 2) / max(numpy.mean(noise ** 2), 1e-20)) * noise


# Samples with the band above CHANGE_BAND swinging level dB, trough to peak, FLUTTER_HZ times a second
def add_flutter(samples, rate, level, _rng):
    swing = 10 ** (level / 40 * numpy.sin(2 * numpy.pi * FLUTTER_HZ * numpy.arange(len(samples)) / rate))
    return samples + (swing - 1) * upper_band(samples, rate)


# The source's changes - {name: (the change, its default levels)}
CHANGES = {'noise': (add_noise, [-18.0, -14.0, -10.0, -6.0]), 'flutter': (add_flutter, [1.0, 2.0, 4.0, 8.0])}


# Voices' measures' means - {name: the mean of the voices that have it; None, none} (a list's, by element)
def means(voices, names):
    result = {}
    for name in names:
        measured = [values[name] for values in voices.values() if values.get(name) is not None]
        result[name] = numpy.mean(measured, axis=0).tolist() if measured else None
    return result


# A table's lines - the columns' names over each row's values (a value there isn't: -)
def table_lines(label, names, rows, width=12):
    lines = [f'{label:28}' + ''.join(f'{name:>{width}}' for name in names)]
    for key, values in rows:
        cells = ['-' if values.get(name) is None else values[name] if isinstance(values[name], str) else f'{values[name]:.4g}'
                 for name in names]
        lines.append(f'{key:28}' + ''.join(f'{cell:>{width}}' for cell in cells))
    return lines


# Clips' measures against their sources' - the plain measures, and with the recognizer (model, device) the gap's
def clip_measures(paths, source_plain, recognizer=None, source_features=None):
    measures = quality.plain_measures([quality.plain_clip(path) for path in paths], source_plain)
    if recognizer is not None:
        pairs = [(quality.gap_features(*recognizer, path), features) for path, features in zip(paths, source_features)]
        measures = {**quality.gap_measures(pairs), **measures}
    return measures


# The source's clips' measures, for clip_measures - ({voice: [clip's plain samples]}, {voice: [clip's features]} - None
# without the recognizer)
def source_measures(clips, recognizer):
    plain = {key: [quality.plain_clip(clip['wav']) for clip in voice_clips] for key, voice_clips in clips.items()}
    features = recognizer and {key: [quality.gap_features(*recognizer, clip['wav']) for clip in voice_clips]
                               for key, voice_clips in clips.items()}
    return plain, features


# The gap's recognizer, for clip_measures - (model, device)
def load_recognizer():
    from . import ctc  # pylint: disable=import-outside-toplevel
    model, _, device = ctc.load_ctc()
    return model, device


def source(change, levels, out_dir, per_voice):
    """The source's clips with a change (CHANGES) at each level, against the clean clips - {change, levels, perVoice,
    results: [{level, voices: {key: measures}, the voices' means, price - the gap's points (fdL12) for each dB of
    steadiness lost; None, none lost}]} (the changed clips in out_dir, removed after)"""
    clips = quality.gap_clips(per_voice)
    recognizer = load_recognizer()
    plain, features = source_measures(clips, recognizer)
    rng = numpy.random.default_rng(1)
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for level in levels:
        voices = {}
        for key, voice_clips in clips.items():
            paths = []
            for clip in voice_clips:
                samples, rate = read_wav(clip['wav'])
                paths.append(os.path.join(out_dir, f'{key}-{clip["id"]}.wav'))
                write_wav(paths[-1], CHANGES[change][0](samples.mean(axis=1), rate, level, rng), rate)
            voices[key] = clip_measures(paths, plain[key], recognizer, features[key])
            for path in paths:
                os.remove(path)
        result = {'level': level, 'voices': voices, **means(voices, quality.GAP_MEASURES + quality.PLAIN_MEASURES + ['steadyBands'])}
        result['price'] = -result['fdL12'] / result['steady'] if result['steady'] is not None and result['steady'] < 0 else None
        results.append(result)
    return {'change': change, 'levels': levels, 'perVoice': per_voice, 'results': results}


def frames(variants, out_dir, per_voice, jobs, model=None, with_gap=False):
    """The package's speech of the gate's clips' texts with its frames edited - variants {name: edits} - against the
    source, the unedited speech first - {model, perVoice, results: [{name, edits, voices: {key: measures}, the voices'
    means}]} (the renderings in out_dir, removed after)"""
    clips = quality.gap_clips(per_voice)
    recognizer = load_recognizer() if with_gap else None
    plain, features = source_measures(clips, recognizer)
    results = []
    for name, edits in {'as spoken': {}, **variants}.items():
        directory = os.path.join(out_dir, f'variant-{len(results)}')
        os.makedirs(directory, exist_ok=True)
        paths = {key: [os.path.join(directory, f'{key}-{clip["id"]}.wav') for clip in voice_clips] for key, voice_clips in clips.items()}
        frame_edits = {name: value for name, value in edits.items() if name != 'hiss'}
        settings = {**({'edits': frame_edits} if frame_edits else {}), **({'hiss': edits['hiss']} if 'hiss' in edits else {})}
        quality.render([{'text': clip['text'], 'voice': key, 'wav': path, **settings}
                        for key, voice_clips in clips.items() for clip, path in zip(voice_clips, paths[key])], jobs, model)
        voices = {key: clip_measures(paths[key], plain[key], recognizer, features and features[key]) for key in clips}
        shutil.rmtree(directory)
        names = (quality.GAP_MEASURES if with_gap else []) + quality.PLAIN_MEASURES + ['steadyBands']
        results.append({'name': name, 'edits': edits, 'voices': voices, **means(voices, names)})
    return {'model': model, 'perVoice': per_voice, 'results': results}


# A corpus's clips of the gate's lengths - {voice key: [item]}, per_voice a voice, by id (a voice without one isn't there)
def gate_items(corpus, per_voice):
    keys = {settings['index']: key for key, settings in corpus.data.index['speakers'].items()}
    chosen = {}
    for item in sorted(corpus.items, key=lambda item: item['id']):
        seconds = item['sampleCount'] / quality.PLAIN_RATE
        if len(chosen.get(keys[item['speaker']], [])) < per_voice and quality.GAP_SECONDS[0] <= seconds <= quality.GAP_SECONDS[1]:
            chosen.setdefault(keys[item['speaker']], []).append(item)
    return chosen


def tracks(corpus, per_voice):
    """The corpus's pitch tracks against the plain measure's pitch of the same audio - {voices: {key: {frames - the
    measure's voiced frames, unvoiced - the share the track calls unvoiced, and of the rest: over and under - the
    shares where the measure is OCTAVE_APART semitones over and under the track, apart - over APART from it, spread -
    the track's pitch's standard deviation over the measure's}}, the voices' means}; per_voice clips of the gate's
    lengths a voice (by id), a voice without a frame both call voiced left out"""
    voices = {}
    for key, items in gate_items(corpus, per_voice).items():
        measured, tracked = [], []
        count = 0
        for item in items:
            low = quality.band_signals(corpus.audio(item, 0, item['sampleCount']).astype(numpy.float64), [quality.PITCH_BAND])[0]
            starts, periods = quality.voiced_frames(low)
            centers = (starts + (quality.VOICED_WINDOW + periods) / 2) / quality.PLAIN_RATE
            at = numpy.minimum(numpy.round(centers * params.FRAME_RATE).astype(int), len(item['voiced']) - 1)
            both = item['voiced'][at]
            measured.append(12 * numpy.log2(quality.PLAIN_RATE / periods[both]))
            tracked.append(12 * numpy.log2(item['f0'][at[both]]))
            count += len(starts)
        measured, tracked = numpy.concatenate(measured), numpy.concatenate(tracked)
        if len(measured):
            difference = measured - tracked
            voices[key] = {
                'frames': count, 'unvoiced': 1 - len(measured) / count, 'over': float(numpy.mean(difference > OCTAVE_APART)),
                'under': float(numpy.mean(difference < -OCTAVE_APART)), 'apart': float(numpy.mean(numpy.abs(difference) > APART)),
                'spread': float(tracked.std() / max(measured.std(), 1e-9))
            }
    return {'perVoice': per_voice, 'voices': voices, **means(voices, TRACK_MEASURES)}


def runs(directories):
    """make train-voice's runs' evaluated voices - [{name - the directory's, wer, the gap's and the plain measures,
    and against the first: change - the gap's (a share), closer and steadier - the voices nearer the source by the gap
    and by steadiness, of voices}]; a directory without an evaluated voice raises"""
    rows = []
    basis = None
    for directory in directories:
        path = os.path.join(directory, 'eval', 'voice', 'result.json')
        if not os.path.exists(path):
            raise ValueError(f'no evaluated voice in {directory} ({path})')
        with open(path, encoding='utf-8') as file:
            result = json.load(file)
        gap = result['gap']
        row = {'name': os.path.basename(os.path.normpath(directory)), 'wer': result['panel']['wer'],
               **{name: gap[name] for name in quality.GAP_MEASURES + quality.PLAIN_MEASURES}}
        if basis is None:
            basis = gap
        else:
            shared = [key for key in gap['voices'] if key in basis['voices']]
            steady = [key for key in shared if gap['voices'][key]['steady'] is not None and basis['voices'][key]['steady'] is not None]
            row.update(
                change=f'{gap["fdL12"] / basis["fdL12"] - 1:+.1%}', voices=len(shared),
                closer=f'{sum(gap["voices"][key]["fdL12"] < basis["voices"][key]["fdL12"] for key in shared)}/{len(shared)}',
                steadier=f'{sum(abs(gap["voices"][key]["steady"]) < abs(basis["voices"][key]["steady"]) for key in steady)}/{len(steady)}')
        rows.append(row)
    return rows


# The commands

def write_result(args, name, result):
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, name)
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(result, file, indent=1)
    return path


def source_command(args):
    result = source(args.change, args.levels or CHANGES[args.change][1], os.path.join(args.out, 'source'), args.per_voice)
    path = write_result(args, f'source-{args.change}.json', result)
    print(f'probe source: {args.change} added to the source\'s clips ({args.per_voice} a voice), against the clean clips - {path}')
    names = ['fdL12', 'fdL6', 'steady', 'presence', 'balance', 'price']
    print('\n'.join(table_lines(f'{args.change} (dB)', names, [(f'{result["level"]:g}', result) for result in result['results']])))
    return 0


def frames_command(args):
    variants = {}
    for variant in args.variants:
        name, _, edits = variant.partition('=')
        variants[name] = json.loads(edits)
    result = frames(variants, os.path.join(args.out, 'frames'), args.per_voice, args.jobs, args.model, args.gap)
    path = write_result(args, 'frames.json', result)
    print(f'probe frames: the package\'s speech with its frames edited ({args.per_voice} clips a voice), against the source - {path}')
    bands = [f'{low / 1000:g}-{high / 1000:g}k' for low, high in quality.STEADY_BANDS]
    rows = [(variant['name'], {**variant, **dict(zip(bands, variant['steadyBands'] or [None] * len(bands)))})
            for variant in result['results']]
    names = (quality.GAP_MEASURES if args.gap else []) + ['steady', *bands, 'presence', 'balance', 'pitchSpread', 'duration']
    print('\n'.join(table_lines('frames', names, rows)))
    return 0


def tracks_command(args):
    from . import trainmulti  # pylint: disable=import-outside-toplevel
    result = tracks(trainmulti.Corpus('tts', 'test'), args.per_voice)
    path = write_result(args, 'tracks.json', result)
    print(f'probe tracks: the training\'s pitch tracks against the measured pitch ({args.per_voice} clips a voice) - {path}')
    print('\n'.join(table_lines('voice', TRACK_MEASURES, [*result['voices'].items(), ('mean', result)])))
    return 0


def runs_command(args):
    names = ['wer', 'fdL12', 'change', 'closer', 'presence', 'steady', 'steadier', 'pitchSpread', 'duration']
    print('\n'.join(table_lines('run', names, [(row['name'], row) for row in runs(args.directories)])))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='picovox_train.probe', description="The voice's probes")
    parser.add_argument('--out', default=os.path.join(ROOT, 'build', 'probe'), help='the output directory')
    commands = parser.add_subparsers(dest='command', required=True)
    source_parser = commands.add_parser('source', help="a known change made to the source's clips, measured as a voice is")
    source_parser.add_argument('change', choices=sorted(CHANGES), help='the change')
    source_parser.add_argument('levels', nargs='*', type=float, help="the change's levels (dB; default: the change's)")
    source_parser.add_argument('--per-voice', type=int, default=40, help='held-out clips per voice')
    source_parser.set_defaults(func=source_command)
    frames_parser = commands.add_parser('frames', help="the package's speech with its frames edited, against the source")
    frames_parser.add_argument('variants', nargs='+', metavar='NAME=EDITS', help="a variant - its name and its edits (JSON)")
    frames_parser.add_argument('--gap', action='store_true', help="the gap's measures too")
    frames_parser.add_argument('--model', help='a voice model module to render with (default: the package\'s)')
    frames_parser.add_argument('--per-voice', type=int, default=40, help='held-out clips per voice')
    frames_parser.add_argument('-j', '--jobs', type=int, default=8, help='Node renderers')
    frames_parser.set_defaults(func=frames_command)
    tracks_parser = commands.add_parser('tracks', help="the training's pitch tracks against the measured pitch")
    tracks_parser.add_argument('--per-voice', type=int, default=40, help='held-out clips per voice')
    tracks_parser.set_defaults(func=tracks_command)
    runs_parser = commands.add_parser('runs', help="make train-voice's runs in a table, against the first")
    runs_parser.add_argument('directories', nargs='+', metavar='DIR', help="a run's directory (its TRAIN_DIR)")
    runs_parser.set_defaults(func=runs_command)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())

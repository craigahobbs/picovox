# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
The gap - how far each of the package's voices is from its source, the training speech's clips of its engine voice
(tts.py), in a pretrained speech model's features - the pinned wav2vec2 phoneme recognizer's (ctc.py): voice
training's quality measure, and make train's gate (panel.py) - and the plain measures of the same clips: what a
recognizer is built to ignore, in the units a listener would name.

    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.quality gap --out build/gap \\
        [--per-voice 40] [--model build/train/voiceModel.js] [-j 8]

Over per_voice held-out clips of each voice (the test split's, 3-9 s, by id), each synthesized by the package from its
text (tools/renderLines.js - the voices, gain, and limiter as the package speaks; --model another voice model module,
default the package's) and its source clip, both trimmed of silence:

- fdL12 - each voice's Frechet distance between its synthesized clips' frames and its source clips' in the
  recognizer's layer 12 - the gap's measure; fdL6 - the same in layer 6
- the plain measures (PLAIN_MEASURES), the voice's less its source's, or over it - bands (the third-octave band levels
  of the long-term spectrum, dB), balance (their mean distance, 125 Hz to 8 kHz) and presence (their mean from 1.6 to
  4 kHz - below 0, muffled); steadyBands (how alike one pitch period is to the next in 0.3-1, 1-2, 2-4, and 4-8 kHz -
  the correlation of two periods with the two a period later, as a harmonics-to-noise ratio, dB: the median voiced
  frame's) and steady (their mean above 1 kHz - below 0, a fuzz on the voice); pitchSpread (the voiced frames' pitch's
  standard deviation in semitones, over the source's - below 1, flatter), pitch (the median pitch over the source's);
  and duration (the speech's seconds over the source's)

The measure was chosen and validated in November 2026 (paper Section 13.9): of 20 candidates over 480 held-out clips, fd
on layer 12 had the largest gap to Phonon relative to the spread between trained seeds (about 400 to 1), with a second
take of the engine's own clips far closer than any voice of ours (the floor - every voice), each step of 8-6-5-4-bit
rounding farther, stage A alone (without the critic) farther, and the shipped 2.0 voice closer than the simpler recipe's
retrained voice in all twelve voices - as two blind A/B rounds (8 to 0) and the listener panel judged them. It compares
sets of clips of the same texts, so it suits evaluation, not a training loss. (The spectral-balance, pitch, and
movement measures that guided the October 2026 listening - picovox_train.quality measure - and the paired DTW distances
are in git history: the gap superseded them.)

The plain measures are of December 2026: listeners heard the voices as muffled with a fuzz that surged with the voice,
and the gap couldn't say why - a recognizer's features ignore a spectrum's balance and a voice's noise. Against the
source they found the voices 2 to 3.5 dB under it from 1.6 to 4 kHz (the -5 dB source shelf of 1.6.6, since removed)
and 2 to 3 dB less steady above 1 kHz (the head's two sub-frames alternate, and the noise doesn't pulse with the
voice as the source's does), with pitch 69 to 89% as spread. Two takes of the source's own clips differ by 0.3 dB of a
band and 0.1 to 0.4 dB of steadiness - the measures' floor.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy
import torch

from . import ROOT
from .wav import read_wav, resample, READ_ZEROS


# The gap measure's clips (seconds), its layers (the transformer's), and the trim's silence (dB below the loudest 20 ms
# frame) and margin (s)
GAP_SECONDS = (3.0, 9.0)
GAP_LAYERS = {'L12': 12, 'L6': 6}
GAP_MEASURES = ['fdL12', 'fdL6']
TRIM_DB = 40
TRIM_MARGIN = 0.05

# The plain measures (a voice's, and the voices' means), their clips' sample rate, the long-term spectrum's band centers
# (Hz - third octaves, 100 Hz to 10 kHz), balance's and presence's bands (indices - 125 Hz to 8 kHz, 1.6 to 4 kHz), the
# steadiness's bands (Hz), and steady's (indices - above 1 kHz)
PLAIN_MEASURES = ['balance', 'presence', 'steady', 'pitchSpread', 'pitch', 'duration']
PLAIN_RATE = 24000
BAND_CENTERS = [1000 * 2 ** ((index - 10) / 3) for index in range(21)]
BALANCE_BANDS = range(1, 20)
PRESENCE_BANDS = range(12, 17)
STEADY_BANDS = [(300, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
STEADY_ABOVE = range(1, 4)

# The pitch's band (Hz) and periods (samples), the voiced frames' hop and window (samples), and their periodicity (the
# low band's correlation a period on)
PITCH_BAND = (70, 900)
PITCH_LAGS = (60, 342)
VOICED_HOP = 480
VOICED_WINDOW = 720
VOICED_CORRELATION = 0.8


# Render jobs ([{text, voice, wav}, and a job's edits and hiss - tools/renderLines.js's]) with the package
# (tools/renderLines.js - its voice model, or a voice model module's), in processes Node processes at once
def render(jobs, processes, model=None):
    groups = [jobs[index::processes] for index in range(processes)]
    command = ['node', os.path.join('tools', 'renderLines.js'), *([os.path.abspath(model)] if model else [])]
    children = [subprocess.Popen(command, cwd=ROOT,  # pylint: disable=consider-using-with
                                 stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True) for group in groups if group]
    for child, group in zip(children, [group for group in groups if group]):
        child.stdin.write(''.join(json.dumps(job) + '\n' for job in group))
        child.stdin.close()
    failed = [child.wait() for child in children]
    if any(failed):
        raise RuntimeError('tools/renderLines.js failed')


# Samples trimmed of leading and trailing silence (20 ms frames TRIM_DB below the loudest), TRIM_MARGIN kept
def trim(samples, rate):
    size = rate // 50
    energy = numpy.array([numpy.mean(samples[index:index + size] ** 2) + 1e-12 for index in range(0, len(samples), size)])
    loud = numpy.nonzero(10 * numpy.log10(energy / energy.max()) > -TRIM_DB)[0]
    margin = int(TRIM_MARGIN * rate)
    return samples[max(0, loud[0] * size - margin):min(len(samples), (loud[-1] + 1) * size + margin)]


# A WAV file's features - {layer: [frames, dims] float64}: trimmed, at 16 kHz, normalized as the recognizer expects
def gap_features(model, device, path):
    samples, rate = read_wav(path)
    samples = resample(torch.from_numpy(numpy.ascontiguousarray(trim(samples.mean(axis=1), rate))[None]), rate, 16000, READ_ZEROS)[0]
    samples = ((samples - samples.mean()) / torch.sqrt(samples.var(unbiased=False) + 1e-7)).float()
    with torch.no_grad():
        outputs = model.wav2vec2(samples[None].to(device), output_hidden_states=True)
    return {name: outputs.hidden_states[index][0].cpu().double().numpy() for name, index in GAP_LAYERS.items()}


# The Frechet distance of two sets of frames [count, dims]
def frechet(first, second):
    cov_first, cov_second = numpy.cov(first, rowvar=False), numpy.cov(second, rowvar=False)
    values, vectors = numpy.linalg.eigh(cov_first)
    root = (vectors * numpy.sqrt(numpy.clip(values, 0, None))) @ vectors.T
    product = numpy.linalg.eigvalsh(root @ cov_second @ root)
    return float(numpy.sum((first.mean(0) - second.mean(0)) ** 2) + numpy.trace(cov_first) + numpy.trace(cov_second)
                 - 2 * numpy.sum(numpy.sqrt(numpy.clip(product, 0, None))))


# A voice's gap measures - its synthesized clips' features against their source clips' ([(synth, source)])
def gap_measures(pairs):
    return {f'fd{layer}': frechet(numpy.concatenate([synth[layer] for synth, _ in pairs]),
                                  numpy.concatenate([source[layer] for _, source in pairs])) for layer in GAP_LAYERS}


#
# The plain measures
#

# A clip's samples (mono, float64), trimmed of silence
def plain_clip(path):
    samples, rate = read_wav(path)
    return numpy.ascontiguousarray(trim(samples.mean(axis=1), rate), dtype=numpy.float64)


# A clip's bands' signals (each band's edges a raised cosine 5% of the edge's frequency wide)
def band_signals(samples, bands):
    size = 1 << max(10, int(numpy.ceil(numpy.log2(len(samples)))))
    spectrum = numpy.fft.rfft(samples, size)
    frequency = numpy.arange(len(spectrum)) * PLAIN_RATE / size
    signals = []
    for low, high in bands:
        edge = numpy.clip(numpy.minimum((frequency - low) / (0.05 * low), (high - frequency) / (0.05 * high)), 0, 1)
        signals.append(numpy.fft.irfft(spectrum * (0.5 - 0.5 * numpy.cos(numpy.pi * edge)), size)[:len(samples)])
    return signals


# The normalized cross-correlations [frames, lags] of a signal's windows at starts [frames] with the windows lags
# [frames, lags] later; a window is its width [frames] of samples, every step'th one
def correlations(signal, starts, lags, widths, step=1):
    offsets = numpy.arange(0, int(widths.max(initial=0)), step)
    inside = offsets[None, :] < widths[:, None]
    index = starts[:, None] + offsets[None, :]
    first = numpy.where(inside, signal[index], 0)
    second = numpy.where(inside[:, None, :], signal[index[:, None, :] + lags[:, :, None]], 0)
    cross = (first[:, None, :] * second).sum(-1)
    return cross / numpy.sqrt((first * first).sum(-1)[:, None] * (second * second).sum(-1) + 1e-30)


# A clip's voiced frames from its low band - (starts, periods), samples: every VOICED_HOP where the band is within 30 dB
# of its loudest frame and periodic, the pitch period the first lag near the best correlation (every sixth lag and
# sample - not a multiple of the period), then to the sample over two periods
def voiced_frames(low):
    starts = numpy.arange(0, max(0, len(low) - VOICED_WINDOW - 5 * PITCH_LAGS[1] - 30), VOICED_HOP)
    energy = (low[starts[:, None] + numpy.arange(0, VOICED_WINDOW, 6)[None, :]] ** 2).sum(-1)
    starts = starts[energy >= energy.max(initial=0) * 10 ** (-30 / 10)]
    coarse = numpy.arange(PITCH_LAGS[0], PITCH_LAGS[1] + 1, 6)
    values = correlations(low, starts, numpy.broadcast_to(coarse, (len(starts), len(coarse))), numpy.full(len(starts), VOICED_WINDOW), 6)
    best = values.max(-1)
    voiced = best >= VOICED_CORRELATION
    starts, values, best = starts[voiced], values[voiced], best[voiced]
    rough = coarse[numpy.argmax(values >= 0.92 * best[:, None], axis=-1)]
    fine = numpy.clip(rough[:, None] + numpy.arange(-8, 9)[None, :], 50, None)
    return starts, fine[numpy.arange(len(starts)), numpy.argmax(correlations(low, starts, fine, 2 * rough), axis=-1)]


# A band's steadiness at voiced frames [frames] - the correlation of two pitch periods with the two a period later (the
# period to within three samples, the peak interpolated)
def steadiness(band, starts, periods):
    values = correlations(band, starts, periods[:, None] + numpy.arange(-3, 4)[None, :], 2 * periods)
    best = 1 + numpy.argmax(values[:, 1:-1], axis=-1)
    rows = numpy.arange(len(starts))
    before, at, after = values[rows, best - 1], values[rows, best], values[rows, best + 1]
    curve = before - 2 * at + after
    peak = at - (before - after) ** 2 / (8 * numpy.where(curve < 0, curve, -1))
    return numpy.where(curve < 0, numpy.minimum(0.9999, peak), at)


# Clips' long-term spectrum - the third-octave bands' levels (dB re their sum) over the frames (2048 samples) within
# 25 dB of their clip's level
def band_levels(clips):
    size = 2048
    window = 0.5 - 0.5 * numpy.cos(2 * numpy.pi * numpy.arange(size) / size)
    power = numpy.zeros(size // 2 + 1)
    for clip in clips:
        frames = numpy.lib.stride_tricks.sliding_window_view(numpy.pad(clip, (0, max(0, size - len(clip)))), size)[::size // 2]
        active = (frames ** 2).mean(-1) >= (clip ** 2).mean() * 10 ** (-25 / 10)
        power += (numpy.abs(numpy.fft.rfft(frames[active] * window)) ** 2).sum(0)
    frequency = numpy.arange(size // 2 + 1) * PLAIN_RATE / size
    bands = numpy.array([power[(frequency >= center * 2 ** (-1 / 6)) & (frequency < center * 2 ** (1 / 6))].sum() + 1e-30
                         for center in BAND_CENTERS])
    return 10 * numpy.log10(bands / bands.sum())


# Clips' measures - {bands (band_levels), steady (each steadiness band's median over the voiced frames, as a
# harmonics-to-noise ratio, dB), pitchSpread (semitones - the voiced frames' pitch's standard deviation), pitch (Hz -
# their median), seconds}; steady, pitchSpread, and pitch are None of clips without a voiced frame
def clip_measures(clips):
    steady = [[] for _ in STEADY_BANDS]
    pitches = []
    for clip in clips:
        low, *bands = band_signals(clip, [PITCH_BAND, *STEADY_BANDS])
        starts, periods = voiced_frames(low)
        for values, band in zip(steady, bands):
            values.append(steadiness(band, starts, periods))
        pitches.append(12 * numpy.log2(PLAIN_RATE / periods))
    pitches = numpy.concatenate(pitches)
    measures = {'bands': band_levels(clips), 'steady': None, 'pitchSpread': None, 'pitch': None,
                'seconds': sum(len(clip) for clip in clips) / PLAIN_RATE}
    if len(pitches):
        # (a band of noise alone has no likeness - its ratio's floor, -40 dB)
        medians = numpy.maximum(1e-4, [numpy.median(numpy.concatenate(values)) for values in steady])
        measures.update(steady=10 * numpy.log10(medians / (1 - medians)), pitchSpread=float(pitches.std()),
                        pitch=float(2 ** (numpy.median(pitches) / 12)))
    return measures


# A voice's plain measures - its synthesized clips' measures against their source clips' (PLAIN_MEASURES, with bands
# and steadyBands - the voice's less the source's); a measure of the voiced frames is None when either has none
def plain_measures(synth, source):
    ours, theirs = clip_measures(synth), clip_measures(source)
    bands = ours['bands'] - theirs['bands']
    measures = {'bands': [round(float(value), 3) for value in bands],
                'balance': float(numpy.abs(bands[BALANCE_BANDS]).mean()), 'presence': float(bands[PRESENCE_BANDS].mean()),
                'steadyBands': None, 'steady': None, 'pitchSpread': None, 'pitch': None, 'duration': ours['seconds'] / theirs['seconds']}
    if ours['steady'] is not None and theirs['steady'] is not None:
        steady = ours['steady'] - theirs['steady']
        measures.update(steadyBands=[round(float(value), 3) for value in steady], steady=float(steady[STEADY_ABOVE].mean()),
                        pitchSpread=ours['pitchSpread'] / max(theirs['pitchSpread'], 1e-9), pitch=ours['pitch'] / theirs['pitch'])
    return measures


# Each voice's gap clips - {voice key: [clip with its wav]}: the test split's clips of GAP_SECONDS (by id), per_voice a
# voice (split - another split's: the calibration's are the validation split's)
def gap_clips(per_voice, split='test'):
    from . import tts  # pylint: disable=import-outside-toplevel
    settings = tts.load_settings()
    directory = tts.corpus_dir(settings)
    clips = {}
    for clip in sorted(tts.selection(settings), key=lambda clip: clip['id']):
        path = tts.wav_path(directory, clip)
        if clip['split'] == split and len(clips.get(clip['key'], [])) < per_voice and os.path.exists(path):
            samples, rate = read_wav(path)
            if GAP_SECONDS[0] <= len(samples) / rate <= GAP_SECONDS[1]:
                clips.setdefault(clip['key'], []).append({**clip, 'wav': path})
    return clips


def gap(model, out_dir, per_voice, jobs):
    """The gap of a voice model module (model - None, the package's) - each voice's measures over per_voice held-out
    clips, synthesized into out_dir (jobs Node renderers; the renderings removed after) - {model, perVoice, clips,
    voices: {key: {fdL12, fdL6, the plain measures}}, fdL12, fdL6, and each of PLAIN_MEASURES (the voices' means - of
    the voices that have the measure; None, none)}"""
    from . import ctc  # pylint: disable=import-outside-toplevel
    clips = gap_clips(per_voice)
    os.makedirs(out_dir, exist_ok=True)

    # (a voice's clip's rendering)
    def synth_path(key, clip):
        return os.path.join(out_dir, f'{key}-{clip["id"]}.wav')
    render([{'text': clip['text'], 'voice': key, 'wav': synth_path(key, clip)} for key, voice_clips in clips.items()
            for clip in voice_clips], jobs, model)
    recognizer, _, device = ctc.load_ctc()
    voices = {}
    for key, voice_clips in clips.items():
        pairs = [(gap_features(recognizer, device, synth_path(key, clip)), gap_features(recognizer, device, clip['wav']))
                 for clip in voice_clips]
        voices[key] = {**gap_measures(pairs), **plain_measures([plain_clip(synth_path(key, clip)) for clip in voice_clips],
                                                                [plain_clip(clip['wav']) for clip in voice_clips])}
        for clip in voice_clips:
            os.remove(synth_path(key, clip))
    result = {'model': model, 'perVoice': per_voice, 'clips': sum(len(voice_clips) for voice_clips in clips.values()), 'voices': voices}
    for name in GAP_MEASURES + PLAIN_MEASURES:
        measured = [values[name] for values in voices.values() if values[name] is not None]
        result[name] = sum(measured) / len(measured) if measured else None
    return result


# The gap's table - a line per voice, then the mean (a measure a voice doesn't have: -)
def gap_lines(result):
    names = GAP_MEASURES + PLAIN_MEASURES
    lines = [f'{"voice":16}' + ''.join(f'{name:>12}' for name in names)]
    for key, values in [*result['voices'].items(), ('mean', result)]:
        lines.append(f'{key:16}' + ''.join(f'{"-":>12}' if values[name] is None else f'{values[name]:12.4g}' for name in names))
    return lines


# The plain measures in a line - "presence -2.6 dB, steady -2.3 dB, pitch spread 79%" (a measure there isn't: n/a)
def plain_line(result):
    def number(name, form):
        return 'n/a' if result.get(name) is None else form.format(result[name])
    return (f'presence {number("presence", "{:+.1f} dB")}, steady {number("steady", "{:+.1f} dB")}, '
            f'pitch spread {number("pitchSpread", "{:.0%}")}')


def gap_command(args):
    result = gap(args.model, os.path.join(args.out, 'gap'), args.per_voice, args.jobs)
    path = os.path.join(args.out, 'gap.json')
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(result, file, indent=1)
    print(f'quality gap: {result["clips"]} clips - {path}')
    print('\n'.join(gap_lines(result)))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='picovox_train.quality', description="The voices' gap to their source clips")
    commands = parser.add_subparsers(dest='command', required=True)
    gap_parser = commands.add_parser('gap', help="the voices' distance from their source in wav2vec2 features")
    gap_parser.add_argument('--out', default=os.path.join(ROOT, 'build', 'quality'), help='the output directory')
    gap_parser.add_argument('--per-voice', type=int, default=40, help='held-out clips per voice')
    gap_parser.add_argument('--model', help='a voice model module to render with (default: the package\'s)')
    gap_parser.add_argument('-j', '--jobs', type=int, default=8, help='Node renderers')
    gap_parser.set_defaults(func=gap_command)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())

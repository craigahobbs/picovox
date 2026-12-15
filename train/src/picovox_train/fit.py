# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
The voice fitted clip by clip - the synthesizer's parameter frames fitted to each of the gate's source clips by
gradient descent through the differentiable synthesizer (from a trained network's frames, with the clip's own durations
and pitch, by the trainer's spectral and perceptual losses), then measured against the source as a voice is, beside
the network's own frames of the same clips rendered the same way: what the synthesizer can say that the network
doesn't - a bound, found before a training (the paper's Section 13.12: the fits measured a gap of 739 where the
network's frames measured 2,123, and 990 with steady frames and no noise in the sonorants - the gap is the network's,
not the synthesizer's). A new degree of freedom for the synthesizer, or a constraint on its frames, is tried here first
(train/RUNBOOK-VOICE.md).

    NN_DATA_DIR=build/train/data PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.fit \\
        build/train/runs/voice-b/last.pt [--out build/fit] [--per-voice 40] [--steps 400] [--wiggle 0] [--quiet-sonorants]

- --wiggle - the weight of the frames' distance from their neighbors' mean (tracks of straight pieces - no flutter)
- --quiet-sonorants - no aspiration or frication noise in the sonorants' voiced frames

The clips are the built data's (the test split's of the gate's lengths - probe.gate_items); the renderings (the
differentiable synthesizer's - the network's frames and the fitted) and the source clips are written to the output
directory (network/, fit/, source/ - for listening), the measures to fit.json.
"""

import argparse
import json
import os
import sys

import numpy
import torch

from . import ROOT, dsynth, params, probe, quality, trainmulti
from .losses import render_values, spectral_loss
from .model import MultiModel
from .wav import write_wav


# A batch's frames' losses (unit frames [B, 2F, COUNT]) - the trainer's spectral loss of random crops against the
# recording's, its perceptual loss (settings.perceptual_weight) of settings.perceptual_crops of them, and the wiggle
# (the frames' mean distance from their neighbors' mean)
def frame_losses(model, synth, unit, batch, settings, rng, seed):
    crop_values, target = trainmulti.crop(render_values(model, unit, batch), batch, settings.crop_frames, rng)
    count = len(batch['items'])
    audio = synth(crop_values, seed=[seed + index for index in range(count)], eq=model.eq(batch['speaker']))
    cutoffs = [0.95 * item['bandwidth'] for item in batch['items']]
    audio = trainmulti.band_limit(audio, cutoffs, trainmulti.SAMPLE_RATE)
    target = trainmulti.band_limit(target[:, :audio.shape[1]], cutoffs, trainmulti.SAMPLE_RATE)
    losses = {'spectral': spectral_loss(audio, target, trainmulti.SAMPLE_RATE, settings.max_hz)}
    if settings.perceptual_weight:
        rows = torch.tensor(rng.permutation(count)[:settings.perceptual_crops], device=unit.device)
        losses['perceptual'] = trainmulti.perceptual_loss(unit.device)(audio[rows], target[rows])
    inner = batch['frameMask'][:, 2:] * batch['frameMask'][:, 1:-1] * batch['frameMask'][:, :-2]
    wiggle = (unit[:, 1:-1] - 0.5 * (unit[:, 2:] + unit[:, :-2])).abs().mean(-1)
    losses['wiggle'] = (wiggle * inner).sum() / inner.sum().clamp(min=1)
    return losses


# A batch's frames fitted - (the network's unit frames, the fitted, the losses before and after - {name: (before,
# after)}): Adam on the frames' logits from the network's, steps of a cosine rate; quiet - the mask of the frames whose
# noises stay silent [B, 2F] (None, none)
def fit_batch(model, synth, batch, settings, options, quiet=None):
    with torch.no_grad():
        outputs = model(batch['tokens'], batch['durations'], batch['speaker'], frame_count=batch.get('frameCount'))
        network = outputs['unit']
        batch = {**batch, 'frameMask': outputs['frameMask'].repeat_interleave(model.config['subframes'], dim=1)[..., 0]}
    keep = torch.ones_like(network)
    if quiet is not None:
        for name in ('ah', 'af'):
            keep[..., params.INDEX[name]] = 1 - quiet
    logits = torch.logit(network.clamp(1e-4, 1 - 1e-4)).clone().requires_grad_(True)
    optimizer = torch.optim.Adam([logits], lr=options.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, options.steps), eta_min=options.lr / 10)
    rng = numpy.random.default_rng(1)
    for step in range(options.steps):
        losses = frame_losses(model, synth, torch.sigmoid(logits) * keep, batch, settings, rng, 1000 * (step + 1))
        total = losses['spectral'] + settings.perceptual_weight * losses.get('perceptual', 0) + options.wiggle * losses['wiggle']
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        scheduler.step()
    with torch.no_grad():
        fitted = torch.sigmoid(logits) * keep
        before, after = (frame_losses(model, synth, unit, batch, settings, numpy.random.default_rng(2), 7) for unit in (network, fitted))
    return network, fitted, {name: (float(before[name]), float(after[name])) for name in before}


# A batch's frames rendered whole (the differentiable synthesizer, each clip's own pitch) - a WAV file a clip in a directory
def render_batch(model, synth, unit, batch, directory):
    with torch.no_grad():
        values = render_values(model, unit, batch)
        eq = model.eq(batch['speaker'])
        for row, item in enumerate(batch['items']):
            audio = synth(values[row:row + 1, :2 * item['frameCount'] + 1], seed=[1000], eq=eq[row:row + 1])
            write_wav(os.path.join(directory, item['id'].replace('/', '-') + '.wav'), audio[0].cpu().numpy(), trainmulti.SAMPLE_RATE)


def fit(checkpoint, out_dir, options):
    """A checkpoint's network's frames and their fits, of the built data's gate clips, against the source - {checkpoint,
    perVoice, clips, steps, wiggle, quietSonorants, losses: {name: [before, after] - the clips' mean}, results: [{name
    - network, fit - voices: {key: measures}, the voices' means}]}; the renderings and the source clips in out_dir"""
    settings = trainmulti.default_settings(**trainmulti.recipe_defaults('voice.b'))
    device = torch.device(options.device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model = MultiModel(state['config'], priors=trainmulti.MULTI_PRIORS, dropout=0.0).to(device)
    model.load_state_dict(state['model'])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    synth = dsynth.DSynth(trainmulti.SAMPLE_RATE).to(device)
    corpus = trainmulti.Corpus('tts', 'test')
    sonorants = torch.tensor(trainmulti.sonorant_mask(corpus.data.index['vocab']), device=device)
    chosen = probe.gate_items(corpus, options.per_voice)
    index_of = {item['id']: index for index, item in enumerate(corpus.items)}
    indices = sorted((index_of[item['id']] for items in chosen.values() for item in items),
                     key=lambda index: corpus.items[index]['frameCount'])
    directories = {name: os.path.join(out_dir, name) for name in ('network', 'fit', 'source')}
    for directory in directories.values():
        os.makedirs(directory, exist_ok=True)

    # The fits, a batch of clips of like lengths at a time
    totals = {}
    for start in range(0, len(indices), options.batch):
        batch = trainmulti.collate(corpus, indices[start:start + options.batch], device)
        quiet = None
        if options.quiet_sonorants:
            with torch.no_grad():
                outputs = model(batch['tokens'], batch['durations'], batch['speaker'], frame_count=batch.get('frameCount'))
            token_at = torch.gather(batch['tokens'], 1, outputs['tokenIndex'])
            quiet = sonorants[token_at].repeat_interleave(model.config['subframes'], dim=1).float()
            quiet = quiet * (batch['voiced'][:, :quiet.shape[1]] > 0.5)
        network, fitted, losses = fit_batch(model, synth, batch, settings, options, quiet)
        render_batch(model, synth, network, batch, directories['network'])
        render_batch(model, synth, fitted, batch, directories['fit'])
        for name, values in losses.items():
            totals.setdefault(name, []).append([value * len(batch['items']) for value in values])
        print(f'fit: {min(start + options.batch, len(indices))}/{len(indices)} clips', file=sys.stderr, flush=True)

    # The measures, against the source clips
    recognizer = probe.load_recognizer()
    results = {name: {} for name in ('network', 'fit')}
    for key, items in chosen.items():
        paths = {name: [os.path.join(directory, item['id'].replace('/', '-') + '.wav') for item in items]
                 for name, directory in directories.items()}
        for item, path in zip(items, paths['source']):
            write_wav(path, corpus.audio(item, 0, item['sampleCount']), trainmulti.SAMPLE_RATE)
        plain = [quality.plain_clip(path) for path in paths['source']]
        features = [quality.gap_features(*recognizer, path) for path in paths['source']]
        for name, voices in results.items():
            voices[key] = probe.clip_measures(paths[name], plain, recognizer, features)
    names = quality.GAP_MEASURES + quality.PLAIN_MEASURES + ['steadyBands']
    return {
        'checkpoint': checkpoint, 'perVoice': options.per_voice, 'clips': len(indices), 'steps': options.steps, 'wiggle': options.wiggle,
        'quietSonorants': options.quiet_sonorants,
        'losses': {name: (numpy.sum(values, axis=0) / max(1, len(indices))).tolist() for name, values in totals.items()},
        'results': [{'name': name, 'voices': voices, **probe.means(voices, names)} for name, voices in results.items()]
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog='picovox_train.fit', description="The voice fitted clip by clip")
    parser.add_argument('checkpoint', help="a trained voice's checkpoint (the frames' start, the equalizer)")
    parser.add_argument('--out', default=os.path.join(ROOT, 'build', 'fit'), help='the output directory')
    parser.add_argument('--per-voice', type=int, default=40, help='held-out clips per voice')
    parser.add_argument('--steps', type=int, default=400, help="a batch's fitting steps")
    parser.add_argument('--lr', type=float, default=0.02, help='the learning rate (a cosine to a tenth of it)')
    parser.add_argument('--batch', type=int, default=24, help="a batch's clips")
    parser.add_argument('--wiggle', type=float, default=0.0, help="the weight of the frames' distance from their neighbors' mean")
    parser.add_argument('--quiet-sonorants', action='store_true', help="no noise in the sonorants' voiced frames")
    parser.add_argument('--device', default=trainmulti.default_settings().device)
    args = parser.parse_args(argv)
    result = fit(args.checkpoint, args.out, args)
    path = os.path.join(args.out, 'fit.json')
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(result, file, indent=1)
    print(f'fit: {result["clips"]} clips, {args.steps} steps - {path}')
    print('  losses, the network\'s frames to the fitted: ' +
          ', '.join(f'{name} {before:.4g} to {after:.4g}' for name, (before, after) in result['losses'].items()))
    names = ['fdL12', 'fdL6', 'steady', 'presence', 'balance']
    print('\n'.join(probe.table_lines('frames', names, [(result['name'], result) for result in result['results']])))
    return 0


if __name__ == '__main__':
    sys.exit(main())

# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
Export - a trained model (a trainmulti.py checkpoint) to the browser's format, <out>/<voice>.bin
and <out>/<voice>.json (default train/data/), which lib/model.js loads (and package.py packages as a module):

    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.export build/train/runs/voice-b/best.pt --voice multi

The multi-speaker model (model.py's MultiModel) exports whole: its speaker table (a row per voice - the training
speech's voices, tts.py, in the recipe's order) and its channel equalizers (eq_table, dB, a row per speaker,
float32); the manifest lists the speakers (id, key - the package's voice key, sex, source - the engine's model and
voice, median F0). With the voices' hiss depths (--hiss - calibrate.py's: how far the package lowers the frication noise
under each voice's sonorants, dB) the speakers have them (hiss) and the manifest lists the sonorant tokens (sonorants).

The weights are quantized to 7 bits (quant.py): every weight matrix, convolution kernel, and embedding table as
integers with one float32 scale per output channel (row) - symmetric, the scale the row's largest magnitude / 63; the
matrices and kernels rounded by GPTQ (their layers' inputs - input_covariances: the float model run on CALIBRATION
training utterances with their recorded durations, a fixed selection), the embedding table (a lookup) to the nearest;
the biases and layer norm parameters, a small fraction of the model, stay float32. The .bin is the tensors' data back to
back (each quantized tensor's packed values - "packed", BITS bits each - then its float32 scales; or its float32
data), aligned to 4 bytes; the .json manifest lists each tensor's name, shape, encoding (with its bits), and byte
offsets, with the model config, the vocabulary remap, and the default speaker's channel equalizer (the first's, male -
the package's default voice).

The quantization (quant.py) is the only lossy step - quantized_model() gives the PyTorch model with the exported
weights (dequantized), which lib/model.js must match.

The manifest's training record (the checkpoint's step, validation, and arguments) has its paths relative to the
repository root.
"""

import argparse
import collections
import copy
import json
import os
import sys

import numpy
import torch

from . import ROOT, params, quant, root_relative
from .data import DATA_DIR, CorpusData
from .model import MultiModel, core_parameter_count, parameter_count
from .trainmulti import sonorant_mask


OUT_DIR = os.path.join(ROOT, 'build', 'export')
FORMAT_VERSION = 1

# The quantization's calibration - this many training utterances (the training split's, a fixed seed's selection)
CALIBRATION = 256
CALIBRATION_SEED = 0


# Load a checkpoint's model (on the CPU, in eval mode) - (model, checkpoint)
def load_model(path, device='cpu'):
    state = torch.load(path, map_location=device, weights_only=False)
    model = MultiModel(state['config'], priors=state.get('priors'))
    model.load_state_dict(state['model'])
    return model.to(device).eval(), state


# The exported tensors of a model's state - {name: tensor} - the whole speaker table, and the channel equalizers as a
# table of gains (dB)
def exported_tensors(model):
    tensors = collections.OrderedDict()
    for name, tensor in model.state_dict().items():
        if name == 'eq_free':
            tensor = params.EQ_RANGE_DB * torch.tanh(tensor)
            name = 'eq_table'
        tensors[name] = tensor.detach().cpu().float()
    return tensors


# The training speech's data (data.py's CorpusData - the multi-speaker model's corpus), which the export reads for its
# calibration, its token remap, its speakers, and its license
def training_data():
    return CorpusData(os.path.join(DATA_DIR, 'tts'))


# The calibration utterances - [(tokens [1, N], durations [1, N], speaker [1])] - CALIBRATION of the training speech's
# training split (a fixed seed's selection, in corpus order)
def calibration_items(data):
    speakers = data.index['speakers']
    entries = data.entries('train')
    if len(entries) > CALIBRATION:
        order = numpy.random.default_rng(CALIBRATION_SEED).permutation(len(entries))[:CALIBRATION]
        entries = [entries[index] for index in sorted(order)]
    items = []
    for entry in entries:
        tokens = slice(entry['tokenOffset'], entry['tokenOffset'] + entry['tokenCount'])
        items.append((torch.tensor(numpy.array(data.tokens[tokens], dtype=numpy.int64))[None],
                      torch.tensor(numpy.array(data.durations[tokens], dtype=numpy.int64))[None],
                      torch.tensor([speakers[entry['speaker']]['index']])))
    return items


# The quantized layers' input covariances - {weight name: H [in, in]} (float64, the mean over the calibration inputs of
# x x^T); a depthwise convolution's per channel, [channels, kernel, kernel] (each channel's windows); not the embedding
# tables (lookups); data - the training speech's (training_data)
def input_covariances(model, data):
    modules = dict(model.named_modules())
    sums = {}
    hooks = []
    for name, tensor in exported_tensors(model).items():
        module = modules.get(name.rsplit('.', 1)[0])
        if not quant.is_quantized(tensor, name) or isinstance(module, torch.nn.Embedding):
            continue

        def hook(_module, inputs, _output, name=name, module=module):
            inputs = inputs[0].detach().double()
            if isinstance(module, torch.nn.Conv1d):
                padding = module.padding[0]
                windows = torch.nn.functional.pad(inputs, (padding, padding)).unfold(2, module.kernel_size[0], 1)[0]
                covariance, count = torch.einsum('ctk,ctj->ckj', windows, windows), windows.shape[1]
            else:
                rows = inputs.reshape(-1, inputs.shape[-1])
                covariance, count = rows.T @ rows, rows.shape[0]
            total, seen = sums.get(name, (0.0, 0))
            sums[name] = (total + covariance, seen + count)
        hooks.append(module.register_forward_hook(hook))
    with torch.no_grad():
        for tokens, durations, speaker in calibration_items(data):
            model(tokens, durations, speaker)
    for hook in hooks:
        hook.remove()
    return {name: (total / count).numpy() for name, (total, count) in sums.items()}


# A model's exported quantized tensors - {name: (values, scales)} (quant.quantize's, GPTQ where the layer has a
# covariance)
def quantized_tensors(model, data):
    covariances = input_covariances(model, data)
    return {name: quant.quantize(tensor, covariances.get(name)) for name, tensor in exported_tensors(model).items()
            if quant.is_quantized(tensor, name)}


# A copy of a model with its weights quantized and dequantized - the exported model, in PyTorch
def quantized_model(model, data):
    model = copy.deepcopy(model)
    state = model.state_dict()
    for name, (values, scales) in quantized_tensors(model, data).items():
        state[name] = torch.tensor(quant.dequantize(values, scales, state[name].shape))
    model.load_state_dict(state)
    return model


# The token remap for inference - tokens rare or unseen in training to the nearest well-trained token: phrase ends to
# <period>, a vowel's rare stress to its commonest stress
def token_remap(vocab, counts, minimum=10):
    remap = {}
    for index, token in enumerate(vocab):
        if counts.get(index, 0) >= minimum or token in ('<pad>',):
            continue
        if token in ('<question>', '<wh>', '<exclamation>'):
            remap[token] = '<period>'
        elif token[-1:].isdigit():
            variants = [f'{token[:-1]}{stress}' for stress in range(3)]
            best = max(variants, key=lambda variant: counts.get(vocab.index(variant), 0))
            if counts.get(vocab.index(best), 0) >= minimum:
                remap[token] = best
        elif token == '<unk>':
            remap[token] = '_'
    return remap


# The training token counts of the training speech - (counts, its vocabulary)
def training_token_counts(data):
    counts = collections.Counter()
    for entry in data.entries('train'):
        counts.update(numpy.asarray(data.tokens[entry['tokenOffset']:entry['tokenOffset'] + entry['tokenCount']]).tolist())
    return counts, data.index['vocab']


# The multi-speaker model's speaker list - [{id, key, sex, source, medianF0}] from the training speech's index (each
# speaker's row its index)
def speaker_list(state, data):
    speakers = data.index['speakers']
    out = []
    for index, key in enumerate(state['speakers']):
        speaker = speakers[key]
        if speaker['index'] != index:
            raise ValueError(f'speaker {key}: table row {index} is not its index {speaker["index"]}')
        engine = speaker['engine']
        out.append({'id': index, 'key': key, 'sex': speaker['sex'], 'source': f'{engine["model"]} {engine["voice"]} ({engine["digest"]})',
                    'medianF0': speaker['medianF0']})
    return out


# A checkpoint's training arguments as the manifest records them - every absolute path relative to the repository root,
# '/'-separated (a published model never records the training machine's paths, nor its platform's separator)
def relative_paths(value):
    if isinstance(value, dict):
        return {key: relative_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [relative_paths(item) for item in value]
    if isinstance(value, str) and os.path.isabs(value):
        return root_relative(value)
    return value


# An export's speakers' hiss depths set (its manifest, <model_path>.json, rewritten) - depths {speaker key: dB}, a
# speaker without one 0 - the manifest
def set_hiss(model_path, depths):
    with open(f'{model_path}.json', encoding='utf-8') as file:
        manifest = json.load(file)
    for speaker in manifest['speakers']:
        speaker['hiss'] = float(depths.get(speaker['key'], 0))
    with open(f'{model_path}.json', 'w', encoding='utf-8') as file:
        json.dump(manifest, file, indent=1)
    return manifest


# Export a model - writes <out>/<voice>.bin and <voice>.json, returns the manifest (the default speaker's - the first's -
# channel equalizer); hiss - the speakers' hiss depths ({speaker key: dB}, a speaker without one 0; None - a model
# without them, which speaks as its network does): the speakers' hiss, and the manifest's sonorants
def export(model, state, voice, out_dir=OUT_DIR, hiss=None):
    os.makedirs(out_dir, exist_ok=True)
    corpus = training_data()
    chunks = []
    offset = 0
    tensors = []
    quantized = quantized_tensors(model, corpus)
    for name, tensor in exported_tensors(model).items():
        entry = {'name': name, 'shape': list(tensor.shape)}
        if name in quantized:
            values, scales = quantized[name]
            data = quant.pack(values)
            entry.update({'encoding': 'packed', 'bits': quant.BITS, 'offset': offset, 'scaleOffset': offset + _aligned(len(data))})
            chunks.append(data + b'\0' * (_aligned(len(data)) - len(data)))
            chunks.append(scales.tobytes())
            offset += _aligned(len(data)) + len(scales.tobytes())
        else:
            data = tensor.numpy().astype('<f4').tobytes()
            entry.update({'encoding': 'float32', 'offset': offset})
            chunks.append(data)
            offset += len(data)
        tensors.append(entry)
    binary = b''.join(chunks)
    counts, vocab = training_token_counts(corpus)
    with torch.no_grad():
        eq = [round(float(value), 3) for value in model.eq(torch.tensor([0]))[0]]
    manifest = {
        'format': 'voice-synth-nn', 'version': FORMAT_VERSION, 'voice': voice, 'kind': 'multi',
        'description': 'The multi-speaker neural model (picovox_train/trainmulti.py) - tokens to durations to synthesizer '
                       'parameter frames (picovox_train/params.py), rendered by lib/render.js; a voice is a row of the speaker table',
        'config': model.config, 'parameterNames': params.NAMES, 'frameRate': params.FRAME_RATE,
        'speakers': speaker_list(state, corpus), 'defaultSpeaker': 0,
        'eq': eq, 'remap': token_remap(vocab, counts), 'vocab': vocab,
        'parameterCount': parameter_count(model),
        'parameterCountCore': core_parameter_count(model),
        'bytes': len(binary), 'tensors': tensors,
        'training': {'step': state.get('step'), 'val': state.get('val'), 'args': relative_paths(state.get('args'))},
        'license': f'Trained on speech generated by {corpus.index["license"]}'
    }
    with open(os.path.join(out_dir, f'{voice}.bin'), 'wb') as file:
        file.write(binary)
    if hiss is not None:
        manifest['sonorants'] = [token for token, sonorant in zip(vocab, sonorant_mask(vocab)) if sonorant]
    with open(os.path.join(out_dir, f'{voice}.json'), 'w', encoding='utf-8') as file:
        json.dump(manifest, file, indent=1)
    return manifest if hiss is None else set_hiss(os.path.join(out_dir, voice), hiss)


def _aligned(size):
    return (size + 3) // 4 * 4


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m picovox_train.export', description='Export a model for lib/model.js')
    parser.add_argument('checkpoint')
    parser.add_argument('--voice', required=True)
    parser.add_argument('--out', default=OUT_DIR)
    parser.add_argument('--hiss', help="the voices' hiss depths - a JSON file, {speaker key: dB} (calibrate.py's hiss.json)")
    args = parser.parse_args(argv)
    model, state = load_model(args.checkpoint)
    hiss = None
    if args.hiss:
        with open(args.hiss, encoding='utf-8') as file:
            hiss = json.load(file)
    manifest = export(model, state, args.voice, args.out, hiss)
    sizes = {suffix: os.path.getsize(os.path.join(args.out, f'{args.voice}.{suffix}')) for suffix in ('bin', 'json')}
    print(json.dumps({'voice': args.voice, 'parameters': manifest['parameterCount'], 'bytes': sizes,
                      'quantized': sum(1 for tensor in manifest['tensors'] if tensor['encoding'] == 'packed'),
                      'float32': sum(1 for tensor in manifest['tensors'] if tensor['encoding'] == 'float32'),
                      'remap': manifest['remap']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())

# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
make train's trained models - the check that starts make train, the report that ends it, and make train-install. The
check (needs) is of what a run needs that the repository doesn't hold, before its first stage - a run from nothing found
the listener panel's program missing an hour and a half in: the programs on the path (Node, and for the voice
whisper.cpp's whisper-cli) and, with clips of the training speech still to generate, the TTS engine (Ollama answering -
its model pulled if missing, its digest the recipe's). make train trains both models to
their gates in TRAIN_DIR (TRAIN_DIR/g2pModel.js and voiceModel.js) and leaves lib/models/ unchanged; the report says
what each model is, how the voice scored against the shipped one, and whether each differs from the committed module.
make train-install replaces the committed modules with the trained ones that differ - the G2P below its comment header,
the voice but its manifest's provenance (each differs run to run); make train-install-voice and train-install-g2p, one
model.

    PYTHONPATH=train/src python3 -B -m picovox_train.trained needs [--voice]                      # make train's check
    PYTHONPATH=train/src python3 -B -m picovox_train.trained report build/train                  # make train's report
    PYTHONPATH=train/src python3 -B -m picovox_train.trained install build/train [--model voice]  # make train-install
"""

import argparse
import json
import os
import re
import shutil
import sys

from . import ROOT, package, read_json, tts
from .books import display_path


# The committed modules
MODELS_DIR = os.path.join(ROOT, 'lib', 'models')


# The programs make train runs - each with what installs it (whisper-cli: the listener panel's, the voice's alone)
PROGRAMS = {'node': 'Node.js (nodejs.org)', 'whisper-cli': 'whisper.cpp (brew install whisper-cpp)'}


# The trained models in TRAIN_DIR - [(name, its stamp - the stage that writes it, its module)]
MODELS = [('voice', 'package.done', 'voiceModel.js'), ('G2P', 'g2p.done', 'g2pModel.js')]


# A generated module's lines below its comment header - its leading comment lines (its provenance - the checkpoints'
# digests - differs run to run; a line of base64 weights below it may start with // too)
def module_body(path):
    with open(path, encoding='utf-8') as file:
        lines = file.read().split('\n')
    return lines[next((index for index, line in enumerate(lines) if not line.startswith('//')), len(lines)):]


# A voice module's content but its provenance - (its manifest without its provenance - the commit, the hashes, and the
# gate's scores differ run to run - and the text after the manifest: its weights), as tools/packagecheck.js compares a
# package with its export
def voice_content(path):
    with open(path, encoding='utf-8') as file:
        text = file.read()
    match = re.search(r'^export const manifest = (.*?);$', text, re.M | re.S)
    # (the manifest's literal is JSON with its long strings concatenated - package.py's wrap_json)
    manifest = json.loads(re.sub(r'(?<!\\)"\s*\+\s*"', '', match.group(1)))
    manifest.pop('provenance', None)
    return manifest, text[match.end():]


# Whether a trained module differs from the committed one - the G2P below its comment header, the voice but its
# provenance
def differs(name, path, committed):
    if name == 'G2P':
        return module_body(path) != module_body(committed)
    return voice_content(path) != voice_content(committed)


# How a trained module is identical to the committed one
IDENTICAL = {'G2P': ' (below its header)', 'voice': ' (but its provenance)'}


# The trained models present in TRAIN_DIR - [(name, path, committed path)]
def trained_models(train_dir):
    return [(name, os.path.join(train_dir, module), os.path.join(MODELS_DIR, module))
            for name, stamp, module in MODELS if os.path.exists(os.path.join(train_dir, stamp))]


# A model module's size - "N bytes (N KB gzipped)" (package.py's sizes)
def module_size(path):
    with open(path, encoding='utf-8', newline='') as file:
        size = package.module_size(file.read())
    return f'{size["bytes"]:,} bytes ({size["gzipBytes"] / 1000:.0f} KB gzipped)'


# The voice's lines - its size, its voices' hiss depths (calibrate.py's - its manifest's speakers'), and the gate's panel
# scores against the shipped model (TRAIN_DIR/eval/summary.json), with the plain measures against the source
# (quality.py - its spectrum's presence, its steadiness, its pitch's spread)
def voice_lines(train_dir, path):
    with open(path, encoding='utf-8') as file:
        parameters = re.search(r'"parameterCount":(\d+)', file.read())
    lines = [f'{int(parameters.group(1)):,} parameters, {module_size(path)}' if parameters else module_size(path)]
    speakers = voice_content(path)[0].get('speakers', [])
    if any('hiss' in speaker for speaker in speakers):
        lines.append("the voices' hiss depths (dB under their sonorants): " +
                     ', '.join(f'{speaker["key"]} {speaker["hiss"]:g}' for speaker in speakers))
    summary_path = os.path.join(train_dir, 'eval', 'summary.json')
    if os.path.exists(summary_path):
        summary = read_json(summary_path)
        rows = {row['name']: row for row in summary['rows']}
        voice, shipped = rows.get(summary['name']), rows.get(summary['against'])
        if voice and shipped:
            lines.append(f'the listener panel: WER {voice["wer"]:.2f}% (shipped {shipped["wer"]:.2f}%, '
                         f'{voice["wer"] - shipped["wer"]:+.2f}), gap to the source {voice["gap"]:.0f} (shipped {shipped["gap"]:.0f}, '
                         f'{100 * (voice["gap"] / shipped["gap"] - 1):+.1f}%)')
            if 'plain' in voice and 'plain' in shipped:
                lines.append(f'against the source: {voice["plain"]} (shipped: {shipped["plain"]})')
            tolerance = summary['tolerance']
            lines.append(f'the gate: {"passed" if summary["passed"] else "FAILED"} (WER at most {tolerance["wer"]} points '
                         f'above the shipped model\'s, the gap at most {100 * tolerance["gap"]:g}% above, and no plain measure '
                         'farther from the source by more than its tolerance)')
    return lines


# The G2P's lines - its gate's check (TRAIN_DIR/logs/g2p.log's last "check:" line) when it differs
def g2p_lines(train_dir):
    log_path = os.path.join(train_dir, 'logs', 'g2p.log')
    if not os.path.exists(log_path):
        return []
    with open(log_path, encoding='utf-8') as file:
        checks = [line.strip() for line in file if line.startswith('check:')]
    return checks[-1:]


# make train's check - each need that is missing, on a line; 1 with any
def command_needs(args):
    programs = ['node'] + (['whisper-cli'] if args.voice else [])
    missing = [f'{program} isn\'t on the path - {PROGRAMS[program]}' for program in programs if shutil.which(program) is None]
    settings = tts.load_settings()
    if not tts.generated(settings):
        try:
            tts.check_engine(settings['engine'])
        except tts.EngineError as error:
            missing.append(str(error))
    for line in missing:
        print(f'make train: {line}')
    return 1 if missing else 0


def command_report(args):
    models = trained_models(args.train_dir)
    print(f'make train: the trained models in {display_path(args.train_dir)} (lib/models/ unchanged)')
    for name, path, committed in models:
        changed = differs(name, path, committed)
        state = f'differs from {display_path(committed)}' if changed else f'identical to {display_path(committed)}{IDENTICAL[name]}'
        print(f'  The {name} - {display_path(path)}: {state}')
        lines = voice_lines(args.train_dir, path) if name == 'voice' else (g2p_lines(args.train_dir) if changed else [])
        for line in lines:
            print(f'    {line}')
    if not models:
        print('  None - no model has finished its training')
    elif len(models) < len(MODELS):
        print('Next: make train - make train-check and make train-install need both models')
    else:
        print('Next: the training dashboard (python3 -m http.server, then http://localhost:8000/tools/dashboard/), then make train-check '
              '(the package\'s tests with the trained models, and the voice lab staged with them to listen), then make train-install')
    return 0


def command_install(args):
    models = [model for model in trained_models(args.train_dir) if args.model in (None, model[0].lower())]
    installed = []
    for name, path, committed in models:
        if differs(name, path, committed):
            shutil.copyfile(path, committed)
            installed.append(name)
            print(f'install: {display_path(committed)} is now {display_path(path)}')
        else:
            print(f'install: {display_path(path)} is identical to {display_path(committed)}{IDENTICAL[name]} - '
                  f'{display_path(committed)} kept')
    if 'G2P' in installed:
        print('install: the voice\'s data, built with the earlier G2P, is rebuilt by the next make train')
    if installed:
        print('install: next, make commit, then commit lib/models/')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m picovox_train.trained', description='make train\'s trained models')
    commands = parser.add_subparsers(dest='command', required=True)
    needs_parser = commands.add_parser('needs', help='make train\'s check - the programs and the TTS engine a run needs')
    needs_parser.add_argument('--voice', action='store_true', help='the voice\'s needs too (whisper-cli)')
    needs_parser.set_defaults(func=command_needs)
    report_parser = commands.add_parser('report', help='make train\'s report - each trained model, and whether it differs')
    report_parser.add_argument('train_dir', help='make train\'s TRAIN_DIR')
    report_parser.set_defaults(func=command_report)
    install_parser = commands.add_parser('install', help='make train-install - the trained models that differ into lib/models/')
    install_parser.add_argument('train_dir', help='make train\'s TRAIN_DIR')
    install_parser.add_argument('--model', choices=('voice', 'g2p'), help='one model (default: both)')
    install_parser.set_defaults(func=command_install)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())

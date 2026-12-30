# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
The neural voice's training pipeline - a small network that maps our front end's phoneme tokens to durations and
interpretable source-filter parameters, trained end to end through a differentiable synthesizer against the training
speech - a local TTS model's, generated at train time and measured with our own tools - and the G2P network that
pronounces every word. make train (the Makefile) runs it from the recipe, train/data/train.json.

The front end and the G2P:

- frontend.py - the token vocabulary (vocab.json) and a Python port of lib/lexicon.js textToPhrases, every word
  pronounced by the app's G2P network (g2pmodel.py - lib/g2p.js's inference, bit for bit, on lib/models/g2pModel.js)
- g2p.py - the G2P network's training, the recipe in train/data/train.json; heteronyms.py - its relabeled
  words from the training speech's measured readings (train/data/g2p-relabel.json); the dictionary's label errors
  are corrected by train/data/g2p-fixes.json (a one-off audit's)
- context.py - the heteronyms by context: the G2P's reading input and ambiguity head, and the context network
  (picovox_train.context export writes lib/models/g2pModel.js); contextlabels.py - their labels (train/data/context-labels.json);
  contextcheck.py - the labels' checks (train/RUNBOOK.md Section 7): the seed check of a labels file and the comparison
  of two (a label change's acceptance), the tag mappings' trust table, and the labeling list;
  contextwrite.py - the written sentences (train/data/context-sentences.json): the writer's brief (and the far
  sentences' - a reading decided far from its word), and the check of the sentences a writer returns;
  readings.py - the dictionary's variants clustered into readings, how two readings are told apart in the audio, the
  measured words and the corpus's coverage of them, and the shared phone helpers
- unseen.py - the unseen texts' measure: the wrong words per 1,000 of two texts nobody labeled, as a G2P module says them
  - by blind readers' verdicts, kept (train/data/unseen.json), with the sheet of what has none (train/RUNBOOK.md Section 8)
- spelled.py - the words in capitals: the labels of the G2P's spelled head (context.py trains it in the reading stage) -
  whether a word in capitals is spelled, its letters' names ("AI", "TOC"), or read ("NOT", "NASA")
- lib/tokens.js - the same tokens in JavaScript, from lib/lexicon.js, for browser-side inference

The data:

- tts.py - the training speech: book sentences (the heteronym coverage, then the fill's books) spoken by a
  local TTS model through Ollama (the recipe's tts section - its model pinned by digest, a voice for each of the
  package's voices), cached in downloads/tts/<model>-<digest>/, CTC-aligned, checked, and built in data.py's format
  (build/nn/data/tts/)
- ctc.py - our speech measurement: a wav2vec2 phoneme recognizer's CTC posteriors (the network in plain PyTorch -
  wav2vec2.py - from its pinned checkpoint) - the forced alignment, the greedy
  phone checks, and the candidate vote between pronunciations; measure.py - the training speech's heteronym tokens'
  readings, by the CTC vote, gated by its controls, and (--said) the forms the voices say of words
- data.py - the training data's featurization and format (tokens, durations from the alignment - align.py - 24 kHz
  audio, and Praat's auxiliary tracks), and its loader (CorpusData)
- wav.py - WAV files (16-bit PCM) read and written with the standard library, exactly as libsndfile does, and resampling (a
  windowed sinc in torch - the corpora's long filter, the perceptual loss's short one)
- books.py - the pinned book texts (train/data/books.json): the Project Gutenberg books the training speech and the
  heteronym labels read, each fetched once and verified by its SHA-256 - a revised text is never
  used
- corpora.py - the pinned downloads: the CMU Pronouncing Dictionary, the wav2vec2 phoneme recognizer, and the listener
  panel's Whisper model

The synthesizer:

- params.py - the parameter set (32 interpretable source-filter parameters per 5 ms frame, their units, ranges, and
  network normalization), and the channel equalizer; lib/params.js is generated from it
  (python -m picovox_train.params --write-js)
- dsynth.py - the differentiable synthesizer (PyTorch, batched, any sample rate) - harmonic voicing through the
  tract's analytic response, and STFT-filtered noise; lf.py (the LF pulse's harmonic table) and rng.py (the
  counter-based noise shared with JavaScript)
- spectral.py - the STFT, its magnitude, and the mel filterbank (losses.py's multi-resolution STFT and log-mel loss,
  and discriminator.py's critic input)
- lib/render.js - the same synthesizer in JavaScript (browser and Node, streaming); lib/lf.js, lib/rng.js,
  lib/fft.js

The network:

- model.py's MultiModel and trainmulti.py - the multi-speaker model: a speaker table (a row per voice) conditioning
  the network (FiLM), trained on the training speech with an adversarial spectrogram critic (discriminator.py)
  against the over-smoothing; the losses are losses.py's, and perceptual.py's
- perceptual.py - the perceptual loss: the rendered crops against the recordings in the pinned wav2vec2 phoneme
  recognizer's layers 3 and 6 (ctc.py's, frozen)
- optim.py - the training step's options for trainmulti.py: the lean gradient clip and AdamW step, and the
  warmup-stable-decay schedule
- quant.py - the export's 7-bit weight quantization (per row, GPTQ's error-aware rounding), shared by export.py,
  lib/model.js, and the G2P's export
- export.py - export to <voice>.bin and .json (7-bit packed weights - quant.py); package.py - an export
  as a generated JavaScript module (lib/models/voiceModel.js), loaded by lib/package.js (tools/packagecheck.js checks
  it); lib/model.js - the forward pass in JavaScript; lib/transforms.js - the voice and style transforms;
  tools/speak.js - text to WAV (Node)

The pipeline's tools:

- panel.py - the listener panel's scoring of an exported model or a packaged module (Whisper's word error rate on the
  panel texts, and the gap to its source - quality.py), and make train's gate (the trained voice within the recipe's
  tolerances of the shipped one - the word error rate, the gap, and the plain measures)
- smoke.py - every training entry point for a few steps on the CPU (the pipeline's smoke test)
- quality.py - the gap: each voice's distance from its source clips (the training speech) in the pinned wav2vec2
  recognizer's features (fdL12, the Frechet distance of its layer 12's frames, the package speaking - voice training's
  quality measure, and the gate's), and the plain measures of the same clips - what a recognizer ignores: the
  spectrum's balance, the voice's steadiness from one pitch period to the next, the pitch's spread, and the duration
- calibrate.py - the voices' hiss depths: a trained voice calibrated against its source after its training - how far
  the package lowers the frication noise under each voice's sonorants (a hiss the network speaks that its source
  doesn't have), the depth at which the voice is as steady as its source on the validation split's clips, to the
  recipe's limit (the panel's evaluation calibrates a checkpoint's export; export.py writes the depths)
- probe.py - the voice's probes, for a question a training shouldn't be spent on: a known change made to the source's
  own clips (noise, flutter) and measured as a voice is - what a dB of a plain measure costs in the gap; the package's
  speech with its frames edited, against the source - which parameter a difference is made of; the training's pitch
  tracks against the measured pitch; and make train-voice's runs in one table (train/RUNBOOK-VOICE.md)
- fit.py - the voice fitted clip by clip: the synthesizer's parameter frames fitted to each of the gate's source clips
  through the differentiable synthesizer and measured as a voice is, beside the network's own frames of the same
  clips - what the synthesizer can say that the network doesn't; a constraint on the frames, or a new loss, is tried
  here before a training (train/RUNBOOK-VOICE.md)
- stepcheck.py - the trainer's step-0 losses on fixed batches, exactly, to check a change leaves training unchanged
- gpulock.py - a command run holding the GPU lock (make train's GPU stages one at a time)
- filelock.py - a file's exclusive lock, on POSIX and Windows (the GPU lock, the training speech's build lock)
- trained.py - make train's trained models: its check before the first stage (needs - the programs and the TTS engine a
  run needs), its report (each model's size and scores, and whether it differs from the committed module) and make
  train-install (the trained modules that differ into lib/models/)

(The rule-based synthesizer's bridge and comparisons, the single-speaker model and trainer, the spectral correction
head, the all-convolution encoder, the size search, the finished experiments' evaluations, and the training on human
recordings - CMU ARCTIC, LibriTTS-R and its MFA alignments, CREMA-D, the speaker pool, dropped in 2.0.0 - are in git
history.)
"""

import json
import os


# The repository root (train/src/picovox_train/ is three levels below it) - the data, the corpora, the build outputs,
# and the package's modules (lib/) the pipeline reads
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# make train's recipe - the training settings of every stage
RECIPE_PATH = os.path.join(ROOT, 'train', 'data', 'train.json')

# A path relative to the repository root, '/'-separated - as the training's files and keys record a path, the same on
# every platform; a path the root can't reach (on Windows, another drive's) is itself
def root_relative(path):
    try:
        return os.path.relpath(path, ROOT).replace(os.sep, '/')
    except ValueError:
        return path


# Read a JSON file - the training's data and settings (the tests give objects for some - tests/helpers.py json_files)
def read_json(path):
    with open(path, encoding='utf-8') as file:
        return json.load(file)


# The package's source directory (train/src) - the PYTHONPATH of the pipeline's Python subprocesses
SOURCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

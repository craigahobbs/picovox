# PicoVox: Realistic Neural Speech Synthesis in About a Megabyte of JavaScript

Craig A. Hobbs, with Claude (Anthropic)

December 2026 - a working paper, updated as the work it describes finishes; this version describes picovox 2.0.15.
The sections keep the order the work took: the earlier ones report the systems the shipped one replaced (the
rule-based synthesizer, the teacher and its distillation, the human recordings), with the numbers measured then.


## Abstract

We build American English text-to-speech that runs entirely on the listener's device - in a web browser or in Node -
from a package of about a megabyte (1,007 KB as npm's compressed tarball; 1.5 MB unpacked), with no server, no
recorded speech, no WebAssembly, and no runtime dependencies. A neural network of 281K parameters predicts the 32
interpretable parameters of a classic source-filter synthesizer every 5 ms, trained end to end through a
differentiable copy of the synthesizer; a rule-based version of the same synthesizer, calibrated against measurements
of 43 human speakers, had been rated 1-2 out of 5 for naturalness. The network is trained directly on about 50 hours
of speech that a local text-to-speech model generates at train time in twelve voices - no human recordings, and no
larger teacher: the distillation the first versions used was matched without it. The source model is the target, and
each voice is measured against its source's clips of the same texts: a 0.88% Whisper word error rate, a distance in a
phoneme recognizer's features, and plain measures a listener would name - the spectrum's presence within 0.5 dB of the
source's, the pitch 95% as spread, the speech as long, and the voiced sound 0.2 dB less steady. Where the recognizer
and a plain measure disagreed, the disagreement was taken apart and calibrated on the source's own clips, not settled
by ear; and what describes a voice's source - how high it speaks, how steady it is - is measured from that source,
voice by voice, not tuned by hand. The package synthesizes about 55 times faster than real time in Node, and 2.5 to 3.4 times real time where
JavaScript is interpreted without a JIT (as Safari does on a phone for any page served over plain http). Every word is
pronounced by a neural grapheme-to-phoneme network of 661K parameters (a possessive as its word, with its suffix by
rule) - a 48K-parameter context network of it reads heteronyms from their sentence, 95.5% of a 1,279-sentence exam
written for their readings - in place of a 3.6 MB
pronouncing dictionary. A cross-validated audit of that dictionary against audiobook readers' speech found label
errors the network had faithfully learned - "Hobbes" read as "hobbies" - and corrected them; the heteronyms' readings
are measured in the synthetic speech by our own phoneme recognizer, each measure trusted only if it passes its
controls. One command generates the training speech, measures it, and rebuilds both networks from pinned book texts in
about 80 minutes on a laptop GPU (the speech cached; two and a half hours from nothing), and its gate passes a
retrained model only if it is no worse than the one it replaces in any of the measures.


## 1. Introduction

An audiobook player for the 2,000-book public-domain catalog we assembled (Standard Ebooks and Project Gutenberg) needs
voices that are pleasant for hours, intelligible, and free: no server, no per-character fees, no recordings to
license. The player is a static web page - it runs from GitHub Pages or `python3 -m http.server` - so the voices must
run in the browser, start speaking within a second, and fit in a page's download.

Modern neural text-to-speech systems sound excellent but are large (tens to hundreds of millions of parameters) and
usually need a neural vocoder or an audio codec to produce sound. Classic formant synthesis is tiny and fast but
sounds robotic. We take a hybrid path: keep a classic source-filter synthesizer as the sound generator, and train a
small network to drive it. The network's outputs remain interpretable - pitch, voicing, breathiness, formant
frequencies and bandwidths - so voices and speaking styles can also be shaped by simple transforms of its output, and
a difference from the source can be traced to the parameters that make it.

The work proceeded in stages, each judged by measurement: a rule-based synthesizer calibrated to human speech
(Section 4), a single-speaker neural parameter predictor (Sections 5 and 6), a multi-speaker, multi-style teacher
(Section 7), and its distillation to a small student (Section 8) - the network that ships is that student's size,
trained since without the teacher. The text front end went through the same arc - from a pronouncing dictionary to
one small network that pronounces every word, reads heteronyms from their context, and was cleaned of the
dictionary's own errors (Section 9). Section 3 describes how we measure; Section 10 describes `make train`, which
rebuilds every model from scratch; Section 11, how its time came down from 114 to 71 minutes; Section 12, the package
(picovox on npm) and the audiobook player built on it (PicoShelf); and Section 13, the switch from human recordings
to speech a local TTS model generates at train time - and from there the present method: a better source model would
replace this one, so the voices are judged only by how closely they emulate their source, the gap measured
(Section 13.9), trained against (13.10), taken apart into what a listener hears (13.12), and its causes found before a
training is spent on them (13.13).


## 2. System overview

![The speech pipeline, from text to audio](pipeline.svg)

1. **Text to phonemes** (`lib/lexicon.js`, `lib/g2p.js`). The text is normalized (numbers - a four-digit number as a
   year, ordinals, decades, percentages, money, times, Roman numerals; abbreviations - including the month and day
   abbreviations, Nov. and Mon. - punctuation, an aside's parentheses as commas), and every word is pronounced by the
   grapheme-to-phoneme (G2P) network, with phonemes and stress; there is no dictionary at runtime. For a word whose reading depends on its neighbors ("read", "lead", "lives"), the network's
   ambiguity head says so and a small context network chooses the reading (Section 9).
2. **Phonemes to tokens** (`lib/tokens.js`). A fixed table maps phonemes and prosodic cues to 78 token IDs: the
   phonemes, word boundaries, a start marker, and punctuation tokens (comma, period, question, wh-question, exclamation)
   that tell the network how a phrase should rise, fall, or pause.
3. **Tokens to synthesizer parameters** (`lib/model.js`). The acoustic network (305,035 parameters) predicts each
   token's duration and then, every 5 ms, 32 synthesizer parameters. A speaker embedding and a style embedding condition
   it. Its decoder streams: it runs a chunk of frames at a time, so speech starts before the sentence is decoded.
4. **Parameters to audio** (`lib/render.js`). A source-filter synthesizer - Liljencrants-Fant (LF) glottal pulses and
   noise through resonant filters - renders the audio, by default at 24 kHz, the voices' training rate. There is no
   neural vocoder.

Everything runs in JavaScript, in Node and in a browser (in a Web Worker for long texts), with no dependencies.


## 3. Evaluation method

We judge every acoustic change by measurement, using three instruments, and every pronunciation change by a fourth.

### 3.1 An automatic listener panel

A panel of pretrained models scores a fixed evaluation set (`tools/panel-texts.json`: six Harvard sentences, six
narrative passages with dialogue from public-domain books, two questions, and two exclamations):

| Listener | Model | Measures |
| --- | --- | --- |
| Naturalness | UTMOS22 (strong) | Predicted mean opinion score, 1-5 |
| Intelligibility | Whisper `base.en` | Word error rate (WER) against the text |
| Speaker identity | ECAPA-TDNN (VoxCeleb) | 192-dimension speaker embedding; cosine similarity |
| Style | emotion2vec+ base | Emotion probabilities (angry, disgusted, fearful, happy, neutral, sad, ...) - for the style experiments; retired with the style network (Section 12.7) |

We calibrated the panel on human and commercial speech before trusting it:

| Speech | UTMOS mean | WER |
| --- | --- | --- |
| Human - CMU ARCTIC speakers (bdl, rms, aew, slt, clb) | 4.28-4.39 | 2.7-4.7% |
| Human - LibriTTS-R audiobook readers (six) | 3.77-4.40 | 2.6-8.2% |
| Apple Samantha (unit selection) | 3.94 | 3.9% |
| Apple Daniel (unit selection, British) | 3.41 | 5.7% |
| Apple Fred (1980s formant synthesis) | 2.81 | 10.6% |

Two speaker-embedding facts guided later work: shifting a voice's pitch alone does not make a new speaker (similarity
0.99 to the original), while different human speakers score 0.0-0.5. On the CREMA-D emotional corpus (Section 7.1),
the emotion model recognizes the actors' intended emotion 86.8% of the time (unweighted recall 87.1%) - far above the
crowd's audio-only agreement of about 40%, which suggests CREMA-D was in its training lineage; we treat its scores on
our own voices as optimistic.

From Section 8 on, a model's panel score is its mean over six of the model's speakers (three female, three male) by
the 16 panel texts, spoken exactly as the package speaks (every word pronounced by the G2P network); its similarity is
to the teacher's rendering of the same speaker and text. Similarities are therefore comparable only against one
teacher.

### 3.2 Human speech targets

To calibrate voices against real speech, we measure human recordings and our synthesized speech with the same
Praat-based analysis (`tools/targets.py`, removed with the rule-based synthesizer in commit 33fbfad; see git history):
F0 level, range, declination, and final falls; vowel formants F1-F4 at 20%, 50%, and 80% of each vowel; phone durations,
articulation rate, and phrase-final lengthening; pauses per minute and per punctuation mark; the long-term average
spectrum; voice quality (H1-H2, H1-A3, harmonics-to-noise ratio, jitter, shimmer, cepstral peak prominence); intensity
dynamics; and fricative spectra. The targets are 43 speakers from CMU ARCTIC and LibriTTS-R dev-clean. A voice is
compared to one target speaker, or placed among the human speakers of its sex as z-scores - which separates "another
speaker's voice" from "something no human does".

### 3.3 Human listening rounds

A listening page (the Voice Lab) presents each round's samples - the same three passages from *Moby-Dick*, *Pride
and Prejudice*, and *Walden* in every round - for ratings of naturalness and listenability (1-5), A/B preferences,
and free-text notes. Round 3 added blind tests: a real recording of the speaker the network learned from beside the
network's rendering of the same sentence. One listener (the first author) has rated every round so far; the human
results are therefore indicative, and the automatic panel carries the quantitative comparisons. The same listener's
reports from everyday use of the audiobook player started two of the pronunciation fixes of Section 9.

### 3.4 Pronunciation measures

The G2P network is measured four ways, each against its training labels (the CMU Pronouncing Dictionary's first
pronunciation, as corrected in Sections 9.4, 9.6, and 9.7):

- **Book-token error** - the share of the dictionary-word tokens of 22 evaluation books (2,385,182 tokens) the network
  pronounces differently from the label, phonemes and stress, with the number of distinct words wrong. This is what a
  listener hears.
- **Top-10K wrong** - how many of the 10,000 most frequent book words are wrong.
- **Monitoring WER** - the word error rate on 2,000 dictionary words held out of training (sampled half uniformly and
  half by frequency); mostly rare names, so its absolute level is high.
- **Regression sets** (`train/data/heteronyms-test.json`, `train/data/names-test.json`, run through the package's front end
  by `tools/heteronyms.js`): sentences with the word in context and its accepted and rejected pronunciations, by kind -
  *default* (52 sentences: a heteronym's usual reading), *context* (54: the readings only the context decides),
  *missing* (3: readings the dictionary lacks), and *names* (73: names with verified pronunciations); the capitals
  set (`train/data/capitals-test.json`, Section 9.12) adds *acronym* and *shouted* (42 each). Each kind has a
  minimum, and the G2P check of Section 10.2 fails below it.


## 4. Rule-based formant synthesis

The rule-based synthesizer (`lib/speak.js`, `lib/klatt.js`, `lib/glottal.js`, `lib/voices.js`) and its analysis and
evaluation tools were removed from the repository in commit 33fbfad once the neural voices replaced it; see git history.

### 4.1 The synthesizer

The baseline is a from-scratch JavaScript implementation of a Klatt-style cascade formant synthesizer with an LF glottal
source, driven by rules: Klatt's duration rules, a rule-based intonation model, and per-phoneme formant targets with
coarticulation. Voices are data (`lib/voices.js`, removed in commit 33fbfad): 80 documented parameters per voice, specs
that inherit from a base, and style transforms (scale, add, set, blended by intensity). The two voices, male and female,
started as one speaker's model with a pitch and formant shift - which the speaker-embedding panel saw through
(similarity 0.66 between them).

### 4.2 Calibration against human speech

We calibrated the rules in four tracks against the human targets, each integrated only if the panel did not regress:

- **Voice source and micro-dynamics**: replacing sinusoidal pitch and formant drift (an audible warble) with
  low-passed noise; F0 flutter; a breath-noise high shelf while voicing; louder accented syllables; jitter,
  breathiness, and Rd set from human voice-quality measures.
- **Rhythm and pauses**: phone durations fit to ARCTIC and LibriTTS-R rate-normalized durations, phrase-final
  lengthening, longer unstressed vowels, and audiobook-style pauses that grow with phrase length.
- **Vowels and consonants**: vowel tables fit to American speakers, back-vowel fronting after coronal consonants,
  late-gliding diphthongs, and corrected non-sibilant fricative spectra.
- **Intonation**: accent placement (given words, accent spacing, unaccented reporting verbs), a higher sentence
  onset, gentler declination carried across commas, livelier accents, and recalibrated final falls.

| Measure | Male before | Male after | Female before | Female after |
| --- | --- | --- | --- | --- |
| UTMOS (panel mean) | 3.16 | 3.14 | 3.25 | 3.33 |
| Whisper WER | 11.4% | 9.4% | 9.3% | 9.8% |
| Distance from the human population (RMS of z-scores) | 1.69 | 0.90 | 1.63 | 1.04 |

The calibration moved the voices most of the way into the human population on the measured statistics - roughly
halving their distance - but barely moved the naturalness predictor, and the human listener rated both rounds 1-2
out of 5 (Section 6). The listener's notes named the problem: "it sounds like a non-native English speaker -
intonations a little off - a little warble here and there." Measured gaps remained in liquids (about 2 dB weak),
intensity range, declination (-1.8 against -0.7 semitones per second), pause frequency (11-12 against 21-23 per
minute), and voice-source detail. Rule tuning had reached diminishing returns.


## 5. Neural parameter prediction

### 5.1 A differentiable source-filter synthesizer

To train a network to drive the synthesizer without hand-labeled formant targets, we wrote a differentiable version
of it in PyTorch (`picovox_train/dsynth.py`), DDSP-style - no recursive filters:

- Voicing is harmonic synthesis: each frame's harmonic amplitudes are the product of the voicing level, the LF
  pulse's Fourier coefficients for the frame's Rd (a precomputed table), a source shelf, and the analytic frequency
  response of the vocal tract (six formants, a nasal pole and zero, higher poles) at each harmonic.
- The glottal phase is computed cycle by cycle on the CPU with jitter and shimmer; it is not differentiated (F0's
  gradient flows through the harmonic amplitudes).
- Aspiration and frication noise are shaped in the frequency domain (short-time Fourier transform, overlap-add).

A JavaScript renderer (`lib/render.js`) implements the same synthesizer and matches the PyTorch output sample for
sample when given the same noise.

### 5.2 The network

The single-speaker model (`nn/model.py`'s `Model`, 748,251 parameters, trained by `nn/train.py` - both removed in
commit 7f667db in favor of the multi-speaker model of Section 7; see git history) is a small non-autoregressive
network in the FastSpeech family: token embeddings, an encoder of convolution and self-attention blocks, a duration
predictor (log duration per token, plus a pause probability and pause length at boundary tokens), a length regulator,
and a convolutional decoder whose head outputs two 5 ms parameter frames per 10 ms frame, each parameter squashed
into its physical range. A static 24-band channel equalizer per speaker models the recording channel. There is no
absolute positional encoding, so any length works; long texts are spoken a sentence at a time.

### 5.3 Training

Training runs end to end through the differentiable synthesizer against CMU ARCTIC recordings of one speaker (slt,
female; bdl, male; about 50 minutes each), with the recorded durations and recorded F0 (teacher forcing). The losses
are a multi-resolution STFT loss and a log-mel loss; duration losses (phone durations, pause classification, pause
lengths); an F0 regression loss on Praat's pitch (F0 gets no useful gradient through the synthesizer); and weak,
fading guides (formant targets from Praat, formant order, trajectory smoothness). Front-end tokens are produced
identically by the JavaScript and Python front ends, verified on 6,850 texts.

### 5.4 What limits quality

Two diagnostics located the ceiling:

- **Analysis by synthesis.** Fitting the synthesizer's parameters directly to each recording, frame by frame, with no
  network (`nn/fit.py`, removed in commit 6ef55ff; see git history), reaches a UTMOS of about 3.84 - the best this
  synthesizer can sound under that fitting procedure, given the right parameters.
- **A prosody oracle.** Rendering the network's spectral parameters with the recording's own durations and pitch
  (`nn/oracle.py`, removed in commit 6ef55ff) barely helps: prosody is not the limit; the spectral envelope is.

The network over-smooths formant bandwidths (and over-produces aspiration noise); narrowing the bandwidths to 0.6 of
their predicted values at inference raises UTMOS from about 3.6 to about 3.85. That fixed scale is a stopgap; the
multi-speaker training addresses the cause (Section 7).

### 5.5 Export and inference

Weights are quantized to 8 bits per row (one scale per row) and exported with a JSON manifest: 811,844 bytes per
voice. `lib/model.js` runs the network in plain JavaScript at 10-14 times real time in Node on an Apple M3 Max,
and the JavaScript and PyTorch outputs agree to within quantization.


## 6. Results

### 6.1 Objective scores

| Speech (held-out sentence and panel texts) | UTMOS |
| --- | --- |
| Human recording - ARCTIC slt (female) | 4.34 |
| Human recording - ARCTIC bdl (male) | 4.14 |
| Neural - bdl (male) | 4.07-4.21 |
| Neural - slt (female) | 3.79-3.99 |
| Analysis-by-synthesis ceiling | about 3.84 |
| Rule-based, calibrated | 3.49-3.54 |

Whisper transcribed the held-out sentence exactly from both neural voices.

### 6.2 Human listening

Mean ratings on a 1-5 scale, over the same three passages per voice (one listener):

| Round | Voices | Naturalness | Listenability | Preference |
| --- | --- | --- | --- | --- |
| 1 - baseline rules | male, female | 1.5 | 1.0 | dry over room ambience ("a little echo-y") |
| 2 - calibrated rules | male, female | 1.8 | 1.2 | calibrated over round 1, both voices |
| 3 - neural | bdl (male) | 3.7 | 3.7 | neural over calibrated rules, both voices |
| 3 - neural | slt (female) | 3.0 | 2.0 | "tinny and a little static" |

In the round-3 blind tests, the listener correctly picked the real recording for the female voice - and picked the
**network's** rendering as the real recording for the male voice.

The step from rules to a neural predictor of the same synthesizer's parameters mattered far more than all the rule
calibration: naturalness roughly doubled. The female voice's remaining defect matches the diagnosis of Section 5.4 -
over-smoothed bandwidths and excess high-frequency noise read as "tinny" and "static".


## 7. A multi-speaker, multi-style teacher

The goal was ten voices (five female, five male) for reading many kinds of books - for example a warm literary
narrator, an older authoritative voice, a young bright voice, a brisk nonfiction voice, and a gentle voice - each
with emotional styles, from one model of about 1M parameters. The model was trained; it became the teacher of the
model that ships (Section 8). The ten designed voices were specified then (`test/voices.json`: blends of the speaker
table's rows, a style, and parameter transforms) and ship now as `lib/synthesis.js`'s voice and style tables (checked
against it), beside the model's ARCTIC bdl (male) and slt (female) speakers.

### 7.1 Data

*Through version 1.6. Since 2.0 the voice trains on speech a local TTS model generates, with no human recordings
(Section 13.2).*

- **American audiobook readers.** LibriTTS-R train-clean-100 and dev-clean (CC BY 4.0) plus four CMU ARCTIC
  speakers. An accent classifier (SpeechBrain's CommonAccent ECAPA model), run on 16 clips per speaker, kept speakers
  confidently classified as American: **237 speakers (120 female, 117 male), 52.7 hours**.
- **Emotional speech.** CREMA-D (ODbL): 91 actors, 12 sentences, 7,442 clips in six emotions (angry, disgusted,
  fearful, happy, neutral, sad) at several intensities. CREMA-D has no phone alignments; a wav2vec2 phoneme CTC model
  force-aligned all 7,442 clips with no failures.
- Each speaker's pitch range and formant ceiling were measured for the F0 and formant analysis, and each speaker's
  naturalness was scored (UTMOS, four clips each) to guide voice design.
- **Pronounced as the package pronounces.** The training texts were first tokenized with the dictionary. They are now
  pronounced by the G2P network itself (Section 9), through a Python port of `lib/g2p.js` that is bit-exact - V8's
  `Math.exp` and `Math.tanh` included - so the voice trains on the tokens it will be given. With the network's
  pronunciations the build includes 37,536 of 40,518 utterances (55.97 hours; 36,053 with the dictionary), and the
  readers' phones match the LibriTTS-R alignments slightly better (94.53% against 93.78%). A heteronym token takes the
  reading the forced aligner heard where it differs from the front end's (3,364 tokens), except where the two differ
  only by S against Z, which the aligner cannot judge (Section 9.5).

### 7.2 Model and training

The architecture of Section 5.2 gains a learned speaker embedding table and a style embedding (one vector per emotion,
scaled by intensity, neutral at zero), both conditioning the encoder, duration predictor, and decoder. A voice at
inference can be any convex blend of speaker embeddings - so designed voices need not clone any one reader - and a
style any emotion at any intensity. The model has **965,803 parameters** (952,683 excluding the speaker and
equalizer tables). Training is staged: readers first (stage A, the first 15,000 steps of a 30,000-step schedule), then
the emotional styles with an adversarial spectrogram critic and feature matching (stage B). Over-smoothing is attacked
directly - by the critic and loss changes - instead of with the fixed bandwidth scale.

One incident is worth recording: the first launch of stage A did not learn (losses flat through step 350) because
non-finite gradients came from logarithms of exactly-zero spectra in the spectral losses; a small epsilon fixed it,
and a 120-step smoke test confirmed falling losses before the relaunch.

### 7.3 Results

UTMOS of the checkpoints of the first teacher's runs, reading the *Moby-Dick* opening (the single-speaker neural
voices score 4.21 for bdl and 3.99 for slt on the same text):

| Voice | A: step 5,000 | A: step 10,000 | A: step 15,000 | **B: step 5,000** |
| --- | --- | --- | --- | --- |
| Reader 2843 (male) | 3.82 | 3.75 | 3.99 | **4.22** |
| Reader 5750 (male) | 3.74 | 3.85 | 4.07 | **4.23** |
| ARCTIC bdl (male) | 3.73 | 3.71 | 3.98 | **4.24** |
| ARCTIC slt (female) | 3.61 | 3.78 | 3.97 | **4.23** |
| Reader 5895 (female) | 3.50 | 3.37 | 3.54 | **4.11** |
| Reader 6345 (female) | 3.38 | 3.42 | 3.59 | **4.09** |

By the end of stage A, one network for 237 speakers matched the dedicated single-speaker slt model (3.97 against 3.99).
Stage B - the emotional data plus the adversarial critic with feature matching, aimed at the over-smoothing behind the
female voice's "tinny" sound - lifted every voice above 4.0 within 5,000 steps (female mean 3.70 to 4.14, male 4.02
to 4.23), past both single-speaker models (4.23 against 3.99 for slt, 4.24 against 4.21 for bdl) and into the range of
human recordings (4.1-4.3 on this predictor). Validation loss rose slightly meanwhile (3.154 to 3.185): the critic
trades spectral loss for realism.

Stage B ran 20,000 steps; its best validation checkpoint (step 19,000) scores UTMOS 4.144 and WER 2.37% on the panel
(Section 3.1's six speakers by 16 texts) and was the first distillation's teacher. The teacher rebuilt by the first
from-scratch `make train` scored 4.187 / 2.11%, and the second, with the shorter stage B of Section 11.4,
4.189 / 1.56%.

Two lessons carried forward. Validation loss is a poor proxy for perceived quality here: stage A's validation loss
flattened near step 8,000 while its training loss kept falling (3.00 to 2.84 by step 15,000, validation 3.17 to
3.15) - yet the sample voices' UTMOS rose most in exactly that stretch, from 3.52 to 3.70 (female) and 3.77 to 4.02
(male) between steps 10,000 and 15,000, as the learning rate decayed; Section 11.4 meets the same lesson again. And
because a neural judge and an adversarial critic may reward the same artifacts, these scores are not human ratings;
the shipped voices have been heard by one listener in daily use, not in a formal round.


## 8. Distillation to a small student

The teacher is 1.45 MB as a generated module (1,062 KB gzipped) and runs 18 times faster than real time in Node - too
large and too slow for phones (Section 12.3). We distill it (`picovox_train/distill.py`) and ship the smallest student
within a fixed tolerance.

**Targets.** Sequence-level distillation in parameter space: the teacher speaks each input to its durations (pauses
included) and its 32 synthesizer parameters every 5 ms, as inference does, with no audio rendered. The inputs are the
training utterances with their own speakers and styles, and every sentence of 22 Project Gutenberg books spoken twice,
each time by a random reader (8% an emotional-corpus actor, 10% a blend of two readers) in a neutral or, 30% of the
time, an emotional style at a random intensity. The first set was 294,678 sentence-speaker pairs (40,624 training
utterances and 254,054 book sentences), 397 hours of teacher speech, 18.5 GB, made in 9 minutes on an M3 Max's GPU.

**Students** are the same architecture at smaller widths and depths. They share the teacher's conditioning - its
speaker, style, and channel-equalizer tables are copied and frozen, so a voice designed as a blend of the teacher's
speakers is the same voice in a student - run with the teacher's durations, and learn L1 on the normalized parameter
frames plus duration losses against the teacher's durations. A **polish** then fine-tunes the student briefly (2,000
steps) on the real recordings with the teacher's real-audio losses: the spectral loss through the differentiable
synthesizer, and the adversarial critic, started from the teacher's, with feature matching.

**The pick.** Each model is exported, packaged, and scored on the panel; the smallest student whose mean UTMOS is
within 0.05 of the teacher's, whose WER is at most 1 point worse, and whose speaker similarity is at least 0.85 is
chosen. The first distillation (each student 20,000 steps; real-time factors are `tools/speak.js`'s at 44.1 kHz in
Node, the best of three, about +/-15%):

| Model | Parameters | Module (gzip) | UTMOS | WER | Similarity | Real time (network / total) |
| --- | --- | --- | --- | --- | --- | --- |
| Teacher (dim 128, 3 + 6 layers) | 965,803 | 1,447 KB (1,062 KB) | 4.144 | 2.37% | 1 | 18x / 8.4x |
| s96 (dim 96, 3 + 6) | 570,987 | 925 KB (666 KB) | 4.147 | 1.86% | 0.978 | 24x / 8.8x |
| **s80 + polish (dim 80, 3 + 4) - chosen** | 349,547 | 614 KB (431 KB) | 4.130 | 1.71% | 0.969 | 50x / 12.1x |
| s80 | 349,547 | 613 KB (431 KB) | 4.096 | 1.91% | 0.966 | 48x / 11.5x |
| s64 + feature matching + polish | 238,251 | 459 KB (313 KB) | 4.076 | 1.76% | 0.959 | 73x / 13.6x |
| s64 + polish | 238,251 | 459 KB (313 KB) | 4.070 | 1.86% | 0.956 | 67x / 12.9x |
| s64 (dim 64, 3 + 4) | 238,251 | 457 KB (312 KB) | 4.045 | 2.17% | 0.949 | 73x / 13.0x |
| s64, trained from scratch (not distilled) | 238,251 | 459 KB (313 KB) | 3.973 | 2.37% | 0.884 | - |
| s48 (dim 48, 2 + 4) | 127,035 | 302 KB (196 KB) | 3.935 | 2.32% | 0.924 | 147x / 17.6x |
| s32 (dim 32, 2 + 3) | 64,683 | 209 KB (125 KB) | 3.593 | 2.72% | 0.831 | 220x / 16.8x |

The chosen student has 36% of the teacher's parameters and 41% of its gzipped bytes. Distillation is worth a size: the
s64 architecture trained from scratch with the teacher's own two-stage recipe scores well below the distilled s64 on
all three measures, and below s48. The polish adds 0.025-0.034 UTMOS, most of it to the two ARCTIC voices (bdl and
slt), which pure distillation loses most; intermediate-feature matching (weight 0.05) adds about 0.02, and the two
barely stack. In an architecture experiment, quantization-aware training at 4 bits (groups of 64) recovered about 70%
of the UTMOS that 4-bit weights lose, at a 45% smaller module; the shipped voice weights stay at 8 bits per row (the
QAT and the packed 4-7-bit export were removed after 1.6.4 - see git history).

The student's training was later changed - Muon on its hidden matrices with a warmup-stable-decay schedule, 12,000
steps instead of 20,000 of AdamW and a cosine (Section 11.4) - and that change, not a new size, is most of the
difference between picovox 1.0.0's voice and 1.0.1's (Section 12.5).

**A decoder rung.** On a phone without a JIT (Section 12.4), the decoder - per frame, unlike the encoder's per token -
was over half the voice network's time, so the ladder gained rungs that shrink only it, keeping s80's encoder (each on
one teacher, polished, through the panel):

| Student (s80's encoder, dim 80, 3 layers) | Parameters | Module (gzip) | UTMOS | WER | Similarity |
| --- | --- | --- | --- | --- | --- |
| s80 - decoder 80 wide, 4 layers (two seeds) | 349,547 | 432 KB | 4.144, 4.165 | 1.46%, 1.26% | 0.977, 0.973 |
| **d64 - decoder 64 wide, 4 layers (three runs) - chosen** | 305,035 | 385 KB | 4.147, 4.126, 4.135 | 1.06%, 1.41%, 1.26% | 0.972, 0.968, 0.972 |
| L3 - decoder 80 wide, 3 layers | 317,947 | 397 KB | 4.136 | 1.56% | 0.974 |
| d64-L3 - decoder 64 wide, 3 layers | 283,851 | 361 KB | 4.095 | 1.76% | 0.964 |

d64 averages 0.02 UTMOS below s80 - about the seed spread - with a lower word error rate, and its voice network runs
1.24 times faster on an iPhone without a JIT; it ships in picovox 1.2.0. (Its third run is the recipe's own student, retrained to
check the recipe: the same losses through step 1,000 and within 0.02% at the end, but not bitwise the same weights - the
voice's training on the GPU is not bit-reproducible, which the model's export and packaging, from a checkpoint, are.)

**Distillation removed (November 2026).** On the human corpora distillation was worth a size (s64 from scratch,
above). On the training speech of Section 13 it no longer was: the d64 architecture trained directly by the teacher's
two stages scored UTMOS 4.287 and 4.303 with WER 1.21% and 1.38% for two seeds, against the distilled d64's 4.313 and
1.31% from the same run's teacher - within the gate, and in two blind A/B rounds against the distilled voice, every
trial was heard as the same. A likely reason is the data: the TTS corpus's voices are consistent and cleanly aligned,
with little of the human recordings' variation for a teacher's targets to smooth. The distillation's three GPU stages
(about 15 minutes of each run), `distill.py`, and the student's Muon optimizer were removed; make train trains the
d64 model directly, and the gate's speaker similarity is now to the shipped model's voices (Section 10.2).
The critic, though, still earns its stage: the same d64 model trained by stage A alone, its 15,000-step schedule
decayed to the end, scored UTMOS 4.068 with WER 1.38% and similarity 0.861 - against the two stages' 4.284, 1.23%, and
0.947 from the same data - though by ear stage A and stage B were the same in six of seven A/B trials (the seventh
chose stage B). Stage A's length, though, was more than B needs: stopped at 10,000 steps instead of 15,000, the two
stages scored UTMOS 4.270 and 4.291 with WER 1.31% and 1.41% for two seeds, against the same seeds' 4.284 and 4.303
with 1.23% and 1.38% - about 0.013 lower, under the seeds' spread - and against the shipped voice the A/B was 13
Same of 15 (two chose the shipped voice), so stage A stopped at 10,000, about 8 minutes off each run. That was
undone a week later: the two cuts - the distillation and the shorter stage A - each within the seeds' spread, added up.
Four voices of the simplified recipe averaged UTMOS 4.278 against the shipped voice's 4.308 (the export's width no
factor - Section 13.8), and the next blind A/B was 4 to 0 for the shipped voice (11 Same); stage A stops at 15,000
again.


## 9. Grapheme-to-phoneme conversion without a dictionary

### 9.1 Dictionary misses

The first front end looked each word up in the CMU Pronouncing Dictionary (about 135,000 words). Misses are not rare in
books, and they are the words that matter most - character names that repeat hundreds of times:

| Book | Words missing from the dictionary | Most frequent misses |
| --- | --- | --- |
| *Moby-Dick* | 3.1% | Stubb, Queequeg, Pequod, harpooneer, Bildad |
| *Frankenstein* | 1.3% | Clerval, endeavoured, Safie, labours, Ingolstadt |
| *Pride and Prejudice* | 1.2% | Longbourn, Netherfield, Meryton, Pemberley, Rosings |
| *The Great Gatsby* | 1.1% | Wolfshiem, Klipspringer, Eckleburg |

The letter-based fallback mispronounced them badly (Queequeg became `K AH1 EH1 K AH1 EH1 G`). Across 22 books (2.36
million words), 1.86% of word tokens miss the dictionary (11,956 distinct words); British-to-American spelling rules
alone resolve 3.4% of those. A pilot letters-to-phonemes network (an encoder-decoder of 178K parameters; 37.6% word
and 10.4% phoneme error on held-out dictionary words, which are mostly hard names) already changed how the books
sounded. We spoke six sentences built from frequent misses with the neural male voice, with the old fallback and with
the pilot's pronunciations, and transcribed them with Whisper:

| Sentence | Old fallback, as Whisper heard it | Pilot network, as Whisper heard it |
| --- | --- | --- |
| *Pride and Prejudice* | "walked from lung bar into net hair failed ... saw Pemberle" | "walked from Longburn to Netherfield ... saw Pemberley" |
| *Moby-Dick* | "Clack-clack and stubs sailed on the peck-odd with TAS-TAGAW and DAGAW" | "Pekwigan stubs sailed on the Peekwad with Tashtego and Daggu" |
| *Moby-Dick* | "Captain Bill Dad ... the hair punters obeyed them" | "Captain Builded ... the Harpoon ears obeyed them" |

UTMOS rose from 3.96 to 4.05 (mean of the six).

### 9.2 Against the classical approach

A Phonetisaurus joint-sequence WFST (a Kneser-Ney 7-gram over aligned letter-phoneme pairs, trained on the same split)
was more accurate than any of our first neural models - 34.4% test word error and 9.0% phoneme error, where order 7 is
the plateau - but it is 9.1 MB in a compact 8-bit form (6.2 MB gzipped). Size decides it for the browser:

| Model | Size | Test word error |
| --- | --- | --- |
| Neural pilot (178K parameters, 8 bits) | 164 KB | 38.0% |
| Neural encoder-decoder (657K parameters) | about 650 KB | 36.1% |
| WFST, pruned | 209 KB (gzipped) | 56.3% |
| WFST, pruned | 1.6 MB (gzipped) | 39.2% |
| WFST, full order 7 | 6.2 MB (gzipped) | 34.4% |
| **Distilled student (219K parameters, 5 bits)** | **197 KB (149 KB gzipped)** | **33.9%** |

At equal size the network won by about 18 points. The two families also err differently - they agree on 58.5% of test
words (right 85.8% of the time there), and an oracle choosing the better of the two would reach 23.6% - so we combined
the WFST, a free and deterministic teacher, with five neural models into one teacher (27.96% test word error, too large
to ship) and distilled a small student from it. The student (219,383 parameters, 5-bit weights in groups of 64, beam
2) reached 33.9% at 197 KB - 2.2% of the WFST's size.

### 9.3 One network for every word

Held-out word error measures the wrong thing for books. Most of what a listener hears is the frequent words, which the
dictionary has; the dictionary itself is 3.6 MB (915 KB gzipped) - more than the rest of the system. So we asked one
network to pronounce *every* word: trained on every dictionary word, weighted toward the words books use, it must
reproduce the dictionary on the frequent words and generalize on the rest.

Used alone, the best network at that point (a CTC model of 453,511 parameters, trained for held-out accuracy) pronounced
29.9% of book tokens differently from the dictionary. The network that replaced the dictionary is an autoregressive
encoder-decoder (embedding 32, a bidirectional GRU of 96 over the letters, a GRU decoder of 192 with attention; 369,767
parameters). It trains on every dictionary word but the 2,000-word monitoring set, sampled half uniformly and half by
the square root of the word's count in 128 Project Gutenberg books, plus - 30% of the samples - 100,812 words the
dictionary lacks, labeled by the combined teacher of Section 9.2 or by the spelling and `-s` rules where they apply. A
base stage (20,000 steps of 512 at learning rate 3e-3) is polished twice with more of the samples on the most frequent
words (5,000 steps over the top 20,000 words, then 5,000 over the top 12,000), and exported at 6 bits per weight. It
mispronounces 0.05% of book tokens (2.4% of the distinct book words), in 275 KB gzipped; a twin trained without the test
split scores 35.2% held-out word error - about the generalization of the held-out models, with the dictionary's coverage
of the frequent words. Training on one CPU core is deterministic, so the recipe reproduces the shipped weights bit for
bit. The player has shipped without the dictionary since this network; since picovox 1.0.0 the library has none even
under Node.

### 9.4 What readers say

*Through version 1.6, from the human readers. Since 2.0 the readings are measured in the training speech (Section
13.3).*

The dictionary's first pronunciation is not always the usual reading: its first "lead" is the metal, its first "lives"
the verb. For each word with several dictionary pronunciations, we counted which one the LibriTTS-R readers used, by
the forced alignments, and relabeled the word where the readers' majority is statistically clear (the Wilson 95% lower
bound above one half, from three or more speakers), the difference is lexical (not vowel reduction or stress alone,
not a function word), and the vowel's formants (or the fricative's voicing) agree where measured. A last training stage
(3,000 steps) teaches the 56 relabeled words (`train/data/g2p-relabel.json` - lead L IY1 D, lives L AY1 V Z, live,
wind, wound, tears, record, content, subject, address, ...); all 56 come out right, at no cost to the held-out error.

### 9.5 Heteronyms by context

*The aligned examples below were the human readers' through version 1.6; since 2.0 they are the training speech's,
held out by book (Section 13.3).*

Some words have readings their neighbors decide - "I read it yesterday" and "I will read it", "their lives" and "she
lives", "a lead pipe", the noun/verb stress pairs. The G2P module holds two small additions for them, and no word list
or rule at runtime: the G2P takes a reading index (a learned vector added to its decoder's first state; reading 0 is
the default) and has an ambiguity head (a 16-unit layer on the encoder's final states that says whether the word's
reading depends on its context). For a word the head flags, a context network chooses the reading: a character GRU
over the three words and phrase-end marks on each side, a bidirectional GRU, and a layer gated by the word's own
vector - 47,779 parameters at 6 bits. Ambiguous words are 0.52% of the tokens of *Pride and Prejudice*, at 0.24 ms each
in Node.

The labels cover 46 ambiguous words (27,461 examples before the seeds of Section 9.9, built from pinned texts - Section
10.3) from three sources: the readers' readings by the forced alignments; part-of-speech tags over 132 Project Gutenberg
books (spaCy, at training time only), used for a word only where the tag-to-reading mapping agrees with the aligned
audio on at least 95% of at least 10 tokens (29 words); and 450 hand-written seed sentences and reviewed collocations
for the readings neither can separate (lead the metal, bass, bow, row, does the deer). The aligner cannot judge
word-final voicing - where it disagreed with the tags on use, close, and excuse, hand checks found the aligner wrong in
most cases - so S/Z-only readings are left to the front end and to the regression set.

| Regression set | No context network | With it |
| --- | --- | --- |
| Default readings | 48/52 | 48/52 |
| Context readings | 4/50 | 44/50 |
| Missing readings | 0/3 | 3/3 |

The regression set is hand-written, so the context network is also gated on held-out speech: in a 10-fold
cross-validation by speaker, it chooses the aligned reading of held-out readers' "read" and "lives" (the reviewed
words, less the S/Z-only pairs) 89.3% of the time against the majority reading's 59.1%; the G2P chain requires 20
points over the majority.

### 9.6 Auditing the dictionary: "Hobbes"

*The audit ran on the human readers' speech; its fixes stand as committed. Since 2.0 its audio step uses the training
speech (Section 13.3).*

A listener reported that the audiobook player read "Hobbes" as "hobbies". The network was not wrong about its training
data: the dictionary's first entry is HOBBES HH AA1 B IY0 Z - "hobbies" - while its second variant, HOBBS, and every
other -bes word after a consonant (COOMBES, ERBES, FORBES, ZIRBES) end B Z. The network had learned the label
faithfully, and generalized from it: it read "mobbes", a word it had never seen, as M AA1 B IY2 Z. A network that
reproduces the dictionary reproduces its errors, so we audited the dictionary, once (its fixes are committed data):

1. **Screening by cross-validated disagreement.** Two partitions of the dictionary into five folds (a word's
   possessives in its fold) train ten screening models (the shipped recipe's network and sampling, 6,000 steps each),
   so every word is held out by two of them (held-out accuracy 62%, any listed pronunciation, stress included). A word
   is a suspect when both its models' phones differ from its label (not by stress alone) by a log-probability margin of
   3, or both prefer another of its listed variants by that margin: 12,750 of 124,101 words, 3,070 of them in the
   books - mostly legitimate irregulars (of, colonel) and foreign names.
2. **Adjudication by readers' speech.** Where three or more LibriTTS-R readers spoke a suspect, a CTC phoneme
   recognizer scores the label and each lexically different alternative (the models' predictions and the dictionary's
   variants) on up to 12 of the word's aligned tokens, with their neighbors. A token votes for a candidate at least 2
   (log) more likely than the rest; a confirmed error needs the votes' Wilson 95% lower bound above one half, from three
   or more speakers.
3. **Controls.** 140 words where both models agree with the label, scored against a model's second guess, measure the
   method: no false confirmations, and 1.5% of the tokens' votes (14 of 912) for the wrong candidate. (A first
   setting of the adjudication confirmed one control falsely; the final setting confirmed none.)

The audio confirmed 143 labels and 13 errors; 12,463 suspects had no audio evidence. With HOBBES - on the dictionary's
own evidence, as it is not in the corpus - the audit made 14 fixes (`train/data/g2p-fixes.json`, each with its evidence):

| Word | Dictionary | Fixed | Evidence (votes for the fix, speakers) |
| --- | --- | --- | --- |
| hobbes | HH AA1 B IY0 Z | HH AA1 B Z | the dictionary's variant, HOBBS, the -bes words; both fold models |
| picturesque | P IH1 K CH ER0 AH0 S K | P IH2 K CH ER0 EH1 S K | 14 of 15 tokens, 10 speakers |
| reverend | R EH1 V ER0 AH0 N D | R EH1 V R AH0 N D | 13 of 13 tokens, 8 speakers |
| sancho | S AA1 N K OW0 | S AE1 N CH OW0 | 15 of 16 tokens, 4 speakers |
| danglars | D AH0 NG L AA1 R Z | D AE1 NG G L ER0 Z | 7 of 12 tokens, 4 speakers |
| leant | L IY1 AH0 N T | L EH1 N T | a third candidate (below) |
| actual, grandeur, inexplicable, mortification, rattler, serenely, superfluous, unreasonable | | | 4-6 votes each, 3-6 speakers |

"Leant" shows the method's care: the audio rejected the label, but neither the models' candidate (L IY1 N T) nor the
label was what the readers said - the recognizer's own phones were l ɛ n t - so a third candidate, scored the same way,
won. The fixes are applied to the labels in every training stage, and the words derived from a fixed word follow it
(HOBBES'S HH AA1 B Z IH0 Z). A names regression set (73 names with verified pronunciations, HOBBES first) guards them;
its minimum started at the shipped network's 63/73, so it can only go up.

### 9.7 The listener in the loop

Most suspects had no audio. From them we rendered a shortlist of 58 - frequent book words and names from the player's
catalog - with the voice, each pronounced the dictionary's way and the models' way, for the listener. Five more fixes
came of it: welsh (W EH1 L SH, not "welch"), basil (B EY1 S AH0 L), auguste (AH0 G AH1 S T), and two the listener
pronounced neither way - gough (G OW1, rhyming with "go") and monday (M AH1 N D EY2). The shortlist's most frequent
entry was not a word: "Nov." (2,697 tokens in the books) - so the front end now spells out the month and day
abbreviations with their period (Jan. to Dec.; Mon., Tue., Thu., Fri. - not Mar., Sat., Sun., or Wed., which are also
words). The rest of the 58 kept the dictionary's pronunciation.

### 9.8 The retrained G2P

The 19 fixes were applied and the whole G2P chain retrained from the pinned texts (29 minutes); measured against the
corrected labels:

| Measure | Before the fixes | After |
| --- | --- | --- |
| Book-token error | 0.081% | 0.062% |
| Top-10K words wrong | 21 | 9 |
| Names | 63/73 | 67/73 |
| Context readings | 44/50 | 45/50 |
| Default readings | 48/52 | 48/52 |
| Distinct book words wrong | 622 | 636 |
| Monitoring WER (held out) | 42.15% | 42.80% |
| Cross-validated gate ("read", "lives") | 89.3% | 88.8% (majority 59.1%) |

The book and frequent-word errors fell and the names rose, at a small held-out cost - about the spread between training
seeds, but outside `make train`'s reproduction tolerance (0.5 points of monitoring WER), so the author adopted the
retrained module over the check; the names minimum rose to 0.91.

### 9.9 "The lead story" and a steadier context network

The listener heard "They read the lead story" with the metal. The fix was in the labels: 20 hand-labeled seeds of
lead's leading sense before a noun (lead story, role, singer, actor, article, ...) and 4 more of the metal
(lead pencil, paint, poisoning, crystal), with four regression cases. Retrained (5 minutes), the module reads
lead story, role, singer, and article as L IY1 D while the metal stays L EH1 D; the default readings went from 48/52 to
50/52 and the context readings from 47/54 to 48/54, with the book measures unchanged. But two other cases flipped (fresh
produce, the sow), and more seeds for those destabilized the network: a retrain with 19 more seeds fell to 45/52 on the
default readings, below the gate. The small context network is unstable - its readings can move when unrelated labels
change; picovox 1.0.1 carries the lead fix without the produce and sow seeds.

The instability was the training's seed, not the data. Trained with five seeds on the same labels (with the produce and
sow seeds), the network's choices differed, a pair of seeds, on 11.0% of the ambiguous words' 805 windows in the two
held-out books and on 12.8 of the regression set's cases; the default readings ranged from 47 to 51 of 52. The seeds
worked - "fresh produce" and "the sow" were right in all five - but each run drew its own borderline cases. Label
smoothing, dropping context words at random, a moving average of the weights, stronger regularization, and distillation
from an ensemble on the training examples alone each moved the churn little (screened on 6,650 windows of the
training books: 12.7-14.9% a pair, against 13.9%) - on its own examples the ensemble agrees with the labels, so its
soft targets add nothing there.

What steadied it was distillation on unlabeled text. Four teacher networks, each its own seed, are trained first; the
shipped network - the same 47,779 parameters, the only one exported - is trained toward their mean probabilities (80%
of the loss; the rest, the labels' cross entropy) on its examples and on 27,997 unlabeled transfer windows (the
ambiguous words' other windows in the training books, up to 3,000 a word), half a batch of them in each batch, with
context words dropped at random (15%). Five seeds each:

| Context network (five seeds) | Churn, held-out books | Churn, regression cases | Default (of 52) | Context (of 54) | Held-out examples (of 805) |
| --- | --- | --- | --- | --- | --- |
| Trained alone | 11.0% | 12.8 | 48.6 | 45.4 | 764.2 |
| Distilled (four teachers) | 5.0% | 3.8 | 50.2 | 48.8 | 773.6 |
| A full batch of transfer windows | 4.8% | 3.0 | 51.0 | 48.8 | 769.6 |
| Eight teachers | 4.9% | 4.2 | 50.2 | 48.2 | 772.4 |

(Means over the seeds; churn is per pair of seeds.) The variants were no steadier, and eight teachers cost twice the
training, so the recipe keeps four and half a batch. The steadier network also made the labels' gaps readable: two
cases it got wrong in four of five seeds - "Please read the letter aloud" and "They followed his lead" - and "The bow of
the ship", wrong in the build's seed, were cases 1.0.1 had right by its seed's luck. Seeds for them (22 sentences:
read's imperative, lead's following sense, a ship's bow) put all three right in all five seeds, with the default
readings 51.4 and the context readings 50.2 on average and a churn of 5.6% and 3.2 cases.

Retrained with `make train-g2p` (the G2P network and its reading stage unchanged), the module is picovox 1.0.2's:

| Measure | picovox 1.0.1 | picovox 1.0.2 |
| --- | --- | --- |
| Default readings | 50/52 | 52/52 |
| Context readings | 48/54 | 50/54 |
| Missing readings, names | 3/3, 67/73 | 3/3, 67/73 |
| Cross-validated gate ("read", "lives") | 89.3% | 90.7% |
| Held-out examples | 763/805 | 769/805 |
| Book-token error, top-10K wrong | 0.062%, 9 | 0.062%, 9 |
| Module | 419,535 bytes | 419,575 bytes (8 more gzipped) |

Four cases changed, all to right - fresh produce, the sow, "the muscles contract", "a bass in the lake" - and none
broke. (The gate's 89.3% for 1.0.1 is from fresh folds: the cross-validation had kept earlier folds' results whatever
their inputs, and now keeps a fold only when its labels and settings are the same.) The cost is training time: the
teachers, each fold's too, make the context stage 25 minutes instead of 6 - still beside the 30-minute G2P network.

### 9.10 A listener's book: Don Quixote

A listener started Don Quixote (John Ormsby's translation, 457,619 words) and heard it mispronounced. Every word of the
book through the package's front end and its G2P showed three kinds of fault:

- **The front end.** Its words were letters a to z, so an accented letter split a word: "señor" (511 times) was "se" and
  "or", "Doña" was "do" and "a", "Amadís" was "amad" and "s". The front end now reads an accented Latin letter as its
  base letter (á as a, ñ as n) and the ligatures as English says them (Cæsar, Œdipus), a letter for a letter, so the
  training port's offsets are unchanged; texts without such letters sound bit for bit the same. The same pass found a
  crash: "constructor" - a word, but also a property every JavaScript object inherits - matched the abbreviations
  table's lookup, so any text containing it made `synthesize` throw; the lookups now check the table's own keys.
- **A dictionary word never learned.** "Quixote" (2,188 times, and "Quixote's" 147) was "kwik-SOTE", though the
  dictionary has K IY0 HH OW1 T IY0: the irregular spelling, against "quixotic" and the rules of English spelling, had
  only the 23 occurrences of the 128 books to weigh it. Majordomo, Luis, caballero, Galatea, and Malaga were the same.
- **Words the dictionary lacks.** Rocinante (188 times) was "RAH-sə-nənt", Cide Hamete "side HAM-et", Luscinda
  "loo-SCHIN-da"; "goatherd" was "goath-erd" and "shouldst" "showldst".

The fixes are data, as the dictionary's were (Section 9.6). A new file, `train/data/g2p-books.json`, holds the words of
the books listeners hear: each book's word counts (the front end's words that train - the dictionary's, the labels', and
their possessives), which join the frequency weights, and labels for its words the dictionary lacks or has wrong -
61 for Don Quixote, its names as American readers say anglicized Spanish (CMUdict's own convention: QUIXOTE, SENOR) and
its archaic words' standard pronunciations. A label trains as a dictionary word, weighted by its count (an unknown
word's teacher label is sampled with a hundred thousand others, too rarely to be learned), and a possessive the
dictionary lacks takes its stem's target. The monitoring set is drawn as before and loses only the book's seven
words. The first retrain learned the book's names and pulled six unlabeled words toward Spanish ("wineskins" as
"WIN-is-kins", Barcelona with a CH); labels for four of them (two are dictionary words) and the retrain put all six
right.

The same retrain carried the context network's open cases. "Tears" the verb (He tears the page) had 10 seed sentences
beside 2,899 nouns in the books' tags - below the 2% an alternate reading needs to make a word ambiguous - so the
network never saw the word; 18 more seeds made it one. "Increase" and "progress" have no tag labels (the audio doesn't
validate the noun/verb stress mapping), and their verb seeds were infinitives ("began to increase"); 18 seeds of the
finite verb ("Our troubles increase daily") and 8 of the noun fixed both. A minute amount went to the collocations.
These seeds cost "a bass in the lake" and "Polish the silver", the network's borderline cases moving with its labels
(Section 9.9); 12 seeds for them and a collocation (caught a bass) put both right and moved "He spoke Polish at home" to
the verb. Against the books' part-of-speech tags, on 15 ambiguous words with a clear tag mapping (30,180 tokens), the
module reads 96.97% of the tokens the tag's way (picovox 1.3.0: 96.82%) - "tears" 2,495 of 2,497 (2,464), "increase"
406 of 462 (391) - and "read" and "lives" (4,407 tokens) the same.

| Measure | picovox 1.3.0 | picovox 1.3.1 |
| --- | --- | --- |
| Default readings | 52/52 | 52/52 |
| Context readings | 50/54 | 52/54 |
| Missing readings, names | 3/3, 71/86 | 3/3, 80/86 |
| Cross-validated gate ("read", "lives") | 90.7% | 88.8% |
| Book-token error, distinct words, top-10K wrong | 0.062%, 636, 9 | 0.058%, 600, 10 |
| Don Quixote's labeled words (tokens) | 3 of 61 (43 of 1,780) | 48 of 61 (1,592 of 1,780) |
| Module | 419,575 bytes | 419,475 bytes |

(The names include 13 of Don Quixote's, which 1.3.0 had 3 of right; the gate's drop, 4 of its 215 aligned tokens, is
within its fold-to-fold spread, and the books' tags read "read" and "lives" the same.) The thirteen labels not learned
are rare names - Maritornes, Clemencín, Benengeli, at most 31 times each - a small network's limit. Of the book's
457,642 spoken tokens 7,412 changed: Quixote, Rocinante, and the other labels, the dictionary words now as the
dictionary has them, and the stress of a few unlabeled names.


### 9.11 A listener's reports: gravest, mindset, paprika

A listener heard three words wrong. "Gravest" (G R AE1 V AH0 S T - "gravvest") was the dictionary's error, learned: its
stem and the stem's other forms have EY1 (GRAVE, GRAVER, GRAVELY, GRAVESTONE), as BRAVEST does, so
`train/data/g2p-fixes.json` corrects it on the dictionary's own evidence (LibriTTS-R has three of its tokens, too few for
the audit's bound). "Mindset" (M IH1 N D S EH2 T) and "paprika" (P AE2 P R IH0 K AA1 AH0) were the network's own errors
on words the dictionary has right - words the frequency weights barely reach: a dictionary word with no count in the
128 books is wrong 18.9% of the time (14,074 of 74,332), one counted 6 to 20 times 4.7%, and one counted over 100 times
almost never. "Mindset" has no count, "paprika" 6.

Retrained with the fix (`make train-g2p`), the module reads all three as the dictionary does - mindset M AY1 N D S EH2
T, gravest G R EY1 V AH0 S T, paprika the dictionary's second, P AH0 P R IY1 K AH0 - but mindset and paprika came right
by the retraining's churn, not by a weight of their own: the one changed label moved 740 of the 30,000 most frequent
words' pronunciations (326 to their targets, 314 from them, mostly a reduced vowel or a secondary stress). The gate
measures, against the committed module:

| Measure | picovox 1.6.3 | Retrained |
| --- | --- | --- |
| Book-token error, distinct words, top-10K wrong | 0.058%, 601, 10 | 0.059%, 604, 9 |
| Monitoring WER (held out) | 41.75% | 42.25% |
| Default, context readings; missing, names | 52/52, 52/54; 3/3, 80/86 | 52/52, 51/54; 3/3, 80/86 |

The monitoring WER, ten more of its 2,000 held-out words, is at the reproduction tolerance (0.5 points) - the spread
between training runs (Section 9.8) - so the check failed by a hair, and the module was adopted over it.

The weights' gap is modern words, and the player reads Wikipedia. On a year of Wikipedia's featured articles and four
weeks of its most-read (776 articles, 2.9 million dictionary-word tokens), the shipped module's token error is 1.10%
(the retrained module's 1.05%) - against 0.058% on the books - wrong on putin (P Y UW1 T IH0 N), muslim, psychiatrist,
debuted, and podcast. Counting Wikipedia's words into the weights as a listeners' "book" fixes most of them - the G2P
network's stages alone, 0.94% without them, 0.60% with two weeks' articles, 0.36% with the year's (measured on the
year's) - and paprika exactly (P AE0 P R IY1 K AH0), but costs the books: their book-token error rose from 0.043-0.046%
to 0.056% and 0.066%, past the gate's tolerance (0.01 points). Taking that trade - and measuring the gate on Wikipedia's
text too - is left open.

### 9.12 Initials and words in capitals

A listener heard "Dr. X. Smith" stop after the X, and "AI" and "TOC" read as words ("aye", "tock"). The first was the
front end's: the sentence splitter keeps an initial's period inside its sentence, but the phrasing gave it a period's
phrase end (and read "A." as the article). An initial - a capital letter with its period - is now its letter's name
without a phrase end ("Dr. A. B. Jones"), as a dotted abbreviation's letters are ("the U.S.", "a Ph.D."; "i.e." and
"e.g." are "that is" and "for example"), and the splitter ends a sentence at one only before a word that starts a
sentence ("in the U.S. The law", not "the U.S. Army") or after the pronoun ("said I."); 221 of three books' 23,568
sentences read differently.

A Wikipedia article through the front end showed what else it dropped or mangled: a unit after a number ("5 km" was
"five K-E-K-M" - now "five kilometers"; "93,000 sq mi", "90 km/h", "240,000 km2", "−5 °C" as their words, the plural
but after 1) and the symbols &, +, =, ×, ±, ≈, and a minus sign before a number.

The second is the G2P's question. The front end lowercased every word, and the network spells the acronyms the
dictionary spells (FBI, HTML) but reads the ones that look like words. A rule - spell a short word in capitals - can't
tell TOC from NOT, and books shout: whether a letter string is a word is what the network knows. A case input alone
teaches nothing, though: the dictionary has no case, so every word's target is the same with the input as without it.
The labels that depend on case are of the strings, not their phones - spelled, or read - so the addition is a head,
as the ambiguity head (Section 9.5): a 96-unit layer and a logit on the encoder's final states, asked only of a word
in capitals, a spelled word then read as its letters' names (each the network's own pronunciation; a word with an -s -
"CEOs", "IBM's" - is asked of its capitals, and its last letter takes the -s).

Its labels (`picovox_train/spelled.py`) come from the G2P's data. Every string of two or three letters is labeled
(18,252 - the head learns the table): read when it is a common word in the 128 books (20 occurrences for two letters,
one for three) unless the dictionary's first pronunciation is its letters' names, and otherwise spelled - a rare
dictionary word of three letters in capitals is far more often an acronym. A longer known word (208,562) is spelled
when the dictionary's first pronunciation spells it, or another does and the books never use it (57 words), and
otherwise read; 6,000 synthetic strings of four or five consonants are spelled. The dictionary's variants are the
labels that turn on case: "ai" is AY1, then EY1 AY1.

Before the training code, the labels were tried on the shipped module's encoder states (234,600 strings, a head
alone): 48 units learned the short table but one string and read 99.8% of held-out longer words. In the reading stage
itself (3,000 steps, the encoder frozen), 48 units at the stage's batch found 682 of 209,633 words spelled - "chef",
"null", "info" among them - 96 units 362, three times the batch 502, and both 222 (0.1%: "issy", "baas", "aeon"),
with none of the 23,181 spelled strings read and 6 of 1,869 monitoring-set words spelled (0.3%). That head is 18,625
parameters, 16 KB of the module gzipped (4%).

The head trains beside the stage - its own batches from its own generator, its gradient clipped alone - and with the
encoder frozen its loss reaches nothing else: retrained with and without it from the same training speech, the two
modules' 26 shared tensors are identical, so every pronunciation measure is (book-token error 0.049%, top-10K wrong
3, monitoring WER 40.69%). The capitals regression set (`train/data/capitals-test.json`: 42 acronyms in sentences, 42
shouted words, headings, and acronyms said as words) scores 39 of 42 and 42 of 42, the module without the head 27 and
42. The misses are NCAA, UCLA, and HDMI: acronyms that look like words and are in no dictionary.

A common word that is also an acronym ("US", "AD") was read. Where it stands decides it: in 999 Wikipedia articles
(Section 9.13), 36,847 words in capitals stand alone among lowercase words and 1,839 beside another word in capitals -
the acronyms; in the books 39,499 and 60,626 - headings, speakers' names, shouts. So the head has two logits, and the front end asks
by the word's place: alone, or beside a word in capitals that is read ("LEAVE US ALONE"; beside a spelled one - "the
US FDA" - it is alone). The labels differ for four words (`train/data/g2p-capitals.json`): US, AD, UN, and CO, each a
common word in capitals alone in a twentieth of the articles or more (US in 40%) at 20 times its rate in the books or
more, are spelled alone. WHO (67 articles; the books' headings shout it), SO, OH, and SI (a subject's symbols, in few
articles) are left read. Wiktionary adds what no dictionary of ours has: its 96 words in capitals pronounced as their
letters (UCLA among them) are labeled spelled, but a common word of two or three letters (PIE, PAD).

### 9.13 Contemporary text: Wikipedia

The player reads Wikipedia, and the measures were the books'. Wikipedia's 999 vital articles (level 3 - its own list of
the subjects an encyclopedia must have; 7.8 million words, fetched once as the player reads an article) were split by
their titles: 784 for the frequency weights and 215 held out (1.7 million words). On the held-out articles' dictionary
words the shipped network's token error is 1.47% - thirty times the books' 0.049% - and "percent" alone, the front
end's word for "%" that the books write "per cent", is a sixth of it (P ER1 S IH0 N T). The error follows the word's
count in the 128 books almost exactly (on a first sample): a dictionary word in none of them is wrong 19.1% of the
time, one counted 1 to 5 times 13.4%, 6 to 20 times 4.5%, 21 to 100 times 0.67%, and over 100 times never - words of
20 or fewer are 1.27 of 1.37 points. Out-of-dictionary words are 3.2% of the tokens; words in capitals 0.7%; units and
symbols the front end dropped or spelled, 0.4% (Section 9.12).

So the weights, not the pronunciations, were the books': the articles' counts join them as a listeners' book
(`train/data/g2p-books.json`, Section 9.10) with a weight - 2.7, the books' 16 million tokens over the articles' 5.9
million, so the two kinds of text weigh the same - and the held-out articles' counts are an evaluation text, a measure
of the G2P beside the books' (the gate holds it within 0.05 points of the committed module's). Section 9.11 found that
Wikipedia's counts cost the books at this size; they do, a little, and a larger network pays for both (float networks,
the weights from a first 434 articles; the error on the 215 held out):

| Network (hidden units, parameters) | Weights | Book-token error | Wikipedia token error |
| --- | --- | --- | --- |
| 96, 370K - the shipped recipe | the books | 0.046% | 1.456% |
| 128, 631K | the books | 0.017% | 0.768% |
| 96, 370K | with Wikipedia | 0.076% | 0.331% |
| **128, 631K** | **with Wikipedia** | **0.025%** | **0.144%** |
| 160, 962K | with Wikipedia | 0.008% | 0.077% |
| 192, 1.36M | with Wikipedia | 0.006% | 0.051% |

At 128 units the network is better than the shipped one on both texts - a tenth of its Wikipedia error, half its book
error - and 160 buys 0.07 points more for half again the parameters (192, 0.03 more for twice 128's - and the
monitoring set's held-out words no better: 41.2%, 40.5%, 40.1%, and 41.6% from 96 to 192 units; the larger networks
learn more of the dictionary, not more of English); the recipe takes 128.

Retrained by `make train-g2p` with all 784 articles' counts (and the listeners' reported words of Section 9.11 weighed
as frequent words - "paprika" had drifted to a third pronunciation), the module against picovox 2.0.3's:

| Measure | picovox 2.0.3 | Retrained (128 units, Wikipedia's weights) |
| --- | --- | --- |
| Wikipedia token error (215 held-out articles) | 1.47% | 0.124% |
| Book-token error, distinct words, top-10K wrong | 0.049%, 531, 3 | 0.024%, 225, 4 |
| Monitoring WER (held out) | 41.1% | 40.8% |
| Default, context readings; probes; names | 52/52, 54/54; 29/38; 80/86 | 52/52, 50/54; 33/38; 81/86 |
| Acronyms spelled, shouted words read (Section 9.12) | 27/42, 42/42 | 42/42, 42/42 |
| Module | 476,798 bytes (360 KB gzipped) | 786,615 bytes (595 KB gzipped) |

"Percent" is right (P ER0 S EH1 N T), and UNICEF and Karachi. The costs are the size and the time: a word not yet
pronounced takes 3.3 ms in Node (1.9 ms), and without a JIT a 23-word sentence's words 1.3 s (0.74 s; Section 12.4's
kernels since halve both) - once a word,
but the first sentences of a text are all new words. The context set's 50 of 54 is its spread, not this network's:
on one recipe in two days, its labels a few examples apart, it drew 52, 51, 54, 51, and 50 - a committed 54 less the
check's drop of 2 failed half of them - so the check now holds the context set to its minimum alone, as the probes
(Section 13.3).

Wiktionary's pronunciations were measured as labels for the words no dictionary has, in place of the teacher ensemble's.
On the 29,520 words both have, the dictionary and Wiktionary agree, stress aside, on 84%; the G2P on 81% of them, but
on 49% of 35,479 words outside the dictionary - and the teacher on 58% of those it labels, as the G2P does there: the
network has learned its teacher. But Wiktionary has only a fifth of the articles' out-of-dictionary tokens (the rest
are names, plurals, and British spellings), and a translator of its transcriptions to the dictionary's conventions (the
G2P's network reading a word's letters and its Wiktionary phones) agrees with the dictionary on 74% of unseen words,
reduced vowels and secondary stress aside, against the G2P's 64% - a modest gain.

Two other teachers for those words were tried, and failed. The training speech's engine as an adjudicator - it says
"Say WORD again." in three voices, and the recognizer's CTC likelihood (Section 13.3) chooses among the G2P's beam of
six candidates: on 300 of the monitoring set's words, which the G2P has never seen, the G2P's first guess is the
dictionary's (the recognizer's mergers aside) for 63%, and the speech's choice for 48%, though the dictionary's is in
the beam for 87% - the engine reads rare names worse than the G2P does ("Salvatore" as "sal-vuh-tor"). And a local
language model (27 billion parameters) asked for ARPAbet: of twenty of the articles' hard names it had about half
right (Proust and Karachi; not Heathcliff, Flaubert, or Humayun) - no better than the G2P.

So Wiktionary's labels train, where it has them: 7,499 of the articles' words outside the dictionary
(`train/data/g2p-books.json` - dictionary words in training, their counts in the weights and in the held-out articles'
measure, which counts them now: by it the module above reads 0.538% of Wikipedia's tokens wrong, and 2.0.3's 1.87%),
799 more held out - the 507 of them that aren't the words file's a measure of unseen words of Wikipedia's kind (the
file's `heldOut`: the held-out WER, beside the monitoring set's) - and 9,332 of the words file's labels, 4,928 of them
another pronunciation than the teacher's. The recipe as it was failed its gate on them - the book error 0.036% against
0.024%, nine of the top 10,000 words wrong against four: 7,499 more words to learn in the same steps. It was short of
training, not of size - 10,000 more steps from the installed network brought the books to 0.017% and three of the top
10,000 - so the last stage is longer, 13,000 steps from 3,000. And at that length its share of samples on the most
frequent words only costs - the errors left are the tail's (float networks, from one third stage):

| Last stage | Book-token error | Top-10K wrong | Wikipedia token error |
| --- | --- | --- | --- |
| 3,000 steps, 40% of its samples on the top 12,000 words | 0.036% | 9 | 0.243% |
| 8,000 steps, 40% | 0.022% | 2 | 0.168% |
| 13,000 steps, 40% | 0.013% | 2 | 0.121% |
| 13,000 steps, 20% | 0.006% | 1 | 0.082% |
| **13,000 steps, none** | **0.004%** | **0** | **0.066%** |

The gate then failed on the monitoring WER alone - 42.1% against the committed 40.8%, its tolerance half a point - and
the tolerance was at fault. Two trainings pronounce some 600 of the monitoring set's 1,562 words differently (this
network against the installed one: 156 right words lost, 140 won), and four seeds of the recipe ended at 41.9%, 42.1%,
42.8%, and 43.0% - their base stages at 39.6% to 42.3%: the installed module's 40.8% was a good draw. The other
measures hold still across the seeds (the books 0.002% to 0.005%, Wikipedia 0.059% to 0.083%, none or one of the top
10,000 wrong), so the monitoring WER's tolerance is now its spread - 1.5 points, two standard deviations of two draws'
difference - and the module was checked again, not retrained. Whether the labels cost the dictionary's held-out words -
rare surnames, most of them - a point, four seeds can't say (the same seed ended at 40.4% and 41.1% on the earlier
data); on held-out words of Wikipedia's kind they cost nothing: of Wiktionary's 507 the network reads 57.8% another way
(57.6% to 58.8% on the other seeds; reduced vowels and secondary stress aside), the installed one 59.2%.

| Measure | picovox 2.0.3 | 128 units, Wikipedia's weights | With Wiktionary's labels, the longer last stage |
| --- | --- | --- | --- |
| Wikipedia token error (Wiktionary's words counted) | 1.87% | 0.538% | 0.078% |
| Book-token error, distinct words, top-10K wrong | 0.049%, 531, 3 | 0.024%, 225, 4 | 0.008%, 63, 1 |
| Monitoring WER (held out) | 41.1% | 40.8% | 42.1% |
| Held-out WER (Wiktionary's 507 words) | 61.5% | 59.8% | 57.4% |
| Default, context readings; probes; names | 52/52, 54/54; 29/38; 80/86 | 52/52, 50/54; 33/38; 81/86 | 52/52, 51/54; 33/38; 81/86 |
| Acronyms spelled, shouted words read | 27/42, 42/42 | 42/42, 42/42 | 42/42, 42/42 |
| Module | 476,798 bytes (360 KB gzipped) | 786,615 bytes (595 KB gzipped) | 787,503 bytes (596 KB gzipped) |

Of the 30,000 most frequent words the retrained network pronounces 636 differently from the installed one - 613 of them
now their labels, 10 no longer. And the longer stage steadies a retraining: two seeds of the recipe differ on 50 to 62
of those words (the shorter recipe's retraining on the new labels moved 747 - 166 of them off their labels).

What is left is the words without a label. Of Wikipedia's 7.8 million tokens, 97.3% are the dictionary's and the books
file's words, 0.5% the words file's, and 2.2% have no label: 0.17% in capitals (the spelled head's, Section 9.12), 0.31%
regular forms and British spellings of known words ("genomes", "urbanisation"), and 1.76% names and terms - 58,082
words, the 1,000 most frequent 0.37% of the tokens (the 5,000, 0.76%).

The regular forms could take their stems' pronunciations by rule. Rules for the plural, the possessive, the past, the
-ing form, the adverb, and the British spellings agree with the dictionary on its own regular forms 89% to 97% of the
time (reduced vowels and secondary stress aside), and the network with the rules on 72% of Wikipedia's 6,269. Trained
on nine tenths of them it agrees on 96% of those, the other measures unmoved - and on 73% of the tenth held out, from
71%: it learns the words, not the rule. And where the network and the rule disagree the rule is wrong about one time
in eight (names that end as verbs do - Yared, Lingling - and stems that are a noun and a verb: "reattributed" from the
noun), so the gain would be near 0.04% of the tokens: not taken.

Wiktionary has little more (recordings without a transcription for 0.18% of the tokens, British transcriptions for
0.11%), so the most frequent names and terms were labeled by hand, as Don Quixote's were (Section 9.10): 903 of the
1,000 most frequent words without a label - Quran, Mughal, Tagore, Suleiman; eukaryotes, trigonometric,
cyanobacteria - the rest fragments (units, symbols) and held-out words. The network read 58% of them another way
("KYOO-ran", "MYOO-gal", "TAH-gore"; 522 words, 0.19% of Wikipedia's tokens). The same pass over the 330 most frequent
words in capitals found the spelled head right on nearly all: six it read as words are spelled now (ICRC, IAAF, IFRC,
COPD, NADPH, NADH - `train/data/g2p-capitals.json`), seven that are read have labels (FIFA, UEFA, LIGO, IUPAC, OLED,
NSTEMI, NREM), and "HTTPS" - which the words file's rule had labeled the plural of HTTP - is its letters. The short
words that are also acronyms (WHO, SI, OH, AM) are still read (Section 9.12). Retrained, and installed:

| Measure | Before the hand labels | With them |
| --- | --- | --- |
| Wikipedia token error (the hand-labeled words counted) | 0.286% | 0.090% |
| Book-token error, distinct words, top-10K wrong | 0.008%, 63, 1 | 0.008%, 88, 0 |
| Monitoring WER (held out) | 42.1% | 42.1% |
| Held-out WER (Wiktionary's 507 words) | 57.4% | 55.4% |
| Default, context readings; probes; names | 52/52, 51/54; 33/38; 81/86 | 52/52, 51/54; 33/38; 81/86 |
| Acronyms spelled, shouted words read | 42/42, 42/42 | 42/42, 42/42 |
| Module | 787,503 bytes (596 KB gzipped) | 787,591 bytes (596 KB gzipped) |

(A first retraining, with the 903 labels alone, spelled 40 of the 42 acronyms: "HTTPS", by its wrong label, and
"YMCA" - a string the head had not seen, read by one training and spelled by the next.)

Is 128 units more than the labels need? The recipe was trained again at smaller widths (two seeds each; the weights
unrounded), and the installed network's weights rounded to fewer bits:

| Units, parameters | Wikipedia error | Book-token error | Top-10K wrong | Monitoring WER | Held-out WER |
| --- | --- | --- | --- | --- | --- |
| 64, 180K (one seed) | 1.49% | 0.365% | 182 | 43.3% | 56.4% |
| 80, 267K | 0.72%, 0.66% | 0.120%, 0.112% | 39, 42 | 44.1%, 43.2% | 57.4%, 59.4% |
| 96, 372K | 0.33%, 0.35% | 0.048%, 0.046% | 14, 9 | 43.6%, 43.7% | 57.2%, 59.8% |
| 112, 494K | 0.14%, 0.14% | 0.010%, 0.013% | 1, 0 | 42.3%, 43.0% | 57.4%, 55.8% |
| **128, 633K** | **0.08%, 0.07%** | **0.007%, 0.003%** | **0, 0** | **41.9%, 42.1%** | **56.2%, 58.6%** |

| The 128 units' module | Bytes (gzipped) | Wikipedia error | Book-token error, distinct | Top-10K wrong | Gate |
| --- | --- | --- | --- | --- | --- |
| **7 bits (installed)** | **787,591 (596 KB)** | **0.090%** | **0.008%, 88** | **0** | **-** |
| 6 bits | 692,063 (523 KB) | 0.113% | 0.011%, 121 | 2 | passes |
| 5 bits | 608,614 (460 KB) | 0.322% | 0.046%, 343 | 20 | fails |

Each 16 units halve the labeled words' error, with no plateau by 128 (this section's first sweep had 160 and 192
halving it again), and the words the network never saw are read no better or worse at any width: the units hold the
dictionary. So no smaller width is 128's equal - 112 units, about a fifth smaller, doubles Wikipedia's error (one
more word in 1,500), and 96 units, 2.0.3's size, quadruples it. Six bits are the
cheapest cut - 12% of the module for a quarter more of Wikipedia's error (one more word in 4,300) - and five are too
few. The recipe stays at 128 units and 7 bits.

### 9.14 A listener's reports: JSON, "Always READ", a cup, and A minor

A listener reported four readings: "JSON" spelled out, "Always READ THE RECIPE COMPLETELY" with the past tense's
"red", "1/2 C butter" with a letter for the cup, and "held A minor" with the article. Two were the front end's and two
the networks', and looking for each one's cause turned into a review of the pronunciation training.

**The front end.** A recipe's "C" or "c" after a number is cups where it can't be degrees: after a simple fraction
("1/2 C butter", "1 1/2 c. sugar"), or after a whole number to 12 before a word that isn't a function word ("2 C
flour" - not "180 C until done", "20 C in the shade", "2 C."). A fraction of a kitchen measure is read plainly - "one
half cup butter", "one quarter teaspoon salt" - not "one half of a cup". A capital "A" after a word of its line is the
letter's name ("held A minor", "vitamin A", "from A to B") where it isn't the article: not first in a sentence or
after punctuation, not among words in capitals ("TELL US A STORY"), and not before a capitalized word (a title's
article - "read A Tale of Two Cities") other than a note's ("in A Major"). Both are `lib/lexicon.js`'s, ported to the
training's front end; no clip of the training speech changed its phones.

**Acronyms said as words.** The spelled head (Section 9.12) spelled "JSON" alone among lowercase words. It wasn't the
only one: of 158 acronyms said as words - chosen by hand among Wiktionary's words in capitals with a word's
pronunciation and the common ones it lacks - the shipped head spelled 16 (CMOS, FLAC, FOIA, GIF, GNU, GUI, JIT, JPEG,
LDAP, NOAA, QLED, SCSI, UEFA, WAV, XOR; JSON alone). Their labels were right - read, as every known word that isn't
spelled - but they were a few among the 216,000 long words, each drawn two or three times in the reading stage, and
by their letters they look like the 6,000 synthetic consonant strings that are spelled. They are now a list of their
own (`train/data/g2p-capitals.json`'s `read`) and a sixteenth of each of the head's batches, and the 66 whose
pronunciation the dictionary lacks or the network read another way have hand labels (JSON JH EY1 S AA2 N, SCSI S K
AH1 Z IY0, GUI G UW1 IY0, YAML, POSIX). Retrained, the head spells none of the 158, with no spelled string read and
180 of the 215,701 other words spelled (the first head: 182 of 210,037); the capitals regression set gained
12 sentences of them (the shipped module read 2 of the 12).

**"Always read".** The context network read every imperative after an adverb as the past tense - "Always read the
label", "Never read in poor light", "First read the chapter" - in lowercase too. The cause was the labels' register:
the tag mapping labeled a base-form "read" only after a listed word (to, will, can, please, a phrase's start), the
books are novels - "he always read the paper" - and no seed sentence had an adverb. The measured readings decided the
mapping: of the training speech's 139 tokens tagged a base form, 133 are "reed", and in the contexts the list left
out, 23 of 26 (23 of 24 but after "I", a past tense the tagger calls a base form). The mapping is now every base form
but after a subject pronoun or "ever", with 32 seed sentences of the imperative after an adverb and 24 of the past
tense after one ("Her sister never read novels"). Over six seeds of the context network on the same labels, the
report's sentence and "Never read a contract in a hurry", each wrong in all six before, are right in all six, and the
context sentences rose from 57.7 of 61 to 59.5; the past tense after an adverb ("Her mother always read to her at
bedtime") is wrong in two of six before and after.

**Whose evidence to believe.** Looking at "read" token by token showed two of the labels' sources wrong in ways the
pipeline didn't see. The training speech says the past tense "reed" after a noun subject - "The burgomaster read the
note", "The countess read it", "The young man read Valentine's letter" - in 12 of 16 such tokens, while after "he" and
"she" it is right in 19 of 20: for that word, grammar is the better witness. And scoring each word's tag mapping on its
own hand-labeled seed sentences (871 sentences) separates the words: sow, use, excuse, desert, separate, and insult
have none wrong (the part of speech decides them, and the tagger finds it); bass and row have none mapped (meaning
decides them - only sentences teach them); and three have a mapping that is wrong on their hard cases - read (24 of
145), invalid (7 of 18), and contract (26 of 40: the tagger calls the verb a noun after a plural - "the muscles
contract", "metals contract in the cold"). "Invalid" was worse than its seeds showed: the books' 86 tokens tagged an
adjective are the sick person nearly every time ("the invalid, who continued", "an invalid lady" - all 24 of a sample),
and the mapping labeled 81 of them "not valid". That mapping is gone, with 16 seed sentences of the modern sense
before a noun ("an invalid date", "the invalid ballot") in its place - right by its evidence, and not yet a gain that
can be measured: over six seeds "her invalid mother" is wrong in two (one before), and of 24 fresh sentences of both
senses the retrained module has 17 right, as the shipped one. Meaning decides the word ("an invalid aunt", "an invalid
address"), and it has 34 sentences to learn it from. Contract's mapping is left: its wrong tokens are few among the
books' 159 nouns, and a mapping can't yet ask for the tag before. The network's window isn't the limit:
identical windows with different labels are 14 of read's 3,430 examples.

**What moves between trainings.** The repository was trained from nothing - `downloads/` and `build/` empty, the
training speech generated again (61 minutes) - with the recipe unchanged. The G2P network reproduced: every measure
that doesn't involve the context network is the committed module's to the last digit, and the heteronym stage
reproduced all 102 relabeled words. Over the corpus's 549,517 word tokens the retrained module differs from the
committed one on 67 (0.012%), every one a heteronym's reading (read 10, row 7, bass 7, bows 6, use 4). The measurement
is reproducible: measured a second time, all 8,815 clips' tokens had the same readings and votes. So what differs
between two trainings is the new speech's readings and the context network's seed, and the seed is the larger part:

| Context network, six seeds (the baseline's labels) | Context (of 61) | Probes (of 38) | Disagreement, held-out examples | Regression sentences |
| --- | --- | --- | --- | --- |
| Its own 4 teachers each (the recipe) | 57.8 (56-59) | 34.0 (32-37) | 2.3% | 4.4% |
| The same 4 teachers, the network's seed alone | 57.8 (57-59) | 33.2 (30-35) | 2.4% | 4.3% |
| The same 24 teachers | 58.2 (57-59) | 34.0 (31-36) | 2.0% | 4.1% |
| 12 teachers, two sets | 57.7 (57-59) | 34.2 (33-36) | 2.1% | 4.2% |
| The new labels, 12 teachers | 59.5 (58-61) | 33.7 (31-35) | 2.1% | 4.1% |

(Disagreement is per pair of networks.) The spread is the network's own training, not its teachers': with the teachers
held fixed it is as wide as with each network's own, and six times the teachers buy a tenth less - as Section 9.9
found of eight. On the transfer windows themselves, where the network is trained toward the teachers, two networks of
the same teachers disagree on 2.5% and of different teachers on 8.3%: what it was taught, it repeats. Two more
settings, with the 24 teachers, moved nothing beyond that spread: the teachers' probabilities as the whole loss
(57.7 and 33.7 of the two sets, 2.5% and 4.3% disagreement), and twice the steps (58.0 and 34.2, 2.0% and 3.5%). The
remedy that follows is more to be taught - labels where trainings disagree on common text - not more teachers. And
an unrelated label moves the thin words: the new labels with and without "invalid"'s change, the same seeds, differ
on "The road winds through the hills" in three of six.

**The G2P network's regularization.** Dropout (0.1 and 0.2), label smoothing (0.1), and a moving average of the weights
were each tried on the full recipe. None is kept. After the first stage, dropout's held-out error was within the two
seeds' spread (53.5-55.8% against 54.5% and 57.6%) at 12 and 27 times the book-token error; the moving average changed
nothing. Label smoothing was the one effect - the monitoring WER 39.8% against 41.5% and 43.4% - and it cost the words
the network must hold: book-token error 0.116% against 0.006%, 51 of the 10,000 most frequent words wrong against
none. The network memorizes its dictionary, and a regularizer that stops it trades frequent words for rare ones.

**Retrained.** One change besides the labels: the measured readings' key is now the measured words and their readings,
not the labels' whole file, so an edit of a seed sentence or a mapping no longer measures the corpus again (ten
minutes on the GPU).

| | 2.0.7's module | Retrained |
| --- | --- | --- |
| Default sentences | 55 of 55 | 54 ("her invalid mother") |
| Context sentences (3 added) | 58 of 61 | 61 |
| Probes | 34 of 38 | 32 |
| Names | 81 of 86 | 81 |
| Acronyms spelled, words in capitals read (12 added) | 47 of 47, 44 of 54 | 47, 54 |
| Acronyms said as words found spelled | 16 of 158 | 0 |
| Book-token error, top-10K words wrong | 0.007%, 0 | 0.007%, 1 |
| Wikipedia-token error (distinct words) | 0.085% (634) | 0.105% (712) |
| Monitoring and held-out WER | 42.62%, 58.53% | 42.62%, 58.13% |
| Held-out measured readings, 10 folds (read and lives) | 87.7% (the baseline retrain) | 88.3% |
| Module | 787,624 bytes (595,724 gzipped) | 787,814 (595,901) |

The 66 pronunciations cost what Section 9.11 measured of one: the network is full, and the retrained one has 78 more
of Wikipedia's rare words wrong (contraceptives, altepetl, tlatoani - a reduced vowel or a stress) and one of the
10,000 most frequent (remembrances, R IY0 for R IH0), within the gate's tolerances.

### 9.15 An exam, written sentences, and the words the voices say otherwise

Section 9.14 ended on two questions: what the heteronyms' context network gets wrong beyond the sentences listeners
happened to report, and whether its design or its labels limit it. This section answers both by measurement, and adds a
kind of report the pronunciations' checks could not see - a word whose phones are the dictionary's and that still sounds
wrong.

**An exam.** The regression sentences (154: defaults, contexts, probes) grew out of reports and fixes, so they measure
the reports. The exam (`train/data/heteronyms-exam.json`) is 1,279 sentences, eight for each reading of 82 heteronyms,
written for the reading by one model that never saw the network or its labels and labeled blind by another, from the
sentence alone (of 1,304 written, the 25 the labelers read otherwise or weren't sure of were dropped). Each is marked by
what decides it - grammar (1,172) or meaning (107, "bass", "bow", "tear") - and by where its clue is: within the
network's three items each side (955, near) or beyond (324, far). Its sentences' windows are held out of every label,
and it is never edited for a report: it is the fixed measure a fix is judged on. 2.0.8's module reads 1,091 of them
(85.3%); six seeds of its labels average 84.5% (standard deviation 0.75 points) - near 89.6%, far 69.5%, grammar 85.8%,
meaning 70.3% - with 79 sentences wrong in every seed.

**The design, on the exam.** Plain networks (no teachers), four seeds each, one fold:

| Network | Exam | Near | Far | Meaning |
| --- | --- | --- | --- | --- |
| 1 item each side | 83.4% | 88.5% | 68.5% | 62.9% |
| 2 | 83.8% | 88.6% | 69.4% | 67.5% |
| 3 (shipped; 47,795 parameters) | 84.1% | 89.0% | 69.6% | 65.4% |
| 5 | 84.6% | 89.5% | 70.0% | 67.8% |
| 8 | 84.2% | 89.1% | 69.8% | 66.1% |
| 12 | 83.2% | 87.9% | 69.4% | 66.1% |
| 3, 32 units (22,245 parameters) | 83.9% | | | |
| 3, 24 units (13,219 parameters) | 83.5% | | | |
| 3, the neighbors' part-of-speech tags alone | 86.4% | 90.8% | 73.5% | 62.9% |
| 3, the neighbors' words and tags | 88.7% | 92.9% | 76.2% | 71.0% |
| 3, sentences borrowed from words of the same family | 85.1% | | 69.8% | |
| 3, written sentences for 18 words | 87.9% | 92.6% | 74.0% | 77.3% |
| 3, written sentences for 83 words | 90.8% | 95.5% | 76.7% | 77.6% |
| 3, written sentences for 83 words, and tags | 92.2% | 96.5% | 79.7% | 76.9% |

The window's width does not matter: one item each side is 0.6 points under three, twelve is 0.8 under, and the far
sentences score the same at every width - a wider window sees the clue and has no examples that teach it. A network of
half or a quarter the weights scores the same; the size is left as it is until the labels settle. What the network lacks
is examples. The tags (spaCy's, a tagger several times the package's size - an upper bound of one that could ship) add
4.6 points to the shipped labels and 1.5 to the written sentences': most of what a tagger knew, sentences teach, at no
cost when speaking. No tagger is built.

**Written sentences.** The books' labels are lopsided where novels are: 9 of the 305 examples of "upset" are the noun;
an imperative ("Read the label") or an error message ("The password is invalid") is rare. So sentences are written to
order (`picovox_train/contextwrite.py`): a brief asks a writer - a language model, as the exam's writers were, and never
one that saw the exam - for forty sentences of each reading, spread over every grammatical frame the reading takes, its
topics, and the registers listeners use (instructions, interfaces, recipes, news, speech), a quarter of them six words
or fewer, no two with the same three words on a side. The tool checks what comes back - the word once, never a
regression or exam sentence's window, no window twice - and prints each reading's meaning for review against its phones.
The review is not a formality: of seven writers' work it removed a reading labeled with the wrong meaning ("confound"
stressed on its first syllable, written as the oath, which is said con-FOUND - forty wrong labels), six readings a
writer called contrived, and the stock phrases one writer's script had put before a third of its sentences. A pilot of
18 words raised those words' exam score from 67.4% to 81.6%, every one of them, and left the others' unchanged (88.7% to
89.7%); 8,091 sentences of 83 words are the labels now (the seeds were 887 examples; they are 8,978 of 65,314).

**Over seeds.** Six networks of six seeds toward four teachers, as shipped, before and after:

| | 2.0.8's labels | With the written sentences |
| --- | --- | --- |
| Exam (1,279) | 84.5% (sd 0.75) | 91.7% (0.39) |
| Near, far | 89.6%, 69.5% | 96.1%, 78.8% |
| Grammar, meaning | 85.8%, 70.3% | 92.6%, 81.8% |
| Exam sentences wrong in every seed | 79 | 32 |
| Default sentences (55) | 54.3 | 55.0 |
| Context sentences (61) | 59.8 | 61.0 |
| Probes (38) | 33.8 | 36.0 |
| Two networks' disagreement on the regression sentences | 9.1% | 6.1% |

Two probes wrong in every seed before are learned ("Cold makes the metal contract", wrong in none; "He noted every
minute change", in four). The far sentences remain the hardest (78.8%): a window of three items cannot see their clue,
and a wider one, by the table above, would need labels that teach it.

**The comparison's rule, measured.** The labels' comparison (Section 9.14) rejected the written sentences three times,
each for a sentence or two wrong in two more seeds than before - while every mean rose. One rejection was real: after a
writer's 26 sentences of a verb and "the bass" (the fish: "Fry the bass", "Catch the bass"), "She plays the bass well"
went from wrong in no seed to wrong in five, and thirty sentences of the instrument played fixed it. The others were the
seeds: the same labels trained with seeds 7 to 12 differ from seeds 1 to 6 by two seeds on 2 of the 154 sentences - the
two the comparison had rejected - and by more on none. The rule is now three more seeds; it accepts the final labels and
still rejects the round that broke "plays the bass".

**"The effect" and ".75 caliber".** Two errors found on the way. The labels had "effect" as a heteronym of two readings
(the dictionary lists "EE-fect" beside "ih-FECT"), so 2.0.8 chose between them by context and said "EE-fect" for the
noun; it is excluded, and has one reading. And a number that begins with its decimal point ended the sentence before it
- "pointing a .75 caliber recoilless" was "pointing a." and "seventy five caliber" - because a number's token began with
a digit: the front end now reads ".5" as "point five", "$.99" as "ninety nine cents", and a caliber by its digits (".45
caliber" is "forty five caliber", ".357" before "caliber" "three fifty seven").

**The words the voices say otherwise.** A listener heard "wa-ah" in "It wasn't necessary". The phones were the
dictionary's first: W AA1 Z AH0 N T, the vowel of "watch". The training speech says otherwise - of its voices' tokens of
"wasn't", the recognizer's vote (`picovox_train.measure --said`) is the dictionary's second form, "wuzn't", in 29 of 29,
and "was" is "wuz" in 80 of 81. The heteronyms' readings are measured in the speech and relabeled (Section 13.3), but a
closed-class word is excepted - its weak forms depend on the sentence - so it keeps the dictionary's first form whatever
the voices say. For a frequent word that is harmless: the voice model learns the label "W AA0 Z" as the sound of "was",
and the package says "wuz" (the vote on its rendered speech: 70 of 72 clips, six sentences in twelve voices). For a rare
one it is not: "wasn't" has some three tokens a voice against thousands of "want", "watch", and "wash", and the voice
model renders a vowel between the two - undecided in 52 of 72 clips, in every voice, where the corrected phones are
heard as "wuzn't" in 71. "Aren't" and "weren't" are the same (labeled with two syllables, said with one: undecided in 35
and 33 of 72, then right in 67 and 66). The three are relabeled as the voices say them; "because", "toward", "without",
"our", and "yours" - also labeled as the voices never say them, and said by the package as the voices do in 66 to 72 of
72 - are left for a voice training, where labels that match the speech would be the cleaner target.

**Retrained.** The G2P network and the context network, with the written sentences, the three relabeled words, and
"effect" one reading:

| | 2.0.8's module | Retrained |
| --- | --- | --- |
| The exam (1,279) | 1,091 (85.3%) | 1,170 (91.5%) |
| The exam's clue near, far | 90.2%, 71.0% | 96.0%, 78.1% |
| The exam's grammar, meaning | 86.5%, 72.0% | 92.5%, 80.4% |
| Default sentences | 54 of 55 | 55 |
| Context sentences | 61 of 61 | 61 |
| Probes | 32 of 38 | 36 |
| Names (3 added: "wasn't", "aren't", "weren't") | 81 of 89 | 84 |
| Acronyms spelled, words in capitals read | 47 of 47, 54 of 54 | 47, 54 |
| Book-token error, top-10K words wrong (by the corrected labels) | 0.016%, 4 | 0.006%, 1 |
| Wikipedia-token error (distinct words) | 0.106% (714) | 0.091% (672) |
| Monitoring and held-out WER | 42.62%, 58.13% | 42.23%, 59.52% |
| Module | 787,814 bytes (595,901 gzipped) | 787,843 (595,916) |

It took two trainings, and the first shows what one training's draw is. Its module read 1,181 of the exam and all 38
probes - and read 'Choose "read aloud" from the menu', a listener's report 2.0.6 fixed, as the past, and "YMCA" as a
word. Neither was the new labels' doing: the sentence was wrong in one of six seeds of 2.0.8's labels and in three of
twelve of the new ones - a pattern on the labels' margin, which 2.0.8's draw happened to get right - and "YMCA" had no
label, its spelling the spelled head's guess. Both were labeled (21 sentences of the command named after the verbs the
labels lacked - choose, click, open, toggle; "YMCA" and "YWCA" spelled), the sentence proved right in six of six seeds
with every context and default sentence right in all six, and the stages that read those labels trained again. Of
2.0.8's six probe misses five are now right, and one probe it read is wrong ("The bass player arrived late" - wrong in
one seed of six). The held-out WER, the network's guess at words it never saw, is 1.4 points higher - half a point above
the earlier trainings' range (56.5 to 59.0% over two seeds and two label sets), within the gate's tolerance. The
recognizer's vote on the shipped module's speech: "wasn't" is "wuzn't" in 71 of 72 clips, "aren't" one syllable in 67,
"weren't" in 66.

### 9.16 Far clues: a wider window and the sentences that teach it

The exam's remaining misses were the sentences whose clue is far from the word (Section 9.15: 78.8% right, the near
96.1%) - "The provinces would, if taxes rose any further, rebel", "I am, for the first time in years, content", "The
gates at the north entrance of the park close at sunset". Of the 73 exam sentences wrong in four or more of six
seeds, 53 were far ones. Two remedies were at hand, and each had
been tried alone: a wider window (Section 9.15's sweep: nothing), and more sentences.

**Far sentences.** The written sentences (Section 9.15) were written for a network that saw three items each side, and
a writer asked for natural sentences puts the clue beside the word: "to close", "the minute", "will read". So a second
brief (`picovox_train.contextwrite brief --far`) asks for the opposite - in every sentence, what decides the reading
is four or more words from the word, and the three words before and after it don't settle it: a verb far from its
subject ("The shops along the river road in our town object to the new parking rules"), a parenthetical before the
verb, a noun or adjective at the end of a list, a tense fixed at the sentence's far end, a meaning's telling word
across the sentence. Twenty-four a reading, 10 to 26 words each. The writers report where the rule can't be kept - a
noun's article, the "to" of an infinitive - and those sentences are kept: they are still sentences of the reading.

**The window and the sentences together.** Six networks of six seeds toward four teachers, as shipped, each cell - the
exam's 1,279 sentences, and (in parentheses) its 324 far ones; the far sentences here are the first batch's 1,006, of
the 21 words with the most far misses:

| Window (items each side) | 2.0.9's labels | With the far sentences |
| --- | --- | --- |
| 3 | 1,172.7 (255.2) | 1,182.8 (262.3) |
| 6 | 1,170.2 (252.7) | 1,183.7 (265.3) |
| 8 | | 1,197.5 (274.3) |
| 10 | 1,174.2 (255.8) | 1,200.5 (277.7) |
| 14 | | 1,199.8 (277.3) |

The seeds' standard deviation is 2 to 11 sentences of the exam. A wider window without the sentences is nothing, again;
the sentences under the old window are ten sentences (the network learns what near words go with a far clue); the two
together are 28 - and the step is between six items and eight, where the window reaches a subject behind a phrase or a
parenthetical (a comma is an item). Eight, ten, and fourteen are the same; the window is ten. The words without far
sentences gained too (their far sentences 85.3% to 88.3%): the frames are shared. More sentences can't stand in for
the window - the clue has to be in the input - and the window can't stand in for the sentences: the books' and the
near sentences' labels are decided nearby, so a network shown more learns nothing from it.

The window is a number in the module: the weights are the same 47,795 (a GRU runs over as many items as it is given),
and the package's code is unchanged. Its cost was measured where the package's speed matters (Section 12.4), without a
JIT, on 12,496 words of the books: the context network runs for 12.6 words of a thousand, 11.1 ms each (5.3 at three
items) - 1.0% of the front end's time (0.4%), 0.14 s for some six minutes of speech.

**The test sentences, held out by their near items.** The labels hold out every regression and exam sentence's window.
With ten items each side, the whole window of a book's sentence rarely equals a test sentence's, and "her eyes filled
with tears" from a novel would train beside the test's "Her eyes filled with tears." So a window is held out by its
three items each side (`contextlabels.HELD_WINDOW` - the window the tests were written under): no example shares those
with a test sentence, whatever is beyond them.

**The rest of the words, a regression, and a writer's error.** Far sentences of 36 more words (1,722; every word with
three or more exam misses in six seeds) raised the exam to 1,206.2 and the far sentences to 283.0 - and the
comparison (Section 9.15's rule) rejected them: "He wrote with a lead pencil", wrong in no seed before, was wrong in
three. The far sentences of "lead" had "a lead" the clue and the leash ("gave the detectives a lead") and none of the
metal before a noun. Sixty sentences of "lead" before a noun, both readings ("lead pipe", "lead singer" - 29 and 30
different nouns), put it right: wrong in one seed, the comparison accepts. And reading two sentences of each of the
114 readings found one writer's error: the verb "advocate"'s 24 sentences under the noun's phones. The check now
drops a reading whose meaning isn't the file's for those phones (a writer copies the meaning it is given).

**Over seeds, and the width.** The final labels (10,885 written sentences of 83 words - 2,728 far - with the window of
ten), six seeds, against 2.0.9's:

| | 2.0.9's labels, window 3 | Far sentences, window 10 |
| --- | --- | --- |
| Exam (1,279) | 91.7% (sd 0.39) | 94.2% (0.39) |
| Near, far | 96.1%, 78.8% | 96.9%, 86.3% |
| Grammar, meaning | 92.6%, 81.8% | 95.1%, 84.1% |
| Exam sentences wrong in every seed | 32 | 17 |
| Default sentences (55) | 55.0 | 55.0 |
| Context sentences (61) | 61.0 | 60.8 |
| Probes (38) | 36.0 | 37.0 |
| Two networks' disagreement on the regression sentences | 6.1% | 4.9% |

With a window of three, a network of half the width (24 units, 15,683 parameters) had scored the same as the shipped
48, and a cut was planned. Not now: on the far labels at ten items, 24 units score the exam 1,198.8 (48 units, the same
labels: 1,206.2) and the context sentences 58.8 of 61 (60.3) - two of them wrong in every seed. There is more to learn
from ten items, and it takes the units. And no more than these: 96 units (163,859 parameters, three and a half times
the module's context network) score the exam 1,209.3 (sd 8.1 - 48 units' is 4.0) and the context sentences 60.2. The
width stays.

**Trained.** The stages that read the labels trained once (the G2P network is 2.0.9's - its numbers are unchanged):

| | 2.0.9's module | Trained |
| --- | --- | --- |
| The exam (1,279) | 1,170 (91.5%) | 1,207 (94.4%) |
| The exam's clue near, far | 96.0%, 78.1% | 96.8%, 87.3% |
| The exam's grammar, meaning | 92.5%, 80.4% | 95.2%, 85.0% |
| Default, context sentences | 55 of 55, 61 of 61 | 55, 61 |
| Probes | 36 of 38 | 36 |
| Names, acronyms spelled, words in capitals read | 84 of 89, 47 of 47, 54 of 54 | 84, 47, 54 |
| Module | 787,843 bytes (595,916 gzipped) | 787,759 (595,845) |

The probes are 36 both times, and not the same 36: "The bass player arrived late" and "He noted every minute change"
are read now, and "Wet ropes contract as they dry" and "The bass swam away" - each wrong in one seed of six - are not.
Fourteen exam sentences wrong in five or six seeds before are wrong in one or none ("The provinces would, if taxes
rose any further, rebel", "I am, for the first time in years, content", "Sow, boar, and piglets all share the same
barn in winter"). Seventeen are still wrong in every seed, and they say what the labels lack next: a plural subject,
a phrase, and a verb that is also a common noun or adjective ("The gates at the north entrance of the park close at
sunset", "Sensors mounted along the length of the bridge record vibrations around the clock") - where the words
beside the heteronym are exactly a noun phrase's - and meanings with no telling word nearby ("She found a tear,
about an inch long, in the lining of her coat").

**What a listener hears of a miss.** The exam scores phones, and a listener hears the voice. Each of the module's 72
exam misses was rendered in four voices twice - the word forced to the reading said, and to the reading wanted - and
the word compared in the synthesizer's parameters (70 of them: two are a reduced form, not a reading). The largest
change of any of the word's vowels, the median by how the two readings differ:

| The readings differ by | Misses | Duration | Pitch | Level | F1, F2 |
| --- | --- | --- | --- | --- | --- |
| A full vowel or a consonant ("bass", "row", "live") | 23 | 10% | 1.0 semitones | 2.5 dB | 52%, 17% |
| Stress, with a vowel reduced ("contract", "produce") | 31 | 43% | 1.7 | 2.0 | 32%, 20% |
| Stress alone ("transfer", "incline", "permit") | 12 | 27% | 1.3 | 3.3 | 8%, 11% |
| S or Z alone ("close", "abuse", "house") | 4 | 12% | 0.2 | 0.4 | 1%, 1% |

Stress alone is spoken: the vowel that gains the stress is 17 to 53% longer against the one that loses it (a third or
more in nine of the twelve; a listener needs a fifth or so), and the one of 17% is 6 dB louder against it. The phoneme
recognizer can't say so (its phones are the same); the parameters can. S against Z is the exception. The fricative has
the same length and the same noise either way; its voicing is 5 to 10 dB apart - an S's 13 to 17 dB under the vowel's,
a Z's 6 to 11 - and the vowel before it a tenth longer for Z (speakers make it as much as half again as long).
The recognizer, asked which it hears in the four
misses as the package says them, hears the reading wanted in three and can't say in the fourth - none as the phones
said; of "close" in six sentences and twelve voices it hears every S and Z as labeled where the next word begins
with a consonant ("close to the fire", "close the gates") and a Z in 7 of 12 of the S of "Main Street close early".
The measurements say what is rendered, not what is noticed. A listener given ten of the misses, each as the package
says it and then as the exam wants it, called wrong the three of another vowel ("row", "live") or of the stress with
its vowel ("content" the noun for the adjective), and fine the rest: the two of S or Z, the three of stress alone
("transport", "incline", "permit" - the 17 to 53% of duration is there, and wasn't heard), and one of the stress with
its vowel that the exam marks as said either way ("compound" the verb: 129 of the exam's sentences are so marked,
`firm` false, and 6 of the 72 misses are theirs). One listener and one voice - so it changes no score, no gate, and no
label: the exam counts every miss, as before. It is a second measure beside it, the close misses: a miss is close
when the reading said differs by stress alone or a final S or Z alone, or speakers say the sentence either way, and
plain otherwise. The module's 72 are 53 plain and 19 close (12, 4, and 3; `node tools/heteronyms.js --show`).

**From nothing, twice (2.0.10).** The round's module came of the stages that read the labels; `make superclean` and
`make -j train` then trained both networks from nothing - new training speech, the engine's - and again, and the
second run's are the shipped ones. The G2P network came out the same both times, to the digit of every figure of
Section 9.15's table (its training reads none of the speech), and the relabeling reproduced its 102 committed words
from each speech. The context network is the part the speech moves:

| | The round's module | The first run | The second (shipped) |
| --- | --- | --- | --- |
| The exam (1,279) | 1,207 (94.4%) | 1,221 (95.5%) | 1,218 (95.2%) |
| The exam's clue near, far | 96.8%, 87.3% | | 97.5%, 88.6% |
| The exam's grammar, meaning | 95.2%, 85.0% | | 96.0%, 86.9% |
| Probes (38) | 36 | 37 | 38 |
| Default, context sentences | 55, 61 | 55, 61 | 55, 61 |
| The exam's misses, plain and close | 53, 19 | | 45, 16 |

Neither run's labels are better than the round's: six seeds of the first run's read the exam 1,204.5 (sd 9.9 - 1,186
to 1,220), the round's 1,204.8 (sd 5.0). Each run's module is its seed's draw from that, both drawn high, and a draw
34 sentences wide is the next thing to narrow - the exam's score of one module says less than its mean. (The voice,
from the same two runs: Section 13.11.)

### 9.17 A listener's novel: possessives, written forms, and labels that were wrong

A listener heard a contemporary novel through 2.0.12 and reported the pronunciation, not the voice - the same words
wrong each time they came. A name, "Maverik", said as French; "Gabe's" said "gabies" beside "Gabe" said right; "bass" in
"bass fishing boat"; "row" in "eleven in a row"; "concrete"; "hertz"; "progress" in "Progress so far."; "lead" in "The
cancer-targeting lead stayed in solution."; "conduct" in "To conduct clinical trials"; and a version number (1.2.3) and
an address (192.168.1.1) read as decimals. Each was heard with `tools/pronounce.js` and the part that decided it named
(`train/RUNBOOK.md` Section 8). There were five parts, and one fix that is a rule.

**The front end.** A dotted number is now its parts - a version's with "point" (1.2.3 as one point two point three), an
address's with "dot" and its long parts digit by digit (192.168.1.1) - and with it the written forms a contemporary text
has and the books didn't: a web or file name ("example.com" as example dot com, "index.html" with its letters), an
e-mail address, a telephone number digit by digit, a range ("1939-45", "pages 12-15", "5-10 minutes" with "to" - a
score, "won 3-2", without), "3x" and "2x4", a ratio, "#1", and a title before a name (Sen., Gov., Sgt.). The method that
found the most was a diff, not a test: the old front end and the new over the 134 pinned books, every changed sentence
read - four cases the unit tests hadn't thought of. A review of the finished code found one more that the diff couldn't
(the books have no such text): "weighing 500-1000 pounds" was read as a telephone number, so two numbers with a hyphen
are a range, even when they are three digits and four, when they rise before a plural, a unit, or a percent sign.

**A possessive is its word.** The network pronounced "Gabe's" as a word of its own, and got a possessive it wasn't
taught right - its word's phones, then the suffix - for 87% of frequent words and 72% of the dictionary's (96% of the
possessives it was taught). Teaching it the regular forms (8% of its samples) brought the untaught to 84%, with two more
of the ten thousand most frequent words wrong: a regular rule is exactly what a network of this size approximates and
never quite learns. So the package now has one pronunciation rule (`lib/lexicon.js` `suffixedPhones`): a possessive or a
contraction in -'s is its word as the network says it, with IH0 Z after a sibilant, S after another voiceless consonant,
and Z otherwise - and an ambiguous word's possessive takes the reading its context chooses ("the lead's weight"). It is
exact, it costs nothing, and of the pinned books' 8,554 possessives (89,727 tokens) it changes 1,293 (5,403 tokens); of
the 1,732 the dictionary has, 117 now differ from the dictionary's form - 65 in a reduced vowel or a secondary stress
only, the rest where the dictionary's possessive isn't its own word's first form with the suffix ("here's" with the
vowel of "his", "fight's" with a Z).

**Labels the network needed.** A word no label covers is the network's guess, and the guess is a draw: the installed
recipe trained again said "Maverik", "touchscreen", and "subnet" right and other such words wrong, every aggregate where
it was. So the report's words were labeled, with their kind: 34 words no dictionary has (the novel's names and places,
its Spanish, and the decade's compounds - "livestream", "touchscreen", "earbud"), written by hand and then written again
by a second transcriber who saw only the words (32 agreed phone for phone; the other two differ in a secondary stress
and a glide); and 57 dictionary words whose first form the source voices never say. "Concrete" and "hertz" were of that
kind - the dictionary's first forms are K AH0 N K R IY1 T and HH EH1 R T S - and `picovox_train.measure --said` over the
3,326 dictionary words with more than one form that aren't runtime heteronyms found 158 where the voices say another
(four votes or more, 80% of them). They were judged by hand, since the source errs too ("heifer" as "high-fer", and
three words the relabeling had already taken from it - "puss" as "pus", "solace", "vive" - which are labeled now as the
dictionary has them; a hand-labeled word is never relabeled). "Conduct" the verb was the dictionary's K AA0 N D AH1 K T,
a secondary-stress form nobody says; its reading's target is K AH0 N D AH1 K T now (`context-labels.json` `targets`).
The reported words are weighed as frequent words (the labels file's `listeners` book), which is what makes a label hold:
a rare word's label alone is learned or not, by the draw.

**Labels that were wrong.** Judging an unseen text (below) turned up "aeration" without its last vowel, and then its
cause: 190 of the 7,499 labels taken from Wiktionary were artifacts of the conversion to the dictionary's phones - a
centering diphthong written as its vowel and ER0 ("cerium" as S IH1 ER0 IY0 AH0 M), a last syllable's consonant without
its vowel ("behaviorism" ending Z M, "vocalization" SH N), and an unstressed diphthong split in two ("trioxide"). The
network had learned them as faithfully as right ones. They are corrected - by their patterns, and 14 by hand - and
`picovox_train.g2p` now refuses a label with either of the first two (7 of the dictionary's 135,166 entries have one).
Twelve of the 507 held-out words had them too, so that measure moved by the correction, not by the network: 58.5% for
the installed module on the corrected words.

**The context network: frames, and grammar.** "Bass fishing boat", "eleven in a row", "Progress so far.", and the "-ing"
modifier before "lead" were each a frame the written sentences (Section 9.15) didn't have - two sentences ended "in a
row", none had "lead" after a two-word participle. A brief that names a reading's missing frames got them: 598 checked
sentences for seven words (bass, bow, lead, minute, progress, row, wind). The first batch was rejected by its own seed
check, and the cause was the brief: it asked for the other reading in the same frame, and the network learned the
contrast pairs instead of the frames; a brief never asks for minimal pairs now, and never carries a regression
sentence's wording. A second change adds nothing to the network: while it trains, a layer that isn't part of it predicts
the part-of-speech tag (spaCy's) of every item of the window from the network's reading of the window, a quarter of that
loss added (`context.network.tags`). Over twelve seeds on the same sentences it reads the exam 1,214.1 against 1,209.0
(the difference's standard error 1.9), and two trainings disagree on 1.4% of the heteronym tokens of sentences neither
saw, against 2.3% - most of what the wrong readings share is grammar (Section 9.16), and a tagger's grammar is free.
Then an unseen text (below) showed "in row twelve" read as the quarrel - no sentence had a number after "row" - in
twelve seeds of twelve; forty sentences of that frame, none after. The past and present of "read" remain the weakest
readings: nothing tried moved them.

**What was tried and not kept.** Label smoothing in the G2P's first stage bought 1.5 points on unseen words and cost the
common ones (book-token error 0.022 to 0.041% against 0.004 to 0.006%). Teaching compounds by their parts was worse (32
of the ten thousand most frequent words wrong). A context network that reads its neighbors through the G2P's encoder was
as good and a little steadier (with the side task, a disagreement of 1.2% against 1.5%) - a gain inside the seeds'
spread, at the cost of a runtime format. And the listener's own idea, a network that memorizes and says "unknown" with a
second for the unknown words: the installed network's confidence does tell right from wrong (its least-sure quarter of
the monitoring words is 26% right, its surest 89%) but not taught from untaught, and a second network on the unsure
words took the monitoring words from 57.5% right to 60 or 61% - where a vote of eight networks, the ceiling, is 64.0%.
Nothing in the recipe buys unseen words without paying in common ones; labels do.

**The gate's margin.** The context network's folds gate asked for 20 points over the majority and drew 19.3 to 20.1 over
four trainings of this speech's labels - it passed or failed by one to four tokens of 506. Its margin is 18 points now,
the four readings recorded (`train/RUNBOOK.md` Section 5).

**Two unseen texts, judged blind.** None of this says what a listener hears in a text nobody labeled, so two were
written to order - eight contemporary pieces each (fiction, news, science, travel, an essay), by a writer who saw
nothing of the project: 11,439 and 11,428 spoken words. Each was spoken as the package speaks it, by 2.0.12's module and
by the retrained one (both with the possessive rule), and every word no label covers, every word said unlike its label,
and every heteronym in its sentence went onto one sheet - shuffled, the modules unnamed, 485 lines (378 pronunciations: an
unlabeled word had a line for each sentence, and the reader judged every repeat alike) - for a reader who saw only the
sheet and marked each right, arguable, or wrong:

| Wrong tokens (per 1,000 words) | picovox 2.0.12 | Retrained |
| --- | --- | --- |
| The first text | 25 (2.2) | 14 (1.2) |
| The second text | 23 (2.0) | 22 (1.9) |
| Both - of 22,867 | 48 (2.1) | 36 (1.6) |
| Words no label covers | 25 | 28 |
| Words said unlike their label | 18 | 5 |
| Their heteronym tokens (about 120) | 5 | 3 |
| Arguable tokens (a name's stress, a foreign name) | 55 | 39 |

(As first published, 2.0.12 had 34 wrong and the two were called the same. That sheet took every form the dictionary lists
for right, the ones this round's labels had just dropped too, so 20 pronunciations of 2.0.12's - 77 tokens: "heifer",
"hertz", "Tuesday" - were never judged. A second reader judged them blind on 2026-12-30: 14 tokens wrong, ten of them
"heifer", and 24 arguable.)

The labels bought what they cover, and nothing beyond it: the words said unlike their label fell from 18 to 5, and the
words no label covers didn't move. There a name decides each text. The first has seven tokens of an invented drug's name
in 2.0.12 ("velorasib", a syllable dropped), the second eight of a character's in the retrained module ("Marisol", its
stress on the second syllable): a name is said one way through a book, so a wrong one is wrong every time it comes,
which is what the listener heard and what a label fixes and a training doesn't. Beside the names, each module misses a
handful of ordinary new words the other has ("clipboards", "snowfield"; "eardrum", "logins"), and three or five
heteronyms - "read" in the present, "Compound 1,186", "the on-call lead". (The first text isn't quite unseen: its "in
row twelve" is why the "row" sentences were written - by its frame, not its words - and judging it found the labels'
artifacts. The second was written after the last label.) One word in 650 is a mispronunciation every four minutes of
listening, and three quarters of them are words no label covers: the next gain is a text that carries its own
pronunciations, and a list of a text's words the network is unsure of before it is heard.

The measure is `picovox_train.unseen` - the two texts and the readers' verdicts (`train/data/unseen.json`), which are
kept, so the next module is judged only on what no module said before it.


**The module.** One training (`make -j train-g2p`), the networks the size they were:

| Measure | picovox 2.0.12 | Retrained |
| --- | --- | --- |
| Default, context sentences (62, 68) | 58, 63 | 62, 67 |
| Probes; names; acronyms, shouted | 38; 87 of 97; 47, 54 of 55 | 38; 92; 47, 55 |
| The exam (1,279) | 1,218 | 1,222 |
| The folds gate | 88.3% | 88.3% |
| Book-token error; top-10K wrong | 0.077%; 20 | 0.007%; 0 |
| Wikipedia error (distinct words) | 0.212% (767) | 0.099% (749) |
| Monitoring WER; held-out WER | 42.23%; 58.53% | 43.07%; 55.16% |
| The 20,000 most frequent words not as labeled | 52 | 11 |
| Whisper's word error rate, the panel | 0.88% | 0.88% |
| The module, bytes (gzipped) | 787,727 (595,878) | 787,452 (595,599) |

(2.0.12's book, top-10K, and Wikipedia figures are against this round's labels: it was right about what it was taught.)
Of the 20,000 most frequent words, 61 changed, 50 to their label and two to a real error - "nonchalant" with a K, and
"contemn" - the churn a changed label set always brings (Section 9.11); the panel's texts have no word the two modules
say differently, so its word error rate is a check of the pipeline and nothing more, and on the 175 sentences of the
unseen texts that they do say differently Whisper's is 5.93% and 5.79%. The package's audio with 2.0.12's models is
bit-identical before and after the front end's changes (204 digests: twelve voices, the panel's texts), and the front
end is as fast without a JIT (new words 2,448 against 2,444 ms under Node's interpreter, 1,972 against 1,973 ms under
JavaScriptCore's).


## 10. Reproducible training: `make train`

### 10.1 One recipe, one command

`make train` recreates both generated models - `lib/models/g2pModel.js` and `lib/models/voiceModel.js`'s modules, in
`build/train/` - from a clean checkout, by one recipe, `train/data/train.json`, which holds every stage's settings and
seeds. Each stage is a Makefile target with a stamp, so `make -j train` runs independent stages at once; the GPU stages
run one at a time under a lock (two at once each run at about half speed), and the CPU stages run beside them:

| Stage | Runs on |
| --- | --- |
| the training speech - generated by the local TTS model and aligned (Section 13; before 2.0, the corpora: CMU ARCTIC, LibriTTS-R and its alignments, CREMA-D) | GPU (once, then cached) |
| the heteronyms' readings, measured in it | GPU (once, then cached) |
| the voices' data | CPU (every core) |
| the voice's stages A and B (before November 2026: teacher A and B, then the distillation targets, the student, and its polish - Section 8) | GPU |
| the shipped model's and the voice's evaluations, and the gate | CPU |
| package - the voice's module, with its provenance | CPU |
| listening samples of each stage's final model and of the shipped model | CPU, under a minute each |

The voice data is built with the committed G2P module. The G2P chain - the network, the heteronym labels, the context
network, its cross-validation, and the relabeling of Section 9.4 - runs beside the voice stages (`make train-g2p`
alone): it reproduces the G2P and gates it against the committed module. `make train` ends in a report - each model's
size, the voice's scores against the shipped model, and whether each module differs from the committed one - and
installs nothing: `make train-check` runs the package's tests with the trained models, then a blind A/B of the trained
voice against the shipped one in the voice lab, served locally (both with the shipped G2P; each of the twelve voices
speaks the text, of nine, where the two voices' parameter frames differ most, aligned by dynamic time warping, with three
repeats - fifteen forced choices, finished early after six Same answers in a row), and reports the listener's win
rate for the trained voice with its interval and sign test and a recommendation (no audible difference when at most a
fifth of the answers chose a voice); `make train-install` installs the trained modules
that differ (`make train-install-voice` and `train-install-g2p`, one).

The first run of this flow showed both checks earning their place: the trained voice ran 2% longer on one test sentence,
past a duration bound the shipped voice had met by 0.02 seconds (the bound was widened), and the G2P's context network
did not reproduce the committed module - the G2P network itself did, checkpoint for checkpoint. The committed module
predated version 1.6.5's reading fixes ("No." ends a sentence only before a number, an en dash between numbers is "to",
titles spelled out), which changed the context labels the books give through the front end; that release's check had
retrained and gated the new network but kept the module. The run reproduced that check's network exactly - the regression
set's context sentences 53 of 54 (51 before: "a minute amount", "spoke Polish"), 38 of 519,548 book words pronounced
differently, all heteronyms - and version 1.6.8 installs it, so `make train` reproduces both modules again. And its A/B
was thirty Same answers: a retrain of an unchanged recipe is, by ear, the shipped voice (its panel scores within noise -
UTMOS 4.131 against 4.146), so the A/B is a retrain's guardrail against a bad run, and the judge of a recipe change.

### 10.2 Gates and provenance

A retrain never silently replaces what ships:

- **The voice gate** compares the new voice with the *shipped* model, spoken as the package speaks it: mean UTMOS
  within 0.05, WER within 1 point, and speaker similarity to the shipped model's voices at least 0.85 (to the new
  teacher's, while the voice was distilled). (It first compared the student with its own teacher, so a better teacher -
  the first from-scratch run's, 4.187 against 4.144 - failed an equal student.)
- **The G2P check** passes a module identical to the committed one below its comment header; otherwise it requires the
  regression set's minimums, no kind more than 2 cases below the committed module (the probes aside - Section 13.3 -
  and, since Section 9.13, the context set),
  and the book measures within the recipe's tolerances - and it keeps the committed module either way.
- **The held-out gate** of Section 9.5, and the relabeling's reproduction.
- **The install** is its own step, after the gates, the listening, and the package's tests with the trained models
  (`make train-check`): `make train-install`.
- **Provenance.** The packaged voice module records the commit it was trained from (and whether the tree was clean),
  the SHA-256 of the recipe and of the training data, and the gate's scores; picovox 1.0.1's names commit dddc189,
  clean, with UTMOS 4.1667, WER 1.1078%, and similarity 0.9784.
- **Power.** On a laptop, `make train` first checks the power adapter: under about 90 W an M3 Max cannot hold the GPU
  at full speed and charge the battery (Section 11.3).

### 10.3 Pinned texts

The training reads 133 Project Gutenberg texts (the heteronym labels' 132 books and the distillation's 22). Project
Gutenberg revises its books in place and keeps no old revisions; it revised *Crime and Punishment* (pg2554) on
2026-10-16, mid-project, which moved the heteronym labels by one example and changed the retrained context network.
So the texts are pinned: `train/data/books.json` records each text's source, the SHA-256 and size of its bytes, the date
pinned, its Gutenberg revision, and a byte-identical Wayback Machine capture where one exists (50 of 133). A text that
does not match its pin fails the stage, naming the book and both hashes. The pinned texts are also published as one
deterministic archive, the fetch's first source
([training-books-v1.tar.xz](https://craigahobbs.github.io/picovox/books/training-books-v1.tar.xz), 133 texts, 24.7 MB).

With the pins, the heteronym labels reproduce the shipped labels byte for byte (27,461 examples), the distillation's
book inputs match the first run's token for token (254,166 items, in order), and the G2P chain, retrained from scratch
inside the second full `make train`, reproduced `lib/models/g2pModel.js` byte for byte. Exporting and packaging the
shipped voice checkpoint reproduces `lib/models/voiceModel.js` byte for byte; the voice training itself runs on the GPU,
whose backpropagation is not deterministic, which is why the voice gate compares quality rather than bytes.

### 10.4 Two from-scratch runs

| Run | Commit | Critical path | Teacher (UTMOS / WER) | Student (UTMOS / WER / similarity) | Shipped as |
| --- | --- | --- | --- | --- | --- |
| First | d56063e (2026-10-16) | 113.7 min, 60 W adapter | 4.187 / 2.11% | 4.123 / 1.61% / 0.969 | picovox 1.0.0 |
| Second | dddc189 (2026-10-17) | 71.2 min, 94 W | 4.189 / 1.56% | 4.167 / 1.11% / 0.978 | picovox 1.0.1 |

Both students passed the gate against the model they replaced (the first against the first distillation's s80 of
Section 8: UTMOS 4.130, WER 1.71%). The second run's shorter time is Section 11's subject.


## 11. Training speed

### 11.1 Profiling the training step

A first profiling pass made a training step **1.73 times faster on fresh input shapes (0.430 to 0.249 s) and 2.07
times faster once the GPU's shape caches are warm (0.295 to 0.142 s)**, measured in interleaved A/B runs while sharing
the GPU with a live run. The largest hidden cost was not computation: on Apple's GPU (PyTorch's MPS backend), every
blocking host-to-device copy waits for the whole GPU queue to drain - we measured 130-190 ms waits - and the baseline
made about 50 such copies and 25 device reads per step, so the CPU and GPU took turns.

| Change | Step time |
| --- | --- |
| Synthesizer: a batch-vectorized glottal cycle plan, non-blocking uploads, cached constants, shared filter trigonometry | (enables the next) |
| Each step's data, crops, and cycle plans prepared ahead on a thread; losses read only when logged | -14% |
| A fused AdamW that skips non-finite steps on the GPU (no per-step gradient-norm read) | -9.5% |
| A Metal kernel for the harmonic sum (no 570 MB phase and sine tensors) | -11% |
| Metal kernels for the vocal tract's response (14 resonators fused, analytic backward) | -17% |

The optimized code computes the same thing: step-0 losses are bit-identical; over 240-step training runs the curves
differ from the baseline by less than the baseline differs from its own rerun (MPS backpropagation is
nondeterministic); the Python synthesizer still matches the browser renderer; and a run with the multi-style
settings (emotional data, adversarial critic, feature matching) matches to 4-5 significant digits on every loss.
`torch.compile` was tried first; its backward pass fails on MPS.

Two later passes, each checked the same way - bit-identical on the CPU, or a matched 2,000-step run inside the spread of
two control seeds - made teacher stage A 2.2 times faster again (a small model's stages 2-2.4 times): fixed-shape
batches (token and frame counts padded up a geometric ladder, so MPS compiles about 119 batch shapes instead of about
2,000), the critic's convolutions in bfloat16, the critic's spectrograms once per signal and the generator's pass
without the critic's weight gradients, shared STFTs between the spectral losses, two more Metal kernels (the frication
filter's magnitude, the harmonic amplitudes after the tract), and the synthesizer's cycle plan finished on the device
(no mid-step read). A third took 10-13% more off the teacher: the critic's strided convolutions' input gradient as two
stride-1 convolutions (MPS's own costs 2.8 times the forward), and the full-length spectral loss compiled. Updating the
critic only every second step did not hold: it weakened the critic and widened the formant bandwidths, the
over-smoothing the critic is there to fix. Outside the trainer, the readers' data build became 6.6 times faster when we
found it rebuilt a 1.7-second table for every utterance (Python's `setdefault` evaluates its default on every call).

A port of the trainer to Apple's MLX framework was also built: its quality matched, and in a fair A/B against the
optimized PyTorch trainer (interleaved, the same code, the same GPU load) it was 1.78x faster from a fresh start and 1.60x
warm - well short of an earlier, unfair 4x comparison against older PyTorch code under contention - with a memory
problem of its own (about 43 GB). The gain didn't justify maintaining two trainers, so the MLX port was dropped and the
PyTorch trainer kept and optimized instead.

### 11.2 The stage graph

Making each stage a target, so the CPU stages run beside the GPU stages, took the estimated critical path from about
175 minutes serial to about 118. The first full run's critical path was 113.7 minutes - readers' data 6.1, teacher A
27.5, teacher B 61.3, targets 4.0, student 8.1, polish 5.5, gate and package 1.1.

### 11.3 The machine: power and memory bandwidth

Two findings about the computer mattered more than several code changes.

**The slow mode was power.** Teacher A's step times were bimodal (about 0.078 against 0.108 s), and teacher B ran
10-45% slower than the same code had the night before. Thread priorities and deeper pipelining did nothing (0.0770
against 0.0771 s for A). Across 20 timed runs, the slow ones were exactly those with the battery charging hardest and
the system drawing least (39-45 W against 50-89 W in the fast ones): on a 45 W or 60 W adapter the power controller
caps the system to charge the battery, while a training run draws 64-87 W. An Apple 140 W adapter (which a 14-inch
MacBook Pro negotiates at about 94 W) removed it; `make train` now checks the adapter first.
On that adapter a second slow mode remained, and it is heat: about 2.5 minutes into a GPU stage drawing about 70 W,
macOS's thermal pressure rises to moderate, then heavy, the system is held near 40 W, and teacher A's step goes from
0.078 to about 0.12 s - at step about 2,000 in every run, for either seed - so the long GPU stages run throttled nearly
throughout.

**CPU work beside a GPU stage costs memory bandwidth, not cores.** On Apple's unified memory, three single-core compute
jobs beside teacher B cost nothing measurable, while three memory-bound jobs (large array copies) slowed it 53% at the
default scheduling priority, 15% at the utility QoS, and 1.3% at the background QoS. In the first run, teacher B ran
0.22-0.24 s per step beside the heteronym labels' tagging job against 0.153 alone. So the CPU stages beside the GPU run
at the utility QoS, and the G2P chain moved out of `make train` to `make train-check`: beside teacher A in the second
run it cost A about 9 minutes. It later moved back, as `make train-g2p`, so that `make train` trains both models (its
memory-bound stages after the readers' data build).

### 11.4 Ideas from the NanoGPT speedrun

The modded-nanogpt speedrun cut the time to train a GPT-2-small language model to a target loss more than sixtyfold,
largely by convergence improvements - the Muon optimizer, and learning-rate schedules that hold the rate constant and
cool it down at the end. Its record-to-record gains don't transfer by default to a small speech model driving a
synthesizer, so we screened the candidates, judging each by the **final student's panel scores** against two control
seeds (validation loss for screening only), and each speed change by interleaved timings on a quiet machine at full
power:

| Idea | Where | Result | Decision |
| --- | --- | --- | --- |
| Muon on the hidden matrices + warmup-stable-decay (WSD: constant, the last 25% cooled down by 1 - sqrt) | student | validation 0.0317 (two seeds) against the controls' 0.0333-0.0335; at 12,000 steps equal to the controls' 20,000 | **shipped**, 12,000 steps |
| The same | student, through the panel | 20K: 4.172 / 1.11% / 0.977 and 4.146 / 1.11% / 0.974; 12K: 4.147 / 1.11% / 0.974 - against the controls' 4.124 / 1.61% / 0.969 and 4.133 / 1.26% / 0.969 | |
| Teacher B length, WSD trunk with cooldown branches at 10K, 12K, 15K, 20K | teacher B | students 4.161, 4.136, 4.140, 4.138 UTMOS - no trend with length | **shipped**, 10,000 steps (was 20,000 cosine) |
| End to end: B 10K WSD + the 12K Muon/WSD student | the whole chain | 4.161 / 1.16% / 0.975 and 4.187 / 1.51% / 0.972 against the shipped recipe's 4.124 / 1.61% / 0.969 and 4.139 / 1.31% / 0.967 | **shipped** |
| A 16-channel critic (32 before) | teacher B, polish | B -20% per step; students 4.166 / 1.11% / 0.975 and 4.147 / 1.21% / 0.978 | **shipped** |
| A lean gradient clip (one norm, applied inside fused AdamW) | teachers | A -4.4% per step, B -2.3%; the student no faster | **shipped** for the teachers |
| Muon | teacher A | validation 2.038 at 5K against 2.069 and 2.066 (about 10 times the seed spread) - but its students 4.094 / 1.46% and 4.135 / 1.46%, below the AdamW teacher's 4.161 and 4.187 | rejected |
| Muon | teacher B | validation at 3K 1.995 and 1.994 against 1.997-2.001 - about the spread | not adopted |
| Batch 96, 10K steps | student | validation 0.0342, worse | rejected |
| Zero-initialized residual projections | teacher A | no effect | rejected |
| Weight EMA | student | -0.0001 validation at the end - too small | not adopted |
| Short crops early in A | teacher A | quality inside the spread at 5K; those steps -20% | measured, not adopted |

Teacher A's Muon is the lesson of Section 7.3 again: a clearly better validation loss gave a worse voice. The decision
belongs to the final student, heard through the panel, not to the loss of an intermediate model.

### 11.5 From 114 to 71 minutes

| Stage | First run (60 W) | Second run (94 W) | What changed |
| --- | --- | --- | --- |
| Readers' data | 6.1 | 7.3 | |
| Teacher A | 27.5 | 28.6 | the lean clip, but the G2P chain beside it (about +9) |
| Teacher B | 61.3 | 20.4 | 10,000 WSD steps (was 20,000), the 16-channel critic, the lean clip, full power |
| Targets | 4.0 | 3.6 | |
| Student | 8.1 | 4.9 | 12,000 Muon/WSD steps (was 20,000) |
| Polish | 5.5 | 4.4 | the 16-channel critic |
| Gate and package | 1.1 | 2.0 | |
| **Critical path** | **113.7** | **71.2** | |

The two runs differ in power as well as recipe, so the table attributes the time only roughly. Without the G2P chain
beside it, teacher A should take about 19 minutes (from its quiet step time), and `make train` about 62 - an estimate;
that run has not yet been made.


## 12. The package and its showcase

### 12.1 picovox

The package is [picovox on npm](https://www.npmjs.com/package/picovox) - 1.0.0 and 1.0.1 were both published on
2026-10-17 (UTC), and 1.0.2, with the steadier context network (Section 9.9), on 2026-10-19. It is ESM-only, runs in
current browsers and in Node 22 or later, and has no dependencies:

| API | |
| --- | --- |
| `synthesize(text, options)` | a Promise of `{samples, sampleRate}` |
| `stream(text, options)` | an async iterable of sample blocks, a sentence and a fraction of a second at a time; concatenated, exactly `synthesize`'s samples |
| `speak(text, options)` | Web Audio playback in a browser, `{stop(), finished}` |
| `voices()` | the twelve voices - male and female, and the ten designed voices (1.3.0) |
| `styles()` | the eleven speaking styles - neutral, angry, happy, sad, fearful, disgusted, whisper, soft, shouting (1.4.0), dialogue (1.5.0), and exclaim (1.6.1) |
| `toWav(samples, sampleRate)` | a 16-bit WAV file |

The options are the voice, the speaking style (or `'auto'`, expressive reading - Section 12.7), the speaking rate
(0.5-2), the noise seed, and the sample rate (24 kHz by default); the output is bit-for-bit deterministic in browsers
and Node. The package's audio is bit-identical to the
audiobook player's own synthesis path, from which it was extracted (76 cases). Version 1.6.1's tarball holds 22 files,
774,472 bytes compressed and 1,211,095 unpacked; its two generated model modules are 419,475 bytes (the G2P and context
networks, 316 KB gzipped) and 554,315 bytes (the voice, 385 KB gzipped), the rest is code and the README. "About a megabyte"
is the package as downloaded: this version's 774 KB grew to 1,002 KB by version 2.0.10, with the larger pronunciation
network of Section 9.13.

### 12.2 Speed and streaming

On an M3 Max in Node, the voice network runs about 127 times faster than real time, the renderer about 97 times, and
synthesis end to end (network and rendering, 24 kHz) about 55 times (in 1.0.2, 94, 65, and 40 - Section 12.4's
changes for phones without a JIT help with one too); loading both networks takes about 0.1 s, and `stream` yields the first speech in
about 70 ms. Three changes made it so. The voice network streams: its decoder (per-frame layers and short
convolutions, no attention) runs a chunk at a time, each layer only half a kernel ahead of the one above, so speech
starts after the first third of a second of frames instead of the whole sentence - with frames bit-identical to the
whole-sentence decode. Rendering at 24 kHz instead of 44.1 kHz halves the renderer's cost (UTMOS within 0.02). And
the renderer and the network's linear layers were made 1.4 and 1.4-1.65 times faster with sample-for-sample identical
output.

### 12.3 On a phone

Device diagnostics from an iPhone (a startup timeline posted from the page) showed synthesis there about 4 times slower
than real time with the teacher-sized model at 44.1 kHz (a 9-word sentence: G2P 0.8 s, voice network 4.9 s, rendering
7.4 s), and three parallel workers each running 3 times slower than one - Safari gives a page about one core's worth
there. The distilled student, 24 kHz rendering, one worker on iPhones, and the speedups above brought it to **about 1.18
times real time**, measured in Safari on an iPhone with the 1.0.0 voice (1.0.1's has the same architecture and size) -
fast enough for continuous playback, with little margin. These diagnostics were served over plain http from the laptop
(to post the timeline back, which Safari blocks from an https page), so Safari ran them without a JIT (Section 12.4).
The player's playback had to change too: iOS muted Web Audio while a keep-alive media element held the audio session, so
the speech plays through the media element; a late block now delays the rest of its sentence instead of being dropped
(on a device slower than real time every block after the first underrun had been dropped, so the clock ran in silence);
and a streaming sentence starts only once its synthesized audio covers playing it through at the measured synthesis
speed, so a slow device pauses between sentences rather than mid-word.

### 12.4 Without a JIT

The iPhone's speed puzzled us: a phone CPU is a few times slower than an M3 Max, not thirty. A performance lab
(`tools/perf/`) - a backend on the laptop serving the repository to the phone over the local network, the page polling
it for commands (timings of each pipeline stage in a worker, as the player runs them) and posting the results back -
found why. A fixed arithmetic loop took about 93 ms on the phone and 1 ms on the laptop, and never got faster when
repeated: Safari ran JavaScript without a JIT, interpreting every operation (not Lockdown Mode - WebAssembly ran, though
interpreted too, about 3 times JavaScript's speed, which we did not pursue). Built-in functions ran at native speed
(`Math.cos` was only 4 times slower than the laptop's), so the cost was the number of JavaScript operations per second
of audio. Node without its JIT (`node --jitless`) ran the pipeline within 20% of the phone, so changes were made against
it and checked on the phone:

- **Voicing from tables.** Each output sample summed about 95 harmonics, twice (the two frames it falls between) -
  about 1,900 operations a sample. A frame's voicing is one period of a waveform of the glottal phase, so it is now
  computed once per frame by an inverse FFT (two frames at once, as the real and imaginary parts; about 8 points per
  harmonic) and read at the phase with cubic interpolation: within 4e-5 of the summed voicing (SNR 96-99 dB on speech -
  4 points per harmonic gave 78 dB but exceeded the renderer's 1e-4 parity test against the training synthesizer).
- **A radix-4 FFT**, 1.7 times faster interpreted, for the noise filtering's two FFTs per 128-sample hop.
- **The noise filters' gains** from squared magnitudes as cosine polynomials, the per-sample noise draws inline, and the
  buffers read directly - the noise sample for sample as before.
- **The network**, bit-identical: the decoder's input layer once per token, attention four keys at a time, and the
  convolution's taps summed in locals.
- **Two workers.** The network and the renderer now take about equal time, so they run at once in two workers - the
  package exports the two halves (`sentenceFrames`, `createSentenceRenderer`), and the player runs a render worker
  beside each synthesis worker, which streams it frame chunks as the network makes them. Two such pipelines at once
  (four workers) gave 3.7 times real time in all, but each sentence slower; the player uses one.

| On an iPhone without a JIT | 1.0.2 | 1.1.0 | 1.2.0 |
| --- | --- | --- | --- |
| Voice network | 3.6x real time | 4.1x | 5.4x |
| Renderer | 2.1x | 3.8x | 4.6x |
| Synthesis, one worker | 1.4x | 2.0x | 2.6x |
| Synthesis, network and renderer in two workers (warm - the texts three times) | - | 2.9x | 3.1-3.4x |

Version 1.2.0 adds two things. The renderer's voicing tables became 4 points a harmonic with cubic B-spline
interpolation (each harmonic divided by the B-spline's response, sinc^4, before the table's inverse FFT, so the
interpolation passes it unchanged): more accurate than 1.1.0's 8 points and Catmull-Rom (SNR 105-110 dB against the
summed harmonics, against 96-99) with half the table FFTs; the noise's inverse FFT became a real transform (half the
spectrum, a half-size FFT), and the noise draws and gains a little cheaper - the renderer 1.2 times faster. And the
voice is the d64 student (Section 8): the network 1.24 times faster. With the two apart in workers, the slower one
sets the speed, so neither alone moved the pipeline much (with only the renderer faster, it was 3.0x).

**Why there was no JIT.** The lab serves its page over plain http, from the laptop on the local network, and that is the
cause: **Safari on the iPhone runs JavaScript without a JIT on a page served over plain http, and with one over https.**
The player's worker runs the lab's fixed loop in 4 ms on its https site and in 103 ms served over plain http from the
laptop (iOS 18.7, Safari 27, in the same hour; its posted log names the device), and the lab's own bench over http takes
about 100 ms on the page and in a worker. This is documented nowhere we found - pages tried on a phone over local http
are usually unminified development builds, which take the blame for being slow. So the table above, and Section 12.3,
measured the interpreted case - Safari over http, and in Lockdown Mode (which disables the JIT) - not what the player's
https visitors get. The changes still count: they made synthesis faster with a JIT too (Section 12.2), with the audio
unchanged. How much faster than real time an iPhone runs with its JIT was not measured; the lab must serve https for
that.

In the player, five minutes of a book played through with no stall. Two things measured did not make it: the noise
filtering at half the overlap (the renderer 1.4 times faster, but the noise itself changed - SNR 25-31 dB against the
current filtering - and the network is the bottleneck once the two run apart), and two whole-sentence workers instead of
a pipeline (1.6 times one worker in all, each sentence slower). Unlike Section 12.3's earlier measurement, an iPhone in
Safari 27 ran two workers at nearly twice one's speed and four at about 2.4 times, so the player's one worker on iPhones
is now one pipeline of two.

**The larger G2P, and a second interpreter (November 2026).** Picovox 2.0.4's G2P network (128 units, Section 9.13) is
1.8 times 2.0.3's arithmetic, and without a JIT a word not yet pronounced took as much longer: a 23-word sentence's words
1.29 s, from 0.74 s - a second before a text's first speech. So the playback pipeline was profiled again without a JIT,
in two interpreters: Node's (`node --jitless`), and JavaScriptCore's - Safari's own engine, which macOS ships as a shell
(`jsc --useJIT=false`: the phone's interpreter itself - the lab's fixed loop takes 111 ms in it, the iPhone's 93 to 103;
`tools/perf/speed.js --jsc`). Timed operation by operation, the two agree on what costs: an array read or write about 10
ns, arithmetic on locals 2 to 3 ns an operation, a built-in's call about 12 ns (in JavaScriptCore a typed array's
`length`, 26 ns). So the kernels were rewritten to read less - each product's operands from locals, an array's element
once - with every sum in its old order, so the outputs are identical, bit for bit (the G2P's pronunciations of 40,666
words in every reading with its heads' decisions, the front end's phones, the voice network's 53,338 frames of the
panel's texts, and 6.6 million samples of audio at two rates, by their hashes):

- **The G2P's matrix-vector product**, a row at a time (a matrix read and a vector read per product), is sixteen columns
  at a time down the rows, the vector's sixteen values in locals: 24 ns a product to 12 in JavaScriptCore, 27 to 15 in
  Node. The attention's keys, the combine layer, and the scores go through the same kernel (the attention's weights
  transposed at load, the combine layer's split in its two halves). The G2P is now 95% that kernel.
- **The voice network's linear layer**, one output over four rows at a time (a read and a quarter per product), is
  three outputs over four rows, four columns a pass - 28 reads for 48 products.
- **The FFT** does two radix-4 passes at once - sixteen points in locals, the first pass's four butterflies and the
  second's - with half the reads and writes: a 256-point transform 82 microseconds to 62 in JavaScriptCore, 85 to 74
  in Node (its butterflies share their temporaries: an interpreter's locals past its first hundred or so are slower).
- **The noise filter** takes the tract's 13 poles eight at a time in locals (padded to 16 with poles whose factor is
  one) in place of three reads a pole and bin; reads each bin's values once; and divides by its size - a power of two -
  as a product. The per-sample loop keeps its state in locals (a closure's variables are slower), the voicing tables'
  prefilter is kept by size, and loops no longer read a typed array's length each pass.

| Without a JIT, an M3 Max (25 s of audio) | JavaScriptCore, 2.0.4 | Now | Node, 2.0.4 | Now |
| --- | --- | --- | --- | --- |
| The texts' 65 words, each new (the G2P) | 4.03 s | **1.99 s** | 4.66 s | **2.46 s** |
| Voice network | 4.9x real time | **6.2x** | 4.5x | **5.5x** |
| Renderer | 4.0x | **5.1x** | 4.2x | **4.5x** |
| Both, one thread | 2.20x | **2.82x** | 2.17x | **2.49x** |

The 23-word sentence's words take 0.70 s (2.0.3's 0.74 s), and with a JIT a new word 1.7 ms (2.0.4's 2.9 ms, 2.0.3's
1.6 ms). With their JITs, over 49 s of audio: Node runs the network in 0.31 s (0.36 s) and the renderer as before (0.40
s); JavaScriptCore the G2P's words in 86 ms (131 ms), the renderer as before (0.35 s), and the network in 0.20 s, from
0.18 s - the one cost. Compiled, JavaScriptCore runs the blocked layer slower whatever its block, so the block was
chosen by measurement (eleven shapes, each with identical frames):

| The linear layer's block (rows by outputs; its running sums) | JavaScriptCore, no JIT | With its JIT (49 s) | Node, no JIT |
| --- | --- | --- | --- |
| One output over four rows, eight columns a pass (2.0.4's; 16) | 4.8x real time | 176 ms | 4.5x |
| Two by two (16) | 4.8x | 190 ms | 4.6x |
| Three by two, two by three (24) | 5.3x | 199 ms | 4.9x, 5.0x |
| Three by three (36) | 5.8x | 189 ms | 5.3x |
| **Four by three (48)** | **6.3x** | **201 ms** | **5.6x** |
| Four by four (64) | 6.2x | 215 ms | 5.2x |

Four by four - the first tried, and the fewest reads - is no faster interpreted than four by three and the slowest
compiled; and the compiled cost is not the sums outnumbering the processor's 32 floating-point registers, as first
supposed (16 sums cost 8%, 36 cost 7%, 24 cost 13%). Four by three stays: without a JIT the pipeline is three times real
time, with one a hundred. Three more things measured did not make it: plain arrays in place of
typed arrays (JavaScriptCore's interpreter reads them 5% to 14% faster, but its JIT runs the kernels up to twice as
slowly), the tract's poles for four harmonics at a time (under 1.5% of the renderer, for 70 lines), and a mirror index
computed from the FFT size - a double, `2 ** n` - which JavaScriptCore's JIT indexes arrays with eight times as
slowly (the renderer a third slower with its JIT, though faster without: every change is timed both ways).

### 12.5 picovox 1.0.1's voice

| Voice (panel, scored against the second run's teacher) | UTMOS | WER | Similarity |
| --- | --- | --- | --- |
| picovox 1.0.0 | 4.124 | 1.61% | 0.937 |
| **picovox 1.0.1** | **4.167** | **1.11%** | **0.978** |
| The teacher (965,803 parameters) | 4.189 | 1.56% | 1 |

The new voice has the same architecture, size (349,547 parameters, 433 KB gzipped), and speed (the network 79 times real
time, old and new alike, in the gate's own measurement); it comes from the second from-scratch run (Section 10.4), with
the voice data pronounced by the corrected G2P (Section 9.8). Version 1.0.1 also ships the corrected G2P with the lead
fix and the spelled-out month and day abbreviations; 1.0.2 changes only the context network (Section 9.9).

### 12.6 PicoShelf

[PicoShelf](https://craigahobbs.github.io/picoshelf/) - every public-domain book, read aloud in the browser - is the
audiobook player that motivated the work, now a site of its own built on the published package. It reads books from
Standard Ebooks (EPUB, fetched in byte ranges) and Project Gutenberg (plain text), with a 2,097-book catalog published
as static JSON. Synthesis runs in a Web Worker through the package's own pipeline and sentence splitting, so the app
and the package share one implementation (its audio bit-identical to its earlier worker path, and its sentence splits
identical on 12 books' 95,924 units). It prepares the first sentences' audio when a book opens, so Play starts
from audio already synthesized. Positions are kept as character offsets into the book's text, so the player can skip
by time, jump to chapters, bookmark, and resume after a reload without having synthesized the audio in between. A
static site cannot resolve a bare `import 'picovox'`, so PicoShelf commits a copy of the installed package (pinned to
1.0.x).

**Packaging models as generated JavaScript.** Each network ships as a generated JavaScript module: a small manifest and
the packed weights as base64, decoded (and decompressed with the built-in `DecompressionStream`, which browsers and
Node both provide) by one loader - so the same `import` works in Node, the page, and the worker, with no `fetch` or
file-system code. General-purpose compression barely helps quantized weights: deflate shrinks the 8-bit voices by
only 3-5% (the shipped voice's payload by 3.3%), because quantized weights look random. Base64 adds 33% raw but about
1% after the HTTP compression that static hosts apply to JavaScript. Size reductions must therefore come from fewer
parameters and fewer bits per weight - distillation (Section 8) and fewer bits for both networks (Section 13.8).

### 12.7 Expressive reading: style `'auto'`, and a dead end

A narrator does not read a novel in one voice. Style `'auto'` (1.5.0) reads by the text's structure: its quotations
(lib/sentences.js `quoteSpans` - double quotation marks, curly or straight, a speech left open across paragraphs
followed into the next) in a *dialogue beat*, a quoted sentence ending in "!" in a livelier *exclamation beat*
(1.6.1), and each paragraph as one arc (the *paragraph beat*). Every choice
follows the text, never chance, so the reading is deterministic, and without `'auto'` the audio is unchanged, bit for
bit.

**The beats.** The dialogue style is a mild lift of the voice - pitch +7%, pace +5%, a little pressed and 1 dB louder;
each paragraph's first sentence is lifted (pitch +8%, 2 dB), its pitch settles to -4% by its last sentence, which is
7% slower. Both were chosen by one listener in A/B listening (Pride and Prejudice's first chapter for the dialogue beat,
Moby-Dick's for the paragraph beat - six paragraphs of narration, where a subtler and a stronger arc were both
preferred to the flat reading, the stronger slightly). The panel can't hear monotony - it scores sentences - but it
guards the voice: in four voices the dialogue style's UTMOS is within 0.04 of neutral's (4.13-4.31), its word error
rate unchanged (0.6-1.5%). The paragraph beat was removed in 2.0.2. On 2.0's voices a blind A/B - passages of six books
in eight voices, the dialogue beat on in both - heard no difference (Same in 8 of 9 trials), while across a whole book
its listener heard the sentence-to-sentence steps in pitch as the voice changing for no reason; style `'auto'` is the
dialogue and exclamation beats.

**The exclamation beat.** The voice model already marks an exclamation, but only by pitch: across twelve lines in four
voices, a sentence ending in "!" is 0.5-1.4 semitones higher than the same sentence ending in ".", yet no louder (at
most 0.3 dB) and no wider in pitch (its range 0.0-0.8 semitones narrower). So the beat adds energy rather than height:
the exclaim style is 3 dB louder, a little more pressed (3 dB of press), pitch +9% and its range 20% wider (each frame's
pitch moved from the sentence's mean in log scale - transforms.js `pitchRange`, the sentence's frames gathered first),
and 6% quicker. One listener preferred it to the 1.6.0 reading on Treasure Island's "The Last of the Blind Man", a
mild and a stronger version (a 40% wider range, 5 dB) both, and chose the mild: on the panel, read over whole texts,
the strong version cost the bright voices most (Amy's UTMOS 0.27, Kate's 0.21), the mild one at most 0.13, every word
error rate at most 2.1%. It is not shouting - the shouting style is strained (10 dB of press) and high, the right voice
only for a real shout, which no classifier could find (below); the exclamation beat is the right voice for nearly
every "!".

**A dead end: choosing a quotation's emotion.** The plan was a third layer - a small network reading a quotation angry,
shouting, or fearful where it was confident. A 27-billion-parameter chat model (qwen3.8, run locally by Ollama, its
answer constrained to the four styles, its probabilities from the answer's log-probabilities) labeled 24,119 quotations
of the 132 pinned books' 236,598, sampled by part (exclamations with a high-energy word nearby, other exclamations,
plain quotations - each weighted back to the books' mix); on 300 hand-labeled quotations its average precision for
styled against neutral is 0.86 (chance 0.19). A wrong style is worse than none, so the goal was precision, not recall:
each style's threshold had to show a one-sided 95% lower bound (Wilson's, at the weights' effective count) of 95%
precision over every label held out once (five folds), at the books' mix. Nothing reached it:

| Classifier | Hand-set AP | Best 95% bound - shouting / angry / fearful |
| --- | --- | --- |
| The student - a hashed word table (4,096 x 16) over the quotation, its attribution, and its context, mean and max, eight cues, a 32-unit layer; 69,028 parameters, 93 KB, the table pretrained on the attributions' words | 0.58 | none above 0.5 |
| ... the attribution taken from the next sentence ('"Help!" he screamed.' - the splitter ends a sentence at the exclamation) | 0.64 | 0.92 / 0.06 / 0.33 |
| A linear classifier on a 4-billion-parameter embedding model's vectors (qwen3-embedding, 2,560 dimensions) | 0.78 | 0.93 / 0.74 / 0.83 |
| A 256-unit MLP on the same vectors | 0.77 | 0.91 / 0.74 / 0.89 |

The embedding probes are a ceiling on any small student that imitates a large encoder, and even they fall short - so
the network was dropped, with its training and labels (1.6.0; style `'auto'` is the two beats, its audio unchanged).
Two observations. Shouting came closest because it is signaled on the surface (*he shouted*, *roared the captain*);
anger and fear live in what a line means, which a bag of words can't read. And the gate measures agreement with the
teacher, whose own errors cap it: among the student's top shouting picks, the teacher called "Bravo!" *shouted
Charles* and "The paper! Of course!" *yelled Holmes* neutral. A punctuation rule is no substitute: 81% of the
quotations ending in "!" are neutral by the teacher, 7% shouted.


## 13. Training on synthetic speech

Through version 1.6 both networks learned from human recordings, and from those recordings' tools: the voice's phone
durations came from LibriTTSLabel's forced alignments of LibriTTS-R, the G2P's heteronym evidence from the same
alignments (Sections 9.4 and 9.5), and the emotional styles from CREMA-D's actors. Neither network could improve past
its corpora and their aligner. Version 2.0 replaces all three: `make train` generates its own training speech from a
local text-to-speech model and measures it with its own tools, and both networks train from that speech alone.

### 13.1 A pilot and its control

Before the switch, one pilot and one control tested whether a TTS model's speech helps. The pilot added twelve voices of
Gradium's Phonon (a local TTS model served by Ollama; Apache 2.0) - 9.3 hours of book sentences - to the 237 readers'
56 hours; the control trained the same recipe on the readers alone. Each ran the full `make train` voice chain against
the shipped model:

| Run | Training speech | Student UTMOS | Student WER |
| --- | --- | --- | --- |
| The shipped model (1.6.8) | the readers and CREMA-D | 4.131 | 1.36% |
| Control - the same recipe retrained | the readers and CREMA-D | 4.136 | 1.56% |
| Pilot - Phonon's twelve voices added | the readers, CREMA-D, and 9.3 h of Phonon | 4.151 | 0.96% |

The control matched the shipped model, as the retrain of Section 10.1 had. The pilot's gains, small but on the right
side of both measures, came from the synthetic speech. The pilot's voices still sounded like the shipped ones: each
shipped voice was a blend of the readers' rows, which the pilot left as they were, so the new speakers added little but
pronunciation. A voice that sounds like a TTS model's voice has to be trained on that voice alone, so 2.0 trains on
the synthetic speech only.

### 13.2 The training speech

`picovox_train/tts.py` makes the corpus from the recipe's `tts` section: the engine (an Ollama URL, the model, and its
digest - the pin), a TTS voice for each of the package's twelve voice keys, and the hours per voice (4).

- **The texts.** Book sentences from the pinned books, first passed through the package's own front end (Section 9), so
  the engine speaks exactly the words the tokens spell - numbers, abbreviations, and dashes already read out. The panel
  texts and the listening samples' texts are excluded.
- **The heteronyms first.** Coverage quotas fill first, rarest word first: 200 sentences for each of the context gate's
  words (read, lives), 24 for each context network word, and 12 for each other measured word. A random fill from the
  distillation's books makes up the rest of the hours.
- **Stable under change.** Each clip's voice and split (5% test, 5% validation) come from a hash of its text, and its id
  from a hash of the voice and the text, so a larger corpus or a changed selection adds clips without regenerating the
  ones it keeps. The engine is not deterministic, so the clips are generated once and cached
  (`downloads/tts/<model>-<digest>/`; `make clean` keeps them).
- **Measured with our own tools.** Each clip is force-aligned to its tokens by CTC with a wav2vec2 phoneme recognizer
  (`facebook/wav2vec2-lv-60-espeak-cv-ft`, the model that aligned CREMA-D before) and checked: its greedy phones against
  the expected phones (an error rate above 0.35 is garbled), a truncated ending, and clipping. Only 21 of 29,475 clips
  failed, all garbled.

Phonon speaks at about 40-78 times real time on the M3 Max's GPU. The corpus - 29,475 clips, 46.1 hours, about 4 hours a
voice - took about an hour of the GPU to generate and 26 minutes to align, once. On the listener panel the training speech itself scores
UTMOS 4.43 on its held-out book sentences (16 per voice) and a Whisper word error rate of 4.2% (the books' archaic words
and names, which the panel texts avoid, cost Whisper more than any voice does). Section 3.2's human readers score
3.8-4.4 on the same measure.

### 13.3 Heteronyms measured in synthetic speech

The G2P's heteronym evidence (Sections 9.4 and 9.5) came from the human readers' alignments: which reading of "lead",
"live", or "close" each reader said. In 2.0 it comes from the training speech, measured by `picovox_train/measure.py`.
Each heteronym token's two readings are classed by how they differ, and each class has its own measure:

- **strong** - a full vowel or consonant differs (lead, live, wind): the recognizer's CTC vote, the likelihood of each
  reading's phones over the token's aligned audio, with a margin;
- **voicing** - S against Z only (close, use, house): the same vote, with strict voicing tokens;
- **weak** and **merger** - a reduced against a full vowel, or vowels the recognizer merges: the vowels' formants
  against each voice's own vowel space;
- **stress** - stress alone (conduct, insult): not measured.

Each measure is checked before it is trusted. The controls are words with one pronunciation, scored against a reading
with one phone swapped, and a measure is used only if at most 3% of 100 or more control votes choose the swap. The CTC
vote erred on 6 of 882 controls (0.7%) and the voicing vote on 6 of 866 (0.7%); both are used. The formants erred on 54
of 568 (9.5%) and are not used, so the weak and merger classes go unmeasured, like stress. Of the 23,346 heteronym
tokens measured, the strong and voicing votes judge 8,897.

**Relabeling.** A word is relabeled - its dictionary's first pronunciation replaced by what the voices say - when the
majority reading is significant (a Wilson 95% lower bound above one half) in votes from at least 3 books. The book is the
independent unit, not the voice, since the twelve voices share one engine. Function words, names (words the books
capitalize), and the context network's words are never relabeled: names would teach the network spellings it cannot
see, and the context network reads its own words from context. A committed word the corpus cannot judge (its class
unmeasured, or too few votes) keeps its earlier evidence, marked kept. The result is 98 words: 43 by the CTC vote, 7 by
the voicing vote, and 48 kept from 1.6's 56. Two of 1.6's words were dropped ("getting", "paths"), and 44 are new.

**The context labels.** The context network's aligned examples now come from the training speech, held out by book (two
held-out books, and the cross-validation's folds by book, not by speaker). The TTS model is a fallible reader: it read
"feet of lead" with the verb's vowel, and its readings disagree with the curated collocations on 11 of their 21 tokens.
So the curated words (the context network's own) learn from their seeds, collocations, and hand-written mappings, and
the training speech teaches only the noun/verb families and the gate's two words. The labels: 129 ambiguous words, 810
validated mappings, 54,731 examples.

**The G2P's result.** The first retrains failed the regression set's context sentences (36, then 44 of 54, against
the committed module's 53), and three faults the human evidence had hidden came out:

- **Too many context words.** With no measure of stress, admitting every noun/verb stress pair as a context word gave
  the network 129 words (1.6 had 47) at the same 48K parameters, and the curated words lost to them. A stress word
  is now a context word only if its less common reading has at least 16 examples in the books: 86 words.
- **Contradicting labels.** A book token a collocation decides also got a part-of-speech label, sometimes the other
  reading - "minute" had 62, mostly "a minute amount" tagged as the noun. A collocation now decides its token alone,
  as it already did in the aligned speech.
- **Thin words.** The books rarely put "speak" before "Polish", or a plural noun before the verb "contract", and the
  silver labels are full of "to polish". Varied hand-labeled seed sentences give those readings, and a seeded reading
  always counts as common: the verb "subject", 59 examples beside 2,965 nouns, otherwise fell under the 2% share an
  alternate reading needs.

A larger context network (79K parameters) and doubled training steps did not help; the network's size is unchanged.

| G2P | Context set | Default set | Names | Book error | Top-10K wrong | Fresh probes |
| --- | --- | --- | --- | --- | --- | --- |
| 1.6.8 (the human readers' evidence) | 53/54 | 52/52 | 80/86 | 0.093% | 21 | 26/38 |
| **2.0 (the training speech's)** | **54/54** | 51/52 | 80/86 | 0.061% | 7 | **34/38** |
| 2.0.x (7 bits, GPTQ - Section 13.8; the regenerated speech) | 53/54 | 51/52 | 80/86 | **0.048%** | **4** | 32/38 |
| November 10's (the speech regenerated again; the probes' gate, below) | 54/54 | 52/52 | 80/86 | 0.049% | **3** | 29/38 |

The context set's 54 sentences are few, and its thin words flip between training seeds, so we also scored 38 fresh
sentences - both readings of polish, contract, winds, bass, minute, and invalid, none in the seeds or the set. The
committed module, which reads "She speaks Polish" as the verb, scores 26; the new one 34. Its misses are the next
G2P release's: "invalid" before a noun ("her invalid mother", whose adjective tag maps to "not valid"), "cold makes
the metal contract", "the bass swam away", and "every minute change". The cross-validated gate (read and lives, ten
folds by book) holds 86.5% against the majority reading's 50.7%.

**The corpus regenerated (November 2026).** The training speech was made again (the same model and digest, new audio -
the engine isn't deterministic), and the G2P retrained on it fell below the committed module on four seeds: probes
27-32 of 38 (mean 29.5), the context set 50-53, the top 10,000 words 11-16 wrong (7 committed). Two causes: the 6-bit
export, and the thin words. The frequent words were the export's: the reading stage's G2P, in float, has 3 of the top
10,000 wrong - as the G2P network before it - and rounding to 6 bits made 11-16. The reading stage now ends with 1,000
steps of quantization-aware training (as the context network's does), and on the same four seeds the module has 5-9
wrong (mean 7.0), book error 0.058% (0.064%), the context set 52.75 (51.25), the default set 52 of 52, and every name
the committed module gets. The probes stay at 29.75 - the thin words (Polish, the adjective minute, the verb
contract, the fish bass) are the labels', which the new speech's readings moved. (The QAT was replaced by the export's error-aware
rounding at 7 bits - Section 13.8.)

**The probes' gate (November 10).** With the speech regenerated once more, the retrained G2P failed its gate on the
probes alone: 29 of 38, against a minimum of 0.8 (31) and the committed module's 32 (no kind could be more than 2 below
it). The context network's seed alone does that. On the same labels, seeds 1-4 scored 29, 34, 32, and 29 - three
sentences wrong on every seed, eight on some - and rewording one seed sentence of 679 moved a seed's score by 4. A
minimum at the seeds' mean fails half the trainings, and a comparison with the committed module is two draws of the same
spread. So the probes' minimum is 0.7, a guard against a collapse, and the check no longer compares the probes with the
committed module's (the other kinds keep their drop of 2); on the final labels the four seeds scored 29, 33, 31, and 32,
and each passed. The three always-wrong sentences were tried with seed sentences written apart from the probes' word
pairs, twelve a reading, twelve trainings in all. The adjective minute after a linking verb was learned ("the cut was
minute" wrong on 1 training of 12, from 4 of 4). The verb contract ending a clause gained a little (1.4 of its probes
missed a training, from 2.25 - "cold makes the metal contract" still wrong on 10 of 12). The fish's bass as a sentence's
subject was a trade: "the bass swam away" wrong on 4 trainings of 8, but "the bass player arrived late", never wrong
before, on 3 - three words each side can't tell a swimmer from a player - so its sentences were withdrawn. The probes'
mean didn't move (31.25 on the final labels, from 31.0): their spread is the network's, and a label fixes its own
pattern, not the spread.

### 13.4 One speaker row per voice

The model loses its style table and its blends. Each voice key is one row of a twelve-row speaker table, `male` (row 0)
the default; the teacher has 931,619 parameters and the distilled student 282,627 (305,035 before, with 328 speaker rows
and a style table). The voices are the TTS voices as the model learned them, with no pitch, tract, or rate adjustments
of their own - only the -5 dB source shelf every voice has had since 1.6.6 (removed in Section 13.12).

Without CREMA-D the four emotions became transforms, as angry already was. Their transforms are the former emotion
embeddings' measured effects on the parameter frames - the mean change in pitch, pitch range, pulse, frication, level,
and duration over the panel texts in every voice - less the breathiness they added:

| Style | Transforms | Pace |
| --- | --- | --- |
| happy | pressed (+5), pitch x1.23, level -0.8 dB | 1 |
| sad | pitch range x0.93, pressed (+2), pitch x0.97, level -3.3 dB, frication +2.9 dB | 0.97 |
| fearful | whisper 0.15, pitch x1.23, level -2.4 dB, frication +2.9 dB | 1.1 |
| disgusted | pressed (+4.8), pitch x0.95, level -2.4 dB, frication +1.9 dB | 0.83 |

On the listener panel's texts, in the female and male voices, every style stays intelligible (Whisper's word error
rate 0.6-3.0%, whispering 2.4-3.9%), every voiced style's UTMOS is within 0.05 of neutral's but fearful's (0.08 and 0.15
below - the breathy, high voice UTMOS likes least), and every style but whisper and soft is within 4.1 dB of neutral's
loudness. Style `'auto'` (Section 12.7) keeps UTMOS within 0.04 of neutral's in all twelve voices, its word error rate
at most 2.4%.

### 13.5 Results

The voice chain ran in 83 minutes with the training speech cached (71 before - Section 11.5): the voices' data
10, teacher A 28, teacher B 25, the targets 7, the student and its polish 5 each. The student passed the gate against the
shipped model:

| Model | Parameters | Module (gzip) | UTMOS | WER | Similarity to its teacher |
| --- | --- | --- | --- | --- | --- |
| 1.6.8's model (human recordings) | 305,035 | 554 KB (385 KB) | 4.131 | 1.36% | - |
| The teacher (2.0) | 931,619 | 1,333 KB (1,003 KB) | 4.327 | 1.59% | 1 |
| **The student (2.0)** | 282,627 | 451 KB (334 KB) | **4.311** | **1.13%** | 0.983 |

Each voice, against its TTS source (the training speech's held-out book sentences; the voices on the panel texts):

| Voice | TTS voice | Sex | Median F0 | TTS UTMOS | TTS WER | Voice UTMOS | Voice WER |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `female` | Harper | female | 185 Hz | 4.47 | 3.6% | 4.38 | 0.6% |
| `sarah` | Juniper | female | 164 Hz | 4.42 | 4.0% | 4.34 | 1.2% |
| `helen` | Delia | female | 173 Hz | 4.42 | 6.1% | 4.31 | 1.2% |
| `amy` | Zoey | female | 188 Hz | 4.43 | 2.4% | 4.38 | 1.2% |
| `kate` | Hadley | female | 175 Hz | 4.50 | 3.2% | 4.41 | 1.2% |
| `grace` | Everly | female | 171 Hz | 4.44 | 3.3% | 4.28 | 0.9% |
| `male` | Trevor | male | 122 Hz | 4.40 | 3.9% | 4.27 | 1.2% |
| `james` | Miles | male | 130 Hz | 4.39 | 6.9% | 4.24 | 0.9% |
| `robert` | Preston | male | 103 Hz | 4.43 | 2.8% | 4.17 | 0.9% |
| `michael` | Micah | male | 116 Hz | 4.34 | 5.6% | 4.31 | 1.5% |
| `david` | Easton | male | 131 Hz | 4.43 | 5.8% | 4.33 | 1.5% |
| `thomas` | Russell | male | 115 Hz | 4.46 | 2.2% | 4.30 | 1.2% |

Each voice scores 0.03-0.26 below its TTS source's UTMOS (on different texts, so the comparison is loose), the
lowest-pitched voice losing the most (robert, 103 Hz: 4.43 to 4.17). In a
blind A/B (pre-rendered pairs of the shipped and the new voice, the same text, one trial per voice and three repeats,
fifteen forced choices) the listener chose the new voices in all fifteen.

### 13.6 How far the voices are from their source

On the same held-out sentences, the shipped voices score UTMOS 4.337 against Phonon's own 4.423 - two voices level
(helen, thomas), three 0.15-0.20 behind (robert, grace, james). By ear the gap is larger than UTMOS says. In blind A/B
listening against Phonon's clips (level-matched, forced choices), the listener chose Phonon in 14 of 15 trials for the
three weakest voices, and in 3 of 4 for helen and thomas, whom UTMOS rates level. The gap isn't prosody: the voice
model given Phonon's own phone durations and measured pitch (rendered as training renders) still lost 9 of 11 trials
to Phonon (2 Same), and against the voice's own prosody it was heard as the same in 4 of 5. It is in the sound itself.

Whether the synthesizer or the network limits that sound remains open. Fitting each clip's synthesizer parameters
directly to the recording (gradient descent through the differentiable synthesizer from the network's frames) halves
the spectral loss, but the fit gets there by narrowing the formant bandwidths (F1 of the male voices from 55-106 Hz to
37-73 Hz) and moving the formants frame to frame toward individual harmonics, and UTMOS scores it lower (3.93 against
4.14). The pinned wav2vec2 phoneme recognizer's features, every layer, rank the fit closer to the recording - so either
both measures reward the same artifact or UTMOS misses this too; the fit wasn't judged by ear. Measures that move
without the ear's agreement recur here: a loss on the spectrum's movement (its bands' variance and frame-to-frame
change, against the recording's) moved those measures halfway to the source, twice, and was heard as no better.

### 13.7 What the switch costs

- **A model's reading errors become the teacher's.** The TTS model's mistakes ("feet of lead") are measured as readings.
  Seeds and collocations outrank them, and relabels need three books, but a consistent error in the engine can still
  teach the G2P a wrong reading.
- **The engine is not deterministic.** A regenerated corpus is a different corpus; its relabels and context labels can
  move at the margins, so the corpus is generated once and cached, and the relabel file names the corpus it came from.
- **The dependency moves.** LibriTTS-R and its aligner are gone, but the voices now come from Phonon, whose training
  data is undocumented. The model is one line of the recipe: any Ollama speech model with distinct voices can replace
  it, and a better local model would improve both networks with no code change.
- **The style evidence is frozen.** The four emotion transforms are measurements of embeddings learned from CREMA-D,
  kept as numbers; a new emotional corpus would have to be synthetic too.


### 13.8 Quantization: 7 bits, rounded by GPTQ

Both networks' weights are integers with a scale per row - the voice's 8 bits (nearest rounding), the G2P's 6 (with
quantization-aware training, QAT) - and the G2P's rounding had just cost its frequent words (Section 13.3). Since every
retrain will meet the rounding again, the widths and the method were chosen by a study with its rules written first
(November 2026). The voice was judged against its own float network - paired renderings with fixed noise seeds of the
panel texts in the twelve voices, and 96 held-out recordings - on its frames' drift (pitch, formants, amplitudes,
durations), the audio's distances (mel-cepstral, log-spectral, wav2vec2, speaker embeddings), UTMOS and Whisper's WER
(over three noise seeds), and the recordings' spectra and pitch. A candidate passed when each drift was within the
spread between independently trained seeds' networks (a quarter of their margin above plain 8-bit's) and each quality
change's interval excluded more harm; a null control - the float network rendered with another noise seed - failed
the first rule, so each tolerance became at least the noise floor's (both verdicts were kept). The G2P was judged on
four seeds against each seed's float network, on the book error, the top 10,000 words, the regression sets, and the
words it reads differently.

The decisive change was the rounding, not the width. GPTQ (Frantar et al., 2023) rounds a row's weights one at a time
and carries each rounding error into the row's later weights through the inverse of the layer's input covariance, so
the layer's outputs on real inputs - not its weights - stay close; it runs once at export, from calibration inputs
(the voice's 256 training utterances, the G2P's 8,192 training words and its reading targets), and changes neither the
module format nor the runtime.

| G2P, four seeds | Wrong of 2.4M book words | More than its float | Release-to-release words changed | Module (gzip) |
| --- | --- | --- | --- | --- |
| Float | 1,085 | - | 156 | - |
| 6 bits, QAT (unreleased) | 1,370 | +228 | 231 | 316.5 KB |
| 6 bits, GPTQ | 1,220 | +134 | 208 | 316.5 KB |
| 7 bits, nearest | 1,157 | +72 | - | 359.8 KB |
| 7 bits, QAT | 1,113 | +25 | 183 | 359.9 KB |
| **7 bits, GPTQ - chosen** | **1,108** | **+23** (seeds +41, -4, -16, +71) | **175** | **359.8 KB** |
| 7 bits, QAT and GPTQ | 1,089 | +0 | 181 | 359.8 KB |
| 8 bits, nearest | 1,114 | +29 | 157 | 410.5 KB |
| 8 bits, GPTQ | 1,086 | +1 | 159 | 410.6 KB |

For the G2P the measure that matters most is the last but one: two float networks of different seeds already read
about 160 book words differently, so a retrain changes that many whatever the rounding; 7-bit GPTQ adds a tenth, 6-bit
QAT had added half again. QAT on top of 7-bit GPTQ bought about one book word in 100,000 for a training stage, and was
removed (the reading stage's QAT, the context network's kept).

| Voice, seed 1 against its float | Rule | UTMOS (3 noise seeds) | Pitch drift | Recordings' MCD | Payload |
| --- | --- | --- | --- | --- | --- |
| 8 bits, nearest (1.0-2.0) | pass | -0.001 | 2.7 cents | +0.04 | 326.5 KB |
| 7 bits, nearest | pass (amended) | -0.004 | 8.8 cents | +0.01 | about 293 KB |
| **7 bits, GPTQ - chosen** | **pass** | **-0.001** | **3.2 cents** | **+0.02** | **about 293 KB** |
| 6 bits, nearest | fail | -0.016 | 13.8 cents | +0.72 | about 260 KB |
| 6 bits, GPTQ | fail (durations) | -0.004 | 6.1 cents | +0.07 | about 260 KB |
| Encoder 5 bits, the rest 7, GPTQ | fail (durations) | -0.000 | - | - | - |

7-bit GPTQ passed on two more seeds (UTMOS +0.001 and +0.003, WER -0.03 and -0.04 points, the recordings' MCD -0.01
and -0.02). The voice's encoder - 59% of its weights - was the least sensitive part, but narrower encoders moved the
predicted durations beyond the seeds' spread, with or without GPTQ. QAT for the voice (a fine-tune with the rounding
in the forward pass) was dropped: the fine-tune alone, unrounded, moved the voice further than 7-bit rounding (its
recordings' MCD +0.16). Clipped scales, groups of 64 weights, and 8-bit biases and norms didn't help.

Both networks now export 7-bit GPTQ weights: the G2P 43 KB larger than its 6-bit module, the voice about 33 KB smaller
than its 8-bit one. The voice's loader (`lib/model.js`) unpacks bit-packed values, as the G2P's always has. The G2P
retrained with it (make train, November 4) was installed over its regression set's probe minimum - 32 of 38 against
33, the thin words' labels, not the rounding (the study's float seeds scored 30 on average) - for its book error
(0.048%, was 0.061%) and frequent words (4 of the top 10,000 wrong, was 7). The voice retrained with it was not: its
7-bit export matched the 8-bit ones, but the recipe's two cuts of the week before - the distillation and the shorter
stage A - had cost about 0.03 UTMOS together, and two blind A/B rounds chose the shipped voice 8 to 0 (22 Same). The first
7-bit voice installed was the one retrained with the perceptual loss (Section 13.10).

### 13.9 A measure of the gap

The listener panel's UTMOS rated two voices level with their source that blind listening heard as behind (Section
13.6), and the listener's own ear is one listener's. So the gap to the source needed a measure of its own, chosen by
rules written first. Over 480 held-out clips (40 a voice), our voices were rendered with their own timing and pitch and
with the recordings' (the sound alone), and twenty candidates - paired distances along a DTW alignment, per-voice
Frechet distances, and a classifier test, on six layers of the pinned wav2vec2 phoneme recognizer, and the ECAPA
speaker embedding and UTMOS - had to order four known cases: a second take of the engine's own clip closer to the
recording than any of our voices (every voice), each step of 8-6-5-4-bit rounding farther, stage A alone (without the
critic) farther, and the gap to the source at least three times the spread between three trained seeds.

Fourteen passed. The classifier saw our voices as different every time (about 100% accuracy) and so could not grade
them. The chosen measure, the Frechet distance on layer 12 (fd L12), had the largest gap relative to the seeds' spread:

| (the sound alone, 10 clips a voice) | fd L12 |
| --- | --- |
| A second take of the engine's clip (the floor) | 1,542 |
| Our voice, three seeds (stage A 10,000 steps) | 4,123, 4,135, 4,125 |
| Our voice, stage A 15,000 steps | 4,015 |
| Stage A alone | 5,275 |

Then a check against human judgment: spoken by the package from the same 480 texts, the shipped 2.0 voice measured
2,478 and the simpler recipe's retrained voice 2,672, the shipped voice closer in all twelve voices - as two blind A/B
rounds (8 to 0) and the panel had judged them. `picovox_train.quality gap` measures any voice model this way (2,522 and
2,731 for the two, from the engine's own files).

The measure also re-judged the per-clip parameter fit of Section 13.6, which UTMOS had scored below the network
(3.93 against 4.14). Against other recordings of the same voices (so that copying the fitted clip earns nothing), on
layer 6 - layer 12 is dominated by what is said when the texts differ - the fit measured 2,585 against the network's
3,133, with a second take at 2,388; its speaker embedding was 0.050 from the recording against the network's 0.246. Every
wav2vec2 and speaker measure puts the fitted synthesizer parameters far closer to the source than the network's: the
synthesizer can sound much closer to Phonon, and the gap is the network's training. UTMOS alone disagrees, and no human
judgment has settled it.

### 13.10 A perceptual loss

With the gap measured, the training objective could be judged by it. Each candidate retrained stage B from one stage A
checkpoint (seed 1), against two retrains of the unchanged recipe - 2,731 and 2,696, a seed spread of about 35:

| Stage B change (one seed) | fd L12 | Closer than both controls | Panel UTMOS | WER |
| --- | --- | --- | --- | --- |
| None (the controls) | 2,731, 2,696 | - | 4.278 (avg), 4.294 | 1.31% |
| The critic 64 channels wide (was 16) | 2,696 | 6 of 12 | 4.299 | 1.26% |
| The adversarial weight 0.3 (was 0.1) | 2,709 | 6 of 12 | 4.271 | 1.36% |
| No smoothness penalty | 2,712 | 3 of 12 | 4.296 | 1.23% |
| **The perceptual loss, weight 5** | **2,129** | **12 of 12** | **4.410** | **1.08%** |

The perceptual loss (`picovox_train/perceptual.py`) compares each step's first 4 rendered crops with their recordings
in the features of the pinned wav2vec2 phoneme recognizer (frozen, cut after its sixth transformer layer): resampled
to 16 kHz (differentiably) and normalized, the mean over layers 3 and 6 of each frame's cosine distance. It shares the
gap measure's recognizer but not its layer (12), so it was also judged by listener models it never trained against -
on the same 480 clips, the speaker embedding's paired cosine distance to the recording (ECAPA) and UTMOS (the
recordings: 4.440):

| Voice | fd L12 | ECAPA distance | UTMOS (the clips) | Panel UTMOS | WER |
| --- | --- | --- | --- | --- | --- |
| The recipe without it (two seeds) | 2,731, 2,696 | 0.306, 0.309 | 4.33 | 4.28-4.29 | 1.31% |
| The 2.0.0 voice (distilled) | 2,522 | 0.277 | 4.34 | 4.308 | 1.13% |
| Stage B, weight 5 (two seeds) | 2,129, 2,130 | 0.290, 0.292 | 4.44 | 4.41 | 1.08-1.21% |
| Stage B, weight 10 | 2,086 | 0.290 | 4.45 | 4.419 | 1.18% |
| Stage B, weight 20 | 2,084 | 0.301 | 4.45 | 4.423 | 1.08% |
| **Both stages, weight 5 (two seeds)** | **2,061, 2,055** | **0.280, 0.277** | **4.45** | **4.41-4.43** | **0.98-1.06%** |
| Both stages, make train (2.0.1) | 2,051 | 0.278 | 4.45 | 4.424 | 0.98% |

Weight 10 gained less than the seeds' spread, and at 20 the speaker embedding drifted; in both stages it closed a
further 70, both seeds alike. So the recipe trains both stages with it at weight 5 - every measure as close to the
source as the distilled voice's or closer, the gap a fifth smaller, and the clips' UTMOS level with the recordings'.
It costs time: a step takes about 1.6 times as long, stage A about 46 minutes (was 29) and B 37 (23). In blind A/B
listening against the 2.0.0 voice, the listener heard no difference (6 of 6 trials Same, where the voices' frames
differ most). The second-take floor of Section 13.9 shows a gap remains, and the per-clip fit shows the synthesizer can
close more of it.

### 13.11 The pipeline reviewed

In November 2026 the training pipeline was reviewed as a whole - every stage, tool, and dependency asked what it paid
for - and each change was made in its own verified step: a refactor had to leave the trainer exact and the audio
bit-identical, and a recipe change had to earn its place by the gap of Section 13.9 against seed controls, never by ear
or by the validation loss.

**The gate measured the wrong thing.** make train's gate required the voice's UTMOS within 0.05 of the shipped
model's and its ECAPA speaker similarity to the shipped voices at least 0.85 - both from the distillation era, when the
shipped voice was the target. UTMOS had rated voices level with their source that listening heard behind (Section
13.9), and a similarity floor to the shipped voices stands in the way of a voice moving toward its source. The gate is
now Whisper's word error rate, at most 1 point above the shipped model's, and the mean gap to the source (fd L12) at
most 2% above it - about one and a half seed spreads. The shipped model's result is cached with the training speech, so
it is measured once.

**Dependencies.** The training package needed ten Python packages; it needs four: PyTorch and numpy, Praat
(parselmouth) for the pitch tracks, and spaCy for the heteronym labels' part-of-speech tags. The listener models went
with the gate (speechbrain, torchaudio). The phoneme recognizer is 240 lines of plain PyTorch
(`picovox_train/wav2vec2.py` - the feature encoder, the weight-normed positional convolution, 24 pre-norm transformer
layers, the CTC head), loaded from its pinned checkpoint (each file's SHA-256 checked) and bit-identical to the
transformers library's logits and hidden states on the CPU and the GPU, so transformers and huggingface_hub went too;
and soxr's resampling is the perceptual loss's windowed sinc (64 zero crossings offline). Re-aligning the training
speech with the new recognizer and resampler left 98.6% of 40,960 sampled phone boundaries identical and the greedy
phone error unchanged (0.0653 against 0.0654). spaCy stayed on evidence: without its silver labels, 48 of the 86
context words have no training examples.

**Work off the critical path.** The context network's cross-validation trained 50 networks (five teachers and a
student in each of ten folds); it trains 14 - the teachers distill fold 0's network alone, the one that ships, and the
other nine folds estimate the held-out accuracy with one plain network each (the gate's margin 34 points against 20
required). The readings' formant method never passed its controls (62 false votes of 564 against 3% allowed) and is
gone. The data build computed 13 Praat tracks a frame over 16.6 million frames and the trainer read 6. Stage B kept a
best checkpoint by validation loss that never shipped. Stage A's listening samples were rendered for nothing.

**Three ablations** of the recipe, each retrained against seed controls through the new panel. First, stage B from
one stage A checkpoint (two controls, seeds 1 and 2):

| Stage B change | fd L12 | WER | Seconds a step |
| --- | --- | --- | --- |
| None (the controls) | 2,067, 2,093 | 1.23%, 1.13% | 0.193 |
| The perceptual loss's recognizer in bfloat16 | 2,064 | 1.21% | 0.205 |
| No critic (two seeds) | 2,104, 2,135 | 1.21%, 1.26% | 0.134 |

The critic earns its time: without it the gap lands above both controls in both seeds (nine of twelve voices worse
than both), for a step 31% faster. Autocast in bfloat16 gained nothing and ran slower on the Apple GPU, so its option
was removed. Then the formant guide - stage A's log F1-F3 against Praat's, faded from 1 to 0.1 over the first 30% of
the schedule - which needed both stages retrained (two seeds each):

| Both stages | fd L12 | WER |
| --- | --- | --- |
| The recipe (the controls) | 2,067, 2,068 | 1.23%, 1.08% |
| No formant guide | 2,046, 2,082 | 1.13%, 1.13% |

The same within the seeds' spread, so the guide is gone, with its three recipe settings and Praat's formant analysis of
the training speech - the data's auxiliary tracks are F0 and voicing (format version 3). The formant order loss stays.

**The run.** From scratch on the reviewed pipeline, both gates passed: the voice's gap 2,069 against the shipped
model's 2,074 (-0.3%), WER 1.28% against 0.98%; the G2P within its tolerances (the regression set's default sentences
52 of 52, book words mispronounced 0.049%). The stages, against the run the day before on the previous pipeline:

| Stage | Before | After |
| --- | --- | --- |
| The readings measured | 9.8 min | 7.7 |
| The data built | 6.0 | 1.9 |
| The context network (its cross-validation) | 54.6 | 20.1 |
| The G2P's reading stage | 10.9 | 1.8 |
| The shipped model's evaluation | 2.9 | 1.6 |
| Stage A, stage B | 36.8, 36.8 | 38.0, 33.4 |

The critical path is the voice's two training stages, which the ablations confirmed cannot be shortened without
paying in the gap; the G2P's chain, which had run as long, now finishes with half an hour to spare, and the machine's
other work - the listener models, the formant analyses, 36 context networks, a second export - is gone. The smoke
test, which the regenerated training speech had broken (a 48-clip sample that skipped a voice), runs every entry point
again.

**Installed (November 10).** The speech was generated once more from nothing (make superclean), and that run's models
are the shipped ones: the voice's gap 2,054 against 2,068 (-0.7%, within a seed's spread of 1.3%), WER 1.06% against
0.98%, and no audible difference in a blind A/B (6 trials of 6 the same); the G2P as Section 13.3's table has it - its
probes 29 of 38 by its seed's draw, the check's rule for them changed first. Two checks had failed on the engine's
nondeterminism, not on the models. The relabeling's, on the generation before (November 8), required the committed words
reproduced exactly - but a word with thin evidence crosses the significance line between two generations of the speech
(Phonon accepts a seed, and two takes with one seed differ as much as two without) - and now fails only when a committed
word is contradicted, a word the speech adds reported. The probes', on this run, is Section 13.3's.

**From nothing, twice (December 11).** `make superclean` and `make -j train`, and again, the second run's models
installed (2.0.10) - each run its own training speech, 29,499 clips (49.5 hours). Both gates passed both times: the
voice's word error rate 1.16% and 1.41% against the shipped voice's 1.03%, its gap to that run's speech 0.7% and 1.4%
wider than the shipped voice's (2,103 against 2,088, and against 2,074 - a seed's spread is 1.3%), and no audible
difference in a blind A/B (6 trials of 6 the same); the G2P's network the same to the digit, its heteronyms as Section
9.16 has them. The runs took 2 hours 58 minutes and 2 hours 33: the speech 80 minutes and 69 (its sentences chosen in 9
minutes and 2.5, its clips spoken in 47 and 46 - 54 times real time at 8 requests or 24, the engine's limit - and
aligned in 20 and 19), the readings 10 and 5, the voice's two stages 77 and 73, the G2P's chain done half an hour and
22 minutes before the voice. The first stopped 93 minutes in - the listener panel's program wasn't installed - and
was run again from there; `make train` now checks what it needs before its first stage. And the front end had met each
sentence's words one at a time, a word alone many times its share of one of the G2P network's batches: a task's words
are pronounced ahead (`frontend.warm` - the selection's check a quarter of its time, its results the same). The graphics
processor was 94% busy through the voice's stages and 99% through the alignment, and the heat had no clear cost: the
thermal pressure was heavy for 18% of the first run and 40% of the second, whose stage A's steps were the faster (0.158
s against 0.174).

### 13.12 The voice against its source, in plain measures

A listener of audiobooks read by the 2.0.10 voices reported them muffled on one speaker system, tinny on headphones,
and under a light fuzz "that surges with the voice" on all. The gate's two measures are recognizers, built to ignore
what a spectrum's balance and a little noise do to speech, and one listener's ear is one listener's. So each voice was
measured against its source's clips of the same texts in units a listener would name (`picovox_train.quality`'s plain
measures, over the gap's 40 clips a voice): *presence* - the long-term spectrum from 1.6 to 4 kHz, the voice's less the
source's; *steady* - how alike one pitch period is to the next above 1 kHz, as a harmonics-to-noise ratio, less the
source's; and the pitch's *spread* and the speech's *duration* over the source's. Two takes of the source differ by
about 0.3 dB of a band and 0.1 to 0.4 dB of steadiness. The source is the only reference: no other speech is measured.

**Muffled** was the -5 dB source shelf every voice had worn since 1.6.6 (Section 13.4): with it all twelve voices were
2 to 3.5 dB under their source from 1.6 to 4 kHz, and without it within about 1 dB (the mean -0.5 dB), the gap smaller
in 12 of 12. The shelf is removed - a voice is its speaker as the network speaks it.

**Flat and fast.** The voices' pitch was 80% as spread as their source's (69 to 89% by voice) and their speech 2 to 3%
shorter. Both are the losses' minima: the L1 loss on log F0 is least at the median contour, which is flatter than any
one reading, and the MSE of log durations at the geometric mean, which is shorter than the mean. The recipe adds a loss
on each clip's pitch spread (the standard deviation of the voiced frames' log F0, the network's against the
recording's, weight 2) and replaces the durations' loss with the gamma deviance, least at the mean:

| (the gate's 40 clips a voice) | Pitch spread | Duration | Balance | fd L12 | WER |
| --- | --- | --- | --- | --- | --- |
| The recipe before (two seeds) | 80%, 80% | 98%, 97% | 0.77, 0.74 dB | 2,019, 2,034 | 1.18%, 1.18% |
| With both (the same seeds) | 93%, 93% | 100%, 100% | 0.58, 0.59 dB | 2,002, 2,016 | 1.11%, 1.28% |

Every voice's pitch is wider, both seeds (12 of 12), and the spectrum's balance improves with it: the bands between
the women's first harmonics, 3 to 5 dB weak before, fill as the pitch moves.

**The fuzz** is voiced sound that differs from one pitch period to the next: the voices measured 1.6 dB less steady
than their source, in 12 of 12. The network made it two ways. The decoder's head spoke two 5 ms parameter frames per
10 ms frame (Section 5.2) and had learned to alternate them - in a steady vowel F3 and F4 jumped 100 to 200 Hz and B4
doubled, every other frame: a 100 Hz flutter of the spectrum, in every release since 1.6.8. And noise - aspiration and
frication - sat under the voiced sonorants' harmonics. Either alone can be closed in training, and the fuzz moves to
the other: a head that speaks one frame per decoder frame, the frame between interpolated, raised the aspiration
4.5 dB; caps on the sonorants' noise left the flutter. A render-time filter of the flutter failed the gap measure
outright (+5 to 8%): the network leans on the flutter for about half of its spectrum's shape.

| (seed 1 unless two are given) | Steady | fd L12 | WER | Pitch spread |
| --- | --- | --- | --- | --- |
| The recipe with the prosody losses (two seeds) | -1.77, -1.86 dB | 2,002, 2,016 | 1.11%, 1.28% | 93%, 93% |
| The interpolating head alone (without the prosody losses) | -1.00 dB | 2,097 | 1.06% | 79% |
| The noise caps alone (without the prosody losses) | -1.36 dB | 2,090 | 1.36% | 80% |
| A penalty on the frames' second differences, and the caps | -0.90 dB | 2,165 | 1.18% | 92% |
| **The interpolating head and the caps (two seeds)** | **-0.89, -0.78 dB** | **2,086, 2,112** | **0.81%, 1.16%** | **90%, 91%** |

The caps penalize, in the sonorants' voiced frames, aspiration above 46 dB under the voicing and frication above 58.
Together with the head they close about half of the steadiness gap, both seeds (steadier in 9 and 11 of 12 voices),
the words as well recognized - and the gap measure is 4.2 and 4.8% farther, three times its seeds' spread.

**Two measures disagreeing.** Until here the gap decided between recipes (Section 13.9). Here it and a direct measure
of the sound point opposite ways, and one listener's ear is no arbiter, so the disagreement itself was taken apart.
First, the recognizer rewards the alternation: the shipped voices' sound with only the alternation cancelled (the two
alternating spectra's renderings averaged) is 3% farther, though the source does not alternate - consecutive pitch
periods of the source are more alike than the voices' in every band from 300 Hz to 8 kHz, and a voice with the head
and the caps has periods as alike as the source's (0.79 against 0.80 from 1 to 2 kHz, where the recipe before measured
0.68), with the source's own peakedness within the period, not a buzz. Second, the trade was calibrated on the source: voice-shaped noise added
above 1 kHz to the source's own clips, at levels 3 dB apart, costs steadiness and fd L12 together (0.76 dB and 164
points at one level, 1.32 dB and 273 at the next, 2.13 dB and 470 at the third - about 200 points per dB). On that
scale the voices' fuzz falls by about 4.5 dB of noise level, and the 90 points paid are what a third of a dB of
steadiness costs the source. An alternation every 5 ms also puts energy 100 Hz either side of every harmonic - sound
that is not harmonic with the voice and rises and falls with it, at a modulation rate heard as roughness: the fuzz
"that surges with the voice". So the direct measure outranks the recognizer's distance here, and the recipe takes the
trade. The rule this leaves: every measure against the source decides, none alone; where two disagree, show what the
disagreement is made of, and calibrate it on the source's own clips.

`make train` of the recipe (seed 1): WER 0.96%, the gap 2,104, presence -0.5 dB, steady -0.9 dB, pitch spread 91%, the
speech as long as the source's - against the shipped voices' 1.41%, 2,059, -0.5 dB, -1.6 dB, 80%, and 97% on the same
speech. The gap is 2.2% above the shipped voices', over the gate's 2%: the voice was installed as this section's
decision, not by the gate. And the gate changed, for what it is - a retraining's check, the same recipe trained again
and no worse - to hold the plain measures too: a trained voice fails if its presence, steadiness, pitch spread, or
duration is farther from the source's own than the shipped voice's by more than a tolerance (0.3 dB, 0.3 dB, 5%, 2% -
about twice what two seeds differ by). Before, a muffled or fuzzier voice passed it. The network is 280,547 parameters
(the head half as wide) in 418 KB.

A per-clip fit of the synthesizer's parameters under the same constraints (Section 13.6's method, with a penalty on
the frames' second differences and no noise in the sonorants) reaches steadiness -0.75 dB at a gap of 990, where the
network measures 2,123 on those clips and the unconstrained fit 739: the synthesizer has steadier and closer voices
than the network has learned, and what the network cannot yet predict from the text is the rest of the gap.

### 13.13 Causes found before a training, and a voice's settings measured from its source

Section 13.12 left the voices 0.9 dB less steady than their source and 9% flatter in pitch. A training of the voice is
80 minutes; the questions "what is that difference made of?" and "what is a change to it worth?" have answers in
minutes, without one. Four probes (`picovox_train.probe`, `picovox_train.fit`; `train/RUNBOOK-VOICE.md`): a known
change made to the source's own clips and measured as a voice is (the price of a measure in the others); the package's
frames edited before rendering (which parameter a difference is made of); the training's pitch tracks against the
measured pitch of the same audio; and the synthesizer's frames fitted clip by clip (whether the synthesizer can say
it at all).

**The flat pitch was the training data's.** The network already spoke its target: with a clip's own durations its
pitch was 96% as spread as the track it was taught. The tracks were flat. Each voice's pitch is tracked between a
floor and a ceiling (Hirst's two passes: 0.75 times the first quartile, 1.5 times the third), and that ceiling is
under these voices' highest pitch - their emphasis. A pitch over the ceiling is tracked an octave low: 1.5% of the
source's voiced frames, where the odd harmonics of the tracked pitch are absent from the spectrum (their median 28 dB
under the even ones). The trainer rendered with those tracks and taught them. At twice the third quartile 0.4% of the
frames are an octave off, and no fewer at 2.5 or 3 times. Retrained on the rebuilt tracks (seed 1), the pitch is 94%
as spread as the source's (91%; nearer the source's in 11 of 12 voices) and the gap 2,076 (2,104), the other measures
unchanged - not a loss's weight, which is what would have been swept.

**The remaining fuzz is one noise in one place.** With the jitter and shimmer off the voices are 0.2 dB steadier, of
the 0.9; the jitter's constant is the source's own (Praat's local jitter: 2.21% against the source's 2.23%). The rest
is the frication noise under the voiced sonorants. The training's cap holds its level 58 dB under the voicing, and
the network went round the cap: in strongly voiced frames it holds the frication's first resonance at its top gain
(+12 dB) near 1.3 kHz. Lowering that one gain 12 dB when rendering takes the 1 to 2 kHz band's steadiness from 1.4 dB
under the source's to 0.1.

**A deeper cap in the training fails.** Capping the frication's loudest path at the same 58 dB (its level with the
greatest of its resonances' gains) and the aspiration 8 dB deeper made the women's voices 0.2 to 0.5 dB steadier, the
three lowest men's not at all, and the gap 2,176 - 4.8% farther, for 0.18 dB: about 550 points of the gap a dB, where
a dB of steadiness lost to noise or to flutter costs the source's own clips 180 to 190 (the probe's price: noise at -10 and
-6 dB of the voice, 0.61 dB and 139 points, 1.32 and 274; a 4 and an 8 dB flutter, 0.39 and 89, 1.33 and 257). The
bands above 2 kHz were less steady than before: the losses reward the noise - it fills the valleys between a
spectrum's harmonics - and the network put it where the caps weren't. A loss on the steadiness itself fared no
better: made differentiable (each crop's voiced frames' period-to-period likeness against its recording's) and tried
in the per-clip fit in three forms (4 clips a voice), every form bought its steadiness at three or more times the
gap that removing the sonorants' noise outright costs (fits 0.8 to 0.9 dB under the source at 2,700 to 3,600, against
2,283; the fit with neither 2,072, at 1.55 dB under).

**Where it is, and how much.** The network's own frames, rendered with the frication lowered in the sonorant tokens'
voiced frames alone (vowels, liquids, glides, and nasals - the consonants untouched), measured against the source:

| Frication under the sonorants (10 clips a voice) | as spoken | -6 dB | -12 dB | -18 dB | silent |
| --- | --- | --- | --- | --- | --- |
| Steady, against the source | -0.64 dB | +0.04 dB | +0.49 dB | +0.70 dB | +0.75 dB |
| fd L12, against as spoken | | +0.6% | +2.4% | | +5.2% |

The long-term spectrum moves at most 0.2 dB in any band, and the aspiration lowered the same way does nothing. Six
dB is the whole of the mean shortfall, for half the gap's seed spread - but not for each voice. The shortfall is a
voice's own (two trainings' twelve voices correlate 0.99: from 0.1 dB over the source's to 2.0 under), and so is the
source: its own steadiness from 1 to 2 kHz differs by 7 dB between its voices. One depth for all overshoots one voice
and leaves another: a constant tuned to this source's mean is the wrong thing to ship, and wrong again for the next
source.

**A depth a voice, measured after the training** (`picovox_train.calibrate`). The package lowers the frication of the
sonorant tokens' frames by its speaker's *hiss depth* (the manifest's speakers' `hiss`, dB - the frame between two
tokens halfway), and make train's evaluation measures each voice's: the package speaks 40 of the voice's validation
clips (never the gate's test clips) at 0, 3, 6, and 9 dB, and the depth is the first at which the voice is as steady
as its source's clips, between two trials in proportion. The limit is priced on the source. With every voice's depth
limited to L:

| Limit L (seed 1, the gate's clips) | 0 | 3 dB | 6 dB | 9 dB | 12 dB | 18 dB | none |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Steady (mean) | -0.88 dB | -0.54 | -0.31 | -0.19 | -0.13 | -0.05 | -0.02 |
| Steady (the worst voice) | -1.94 dB | -1.61 | -1.32 | -1.02 | -0.75 | | -0.31 |
| fd L12 | 2,076 | 2,085 | 2,103 | 2,122 | 2,139 | 2,173 | 2,213 |

A dB of steadiness costs 26 points of the gap to 3 dB, 78 to 6, 158 to 9, and 283 to 12: past 9 dB a voice pays more
for it than the source's own clips do, so 9 dB is the limit. Eight voices reach their source's steadiness inside it
(depths from none to 8.9 dB); four stop at it - one 0.1 dB under its source, the three lowest men's 0.5 to 1.0 dB
under: their remaining hiss is in voiced consonants and at boundaries, where lowering it damages the consonant.

| (the gate's 40 clips a voice) | WER | fd L12 | Steady | Steady, the worst voice | Pitch spread |
| --- | --- | --- | --- | --- | --- |
| 2.0.11's voice | 0.96% | 2,104 | -0.88 dB | -1.99 dB | 91% |
| The pitch ceiling (two seeds) | 0.98%, 0.96% | 2,076, 2,110 | -0.88, -0.72 dB | -1.94, -1.85 dB | 94%, 95% |
| **The pitch ceiling and the hiss depths (the same networks)** | **0.96%, 0.98%** | **2,122, 2,146** | **-0.19, -0.13 dB** | **-1.02, -0.82 dB** | **94%, 95%** |

The voices are nearer their source's steadiness than 2.0.11's in 12 and 11 of 12 (the twelfth has no depth - it is
0.2 dB over its source as trained), the words as well recognized. The depths cost each network 2.2% and 1.7% of the
gap - 66 and 61 points for a dB of steadiness, a third of what a dB costs the source's own clips - and two seeds'
depths of a voice differ by at most 2.6 dB, in the same order (the three lowest men's at the limit in both). Against
2.0.11's voice the gap is 0.8% and 2.0% above: the first inside the gate's 2%, the second over it by a tenth of a
point - the gate is a retraining's check, the same recipe trained again (Section 13.12), and this is a recipe's
change, decided by the price. The depths cost the module half a kilobyte and the package one subtraction a frame.

`make train` of the recipe (seed 1 again, and a third network: its losses equal the first training's to seven digits
at step 50 and part from there - the cause wasn't found - so its weights differ as another seed's do): the depths 1.3
to 6.0 dB for seven voices and the limit for five, WER 0.88%, the
gap 2,117, presence -0.5 dB, steady -0.17 dB (the worst voice -1.02), pitch spread 95%, the speech as long as the
source's - against 2.0.11's 0.96%, 2,104, -0.5 dB, -0.88 dB, and 91% on the same speech, nearer the source's
steadiness in 11 of 12 voices and its pitch spread in 11 of 12. It passes the gate, and is installed: 280,547
parameters in 419 KB, the package 1,002 KB.

Adopting it found a fault in `make train` itself. The first run in the shipped voice's training directory trained
nothing: both stages resumed at their last step, because a checkpoint was known by its arguments and its starting
weights, and neither had changed - the data had. The data's build now writes its key (the hash of everything it read)
in its index, a checkpoint records the index it was trained on, and a run on other data starts over.

What this section changes in the method: a number that describes the source - how steady each voice is, how high it
speaks - is measured from the source, voice by voice, in `make train`, and is never a constant tuned on one source's
mean. The pitch ceiling was the second kind and the hiss depth is the first; the noise caps' levels and the jitter
(right for this source, by measurement) are the next of the second kind.

## 14. Limitations and future work

- **The voices' measures can disagree.** The steadier voices of Section 13.12 are closer to their source by every direct
  measure of the sound and farther in the recognizer's features; the calibration that settled it is on the source's
  own clips, not on listeners. After Section 13.13 the voices remain 0.2 dB less steady than their source (the three
  lowest men's 0.6 to 1.0 dB), and 5% flatter in pitch.
- One human listener has rated the voices; the human results are indicative only. The shipped voices' listening is
  blind A/B against the voices they replace (fifteen trials for 2.0), not an absolute rating.
- **The training speech is one TTS model's.** The voices can be no better than Phonon's, and its reading errors and
  habits are the networks' (Section 13.7); a better local model is a recipe change, untried.
- UTMOS and the emotion model are imperfect proxies - UTMOS barely moved under rule calibration that a listener could
  hear, and the emotion model has likely seen CREMA-D. The gate's similarity is to each run's own teacher, so it does
  not compare across teachers.
- The source-filter synthesizer bounds the achievable quality (Section 5.4); neural vocoders avoid that bound at
  hundreds of times the size.
- **The context network's remaining errors.** Distilled from four teachers it is steadier (Section 9.9), but four
  context cases stay wrong ("prices increase", "a minute amount", "the talks progress", "he tears the page"), and its
  choices still move between seeds most for polish, lead, row, and bow - words whose labels are thin.
- **The dictionary audit is partial.** Most of the 12,750 suspects had no audio evidence; the listener heard 58. The
  names regression set and the readers' audio are the only checks on the long tail.
- **Training time.** Teacher A is now the longest stage (about 19 minutes alone, by estimate); a shorter or
  WSD-scheduled stage A is untested, as is the crop warm-up measured in Section 11.4.
- **Phones.** Interpreting JavaScript, an iPhone synthesizes at about 3.1-3.4 times real time with two workers and 2.6
  times with one (Section 12.4); the network and the renderer now take about equal time, so each further gain needs
  both. Safari on the iPhone interprets JavaScript over plain http and compiles it over https (Section 12.4); the
  speed of a phone compiling JavaScript - the player's case - was not measured.
- **Unmeasured heteronym classes.** The formant measure failed its controls (9.5%), so heteronyms that differ by a
  reduced vowel, a merged vowel, or stress alone are judged by no evidence from the training speech (Section 13.3).
- **Expressive reading** follows the text's structure only (Section 12.7): no quotation is read angry, shouted, or
  frightened - a classifier precise enough to choose them was not found, even on a large model's embeddings.
- The voices are American English only, by design.


## 15. Data and licenses

| Data | Use | License |
| --- | --- | --- |
| CMU Pronouncing Dictionary | the G2P network's training labels (not shipped) | BSD-style |
| Phonon (Gradium, through Ollama) | the training speech (2.0 on): every voice, and the heteronyms' readings | Apache 2.0 (its training data undocumented) |
| wav2vec2 phoneme recognizer (`facebook/wav2vec2-lv-60-espeak-cv-ft`) | the training speech's alignment, checks, and reading votes (CREMA-D's alignment before) | Apache 2.0 |
| CMU ARCTIC | training; targets (before 2.0) | CMU ARCTIC free license |
| LibriTTS-R (train-clean-100, dev-clean) | multi-speaker training; targets; the readers' pronunciations and the dictionary audit (before 2.0) | CC BY 4.0 |
| LibriTTSLabel alignments | phone durations; readers' readings (before 2.0) | none stated - used locally, not redistributed |
| CREMA-D | emotional styles; emotion-model calibration (before 2.0 - the emotion transforms are its embeddings' measured effects) | ODbL |
| Standard Ebooks, Project Gutenberg | the books read aloud; the G2P's frequency weights and heteronym labels; the distillation's sentences | public domain |

PicoVox is distributed under the MIT License.


## 16. Reproducing the results

```sh
npm install picovox                                             # the package
make commit                                                     # tests, lint, docs, 100% coverage of lib/ and train/
make build/venv-train.build                                     # make train's Python environment (torch, numpy, Praat, spaCy)
make -j train                                                   # both models from scratch: the training speech (Ollama running, the first time), the G2P, and the voice, each gated
make -j train-g2p                                               # reproduce the G2P chain and check it against the committed module
make train-check                                                # the package's tests with the trained models, and the voice lab staged to listen
make train-install                                              # the trained models that differ into lib/models/
PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.smoke    # every training entry point, a few steps on the CPU
node tools/unpack.js lib/models/voiceModel.js build/voice && node tools/speak.js -m build/voice "Call me Ishmael." -o ishmael.wav
```

The dictionary audit was a one-off: its fixes are committed (`train/data/g2p-fixes.json`), and its tool,
`picovox_train.g2paudit` (folds, suspects, audio, adjudicate - commits 1e86148 and 6cec8e3), was removed after. The
rule-based synthesizer's tools (`tools/panel.js`, `tools/targets.py`, `tools/say.js`) were removed in commit 33fbfad,
the single-speaker trainer (`nn/train.py`) in commit 7f667db, and its exports (`data/nn/slt` and `bdl`, Section 5's
voices) later; their versions are in git history.

The training dashboard (`tools/dashboard/`) follows `make train` live: the stages and the critical path, CPU and GPU
utilization, loss curves, logs, and listening samples of each stage's final model beside the shipped model's.


## References

- D. H. Klatt, "Software for a cascade/parallel formant synthesizer," *JASA* 67(3), 1980.
  [doi:10.1121/1.383940](https://doi.org/10.1121/1.383940)
- D. H. Klatt, "Synthesis by rule of segmental durations in English sentences," ICPhS 1979 (Proceedings of the 9th
  International Congress of Phonetic Sciences, vol. 2; also in B. Lindblom, S. Öhman (eds.), *Frontiers of Speech
  Communication Research*, Academic Press, 1979). [ICPhS 1979
  proceedings](https://www.coli.uni-saarland.de/Phonetics/icphs/ICPhS1979/p9.2_290.pdf)
- G. Fant, J. Liljencrants, Q. Lin, "A four-parameter model of glottal flow," *STL-QPSR* 26(4), 1985. [KTH STL-QPSR
  archive](https://www.speech.kth.se/qpsr/1985/1985_26_4_001-013.pdf)
- G. Fant, "The LF-model revisited. Transformations and frequency domain analysis," *STL-QPSR* 36(2-3), 1995. [KTH
  STL-QPSR archive](https://www.speech.kth.se/qpsr/1995/1995_36_2-3_119-156.pdf)
- J. Engel, L. Hantrakul, C. Gu, A. Roberts, "DDSP: Differentiable Digital Signal Processing," ICLR 2020.
  [OpenReview](https://openreview.net/forum?id=B1x1ma4tDr)
- Y. Ren et al., "FastSpeech: Fast, Robust and Controllable Text to Speech," NeurIPS 2019. [NeurIPS
  proceedings](https://proceedings.neurips.cc/paper/2019/hash/f63f65b503e22cb970527f23c9ad7db1-Abstract.html)
- Y. Ren et al., "FastSpeech 2: Fast and High-Quality End-to-End Text to Speech," ICLR 2021.
  [OpenReview](https://openreview.net/forum?id=piLPYqxtWuA)
- A. Łańcucki, "FastPitch: Parallel Text-to-Speech with Pitch Prediction," ICASSP 2021.
  [doi:10.1109/ICASSP39728.2021.9413889](https://doi.org/10.1109/ICASSP39728.2021.9413889)
- R. Yamamoto, E. Song, J.-M. Kim, "Parallel WaveGAN: A Fast Waveform Generation Model Based on Generative Adversarial
  Networks with Multi-Resolution Spectrogram" (the multi-resolution STFT loss), ICASSP 2020.
  [doi:10.1109/ICASSP40776.2020.9053795](https://doi.org/10.1109/ICASSP40776.2020.9053795)
- K. Kumar et al., "MelGAN: Generative Adversarial Networks for Conditional Waveform Synthesis" (the discriminator
  feature-matching loss), NeurIPS 2019. [NeurIPS
  proceedings](https://proceedings.neurips.cc/paper/2019/hash/6804c9bca0a615bdb9374d00a9fcba59-Abstract.html)
- I. Loshchilov, F. Hutter, "Decoupled Weight Decay Regularization" (AdamW), ICLR 2019.
  [OpenReview](https://openreview.net/forum?id=Bkg6RiCqY7)
- G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural Network," arXiv:1503.02531, 2015.
  [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- Y. Kim, A. M. Rush, "Sequence-Level Knowledge Distillation," EMNLP 2016.
  [doi:10.18653/v1/D16-1139](https://doi.org/10.18653/v1/D16-1139)
- K. Jordan, Y. Jin, V. Boza, J. You, F. Cesista, L. Newhouse, J. Bernstein, "Muon: An optimizer for hidden layers in
  neural networks," blog post, 2024. [kellerjordan.github.io](https://kellerjordan.github.io/posts/muon/)
- K. Jordan et al., *modded-nanogpt: Speedrunning the NanoGPT baseline*, software, 2024.
  [GitHub](https://github.com/KellerJordan/modded-nanogpt)
- A. Hägele, E. Bakouch, A. Kosson, L. Ben Allal, L. Von Werra, M. Jaggi, "Scaling Laws and Compute-Optimal Training
  Beyond Fixed Training Durations" (warmup-stable-decay and the 1 - sqrt cooldown), NeurIPS 2024. [NeurIPS
  proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8b970e15a89bf5d12542810df8eae8fc-Abstract-Conference.html)
- A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," NeurIPS 2019. [NeurIPS
  proceedings](https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html); software:
  PyTorch 2.14.1, [pytorch.org](https://pytorch.org/)
- *MLX* (Apple), an array framework for Apple silicon, software.
  [ml-explore.github.io](https://ml-explore.github.io/mlx/)
- "IEEE Recommended Practice for Speech Quality Measurements" (the Harvard sentences), *IEEE Trans. Audio and
  Electroacoustics* 17(3), 1969. [doi:10.1109/TAU.1969.1162058](https://doi.org/10.1109/TAU.1969.1162058)
- T. Saeki et al., "UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022," Interspeech 2022.
  [doi:10.21437/Interspeech.2022-439](https://doi.org/10.21437/Interspeech.2022-439); the UTMOS22 strong predictor
  through SpeechMOS v1.2.0, [GitHub](https://github.com/tarepan/SpeechMOS/tree/v1.2.0)
- B. Desplanques, J. Thienpondt, K. Demuynck, "ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in
  TDNN Based Speaker Verification," Interspeech 2020.
  [doi:10.21437/Interspeech.2020-2650](https://doi.org/10.21437/Interspeech.2020-2650)
- A. Nagrani, J. S. Chung, A. Zisserman, "VoxCeleb: A Large-Scale Speaker Identification Dataset," Interspeech 2017.
  [doi:10.21437/Interspeech.2017-950](https://doi.org/10.21437/Interspeech.2017-950)
- J. S. Chung, A. Nagrani, A. Zisserman, "VoxCeleb2: Deep Speaker Recognition," Interspeech 2018.
  [doi:10.21437/Interspeech.2018-1929](https://doi.org/10.21437/Interspeech.2018-1929)
- M. Ravanelli et al., "Open-Source Conversational AI with SpeechBrain 1.0," *JMLR* 25(333), 2024.
  [JMLR](https://jmlr.org/papers/v25/24-0991.html); software: SpeechBrain 1.1.2,
  [GitHub](https://github.com/speechbrain/speechbrain); the speaker model,
  [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
- Z. Ma et al., "emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation," Findings of ACL 2024.
  [doi:10.18653/v1/2024.findings-acl.931](https://doi.org/10.18653/v1/2024.findings-acl.931); the emotion2vec+ base
  model, [Hugging Face](https://huggingface.co/emotion2vec/emotion2vec_plus_base)
- A. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper), ICML 2023.
  [PMLR](https://proceedings.mlr.press/v202/radford23a.html)
- *whisper.cpp* (ggml-org), a C/C++ port of Whisper, with the ggml base.en model, software.
  [GitHub](https://github.com/ggml-org/whisper.cpp)
- *The CMU Pronouncing Dictionary* (cmudict.dict, commit 0f8072f, 2024), Carnegie Mellon University.
  [GitHub](https://github.com/cmusphinx/cmudict)
- J. Kominek, A. W. Black, "The CMU Arctic speech databases," ISCA SSW5, 2004. [ISCA
  Archive](https://www.isca-archive.org/ssw_2004/kominek04b_ssw.html)
- H. Zen et al., "LibriTTS: A Corpus Derived from LibriSpeech for Text-to-Speech," Interspeech 2019.
  [doi:10.21437/Interspeech.2019-2441](https://doi.org/10.21437/Interspeech.2019-2441)
- Y. Koizumi et al., "LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus," Interspeech 2023.
  [doi:10.21437/Interspeech.2023-1584](https://doi.org/10.21437/Interspeech.2023-1584)
- T. Hayashi, *LibriTTSLabel*: word and phone alignment labels for LibriTTS (Montreal Forced Aligner), dataset.
  [GitHub](https://github.com/kan-bayashi/LibriTTSLabel)
- M. McAuliffe et al., "Montreal Forced Aligner: Trainable Text-Speech Alignment Using Kaldi," Interspeech 2017.
  [doi:10.21437/Interspeech.2017-1386](https://doi.org/10.21437/Interspeech.2017-1386)
- H. Cao et al., "CREMA-D: Crowd-Sourced Emotional Multimodal Actors Dataset," *IEEE Trans. Affective Computing* 5(4),
  2014. [doi:10.1109/TAFFC.2014.2336244](https://doi.org/10.1109/TAFFC.2014.2336244)
- J. Zuluaga-Gomez, S. Ahmed, D. Visockas, C. Subakan, "CommonAccent: Exploring Large Acoustic Pretrained Models for
  Accent Classification Based on Common Voice," Interspeech 2023.
  [doi:10.21437/Interspeech.2023-2419](https://doi.org/10.21437/Interspeech.2023-2419); the classifier,
  [Jzuluaga/accent-id-commonaccent_ecapa](https://huggingface.co/Jzuluaga/accent-id-commonaccent_ecapa)
- A. Baevski, Y. Zhou, A. Mohamed, M. Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech
  Representations," NeurIPS 2020. [NeurIPS
  proceedings](https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html)
- Q. Xu, A. Baevski, M. Auli, "Simple and Effective Zero-shot Cross-lingual Phoneme Recognition," Interspeech 2022.
  [doi:10.21437/Interspeech.2022-60](https://doi.org/10.21437/Interspeech.2022-60); the phoneme recognizer,
  [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)
- A. Graves, S. Fernández, F. Gomez, J. Schmidhuber, "Connectionist Temporal Classification: Labelling Unsegmented
  Sequence Data with Recurrent Neural Networks," ICML 2006.
  [doi:10.1145/1143844.1143891](https://doi.org/10.1145/1143844.1143891)
- E. B. Wilson, "Probable Inference, the Law of Succession, and Statistical Inference" (the Wilson score interval),
  *Journal of the American Statistical Association* 22(158), 1927.
  [doi:10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953)
- *spaCy* (Explosion), industrial-strength natural language processing in Python, software: spaCy 3.8.16 with the
  en_core_web_sm 3.8.0 pipeline. [spacy.io](https://spacy.io/)
- *Standard Ebooks*, public-domain ebooks. [standardebooks.org](https://standardebooks.org/)
- *Project Gutenberg*, public-domain ebooks. [gutenberg.org](https://www.gutenberg.org/)
- *Internet Archive Wayback Machine* (the pinned texts' archived copies). [web.archive.org](https://web.archive.org/)
- P. Boersma, D. Weenink, *Praat: doing phonetics by computer*, software. [praat.org](https://www.praat.org/)
- Y. Jadoul, B. Thompson, B. de Boer, "Introducing Parselmouth: A Python interface to Praat," *Journal of Phonetics* 71,
  2018. [doi:10.1016/j.wocn.2018.07.001](https://doi.org/10.1016/j.wocn.2018.07.001); software: praat-parselmouth 0.4.7,
        [PyPI](https://pypi.org/project/praat-parselmouth/0.4.7/)
- P. Escudero, P. Boersma, A. S. Rauber, R. A. H. Bion, "A cross-dialect acoustic description of vowels: Brazilian and
  European Portuguese," *JASA* 126(3), 2009. [doi:10.1121/1.3180321](https://doi.org/10.1121/1.3180321)
- M. Iseli, A. Alwan, "An improved correction formula for the estimation of harmonic magnitudes and its application to
  open quotient estimation," ICASSP 2004. [doi:10.1109/ICASSP.2004.1326074](https://doi.org/10.1109/ICASSP.2004.1326074)
- J. Hillenbrand, R. A. Cleveland, R. L. Erickson, "Acoustic correlates of breathy vocal quality" (cepstral peak
  prominence), *Journal of Speech and Hearing Research* 37(4), 1994.
  [doi:10.1044/jshr.3704.769](https://doi.org/10.1044/jshr.3704.769)
- D. Hirst, "The analysis by synthesis of speech melody: from data to models" (the two-pass pitch range), *Journal of
  Speech Sciences* 1(1), 2011. [doi:10.20396/joss.v1i1.15011](https://doi.org/10.20396/joss.v1i1.15011)
- M. Bisani, H. Ney, "Joint-sequence models for grapheme-to-phoneme conversion," *Speech Communication* 50(5), 2008.
  [doi:10.1016/j.specom.2008.01.002](https://doi.org/10.1016/j.specom.2008.01.002)
- R. Kneser, H. Ney, "Improved backing-off for M-gram language modeling," ICASSP 1995.
  [doi:10.1109/ICASSP.1995.479394](https://doi.org/10.1109/ICASSP.1995.479394)
- J. R. Novak, N. Minematsu, K. Hirose, "Phonetisaurus: Exploring grapheme-to-phoneme conversion with joint n-gram
  models in the WFST framework," *Natural Language Engineering* 22(6), 2016.
  [doi:10.1017/S1351324915000315](https://doi.org/10.1017/S1351324915000315); software,
  [GitHub](https://github.com/AdolfVonKleist/Phonetisaurus)
- E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative
  Pre-trained Transformers," ICLR 2023. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)

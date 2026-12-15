# The voice training's runbook

Instructions for an agent (Claude in Claude Code) asked to improve, retrain, or judge the voice module
(`lib/models/voiceModel.js` - the network that speaks the synthesizer's parameters for twelve voices). Read `CLAUDE.md`
first; this file doesn't repeat it. The pronunciation module has its own runbook (`RUNBOOK.md`). The numbers here were
measured on 2026-12-15 (an M3 Max, the speech corpus `phonon-58f58601e4e8`; the voice is that day's training, with
its pitch ceiling and hiss depths - 2.0.11's measured 0.96%, 2,104, -0.9 dB of steadiness, and 91% of the pitch
spread); measure again before relying on one that decides something.

## 1. Rules

1. Never commit, push, publish, or write `CHANGELOG.md` unless the user asks in that conversation. Never edit
   `lib/models/` by hand - only `make train-install-voice` writes it, and only when the user asks.
2. The source is the target. A voice is judged against its TTS source's clips of the same texts and nothing else - not
   human recordings, not another voice. The listener's ear is not the decider: a listening report says where to
   look, and the measures against the source decide.
3. Find the cause before a training is spent on it (Section 3). A training takes about 75 minutes of the GPU; a probe
   takes minutes and says which parameter, which measure, or which part of the training data a difference is made of.
4. One `make` in a directory at a time (`pgrep -fl "make.*train"`). `build/train` is the shipped voice's training - its
   checkpoints reproduce `lib/models/voiceModel.js`: an experiment runs in its own directory (Section 4) and leaves
   `build/train` alone until a recipe is adopted.
5. Never retrain until a gate passes, and never change a seed to pass one. A gate that fails is a result. If the best
   voice needs the gate overridden, the gate is wrong: ask the user, and fix the gate in the same change.
6. Never delete `downloads/`. The training speech takes over an hour to generate and a regenerated corpus is
   different speech.
7. A run started outside the `train*` targets needs `caffeinate -i` in front, or the Mac sleeps in the middle of it.
   `make train-voice` keeps the Mac awake itself.
8. While a run's stages are still to start, don't leave a module they import broken: each stage is a new process that
   imports the working tree's code. Edit a module the stages import in one step, tested first; a setting that changes
   what a stage computes goes on the command line (`TRAIN_VOICE_ARGS`) until the run is over.

## 2. The measures

Every measure is of the package speaking the gate's held-out clips' texts (40 a voice, 3 to 9 seconds) against the
source's own clips of them (`picovox_train.quality`, `picovox_train.panel`). `make train-voice` ends with all of them
(`build/train/eval/voice/result.json`, the report's lines).

| Measure | What it is | The source's own | Two seeds differ by | The voice |
| --- | --- | --- | --- | --- |
| gap (fdL12) | The Frechet distance of the clips' frames in the pinned recognizer's layer 12 | A second take of the source: about 1,500 | 1.3% | 2,117 |
| WER | Whisper's word error rate on the panel's texts - the guardrail | - | 0.2 to 0.4 points | 0.88% |
| presence | The long-term spectrum from 1.6 to 4 kHz, dB under or over the source's | 0 (two takes: 0.3 dB a band) | 0.1 dB | -0.5 dB |
| steady | How alike one pitch period is to the next above 1 kHz, as a harmonics-to-noise ratio, dB - below 0, a fuzz on the voice | 0 (two takes: 0.1 to 0.4 dB) | 0.1 to 0.2 dB | -0.2 dB |
| pitch spread | The voiced frames' pitch's standard deviation over the source's | 1 | 1 point | 95% |
| duration | The speech's length over the source's | 1 | 1 point | 100% |

No measure decides alone. The gap's recognizer ignores a spectrum's balance and rewards some things the source doesn't
have (a 100 Hz flutter of the frames); the plain measures say what a listener would name and nothing about the
phones. Where two disagree, find what the disagreement is made of and price it on the source's own clips (Section 3's
`probe source`) - the paper's Section 13.12 is a worked case.

## 3. The probes: find the cause first

`picovox_train.probe` and `picovox_train.fit` answer a question without a training. Each prints a table and writes its
result under `build/probe` (`--out`). The recognizer's probes take the GPU - wait for it when a training holds it:
`... -m picovox_train.gpulock build/gpu.lock -- <the command>`. Prefix each command below with
`PYTHONPATH=train/src build/venv-train/bin/python -B -m`.

1. **Which parameter is a difference made of?** `picovox_train.probe frames NAME=EDITS ...` renders the gate's
   clips with the package's frames edited (scaled, added to, smoothed - `tools/renderLines.js`'s edits) and measures
   each variant against the source beside the unedited speech (`--gap` adds the recognizer's distance; `--model` takes
   a trained module). About three minutes a variant on the CPU:

   ```sh
   picovox_train.probe frames 'no jitter={"scale": {"jitter": 0}}' 'hiss off={"add": {"af": -40}}' \
       'hiss band 1 -12={"add": {"ap1": -12}}' 'breath -6={"add": {"ah": -6}}'
   ```

   An edit is made to every frame: read the measures of the voiced frames (steady and its bands, the pitch) - the
   spectrum's measures also move with the consonants the edit damaged. What this found in 2.0.11's voice: the
   steadiness under the source's is noise, not jitter or shimmer (both off: 0.2 dB of the 0.9), and most of it in one
   place - the frication's first resonance, which the network holds at its top gain near 1.3 kHz in voiced sound (that
   band alone -12 dB: the 1 to 2 kHz band's steadiness from 1.4 dB under the source's to 0.1). A variant's `"hiss"`
   is a hiss depth for every voice (`'hiss 6={"hiss": 6}'` - the frication lowered in the sonorant tokens' frames
   alone, in a module that lists its sonorants: any that `make train-voice` made with the recipe's `voice` `hiss`):
   the hiss under the sonorants alone is most of the fuzz, and the voices' calibration (Section 7) came of it.
2. **What is a measure's change worth?** `picovox_train.probe source noise|flutter [LEVEL ...]` makes a known change
   to the source's own clips and measures them against the clean clips as a voice is: the gap's points for a dB of a
   plain measure (the table's price). A recipe that gives up gap points for a plain measure is judged by this price
   (a dB of steadiness lost to noise costs the source about 200 points of the gap).
3. **Are the training's pitch tracks the source's pitch?** `NN_DATA_DIR=build/train/data ... picovox_train.probe
   tracks` compares the built data's tracks - which the trainer renders with and teaches - with the plain measure's
   pitch of the same audio. `over` is the share of voiced frames the measure hears an octave above the track: the
   track's pitch ceiling was under the voice's highest pitch (`tts.pitch_range`). In December 2026 this was 1.5% of
   the frames - the source's emphasis, taught an octave low - and 0.4% after the ceiling was raised.
4. **Can the synthesizer say it at all?** `picovox_train.fit CHECKPOINT` fits the synthesizer's frames to each clip
   directly (the network's frames as the start, the clip's own durations and pitch) and measures the fits beside the
   network's frames rendered the same way. A fit far closer than the network says the limit is the network or its
   training, not the synthesizer; a new synthesizer parameter, or a constraint on the frames (`--wiggle`,
   `--quiet-sonorants`), is tried here before it is trained. About 20 minutes of the GPU for 480 clips.

## 4. An experiment run

A recipe change is tried in its own directory, the trainer's arguments over the recipe's:

```sh
make -j train-voice TRAIN_DIR=build/exp/NAME-1 TRAIN_VOICE_ARGS='--seed 1 --f0-spread-weight 3.0'
make -j train-voice TRAIN_DIR=build/exp/NAME-2 TRAIN_VOICE_ARGS='--seed 2 --f0-spread-weight 3.0'
```

- A run is the whole of `make train-voice` - the data's build (cached by its inputs' hash, a minute), stage A (15,000
  steps, 40 minutes), stage B with the critic (10,000 steps, 34 minutes), the listener panel and the gap, the gate
  against the shipped voice, the package, and the report: about 80 minutes. Runs queue on the GPU lock: start the
  next one right away.
- A change to the data (`tts.py`, `data.py`) or the code needs no argument - the run uses the working tree's. Don't
  edit what a queued run will import (rule 8).
- Two seeds a setting, the same seeds for its control. The control is the recipe as it is: `build/train` if it was
  trained with the same code and seed 1, else a run of its own.
- The dashboard shows a run: `python3 -m http.server`, then
  `http://localhost:8000/tools/dashboard/?train=build/exp/NAME-1`.
- `picovox_train.probe runs build/train build/exp/NAME-1 build/exp/NAME-2` prints the runs in one table against the
  first: the gap's change, the voices closer by the gap, the voices steadier.

## 5. Reading the result

1. The gate's line (`the gate: passed` or which measure failed) is a retraining's check - the same recipe, no worse
   than the shipped voice in any measure. It does not judge a new recipe: a recipe that trades one measure for
   another fails it by design, and is decided by rule 2 below.
2. A recipe is better when the measures against the source say so over both seeds: each measure's mean against the
   control's, with the seeds' spread (Section 2) as the noise. A difference inside the spread is no difference.
3. Where the gap and a plain measure disagree, price the disagreement on the source's clips (Section 3.2) and say
   what it is made of before choosing. A direct measure of the sound outranks the recognizer's distance once the
   cause is shown.
4. Report the table, the decision, and what was not checked. Listening samples are in the run's dashboard; they are
   for the user's interest, not the decision.

5. A cause found by a probe isn't a fix until it is trained or shipped and measured. A penalty in the training on
   what the probe found can be answered by the network elsewhere (December 2026: caps on the sonorants' hiss 12 dB
   deeper made the women's voices steadier, the men's not at all, and the gap 4.8% farther - the losses reward the
   noise, and the network put it where the caps weren't). What the losses reward and the source doesn't have is
   measured out after the training instead (Section 7).

## 6. Adopting a recipe (when the user asks)

1. Put the settings in `train/data/train.json` (and remove the command-line option if the setting isn't one the
   recipe should carry). `make commit`.
2. `make -j train-voice` in `build/train` - the recipe's voice, its gate against the shipped voice. A stage's stamp
   knows the recipe changed, not the code: when the change is to code a stage runs (the data's build, the trainer)
   and the recipe is as it was, remove the voice's stamps first (`rm build/train/data-tts.done
   build/train/voice-*.done build/train/package.done`; `make train-clean` removes the G2P's training too). Then read
   the first lines of each stage's log (`build/train/logs/voice-a.log`): `voice-a: 30000 steps from 0` is a training,
   `from 15000` is the old checkpoint resumed - a checkpoint is of its arguments, its init checkpoint, and its data's
   build, and a run of any other starts over by itself.
3. `make train-check` (the package's tests with the trained voice, the blind A/B's server) and, when the user says
   so, `make train-install-voice`. Then the tests' numbers (`test/testModels.js`), the README's, and the paper's.

## 7. The voices' calibration

Some of a voice is set after its training, by measurement against its source: a setting a voice, in the generated
model, that the package applies. A setting belongs here - not in the losses, and never as a constant tuned to one
source - when the training's losses reward what the source doesn't have, the amount differs by voice, and the
package can apply it without changing what the network learned. The next source model's voices get their own values
from the same `make train`.

- **The hiss depth** (`picovox_train.calibrate`; the recipe's `voice` `hiss`). The network speaks frication noise
  under its vowels, liquids, glides, and nasals (it fills a spectrum's valleys, which the spectral and perceptual
  losses reward) - the fuzz, steadiness under the source's. The package lowers `af` in the sonorant tokens' frames by
  the speaker's depth (`lib/model.js`; the manifest's speakers' `hiss`, its `sonorants`). The panel's evaluation of a
  checkpoint calibrates it: the package speaks the validation split's clips (40 a voice - never the gate's test
  clips) at the trial depths (0, 3, 6, 9 dB), and a voice's depth is the first at which it is as steady as its source,
  between two trials in proportion. The evaluation's log has the table (`build/train/logs/eval-voice.log`), the result
  its numbers (`result.json` `hiss`), and make train's report the depths.
- **The limit** (the last trial depth, 9 dB) is where a dB of steadiness costs the voice more of the gap than a dB
  costs the source's own clips (Section 3.2's price, about 185 points): to 9 dB the voices' marginal price was 26, 78,
  and 158 points a dB, past it 283. A voice at the limit is still less steady than its source - the low male voices,
  whose remaining hiss is in voiced consonants and at boundaries, where lowering it damages the consonant. Measure the
  price again for a new source or recipe before moving the limit: `picovox_train.probe frames 'hiss 3={"hiss": 3}'
  'hiss 6={"hiss": 6}' ... --gap --model build/train/voiceModel.js` (every voice at one depth - the gap's points for a
  dB of steadiness from one depth to the next), against `probe source noise`.
- A depth is a measurement of one trained network: never copy one voice's to another or a run's to the next. Two
  seeds' depths of a voice differ by up to 2.6 dB (the same order of voices: the three lowest men's at the limit in
  both, Grace's none).

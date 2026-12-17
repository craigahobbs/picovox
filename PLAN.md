# PLAN.md

The working plan: where PicoVox stands against its goal, what is being done now, and what comes next and why. Every
session reads it first and keeps it current.

**Keeping it** (for coding agents - `CLAUDE.md` points here):

- Read it before starting work. Do the *Now* item unless the user asks for something else.
- Update it in the same sitting when a result lands (the scoreboard, the item's line, a log line), a rank changes, an
  item starts or stops (*Mode*), or the user decides something (*Decisions*, dated).
- An item that fails moves to *Dead Ends* with its numbers and where its record is - never deleted, never retried
  without a new reason written here.
- Details live in the paper and the runbooks; this file is one line of result and a pointer. Keep it under about 150
  lines: fold old log lines into the items they changed.
- A change to this file alone is committed locally as it is made (the user's standing word, 2026-12-17) and never
  pushed without their word. Everything else follows the runbooks' rules.
- It is public: nothing of a listener's own text, and nothing private.


## Goal

Each voice emulates its source voice perfectly - what is said and how it sounds - balanced with the package's size. The
source is the recipe's TTS model (Phonon now; a better local model will replace it, so a fix should hold whatever the
source is). Judged by measurement against the source's own clips, over seeds; listening is a check, never the decider.


## Scoreboard

Picovox 2.0.13 (4eff67d), measured 2026-12-15 (the voice) and 2026-12-16 (the pronunciation).

| Measure | Now | The source's floor or the target | Seen by |
| --- | --- | --- | --- |
| Distance from the source (fdL12) | 2,117 | about 1,100 (a second take); 750 to 990 (a per-clip fit) | `quality gap` |
| Whisper's word error rate | 0.88% | no worse than the installed voice | `panel eval` |
| Presence, 1.6 to 4 kHz | -0.5 dB | 0 dB (two takes differ by about 0.3) | `quality` |
| Steadiness of voiced sound | -0.17 dB (worst voice -1.02) | 0 dB | `quality` |
| Pitch spread; duration | 95%; 100% | 100% | `quality` |
| Prosody - pauses, contour, emphasis | not measured | the source's | item 4 |
| Unseen text, wrong words per 1,000 | 1.6 (2.0.12: 1.5) | 0 | item 2 |
| The heteronym exam | 1,222 of 1,279 | seeds draw 1,186 to 1,222 | `tools/heteronyms.js` |
| The 20,000 most frequent words not as labeled | 11 | 0 | scratch - item 2 |
| The package, packed | 1,007 KB | about a megabyte | `npm pack --dry-run` |


## Mode

**Idle** - no training is running and nothing is uncommitted. Modes: *probing* (measuring,
no training), *experiment* (seed runs in `build/exp/`), *adopting* (a training in `build/train` and its gate),
*releasing*.

- **Now:** nothing - the list waits for the user's word to start (2026-12-17). Item 2 is first, and has a draft.
- **Waiting for the user:** the word to start.


## The List

Ranked by impact, effort, and what it teaches (high, medium, low). Each item names its first cheap step and what
result ends it.

1. **This file.** Done 2026-12-17.
2. **The unseen-text measure, in the repository** (medium / low / high). The only number that sees what a listener
   hears in a new book: two written-to-order texts spoken as the package speaks them by two modules, every unlabeled
   word, word unlike its label, and heteronym on one blind sheet, judged by a reader who sees only the sheet; the
   paper's Section 9.17, `train/RUNBOOK.md` Section 8 step 8. Its tools are scratch outside the repository. First
   step: the tools as a tested module, the two texts and the 2026-12-16 verdicts with them. The texts' words are never
   labeled. Started 2026-12-17 and set aside: a draft (`~/tmp/picovox-unseen/draft/` on the training machine, with
   its README) reproduces 2026-12-16's 34 and 36 wrong of 22,867; its tests and notes are owed.
3. **Probe: the source labels unseen words** (high / medium / high). Three quarters of the wrong words in unseen text
   are words no label covers, and the last round moved them not at all. The source voices say every word some way:
   have them speak unlabeled words, and let the recognizer vote among candidate pronunciations (as `measure` does for
   heteronyms). First step, no training: a few hundred dictionary words held out of training - how often the vote
   equals the dictionary's first form, against the network's own guess. Ends if the vote is no better than the
   network. Needs Ollama for new speech.
4. **Probe: prosody against the source** (unknown / low to medium / high). Pause placement and length, the pitch
   contour's shape, and emphasis, on the gate's clips, with the source's second take as the floor; the comma pause at
   its 300 ms cap is part of it. No training until it shows a gap larger than the floor.
5. **Generate the missing detail** (high / high / high). The largest part of the distance: a per-clip fit shows the
   synthesizer can reach the source, the network's tracks lack a quarter of the fitted tracks' variance, and the text
   doesn't determine it (the paper's Sections 13.12, 13.13). First step, no training: can a small critic tell fitted
   control tracks from the network's, and by which parameters and rates? A training only after, over seeds.
6. **Small fixes, one batch** (low / low / low): a regnal numeral is an ordinal ("Henry VIII") and "an IV drip" isn't
   a numeral; `tools/heteronyms.js` through the package's sentence path; dictionary possessives out of the G2P's
   training (the rule says them); "nonchalant" and "contemn" (2.0.13's two new errors among frequent
   words).
7. **Weak heteronym readings** (low to medium / medium / medium): "read" past and present first - nothing written to
   order has moved it. Natural book sentences labeled by a reader, never the exam's.
8. **Ready for another source model** (later / medium / medium): a per-voice profile of the source in the data build
   (pitch range and the share over its ceiling, noise by band, pace, pauses), and a check on held-out voices that the
   derived settings carry over.
9. **Closed-class labels as the voices say them** ("was", "because", "toward") - with the next voice training only.
10. **Size** (deferred until the architecture is settled): 6-bit G2P weights (the cheapest cut found), a voice-size
    sweep under the current recipe.

**For future consideration** (the user, 2026-12-17): a text that carries its own pronunciations, and a tool that
lists a text's risky words before it is heard - the certain fix for a name wrong through a whole book, but an API
addition beside the network-only rule.


## Decisions

- 2026-12-14, the user: the source is the target - aspire to match it perfectly, balanced with network size; a better
  TTS model will replace Phonon. No human recordings.
- 2026-12-10, the user: pronunciation accuracy first; size and speed tuning after the architecture is stable.
- Standing, the user: the ear isn't the decider; judge over seeds; never retrain until a gate passes; an overridden
  gate means the gate is fixed in the same change; distillation is out.
- 2026-12-17, the user: this file tracks the plan; per-text pronunciations wait (above).
- 2026-12-17, Claude: item 3 before any more hand labels - hand labels fixed every reported word and no unseen one.


## Dead Ends

- Regression to per-clip fitted parameters, and a small latent for the detail: the change is unpredictable from the
  text and too high-dimensional (2026-12-14; Section 13.12).
- Noise caps and a steadiness loss in the voice's training: the network moves the noise or flutters instead; a
  setting the losses fight is measured per voice after the training (Section 13.13).
- A fixed random phase turn per harmonic: not what the source has (2026-12-14).
- A larger voice network: the 931K teacher was no better than the 283K student (Section 8).
- The G2P: label smoothing, compounds taught by their parts, and a second network for the words the first is unsure
  of - none buys unseen words without paying in common ones (Section 9.17). No smaller width equals 128 units.
- The context network: a wider one, half width, a tagger at run time, and reading neighbors through the G2P's encoder
  (Sections 9.15 to 9.17).
- A possessive taught as a word: the rule is exact (Section 9.17).
- A style classifier for expressive reading (Section 14; dropped in 1.6.0).


## Log

- 2026-12-17: 2.0.13 released and deployed; this file written from the round's results and the 2026-12-15 review.
  Item 2 drafted, then the list set aside at the user's word.
- 2026-12-17: "cy" after a number is cubic yards ("5 cy" was "five sy"), in `lib/lexicon.js`'s unit table and its port;
  pushed, and the apps take it at the next release (the user: no spot deploy).

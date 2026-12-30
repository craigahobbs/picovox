# The pronunciation training's runbook

Instructions for an agent (Claude Opus or Sonnet in Claude Code) asked to run, monitor, and judge a training of the
G2P module (`lib/models/g2pModel.js` - every word's pronunciation, the heteronyms' readings by context, and whether a
word in capitals is spelled), to carry out a round of the engineered training (Section 7), or to handle a batch of
listeners' reports of mispronunciations (Section 8). Read `CLAUDE.md` first; this file doesn't repeat it. The numbers
here were measured on 2026-12-10 (an M3 Max, the speech corpus `phonon-58f58601e4e8`); measure again before relying on
one that decides something.

## 1. Rules

1. Never commit, push, publish, or write `CHANGELOG.md` unless the user asks in that conversation. Never edit
   `lib/models/` by hand - only `make train-install-g2p` writes it, and only when the user asks.
2. One `make` at a time in a checkout. A second `make` that needs a stage the first is still running starts that
   stage again in the same directory. Before starting one: `pgrep -fl "make.*train"`.
3. Never retrain until a gate passes, and never change a seed to pass one. A gate that fails is a result: report it
   with its log line. Judge a change by the spread over seeds (Section 5), not by one training.
4. Never delete `downloads/` (`make superclean`, `rm`). The training speech takes about an hour to generate, needs
   Ollama, and a regenerated corpus is different speech. `make clean` and `make train-clean` are safe.
5. Outside requests are anonymous: a generic User-Agent, no name, e-mail, or project in a URL, header, or payload.
6. A run started outside the `train*` targets (a stage's stamp as the target, a script) needs `caffeinate -i` in front,
   or the Mac sleeps in the middle of it.
7. Stop and ask the user when: a gate fails; the heteronyms stage doesn't reproduce `train/data/g2p-relabel.json`; a
   stage's log has not moved for 15 minutes; Ollama is needed and isn't running; anything asks for a password or a login.
   Don't work around these.
8. Hand labels (a pronunciation in `train/data/g2p-books.json`, a seed sentence or a mapping in
   `train/data/context-labels.json`, a word in `train/data/g2p-capitals.json`) are proposed to the user as a list with
   their evidence, and added when the user agrees - a wrong label is learned as faithfully as a right one.

## 2. The stages

`make -j train-g2p` runs eight stages; each writes `build/train/<stage>.done` when it finishes and its log to
`build/train/logs/<stage>.log` (a stage that runs again keeps its old stamp until it finishes - its log's last line
says where it is). Minutes are on an idle machine (`train/data/train-stages.json`).

| Stage | Needs | Minutes | What it does |
| --- | --- | --- | --- |
| tts-corpus | - | 1 (61 the first time, with Ollama) | The training speech - generated if missing, then aligned |
| tts-readings | tts-corpus | 1 (10 when measured again) | Each heteronym token's reading, measured in the audio (GPU) |
| heteronyms | tts-readings | 1 | The relabeled words - must reproduce `train/data/g2p-relabel.json` |
| g2p-network | - | 31 | The G2P network - 43,000 steps in four stages (base, polish, polish2, focus), one thread |
| context-labels | tts-readings | 4 | The heteronym examples - measured, tagged, seeds, collocations |
| context-network | context-labels | 20 | Four teachers, the context network, and nine cross-validation folds |
| g2p-reading | g2p-network, context-labels | 2-10 | The reading vectors, the ambiguity head, and the spelled head |
| g2p | g2p-reading, context-network | 2 | The export to `build/train/g2pModel.js` and its check - the gate |

What runs again after an edit:

- `train/data/g2p-books.json`, `g2p-fixes.json`, `g2p-words.json`, `g2p-relabel.json`, or the `g2p` recipe: all of
  g2p-network (31 minutes or more), then the labels, both networks' last stages, and the export.
- `train/data/context-labels.json` (seeds, collocations, tag mappings), `context-sentences.json`,
  `heteronyms-test.json`, or `heteronyms-exam.json`: context-labels, context-network, g2p-reading, and g2p - about 25
  minutes. The readings are not measured again.
- `train/data/g2p-capitals.json`: g2p-reading and g2p.
- `train/src/picovox_train/frontend.py`, `lib/models/g2pModel.js`, or a measured word's readings: the readings are
  measured again (10 minutes on the GPU); only the clips whose phones changed are aligned again.

The G2P network is deterministic and doesn't depend on the speech: the same data files give the same weights. The
measurement is reproducible too - measured twice, every token of the same clips had the same reading. What differs
between two trainings of the same repository is the context network's seed, and the speech if it was regenerated.

## 3. Running one

```
pgrep -fl "make.*train"            # nothing running
make -j train-g2p > build/train-g2p.log 2>&1      # run in the background; it prints the report at the end
```

Run it as a background command and wait for it to finish - don't poll it in a loop. Check on it at most every five
minutes, with one command:

```
ls build/train/*.done; for f in build/train/logs/*.log; do echo "$(basename $f): $(tail -1 $f | cut -c1-160)"; done
```

Healthy signs:

- g2p-network: a line every 1,000 steps, `base: step 13000/20000 loss 0.0912 (45.0 ms/step)`. The loss is near 0.9 at
  step 1,000, 0.2 at 3,000, 0.05 at 20,000, and near 0.02 at the end of focus. The step takes about 45 ms on an idle
  machine and 100 to 220 ms when other trainings share it - slow isn't stuck. Each stage ends with a `done in` line of
  its measures.
- tts-readings: `measure: ... is current` (nothing to do), or `ctc N/M tokens` lines for about ten minutes.
- context-network: `teacher 101: train-context: step 8000/10000`, then `train-context:` and `fold K:` lines; it ends
  with a `10 folds: held-out aligned` line.
- g2p-reading: it ends with `train-g2p: spelled head - ...` - none of the spelled strings found read, a few hundred of
  216,000 words found spelled (rare four-letter words), and `the acronyms said as words - 0/158 found spelled`.

A stage is stuck when its log hasn't changed for 15 minutes and its process is still there (`pgrep -fl picovox_train`).
Report it; don't kill another's process. A `gpulock: waiting for build/gpu.lock` line means another training holds the
GPU.

## 4. Reading the result

The last line of `build/train/logs/g2p.log` is the gate:

```
check: build/train/g2pModel.js differs from lib/models/g2pModel.js; regression set default 54/55 (committed 55),
context 58/61 (committed 58), missing 3/3, probe 33/38 (committed 34), names 81/86, acronym 47/47, shouted 54/54;
book err 0.007% (any 0.007%, 88 distinct), top-10K wrong 1, monitor WER 42.62%, held-out WER 58.13%, wikipedia err
0.105% (712 distinct) (committed: ...) - within the tolerances
```

- `identical` - the module reproduced, byte for byte below its header. Nothing changed.
- `within the tolerances` - the gate passed. Compare each number with the committed module's and with Section 5's
  spread, and report the ones that moved.
- `FAILED (...)` - the gate failed, and make stops there. Report the line; Rule 3 applies.

`node tools/heteronyms.js -m build/train/g2pModel.js --show` lists every regression sentence the trained module gets
wrong. Report the sentences that changed from the committed module's list (`node tools/heteronyms.js --show`), not
only the counts.

## 5. What is noise and what isn't

Six trainings of the context network on the same labels, another seed each (2026-12-11 - the shipped training speech's
labels, 2.0.10's: `build/check/seeds-round9.json`; in parentheses, the same recipe's labels of the training speech
before it):

| Measure | Mean | Spread (standard deviation, range) |
| --- | --- | --- |
| Context sentences (of 61) | 60.7 (60.8) | 0.5, 60-61 (0.4) |
| Probes (of 38) | 37.5 (37.0) | 0.5, 37-38 (0.6) |
| Default sentences (of 55) | 55.0 (55.0) | 0, 55-55 (0) |
| The exam (of 1,279) | 1,207.7 - 94.4% (1,204.8 - 94.2%) | 7.3, 1,194-1,218 (5.0) |
| The exam's clue near (955), far (324) | 924.7, 283.0 (925.2, 279.7) | 4.0, 5.0 (3.6, 3.5) |
| The exam's grammar (1,172), meaning (107) | 1,118.5, 89.2 (1,114.8, 90.0) | 4.8, 2.6 (3.8, 2.1) |
| Two trainings' disagreement on sentences neither saw | 2.3% of the heteronym tokens (2.3%) | - |
| Two trainings' disagreement on the regression sentences | 4.7% (4.9%) | - |

The training speech is a draw too - the engine isn't deterministic, and the labels read its measured readings: a third
speech (the first of 2026-12-11's two runs from nothing) read the exam 1,204.5 over six seeds (9.9, 1,186-1,220). Three
speeches' means are within three sentences; a seed's module is anywhere in a range 16 to 34 sentences wide (the shipped
module, the recipe's seed, reads 1,218 - its speech's best of six).

On 2026-12-10, six more seeds of one labels file (7 to 12) scored the exam 1,168.0 (4.7) against the first six's
1,174.5, and differed from them by two seeds on 2 of the 154 regression sentences, by one on 5, and by none on 147.

And the G2P network over two seeds and two label sets: book-token error 0.005-0.008%, top-10K wrong 0-1, Wikipedia
error 0.08-0.11%, monitoring WER 41.5-43.4%, held-out WER 56.5-59.0%. (2026-12-16's three trainings, their label sets a
few words apart: 0.004-0.007%, 0-2, 0.074-0.099%, 41.9-43.2%. The held-out words' labels were corrected that day -
twelve conversion artifacts - so their WER starts again: the installed module's 58.5% on them, the retrained 55.2%.)

The context network's folds gate (`10 folds: held-out aligned`) drew 87.5%, 87.7%, 87.7%, and 88.3% over four
trainings of this training speech's labels (2.0.10's - installed - a baseline retrain, and 2026-12-16's with and
without the side task: "read" 240 to 242 of 285, "lives" 202 to 203 of 221) against a majority of 68.2% - 19.3 to 20.1
points. Its margin is 18 points (the recipe's `context.gate.margin`; 20 until 2026-12-16, when three of the four
would have failed it by one to four tokens of 506).

So: one sentence more or less on the context or default set, two on the probes, fifteen on the exam (a point), or one
sentence wrong in two more seeds of six, is the seed. The same sentence wrong in most seeds is the labels - a pattern
with no example, or a source that labels it wrong. The one sentence wrong in a quarter or more of six seeds now: "He
noted every minute change" (2) - and 18 of the exam's in every one of six (the far sentences are 87.3%, the near
96.8%). A second measure beside the exam's score - it changes no score and no gate - is the close misses (`node
tools/heteronyms.js --show`: the module's 61 misses are 45 plain and 16 close): a miss is close when the reading
said differs by stress alone ("transfer", "incline" - rendered, the stressed vowel a third longer, and a listener
didn't notice it) or by a final S or Z alone ("close", "house" - hardly rendered at all), or speakers say the
sentence either way (the exam's `firm` false); the paper's Section 9.16 measured them. A change of the G2P network's
labels moves
a few hundred rare words either way: 66 added pronunciations raised the Wikipedia error from 0.085% to 0.105% - the
network is full at 128 units, and a new label displaces rare words.

A word no label covers is a draw as well: its reading changes from one training to the next while every aggregate
stays where it was (2026-12-16: the installed recipe trained again said "Maverik", "touchscreen", and "subnet" right,
and other such words wrong). So a reported word gets a label - it isn't fixed by a training that happens to say it -
and a change's effect on unlabeled words is read from the aggregates (the monitoring and held-out words) and from a
text nobody labeled (Section 8, step 8), never from the reported words.

## 6. After a training (when the user asks)

1. The package's tests with the trained module. The hook resolves both generated modules in `TRAIN_MODELS`, so after
   `make train-g2p` alone (no trained voice) give it a directory with the trained G2P and the committed voice - without
   `voiceModel.js` there, the API's test file waits forever:
   `mkdir -p build/train-models && cp build/train/g2pModel.js lib/models/voiceModel.js build/train-models/`, then
   `NODE_OPTIONS="--import=$PWD/tools/trainmodels.js" TRAIN_MODELS=build/train-models node --test "test/**/*.js"`
2. `make train-install-g2p` - the trained module into `lib/models/`.
3. `make commit` - every test, lint, and 100% coverage, in JavaScript and Python. A test that names a pronunciation the
   module changed is updated to the new one only if the new one is right; otherwise it is a regression to report.

## 7. A round of the engineered training

The aim: no errors on what listeners commonly hear, and the same readings from one training to the next. Each round
finds the errors' causes, fixes the labels that cause them, proves the fix over seeds, and only then trains.

1. **The ledger.** For every regression sentence wrong in the committed module or in most seeds, and the 30 most
   frequent wrong words of each evaluation text (`python -m picovox_train.g2p evaluate MODULE --relabel
   train/data/g2p-relabel.json --out FILE`), name the cause: the label is wrong; the label is right and wasn't learned;
   there is no label; or the input doesn't hold the answer (meaning outside the window). Each has its own
   remedy - don't add seeds against a wrong label.
2. **The trust table.** `python -m picovox_train.contextcheck trust --dir build/train/context [--words WORD,...]
   [--out FILE]` (seconds - spaCy, so the training environment's Python): for each heteronym with hand-labeled
   sentences, the tag mapping scored on them (the tagger's tag of each seed sentence, through
   `contextlabels.tag_reading`, against the seed's reading - right, wrong, or unmapped, the wrong sentences listed), and
   the word's measured tokens by tag and previous word against the mapping. A word whose mapping is wrong on a tenth of
   its hand labels or more is flagged (`*`) and has a pattern to narrow or remove - found on 2026-12-10: "invalid" (the
   books' adjective is the sick person - 81 wrong examples, removed), "contract" (the verb after a plural noun tagged a
   noun - 26 of 40, open), "read" (the engine says the past tense "reed" after a noun subject, and the tagger misses
   imperatives after an adverb - seeds added). The audio contexts are the evidence for a mapping: a context joins a
   mapping when the audio agrees on 95% or more of its tokens ("the audio fixes", with 5 tokens or more - `--least`),
   or when grammar fixes it; "the mapping DISAGREES" marks a context where the audio fixes another reading.
3. **The labeling list.** `python -m picovox_train.contextcheck list --dir build/train/context --work DIR --out
   LIST.json --report LIST.md [-j 4]` (the teachers' trainings - none when the seed check of the same labels and
   settings trained them in the same work directory - then two minutes): every unlabeled window of the ambiguous
   words in the training books, read by four teachers of different seeds, grouped by the word and the items before and
   after it, and ranked by how often it is heard times how much the teachers disagree (the word's frequency in the
   listeners' texts times the share of its book tokens where the teachers split). Each group has its windows, the
   teachers' split, the tags and the tag mapping's readings, the audio's in the same pattern, and a suggestion where
   the mapping or the audio fixes it. Propose the top of the list to the user with a suggested label each (Rule 8) -
   label a pattern, not its windows. Register matters: the books are novels - third person, past tense; listeners hear
   recipes, manuals, and documentation - imperatives, the second person, modern senses. (The G2P's unlabeled words
   where two seeds' networks differ, by their count in the listeners' texts, are still ranked by hand.)
4. **Written sentences, for a reading the books lack.** Where a reading is thin or its register is missing (the
   exam's words with the most misses - `node tools/heteronyms.js --show`; a report's pattern), sentences are written
   to order: `python -m picovox_train.contextwrite brief --words WORD,... [--count 40] --out BRIEF.md` writes the
   writer's brief (the instructions - every grammatical frame of each reading, its topics, the listeners' registers -
   and each reading's phones and meaning); give it to a writer that hasn't seen the exam (a Sonnet subagent told to
   read the brief and no other file, some ten words a writer - 800 sentences in three minutes), then `python -m
   picovox_train.contextwrite add WRITTEN.json ...` prints each reading's meaning and count and what was dropped (the
   word not once, a regression or exam sentence's three items each side, a window twice, a reading whose meaning
   isn't the file's - the other reading's sentences under these phones). **Read every meaning against its phones**
   - a meaning on the wrong reading is forty wrong labels - and a sample of each reading's sentences; then `--write`
   adds them to `train/data/context-sentences.json` (seeds - the labels read them with `context-labels.json`'s). On
   2026-12-10, 40 sentences a reading of 18 words raised those words' exam score from 67.4% to 81.6%, the others'
   unchanged. What the review of that day's seven writers removed (remove a reading's entry from the writer's file
   before adding it): a meaning on the wrong reading ("confound" with the first syllable stressed written as the
   oath "Confound it!", which is said con-FOUND); readings a writer calls debatable or contrived ("madame", the
   surname "Rouse", both of "redress", "address" the speech); accent variants (the "SH" readings of "associates"
   - tell the writer to skip them); and stock phrases a writer's script had put before a third of its sentences
   ("As a rule, ..." - stripped). A reading that is a proper name ("Polish") is written inside the sentence, as the
   brief says: at a sentence's start it is the imperative's spelling.

   **Far sentences, for the clue the near ones never put far.** `brief --far` writes the far sentences' brief: what
   decides the reading is four or more words from the word, and the three words each side don't settle it (a verb
   far from its subject, a noun at the end of a list, a tense fixed at the sentence's far end). They and the window
   work together, neither alone (six seeds each, the exam of 1,279, 2026-12-11 - 24 far sentences a reading of the 21
   words with the most far misses):

   | Window (items each side) | 2.0.9's labels | With the far sentences |
   | --- | --- | --- |
   | 3 | 1,172.7 | 1,182.8 |
   | 6 | 1,170.2 | 1,183.7 |
   | 8 | | 1,197.5 |
   | 10 | 1,174.2 | 1,200.5 |
   | 14 | | 1,199.8 |

   Far sentences of 36 more words raised it to 1,206.2 - and "He wrote with a lead pencil" from wrong in no seed to
   wrong in three: the far "lead" sentences had "a lead" (the clue, the leash) and none of the metal before a noun.
   Sixty sentences of "lead" before a noun (both readings - "lead pipe", "lead singer") put it right (wrong in one
   seed; the exam 1,204.8). A writer's sample is read as before - one of the five gave a verb's 24 sentences the
   noun's phones ("advocate"), found by reading two sentences of each reading; the check drops such a reading now.
   The network's width was tried with them: half (24 units) scored the exam 1,198.8 and the context sentences 58.8
   of 61 (48 units: 1,206.2 and 60.3 on the same labels) - at the window of three the two had scored the same - and
   double (96 units) 1,209.3 and 60.2, within the seeds' spread: the width stays.
5. **Prove it over seeds, before the long training.** A change of the context labels is tried on the context network
   alone: build the labels to a scratch directory (`python -m picovox_train.contextlabels labels --out DIR`, with
   `aligned.jsonl`, `aligned-tags.jsonl`, and `books.jsonl` copied from `build/train/context/`), then the seed check of
   the labels before and after - `python -m picovox_train.contextcheck seeds --labels DIR/labels.json --work DIR/check
   --out DIR/seeds.json -j 4` (four teachers and six networks of six seeds, each scored on the regression sentences; the
   work directory keeps them, so a run again trains only what changed, and the list of the same labels reuses the
   teachers) - and compare them: `python -m picovox_train.contextcheck compare BEFORE.json AFTER.json --target
   "SENTENCE" ...` accepts the change when its target sentences are right in at least five of six seeds, no other
   sentence is wrong in three more seeds than before, and the means of Section 5's table are no lower than before by
   more than their spread (it prints accept or reject, with the reasons - three, not two: on 2026-12-10 one labels
   file's seeds 1 to 6 and 7 to 12 differed by two seeds on 2 of the 154 sentences, the two a comparison had just
   rejected those labels for, and by more on none; a sentence the labels really broke - "She plays the bass well", after
   26 written sentences of a verb and "the bass", the fish - went from 0 seeds to 5). About 30 minutes with four workers
   on a shared machine; the full training's one seed then confirms it.
6. **Train** (Sections 3 and 4), and report: the ledger's causes, each label changed with its evidence, the six seeds'
   table before and after, the gate's line, and the sentences that changed.

A round changes labels, never the test: a regression sentence is added for a listener's report in its own words, and
a seed sentence never reuses a probe's word pairs. Sort new regression sentences by what decides them - grammar (it
must pass in every seed) or meaning (it is tracked by its mean over seeds) - and say which in the report.

## 8. A batch of listeners' reports

A report is a text and how a word of it should be said (a GitHub issue's lines, or the user's own). Every report goes
through steps 1 to 5; the batch through steps 6 to 9 once. Don't skip a step because a report looks simple - the
2026-12-10 batch's four lines had four different causes.

1. **Read the reports as written.** An issue anonymously (Rule 5 - its own address is the one place the project is
   named): `curl -sA curl https://api.github.com/repos/OWNER/REPOSITORY/issues/NUMBER` (`.../issues?state=open` lists
   them; `gh` isn't needed). Keep each report's text exactly - its capitals, spacing, and punctuation are evidence.
2. **Hear it.** `node tools/pronounce.js "TEXT" ...` prints what the shipped module says: each phrase's words as the
   front end speaks them, their phones, and `*` on a word whose reading the context network chose (`-m MODULE` for
   another module - the last release's, `git show vX.Y.Z:lib/models/g2pModel.js > FILE`, when a report says it used
   to be right). It speaks as the package does - sentence by sentence, each sentence's text for speaking (its dashes,
   its Roman numerals): a heteronym is chosen from its own sentence's words, so give the report's whole sentence. A
   report that isn't reproduced is answered with that output, not fixed.
3. **Name the part that decided it** - by the output, not by the report's guess:

   | What the output shows | The part | The fix | Its regression sentence | Trains again (Section 2) |
   | --- | --- | --- | --- | --- |
   | The words spoken aren't the text's - a number, a unit, an abbreviation, a symbol, a letter | The front end | `lib/lexicon.js` and its port `picovox_train/frontend.py` (the parity checks - `CLAUDE.md`) | A unit test of each (`test/testLexicon.js`, `tests/test_frontend.py`) | Nothing |
   | A word in capitals is spelled and should be read, or read and should be spelled | The G2P's spelled head | `train/data/g2p-capitals.json` (`read`, `spelled`, `alone`) | `train/data/capitals-test.json` - kind `shouted` (read) or `acronym` (spelled) | g2p-reading, g2p |
   | A word marked `*` says the wrong one of its readings | The context network | `train/data/context-labels.json` - a tag mapping, a collocation, seed sentences - or written sentences, `context-sentences.json` (Section 7) | `train/data/heteronyms-test.json` - kind `context` (or `default`, the common reading) | 25 minutes |
   | A word with two readings isn't marked `*` | The ambiguity head's labels | `context-labels.json` `words` (a reading the dictionary lacks: `missing`) | `heteronyms-test.json` - kind `missing` | 25 minutes |
   | A word without a mark is said wrong - a name, a new word, an acronym said as a word | The G2P network | A pronunciation in `train/data/g2p-books.json` `labels` | `train/data/names-test.json` (or `capitals-test.json`, an acronym) | All of g2p-network - 31 minutes or more |
   | The phones are the dictionary's, and the word sounds wrong - a vowel that glides between two ("wa-ah") | The word's label against the voices: the source voices say another of the dictionary's forms, so the voice model learned a blend (`picovox_train.measure --said WORD` - a closed-class word's form is never measured) | The form the voices say, in `train/data/g2p-books.json` `labels` - when the votes are 10 or more and all for it (fewer: with a word of the same shape that has them) | `train/data/names-test.json` | All of g2p-network - 31 minutes or more (the voice isn't trained again: it says the new phones as it learned them in other words) |
   | The words and phones are right, and a pause is too long, too short, or missing | The voice model's durations (a comma's pause is the model's own, at most `lib/synthesis.js` `maxCommaPause`) | Not this runbook's: a voice change, judged by measurement (`CLAUDE.md`) - report the measurement | None - `node tools/pauses.js "TEXT"` is the measurement: each voice's pauses as shipped and as the model alone predicts them | The voice |

   A possessive is its word with its -s (the front end's rule - `lib/lexicon.js` `suffixedPhones`): a possessive said
   wrong is its word said wrong, so the word is labeled, never the possessive - the network isn't asked of it.
   One report can have two parts ("JSON": read, not spelled - and its pronunciation). A pause isn't a pronunciation:
   measure it, compare it with the same voices' pauses at a clause's comma, and report it (2026-12-10: "century-old,
   dusty files" pauses 335 to 380 ms in every voice, at the cap - the model predicts 370 to 465 ms there, more than at
   a clause's comma; the source voices paused a median 215 ms at a comma between two adjectives, 280 ms at the others,
   and the model, which reads phones, can't tell the two apart - open).
   A word that sounds wrong with the dictionary's phones (2026-12-10: Michael's "It wasn't necessary" heard as
   "wa-ah") is measured twice. The voices: `python -m picovox_train.measure --said "wasn't"` prints the source
   voices' votes among the word's forms ("wasn't": 0 of 29 as labeled, 29 the dictionary's second form, "wuzn't";
   without words, every closed-class word - its form is the dictionary's first, unmeasured). The package: the word
   rendered in every voice with each form and voted on the same way (72 clips a form - six sentences, twelve voices):
   as labeled, the recognizer couldn't decide in 52 of 72 (every voice, not Michael's alone - a blend), with the
   voices' form it heard that form in 71. Only a blend is fixed: "was", "because", "toward", "without", "our", and
   "yours" are also labeled with a form the voices never say, and the package says them as the voices do (66 to 72
   of 72) - the voice model learned each frequent word's label as its sound, so their labels stay until a voice
   training. Fixed that day: "wasn't", "aren't" (0 of 10 as labeled; undecided in 35 of 72, then right in 67), and
   "weren't" (0 of 4 - with "aren't", the same shape; right in 66). Not fixed, the voices' votes too few: "ours",
   "yourselves", "cannot", "we're".
4. **The regression sentence first.** The report in its own words, in its part's file, before any fix - and `node
   tools/heteronyms.js --show` must list it as a miss. It is never a seed sentence, and the exam
   (`train/data/heteronyms-exam.json`) is never edited for a report: the exam is the fixed measure a fix is judged on.
5. **The pattern, not the sentence.** A report is one instance of something the labels lack or have wrong: name the
   cause (Section 7 step 1) and find the pattern - the word's exam misses (`node tools/heteronyms.js --show --show-exam
   | grep " WORD "`), its row of the trust table, its groups in the labeling list (Section 7 steps 2 and 3) - written
   sentences (step 4) where a reading is thin; for a capital or a name, its neighbors (the other acronyms said as
   words, the other names of the book). The fix labels the pattern; the report's sentence then passes because the
   pattern is learned. Propose the labels to the user (Rule 8).
6. **Prove it over seeds** (Section 7 step 5) - every heteronym report a `--target` of the comparison, and the exam's
   means (all, near, far, grammar, meaning) no lower than before by more than their spread. A front-end fix is proved
   by its tests and the parity checks; a capital or a pronunciation by the one training's gate (its kinds have no seed
   check).
7. **Train once** (Sections 3 and 4), then Section 6: the package's tests with the trained module, `make
   train-install-g2p`, `make commit`. Hear every report again (`node tools/pronounce.js`) with the installed module.
8. **Report** a table - each report: what was said, the part, the cause, the fix, and its evidence (right in how many
   of six seeds; the gate's line) - then the exam and Section 5's table before and after, the sentences that changed
   either way, and what isn't fixed and why. A report fixed in one seed's training but not in five of six is reported as
   not fixed. The reports say nothing of a text nobody labeled, so a batch that changes the G2P's labels is also
   measured on two (`picovox_train.unseen`; the paper's Section 9.17) - written to order by a writer who saw nothing of
   the project, spoken as the package speaks them, by the installed module (its file, `git show
   vX.Y.Z:lib/models/g2pModel.js > FILE`, once the trained one is installed) and the trained one:

   - `python -m picovox_train.unseen sheet OUT INSTALLED TRAINED` - the sheet of what has no verdict yet: every word no
     label covers, every word said unlike its label, and every heteronym in its sentence, each pronunciation once,
     shuffled, the modules unnamed.
   - A reader who sees only `OUT.txt` judges every line "ok", "borderline", or "wrong", with a note.
   - `python -m picovox_train.unseen judged OUT.json VERDICTS.json` keeps the verdicts (`train/data/unseen.json`), and
     `python -m picovox_train.unseen report INSTALLED TRAINED` counts the wrong words per 1,000. Both modules have no
     word unjudged, or they aren't compared: a changed label leaves the old module's word without a verdict.

   Report each module's figure, and which words decide the difference (a name repeated through a text can be all of it).
   The texts' words are never labeled - a text that taught the labels is no longer unseen.
9. **Release, when the user asks** (Rule 1): the work's commit; the changelog and the version in a second commit;
   `main` pushed and the site built and pushed (`make gh-pages`) before saying it is ready to publish; publishing and
   closing the issue are the user's.

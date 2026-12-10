# The pronunciation training's runbook

Instructions for an agent (Claude Opus or Sonnet in Claude Code) asked to run, monitor, and judge a training of the
G2P module (`lib/models/g2pModel.js` - every word's pronunciation, the heteronyms' readings by context, and whether a
word in capitals is spelled), or to carry out a round of the engineered training (the last section). Read `CLAUDE.md`
first; this file doesn't repeat it. The numbers here were measured on 2026-12-10 (an M3 Max, the speech corpus
`phonon-58f58601e4e8`); measure again before relying on one that decides something.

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
- `train/data/context-labels.json` (seeds, collocations, tag mappings) or `heteronyms-test.json`: context-labels,
  context-network, g2p-reading, and g2p - about 25 minutes. The readings are not measured again.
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

Six trainings of the context network on the same labels, another seed each (2026-12-10):

| Measure | Mean | Spread (standard deviation, range) |
| --- | --- | --- |
| Context sentences (of 61) | 59.7 | 0.75, 59-61 |
| Probes (of 38) | 33.7 | 1.1, 32-35 |
| Default sentences (of 55) | 54.8 | 0.4, 54-55 |
| Two trainings' disagreement on sentences neither saw | 2.3% of the heteronym tokens | - |

And the G2P network over two seeds and two label sets: book-token error 0.005-0.008%, top-10K wrong 0-1, Wikipedia
error 0.08-0.11%, monitoring WER 41.5-43.4%, held-out WER 56.5-59.0%.

So: one sentence more or less on the context or default set, or two on the probes, is the seed. The same sentence wrong
in most seeds is the labels - a pattern with no example, or a source that labels it wrong. The sentences wrong in most
seeds now: "The bass swam away", "Cold makes the metal contract", "Wet ropes contract as they dry", "He noted every
minute change" (meaning decides them, or the tagger calls the verb a noun). A change of the G2P network's labels moves
a few hundred rare words either way: 66 added pronunciations raised the Wikipedia error from 0.085% to 0.105% - the
network is full at 128 units, and a new label displaces rare words.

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
   there is no label; or the input doesn't hold the answer (meaning outside the seven-word window). Each has its own
   remedy - don't add seeds against a wrong label.
2. **The trust table.** For each heteronym with hand-labeled sentences, score the tag mapping on them (the tagger's tag
   of each seed sentence, through `contextlabels.tag_reading`, against the seed's reading), and score the audio on the
   measured tokens whose reading grammar fixes. A word whose mapping is wrong on a tenth of its hand labels or more has
   a pattern to narrow or remove - found on 2026-12-10: "invalid" (the books' adjective is the sick person - 81 wrong
   examples, removed), "contract" (the verb after a plural noun tagged a noun - 26 of 40, open), "read" (the engine
   says the past tense "reed" after a noun subject, and the tagger misses imperatives after an adverb - seeds added).
   The tokens of one word by tag and previous word against their measured readings are the evidence for a mapping
   (`build/train/context/aligned.jsonl`, `aligned-tags.jsonl`): a context joins a mapping when the audio agrees on
   95% or more of its tokens, or when grammar fixes it.
3. **The labeling list.** Rank what has no label by how often it is heard times how much trainings disagree on it: the
   context network's windows where teachers of different seeds choose differently, by the word's frequency; the G2P's
   unlabeled words where two seeds' networks differ, by their count in the listeners' texts. Propose the top of the
   list to the user with a suggested label each (Rule 8). Register matters: the books are novels - third person, past
   tense; listeners hear recipes, manuals, and documentation - imperatives, the second person, modern senses.
4. **Prove it over seeds, before the long training.** A change of the context labels is tried on the context network
   alone: build the labels to a scratch directory (`python -m picovox_train.contextlabels labels --out DIR`, with
   `aligned.jsonl`, `aligned-tags.jsonl`, and `books.jsonl` copied from `build/train/context/`), train teachers and six
   networks of six seeds (`picovox_train.context`'s `teacher_task` and `train_student`), and score each on the
   regression sentences. Accept the change when its target sentences are right in at least five of six seeds, no other
   sentence is wrong in two more seeds than before, and the means of Section 5's table are no lower than before by
   more than their spread. About 15 minutes; the full training's one seed then confirms it.
5. **Train** (Sections 3 and 4), and report: the ledger's causes, each label changed with its evidence, the six seeds'
   table before and after, the gate's line, and the sentences that changed.

A round changes labels, never the test: a regression sentence is added for a listener's report in its own words, and
a seed sentence never reuses a probe's word pairs. Sort new regression sentences by what decides them - grammar (it
must pass in every seed) or meaning (it is tracked by its mean over seeds) - and say which in the report.

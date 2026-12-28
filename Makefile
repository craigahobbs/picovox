# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE


# The published site (make gh-pages) - the API documentation (build/doc/), the paper (paper/, at /paper/), and
# make train's pinned book texts (the bundle train/data/books.json records, at /books/)
GHPAGES_SRC := build/site/


# Download javascript-build
JAVASCRIPT_BUILD_DIR ?= ../javascript-build
define WGET
ifeq '$$(wildcard $(notdir $(1)))' ''
$$(info Downloading $(notdir $(1)))
$$(shell [ -f $(JAVASCRIPT_BUILD_DIR)/$(notdir $(1)) ] && cp $(JAVASCRIPT_BUILD_DIR)/$(notdir $(1)) . || $(call WGET_CMD, $(1)))
endif
endef
WGET_CMD = if command -v wget >/dev/null 2>&1; then wget -q -c $(1); else curl -f -Os $(1); fi
$(eval $(call WGET, https://craigahobbs.github.io/javascript-build/Makefile.base))
$(eval $(call WGET, https://craigahobbs.github.io/javascript-build/jsdoc.json))


# Include javascript-build (jsdom - the development pages' tests)
USE_JSDOM := 1
include Makefile.base


# The site: the documentation, the paper, and the books bundle beside it
.PHONY: site
site: doc
	rm -rf build/site
	mkdir -p build/site
	rsync -a build/doc/ build/site/
	rsync -a paper/ build/site/paper/
	PYTHONPATH=train/src python3 -B -m picovox_train.books publish build/site

_gh-pages: site


# The development tools are linted and covered, too; the generated model modules (lib/models/) aren't linted
LINT_ARGS := $(LINT_ARGS) tools/ --ignore-pattern 'lib/models/**'
COVER_ARGS := $(COVER_ARGS) --test-coverage-include='tools/**'


# The voice lab (tools/voicelab/) staged with the package's lib/ in build/voicelab/ - published as an artifact (Claude's
# questions and the answers in its db store; index.html the page, the rest its files) or served locally (make train-check's
# blind A/B - tools/trainab.js).
# VOICELAB_TRAINED - a directory with a trained voice (make train-check's TRAIN_DIR), staged beside the shipped models
# as build/voicelab/trained/voiceModel.js
VOICELAB_TRAINED ?=

.PHONY: voicelab
voicelab:
	rm -rf build/voicelab
	mkdir -p build/voicelab/picovox
	rsync -a tools/voicelab/ build/voicelab/
	rsync -a lib build/voicelab/picovox/
ifneq '$(VOICELAB_TRAINED)' ''
	mkdir -p build/voicelab/trained
	cp $(VOICELAB_TRAINED)/voiceModel.js build/voicelab/trained/
endif


# The training package (train/ - a python-build package, picovox_train): make commit runs its gate too (its unit tests,
# pylint, and 100% branch coverage - make -C train commit), and make clean cleans it
.PHONY: commit-train
commit: commit-train
commit-train: parity
	$(MAKE) -C train commit


# The package's outputs of the parity checks' inputs (tools/parity.js - build/parity-outputs.json), which the training
# package's tests check its Python port against
.PHONY: parity
parity:
	$(NODE_SHELL) node tools/parity.js


# The Python virtual environment for make train - build/venv-train from train/requirements.txt (the training, the
# listener models, and the part-of-speech tagger); it runs the training package from its source (PYTHONPATH=train/src -
# TRAIN_SRC). PYTHON_VENV is the Python that creates it (3.12 through 3.14 are known to work). CMAKE_BUILD_PARALLEL_LEVEL
# (default, every core) is the source builds' jobs - Praat (parselmouth) on Linux ARM, which has no wheel, otherwise
# builds serially.
PYTHON_VENV ?= python3
CMAKE_BUILD_PARALLEL_LEVEL ?= $(shell getconf _NPROCESSORS_ONLN)

build/venv-train.build: train/requirements.txt
	rm -rf build/venv-train
	$(PYTHON_VENV) -m venv build/venv-train
	build/venv-train/bin/pip -q install --upgrade pip
	CMAKE_BUILD_PARALLEL_LEVEL=$(CMAKE_BUILD_PARALLEL_LEVEL) build/venv-train/bin/pip -q install -r train/requirements.txt
	touch $@


# make train - both generated models from a clean checkout, by the recipe train/data/train.json, trained to their gates in
# TRAIN_DIR (TRAIN_DIR/g2pModel.js and voiceModel.js - lib/models/ unchanged): make train-g2p (the G2P and the heteronym
# relabeling, CPU) and make train-voice (the voice - its data and its two training stages, GPU) at once, then the report (each
# model's size and scores, and whether it differs from the committed module - picovox_train.trained report). The gates:
# the G2P - identical to the committed module below its header, else within the recipe's tolerances; the voice - no
# worse than the shipped model on the listener panel (Whisper's word error rate, and the gap to the training speech).
# Each stage is a stamp in TRAIN_DIR; make -j train runs the
# independent stages at once - the GPU stages one at a time (picovox_train/gpulock.py: two at once each run at about
# half speed), the CPU stages beside them (the G2P, the data builds, the voice's word error rates, and the listening samples). The
# voice data is built with the committed G2P (the G2P is deterministic, so its training reproduces it; a G2P installed
# that differs makes the next make train rebuild the voice).
#
# The flow: make train; the training dashboard (its gates and listening samples); make train-check (the package's tests
# with the trained models, and the voice lab staged with them for the blind A/B against the shipped models); then make
# train-install (the trained models that differ into lib/models/). make train-check and train-install fail until make
# train has trained both models.
TRAIN_DIR ?= build/train

# A voice experiment's run - another directory and the trainer's arguments over the recipe's, both stages (a seed, a
# setting): make -j train-voice TRAIN_DIR=build/exp/NAME TRAIN_VOICE_ARGS='--seed 2' (train/RUNBOOK-VOICE.md)
TRAIN_VOICE_ARGS ?=
TRAIN_SRC := $(CURDIR)/train/src
TRAIN_PYTHON := env PYTHONPATH=$(TRAIN_SRC) build/venv-train/bin/python -B
TRAIN_ENV := NN_DATA_DIR=$(TRAIN_DIR)/data NN_RUNS_DIR=$(TRAIN_DIR)/runs NN_EVAL_DIR=$(TRAIN_DIR)/eval

# The CPU stages that run beside a GPU stage (the G2P chain, the heteronym check, the baseline's evaluation, the
# samples) at the utility QoS: CPU work beside a GPU stage shares the unified memory's bandwidth - three memory-bound
# jobs at the default QoS slowed stage B 53%, at utility 15%, at background 1% (but 4.6x slower themselves)
BESIDE := taskpolicy -c utility
# (the GPU stages hold the GPU lock - the machine's, whatever the TRAIN_DIR - and use two CPU threads: more don't speed a
# step, and the CPU stages beside them would oversubscribe the cores)
GPU := OMP_NUM_THREADS=2 $(TRAIN_PYTHON) -m picovox_train.gpulock build/gpu.lock --
TRAIN_RUNS := $(TRAIN_DIR)/runs

# The bookkeeping, for the training dashboard (tools/dashboard/): each stage's start, end, and failure in
# $(TRAIN_DIR)/stages.jsonl and each command's output also in $(TRAIN_DIR)/logs/<stage>.log (tools/trainstage.sh), and the
# CPU, GPU, and memory use with the running stages every 20 seconds in $(TRAIN_DIR)/util.log (tools/trainutil.sh, for the
# life of make - a stage's start starts it if none runs: $$PPID, expanded by the recipe line's shell, is make's pid). The
# stages, their dependencies, and their expected times are train/data/train-stages.json's (test/testTrainStages.js checks
# it against these targets).
STAGE = tools/trainstage.sh $(TRAIN_DIR) $(basename $(@F)) $$PPID

# Record a make target's run in stages.jsonl (the training dashboard shows its stages), and keep the Mac awake while make
# runs: macOS's caffeinate until make exits - finished, failed, or interrupted - on AC power with the lid closed too (-s;
# idle sleep paused one run's stage B for 28 minutes); elsewhere, nothing
TRAIN_TARGET = @mkdir -p $(TRAIN_DIR) && printf '{"event": "target", "target": "%s", "time": %s}\n' $@ "$$(date +%s)" >> $(TRAIN_DIR)/stages.jsonl; \
	if command -v caffeinate >/dev/null; then nohup caffeinate -i -s -w $$PPID >/dev/null 2>&1 & fi

# The targets' final stages - the voice's (its package, gate, and listening samples) and the G2P's (its gate and the
# heteronym relabeling's)
TRAIN_VOICE := $(TRAIN_DIR)/package.done $(TRAIN_DIR)/voice-eval.done $(TRAIN_DIR)/samples-reference.done \
	$(TRAIN_DIR)/samples-voice-b.done
TRAIN_G2P := $(TRAIN_DIR)/g2p.done $(TRAIN_DIR)/heteronyms.done
TRAIN_REPORT := $(TRAIN_PYTHON) -m picovox_train.trained report $(TRAIN_DIR)

# make train's check, before its first stage - what a run needs that the repository doesn't hold: the programs (Node,
# and for the voice whisper-cli) and, with the training speech's clips to generate, the TTS engine (its environment built
# first - picovox_train.trained needs)
TRAIN_NEEDS = $(MAKE) --no-print-directory build/venv-train.build && $(TRAIN_PYTHON) -m picovox_train.trained needs

# Fail unless make train has trained the models - their stamps: the voice's package.done, the G2P's g2p.done (make
# train-check and the train-installs)
TRAINED = @for stamp in $(1); do test -f $(TRAIN_DIR)/$$stamp || \
	{ echo "make $@: no trained model ($(TRAIN_DIR)/$$stamp) - make train first"; exit 1; }; done

# (the needs' check and the power check first, alone - its prompt has the terminal - then the stages, in parallel with
# make -j, then the report)
.PHONY: train train-voice train-g2p train-check train-install train-clean
train:
	$(TRAIN_TARGET)
	@$(TRAIN_NEEDS) --voice
	@tools/trainpower.sh
	@$(MAKE) --no-print-directory $(TRAIN_VOICE) $(TRAIN_G2P)
	@$(TRAIN_REPORT)

train-voice:
	$(TRAIN_TARGET)
	@$(TRAIN_NEEDS) --voice
	@tools/trainpower.sh
	@$(MAKE) --no-print-directory $(TRAIN_VOICE)
	@$(TRAIN_REPORT)

# make train-g2p - the G2P alone, on every core (G2P_STANDALONE_JOBS workers at the default QoS, not after the voices'
# data build)
train-g2p:
	$(TRAIN_TARGET)
	@$(TRAIN_NEEDS)
	@$(MAKE) --no-print-directory G2P_STANDALONE=1 G2P_JOBS=$(G2P_STANDALONE_JOBS) CONTEXT_JOBS=$(G2P_STANDALONE_JOBS) BESIDE= $(TRAIN_G2P)
	@$(TRAIN_REPORT)

# make train-check - the trained models checked before they're installed: the package's tests with them in place of
# lib/models/'s (tools/trainmodels.js - lib/models/ unchanged), then the blind A/B of the trained voice against the shipped
# one (tools/trainab.js - the voice lab served locally, build/voicelab with the trained voice; the answers and the report
# in TRAIN_DIR/listen - a rerun resumes, or after a finished round starts the next; the report counts every round)
train-check:
	$(call TRAINED,package.done g2p.done)
	NODE_OPTIONS='--import=$(CURDIR)/tools/trainmodels.js' TRAIN_MODELS=$(TRAIN_DIR) node --test $(NODE_TEST_ARGS)
	@$(MAKE) --no-print-directory voicelab VOICELAB_TRAINED=$(TRAIN_DIR)
	node tools/trainab.js --lab build/voicelab --out $(TRAIN_DIR)/listen --summary $(TRAIN_DIR)/eval/summary.json

# make help - javascript-build's usage, and the train flow
help:
	@echo
	@echo 'The train flow:'
	@echo '  make -j train        train both models to their gates in build/train/ and report them (lib/models/ unchanged)'
	@echo '                       - watch it on the dashboard: python3 -m http.server, then http://localhost:8000/tools/dashboard/'
	@echo '  make train-check     the package'"'"'s tests with the trained models, then the blind A/B of the trained voice'
	@echo '                       against the shipped one in your browser - its report and recommendation print at the end'
	@echo '  make train-install   the trained models that differ into lib/models/ - then make commit, and commit them'
	@echo '  (make -j train-voice or train-g2p, make train-install-voice or train-install-g2p - one model;'
	@echo '   make train-clean - remove build/train for a from-scratch run)'

# make train-install - the trained models that differ from the committed ones into lib/models/; make
# train-install-voice and train-install-g2p - one model
.PHONY: train-install-voice train-install-g2p
train-install:
	$(call TRAINED,package.done g2p.done)
	$(TRAIN_PYTHON) -m picovox_train.trained install $(TRAIN_DIR)

train-install-voice:
	$(call TRAINED,package.done)
	$(TRAIN_PYTHON) -m picovox_train.trained install $(TRAIN_DIR) --model voice

train-install-g2p:
	$(call TRAINED,g2p.done)
	$(TRAIN_PYTHON) -m picovox_train.trained install $(TRAIN_DIR) --model g2p

# A from-scratch make train: remove TRAIN_DIR (make train itself never removes anything)
train-clean:
	@case '$(TRAIN_DIR)' in ''|/|.|..) echo 'make train-clean: TRAIN_DIR is "$(TRAIN_DIR)" - not removed'; exit 1;; esac
	@echo 'make train-clean: removing $(TRAIN_DIR) - every make train stage stamp, its data, runs, evaluations, and logs'
	rm -rf $(TRAIN_DIR)

# The CMU Pronouncing Dictionary - the G2P's training data, pinned (picovox_train/corpora.py - its commit and SHA-256;
# downloaded once)
downloads/cmudict/cmudict.dict: | build/venv-train.build
	build/venv-train/bin/python -I train/src/picovox_train/corpora.py cmudict

# The listener panel's Whisper model - pinned (picovox_train/corpora.py - its revision and SHA-256; downloaded once)
downloads/whisper/ggml-base.en.bin: | build/venv-train.build
	build/venv-train/bin/python -I train/src/picovox_train/corpora.py whisper

# The wav2vec2 phoneme recognizer - the training speech's aligner, the perceptual loss's and the gap's features - pinned
# (picovox_train/corpora.py - its revision and SHA-256s; downloaded once, 1.3 GB)
downloads/wav2vec2/pytorch_model.bin: | build/venv-train.build
	build/venv-train/bin/python -I train/src/picovox_train/corpora.py wav2vec2-model wav2vec2-config wav2vec2-vocab

# The training speech (picovox_train/tts.py - the recipe's tts section): the corpus the local TTS model speaks (Ollama -
# under the GPU lock, its model on the GPU) and its CTC alignment, in downloads/tts/<model>-<digest>/ (once - with the
# corpus there, nothing is generated or aligned again); the readings of its heteronym tokens (picovox_train/measure.py
# - the G2P's evidence), and the clips whose measured readings change their tokens aligned again; then the voices'
# training data
$(TRAIN_DIR)/tts-corpus.done: train/data/train.json train/data/books.json lib/models/g2pModel.js \
		| build/venv-train.build downloads/cmudict/cmudict.dict downloads/wav2vec2/pytorch_model.bin
	@$(STAGE) start
	$(STAGE) -- $(GPU) $(TRAIN_PYTHON) -m picovox_train.tts generate
	$(STAGE) -- $(GPU) $(TRAIN_PYTHON) -m picovox_train.tts align
	@$(STAGE) end
	touch $@

$(TRAIN_DIR)/tts-readings.done: $(TRAIN_DIR)/tts-corpus.done
	@$(STAGE) start
	$(STAGE) -- $(GPU) $(TRAIN_PYTHON) -m picovox_train.measure
	$(STAGE) -- $(GPU) $(TRAIN_PYTHON) -m picovox_train.tts align
	@$(STAGE) end
	touch $@

$(TRAIN_DIR)/data-tts.done: $(TRAIN_DIR)/tts-readings.done
	@$(STAGE) start
	$(STAGE) -- $(TRAIN_ENV) $(TRAIN_PYTHON) -m picovox_train.tts build --out $(TRAIN_DIR)/data/tts
	@$(STAGE) end
	touch $@

# The G2P (CPU): the network's four stages (one core, deterministic), the heteronym context labels (the books - pinned
# texts, train/data/books.json - the training speech's measured readings, and part-of-speech tags), the context network
# and its held-out accuracy gate (cross-validated over the books) beside the G2P network, the reading stage (two threads)
# after the network beside the context network, then the export to $(TRAIN_DIR)/g2pModel.js and picovox_train.context
# check against the committed module; and the heteronym
# relabeling, which must reproduce train/data/g2p-relabel.json's words (the G2P network's input).
#
# In make train, the G2P's memory-bound stages (the context labels, the relabeling) are scheduled after the voices'
# data build (order-only prerequisites) - into the voice's GPU-bound hours, when the cores are idle - not competing
# with the data build on the critical path; the G2P network itself (one core) starts at once. G2P_JOBS is the context
# labels' worker processes - the tag workers; the outputs are the same for any count. make train runs the
# chain beside the GPU stages, so its count is low (BESIDE) for the memory-bound context labels; the context network's
# trainings (its four teachers and itself - fold 0 of the cross-validation - then each other fold's four teachers and
# network, one thread each, small and compute-bound: every fold's teachers in one pool, then every fold's network) take
# CONTEXT_JOBS (at 2, the folds outlasted the voice stages by 40 minutes); make train-g2p runs G2P_STANDALONE_JOBS for both.
G2P_JOBS ?= 2
CONTEXT_JOBS ?= 6
G2P_STANDALONE_JOBS ?= 10

$(TRAIN_DIR)/g2p-network.done: train/data/train.json train/data/g2p-words.json train/data/g2p-relabel.json train/data/g2p-fixes.json train/data/g2p-books.json \
		downloads/cmudict/cmudict.dict \
		| build/venv-train.build
	@$(STAGE) start
	$(STAGE) -- $(TRAIN_PYTHON) -m picovox_train.g2p train --out $(TRAIN_DIR)/g2p
	@$(STAGE) end
	touch $@

$(TRAIN_DIR)/context-labels.done: $(TRAIN_DIR)/tts-readings.done train/data/train.json train/data/books.json train/data/context-labels.json \
		train/data/context-sentences.json \
		train/data/g2p-fixes.json train/data/g2p-books.json train/data/g2p-relabel.json \
		train/data/heteronyms-test.json train/data/heteronyms-exam.json | build/venv-train.build $(if $(G2P_STANDALONE),,$(TRAIN_DIR)/data-tts.done)
	@$(STAGE) start
	$(STAGE) -- $(BESIDE) $(TRAIN_PYTHON) -m picovox_train.contextlabels books
	$(STAGE) -- $(BESIDE) $(TRAIN_PYTHON) -m picovox_train.contextlabels aligned --out $(TRAIN_DIR)/context
	$(STAGE) -- $(BESIDE) $(TRAIN_PYTHON) -m picovox_train.contextlabels tag --out $(TRAIN_DIR)/context -j $(G2P_JOBS)
	$(STAGE) -- $(BESIDE) $(TRAIN_PYTHON) -m picovox_train.contextlabels labels --out $(TRAIN_DIR)/context -j $(G2P_JOBS)
	@$(STAGE) end
	touch $@

# (its log new - the training dashboard counts the log's finished trainings as the stage's progress)
$(TRAIN_DIR)/context-network.done: $(TRAIN_DIR)/context-labels.done
	@$(STAGE) start
	$(STAGE) -- rm -f $(TRAIN_DIR)/context/train.log
	$(STAGE) -- $(BESIDE) $(TRAIN_PYTHON) -m picovox_train.context train-context --labels $(TRAIN_DIR)/context/labels.json --out $(TRAIN_DIR)/context/context.pt \
		--folds $(TRAIN_DIR)/context/folds --log $(TRAIN_DIR)/context/train.log -j $(CONTEXT_JOBS)
	$(STAGE) -- $(BESIDE) $(TRAIN_PYTHON) -m picovox_train.context folds $(TRAIN_DIR)/context/folds --labels $(TRAIN_DIR)/context/labels.json
	@$(STAGE) end
	touch $@

# (the reading stage - from the G2P network and the labels, beside the context network; the spelled head's labels too)
$(TRAIN_DIR)/g2p-reading.done: $(TRAIN_DIR)/g2p-network.done $(TRAIN_DIR)/context-labels.done train/data/g2p-capitals.json
	@$(STAGE) start
	$(STAGE) -- $(BESIDE) $(TRAIN_PYTHON) -m picovox_train.context train-g2p --labels $(TRAIN_DIR)/context/labels.json --init $(TRAIN_DIR)/g2p/focus.pt \
		--out $(TRAIN_DIR)/context/g2p.pt
	@$(STAGE) end
	touch $@

$(TRAIN_DIR)/g2p.done: $(TRAIN_DIR)/g2p-reading.done $(TRAIN_DIR)/context-network.done
	@$(STAGE) start
	$(STAGE) -- $(BESIDE) $(TRAIN_PYTHON) -m picovox_train.context export --g2p $(TRAIN_DIR)/context/g2p.pt --context $(TRAIN_DIR)/context/context.pt \
		--out $(TRAIN_DIR)/g2pModel.js
	$(STAGE) -- $(BESIDE) $(TRAIN_PYTHON) -m picovox_train.context check $(TRAIN_DIR)/g2pModel.js
	@$(STAGE) end
	touch $@


# The heteronym relabeling (CPU) - from the training speech's readings, the committed words it can't judge kept; it must
# reproduce train/data/g2p-relabel.json's words (a word it adds is reported - adopted with picovox_train.heteronyms --write)
$(TRAIN_DIR)/heteronyms.done: $(TRAIN_DIR)/tts-readings.done downloads/cmudict/cmudict.dict train/data/g2p-relabel.json \
		| $(if $(G2P_STANDALONE),,$(TRAIN_DIR)/data-tts.done)
	@$(STAGE) start
	$(STAGE) -- $(BESIDE) $(TRAIN_PYTHON) -m picovox_train.heteronyms --out $(TRAIN_DIR)/heteronyms --keep train/data/g2p-relabel.json \
		--check train/data/g2p-relabel.json
	@$(STAGE) end
	touch $@

# The voice - stage A, then stage B with the critic (GPU; resumable) - B's last checkpoint is the voice. (Stage A after
# the baseline's evaluation, which takes the GPU for the gap - a few minutes once per shipped model, its result cached
# with the training speech - so the two never queue on each other with the voice's stage B waiting.)
$(TRAIN_DIR)/voice-a.done: $(TRAIN_DIR)/data-tts.done train/data/train.json | $(TRAIN_DIR)/baseline-eval.done
	@$(STAGE) start
	$(STAGE) -- $(TRAIN_ENV) $(GPU) $(TRAIN_PYTHON) -m picovox_train.trainmulti --name voice-a --recipe voice.a --resume \
		$(TRAIN_VOICE_ARGS)
	@$(STAGE) end
	touch $@

$(TRAIN_DIR)/voice-b.done: $(TRAIN_DIR)/voice-a.done
	@$(STAGE) start
	$(STAGE) -- $(TRAIN_ENV) $(GPU) $(TRAIN_PYTHON) -m picovox_train.trainmulti --name voice-b --recipe voice.b \
		--init $(TRAIN_RUNS)/voice-a/last.pt --resume $(TRAIN_VOICE_ARGS)
	@$(STAGE) end
	touch $@

# The gate (picovox_train.panel): the shipped lib/models/voiceModel.js through the listener panel as packaged (the
# baseline - Whisper's word error rate on the panel texts, and its gap to the training speech on the GPU: once per
# shipped model, its result cached with the training speech), then the voice (after stage B), and the voice no worse
# than the baseline within the recipe's tolerance
$(TRAIN_DIR)/baseline-eval.done: lib/models/voiceModel.js downloads/whisper/ggml-base.en.bin $(TRAIN_DIR)/data-tts.done
	@$(STAGE) start
	$(STAGE) -- $(TRAIN_ENV) $(GPU) $(TRAIN_PYTHON) -m picovox_train.panel eval baseline=lib/models/voiceModel.js --whisper-workers 3
	@$(STAGE) end
	touch $@

$(TRAIN_DIR)/voice-eval.done: $(TRAIN_DIR)/voice-b.done $(TRAIN_DIR)/baseline-eval.done
	@$(STAGE) start
	$(STAGE) -- $(TRAIN_ENV) $(GPU) $(TRAIN_PYTHON) -m picovox_train.panel eval voice=$(TRAIN_RUNS)/voice-b/last.pt --whisper-workers 3
	$(STAGE) -- $(TRAIN_ENV) $(TRAIN_PYTHON) -m picovox_train.panel gate voice --against baseline
	@$(STAGE) end
	touch $@

# The voice model module, TRAIN_DIR/voiceModel.js - the export the gate scored (picovox_train.panel eval's,
# TRAIN_DIR/eval/voice/multi), packaged with its provenance (the commit, the recipe's and the data's hashes, the gate's scores)
$(TRAIN_DIR)/package.done: $(TRAIN_DIR)/voice-eval.done
	@$(STAGE) start
	$(STAGE) -- $(TRAIN_ENV) $(TRAIN_PYTHON) -m picovox_train.package $(TRAIN_DIR)/eval/voice/multi -o $(TRAIN_DIR)/voiceModel.js --provenance --recipe train/data/train.json \
		--data $(TRAIN_DIR)/data/tts --scores $(TRAIN_DIR)/eval/voice/result.json
	@$(STAGE) end
	touch $@


# The listening samples (CPU - tools/trainsamples.js): the trained voice - the module the gate scored,
# $(TRAIN_DIR)/eval/voice/voiceModel.js - speaking train/data/train.json's samples texts in its speakers' voices as the
# package speaks them, in $(TRAIN_DIR)/samples/ (index.json) for the training dashboard's Listen tab, and the reference,
# the shipped lib/models/voiceModel.js (in the voice's GPU-bound hours, after the voices' data build; again when the
# shipped model changes)
SAMPLES := OMP_NUM_THREADS=2 $(BESIDE) node tools/trainsamples.js --out $(TRAIN_DIR)/samples

$(TRAIN_DIR)/samples-reference.done: lib/models/voiceModel.js | $(TRAIN_DIR)/data-tts.done
	@$(STAGE) start
	$(STAGE) -- $(SAMPLES) --stage reference --model lib/models/voiceModel.js
	@$(STAGE) end
	touch $@

$(TRAIN_DIR)/samples-voice-b.done: $(TRAIN_DIR)/voice-eval.done
	@$(STAGE) start
	$(STAGE) -- $(SAMPLES) --stage voice-b --model $(TRAIN_DIR)/eval/voice/voiceModel.js
	@$(STAGE) end
	touch $@


clean:
	rm -rf Makefile.base jsdoc.json
	$(MAKE) -C train clean


# superclean also removes the downloads (downloads/ - the training speech, the listener models, and Whisper; about 10 GB)
.PHONY: superclean-local
superclean: superclean-local
superclean-local: clean
	rm -rf downloads
	$(MAKE) -C train superclean

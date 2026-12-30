# Changelog

## 2.0.15 (2026-12-30)

- [e5e46a7](https://github.com/craigahobbs/picovox/commit/e5e46a7) - Roman numerals as they are said: a ruler's is an ordinal \("Henry VIII" as Henry the eighth, "Charles I of England", "Pope John XXIII" - not "Henry eight"\), an old book's period after one doesn't end the sentence \("Louis XVIII. was king", "Charles X., in 1829"\), a range of them is one \("XII–XIV" as twelve to fourteen\), and an IV, an XL shirt, a CV, the CLI, CI, DVI, MX, and MCI are letters \("his CV" was "his one hundred five"\); an ordinal takes a possessive \("the 8th's"\); tools/heteronyms.js speaks its sentences as the package does

- [aee6e4f](https://github.com/craigahobbs/picovox/commit/aee6e4f) - picovox_train.unseen - the unseen texts' measure in the repository: the two texts nobody labeled, the blind readers' verdicts of what the modules say in them, the wrong words per 1,000, and the sheet of what has no verdict yet \(tools/pronounceTokens.js says the texts\); 77 of 2.0.12's words were never judged - it has 48 wrong of 22,867, not 34, so 2.0.13's labels did help \(36\), on the words they cover \(the paper's Section 9.17, corrected\)

- [df6b423](https://github.com/craigahobbs/picovox/commit/df6b423) - the training dashboard keeps its runs' cards across refreshes - a focused card keeps the keyboard's focus, and a click across a refresh isn't lost - and its tabs fill their row; tools/perf/speed.js's entry module is a .js file

- [73bdc9f](https://github.com/craigahobbs/picovox/commit/73bdc9f) - tools/: simplified, 180 fewer lines - standard input and request bodies are read by node:stream/consumers, the voice lab and the A/B load their models by modelLoader and loadVoice, the perf lab's workers are asked by one function, and the dashboard's JSON lines are parsed by one; gone are the timing's profile hooks and the pipeline's load time, which nothing used

- [a939f01](https://github.com/craigahobbs/picovox/commit/a939f01) - the training dashboard's refresh is 64% faster: a fetched log is parsed once, until its file changes, a log is split into lines only when it's drawn, and the times share one formatter

- [7bdbc9a](https://github.com/craigahobbs/picovox/commit/7bdbc9a) - testPerfSend.js: the stand-in backend listens on 127.0.0.1, as the lab's server does \(IPv4\) - on localhost it listened on ::1, which Node 26's connections don't look up \(ADDRCONFIG\) where the network has no IPv6 address, as in Docker

## 2.0.14 (2026-12-28)

- [b9459ce](https://github.com/craigahobbs/picovox/commit/b9459ce) - make cover covers tools/, too, with tests of each tool and page - and fixes: a bad answer doesn't stop the A/B's server, a reloaded perf lab page gets its next command at once, and the dashboard drops a training run that's gone

- [b62338e](https://github.com/craigahobbs/picovox/commit/b62338e) - remove c8 - make cover uses Node's built-in test coverage \(javascript-build\); the lexicon's tests unset its pronouncer, and don't import it with a query; the dashboard's scripts are loaded fresh by a no-cache fetch, not a query

- [997d7ae](https://github.com/craigahobbs/picovox/commit/997d7ae) - train/: on Linux, PyTorch's CPU wheels - its index is an extra index, as in picohear and picoocr; PyPI's Linux torch is the CUDA build \(about 3 GB with its NVIDIA libraries, in each test environment\)

- [a4bddf0](https://github.com/craigahobbs/picovox/commit/a4bddf0) - "cy" after a number is cubic yards \("5 cy" as five cubic yards, not "five sy"\) - the unit table of lib/lexicon.js and its Python port

## 2.0.13 (2026-12-17)

- [5f5e4eb](https://github.com/craigahobbs/picovox/commit/5f5e4eb) - pronunciation: the pronunciation network is retrained for a listener's reports - "Maverik", "concrete", "hertz", "bass" in "bass fishing boat", "row" in "eleven in a row", "progress" in "Progress so far.", "lead" in "the cancer-targeting lead", and "conduct" the verb are said right; the heteronym exam 1,222 of 1,279 (1,218), and of the 20,000 most frequent words 11 not as labeled (52)

- [a570a7d](https://github.com/craigahobbs/picovox/commit/a570a7d) - pronunciation: a possessive or a contraction in -'s is its word as the pronunciation network says it, with its suffix - "Gabe's" was said "gabies" beside "Gabe" said right (the package's one pronunciation rule: IH0 Z after a sibilant, S after another voiceless consonant, else Z)

- [a570a7d](https://github.com/craigahobbs/picovox/commit/a570a7d) - text: a contemporary text's written forms are read as they are said - a version number by its parts (1.2.3 as "one point two point three"), an address with "dot" (192.168.1.1), a web or file name with its marks ("example dot com", an e-mail address, a path's "slash"), a telephone number digit by digit, a range with "to" (1939-45, pages 12-15, 5-10 minutes) and a score without (won 3-2), 3x and 2x4, a ratio (3:1), #1, and a title before a name (Sen., Gov., Sgt.)

- [f2dccbf](https://github.com/craigahobbs/picovox/commit/f2dccbf) - pronunciation: 190 of the pronunciation network's labels from Wiktionary were conversion artifacts it had learned ("aeration" without its last vowel, "behaviorism", "trioxide") - corrected, and the training refuses a label with one

- [f2dccbf](https://github.com/craigahobbs/picovox/commit/f2dccbf) - training: the context network learns grammar while it trains - a side task predicts each window item's part-of-speech tag at training only (the network is the same size): the exam 1,214.1 against 1,209.0 over twelve seeds, and two trainings disagree on 1.4% of unseen heteronyms against 2.3%

- [f2dccbf](https://github.com/craigahobbs/picovox/commit/f2dccbf) - training: the context network's folds gate's margin is 18 points (four trainings drew 19.3 to 20.1 against 20), and the runbook measures a batch of reports on an unseen text judged blind

- [a570a7d](https://github.com/craigahobbs/picovox/commit/a570a7d) - tools: `tools/pronounce.js` speaks a text sentence by sentence, as the package does

- [f2dccbf](https://github.com/craigahobbs/picovox/commit/f2dccbf) - the paper: Section 9.17 - a listener's novel: possessives, written forms, and labels that were wrong

- [5f8e57f](https://github.com/craigahobbs/picovox/commit/5f8e57f) - training: numpy 2.5.5 and torch 2.15.0

- [83dc11c](https://github.com/craigahobbs/picovox/commit/83dc11c) - training: the step check runs as a file again

## 2.0.12 (2026-12-15)

- [20bffce](https://github.com/craigahobbs/picovox/commit/20bffce) - voices: the voice network is retrained with the source's pitch tracked through its emphasis and each voice's hiss measured against its source - on the same speech as 2.0.11's, the voiced sound's steadiness 0.2 dB under the source's (was 0.9 - the fuzz on the voice; nearer the source's in 11 of the 12 voices), the pitch 95% as spread as the source's (91%), Whisper's word error rate 0.88% (0.96%), and the gap to the source 2,117 (2,104); 280,547 parameters, 419 KB, the package 1,002 KB packed, and as fast without a JIT

- [58cdd7f](https://github.com/craigahobbs/picovox/commit/58cdd7f) - voices: each voice has a hiss depth - the network speaks frication noise under its vowels and other sonorants that its source doesn't have (the training's losses reward it, and a cap in the training moves it elsewhere), so the package lowers it in those sounds' frames by a depth measured for each voice against its source after the training, to a limit of 9 dB (the voice model's speakers' `hiss`, dB, and its `sonorants` - `lib/model.js`); a model without depths speaks as before

- [58cdd7f](https://github.com/craigahobbs/picovox/commit/58cdd7f) - voices: the pitch the training teaches follows the source's emphasis - a voice's pitch ceiling was under its highest pitch, and a pitch over the ceiling was tracked, and taught, an octave low (1.5% of the voiced frames; 0.4% with the ceiling at twice the pitch's third quartile)

- [58cdd7f](https://github.com/craigahobbs/picovox/commit/58cdd7f) - training: the voice's probes (`picovox_train.probe`, `picovox_train.fit`) and its runbook (`train/RUNBOOK-VOICE.md`) - what a difference from the source is made of, and what it is worth on the source's own clips, found before a training is spent on it; the voices' calibration in make train's evaluation (`picovox_train.calibrate`, the recipe's `voice` `hiss`); and an experiment's runs (`make -j train-voice TRAIN_DIR=build/exp/NAME TRAIN_VOICE_ARGS='--seed 2'`)

- [67faa24](https://github.com/craigahobbs/picovox/commit/67faa24) - training: a training's checkpoints are of the data they were trained on - a run whose training data was built again from other inputs starts over (it had resumed the finished checkpoints and trained nothing)

- [20f775e](https://github.com/craigahobbs/picovox/commit/20f775e) - the paper: Section 13.13 - causes found before a training, and a voice's settings measured from its source - and the abstract and introduction for this version

- [ee24d71](https://github.com/craigahobbs/picovox/commit/ee24d71) - docs: the README, the model's header, and the gate's descriptions say 2.0.11's voice where they still said 2.0.10's

## 2.0.11 (2026-12-15)

- [78a0510](https://github.com/craigahobbs/picovox/commit/78a0510) - voices: the voice network is retrained by a recipe measured against its source in plain terms, for what listeners reported - the voices muffled, and under a light fuzz that surged with the voice. Against the source's own clips (2.0.10's voices on the same speech in parentheses): the voiced sound's steadiness 0.9 dB under the source's (1.6), the pitch 91% as spread (80%), the speech as long (3% short), the spectrum's presence 0.5 dB under (2 to 3.5 dB under as shipped, with the shelf); Whisper's word error rate 0.96% (1.41%); the gap to the source in the recognizer's features 2,104 (2,059 - 2.2% farther: the recognizer rewards the flutter the fix removes, which the source doesn't have - the paper's Section 13.12); the network is 280,547 parameters (282,627) and the package 1,001 KB packed (1,002 KB)

- [9c7c8e0](https://github.com/craigahobbs/picovox/commit/9c7c8e0) - voices: the -5 dB source shelf every voice has had since 1.6.6 is removed - with it every voice was 2 to 3.5 dB under its source from 1.6 to 4 kHz (muffled), without it within about 1 dB; a voice is its speaker as the network speaks it, with no transforms of its own (lib/synthesis.js's sourceShelf and lib/transforms.js's shelf are gone, and voiceSettings has no transforms)

- [5ee155a](https://github.com/craigahobbs/picovox/commit/5ee155a) - voices: the recipe trains the source's pitch movement and pace - a loss on each clip's pitch spread, and the durations' gamma deviance (least at the mean duration; the loss before was least at the geometric mean, which is shorter)

- [02ed1f6](https://github.com/craigahobbs/picovox/commit/02ed1f6) - voices: the recipe trains a steadier voice - the network's head speaks one parameter frame every 10 ms and the 5 ms frame between is interpolated (a head of two frames learned to alternate them - a 100 Hz flutter of the formants, in every release since 1.6.8), and the noise under voiced vowels and sonorants is capped; a model exported before (without interpolate in its config) speaks as before

- [f7de81c](https://github.com/craigahobbs/picovox/commit/f7de81c) - training: the plain measures (picovox_train.quality) - each voice against its source's clips in units a listener would name: presence (the spectrum from 1.6 to 4 kHz), steady (how alike one pitch period is to the next above 1 kHz), pitch spread, and duration - in the panel's evaluation, make train's report, and the dashboard

- [78a0510](https://github.com/craigahobbs/picovox/commit/78a0510) - training: make train's gate holds the plain measures too - a trained voice fails if its presence, steadiness, pitch spread, or duration is farther from the source's own than the shipped voice's by more than a tolerance (before, a muffled or fuzzier voice passed); and between recipes every measure against the source decides, none alone - where two disagree, what the disagreement is made of is shown and calibrated on the source's own clips

- [64fd22c](https://github.com/craigahobbs/picovox/commit/64fd22c) - the package is "about a megabyte" (the description was "under 1 MB" - it is 1,001 KB packed)

## 2.0.10 (2026-12-11)

- [b9a5ffc](https://github.com/craigahobbs/picovox/commit/b9a5ffc) - reading: the heteronyms' context network reads ten words and phrase-end marks each side of the word (2.0.9: three), and is trained with 2,794 more written sentences - 2,734 whose reading is decided far from the word, and 60 of "lead" before a noun: of an exam of 1,279 blind-checked sentences it reads 95.2% (2.0.9: 91.5%) - 88.6% of those whose clue is far from the word (78.1%) - and the probes 38 of 38 (36: "He noted every minute change" is "my-NOOT" now); the reading costs 0.07 s more per 1,000 words without a JIT

- [396d8f4](https://github.com/craigahobbs/picovox/commit/396d8f4) - pronunciation: both networks are trained from nothing (make superclean, then make -j train - new training speech): the G2P network's figures are 2.0.9's to the digit (the books' words mispronounced 0.006%, Wikipedia's 0.091%), and the heteronyms' readings measured in the new speech reproduce the 102 relabeled words

- [396d8f4](https://github.com/craigahobbs/picovox/commit/396d8f4) - voices: the voice network is retrained on the new training speech - within the gate's tolerances of the voices it replaces: Whisper word error rate 1.41% (was 1.03%), the gap to its source 2,103 (was 2,074, against the same speech - a training seed's spread), and blind A/B listening heard no difference (6 trials of 6); the package is 1,002 KB packed (1,001 KB)

- [c6a9b2f](https://github.com/craigahobbs/picovox/commit/c6a9b2f) - training: make train checks what it needs before its first stage (Node, whisper.cpp's whisper-cli, and - with training speech to generate - Ollama and its model), and the training speech's sentences are chosen in a quarter of the time (their words pronounced in the G2P network's batches); a run from nothing takes 2 hours 33 minutes on an M3 Max (2 hours 58 before)

- [b9a5ffc](https://github.com/craigahobbs/picovox/commit/b9a5ffc) - tools: node tools/heteronyms.js --show counts the exam's misses plain and close (a close miss differs by stress alone or a final S or Z alone, or is of a sentence speakers say either way - the shipped module's 61 are 45 and 16), and python -m picovox_train.contextwrite brief --far is the brief for sentences decided far from the word

## 2.0.9 (2026-12-11)

- [2760819](https://github.com/craigahobbs/picovox/commit/2760819) - pronunciation: "wasn't" is "wuzn't", and "aren't" and "weren't" one syllable, as the training speech's voices say them (a listener heard "wa-ah" in "It wasn't necessary": the dictionary's first form has the vowel of "watch", the voices never say it, and every voice had learned a vowel between the two - the phoneme recognizer couldn't tell which in 52 of 72 clips of 2.0.8, and hears "wuzn't" in 71 of 72 now)

- [2760819](https://github.com/craigahobbs/picovox/commit/2760819) - reading: a number that starts with its decimal point is read - ".5 grams" is "point five grams", "$.99" is "ninety nine cents", and a caliber is its digits (".45 caliber" is "forty five caliber"; 2.0.8 ended the sentence at the point: "pointing a." and "seventy five caliber")

- [2760819](https://github.com/craigahobbs/picovox/commit/2760819) - reading: the heteronyms' context network is retrained with 8,091 sentences written for the readings of 83 words (the books lack some - an imperative, an error message, the noun "upset"): of an exam of 1,279 sentences written and checked blind for the heteronyms' readings, never training examples, 2.0.9 reads 1,170 (91.5%; 2.0.8: 1,091, 85.3%) - "Cold makes the metal contract", "The path winds along the cliff", "Turn up the bass", "They fished for bass all day", and "She nursed her invalid mother" are right (2.0.8 read each the other way), the probes 36 of 38 (2.0.8: 32) and the default sentences 55 of 55 (54); "The bass player arrived late" now reads the fish (2.0.8 read it right)

- [2760819](https://github.com/craigahobbs/picovox/commit/2760819) - reading: "effect" has one reading (2.0.8 chose between two by context, and said "EE-fect" for the noun)

- [2760819](https://github.com/craigahobbs/picovox/commit/2760819) - pronunciation: the G2P network is retrained (the paper's Section 9.15): the books' words mispronounced 0.006% (2.0.8: 0.007%) and Wikipedia's 0.091% (0.106%), held-out words' error 59.5% (58.1%); the package is 1,001 KB packed (1,000 KB)

## 2.0.8 (2026-12-10)

- [218451e](https://github.com/craigahobbs/picovox/commit/218451e) - reading: an acronym said as a word is read, not spelled - "JSON" is "JAY-sawn" (2.0.7 said "J S O N" where it stood among lowercase words), and "GIF", "JPEG", "SCSI" ("scuzzy"), "GUI" ("gooey"), "NOAA", "UEFA", "CMOS", "FLAC", "WAV", "XOR", "LDAP", "FOIA", "QLED", and "JIT" (2.0.7 spelled all of them): 158 such acronyms are labeled read in the G2P's training, 66 with hand pronunciations ("YAML", "POSIX", "WYSIWYG"); the capitals regression set's words read are 54 of 54 (2.0.7: 44)

- [218451e](https://github.com/craigahobbs/picovox/commit/218451e) - reading: "read" after an adverb in an instruction is the present ("Always READ THE RECIPE COMPLETELY", "Never read a contract in a hurry", "First read the chapter" - 2.0.7 read the past tense, "red"); the context regression sentences are 61 of 61 (2.0.7: 58)

- [218451e](https://github.com/craigahobbs/picovox/commit/218451e) - reading: "C" after a number in a recipe is cups ("1/2 C butter" is "one half cup butter", "2 C flour" - 2.0.7 read the letter; "180 C until done" is still not cups), and a fraction of a kitchen measure is read plainly ("1/4 tsp salt" is "one quarter teaspoon salt")

- [218451e](https://github.com/craigahobbs/picovox/commit/218451e) - reading: a capital "A" after a word is the letter's name, not the article ("held A minor", "vitamin A", "from A to B" - 2.0.7 said "uh"; a sentence's first word, words in capitals, and a title's article - "read A Tale of Two Cities" - are the article still)

- [218451e](https://github.com/craigahobbs/picovox/commit/218451e) - pronunciation: the G2P network is retrained from regenerated training speech (the paper's Section 9.14 reviews the training): the books' words mispronounced 0.007% (2.0.7: 0.007%) and Wikipedia's 0.105% (0.085% - the acronyms' pronunciations displaced rare words), held-out words' error 58.1% (58.5%); "her invalid mother" reads "in-VAL-id" in this training (the regression set's default sentences 54 of 55, 2.0.7's 55), and the probes are 32 of 38 (34)

## 2.0.7 (2026-12-08)

- [2769b16](https://github.com/craigahobbs/picovox/commit/2769b16) - pronunciation: the G2P network is retrained with the author's documentation in its weights - the READMEs, docs, and papers MarkdownUp reads aloud - and hand labels of its most frequent unlabeled words: "Pythonic" (2.0.6 read pih-THON-ic), "README" (2.0.6: "redm"), "JSON", "npm", "gzip", "eslint", "picovox", and lowercase "javascript" among them; of the documentation's labeled words 0.01% are mispronounced (2.0.6: 0.99%), the books' 0.007% (0.008%) and Wikipedia's 0.084% (0.090%); words in no training text a little worse (the held-out words' error 58.6%, 2.0.6's 55.4% - the recipe's seeds range from 57.6% to 58.8%)

- [2769b16](https://github.com/craigahobbs/picovox/commit/2769b16) - reading: "read" after "let them", "help me", or "made us" is the present ("let them read letters", "made them read the chapter" - 2.0.6 read the past)

- [059c368](https://github.com/craigahobbs/picovox/commit/059c368) - reading: "Polish" capitalized within a sentence is the nationality and "polish" in lowercase the shine ("He spoke Polish at home", "The polish was still wet" - 2.0.6 read each as the other), the heteronyms' context network seeing a capital; and "The pupils contract in sunlight", "The mills produce cloth", and "The trail winds up the mountain" are the verbs - the regression sets' failures 10 (2.0.6: 14), the probes 34 of 38 (33); known misses: "a lead pencil", "every minute change", and "The vote was invalid" (2.0.6 read them right), "Cold makes the metal contract", and "The bass swam away"

- [2769b16](https://github.com/craigahobbs/picovox/commit/2769b16) - reading: "in" after a number is inches where it can't be the word ("3 in", "1/4 in.", "3 in, 4 in", "3 in wide" - not "3 in the morning" or "1 in 10"), a simple fraction is its words ("3/4" as three quarters, "1 1/2 in" as one and one half inches, "1/4 in." as one quarter of an inch - 2.0.6 read "one four in"), a unit's period doesn't end the sentence before a lowercase word ("5 ft. tall", "1/4 in. below"), and KB, MB, GB, TB, Tbsp, and tsp are units ("996 KB" as nine hundred ninety-six kilobytes)

## 2.0.6 (2026-12-08)

- [b5f0f55](https://github.com/craigahobbs/picovox/commit/b5f0f55) - reading: "does" is the verb after a noun ("this project does not" - 2.0.5 read the plural of doe) and "read" naming a command is the present ('choose "read aloud"', 'click "Read aloud"' - 2.0.5 read the past; "She read aloud to the children" is still the past): the G2P's context network retrained with the books' verb tokens of "does" and 38 sentences of "read" as a menu item or button - the context regression set 55 of 56 (2.0.5: 51)

- [b5f0f55](https://github.com/craigahobbs/picovox/commit/b5f0f55) - reading: SEC, IDE, ROI, NYSE, and ACLU are spelled (2.0.5 read "sec", "ide", "roi", "nice", and "ackloo") - the acronym regression set 47 of 47 (2.0.5: 42); the other measures of the G2P network as 2.0.5's

- [b5f0f55](https://github.com/craigahobbs/picovox/commit/b5f0f55) - reading: a camel-cased word is its parts ("JavaScript" as "Java Script", "iPhone", "XMLHttpRequest"), "PhD" is its letters as "Ph.D." is, and an amount of money's scale may be a letter ("$135.0B" as one hundred thirty-five point zero billion dollars, "$5M", "$10k", "$3bn")

- [b5f0f55](https://github.com/craigahobbs/picovox/commit/b5f0f55) - pauses: a hyphen with spaces around it ("the page - its text") and a double hyphen ("waited--then") pause as a dash does (2.0.5 dropped them), and a comma's pause is at most 0.3 seconds - the default voice paused about 0.43 seconds at a comma, about as long as between sentences (the other voices pause less, and are unchanged)

## 2.0.5 (2026-11-12)

- [81ca51e](https://github.com/craigahobbs/picovox/commit/81ca51e) - speed without a JIT (Safari over plain http, or in Lockdown Mode): playback is 28% faster and a word not yet pronounced takes half the time, the audio and the pronunciations identical, bit for bit - the networks' and the renderer's kernels read their arrays less (an interpreter pays several times more for an array read than for arithmetic on locals). On an M3 Max in JavaScriptCore without its JIT: 2.8 times real time in one thread (was 2.2), a 23-word sentence's new words 0.70 s (was 1.29 s; 2.0.3's 0.74 s); in Node without its JIT, 2.5 times (was 2.2)

- [81ca51e](https://github.com/craigahobbs/picovox/commit/81ca51e) - speed with a JIT: a word not yet pronounced takes 1.7 ms in Node (was 2.9 ms), and Node runs the voice network in 14% less time; Safari's engine takes 15% more (0.20 s for 49 s of audio, was 0.18 s) and the renderer as before - about a hundred times real time in all, as before; the package is 996 KB packed (was 990 KB - the kernels' code)

## 2.0.4 (2026-11-12)

- [d72966e](https://github.com/craigahobbs/picovox/commit/d72966e) - reading: a word in capitals is spelled when it is an acronym - "AI", "TOC", "FBI", "HTTPS" are their letters' names (2.0.3 read "eye" and "tock"), while "NASA", "UNICEF", a shouted sentence, and a heading are read: the G2P network's new spelled head decides, 42 of 42 acronyms and 42 of 42 read words on the new capitals regression set (2.0.3: 27 and 42); known misses: the short words that are also acronyms ("WHO", "SI", "AM") are read as words

- [d72966e](https://github.com/craigahobbs/picovox/commit/d72966e) - reading: a capital letter's period ends its sentence before a word that starts one ("in the U.S. The law changed", "Plan B. We left" - not "the U.S. Army" or "John F. Kennedy"), and "i.e.", "e.g.", and "a.k.a." don't end one; an initial is its letter's name ("A. Lincoln"), a dotted abbreviation its letters' ("U.S.A.", "Ph.D." - "i.e." is "that is", "e.g." "for example"), a unit after a number its words ("5 km", "90 km/h", "20 °C", "30 m2"), and a symbol its word (&, +, =, ×, ±, ≈; <, >, ~, and a minus sign before a number)

- [d72966e](https://github.com/craigahobbs/picovox/commit/d72966e) - pronunciation: the G2P network is larger (128 units, from 96) and retrained on contemporary text - its words weighed by Wikipedia articles' counts beside the books', and the names and terms no dictionary has labeled by Wiktionary's pronunciations and by hand ("Quran", "Mughal", "Tagore", "eukaryotes"): Wikipedia words mispronounced 0.078% (was 1.87%), book words 0.008% (was 0.049%), none of the 10,000 most frequent words wrong (was 3), names 81 of 86 (was 80); known misses: the regression set's context sentences 51 of 54 (was 54 - "Wind the clock before bed", "Record the meeting", "He spoke Polish at home"; its trainings draw 50 to 54)

- [d72966e](https://github.com/craigahobbs/picovox/commit/d72966e) - the package is 990 KB packed (was 748 KB) - the G2P network's module 596 KB gzipped (was 360 KB) - and a word not yet pronounced takes 3.3 ms in Node (was 1.9 ms). For imports of lib/ modules (the API, lib/index.js, is unchanged): lib/g2p.js loads this version's lib/models/g2pModel.js only, and its pronouncer has spelled(word, beside)

## 2.0.3 (2026-11-10)

- [1406dd0](https://github.com/craigahobbs/picovox/commit/1406dd0) - pronunciation: the G2P network and its heteronym context network are retrained from regenerated training speech: the regression set's default sentences 52 of 52 (was 51 - "an increase in pay") and its context sentences 54 of 54 (was 53 - "He spoke Polish at home"), "the cut was minute" now right, book words mispronounced 0.049% (was 0.048%), 3 of the 10,000 most frequent words wrong (was 4); known misses: "Polish" and "polish", the verb "contract", the fish "bass", and "invalid" as a noun, in fresh sentences

- [1406dd0](https://github.com/craigahobbs/picovox/commit/1406dd0) - voices: the voice network is retrained by the reviewed training pipeline - the same within a training seed's spread: the gap to its source 2,054 (was 2,068), Whisper word error rate 1.06% (was 0.98%), and blind A/B listening heard no difference; the package is the same size (748 KB)

- [0d8e630](https://github.com/craigahobbs/picovox/commit/0d8e630), [df1d9b7](https://github.com/craigahobbs/picovox/commit/df1d9b7), [a96b92b](https://github.com/craigahobbs/picovox/commit/a96b92b) - the package's internals simplified, its audio bit-identical. Breaking, for imports of lib/ modules (the API, lib/index.js, is unchanged): lib/transforms.js tractScale, effort, and rdScale and lib/params.js TRACT_FREQUENCIES are removed, and lib/package.js packagedWeights reads raw packages only (no deflate-raw)

## 2.0.2 (2026-11-06)

- [702edfe](https://github.com/craigahobbs/picovox/commit/702edfe) - style "auto" without the paragraph beat - the quotations in the dialogue style (an exclaimed one's in the exclaim style), the narration neutral: each paragraph's arc (its first sentence lifted, its pitch stepping down sentence by sentence) sounded like the voice changing for no reason, and a blind A/B heard no difference without it. Breaking, for imports of lib/ modules (the API, lib/index.js, is unchanged): lib/style.js paragraphBeat and paragraphBeats, and lib/synthesis.js's beat option, are removed

- [e0705e1](https://github.com/craigahobbs/picovox/commit/e0705e1) - a quotation's attribution is the quotation's sentence: a lowercase word after "!" or "?" (or a quotation's closing period) continues the sentence - '"Help!" he screamed.' was two sentences, the attribution read on its own after a sentence's pause; now one, the "!" a phrase break

## 2.0.1 (2026-11-05)

- [0c46ef3](https://github.com/craigahobbs/picovox/commit/0c46ef3) - voices: the voice network is retrained with a perceptual loss - in both training stages, the rendered speech against its training speech in a pinned wav2vec2 phoneme recognizer's features: on the listener panel's texts the voices' mean UTMOS is 4.42 (was 4.31) and their Whisper word error rate 0.98% (was 1.13%), every voice a fifth closer to its source by the gap measure (picovox_train.quality gap) and as close in speaker similarity; blind A/B listening heard no difference. The voice network's weights are 7 bits, rounded by GPTQ (was 8): the voice module is 311 KB gzipped (was 334 KB), the package 748 KB. lib/model.js no longer reads 8-bit weights

- [088f892](https://github.com/craigahobbs/picovox/commit/088f892) - pronunciation: the G2P network is retrained (the regenerated training speech) and exported at 7 bits per weight, rounded by GPTQ (was 6 bits, nearest): book words mispronounced 0.048% (was 0.061%), 4 of the 10,000 most frequent words wrong (was 7); known misses: "Polish" and "polish", the verb "contract", and the adjective "minute" in fresh sentences. The G2P module is 360 KB gzipped (was 317 KB)

## 2.0.0 (2026-10-30)

- [6cec8e3](https://github.com/craigahobbs/picovox/commit/6cec8e3) - new voices - every voice is new: the voice network is trained on speech a local TTS model (Gradium's Phonon, through Ollama) speaks at train time, one of its voices for each of the package's twelve, instead of human recordings (CMU ARCTIC, LibriTTS-R, CREMA-D). The voice keys (male - the default - female, sarah, helen, amy, kate, grace, james, robert, michael, david, and thomas), the style keys, and the API are unchanged; each voice is its own row of the model's speaker table, with new descriptions in voices() - no blends of readers, and no per-voice pitch, tract, effort, pulse, or rate adjustments (every voice's -5 dB source shelf kept). On the listener panel's texts the voices' mean UTMOS is 4.31 (was 4.13) and their Whisper word error rate 1.13% (was 1.36%), and a blind A/B preferred the new voices in all 15 trials; the voice network is 282,627 parameters, 334 KB gzipped (was 305,035, 385 KB)

- [6cec8e3](https://github.com/craigahobbs/picovox/commit/6cec8e3) - the happy, sad, fearful, and disgusted styles are transforms only, like angry: the model has no style table - each style's transforms are the measured effects (pitch, pitch range, pulse, frication, level, and pace) the former emotion embeddings, learned from CREMA-D's actors, had on every voice; on the listener panel every style stays intelligible (word error rate 0.6-3.0%, whispering 2.4-3.9%) and every voiced style's UTMOS is within 0.05 of neutral's but fearful's (0.08-0.15 below); style auto's UTMOS is within 0.04 of neutral's in all twelve voices

- [7930848](https://github.com/craigahobbs/picovox/commit/7930848) - pronunciation: the G2P network and its heteronym context network are retrained from the training speech's measured readings (no LibriTTS-R): 98 relabeled words (43 by the phoneme recognizer's vote, 7 by its voicing vote, 48 kept from 1.6), and 86 context words (stress pairs only where their less common reading is common in the books); the regression set's context sentences 54 of 54 (was 53), book words mispronounced 0.061% (was 0.093%), 7 of the 10,000 most frequent words wrong (was 21); known miss: "invalid" before a noun ("her invalid mother")

- [6cec8e3](https://github.com/craigahobbs/picovox/commit/6cec8e3) - breaking, for imports of lib/ modules (the API, lib/index.js, is unchanged): lib/model.js conditions on a speaker only - its speaker blends ({id: weight}) and its style option removed; lib/synthesis.js's voice table is {key, label, sex, description} - a voice is the model's speaker of its key, with no blend, style, or adjustments; a 1.x voice module (lib/models/voiceModel.js) has none of 2.0's voices (its speakers are the human readers), and 2.0's isn't 1.x's; tools/speak.js loses --blend, --style, and --intensity

- [6cec8e3](https://github.com/craigahobbs/picovox/commit/6cec8e3) - training: make train generates its training speech - book sentences, the heteronyms' coverage first, about 4 hours a voice - from the local TTS model (pinned by digest, cached in downloads/tts/), aligns and checks it with a wav2vec2 phoneme recognizer, and measures its heteronym tokens' readings, the G2P's heteronym evidence; the human speech corpora, the speaker pool, and the CREMA-D pipeline are gone

## 1.6.8 (2026-10-27)

- [bd62a80](https://github.com/craigahobbs/picovox/commit/bd62a80) - pronunciation: the heteronym context network retrained on the context labels 1.6.5's reading fixes changed - "a minute amount of dust" and "he spoke Polish" now right (the context regression set 53 of 54, was 51); 38 of 519,548 words of the pinned books are pronounced differently, all heteronyms. The voice retrained from scratch by the new make train flow - no audible difference in blind A/B listening, its listener-panel scores within noise

- [961cfbf](https://github.com/craigahobbs/picovox/commit/961cfbf) - the package's internals simplified (the packed weights' decode and unused transform options removed), its audio bit-identical

## 1.6.7 (2026-10-23)

- [ab9f58b](https://github.com/craigahobbs/picovox/commit/ab9f58b) - no clicks in speak's playback: its audio context runs at the synthesis sample rate, so the blocks join exactly - a context at the device's rate resampled each block apart, and every join (each 85 ms) clicked; the README says to play stream's blocks the same way

- [a71531f](https://github.com/craigahobbs/picovox/commit/a71531f), [7285b69](https://github.com/craigahobbs/picovox/commit/7285b69) - the package's internals simplified: the single-speaker model support and the voice network's unused options (a raw speaker embedding, a channel equalizer, a formant bandwidth scale, and the pause threshold) removed, its audio bit-identical

## 1.6.6 (2026-10-23)

- [cb5a8e6](https://github.com/craigahobbs/picovox/commit/cb5a8e6) - less tinny voices: every voice's source 5 dB darker than the network predicts, and the Male and Female voices' glottal pulse a little softer - in blind A/B listening, less tinny in half the voices and never worse, never less natural, and the warble on drawn-out words like "times" gone; UTMOS, word error rate, and speaker similarity unchanged

## 1.6.5 (2026-10-23)

- [afa5018](https://github.com/craigahobbs/picovox/commit/afa5018) - reading fixes: a number of 309 or more digits no longer stops synthesis (numbers past 15 digits are read digit by digit); "I said no. Then I left." is two sentences ("No." is an abbreviation only before a number - "No. 5" as "number five"); an uppercase P.M. or A.M. ends a sentence; an en dash between numbers is "to" ("1812–15"); Rev., Capt., Col., Prof., Esq., Jr., Sr., Lt., Mt., Vol., and Fig. spelled out; MI, DI, MV, and DV aren't Roman numerals

- [d91ddc1](https://github.com/craigahobbs/picovox/commit/d91ddc1) - the package's internals simplified (one base64 and inflate, one encoder path, the unused openFraction removed), its audio bit-identical

## 1.6.4 (2026-10-22)

- [a7ed6d6](https://github.com/craigahobbs/picovox/commit/a7ed6d6) - parentheses pause: an aside's opening and closing parentheses are each a comma's phrase break ("He left the room (quietly, as always) and closed the door."), punctuation after a parenthesis keeping its own break

- [02e7436](https://github.com/craigahobbs/picovox/commit/02e7436) - pronunciation: gravest (the dictionary's "gra-vest" corrected), mindset, and paprika

## 1.6.3 (2026-10-22)

- [ad192ce](https://github.com/craigahobbs/picovox/commit/ad192ce) - money, percentages, and times: $1,234.56 as dollars and cents, $5 million as "five million dollars" (£ and € too), 50% as "fifty percent", 10:30 as "ten thirty" and 9:00 p.m. as "nine pee em"; "5 p.m. on Monday" stays one sentence; World War I as one, not the pronoun

## 1.6.2 (2026-10-22)

- [c7c57e8](https://github.com/craigahobbs/picovox/commit/c7c57e8) - number reading: a four-digit number reads as a year (1972 as "nineteen seventy-two"; 2000 to 2009 as numbers), commas group thousands (23,000,000 as "twenty-three million"), ordinals (1st, 22nd) and decades (1970s, 80's), and Roman numerals in running text (World War II, Henry VIII)

## 1.6.1 (2026-10-21)

- [85010b5](https://github.com/craigahobbs/picovox/commit/85010b5) - the exclamation beat: style "auto" reads a quoted sentence ending in "!" in the new exclaim style - louder, livelier in pitch, and quicker than the dialogue beat (excited, not shouted); the pitchRange transform

## 1.6.0 (2026-10-21)

- [27c79d1](https://github.com/craigahobbs/picovox/commit/27c79d1) - drop the style network: no classifier chose a quotation's emotion precisely enough (Section 12.7 of the paper). Style "auto" is the dialogue and paragraph beats, its audio unchanged; lib/style.js keeps autoStyles (now autoStyles(sentences)) and paragraphBeats, without loadStyleModel and the classifier's functions; the package is 774 KB again

## 1.5.0 (2026-10-21)

- [c1b38e8](https://github.com/craigahobbs/picovox/commit/c1b38e8) - expressive reading - style "auto": the quotations in the new dialogue style (a little higher, brighter, and quicker than the narration) and each paragraph read as one arc (its first sentence lifted, its last slower); a style network (93 KB, loaded only for "auto") reads a quotation angry, shouting, or fearful only where it's provably confident - in this release, none yet

## 1.4.0 (2026-10-20)

- [7f422d3](https://github.com/craigahobbs/picovox/commit/7f422d3) - speaking styles - the style option of synthesize, stream, and speak, and styles(): neutral, angry, happy, sad, fearful, disgusted, whisper, soft, and shouting, with any voice

## 1.3.1 (2026-10-20)

- [a34ba7c](https://github.com/craigahobbs/picovox/commit/a34ba7c) - better pronunciation of names and rarer words, Don Quixote's in particular (Quixote, Rocinante, Cide Hamete; goatherd, shouldst); accented letters read as their base letters (señor, Doña, Amadís were split into pieces); fix synthesize throwing on any text containing "constructor"; heteronyms read right in more contexts (he tears the page, prices increase, talks progress)

## 1.3.0 (2026-10-19)

- [5f89016](https://github.com/craigahobbs/picovox/commit/5f89016) - twelve voices - add Sarah, Helen, Amy, Kate, and Grace; James, Robert, Michael, David, and Thomas (blends of the model's audiobook readers, each with its own pitch, tone, and pace) beside male and female; voices() gives each voice's description

## 1.2.0 (2026-10-19)

- [c35e39d](https://github.com/craigahobbs/picovox/commit/c35e39d) - a smaller voice network - the d64 student, a 64-wide decoder (305,035 parameters, 385 KB gzipped - was 433 KB): its network 1.24x faster on an iPhone without a JIT, UTMOS within 0.02 of the 80-wide decoder's and a lower word error rate

- [3271126](https://github.com/craigahobbs/picovox/commit/3271126) - the renderer 1.2x faster on an iPhone without a JIT, and nearer the training synthesizer - synthesis 2.6x real time in one worker there (was 2.0x)

## 1.1.0 (2026-10-19)

- [24a8fc9](https://github.com/craigahobbs/picovox/commit/24a8fc9) - faster playback, most of all for JavaScript engines without a JIT - on an iPhone whose Safari interprets JavaScript, the renderer is 1.8x faster and synthesis runs at 2.0x real time (was 1.4x); 52x real time on an M3 Max (was 40x)

- [e5e66f9](https://github.com/craigahobbs/picovox/commit/e5e66f9) - add sentenceFrames and createSentenceRenderer (synthesis.js) - the voice network and the renderer can run in two workers at once (2.7x real time on that iPhone)

- [1c5e2c4](https://github.com/craigahobbs/picovox/commit/1c5e2c4) - add the performance lab (tools/perf) - time the playback pipeline on a phone over the local network

- [370e03c](https://github.com/craigahobbs/picovox/commit/370e03c) - paper: speech synthesis without a JIT (Section 12.4), the steadier heteronyms, and the 1.0.1 work

## 1.0.2 (2026-10-19)

- [6ea6bcd](https://github.com/craigahobbs/picovox/commit/6ea6bcd) - a steadier heteronym context network, the same size - "fresh produce", "the sow", "the muscles contract", and "a bass in the lake" now read right, and none read wrong

## 1.0.1 (2026-10-17)

- [8d11f7c](https://github.com/craigahobbs/picovox/commit/8d11f7c) - a better voice - UTMOS 4.124 to 4.167, Whisper word error rate 1.61% to 1.11%, the same size and speed

- [dddc189](https://github.com/craigahobbs/picovox/commit/dddc189) - pronunciation fixes for 19 pronouncing dictionary errors (Hobbes, Welsh, Gough, Monday, picturesque, ...)

- [1b6bb51](https://github.com/craigahobbs/picovox/commit/1b6bb51) - "lead" before a noun reads in its leading sense (lead story, lead role, lead singer)

- [5f593c9](https://github.com/craigahobbs/picovox/commit/5f593c9) - spell out the month and day abbreviations (Nov. as November, Mon. as Monday)

## 1.0.0 (2026-10-16)

- [4127a6b](https://github.com/craigahobbs/picovox/commit/4127a6b) - PicoVox 1.0.0 - realistic speech synthesis in pure JavaScript, under 1 MB

# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
The readings' measurement - the readings the training speech's voices used for its heteronym tokens (tts.py's corpus;
readings.py's words and classes), measured with our own tool: the CTC phoneme recognizer's vote (ctc.py) where the
readings differ in a full vowel's quality or a consonant. The G2P's heteronym evidence (heteronyms.py,
contextlabels.py) is these readings, and the voice's tokens (tts.py) take the measured reading where the vote differs
from the front end's.

    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.measure    # <corpus>/readings/ (GPU)
    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.measure --said "wasn't" was    # how the voices say words

The measurement of a token (a measured word in a clip, by the clip's alignment): its class (readings.pair_class)
chooses the method - strong: each reading's CTC likelihood (its first variant, with the neighboring words' phones) on
the word's segment, a vote when one is VOTE_MARGIN more likely; voicing: the same with S and Z each only its own token;
weak, merger, and stress: none (the vowels' formants measured the weak and merger classes through 2.0.2, and never
passed their controls - 54 false votes of 568, against 3% allowed - so the classes went unmeasured; the method is in git
history). The controls - words of one pronunciation with a phone swapped (a final S or Z, the stressed vowel for a
partner the recognizer hears apart) - are each method's false votes: a method's readings are used when they're at most
MAX_CONTROL_ERROR of MIN_CONTROL_VOTES or more. The outputs, in <corpus>/readings/: words.json (the measured words,
their classes, and the measurement's key), readings.jsonl (each clip's measured tokens), and summary.json (the controls
and the classes used).

--said prints, for a listener's report of a word whose phones are the dictionary's (train/RUNBOOK.md Section 8), the
voices' votes among a word's forms - the front end's and the dictionary's others - for the words given, or for every
closed-class word: a closed-class word keeps the dictionary's first form unmeasured (its weak forms are contextual),
and where the voices never say that form ("wasn't" - the dictionary's first has the vowel of "watch", the voices
said "wuzn't" in 31 of 31 votes) the voice model learns a blend for it.
"""

import argparse
import collections
import hashlib
import json
import os
import sys
import time

from . import RECIPE_PATH, read_json, tts
from .tts import log
from .readings import CLOSED_CLASS, SPEC_PATH, base, measured_words, read_variants, reading_of, token_words, word_class


# The context of a word - its neighbors' phones when at most NEIGHBOR_SECONDS long, else PAD seconds of the audio; the
# controls - CONTROL_WORDS words a method, at most CONTROL_TOKENS tokens a word; a method's readings are used when its
# controls' false votes are at most MAX_CONTROL_ERROR of MIN_CONTROL_VOTES or more
NEIGHBOR_SECONDS = 1.0
PAD = 0.12
CONTROL_WORDS = 150
CONTROL_TOKENS = 6
MAX_CONTROL_ERROR = 0.03
MIN_CONTROL_VOTES = 100

# The tokens a voice of a word the said command votes on
SAID_TOKENS = 8

# The method of each measured class
METHODS = {'strong': 'ctc', 'voicing': 'voicing'}

# The controls' swaps - a clear stressed vowel for a partner the recognizer hears apart (ctc)
CTC_PARTNERS = {'IY': 'EH', 'EH': 'IY', 'IH': 'AY', 'AY': 'IH', 'AE': 'EY', 'EY': 'AE', 'OW': 'AW', 'AW': 'OW', 'UW': 'OW'}


# The measurement's key (another key measures again) - a hash of what the readings depend on: the method's settings,
# the clips (the selection's with audio) and their alignment (the aligner and the checks, and the front end), and the
# measured words with their readings (the dictionary's and the context labels' spec's, by readings.py) -
# code_files('readings') is the front end with the G2P module, and the dictionary. Of the spec, the measured words
# alone: its seed sentences, collocations, and tag mappings label the context network's examples - an edit of one
# measures nothing again. (Not the alignments themselves: the clips realigned with the measured readings their tokens
# take are the measurement's own outcome.)
def measure_key(settings, clips):
    from . import ctc  # pylint: disable=import-outside-toplevel
    basis = {'settings': [ctc.VOTE_MARGIN, NEIGHBOR_SECONDS, PAD, CONTROL_WORDS, CONTROL_TOKENS, CTC_PARTNERS, METHODS],
             'aligner': tts.aligner_key(), 'checks': settings['checks'], 'clips': [clip['id'] for clip in clips],
             'words': measured_words()[0]}
    return tts.inputs_key(basis, [path for path in tts.code_files('readings') if path != SPEC_PATH])


# A clip's words with their times - [(phones, start, end, labels)] from its alignment record (its phones' labels in
# order, the edge pauses aside; a word without phones, (phones, None, None, []))
def word_times(record):
    labels = [label for label in record['labels'] if label[0] != 'pau']
    words, index = [], 0
    for phones in token_words(record['tokens']):
        count = len(phones.split())
        if count == 0:
            words.append((phones, None, None, []))
        else:
            words.append((phones, labels[index][1], labels[index + count - 1][2], labels[index:index + count]))
            index += count
    return words


# A word's segment and context - (start, end, phones before, phones after)
def word_context(words, position, seconds):
    _, start, end, _ = words[position]
    before, after = [], []
    crop_start, crop_end = max(0.0, start - PAD), min(seconds, end + PAD)
    previous = words[position - 1] if position > 0 else None
    following = words[position + 1] if position + 1 < len(words) else None
    if previous is not None and previous[1] is not None and previous[2] - previous[1] <= NEIGHBOR_SECONDS:
        crop_start, before = previous[1], previous[0].split()
    if following is not None and following[1] is not None and following[2] - following[1] <= NEIGHBOR_SECONDS:
        crop_end, after = following[2], following[0].split()
    return crop_start, crop_end, before, after


# The S and Z positions of a variant (the voicing method's strict positions)
def voicing_positions(variant):
    return {index for index, phone in enumerate(variant.split()) if base(phone) in ('S', 'Z')}


# A clip's measurement tasks - its measured words' tokens ({position, word, class, frontEnd, method, segment, phones,
# labels, candidates} - the words of a measured class, METHODS) and at most two control tokens ({control: True, ...});
# words, the measured words' readings and classes; controls, {word: (method, candidates)}; front, the clip's front end
# tokens and words (its own - the alignment's tokens take the measured readings, frontEnd is the front end's reading)
def clip_tasks(record, words, classes, controls, front):
    timed = word_times(record)
    names, own = front['words'], token_words(front['tokens'])
    tasks = []
    for position, (phones, start, _, labels) in enumerate(timed):
        if start is None or position >= len(names):
            continue
        name = names[position]
        segment = word_context(timed, position, record['seconds'])
        if name in words and classes[name] in METHODS:
            readings = words[name]
            tasks.append({'position': position, 'word': name, 'class': classes[name], 'frontEnd': reading_of(own[position], readings),
                          'method': METHODS[classes[name]], 'segment': segment, 'phones': phones, 'labels': labels,
                          'candidates': [reading[0] for reading in readings]})
        elif name in controls and controls[name][1][0] == phones and sum(bool(task.get('control')) for task in tasks) < 2:
            method, candidates = controls[name]
            tasks.append({'position': position, 'word': name, 'control': True, 'method': method, 'segment': segment,
                          'phones': phones, 'labels': labels, 'candidates': candidates})
    return tasks


# The control words - {word: (method, [the word's pronunciation, the swapped one])}: the corpus's words of one
# pronunciation (not measured, not closed-class, 4+ letters, CONTROL_TOKENS+ tokens), by a hash, CONTROL_WORDS a method
def control_words(counts, variants, measured):
    choices = {'ctc': [], 'voicing': []}
    for word in sorted(counts, key=lambda item: hashlib.sha1(item.encode('utf-8')).hexdigest()):
        if word in measured or word in CLOSED_CLASS or len(word) < 4 or len(variants.get(word, [])) != 1 or counts[word] < CONTROL_TOKENS:
            continue
        phones = variants[word][0].split()
        stressed = next((index for index, phone in enumerate(phones) if phone[-1:] == '1'), None)
        vowel = base(phones[stressed]) if stressed is not None else None
        before_r = stressed is not None and stressed + 1 < len(phones) and base(phones[stressed + 1]) == 'R'
        if base(phones[-1]) in ('S', 'Z'):
            method, swapped = 'voicing', phones[:-1] + ['Z' if base(phones[-1]) == 'S' else 'S']
        elif vowel in CTC_PARTNERS and not before_r:
            method, swapped = 'ctc', phones[:stressed] + [CTC_PARTNERS[vowel] + '1'] + phones[stressed + 1:]
        else:
            continue
        if len(choices[method]) < CONTROL_WORDS:
            choices[method].append((word, ' '.join(swapped)))
    return {word: (method, [variants[word][0], swapped]) for method, items in choices.items() for word, swapped in items}


# A token's candidate scores (a worker task: (its segment's log posteriors, the phones before and after, the candidates,
# the method, vocab)) - (the scores, the vote)
def score_candidates(task):
    from . import ctc  # pylint: disable=import-outside-toplevel
    log_posteriors, before, after, candidates, method, vocab = task
    scores = []
    for candidate in candidates:
        voicing = voicing_positions(candidate) if method == 'voicing' else ()
        scores.append(ctc.candidate_log_likelihood(log_posteriors, before, candidate.split(), after, vocab, voicing))
    return [round(score, 3) for score in scores], ctc.vote(scores)


# The CTC votes of tasks [(clip path, task)] (in place - each task's scores and vote), batch tokens at a time,
# overlapped (ctc.overlapped): the next group's segments read and the last group's candidates scored while the
# recognizer runs
def ctc_votes(model, vocab, device, items, batch, jobs):
    from . import ctc  # pylint: disable=import-outside-toplevel
    from .wav import read_mono  # pylint: disable=import-outside-toplevel
    start_time = time.time()

    # (a group's segments, and its scoring tasks)
    def read(group):
        return [read_mono(path, ctc.CTC_SAMPLE_RATE, start=task['segment'][0], end=task['segment'][1]) for path, task in group]

    def infer(group, segments):
        return [(log_posteriors, task['segment'][2], task['segment'][3], task['candidates'], task['method'], vocab)
                for (_, task), log_posteriors in zip(group, ctc.ctc_log_posteriors(model, device, segments))]
    done = 0
    for group, results in ctc.overlapped([items[offset:offset + batch] for offset in range(0, len(items), batch)], read, infer,
                                         score_candidates, jobs):
        for (_, task), (scores, vote) in zip(group, results):
            task['scores'], task['vote'] = scores, vote
        done += len(group)
        log(f'  ctc {done}/{len(items)} tokens, {time.time() - start_time:.0f} s')


def measure_command(args):
    """The readings of the corpus's heteronym tokens - <corpus>/readings/ (words.json, readings.jsonl, summary.json)"""
    from . import ctc  # pylint: disable=import-outside-toplevel
    start_time = time.time()
    settings = tts.load_settings(args.recipe)
    directory = tts.corpus_dir(settings)
    out = os.path.join(directory, 'readings')
    clips = [clip for clip in tts.selection(settings, args.jobs, args.recipe) if os.path.exists(tts.wav_path(directory, clip))]
    key = measure_key(settings, clips)
    if not args.limit and os.path.exists(os.path.join(out, 'summary.json')) and read_json(os.path.join(out, 'summary.json'))['key'] == key:
        log(f'measure: {out} is current')
        return 0
    words, _ = measured_words()
    classes = {word: word_class(readings) for word, readings in words.items()}
    records = tts.read_alignments(directory)
    clips = [clip for clip in clips if clip['id'] in records and not tts.clip_checks(records[clip['id']], settings['checks'])[0]]
    if args.limit:
        clips = clips[::max(1, len(clips) // args.limit)][:args.limit]
    fronts = tts.clip_fronts(clips, {}, args.jobs)
    names = {clip_id: front['words'] for clip_id, front in fronts.items()}
    counts = collections.Counter(name for clip_names in names.values() for name in clip_names)
    controls = control_words(counts, read_variants(), words)

    # The tokens - each clip's measured words' and controls'
    plan = [(clip, task) for clip in clips for task in clip_tasks(records[clip['id']], words, classes, controls, fronts[clip['id']])]
    per_control = collections.Counter()
    kept = []
    for clip, task in plan:
        if task.get('control'):
            per_control[task['word']] += 1
            if per_control[task['word']] > CONTROL_TOKENS:
                continue
        kept.append((clip, task))
    plan = kept
    log(f'measure: {len(clips)} clips, {sum(not task.get("control") for _, task in plan)} measured tokens, '
        f'{sum(bool(task.get("control")) for _, task in plan)} control tokens')

    # The CTC votes
    model, vocab, device = ctc.load_ctc(args.device)
    ctc_votes(model, vocab, device, [(tts.wav_path(directory, clip), task) for clip, task in plan], args.batch, args.jobs)

    # The controls - each method's false votes, and the classes whose readings are used
    control_results = {}
    for method in sorted(set(METHODS.values())):
        votes = [task['vote'] for _, task in plan if task.get('control') and task['method'] == method and task['vote'] is not None]
        false = sum(vote != 0 for vote in votes)
        control_results[method] = {'votes': len(votes), 'false': false, 'error': round(false / max(1, len(votes)), 4),
                                   'used': len(votes) >= MIN_CONTROL_VOTES and false <= MAX_CONTROL_ERROR * len(votes)}
    used = {name: control_results[method]['used'] for name, method in METHODS.items()}

    # The readings - each clip's measured tokens (a token's reading its vote, when its class is used)
    os.makedirs(out, exist_ok=True)
    by_clip = collections.defaultdict(list)
    for clip, task in plan:
        if not task.get('control'):
            by_clip[clip['id']].append(task)
    with open(os.path.join(out, 'readings.jsonl'), 'w', encoding='utf-8') as file:
        for clip in clips:
            tokens = [{'position': task['position'], 'word': task['word'], 'class': task['class'], 'frontEnd': task['frontEnd'],
                       'vote': task['vote'], 'reading': task['vote'] if used[task['class']] else None, 'scores': task['scores']}
                      for task in by_clip.get(clip['id'], [])]
            if tokens:
                file.write(json.dumps({'id': clip['id'], 'key': clip['key'], 'voice': clip['voice'], 'sex': clip['sex'],
                                       'book': clip['book'], 'text': clip['text'], 'split': clip['split'], 'tokens': tokens}) + '\n')
    with open(os.path.join(out, 'words.json'), 'w', encoding='utf-8') as file:
        json.dump({'key': key, 'words': words, 'classes': classes}, file)
    measured = [task for _, task in plan if not task.get('control')]
    summary = {'key': None if args.limit else key, 'corpus': os.path.basename(directory), 'clips': len(clips), 'tokens': len(measured),
               'byClass': dict(collections.Counter(task['class'] for task in measured)),
               'votes': dict(collections.Counter(task['class'] for task in measured if task['vote'] is not None)),
               'controls': control_results, 'classes': used}
    with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as file:
        json.dump(summary, file, indent=1)
    log(f'measure: {len(measured)} tokens, votes {summary["votes"]}, in {time.time() - start_time:.0f} s; controls '
        f'{ {method: (result["false"], result["votes"]) for method, result in control_results.items()} }; classes used {used}')
    return 0


# A phone string without its stress
def bare(phones):
    return ' '.join(base(phone) for phone in phones.split())


# The forms of a word's token for the vote - the front end's (phones), then the dictionary's other forms (variants -
# stress aside, each once)
def said_candidates(phones, variants):
    candidates = [phones]
    for variant in variants:
        if bare(variant) not in [bare(candidate) for candidate in candidates]:
            candidates.append(variant)
    return candidates


# The forms the source voices say - for a listener's report of a word whose phones are the dictionary's and still
# sounds wrong (train/RUNBOOK.md Section 8): the CTC votes among each word's forms (said_candidates) on at most
# SAID_TOKENS tokens a voice, a line a word, the words the voices say least as the front end does first - args.said's
# words, or every closed-class word of two or more forms (never measured: its form is the dictionary's first,
# whatever the voices say). It prints, and writes nothing.
def said_command(args):
    from . import ctc  # pylint: disable=import-outside-toplevel
    settings = tts.load_settings(args.recipe)
    directory = tts.corpus_dir(settings)
    records = tts.read_alignments(directory)
    clips = [clip for clip in tts.selection(settings, args.jobs, args.recipe)
             if os.path.exists(tts.wav_path(directory, clip)) and clip['id'] in records and
             not tts.clip_checks(records[clip['id']], settings['checks'])[0]]
    fronts = tts.clip_fronts(clips, {}, args.jobs)
    variants = read_variants()
    said = set(args.said or CLOSED_CLASS)

    # The tokens - each word's in each voice, its forms the candidates
    counts = collections.Counter()
    plan = []
    for clip in clips:
        record, front = records[clip['id']], fronts[clip['id']]
        timed = word_times(record)
        for position, (name, phones) in enumerate(zip(front['words'], token_words(front['tokens']))):
            if name not in said or position >= len(timed) or timed[position][1] is None or counts[(clip['voice'], name)] >= SAID_TOKENS:
                continue
            candidates = said_candidates(phones, variants.get(name, []))
            if len(candidates) > 1:
                counts[(clip['voice'], name)] += 1
                plan.append((clip, {'word': name, 'method': 'ctc', 'candidates': candidates,
                                    'segment': word_context(timed, position, record['seconds'])}))
    log(f'measure: {len(clips)} clips, {len(plan)} tokens of {len({task["word"] for _, task in plan})} words')
    model, vocab, device = ctc.load_ctc(args.device)
    ctc_votes(model, vocab, device, [(tts.wav_path(directory, clip), task) for clip, task in plan], args.batch, args.jobs)

    # Each word's votes by form (the front end's first), and the tokens without a vote
    votes = {}
    for _, task in plan:
        word_votes = votes.setdefault(task['word'], {'forms': {}, 'undecided': 0})
        for candidate in task['candidates']:
            word_votes['forms'].setdefault(bare(candidate), [candidate, 0])
        if task['vote'] is None:
            word_votes['undecided'] += 1
        else:
            word_votes['forms'][bare(task['candidates'][task['vote']])][1] += 1
    lines = []
    for word, word_votes in votes.items():
        forms = list(word_votes['forms'].values())
        decided = sum(count for _, count in forms)
        lines.append((forms[0][1] / max(1, decided), word, f'{word:12} {forms[0][1]:3} of {decided:3} as the front end says it '
                      f'({word_votes["undecided"]} undecided): ' + ', '.join(f'{phones} {count}' for phones, count in forms)))
    for _, _, line in sorted(lines):
        print(line)
    return 0


# The command line
def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m picovox_train.measure',
                                     description='The training speech\'s heteronym readings, measured')
    parser.add_argument('--recipe', default=RECIPE_PATH, help='the recipe (default train/data/train.json)')
    parser.add_argument('--batch', type=int, default=256, help='segments at once')
    parser.add_argument('--device', default=None, help='torch device (default mps if available)')
    parser.add_argument('--limit', type=int, help='a sample of this many clips (a quick test - not kept as current)')
    parser.add_argument('-j', '--jobs', type=int, default=None, help='worker processes (default: all cores)')
    parser.add_argument('--said', nargs='*', metavar='WORD', help='instead: the forms the voices say of these words (none: every '
                        'closed-class word) - printed, nothing written')
    args = parser.parse_args(argv)
    return measure_command(args) if args.said is None else said_command(args)

if __name__ == '__main__':
    sys.exit(main())

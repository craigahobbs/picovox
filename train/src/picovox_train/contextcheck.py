# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
The context labels' checks - the tools of a round of the engineered training (train/RUNBOOK.md Section 7): the seed
check of a labels file, the comparison of two seed checks (a label change's acceptance), the tag mappings' trust
table, and the labeling list. The commands (python is PYTHONPATH=train/src build/venv-train/bin/python -B):

    python -m picovox_train.contextcheck seeds --labels DIR/labels.json --work WORK --out SEEDS.json [--seeds 6] [--teachers 4] [-j N]
    python -m picovox_train.contextcheck compare BEFORE.json AFTER.json [--target TEXT ...]
    python -m picovox_train.contextcheck trust --dir DIR [--words WORD,...] [--out TRUST.json]
    python -m picovox_train.contextcheck list --dir DIR --work WORK --out LIST.json --report LIST.md [--teachers 4] [-j N]

DIR is a labels directory (contextlabels.py's outputs - labels.json, aligned.jsonl, aligned-tags.jsonl, books.jsonl).
WORK keeps the trained teachers and networks, each with its inputs' digest: a run again trains only what changed, and
the seed check and the labeling list of the same labels share their teachers. -j trains that many at once, each in a
worker process (the results are the same for any -j); --settings overrides the recipe's network settings (JSON).

1. The seed check: T teachers (the recipe's network seed's - context.py teacher_seeds), then N context networks of the
   seeds seed, seed + 1, ..., each trained toward all T teachers (context.py train_student - two networks' spread is
   their own training's, not their teachers': the paper's Section 9.14), each scored quantized as exported on the
   regression sentences of the kinds (default, context, probe, and the exam with its slices - a sentence is right when
   the slot chosen is a reading it accepts) and on the labels' held-out examples. The result: each kind's mean, standard
   deviation, and range over the seeds; each sentence's seeds wrong; and the networks' pairwise disagreement on the
   held-out examples and the regression sentences. (The context network alone - the app's reading needs the ambiguity
   head to fire and the G2P to say the reading, too: tools/heteronyms.js scores a module.)
2. The comparison of two seed checks (before and after a label change) - accepted when each target sentence is right
   in at least five of six seeds (TARGET_SHARE), no other sentence is wrong in three more seeds (WRONG_MORE) than
   before (the exam's sentences aside - its means are its measure),
   and no kind's mean is lower than before by more than the spread (the larger of the two checks' standard deviations);
   the checks must have the same seeds.
3. The trust table: each candidate word with hand-labeled seed sentences (train/data/context-labels.json) - its tag
   mapping scored on them (spaCy's tag of the word in each sentence, through contextlabels.tag_reading, against the
   seed's reading: right, wrong, or unmapped), the wrong sentences listed, a word flagged when its mapping is wrong on
   FLAG_SHARE or more of them; and the measured (audio) readings of its tokens in the training speech by tag and
   previous word against the mapping - a context where the audio agrees on contextlabels.MIN_AGREEMENT or more of at
   least --least tokens is one the audio fixes (a mapping's evidence, train/RUNBOOK.md Section 7 step 2).
4. The labeling list: every unlabeled window of the ambiguous words in the training books (not the held-out books - a
   superset of the labels' transfer windows, each counted), each read by T teachers of different seeds; grouped by
   the word and the items before and after it, and ranked by the contested readings heard - the word's frequency per
   million words of the listeners' texts (train/data/g2p-books.json's texts, at their weights) times the share of its
   book tokens in the group's windows, each window's share weighted by how the teachers split (1 less the largest vote's
   share). Each group: its windows, how the teachers split, the tags and the tag mapping's readings of its tokens, the
   audio's readings in the same pattern, and a suggested reading where grammar or the audio fixes it (the mapping's
   when it gives one reading to SUGGEST_MAPPED of the group's tokens, else the audio's when it agrees on
   MIN_AGREEMENT of at least SUGGEST_AUDIO tokens) - proposals for a person to review (train/RUNBOOK.md Rule 8), never
   labels.
"""

import argparse
import collections
import hashlib
import itertools
import json
import math
import os
import sys

import numpy

from . import context, contextlabels, g2p, read_json
from .g2p import log_line
from .readings import candidate_words, load_spec, reading_of


# The seed check's regression sentence kinds (tools/heteronyms.js's), and those judged by their means alone - the exam
# (train/data/heteronyms-exam.json: some 1,300 sentences, so a sentence's seeds aren't listed or compared - its slices
# are kinds of their own: "exam near", "exam far" - where the deciding clue is - and "exam grammar", "exam meaning" -
# what decides)
KINDS = ('default', 'context', 'probe', 'exam')
MEAN_KINDS = ('exam',)
SLICES = ('clue', 'decides')

# The comparison's acceptance - a target sentence right in TARGET_SHARE of the seeds (five of six), and no other sentence
# wrong in WRONG_MORE more seeds than before - three: two more is what other seeds do to the same labels (2026-12-10:
# of the 154 sentences, two moved by two seeds between seeds 1-6 and seeds 7-12 of one labels file, none by more -
# the two a comparison had rejected the labels for; a sentence the labels broke went from 0 seeds to 5)
TARGET_SHARE = 5 / 6
WRONG_MORE = 3

# The trust table's flag - a tag mapping wrong on FLAG_SHARE or more of the word's hand labels
FLAG_SHARE = 0.1

# The labeling list's suggestions - the tag mapping's reading of SUGGEST_MAPPED of a group's tokens, or the audio's
# agreement (contextlabels.MIN_AGREEMENT) of at least SUGGEST_AUDIO measured tokens
SUGGEST_MAPPED = 0.9
SUGGEST_AUDIO = 5

# The labeling list's example windows per group, and the characters of book text each side of an example's word
EXAMPLES = 4
SNIPPET = 60


# The check's network settings - the recipe's context network's with the overrides
def check_settings(overrides):
    return {**context.CONTEXT_SETTINGS, **(json.loads(overrides) if overrides else {})}


# A reading's display - its first variant's phones ('none' for no reading; a network's slot past the word's readings
# - the context network has READINGS slots for every word - by its number)
def reading_name(readings, index):
    if index is None:
        return 'none'
    return readings[index][0] if index < len(readings) else f'slot {index} (no reading)'


#
# The teachers and the networks
#

# One teacher (a worker task) - (labels path, seed, settings, log path, state path, digest): context.py teacher_task's
# state (quantized as exported), saved with its inputs' digest
def teacher_job(task):
    import torch  # pylint: disable=import-outside-toplevel
    labels_path, seed, settings, log, path, digest = task
    state = context.teacher_task((labels_path, 0, seed, settings, log))
    torch.save({'digest': digest, 'state': state}, path + '.tmp')
    os.replace(path + '.tmp', path)
    return path


def train_teachers(labels_path, work, count, settings, jobs, log):
    """The teachers' seeds and states - count teachers of the network seed's teacher seeds (context.py teacher_seeds),
    each trained unless the work directory has it from the same labels and settings"""
    import torch  # pylint: disable=import-outside-toplevel
    os.makedirs(work, exist_ok=True)
    seeds = context.teacher_seeds({**settings, 'teachers': count})
    paths, tasks = [], []
    for seed in seeds:
        path = os.path.join(work, f'teacher-{seed}.pt')
        digest = context.fold_digest(labels_path, {**settings, 'seed': seed, 'teachers': 0})
        paths.append(path)
        if not os.path.exists(path) or torch.load(path, weights_only=False)['digest'] != digest:
            tasks.append((labels_path, seed, settings, log, path, digest))
    context.run_tasks(teacher_job, tasks, jobs)
    return seeds, [torch.load(path, weights_only=False)['state'] for path in paths]


def regression_sentences(labels, kinds):
    """The regression sentences a check scores - those of the kinds whose word is ambiguous in the labels: [{kind, word,
    text, occurrence, window, accepted (the slots whose reading the sentence accepts)}], and the others' texts (their
    words aren't ambiguous - the network isn't asked)"""
    sentences, unscored = [], []
    for item, window in contextlabels.regression_items():
        if item['kind'] not in kinds:
            continue
        entry = labels['words'].get(item['word'])
        if entry is None:
            unscored.append(item['text'])
            continue
        accepted = [slot for slot, reading in enumerate(entry['readings']) if set(reading) & set(item['accept'])]
        sentences.append({'kind': item['kind'], 'word': item['word'], 'text': item['text'], 'occurrence': item.get('occurrence', 1),
                          'window': window, 'accepted': accepted, **{name: item[name] for name in SLICES if name in item}})
    return sentences, unscored


# One network of the seed check (a worker task) - (labels path, seed, settings, log path, teachers' states, results path,
# digest, regression windows): the context network trained toward the teachers, quantized as exported - its slots of the
# regression windows and the held-out examples, and its held-out results, written with the digest
def network_job(task):
    labels_path, seed, settings, log, states, path, digest, windows = task
    labels = context.labels_of(labels_path, 0)
    model = context.train_student(labels, 0, {**settings, 'seed': seed}, log, states, prefix=f'network {seed}: ')
    context.WeightQuantizer(model, context.EXPORT).quantize()
    result = context.evaluate_context(lambda chosen: context.context_predict(model, chosen), labels)
    heldout = [example['window'] for example in labels['examples'] if example['split'] == 'heldout']
    right = sum(counts['right'] for counts in result['words'].values())
    with open(path + '.tmp', 'w', encoding='utf-8') as file:
        json.dump({'digest': digest, 'seed': seed, 'regression': context.context_predict(model, windows),
                   'heldout': context.context_predict(model, heldout), 'heldoutRight': right, 'heldoutTotal': len(heldout),
                   'heldoutLine': context.describe_heldout(result), 'gate': context.gate_result(result, labels)[1]}, file)
    os.replace(path + '.tmp', path)
    return path


# The mean share of differing choices over the pairs of networks (None for fewer than two)
def pairwise_disagreement(choices):
    pairs = [numpy.mean(numpy.array(first) != numpy.array(second)) if first else 0.0
             for first, second in itertools.combinations(choices, 2)]
    return float(numpy.mean(pairs)) if pairs else None


def check_result(sentences, networks, kinds):
    """The seed check's result of its networks' results (network_job's): {seeds, kinds: {kind: {total, right (per seed),
    mean, sd, min, max}}, sentences: [{kind, word, text, occurrence, wrongSeeds, wrong}], disagreement: {heldout,
    regression}, heldout: [per seed]}"""
    seeds = [network['seed'] for network in networks]
    summary = {}

    # The seeds' scores of sentences
    def scores(indexes):
        rights = [sum(network['regression'][index] in sentences[index]['accepted'] for index in indexes) for network in networks]
        return {'total': len(indexes), 'right': rights, 'mean': float(numpy.mean(rights)), 'sd': float(numpy.std(rights)),
                'min': min(rights), 'max': max(rights)}

    for kind in kinds:
        indexes = [index for index, sentence in enumerate(sentences) if sentence['kind'] == kind]
        summary[kind] = scores(indexes)
        if kind in MEAN_KINDS:
            for name in SLICES:
                for value in sorted({sentences[index][name] for index in indexes if name in sentences[index]}):
                    summary[f'{kind} {value}'] = scores([index for index in indexes if sentences[index].get(name) == value])
    scored = []
    for index, sentence in enumerate(sentences):
        wrong = [network['seed'] for network in networks if network['regression'][index] not in sentence['accepted']]
        scored.append({**{key: sentence[key] for key in ('kind', 'word', 'text', 'occurrence')}, 'wrongSeeds': wrong, 'wrong': len(wrong)})
    return {'seeds': seeds, 'kinds': summary, 'sentences': scored,
            'disagreement': {'heldout': pairwise_disagreement([network['heldout'] for network in networks]),
                             'regression': pairwise_disagreement([network['regression'] for network in networks])},
            'heldout': [{'seed': network['seed'], 'line': network['heldoutLine'], 'gate': network['gate']} for network in networks]}


# A share as a percentage (or '-' for none)
def percent(share):
    return '-' if share is None else f'{100 * share:.2f}%'


# The seed check's report lines
def describe_check(result):
    count = len(result['seeds'])
    lines = [f'{count} networks (seeds {", ".join(str(seed) for seed in result["seeds"])}), {len(result["teachers"])} teachers '
             f'({", ".join(str(seed) for seed in result["teachers"])})']
    lines.append('; '.join(f'{kind} {summary["mean"]:.2f}/{summary["total"]} (sd {summary["sd"]:.2f}, {summary["min"]}-{summary["max"]})'
                           for kind, summary in result['kinds'].items()))
    lines.append(f'disagreement (pairs of networks): held-out examples {percent(result["disagreement"]["heldout"])}, '
                 f'regression sentences {percent(result["disagreement"]["regression"])}')
    lines.extend(f'seed {network["seed"]}: {network["line"]}' for network in result['heldout'])
    for kind in MEAN_KINDS:
        misses = [sentence['wrong'] for sentence in result['sentences'] if sentence['kind'] == kind and sentence['wrong']]
        if misses:
            lines.append(f'{kind} sentences wrong in every seed: {misses.count(count)}, in some: {len(misses) - misses.count(count)}')
    wrong = sorted((sentence for sentence in result['sentences'] if sentence['wrong'] and sentence['kind'] not in MEAN_KINDS),
                   key=lambda sentence: -sentence['wrong'])
    lines.append(f'sentences wrong in a seed or more: {len(wrong)}')
    lines.extend(f'   {sentence["wrong"]}/{count} {sentence["kind"]}: {sentence["word"]}: {sentence["text"]}' for sentence in wrong)
    if result['unscored']:
        lines.append(f'not scored (the word isn\'t ambiguous in the labels): {"; ".join(result["unscored"])}')
    return lines


def command_seeds(args):
    """The seed check of a labels file - <out> (JSON), and its report"""
    settings = check_settings(args.settings)
    kinds = args.kinds.split(',')
    labels = read_json(args.labels)
    sentences, unscored = regression_sentences(labels, kinds)
    teacher_seeds, states = train_teachers(args.labels, args.work, args.teachers, settings, args.jobs, args.log)
    windows = [sentence['window'] for sentence in sentences]
    seeds = [int(settings['seed']) + index for index in range(args.seeds)]
    paths, tasks = [], []
    for seed in seeds:
        path = os.path.join(args.work, f'network-{seed}.json')
        inputs = {**settings, 'seed': seed, 'teacherSeeds': teacher_seeds,
                  'regression': hashlib.sha1(json.dumps(windows).encode('utf-8')).hexdigest()}
        digest = context.fold_digest(args.labels, inputs)
        paths.append(path)
        if not context.fold_done(path, digest):
            tasks.append((args.labels, seed, settings, args.log, states, path, digest, windows))
    context.run_tasks(network_job, tasks, args.jobs)
    result = {'labels': args.labels, 'settings': settings, 'teachers': teacher_seeds, 'unscored': unscored,
              **check_result(sentences, [read_json(path) for path in paths], kinds)}
    with open(args.out, 'w', encoding='utf-8') as file:
        json.dump(result, file, indent=1)
    print('\n'.join(describe_check(result)))
    return 0


#
# The comparison - a label change's acceptance
#

# A sentence's key - (kind, word, text, occurrence)
def sentence_key(sentence):
    return (sentence['kind'], sentence['word'], sentence['text'], sentence['occurrence'])


def compare_checks(before, after, targets):
    """The acceptance of a label change by its seed checks (before and after) - (accepted, the reasons it isn't, notes)"""
    reasons, notes = [], []
    count = len(after['seeds'])
    if before['seeds'] != after['seeds']:
        return False, [f'the checks\' seeds differ ({before["seeds"]} and {after["seeds"]}) - compare checks of the same seeds'], notes
    before_wrong = {sentence_key(sentence): sentence['wrong'] for sentence in before['sentences']}
    targeted = set()
    for target in targets:
        matches = [sentence for sentence in after['sentences'] if sentence['text'] == target]
        if not matches:
            reasons.append(f'the target isn\'t a scored sentence: {target}')
        for sentence in matches:
            targeted.add(sentence_key(sentence))
            right, needed = count - sentence['wrong'], math.ceil(TARGET_SHARE * count - 1e-9)
            line = f'target right in {right} of {count} seeds (before {count - before_wrong.get(sentence_key(sentence), 0)}): {target}'
            if right >= needed:
                notes.append(line)
            else:
                reasons.append(f'{line} - {needed} needed')
    for sentence in after['sentences']:
        key = sentence_key(sentence)
        if key in targeted or sentence['kind'] in MEAN_KINDS:
            continue
        wrong_before = before_wrong.get(key, 0)
        if sentence['wrong'] >= wrong_before + WRONG_MORE:
            reasons.append(f'wrong in {sentence["wrong"]} seeds (before {wrong_before}): {sentence["kind"]}: {sentence["text"]}')
        elif sentence['wrong'] != wrong_before:
            notes.append(f'wrong in {sentence["wrong"]} seeds (before {wrong_before}): {sentence["kind"]}: {sentence["text"]}')
    for kind, summary in after['kinds'].items():
        old = before['kinds'].get(kind)
        if old is None:
            notes.append(f'{kind}: not in the check before')
            continue
        spread = max(old['sd'], summary['sd'])
        line = f'{kind} mean {summary["mean"]:.2f}/{summary["total"]} (before {old["mean"]:.2f}/{old["total"]}, spread {spread:.2f})'
        if summary['mean'] < old['mean'] - spread - 1e-9:
            reasons.append(f'{line} - lower by more than the spread')
        else:
            notes.append(line)
    for name in ('heldout', 'regression'):
        notes.append(f'disagreement, {name}: {percent(after["disagreement"][name])} (before {percent(before["disagreement"][name])})')
    return not reasons, reasons, notes


def command_compare(args):
    """Compare two seed checks - accept or reject the label change, with the reasons"""
    accepted, reasons, notes = compare_checks(read_json(args.before), read_json(args.after), args.target or [])
    for line in notes:
        print(line)
    for line in reasons:
        print(f'REJECT: {line}')
    print('accept' if accepted else 'reject')
    return 0 if accepted else 1


#
# The trust table
#

def seed_mappings(words, seeds, tags):
    """The tag mapping on the seed sentences - seeds [(word, reading, text)] (dictionary order), tags their tags
    (contextlabels.tag_texts') - {word: {right, wrong, unmapped, total, wrongSentences: [{text, reading, mapped, tag,
    previous}], unmappedTags: {tag: count}}}"""
    table = {}
    for (word, reading, text), text_tags in zip(seeds, tags):
        counts = table.setdefault(word, {'right': 0, 'wrong': 0, 'unmapped': 0, 'total': 0, 'wrongSentences': [], 'unmappedTags': {}})
        items, sequence = contextlabels.context_items(text)
        previous = contextlabels.previous_items(items, sequence).get
        offset = next(offset for item, offset in items if item == word)
        tag = text_tags.get(str(offset))
        mapped = contextlabels.tag_reading(words[word], tag, text[offset:offset + len(word)], previous(offset, '')) if tag else None
        counts['total'] += 1
        if mapped is None:
            counts['unmapped'] += 1
            counts['unmappedTags'][str(tag)] = counts['unmappedTags'].get(str(tag), 0) + 1
        elif mapped == reading:
            counts['right'] += 1
        else:
            counts['wrong'] += 1
            readings = words[word]['readings']
            counts['wrongSentences'].append({'text': text, 'reading': reading_name(readings, reading),
                                             'mapped': reading_name(readings, mapped), 'tag': tag, 'previous': previous(offset, '')})
    return table


def audio_contexts(words, chosen, aligned, aligned_tags, least, examples=3):
    """The measured readings of the chosen words' aligned tokens by tag and previous item, against the tag mapping -
    {word: {tokens, mappedTokens, agree, contexts: [{tag, previous, tokens, readings: {reading: count}, mapped, agree,
    majority, share, fixed (the audio agrees on MIN_AGREEMENT of least tokens or more), disagrees (fixed, the mapping
    another reading), examples}]}} - the contexts by their tokens, most first"""
    groups = collections.defaultdict(lambda: {'readings': collections.Counter(), 'mapped': collections.Counter(), 'agree': 0,
                                              'examples': []})
    for record, token, tag, before, mapped in contextlabels.aligned_tokens(words, aligned, aligned_tags):
        if token['word'] not in chosen:
            continue
        group = groups[(token['word'], tag, before)]
        group['readings'][token['reading']] += 1
        group['mapped'][mapped] += 1
        group['agree'] += mapped == token['reading']
        if len(group['examples']) < examples:
            group['examples'].append(f'{reading_name(words[token["word"]]["readings"], token["reading"])}: '
                                     f'{snippet(record["text"], token["offset"], token["word"])}')
    table = {}
    for (word, tag, before), group in sorted(groups.items(), key=lambda item: -sum(item[1]['readings'].values())):
        readings = words[word]['readings']
        entry = table.setdefault(word, {'tokens': 0, 'mappedTokens': 0, 'agree': 0, 'contexts': []})
        tokens = sum(group['readings'].values())
        majority, majority_count = group['readings'].most_common(1)[0]
        mapped = max(group['mapped'].items(), key=lambda item: (item[0] is not None, item[1]))[0]
        fixed = tokens >= least and majority_count / tokens >= contextlabels.MIN_AGREEMENT
        mapped_tokens = tokens - group['mapped'][None]
        entry['tokens'] += tokens
        entry['mappedTokens'] += mapped_tokens
        entry['agree'] += group['agree']
        entry['contexts'].append({
            'tag': tag, 'previous': before, 'tokens': tokens,
            'readings': {reading_name(readings, reading): count for reading, count in group['readings'].most_common()},
            'mapped': None if mapped is None else reading_name(readings, mapped), 'mappedTokens': mapped_tokens, 'agree': group['agree'],
            'majority': reading_name(readings, majority), 'share': majority_count / tokens, 'fixed': fixed,
            'disagrees': fixed and mapped is not None and mapped != majority, 'examples': group['examples']})
    return table


# A word's token in its text, bracketed, with SNIPPET characters each side
def snippet(text, offset, word):
    start, end = max(0, offset - SNIPPET), offset + len(word)
    return (('...' if start else '') + text[start:offset] + '[' + text[offset:end] + ']' + text[end:end + SNIPPET] +
            ('...' if end + SNIPPET < len(text) else ''))


def trust_table(words, spec, tags, aligned, aligned_tags, extra=(), least=5):
    """The trust table (see the module's description) - {word: {readings, seeds (seed_mappings'), flagged, audio
    (audio_contexts')}} for each word with seed sentences, and the extra words"""
    seeds = [(seed['word'], reading_of(seed['phones'], words[seed['word']]['readings']), text)
             for seed in spec['seeds'] for text in seed['texts']]
    mappings = seed_mappings(words, seeds, tags)
    chosen = set(mappings) | set(extra)
    audio = audio_contexts(words, chosen, aligned, aligned_tags, least)
    table = {}
    for word in sorted(chosen):
        counts = mappings.get(word, {'right': 0, 'wrong': 0, 'unmapped': 0, 'total': 0, 'wrongSentences': [], 'unmappedTags': {}})
        table[word] = {'readings': [reading[0] for reading in words[word]['readings']], 'seeds': counts,
                       'flagged': counts['total'] > 0 and counts['wrong'] / counts['total'] >= FLAG_SHARE - 1e-9,
                       'audio': audio.get(word, {'tokens': 0, 'mappedTokens': 0, 'agree': 0, 'contexts': []})}
    return table


# The trust table's report lines - every word's counts, then the flagged and extra words' wrong sentences and audio contexts
def describe_trust(table, shown, least):
    flagged = [word for word, entry in table.items() if entry['flagged']]
    sentences = sum(entry['seeds']['total'] for entry in table.values())
    lines = [f'trust: {sum(1 for entry in table.values() if entry["seeds"]["total"])} words with seed sentences ({sentences} sentences); '
             f'the tag mapping wrong on {100 * FLAG_SHARE:.0f}% or more of its hand labels: ' +
             (', '.join(f'{word} ({table[word]["seeds"]["wrong"]}/{table[word]["seeds"]["total"]})' for word in flagged) or 'none'),
             f'{"word":14} {"seeds":>5} {"right":>5} {"wrong":>5} {"unmapped":>8} {"wrong%":>7}   audio: mapped tokens agreeing']
    for word, entry in sorted(table.items(), key=lambda item: (-item[1]['flagged'], item[0])):
        seeds, audio = entry['seeds'], entry['audio']
        share = f'{100 * seeds["wrong"] / seeds["total"]:.1f}%' if seeds['total'] else '-'
        agreement = f'{audio["agree"]}/{audio["mappedTokens"]}' + (f' ({100 * audio["agree"] / audio["mappedTokens"]:.0f}%)'
                                                                   if audio['mappedTokens'] else '') + f' of {audio["tokens"]} tokens'
        lines.append(f'{word:14} {seeds["total"]:5} {seeds["right"]:5} {seeds["wrong"]:5} {seeds["unmapped"]:8} {share:>7}'
                     f'{" *" if entry["flagged"] else "  "} {agreement}')
    for word in [word for word in table if table[word]['flagged'] or word in shown]:
        entry = table[word]
        lines.append(f'{word} ({" / ".join(entry["readings"])}) - the mapping\'s wrong seed sentences:')
        lines.extend(f'   {wrong["tag"]} after {wrong["previous"]!r} -> {wrong["mapped"]} (the seed {wrong["reading"]}): {wrong["text"]}'
                     for wrong in entry['seeds']['wrongSentences'])
        lines.append(f'{word} - the audio by tag and previous item ({least} tokens or more):')
        for item in entry['audio']['contexts']:
            if item['tokens'] < least:
                continue
            readings = ', '.join(f'{reading} {count}' for reading, count in item['readings'].items())
            verdict = ''
            if item['disagrees']:
                verdict = f' - the audio fixes {item["majority"]}, the mapping DISAGREES'
            elif item['fixed'] and item['mapped'] is None:
                verdict = f' - the audio fixes {item["majority"]}, unmapped'
            lines.append(f'   {item["tag"]!s:5} {item["previous"]!r:14} {readings}; mapped {item["mapped"]}{verdict}')
    return lines


def command_trust(args):
    """The trust table of the tag mappings - its report, and <out> (JSON)"""
    spec = load_spec()
    words = candidate_words(spec)
    contextlabels.set_tagger(words)
    texts = [text for seed in spec['seeds'] for text in seed['texts']]
    tags = contextlabels.tag_texts(texts)
    aligned, aligned_tags = contextlabels.read_aligned(args.dir)
    shown = [word for word in (args.words or '').split(',') if word]
    table = trust_table(words, spec, tags, aligned, aligned_tags, shown, args.least)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as file:
            json.dump(table, file, indent=1)
    print('\n'.join(describe_trust(table, shown, args.least)))
    return 0


#
# The labeling list
#

def listener_frequencies():
    """The words' frequencies per million words of the listeners' texts (train/data/g2p-books.json's texts, each at its
    weight - 1 if none) - (counts {word: weighted count}, weighted tokens)"""
    books = read_json(g2p.BOOKS_PATH)
    counts = collections.Counter()
    tokens = 0
    for text in list(books['books'].values()) + list(books.get('eval', {}).values()):
        weight = text.get('weight', 1)
        tokens += weight * text['tokens']
        for word, count in text['counts'].items():
            counts[word] += weight * count
    return counts, tokens


def book_windows(directory, labels, words, limit=None):
    """The ambiguous words' windows in the training books (books.jsonl, not the held-out books) that aren't labeled
    (an example's or a regression sentence's) - ({window tuple: {word, count, tags, mapped (slots), snippet}}, {word:
    its tokens in the books}); limit - the books file's first records only"""
    held = contextlabels.regression_windows()
    known = {tuple(example['window']) for example in labels['examples']}
    windows = {}
    tokens = collections.Counter()
    with open(os.path.join(directory, 'books.jsonl'), encoding='utf-8') as file:
        for record in map(json.loads, itertools.islice(file, limit)):
            if record['book'] in contextlabels.HELD_OUT_BOOKS:
                continue
            items, sequence = contextlabels.context_items(record['text'])
            previous = contextlabels.previous_items(items, sequence)
            for index, (item, offset) in enumerate(items):
                if not isinstance(item, str) or item not in labels['words']:
                    continue
                tokens[item] += 1
                key = tuple(contextlabels.context_window(sequence, index))
                if key in known or contextlabels.held_window(key) in held:
                    continue
                entry = windows.get(key)
                if entry is None:
                    entry = windows[key] = {'word': item, 'count': 0, 'tags': collections.Counter(), 'mapped': collections.Counter(),
                                            'snippet': snippet(record['text'], offset, item)}
                tag = record['tags'].get(str(offset))
                mapped = contextlabels.tag_reading(words[item], tag, record['text'][offset:offset + len(item)],
                                                   previous.get(offset, '')) if tag else None
                entry['count'] += 1
                entry['tags'][str(tag)] += 1
                entry['mapped'][None if mapped is None else labels['words'][item]['order'].index(mapped)] += 1
    return windows, tokens


# A window's pattern - the items before and after its word
def window_pattern(window):
    middle = len(window) // 2
    return window[middle - 1], window[middle + 1]


def audio_patterns(labels, aligned):
    """The measured readings (slots) of the ambiguous words' aligned tokens by pattern - {(word, before, after): Counter}"""
    patterns = collections.defaultdict(collections.Counter)
    for record in aligned:
        items, sequence = contextlabels.context_items(record['text'])
        labeled = [(token['offset'], token['word'], token['reading']) for token in record['tokens'] if token['word'] in labels['words']]
        for example in contextlabels.text_examples(items, sequence, labeled):
            slot = labels['words'][example['word']]['order'].index(example['reading'])
            patterns[(example['word'], *window_pattern(example['window']))][slot] += 1
    return patterns


# A teachers' split's name - the votes of each slot, most first ("3-1")
def split_name(votes):
    return '-'.join(str(count) for count in sorted(votes.values(), reverse=True))


def labeling_groups(windows, votes, tokens, frequencies, labels, patterns):
    """The labeling list's groups, ranked (see the module's description) - windows (book_windows'), votes {window tuple:
    Counter of the teachers' slots}, tokens {word: book tokens}, frequencies {word: per million}, patterns
    (audio_patterns') - [{word, before, after, score, ...}] of the groups the teachers split on, the highest score
    first"""
    grouped = collections.defaultdict(list)
    for key, entry in windows.items():
        grouped[(entry['word'], *window_pattern(key))].append(key)
    # Each window's contested tokens - its tokens times the teachers' split (1 less the largest vote's share)
    contested = {key: entry['count'] * (1 - max(votes[key].values()) / sum(votes[key].values())) for key, entry in windows.items()}
    groups = []
    for (word, before, after), keys in grouped.items():
        readings = labels['words'][word]['readings']
        total_contested = sum(contested[key] for key in keys)
        if total_contested <= 0:
            continue
        count = sum(windows[key]['count'] for key in keys)
        slot_tokens, splits, tags, mapped = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
        for key in keys:
            for slot, number in votes[key].items():
                slot_tokens[slot] += windows[key]['count'] * number / sum(votes[key].values())
            splits[split_name(votes[key])] += 1
            tags.update(windows[key]['tags'])
            mapped.update(windows[key]['mapped'])
        audio = patterns.get((word, before, after), collections.Counter())
        suggestion = None
        best, best_count = max(((slot, number) for slot, number in mapped.items() if slot is not None), key=lambda item: item[1],
                               default=(None, 0))
        if best is not None and best_count / count >= SUGGEST_MAPPED - 1e-9:
            suggestion = {'reading': readings[best][0], 'basis': f'the tag mapping ({best_count} of {count} tokens)'}
        elif audio:
            slot, number = audio.most_common(1)[0]
            if sum(audio.values()) >= SUGGEST_AUDIO and number / sum(audio.values()) >= contextlabels.MIN_AGREEMENT:
                suggestion = {'reading': readings[slot][0], 'basis': f'the audio ({number} of {sum(audio.values())} tokens)'}
        examples = sorted(keys, key=lambda window_key: (-contested[window_key], -windows[window_key]['count']))[:EXAMPLES]
        groups.append({
            'word': word, 'before': before, 'after': after, 'pattern': f'{before or "(edge)"} _ {after or "(edge)"}',
            'score': frequencies[word] * total_contested / tokens[word], 'perMillion': frequencies[word],
            'windows': len(keys), 'tokens': count, 'contested': total_contested, 'wordShare': count / tokens[word],
            'teachers': {reading_name(readings, slot): number / count for slot, number in slot_tokens.most_common()},
            'splits': dict(splits.most_common()), 'tags': dict(tags.most_common()),
            'mapped': {reading_name(readings, slot): number for slot, number in mapped.most_common()},
            'audio': {readings[slot][0]: number for slot, number in audio.most_common()}, 'suggestion': suggestion,
            'examples': [{'window': list(key), 'snippet': windows[key]['snippet'], 'count': windows[key]['count'],
                          'teachers': {reading_name(readings, slot): number for slot, number in votes[key].most_common()}}
                         for key in examples]
        })
    groups.sort(key=lambda group: (-group['score'], group['word'], group['pattern']))
    return groups


# The labeling list's Markdown report
def list_report(result, top):
    lines = [
        '# The labeling list', '',
        f'Labels {result["labels"]} ({result["words"]} ambiguous words); {len(result["teachers"])} teachers (seeds '
        f'{", ".join(str(seed) for seed in result["teachers"])}); {result["windows"]} unlabeled windows of the training books '
        f'({result["tokens"]} tokens), {result["contestedWindows"]} where the teachers split, in {len(result["groups"])} groups '
        '(the word, the items before and after it).', '',
        'The score: the word\'s frequency per million words of the listeners\' texts times the share of its book tokens in '
        'the group\'s windows, each window weighted by how the teachers split (1 less the largest vote\'s share) - the '
        'contested readings per million words heard, if the books\' contexts were the listeners\'. A suggestion is the tag '
        f'mapping\'s (one reading for {100 * SUGGEST_MAPPED:.0f}% of the group\'s tokens) or the audio\'s (the measured tokens '
        f'of the same pattern agreeing on {100 * contextlabels.MIN_AGREEMENT:.0f}% of {SUGGEST_AUDIO} or more): a proposal to '
        'review, never a label (train/RUNBOOK.md Rule 8).', '',
        '## The groups', ''
    ]
    for rank, group in enumerate(result['groups'][:top], 1):
        suggestion = group['suggestion']
        lines.extend([
            f'### {rank}. {group["word"]}: `{group["pattern"]}` - score {group["score"]:.3f}', '',
            f'- {group["windows"]} windows, {group["tokens"]} tokens ({100 * group["wordShare"]:.2f}% of the word\'s book tokens); '
            f'the word {group["perMillion"]:.1f} per million',
            '- teachers: ' + ', '.join(f'{reading} {100 * share:.0f}%' for reading, share in group['teachers'].items()) +
            ' (windows by split: ' + ', '.join(f'{split} {count}' for split, count in group['splits'].items()) + ')',
            '- tags: ' + ', '.join(f'{tag} {count}' for tag, count in group['tags'].items()) + '; the tag mapping: ' +
            ', '.join(f'{reading} {count}' for reading, count in group['mapped'].items()),
            '- audio (the pattern\'s measured tokens): ' +
            (', '.join(f'{reading} {count}' for reading, count in group['audio'].items()) or 'none'),
            '- suggested: ' +
            (f'{suggestion["reading"]} ({suggestion["basis"]})' if suggestion else 'none - meaning decides, or no evidence'),
            '- examples:'
        ])
        lines.extend(f'  - {example["snippet"]} ({example["count"]}x; teachers ' +
                     ', '.join(f'{reading} {count}' for reading, count in example['teachers'].items()) + ')'
                     for example in group['examples'])
        lines.append('')
    lines.extend(['## The words', '', '| Word | Per million | Book tokens | Contested tokens | Score (all groups) |',
                  '| --- | --- | --- | --- | --- |'])
    for word, entry in sorted(result['byWord'].items(), key=lambda item: -item[1]['score']):
        lines.append(f'| {word} | {entry["perMillion"]:.1f} | {entry["tokens"]} | {entry["contested"]:.1f} | {entry["score"]:.3f} |')
    return '\n'.join(lines) + '\n'


def command_list(args):
    """The labeling list of a labels directory - <out> (JSON, the top groups) and <report> (Markdown)"""
    settings = check_settings(args.settings)
    labels_path = os.path.join(args.dir, 'labels.json')
    labels = read_json(labels_path)
    words = candidate_words(load_spec())
    teacher_seeds, states = train_teachers(labels_path, args.work, args.teachers, settings, args.jobs, args.log)
    teachers = context.build_teachers(states, settings)
    windows, tokens = book_windows(args.dir, labels, words, args.paragraphs)
    keys = list(windows)
    log_line(args.log, f'list: {len(keys)} unlabeled windows of {len(labels["words"])} ambiguous words; the teachers\' choices')
    choices = [context.context_predict(teacher, [list(key) for key in keys]) for teacher in teachers]
    votes = {key: collections.Counter(choice[index] for choice in choices) for index, key in enumerate(keys)}
    counts, weighted = listener_frequencies()
    frequencies = {word: 1e6 * (counts[word] + 1) / weighted for word in labels['words']}
    aligned, _ = contextlabels.read_aligned(args.dir)
    groups = labeling_groups(windows, votes, tokens, frequencies, labels, audio_patterns(labels, aligned))
    by_word = {}
    for group in groups:
        entry = by_word.setdefault(group['word'], {'perMillion': group['perMillion'], 'tokens': tokens[group['word']], 'contested': 0.0,
                                                   'score': 0.0})
        entry['contested'] += group['contested']
        entry['score'] += group['score']
    result = {'labels': labels_path, 'teachers': teacher_seeds, 'words': len(labels['words']), 'windows': len(keys),
              'tokens': sum(entry['count'] for entry in windows.values()),
              'contestedWindows': sum(1 for key in keys if len(votes[key]) > 1), 'byWord': by_word, 'groups': groups[:args.top]}
    with open(args.out, 'w', encoding='utf-8') as file:
        json.dump(result, file, indent=1)
    with open(args.report, 'w', encoding='utf-8') as file:
        file.write(list_report({**result, 'groups': groups}, args.top))
    print(f'list: {len(groups)} groups the teachers split on ({result["contestedWindows"]} of {len(keys)} windows); the top: ' +
          '; '.join(f'{group["word"]}: {group["pattern"]} {group["score"]:.3f}' for group in groups[:10]))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m picovox_train.contextcheck', description='The context labels\' checks')
    commands = parser.add_subparsers(dest='command', required=True)

    # The settings of the commands that train
    def training(command):
        command.add_argument('--work', required=True, help='the trained teachers\' and networks\' directory (resumable)')
        command.add_argument('--teachers', type=int, default=int(context.CONTEXT_SETTINGS['teachers']))
        command.add_argument('--settings', help='JSON settings over the recipe\'s network settings')
        command.add_argument('-j', '--jobs', type=int, default=1, help='trainings at once (worker processes)')
        command.add_argument('--log')
    seeds_parser = commands.add_parser('seeds', help='the seed check of a labels file')
    seeds_parser.add_argument('--labels', required=True)
    seeds_parser.add_argument('--out', required=True, help='the result (JSON)')
    seeds_parser.add_argument('--seeds', type=int, default=6, help='the networks (their seeds the recipe\'s, then the next)')
    seeds_parser.add_argument('--kinds', default=','.join(KINDS), help='the regression sentences\' kinds')
    training(seeds_parser)
    seeds_parser.set_defaults(func=command_seeds)
    compare_parser = commands.add_parser('compare', help='a label change\'s acceptance - two seed checks')
    compare_parser.add_argument('before')
    compare_parser.add_argument('after')
    compare_parser.add_argument('--target', action='append', help='a sentence the change targets (its text; repeated)')
    compare_parser.set_defaults(func=command_compare)
    trust_parser = commands.add_parser('trust', help='the tag mappings\' trust table')
    trust_parser.add_argument('--dir', required=True, help='the labels directory (aligned.jsonl, aligned-tags.jsonl)')
    trust_parser.add_argument('--words', help='more words to show (comma-separated)')
    trust_parser.add_argument('--least', type=int, default=5, help='the least tokens of an audio context shown and fixed')
    trust_parser.add_argument('--out', help='the table (JSON)')
    trust_parser.set_defaults(func=command_trust)
    list_parser = commands.add_parser('list', help='the labeling list')
    list_parser.add_argument('--dir', required=True, help='the labels directory (labels.json, aligned.jsonl, books.jsonl)')
    list_parser.add_argument('--out', required=True, help='the top groups (JSON)')
    list_parser.add_argument('--report', required=True, help='the top groups (Markdown)')
    list_parser.add_argument('--top', type=int, default=300, help='the groups written')
    list_parser.add_argument('--paragraphs', type=int, help='the books file\'s first records only')
    training(list_parser)
    list_parser.set_defaults(func=command_list)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())

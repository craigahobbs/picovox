# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
The written sentences - a heteronym's reading is learned from the sentences it is seen in, and the books (novels: the
third person, the past tense) lack whole readings and registers: the noun "upset" has 9 examples of 305, "does" the
deer 15 of 3,033, and a recipe's imperative "Read the label" almost none. So sentences are written to order: for each
reading of a word, a writer (a language model, or a person) follows the brief - sentences spread over every
grammatical frame the reading takes, its topics, and the listeners' registers - and the sentences that pass the check
are kept in train/data/context-sentences.json: seed sentences like context-labels.json's, hand labels by another name
(readings.load_spec adds them to the seeds - the labels, the trust table, and the list read them as seeds).

On 2026-12-10, 40 sentences a reading of the 18 words the exam (train/data/heteronyms-exam.json) scored lowest raised
those words' exam score from 67.4% to 81.6% (four seeds of the plain network; every word's rose) with the other
words' unchanged (88.7% to 89.7%); examples made by putting a heteronym in an unambiguous word's place in the books'
sentences (its tag mapping's reading of the other word's tag) raised the exam a point and lost two of the 61 context
sentences - not kept.

On 2026-12-11, far sentences (brief --far: what decides the reading is four or more words from the word, and the three
words on each side don't settle it) of 21 words raised the exam from 91.7% to 92.5% under the window of three items
each side they were written to get beyond - and to 93.9% under a window of ten, which without them scored the same as
three (six seeds each): the sentences and the window work together, neither alone.

The commands (python is PYTHONPATH=train/src build/venv-train/bin/python -B):

    python -m picovox_train.contextwrite brief --words WORD,... [--count 40] [--far] [--out BRIEF.md]
    python -m picovox_train.contextwrite add WRITTEN.json ... [--write]

1. The brief - the writer's instructions and the words' readings: each reading's phones (its first variant) and its
   meaning (the file's, once a reading has one - else the writer gives it, and it is reviewed against the phones when
   the sentences are added: a meaning on the wrong reading is forty wrong labels). The writer's file is a JSON list of
   readings, [{word, phones, meaning, texts}]. With --far, the far sentences' brief: longer sentences under the far
   rule.
2. The check - a sentence is dropped when its word isn't a candidate heteronym or its phones aren't a reading of it,
   when its reading's meaning isn't the file's (a writer copies a given meaning - another is the other reading's
   sentences under these phones: on 2026-12-11 a writer gave a verb's 24 sentences the noun's phones), when the front
   end doesn't give the word exactly once in it, when its window's held-out part (contextlabels.HELD_WINDOW items each
   side) is a regression or exam sentence's (the labels would hold it out), or when a sentence of the file or the
   writer's has the same window already. The counts by reading and reason are printed; --write adds the rest to the file (a
   reading's meaning kept once set). The exam is never read by a writer and never edited for a result: it is the
   measure the sentences are judged on (train/RUNBOOK.md Sections 7 and 8).
"""

import argparse
import collections
import json
import sys

from . import contextlabels, readings


# The words of a brief's readings before the writer's instructions
BRIEF = '''\
You are writing training sentences for a small neural network that decides how to pronounce English heteronyms (words
with more than one pronunciation, like "bass" the fish and "bass" the sound) from the words around them. The network
sees up to {window} words on each side of the heteronym, within one sentence.{sees}

Below are the words, each reading with its phones (ARPAbet, the stress as a digit) and its meaning. Where a meaning is
empty, work it out from the phones and write it yourself (the part of speech or the sense, and a rhyme or a respelling);
copy a given meaning unchanged.
Read no other file, and no web page: the sentences must be written independently of the project's tests.

Write exactly {count} sentences for each reading. Write the result to the file you are given as one JSON list with an
object for each reading: {{"word": "bass", "phones": "B AE1 S", "meaning": "the fish (rhymes with mass)", "texts": [...]}}
- the phones exactly as given.

Rules for every sentence:
- The word appears exactly once, in exactly that spelling (not another form: "lead", not "leads" or "leading"). It is
  capitalized only as the sentence's first word - but a reading that is a proper name ("Polish", of Poland) is
  capitalized wherever it is, and is inside the sentence, not its first word, in all but a few of its sentences. No
  other word of the list appears in the sentence.
- A fluent native speaker reading it aloud would say the given reading without any doubt. If a reading is debatable in
  a sentence, don't write that sentence. (A tense must be fixed by the sentence itself: "She read it yesterday" is the
  past, "They read every night" the present; "I read the news" could be either - don't write it.)
{far}- One sentence, {length} words, ordinary punctuation, no quotation marks, no words in capitals, no brackets, no digits.
- Natural modern English a person would write. No two sentences of a word share the same three words before the word
  or the same three words after it - vary the neighbors as much as you can: the neighbors are what the network learns.
- Write every sentence yourself: none made by a script or a template, and no stock phrase put before a sentence to
  lengthen it ("As a rule, ...") - a phrase that repeats is a neighbor that repeats.

Spread each reading's sentences systematically over grammatical frames - every position the reading can take. Work out
the frames of each reading before writing, and use each several times with different neighbors. Frames, for example:
- verbs: the imperative as the sentence's first word ("Read the manual first."), the imperative after an adverb
  ("Always read ..."), after "to", after a modal (will, can, must, should, might, would), after do, does, or did (and
  "not"), after a pronoun or a noun subject, in a question, after "and", "or", or "then" in a chain of verbs, the
  passive or the perfect after has, have, had, was, or been (where the reading allows), an adverb between the auxiliary
  and the verb;
- nouns: after the, a, this, that, my, their, every, each, some, or no, after an adjective, as the sentence's first
  word, after a preposition, before "of", as the sentence's last word, as the first part of a compound ("bass guitar",
  "content warning"), after a number word, in a list;
- adjectives: before a noun, after is, was, seems, feels, or became, after very, quite, so, or too, in a comparison.
For readings that differ by meaning and not by grammar (the two nouns "bass", "tears", "bow", "lead"), spread them over
the distinct topics and the typical neighbor words of each meaning too.

Spread the registers across each reading's sentences: recipes and cooking instructions, product manuals and safety
instructions, software documentation and error messages, news and sports reports, science and nature writing, business
and legal writing, everyday conversation (the first and second person), and narrative fiction (the past tense, the
third person).{short}

When done, check your file with a small script - valid JSON, {count} texts for each reading, the word exactly once in
each text (a whole word, any case), no text twice - and fix what fails. Then report the counts and, in two or three
lines, the readings that were hard to write for and why.

The words:
'''


# The brief's parts - of the sentences near and far: what the network sees, the far rule, a sentence's length, and the
# short sentences
BRIEF_NEAR = {
    'sees': '',
    'far': '',
    'length': '3 to 18',
    'short': ' About a quarter of each reading\'s sentences are short (3 to 6 words).'
}
BRIEF_FAR = {
    'sees': ' Its other\nsentences have what decides a reading within three words of the word; these don\'t.',
    'far': '''\
- The far rule - the point of these sentences. In every sentence, what tells a reader the reading is far from the word:
  at least four words away, on either side, and the three words right before the word and the three right after it do
  not settle the reading by themselves (read alone, those six words would fit the other reading as well). Ways to do
  it, each used several times for a reading, with different words:
  - a verb far from its subject: a phrase or a clause between them ("The shops along the river road in our town
    object to the new parking rules." - "shops ... object"), or a parenthetical in commas right before the verb ("The
    committee will, once every member has spoken, object.");
  - a noun or an adjective at the end of a list, or after two or three other adjectives ("The print was faint, uneven,
    and minute.", "It was a long, loud, and entirely pointless protest.");
  - a tense fixed at the far end of the sentence ("Last winter, long before the roads were cleared, we read by
    candlelight every evening."; "Every evening, once the dishes are done, we read by the fire.");
  - a noun whose article or adjective is four or more words before it, or which starts a sentence whose verb comes
    late; a verb whose object or adverb comes late;
  - for readings that differ by meaning, the topic's telling word (river, amplifier, needle, archer) four or more
    words away, with neutral words next to the word.
  Check each sentence: cover everything but the three words before the word and the three after - if the reading is
  still certain, rewrite it.
''',
    'length': '10 to 26',
    'short': ''
}


# The written sentences' readings by (word, reading index) - the file's entries (their phones a variant of the reading)
def written_readings(words, written):
    return {(entry['word'], readings.reading_of(entry['phones'], words[entry['word']]['readings'])): entry for entry in written['readings']}


# A brief's lines - the instructions (the far sentences', with far) and each word's readings ({word, phones, meaning})
def brief_lines(words, written, names, count, far=False):
    stored = written_readings(words, written)
    entries = [{'word': word, 'phones': reading[0], 'meaning': stored.get((word, index), {}).get('meaning', '')}
               for word in names for index, reading in enumerate(words[word]['readings'])]
    parts = BRIEF_FAR if far else BRIEF_NEAR
    return [BRIEF.format(count=count, window=contextlabels.WINDOW, **parts), json.dumps(entries, indent=1, ensure_ascii=False)]


def command_brief(args):
    words = readings.candidate_words(readings.load_spec())
    names = args.words.split(',')
    unknown = [word for word in names if word not in words]
    if unknown:
        print(f'not candidate heteronyms: {", ".join(unknown)}', file=sys.stderr)
        return 1
    text = '\n'.join(brief_lines(words, readings.read_json(readings.SENTENCES_PATH), names, args.count, args.far)) + '\n'
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as file:
            file.write(text)
    else:
        sys.stdout.write(text)
    return 0


# A sentence's window of its word - None unless the front end gives the word exactly once
def sentence_window(word, text):
    items, sequence = contextlabels.context_items(text)
    positions = [index for index, (item, _) in enumerate(items) if item == word]
    return tuple(contextlabels.context_window(sequence, positions[0])) if len(positions) == 1 else None


def check_written(words, written, entries):
    """The check of a writer's readings ([{word, phones, meaning, texts}]) against the file's - (the readings to add:
    {(word, reading index): {meaning, texts}}, the counts dropped by reason: {reason: count})"""
    held = contextlabels.regression_windows()
    stored = written_readings(words, written)
    seen = set()
    for entry in written['readings']:
        for text in entry['texts']:
            seen.add((entry['word'], sentence_window(entry['word'], text)))
    added = {}
    dropped = collections.Counter()
    for entry in entries:
        word = entry['word']
        index = readings.reading_of(entry['phones'], words[word]['readings']) if word in words else None
        if index is None:
            dropped['not a candidate heteronym\'s reading'] += len(entry['texts'])
            continue
        meaning = stored.get((word, index), {}).get('meaning', '')
        if meaning and entry.get('meaning', meaning) != meaning:
            dropped['a meaning that isn\'t the reading\'s'] += len(entry['texts'])
            continue
        reading = added.setdefault((word, index), {'meaning': entry.get('meaning', ''), 'texts': []})
        for text in entry['texts']:
            window = sentence_window(word, text.strip())
            if window is None:
                dropped['the word isn\'t in it exactly once'] += 1
            elif contextlabels.held_window(window) in held:
                dropped['a regression or exam sentence\'s window'] += 1
            elif (word, window) in seen:
                dropped['a window the sentences have already'] += 1
            else:
                seen.add((word, window))
                reading['texts'].append(text.strip())
    return added, dropped


# Add checked readings (check_written's) to the file's - a new reading after the others, a reading's meaning kept once set
def add_written(words, written, added):
    stored = written_readings(words, written)
    for (word, index), reading in added.items():
        entry = stored.get((word, index))
        if entry is None:
            entry = {'word': word, 'phones': words[word]['readings'][index][0], 'meaning': '', 'texts': []}
            written['readings'].append(entry)
        entry['meaning'] = entry['meaning'] or reading['meaning']
        entry['texts'].extend(reading['texts'])


def command_add(args):
    words = readings.candidate_words(readings.load_spec())
    written = readings.read_json(readings.SENTENCES_PATH)
    entries = [entry for path in args.files for entry in readings.read_json(path)]
    added, dropped = check_written(words, written, entries)
    stored = written_readings(words, written)
    for (word, index), reading in sorted(added.items()):
        before = len(stored[(word, index)]['texts']) if (word, index) in stored else 0
        print(f'{word} {words[word]["readings"][index][0]}: {len(reading["texts"])} added to {before} - {reading["meaning"]}')
    print(f'{sum(len(reading["texts"]) for reading in added.values())} sentences of {len(added)} readings; dropped: ' +
          (', '.join(f'{count} {reason}' for reason, count in sorted(dropped.items())) or 'none'))
    if args.write:
        add_written(words, written, added)
        with open(readings.SENTENCES_PATH, 'w', encoding='utf-8') as file:
            json.dump(written, file, indent=1, ensure_ascii=False)
            file.write('\n')
        print(f'written: {readings.SENTENCES_PATH}')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m picovox_train.contextwrite', description='The written sentences')
    commands = parser.add_subparsers(dest='command', required=True)
    brief_parser = commands.add_parser('brief', help='the writer\'s brief of words')
    brief_parser.add_argument('--words', required=True, help='the words (comma-separated)')
    brief_parser.add_argument('--count', type=int, default=40, help='the sentences a reading')
    brief_parser.add_argument('--far', action='store_true', help='the far sentences\' brief - what decides a reading is far from it')
    brief_parser.add_argument('--out', help='the brief\'s file (default: standard output)')
    brief_parser.set_defaults(func=command_brief)
    add_parser = commands.add_parser('add', help='check a writer\'s sentences, and add them to the file')
    add_parser.add_argument('files', nargs='+', help='the writer\'s files (JSON)')
    add_parser.add_argument('--write', action='store_true', help='add the checked sentences to the file')
    add_parser.set_defaults(func=command_add)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())

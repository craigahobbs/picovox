# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
The unseen texts' measure - what a listener hears in a text nobody labeled (the paper's Section 9.17, train/RUNBOOK.md
Section 8). The texts (train/data/unseen.json "texts") were written to order by a writer who saw nothing of the project;
their words are never labeled, or they stop being unseen. A G2P module speaks them as the package does
(tools/pronounceTokens.js), and each word said is a heteronym (judged in its sentence), a word no label covers, a word
said unlike its label, or - not judged - a word said as a label has it.

A verdict (the file's "verdicts") is a reader's judgment of one pronunciation: "ok", "borderline" (arguable - a name's
stress, a foreign name), or "wrong". It is made blind: the sheet lists each pronunciation without a verdict once,
shuffled, the modules unnamed, for a reader who sees only the sheet. A verdict is kept, so the next module is judged only
on what no module said before it.

    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.unseen report [MODULE ...]
    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.unseen sheet OUT MODULE ...
    PYTHONPATH=train/src build/venv-train/bin/python -B -m picovox_train.unseen judged OUT.json VERDICTS.json

A label is any pronunciation the training has for the word: the dictionary's forms, the books' labels, the relabeled
targets, and the unknown words' labels (Wiktionary's and the teachers'). A label can be wrong, and a word said as a wrong
label has it isn't judged - the measure's blind spot.
"""

import argparse
import collections
import json
import os
import random
import re
import subprocess
import sys

from . import ROOT, g2p, read_json, root_relative


# The measure's file (its texts' paths are relative to its directory), and the installed module
UNSEEN_PATH = os.path.join(ROOT, 'train', 'data', 'unseen.json')
MODULE_PATH = os.path.join(ROOT, 'lib', 'models', 'g2pModel.js')

# The verdicts, and the seed of the sheet's order
VERDICTS = ('ok', 'borderline', 'wrong')
SHEET_SEED = 20261216

# A possessive, and its suffix's phones (lib/lexicon.js suffixedPhones)
POSSESSIVE_REGEX = re.compile(r'^(.{2,})\'s$')
SUFFIX_REGEX = re.compile(r' (?:IH0 Z|Z|S)$')


# A text's words as a module says them (tools/pronounceTokens.js) - its Markdown marks removed
def text_tokens(text_path, module_path):
    with open(text_path, encoding='utf-8') as file:
        text = re.sub(r'[*_`]', '', re.sub(r'^#+\s*', '', file.read(), flags=re.M))
    process = subprocess.run(['node', os.path.join(ROOT, 'tools', 'pronounceTokens.js'), os.path.abspath(module_path)],
                             input=text, capture_output=True, encoding='utf-8', check=True)
    return json.loads(process.stdout)


# The labels - {word: its labeled pronunciations}
def load_labels():
    data = g2p.final_data()[1]
    labels = collections.defaultdict(set)
    for word, variants in data['all'].items():
        labels[word].update(' '.join(phones) for phones in variants)
    for source in (data['first'], data['labels']):
        for word, phones in source.items():
            labels[word].add(' '.join(phones))
    return labels


# What there is to judge of a token - None if it's said as a label has it, else (its kind, its verdict's key: (word,
# phones, a heteronym's context), the sheet's note). A possessive is judged as its word is.
def token_item(token, labels):
    word, phones, context = token['word'], token['phones'], token['context']
    if token['ambiguous']:
        return 'heteronym', (word, phones, context), f'in: {context}'
    possessive = POSSESSIVE_REGEX.match(word)
    stem, stem_phones = (possessive.group(1), SUFFIX_REGEX.sub('', phones)) if possessive else (word, phones)
    if stem not in labels:
        return 'no label', (word, phones, None), f'e.g.: {context}'
    if stem_phones not in labels[stem]:
        return 'unlike its label', (word, phones, None), f'dictionary: {" | ".join(sorted(labels[stem]))}; e.g.: {context}'
    return None


# What there is to judge of a module - {text: (its count of words said, its tokens' items)}
def module_items(unseen, module_path, labels):
    texts = {}
    for name, path in unseen['texts'].items():
        tokens = text_tokens(os.path.join(os.path.dirname(UNSEEN_PATH), path), module_path)
        texts[name] = (len(tokens), [item for item in (token_item(token, labels) for token in tokens) if item is not None])
    return texts


# A verdict's key, and the keys' order in the file and before the sheet's shuffle
def verdict_key(entry):
    return entry['word'], entry['phones'], entry.get('context')


def key_order(key):
    return key[0], key[1], key[2] or ''


# Write the measure's file - a verdict a line
def write_unseen(path, unseen):
    head = json.dumps({key: value for key, value in unseen.items() if key != 'verdicts'}, indent=4, ensure_ascii=False)
    verdicts = ',\n'.join('        ' + json.dumps(entry, ensure_ascii=False) for entry in unseen['verdicts'])
    with open(path, 'w', encoding='utf-8') as file:
        file.write(f'{head[:-2]},\n    "verdicts": [\n{verdicts}\n    ]\n}}\n')


# The report's line of a text (or of them all) - its counts: tokens, unjudged, and each verdict's
def report_line(name, counts):
    return (f'    {name}: wrong {counts["wrong"]} of {counts["tokens"]} ({1000 * counts["wrong"] / counts["tokens"]:.1f} per 1,000), '
            f'borderline {counts["borderline"]}, unjudged {counts["unjudged"]}')


# The report's line of the wrong tokens' kinds or words, the most frequent first
def wrong_line(title, counts):
    return f'    {title}: {", ".join(f"{name} {count}" for name, count in counts.most_common()) or "none"}'


def command_report(args):
    """Each module's wrong words per 1,000, by text and in all - with the arguable ones, those without a verdict (judge
    them - sheet - before comparing modules), and the wrong words by kind and by word: a name repeated through a text can
    be all of a difference"""
    unseen = read_json(UNSEEN_PATH)
    verdicts = {verdict_key(entry): entry['verdict'] for entry in unseen['verdicts']}
    labels = load_labels()
    for module_path in args.modules:
        print(f'{module_path}:')
        total, kinds, words = collections.Counter(), collections.Counter(), collections.Counter()
        for name, (token_count, items) in module_items(unseen, module_path, labels).items():
            judged = [(verdicts.get(key, 'unjudged'), kind, key[0]) for kind, key, _ in items]
            counts = collections.Counter(verdict for verdict, _, _ in judged)
            counts['tokens'] = token_count
            total.update(counts)
            kinds.update(kind for verdict, kind, _ in judged if verdict == 'wrong')
            words.update(word for verdict, _, word in judged if verdict == 'wrong')
            print(report_line(name, counts))
        print(report_line('all', total))
        print(wrong_line('wrong, by kind', kinds))
        print(wrong_line('wrong, by word', words))
    return 0


def command_sheet(args):
    """The blind sheet of the pronunciations without a verdict - OUT.txt, the reader's (a line each: its number, word,
    phones, its labels, and a sentence it's said in), and OUT.json, the lines' keys"""
    unseen = read_json(UNSEEN_PATH)
    judged = {verdict_key(entry) for entry in unseen['verdicts']}
    labels = load_labels()
    notes = {}
    for module_path in args.modules:
        for _, items in module_items(unseen, module_path, labels).values():
            for _, key, note in items:
                if key not in judged:
                    notes.setdefault(key, note)
    keys = sorted(notes, key=key_order)
    random.Random(SHEET_SEED).shuffle(keys)
    with open(args.out + '.txt', 'w', encoding='utf-8') as file:
        for number, key in enumerate(keys, 1):
            file.write(f'{number:4d}. {key[0]}  =>  {key[1]}    ({notes[key]})\n')
    with open(args.out + '.json', 'w', encoding='utf-8') as file:
        json.dump(dict(enumerate(keys, 1)), file, indent=1, ensure_ascii=False)
    print(f'{args.out}.txt: {len(keys)} pronunciations without a verdict')
    return 0


def command_judged(args):
    """Keep a reader's verdicts of a sheet ({number: {"verdict", "note"}} - every number of the sheet's judged)"""
    keys, judged = read_json(args.sheet), read_json(args.verdicts)
    missing = [number for number in keys if judged.get(number, {}).get('verdict') not in VERDICTS]
    if missing:
        print(f'{args.verdicts}: no verdict for {", ".join(missing)}', file=sys.stderr)
        return 1
    unseen = read_json(UNSEEN_PATH)
    entries = {verdict_key(entry): entry for entry in unseen['verdicts']}
    for number, (word, phones, context) in keys.items():
        verdict = judged[number]
        entry = {'word': word, 'phones': phones, 'context': context, 'verdict': verdict['verdict'], 'note': verdict.get('note')}
        entries[word, phones, context] = {key: value for key, value in entry.items() if value}
    unseen['verdicts'] = [entries[key] for key in sorted(entries, key=key_order)]
    write_unseen(UNSEEN_PATH, unseen)
    print(f'{root_relative(UNSEEN_PATH)}: {len(keys)} verdicts kept, {len(entries)} in all')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='picovox_train.unseen', description="The unseen texts' measure")
    commands = parser.add_subparsers(dest='command', required=True)
    report_parser = commands.add_parser('report', help="each module's wrong words per 1,000")
    report_parser.add_argument('modules', nargs='*', default=[MODULE_PATH], metavar='MODULE', help='a G2P module (default: the installed)')
    report_parser.set_defaults(func=command_report)
    sheet_parser = commands.add_parser('sheet', help='the blind sheet of the pronunciations without a verdict')
    sheet_parser.add_argument('out', metavar='OUT', help="the sheet's path, without its extension")
    sheet_parser.add_argument('modules', nargs='+', metavar='MODULE', help='a G2P module')
    sheet_parser.set_defaults(func=command_sheet)
    judged_parser = commands.add_parser('judged', help="keep a reader's verdicts of a sheet")
    judged_parser.add_argument('sheet', metavar='OUT.json', help="the sheet's keys")
    judged_parser.add_argument('verdicts', metavar='VERDICTS.json', help="the reader's verdicts, by the sheet's numbers")
    judged_parser.set_defaults(func=command_judged)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())

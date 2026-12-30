# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import json
import os
import shutil
import subprocess
import tempfile
import unittest
import unittest.mock

from picovox_train import g2p, unseen

from .helpers import captured, run_module


# The labels of the tests - g2p.final_data's
DATA = {
    'all': {'cat': [['K', 'AE1', 'T']], 'record': [['R', 'EH1', 'K', 'ER0', 'D'], ['R', 'IH0', 'K', 'AO1', 'R', 'D']]},
    'first': {'cat': ['K', 'AE1', 'T']},
    'labels': {'catlike': ['K', 'AE1', 'T', 'L', 'AY2', 'K']}
}

# The words said of each text by two modules - each (word, phones), a heteronym's with its context
TOKENS = {
    'old.js': {
        'The Cat\n\nA zorb.\n': [('cat', 'K AE1 T'), ("cat's", 'K AE1 T S'), ('zorb', 'Z AO1 B'), ("zorb's", 'Z AO1 B Z')],
        'He read it.\n': [('read', 'R IY1 D', 'he [read] it'), ('catlike', 'K AE1 T L IH0 K')]
    },
    'new.js': {
        'The Cat\n\nA zorb.\n': [('cat', 'K AA1 T'), ("cat's", 'K AE1 T S'), ('zorb', 'Z AO1 R B'), ("zorb's", 'Z AO1 R B Z')],
        'He read it.\n': [('read', 'R EH1 D', 'he [read] it'), ('catlike', 'K AE1 T L AY2 K')]
    }
}


# The verdicts of the tests - the old module's, but its "catlike"
VERDICTS = [
    {'word': 'read', 'phones': 'R IY1 D', 'context': 'he [read] it', 'verdict': 'wrong', 'note': 'the past tense'},
    {'word': 'zorb', 'phones': 'Z AO1 B', 'verdict': 'wrong', 'note': 'no R'},
    {'word': "zorb's", 'phones': 'Z AO1 B Z', 'verdict': 'borderline'}
]


# tools/pronounceTokens.js's stand-in
def pronounce_tokens(command, **options):
    tokens = [
        {'word': word, 'phones': phones, 'ambiguous': bool(context), 'context': context[0] if context else f'said [{word}]'}
        for word, phones, *context in TOKENS[os.path.basename(command[2])][options['input']]
    ]
    return subprocess.CompletedProcess(command, 0, json.dumps(tokens))


class TestUnseen(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.path = os.path.join(self.directory, 'unseen.json')
        self.write('one.md', '## The *Cat*\n\nA `zorb`.\n')
        self.write('two.md', 'He _read_ it.\n')
        unseen.write_unseen(self.path, {
            'description': 'The tests\' texts', 'texts': {'one': 'one.md', 'two': 'two.md'}, 'verdicts': VERDICTS
        })

    def tearDown(self):
        shutil.rmtree(self.directory)

    def write(self, name, text):
        path = os.path.join(self.directory, name)
        with open(path, 'w', encoding='utf-8') as file:
            file.write(text)
        return path

    def read(self, name):
        with open(os.path.join(self.directory, name), encoding='utf-8') as file:
            return file.read()

    # Run a command on the tests' file, labels, and modules - (status, stdout, stderr)
    def run_command(self, *arguments):
        with unittest.mock.patch.object(unseen, 'UNSEEN_PATH', self.path), \
                unittest.mock.patch.object(g2p, 'final_data', lambda: ({}, DATA)), \
                unittest.mock.patch('subprocess.run', side_effect=pronounce_tokens), \
                captured() as (stdout, stderr):
            status = unseen.main(list(arguments))
        return status, stdout.getvalue(), stderr.getvalue()

    def test_report(self):
        # A word said as a label has it isn't judged - a possessive as its word is - and what has no verdict is counted
        self.assertEqual(self.run_command('report', 'old.js', 'new.js'), (0, '\n'.join([
            'old.js:',
            '    one: wrong 1 of 4 (250.0 per 1,000), borderline 1, unjudged 0',
            '    two: wrong 1 of 2 (500.0 per 1,000), borderline 0, unjudged 1',
            '    all: wrong 2 of 6 (333.3 per 1,000), borderline 1, unjudged 1',
            '    wrong, by kind: no label 1, heteronym 1',
            '    wrong, by word: zorb 1, read 1',
            'new.js:',
            '    one: wrong 0 of 4 (0.0 per 1,000), borderline 0, unjudged 3',
            '    two: wrong 0 of 2 (0.0 per 1,000), borderline 0, unjudged 1',
            '    all: wrong 0 of 6 (0.0 per 1,000), borderline 0, unjudged 4',
            '    wrong, by kind: none',
            '    wrong, by word: none',
            ''
        ]), ''))

    def test_sheet(self):
        # Each pronunciation without a verdict once, the modules unnamed - the lines' keys beside them
        out = os.path.join(self.directory, 'sheet')
        self.assertEqual(self.run_command('sheet', out, 'old.js', 'new.js', 'new.js'),
                         (0, f'{out}.txt: 5 pronunciations without a verdict\n', ''))
        lines = self.read('sheet.txt').splitlines()
        self.assertEqual([line[:6] for line in lines], [f'   {number}. ' for number in range(1, 6)])
        self.assertEqual(sorted(line[6:] for line in lines), [
            'cat  =>  K AA1 T    (dictionary: K AE1 T; e.g.: said [cat])',
            'catlike  =>  K AE1 T L IH0 K    (dictionary: K AE1 T L AY2 K; e.g.: said [catlike])',
            'read  =>  R EH1 D    (in: he [read] it)',
            'zorb  =>  Z AO1 R B    (e.g.: said [zorb])',
            "zorb's  =>  Z AO1 R B Z    (e.g.: said [zorb's])"
        ])
        keys = json.loads(self.read('sheet.json'))
        self.assertEqual([f'{word}  =>  {phones}' for word, phones, _ in keys.values()], [line[6:].split('    (')[0] for line in lines])
        self.assertEqual([context for _, _, context in keys.values() if context], ['he [read] it'])

    def test_judged(self):
        # The reader's verdicts join the file's, in order (a verdict judged again replaced), a verdict a line
        sheet = self.write('sheet.json', json.dumps({
            '1': ['zorb', 'Z AO1 R B', None], '2': ['read', 'R EH1 D', 'he [read] it'], '3': ['zorb', 'Z AO1 B', None]
        }))
        verdicts = self.write('verdicts.json', json.dumps({
            '1': {'verdict': 'ok', 'note': ''}, '2': {'verdict': 'ok'}, '3': {'verdict': 'borderline', 'note': 'an R, lightly – said'}
        }))
        status, stdout, stderr = self.run_command('judged', sheet, verdicts)
        self.assertEqual((status, stderr), (0, ''))
        self.assertRegex(stdout, r'unseen\.json: 3 verdicts kept, 5 in all\n$')
        self.assertEqual(self.read('unseen.json'), '\n'.join([
            '{',
            '    "description": "The tests\' texts",',
            '    "texts": {',
            '        "one": "one.md",',
            '        "two": "two.md"',
            '    },',
            '    "verdicts": [',
            '        {"word": "read", "phones": "R EH1 D", "context": "he [read] it", "verdict": "ok"},',
            '        {"word": "read", "phones": "R IY1 D", "context": "he [read] it", "verdict": "wrong", "note": "the past tense"},',
            '        {"word": "zorb", "phones": "Z AO1 B", "verdict": "borderline", "note": "an R, lightly – said"},',
            '        {"word": "zorb", "phones": "Z AO1 R B", "verdict": "ok"},',
            '        {"word": "zorb\'s", "phones": "Z AO1 B Z", "verdict": "borderline"}',
            '    ]',
            '}',
            ''
        ]))

    def test_judged_missing(self):
        # A number without a verdict, or with one that isn't a verdict - nothing is kept
        before = self.read('unseen.json')
        sheet = self.write('sheet.json', json.dumps({str(number): ['zorb', f'Z{number}', None] for number in range(1, 4)}))
        verdicts = self.write('verdicts.json', json.dumps({'1': {'verdict': 'ok'}, '2': {'verdict': 'fine'}}))
        self.assertEqual(self.run_command('judged', sheet, verdicts), (1, '', f'{verdicts}: no verdict for 2, 3\n'))
        self.assertEqual(self.read('unseen.json'), before)

    def test_texts(self):
        # The committed file - its texts are there, and each verdict's one of the three, once, in order
        data = unseen.read_json(unseen.UNSEEN_PATH)
        for path in data['texts'].values():
            self.assertTrue(os.path.isfile(os.path.join(os.path.dirname(unseen.UNSEEN_PATH), path)), path)
        keys = [unseen.key_order(unseen.verdict_key(entry)) for entry in data['verdicts']]
        self.assertEqual(keys, sorted(set(keys)))
        self.assertEqual({entry['verdict'] for entry in data['verdicts']}, set(unseen.VERDICTS))

    def test_script(self):
        # The command line - its help
        code, stdout, _ = run_module('picovox_train.unseen', ['--help'])
        self.assertEqual(code, 0)
        self.assertIn('usage: picovox_train.unseen', stdout)

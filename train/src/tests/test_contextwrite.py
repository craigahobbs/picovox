# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import json
import os
import shutil
import tempfile
import unittest
import unittest.mock

from picovox_train import contextlabels, contextwrite, readings

from . import helpers
from .helpers import captured, run_module
from .test_contextlabels import tiny_words


# The written sentences' file of the tests - a reading with a meaning and a sentence
def written_file():
    return {'description': 'The written sentences', 'readings': [
        {'word': 'bass', 'phones': 'B AE1 S', 'meaning': 'the fish', 'texts': ['The bass swam under the dock.']}
    ]}


# A regression set of the tests - a sentence whose window is held out
REGRESSION = [{'word': 'bass', 'text': 'He caught a bass.', 'kind': 'probe', 'accept': ['B AE1 S'], 'reject': ['B EY1 S']}]


class TestContextWrite(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.sentences = os.path.join(self.directory, 'context-sentences.json')
        self.write_json('context-sentences.json', written_file())

    def tearDown(self):
        shutil.rmtree(self.directory)

    def write_json(self, name, value):
        path = os.path.join(self.directory, name)
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(value, file)
        return path

    # Run a command with the tiny words, the tests' file, and the tests' regression set - (status, stdout, stderr)
    def run_command(self, *arguments):
        with unittest.mock.patch.object(readings, 'candidate_words', lambda spec: tiny_words()), \
                unittest.mock.patch.object(readings, 'load_spec', lambda: {}), \
                unittest.mock.patch.object(readings, 'SENTENCES_PATH', self.sentences), \
                helpers.json_files(contextlabels, {contextlabels.TEST_PATH: REGRESSION, contextlabels.EXAM_PATH: []}), \
                captured() as (stdout, stderr):
            status = contextwrite.main(list(arguments))
        return status, stdout.getvalue(), stderr.getvalue()

    def test_brief(self):
        # The instructions, then the words' readings - a stored meaning given, another left to the writer
        status, stdout, _ = self.run_command('brief', '--words', 'bass,read', '--count', '12')
        self.assertEqual(status, 0)
        self.assertIn('Write exactly 12 sentences for each reading.', stdout)
        self.assertIn('12 texts for each reading', stdout)
        self.assertIn('{"word": "bass", "phones": "B AE1 S", "meaning": "the fish (rhymes with mass)", "texts": [...]}', stdout)
        self.assertEqual(json.loads(stdout[stdout.index('The words:\n') + len('The words:\n'):]), [
            {'word': 'bass', 'phones': 'B AE1 S', 'meaning': 'the fish'}, {'word': 'bass', 'phones': 'B EY1 S', 'meaning': ''},
            {'word': 'read', 'phones': 'R IY1 D', 'meaning': ''}, {'word': 'read', 'phones': 'R EH1 D', 'meaning': ''}
        ])

        self.assertIn('sees up to 3 words on each side of the heteronym, within one sentence.\n', stdout)
        self.assertIn('- One sentence, 3 to 18 words, ordinary punctuation', stdout)
        self.assertIn('About a quarter of each reading\'s sentences are short (3 to 6 words).\n', stdout)
        self.assertNotIn('The far rule', stdout)

        # The far sentences' brief
        status, stdout, _ = self.run_command('brief', '--words', 'bass', '--far')
        self.assertEqual(status, 0)
        self.assertIn('within one sentence. Its other\nsentences have what decides a reading within three words', stdout)
        self.assertIn('- The far rule - the point of these sentences.', stdout)
        self.assertIn('  still certain, rewrite it.\n- One sentence, 10 to 26 words, ordinary punctuation', stdout)
        self.assertIn('third person).\n', stdout)
        self.assertNotIn('are short', stdout)
        self.assertLessEqual(max(len(line) for line in stdout[:stdout.index('The words:')].split('\n')), 120)

        # To a file; a word that isn't a candidate
        path = os.path.join(self.directory, 'brief.md')
        self.assertEqual(self.run_command('brief', '--words', 'lead', '--out', path), (0, '', ''))
        with open(path, encoding='utf-8') as file:
            self.assertIn('Write exactly 40 sentences for each reading.', file.read())
        self.assertEqual(self.run_command('brief', '--words', 'bass,cat,dog'), (1, '', 'not candidate heteronyms: cat, dog\n'))

    def test_sentence_window(self):
        self.assertEqual(contextwrite.sentence_window('bass', 'He caught a bass.'), ('he', 'caught', 'a', 'bass', '.', '', ''))
        self.assertIsNone(contextwrite.sentence_window('bass', 'The bass ate a bass.'))
        self.assertIsNone(contextwrite.sentence_window('bass', 'He caught a fish.'))

    def test_add(self):
        # A writer's readings - a reading of the file (its meaning the file's), a new one, a word and phones that aren't a
        # candidate's reading, and a reading with another meaning than the file's (the other reading's sentences);
        # sentences dropped: the word twice, a regression sentence's window, the file's window, and a window twice
        # (whitespace around a text removed)
        written = self.write_json('written.json', [
            {'word': 'bass', 'phones': 'B AE1 S', 'meaning': 'the low sound', 'texts': ['The bass shook the floor.', 'More bass.']},
            {'word': 'bass', 'phones': 'B AE1 S', 'meaning': 'the fish', 'texts': [
                'Sea bass tastes best grilled.', 'The bass ate a bass.', 'He caught a bass.', 'The bass swam under the dock.',
                ' Sea bass tastes best grilled. '
            ]},
            {'word': 'bass', 'phones': 'B EY1 S', 'meaning': 'the low sound', 'texts': [' Turn up the bass. ']},
            {'word': 'read', 'phones': 'R EH1 D', 'texts': ['She read it yesterday.']},
            {'word': 'cat', 'phones': 'K AE1 T', 'meaning': 'the animal', 'texts': ['The cat sat.']},
            {'word': 'lead', 'phones': 'L AH1 D', 'meaning': 'neither reading', 'texts': ['It is lead.', 'Lead on.']}
        ])
        status, stdout, _ = self.run_command('add', written)
        self.assertEqual(status, 0)
        self.assertEqual(stdout.split('\n'), [
            'bass B AE1 S: 1 added to 1 - the fish',
            'bass B EY1 S: 1 added to 0 - the low sound',
            'read R EH1 D: 1 added to 0 - ',
            '3 sentences of 3 readings; dropped: 2 a meaning that isn\'t the reading\'s, 1 a regression or exam sentence\'s window, '
            '2 a window the sentences have already, 3 not a candidate heteronym\'s reading, 1 the word isn\'t in it exactly once',
            ''
        ])
        with open(self.sentences, encoding='utf-8') as file:
            self.assertEqual(json.load(file), written_file())

        # Written - the file's reading's meaning kept, the new readings after it
        status, stdout, _ = self.run_command('add', written, '--write')
        self.assertEqual(status, 0)
        self.assertTrue(stdout.endswith(f'written: {self.sentences}\n'))
        with open(self.sentences, encoding='utf-8') as file:
            text = file.read()
        self.assertTrue(text.endswith('\n'))
        self.assertEqual(json.loads(text), {'description': 'The written sentences', 'readings': [
            {'word': 'bass', 'phones': 'B AE1 S', 'meaning': 'the fish',
             'texts': ['The bass swam under the dock.', 'Sea bass tastes best grilled.']},
            {'word': 'bass', 'phones': 'B EY1 S', 'meaning': 'the low sound', 'texts': ['Turn up the bass.']},
            {'word': 'read', 'phones': 'R EH1 D', 'meaning': '', 'texts': ['She read it yesterday.']}
        ]})

        # Again - every sentence is the file's; none dropped of none
        status, stdout, _ = self.run_command('add', written)
        self.assertIn('0 sentences of 3 readings; dropped: 2 a meaning that isn\'t the reading\'s, 1 a regression or exam sentence\'s '
                      'window, 5 a window the sentences have already, 3 not a candidate heteronym\'s reading, 1 the word isn\'t in it '
                      'exactly once\n', stdout)
        status, stdout, _ = self.run_command('add', self.write_json('none.json', []))
        self.assertEqual((status, stdout), (0, '0 sentences of 0 readings; dropped: none\n'))

    def test_main_module(self):
        code, stdout, _ = run_module('picovox_train.contextwrite', ['--help'])
        self.assertEqual(code, 0)
        self.assertIn('The written sentences', stdout)

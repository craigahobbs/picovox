# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import json
import os
import shutil
import tempfile
import types
import unittest
import unittest.mock

from picovox_train import context, contextcheck, contextlabels, g2p

from . import helpers
from .data_fixtures import fake_modules
from .helpers import captured, run_module
from .test_context import CONTEXT_TINY, fake_pool, tiny_labels
from .test_contextlabels import FakeNlp, tiny_words


# The tiny regression set - scored sentences of three kinds, a word that isn't ambiguous, and a kind not scored
REGRESSION = [
    {'word': 'read', 'text': 'I will read it.', 'kind': 'context', 'accept': ['R IY1 D'], 'reject': ['R EH1 D']},
    {'word': 'lives', 'text': 'Their lives were long.', 'kind': 'default', 'accept': ['L AY1 V Z'], 'reject': ['L IH1 V Z']},
    {'word': 'bass', 'text': 'The bass swam.', 'kind': 'context', 'accept': ['B AE1 S'], 'reject': ['B EY1 S']},
    {'word': 'read', 'text': 'I read what I read.', 'occurrence': 2, 'kind': 'probe', 'accept': ['R EH1 D'], 'reject': ['R IY1 D']},
    {'word': 'read', 'text': 'Read it.', 'kind': 'missing', 'accept': ['R IY1 D'], 'reject': ['R EH1 D']}
]


# The candidate words of the list's tests - the tiny words and "use"
def list_words():
    return {**tiny_words(), 'use': {'readings': [['Y UW1 Z'], ['Y UW1 S']], 'family': 'own', 'curated': True, 'tags': {}}}


# A fake spaCy module of the fake tagger (test_contextlabels.FakeNlp)
def fake_spacy():
    spacy = types.ModuleType('spacy')
    spacy.load = lambda name, disable: FakeNlp()
    return spacy


# A seed check's result (check_result's form, with its teachers and unscored sentences) - sentences [(kind, text,
# wrong)], kinds {kind: (mean, sd, total)}
def check(seeds, sentences, kinds, heldout=0.02, regression=0.04):
    return {'seeds': seeds, 'teachers': [101], 'unscored': [],
            'sentences': [{'kind': kind, 'word': 'read', 'text': text, 'occurrence': 1, 'wrong': wrong, 'wrongSeeds': []}
                          for kind, text, wrong in sentences],
            'kinds': {kind: {'mean': mean, 'sd': sd, 'total': total, 'min': 0, 'max': total, 'right': []}
                      for kind, (mean, sd, total) in kinds.items()},
            'disagreement': {'heldout': heldout, 'regression': regression}}


class TestContextCheck(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.directory)

    def path(self, *parts):
        return os.path.join(self.directory, *parts)

    def write_json(self, name, value):
        with open(self.path(name), 'w', encoding='utf-8') as file:
            json.dump(value, file)
        return self.path(name)

    def write_lines(self, name, records):
        with open(self.path(name), 'w', encoding='utf-8') as file:
            file.write(''.join(json.dumps(record) + '\n' for record in records))

    def test_regression_sentences(self):
        # The kinds' sentences whose word is ambiguous - each one's window (its occurrence's) and accepted slots
        exam = [{'word': 'read', 'text': 'We read it then.', 'kind': 'exam', 'accept': ['R EH1 D'], 'reject': ['R IY1 D'],
                 'decides': 'grammar', 'clue': 'near', 'firm': True}]
        with helpers.json_files(contextlabels, {contextlabels.TEST_PATH: REGRESSION, contextlabels.EXAM_PATH: exam}):
            sentences, unscored = contextcheck.regression_sentences(tiny_labels(), contextcheck.KINDS)
        self.assertEqual(unscored, ['The bass swam.'])
        # (the exam's sentences have their slices)
        self.assertEqual([(sentence['kind'], sentence['accepted'], sentence['clue'], sentence['decides']) for sentence in sentences[3:]],
                         [('exam', [1], 'near', 'grammar')])
        self.assertNotIn('clue', sentences[0])
        sentences = sentences[:3]
        self.assertEqual([(sentence['kind'], sentence['text'], sentence['occurrence'], sentence['accepted']) for sentence in sentences],
                         [('context', 'I will read it.', 1, [0]), ('default', 'Their lives were long.', 1, [1]),
                          ('probe', 'I read what I read.', 2, [1])])
        self.assertEqual(sentences[2]['window'], ['read', 'what', 'i', 'read', '.', '', ''])

    def test_check_result(self):
        sentences = [{'kind': 'context', 'word': 'read', 'text': 'a', 'occurrence': 1, 'accepted': [0]},
                     {'kind': 'context', 'word': 'read', 'text': 'b', 'occurrence': 1, 'accepted': [1]},
                     {'kind': 'probe', 'word': 'read', 'text': 'c', 'occurrence': 1, 'accepted': []}]
        networks = [{'seed': 1, 'regression': [0, 1, 0], 'heldout': [0, 0, 1, 1], 'heldoutLine': 'one', 'gate': 'gate one'},
                    {'seed': 2, 'regression': [0, 0, 0], 'heldout': [0, 0, 1, 0], 'heldoutLine': 'two', 'gate': 'gate two'},
                    {'seed': 3, 'regression': [1, 0, 0], 'heldout': [0, 0, 1, 1], 'heldoutLine': 'three', 'gate': 'gate three'}]
        result = contextcheck.check_result(sentences, networks, ['context', 'probe', 'default'])
        self.assertEqual(result['seeds'], [1, 2, 3])
        self.assertEqual(result['kinds']['context'], {'total': 2, 'right': [2, 1, 0], 'mean': 1.0, 'sd': result['kinds']['context']['sd'],
                                                      'min': 0, 'max': 2})
        self.assertAlmostEqual(result['kinds']['context']['sd'], (2 / 3) ** 0.5)
        self.assertEqual(result['kinds']['probe']['right'], [0, 0, 0])
        self.assertEqual(result['kinds']['default'], {'total': 0, 'right': [0, 0, 0], 'mean': 0.0, 'sd': 0.0, 'min': 0, 'max': 0})
        self.assertEqual([(sentence['text'], sentence['wrongSeeds'], sentence['wrong']) for sentence in result['sentences']],
                         [('a', [3], 1), ('b', [2, 3], 2), ('c', [1, 2, 3], 3)])
        # (the pairs' mean share of differing choices)
        self.assertAlmostEqual(result['disagreement']['heldout'], (0.25 + 0.0 + 0.25) / 3)
        self.assertAlmostEqual(result['disagreement']['regression'], (1 / 3 + 2 / 3 + 1 / 3) / 3)
        self.assertEqual(result['heldout'][1], {'seed': 2, 'line': 'two', 'gate': 'gate two'})

        # One network - no pairs; no choices - none differ
        self.assertIsNone(contextcheck.pairwise_disagreement([[0, 1]]))
        self.assertEqual(contextcheck.pairwise_disagreement([[], []]), 0.0)

        # The report - every sentence wrong in a seed, the sentences not scored
        lines = contextcheck.describe_check({**result, 'teachers': [101, 102], 'unscored': ['The bass swam.']})
        self.assertEqual(lines[:2], ['3 networks (seeds 1, 2, 3), 2 teachers (101, 102)',
                                     'context 1.00/2 (sd 0.82, 0-2); probe 0.00/1 (sd 0.00, 0-0); default 0.00/0 (sd 0.00, 0-0)'])
        self.assertEqual(lines[2], 'disagreement (pairs of networks): held-out examples 16.67%, regression sentences 44.44%')
        self.assertEqual(lines[3], 'seed 1: one')
        self.assertEqual(lines[6:], ['sentences wrong in a seed or more: 3', '   3/3 probe: read: c', '   2/3 context: read: b',
                                     '   1/3 context: read: a', 'not scored (the word isn\'t ambiguous in the labels): The bass swam.'])
        self.assertEqual(contextcheck.percent(None), '-')

        # The exam - its slices are kinds of their own, and its sentences are counted, not listed
        exam = [{'kind': 'exam', 'word': 'read', 'text': 'd', 'occurrence': 1, 'accepted': [0], 'clue': 'near', 'decides': 'grammar'},
                {'kind': 'exam', 'word': 'read', 'text': 'e', 'occurrence': 1, 'accepted': [1], 'clue': 'far', 'decides': 'grammar'},
                {'kind': 'exam', 'word': 'read', 'text': 'f', 'occurrence': 1, 'accepted': [0]}]
        result = contextcheck.check_result(exam, networks, ['exam', 'probe'])
        self.assertEqual({kind: summary['right'] for kind, summary in result['kinds'].items()},
                         {'exam': [3, 2, 1], 'exam far': [1, 0, 0], 'exam near': [1, 1, 0], 'exam grammar': [2, 1, 0], 'probe': [0, 0, 0]})
        lines = contextcheck.describe_check({**result, 'teachers': [101], 'unscored': []})
        self.assertEqual(lines[6:], ['exam sentences wrong in every seed: 0, in some: 2', 'sentences wrong in a seed or more: 0'])
        result = contextcheck.check_result(exam[:1], networks[:1], ['exam'])
        self.assertEqual(contextcheck.describe_check({**result, 'teachers': [101], 'unscored': []})[4:],
                         ['sentences wrong in a seed or more: 0'])

    def test_seeds(self):
        labels = self.write_json('labels.json', tiny_labels())
        log_path = self.path('check.log')

        # Run the seed check - its log (None if nothing trained)
        def seeds(work, *arguments):
            with helpers.json_files(contextlabels, {contextlabels.TEST_PATH: REGRESSION, contextlabels.EXAM_PATH: []}), \
                 captured() as (stdout, _):
                self.assertEqual(contextcheck.main(['seeds', '--labels', labels, '--work', self.path(work), '--out',
                                                    self.path(f'{work}.json'),
                                                    '--seeds', '2', '--teachers', '2', '--settings', json.dumps(CONTEXT_TINY),
                                                    '--log', log_path, *arguments]), 0)
            log = None
            if os.path.exists(log_path):
                with open(log_path, encoding='utf-8') as file:
                    log = file.read()
                os.remove(log_path)
            with open(self.path(f'{work}.json'), encoding='utf-8') as file:
                return json.load(file), stdout.getvalue(), log

        # Two teachers (the recipe's network seed's), then two networks of seeds 1 and 2, each toward both
        result, output, log = seeds('work')
        self.assertIn(' teacher 101: train-context: ', log)
        self.assertIn(' teacher 102: train-context: ', log)
        self.assertIn(' network 1: train-context: 23 examples (3 words), ', log)
        self.assertIn(' network 2: train-context: step 5/5 (quantized)', log)
        self.assertEqual(result['seeds'], [1, 2])
        self.assertEqual(result['teachers'], [101, 102])
        self.assertEqual(result['unscored'], ['The bass swam.'])
        self.assertEqual(result['settings'], {**context.CONTEXT_SETTINGS, **CONTEXT_TINY})
        self.assertEqual({kind: summary['total'] for kind, summary in result['kinds'].items()},
                         {'default': 1, 'context': 1, 'probe': 1, 'exam': 0})
        self.assertEqual([sentence['text'] for sentence in result['sentences']],
                         ['I will read it.', 'Their lives were long.', 'I read what I read.'])
        self.assertTrue(output.startswith('2 networks (seeds 1, 2), 2 teachers (101, 102)\n'))
        self.assertEqual(sorted(os.listdir(self.path('work'))), ['network-1.json', 'network-2.json', 'teacher-101.pt', 'teacher-102.pt'])
        with open(self.path('work', 'network-1.json'), encoding='utf-8') as file:
            network = json.load(file)
        self.assertEqual(len(network['heldout']), network['heldoutTotal'])
        self.assertEqual(network['heldoutTotal'], sum(1 for example in tiny_labels()['examples'] if example['split'] == 'heldout'))
        self.assertTrue(network['gate'].startswith('held-out aligned '))

        # Resumed - nothing trained again from the same inputs; a network of another seed count trains only its own
        again, _, log = seeds('work')
        self.assertIsNone(log)
        self.assertEqual(again['sentences'], result['sentences'])
        _, _, log = seeds('work', '--seeds', '3')
        self.assertNotIn(' teacher 10', log)
        self.assertNotIn('network 1:', log)
        self.assertIn(' network 3: train-context: ', log)

        # Other settings train the teachers again; and the kinds chosen
        with helpers.json_files(contextlabels, {contextlabels.TEST_PATH: REGRESSION, contextlabels.EXAM_PATH: []}), captured():
            contextcheck.main(['seeds', '--labels', labels, '--work', self.path('work'), '--out', self.path('other.json'), '--seeds', '1',
                               '--teachers', '1', '--settings', json.dumps(dict(CONTEXT_TINY, lr=0.01)), '--kinds', 'probe',
                               '--log', log_path])
        with open(log_path, encoding='utf-8') as file:
            self.assertIn(' teacher 101: train-context: ', file.read())
        os.remove(log_path)
        self.assertEqual(list(contextcheck.read_json(self.path('other.json'))['kinds']), ['probe'])

        # In worker processes (-j) - the same results
        pools = []
        with unittest.mock.patch.object(context.multiprocessing, 'Pool', fake_pool(pools)):
            pooled, _, _ = seeds('pooled', '-j', '2')
        self.assertEqual([pool.processes for pool in pools], [2, 2])
        self.assertEqual(pooled['sentences'], result['sentences'])
        self.assertEqual(pooled['disagreement'], result['disagreement'])

    def test_compare(self):
        kinds = {'context': (59.5, 0.75, 61), 'probe': (33.5, 1.0, 38)}
        before = check([1, 2, 3, 4, 5, 6], [('context', 'Always read the label.', 6), ('context', 'He read it.', 1),
                                            ('probe', 'She read it.', 0)], kinds)
        before_path = self.write_json('before.json', before)

        # Compare a check after - the status and the output
        def compare(after, *targets):
            path = self.write_json('after.json', after)
            with captured() as (stdout, _):
                status = contextcheck.main(['compare', before_path, path, *[part for target in targets for part in ('--target', target)]])
            return status, stdout.getvalue()

        # Accepted - the target right in five of six, the others' changes within two seeds, the means within the spread
        after = check([1, 2, 3, 4, 5, 6], [('context', 'Always read the label.', 1), ('context', 'He read it.', 3),
                                           ('probe', 'She read it.', 0)], {'context': (60.0, 0.5, 61), 'probe': (32.6, 0.5, 38)},
                      regression=None)
        status, output = compare(after, 'Always read the label.')
        self.assertEqual(status, 0)
        self.assertEqual(output.split('\n'), [
            'target right in 5 of 6 seeds (before 0): Always read the label.',
            'wrong in 3 seeds (before 1): context: He read it.',
            'context mean 60.00/61 (before 59.50/61, spread 0.75)',
            'probe mean 32.60/38 (before 33.50/38, spread 1.00)',
            'disagreement, heldout: 2.00% (before 2.00%)',
            'disagreement, regression: - (before 4.00%)',
            'accept', ''])

        # Rejected - the target right in four of six, a target not scored, another sentence wrong in three more seeds, and a
        # mean lower by more than the spread (a kind not in the check before only noted)
        after = check([1, 2, 3, 4, 5, 6], [('context', 'Always read the label.', 2), ('context', 'He read it.', 4),
                                           ('probe', 'New read.', 1)], {'context': (58.0, 0.5, 61), 'default': (55, 0, 55)})
        status, output = compare(after, 'Always read the label.', 'Missing.')
        self.assertEqual(status, 1)
        self.assertIn('REJECT: target right in 4 of 6 seeds (before 0): Always read the label. - 5 needed\n', output)
        self.assertIn('REJECT: the target isn\'t a scored sentence: Missing.\n', output)
        self.assertIn('REJECT: wrong in 4 seeds (before 1): context: He read it.\n', output)
        self.assertIn('REJECT: context mean 58.00/61 (before 59.50/61, spread 0.75) - lower by more than the spread\n', output)
        self.assertIn('wrong in 1 seeds (before 0): probe: New read.\n', output)
        self.assertIn('default: not in the check before\n', output)
        self.assertTrue(output.endswith('\nreject\n'))

        # Checks of other seeds aren't compared; no targets
        status, output = compare(check([1, 2], [], {}))
        self.assertEqual(status, 1)
        self.assertIn('REJECT: the checks\' seeds differ ([1, 2, 3, 4, 5, 6] and [1, 2])', output)
        accepted, reasons, _ = contextcheck.compare_checks(before, before, [])
        self.assertEqual((accepted, reasons), (True, []))

        # The exam's sentences aren't compared, one by one - its mean is
        exam_before = check([1, 2], [('exam', 'We read it.', 0)], {'exam': (900.0, 4.0, 1279)})
        self.write_json('before.json', exam_before)
        status, output = compare(check([1, 2], [('exam', 'We read it.', 2)], {'exam': (897.0, 3.0, 1279)}))
        self.assertEqual(status, 0)
        self.assertNotIn('We read it.', output)
        self.assertIn('exam mean 897.00/1279 (before 900.00/1279, spread 4.00)\n', output)

    def write_aligned(self, records):
        aligned, tags = [], []
        for number, (text, tokens) in enumerate(records):
            aligned.append({'id': f'c{number}', 'book': 'pg1', 'voice': 'male', 'text': text,
                            'tokens': [{'position': 0, 'offset': offset, 'word': word, 'reading': reading}
                                       for offset, word, reading, _ in tokens]})
            tags.append({'id': f'c{number}', 'tags': {str(offset): tag for offset, _, _, tag in tokens if tag}})
        self.write_lines('aligned.jsonl', aligned)
        self.write_lines('aligned-tags.jsonl', tags)

    def test_trust(self):
        spec = {'seeds': [
            {'word': 'read', 'phones': 'R EH1 D', 'texts': ['I read it yesterday.', 'They read it yesterday.']},
            {'word': 'read', 'phones': 'R IY1 D', 'texts': ['I read it every day.']},
            {'word': 'lives', 'phones': 'L AY1 V Z', 'texts': ['Their lives were long.']}
        ]}
        # The measured tokens - read: past after "i" (the mapping agrees), after "will" (the mapping disagrees), present after
        # "they" (unmapped - the audio fixes it), split after "you"; a token untagged; few after "had"; and a word not shown
        self.write_aligned([('I read it.', [(2, 'read', 1, 'VBD')])] * 5 + [('We will read it.', [(8, 'read', 1, 'VB')])] * 5 +
                           [('They read it.', [(5, 'read', 0, 'VB')])] * 5 + [('You read it.', [(4, 'read', 0, 'VB')])] * 3 +
                           [('You read it.', [(4, 'read', 1, 'VB')])] * 2 + [('Had read.', [(4, 'read', 1, None)])] +
                           [('They had read it.', [(9, 'read', 1, 'VBD')])] * 2 + [('The lead pipe.', [(4, 'lead', 1, 'NN')])])
        with fake_modules(spacy=fake_spacy()), unittest.mock.patch.object(contextcheck, 'load_spec', lambda: spec), \
                unittest.mock.patch.object(contextcheck, 'candidate_words', lambda spec: tiny_words()), captured() as (stdout, _):
            self.assertEqual(contextcheck.main(['trust', '--dir', self.directory, '--words', 'bass', '--out', self.path('trust.json')]), 0)
        table = contextcheck.read_json(self.path('trust.json'))
        self.assertEqual(sorted(table), ['bass', 'lives', 'read'])
        read = table['read']
        self.assertEqual(read['readings'], ['R IY1 D', 'R EH1 D'])
        self.assertEqual({key: read['seeds'][key] for key in ('right', 'wrong', 'unmapped', 'total', 'unmappedTags')},
                         {'right': 1, 'wrong': 1, 'unmapped': 1, 'total': 3, 'unmappedTags': {'VB': 1}})
        self.assertEqual(read['seeds']['wrongSentences'], [{'text': 'I read it every day.', 'reading': 'R IY1 D', 'mapped': 'R EH1 D',
                                                            'tag': 'VBD', 'previous': 'i'}])
        self.assertTrue(read['flagged'])
        self.assertFalse(table['lives']['flagged'])
        self.assertEqual(table['bass']['seeds']['total'], 0)
        self.assertFalse(table['bass']['flagged'])
        audio = read['audio']
        self.assertEqual((audio['tokens'], audio['mappedTokens'], audio['agree']), (23, 12, 7))
        contexts = {(item['tag'], item['previous']): item for item in audio['contexts']}
        self.assertEqual(contexts[('VBD', 'i')]['readings'], {'R EH1 D': 5})
        self.assertEqual((contexts[('VBD', 'i')]['fixed'], contexts[('VBD', 'i')]['disagrees']), (True, False))
        self.assertEqual(contexts[('VB', 'will')]['mapped'], 'R IY1 D')
        self.assertTrue(contexts[('VB', 'will')]['disagrees'])
        self.assertEqual((contexts[('VB', 'they')]['mapped'], contexts[('VB', 'they')]['fixed']), (None, True))
        self.assertFalse(contexts[('VB', 'you')]['fixed'])
        self.assertEqual(contexts[(None, 'had')]['mappedTokens'], 0)
        self.assertEqual(contexts[('VBD', 'i')]['examples'], ['R EH1 D: I [read] it.'] * 3)

        # The report - the flagged word's wrong sentences and audio contexts of 5 tokens or more, the extra word's
        output = stdout.getvalue().split('\n')
        self.assertEqual(output[0], 'trust: 2 words with seed sentences (4 sentences); the tag mapping wrong on 10% or more of its hand '
                                    'labels: read (1/3)')
        self.assertEqual(output[2], 'read               3     1     1        1   33.3% * 7/12 (58%) of 23 tokens')
        self.assertEqual(output[3], 'bass               0     0     0        0       -   0/0 of 0 tokens')
        self.assertIn('   VBD after \'i\' -> R EH1 D (the seed R IY1 D): I read it every day.', output)
        self.assertIn('   VB    \'will\'         R EH1 D 5; mapped R IY1 D - the audio fixes R EH1 D, the mapping DISAGREES', output)
        self.assertIn('   VB    \'they\'         R IY1 D 5; mapped None - the audio fixes R IY1 D, unmapped', output)
        self.assertIn('   VB    \'you\'          R IY1 D 3, R EH1 D 2; mapped None', output)
        self.assertIn('   VBD   \'i\'            R EH1 D 5; mapped R EH1 D', output)
        self.assertNotIn('had', '\n'.join(output))
        self.assertIn('bass - the audio by tag and previous item (5 tokens or more):', output)
        self.assertNotIn('lives - the audio', '\n'.join(output))

        # No JSON without --out; the least tokens shown
        with fake_modules(spacy=fake_spacy()), unittest.mock.patch.object(contextcheck, 'load_spec', lambda: spec), \
                unittest.mock.patch.object(contextcheck, 'candidate_words', lambda spec: tiny_words()), captured() as (stdout, _):
            self.assertEqual(contextcheck.main(['trust', '--dir', self.directory, '--least', '2']), 0)
        self.assertIn('   VBD   \'had\'          R EH1 D 2; mapped R EH1 D\n', stdout.getvalue())

    def test_snippet(self):
        self.assertEqual(contextcheck.snippet('I read it.', 2, 'read'), 'I [read] it.')
        text = 'x' * 100 + ' read ' + 'y' * 100
        self.assertEqual(contextcheck.snippet(text, 101, 'read'), '...' + 'x' * 59 + ' [read] ' + 'y' * 59 + '...')

    def test_listener_frequencies(self):
        books = {'books': {'one': {'tokens': 1000, 'weight': 2, 'counts': {'read': 9}},
                           'two': {'tokens': 500, 'counts': {'read': 1, 'a': 2}}},
                 'eval': {'three': {'tokens': 500, 'counts': {'read': 1}}}}
        with helpers.json_files(contextcheck, {g2p.BOOKS_PATH: books}):
            self.assertEqual(contextcheck.listener_frequencies(), ({'read': 20, 'a': 2}, 3000))
        del books['eval']
        with helpers.json_files(contextcheck, {g2p.BOOKS_PATH: books}):
            self.assertEqual(contextcheck.listener_frequencies(), ({'read': 19, 'a': 2}, 2500))

    # The list's books (books.jsonl) and measured readings - read after "may" (the audio's), after "had" (the tag
    # mapping's), after "you" (too little audio), and after "then" (none); "lives", an example's window, a held-out book
    def write_list_data(self):
        def record(book, text, tags):
            return {'book': book, 'text': text, 'tags': tags}
        self.write_lines('books.jsonl', [
            record('pg5', 'We may read more.', {'7': 'VB'}), record('pg5', 'We may read more.', {'7': 'VB'}),
            record('pg5', 'They had read more.', {'9': 'VBD'}), record('pg6', 'You read more.', {}),
            record('pg6', 'Then read more of the record.', {'5': 'VB', '23': 'NN'}), record('pg6', 'Their lives were long.', {'6': 'NNS'}),
            record('pg6', 'Our lives went on.', {'4': 'NNS'}),
            record('pg6', 'I will read it.', {'7': 'VB'}), record('pg1342', 'We may read less.', {'7': 'VB'})
        ])
        self.write_aligned([('We may read more.', [(7, 'read', 0, 'VB')])] * 5 + [('You read more.', [(4, 'read', 1, 'VB')])] +
                           [('The record.', [(4, 'record', 0, 'NN')])])
        self.write_json('labels.json', tiny_labels())

    def test_book_windows(self):
        self.write_list_data()
        with helpers.json_files(contextlabels, {contextlabels.TEST_PATH: REGRESSION, contextlabels.EXAM_PATH: []}):
            windows, tokens = contextcheck.book_windows(self.directory, tiny_labels(), list_words())
            limited, _ = contextcheck.book_windows(self.directory, tiny_labels(), list_words(), 1)
        self.assertEqual(tokens, {'read': 6, 'lives': 2})
        may = windows[('', 'we', 'may', 'read', 'more', '.', '')]
        self.assertEqual(may, {'word': 'read', 'count': 2, 'tags': {'VB': 2}, 'mapped': {None: 2}, 'snippet': 'We may [read] more.'})
        self.assertEqual(windows[('', 'they', 'had', 'read', 'more', '.', '')]['mapped'], {1: 1})
        self.assertEqual(windows[('', '', 'you', 'read', 'more', '.', '')]['tags'], {'None': 1})
        self.assertEqual(len(windows), 5)
        self.assertEqual(list(limited), [('', 'we', 'may', 'read', 'more', '.', '')])
        self.assertEqual(contextcheck.window_pattern(['a', 'b', 'c', 'd', 'e']), ('b', 'd'))

    def test_list(self):
        self.write_list_data()
        settings = json.dumps(CONTEXT_TINY)

        # The teachers' choices - the first reads every window's word as slot 0, the second "read" as slot 1
        calls = []

        def predict(model, windows):
            calls.append(model)
            # (after "you", a slot past the word's readings)
            return [(2 if window[2] == 'you' else 1) if len(calls) % 2 == 0 and window[3] == 'read' else 0 for window in windows]
        books = {'books': {'one': {'tokens': 1000000, 'counts': {'read': 99, 'lives': 9}}}}
        with helpers.json_files(contextlabels, {contextlabels.TEST_PATH: REGRESSION, contextlabels.EXAM_PATH: []}), \
                helpers.json_files(contextcheck, {g2p.BOOKS_PATH: books}), \
                unittest.mock.patch.object(contextcheck, 'candidate_words', lambda spec: list_words()), \
                unittest.mock.patch.object(context, 'context_predict', predict), captured() as (stdout, _):
            self.assertEqual(contextcheck.main(['list', '--dir', self.directory, '--work', self.path('work'), '--out',
                                                self.path('list.json'), '--report', self.path('list.md'), '--teachers', '2', '--settings',
                                                settings, '--top', '4']), 0)
        self.assertEqual(sorted(os.listdir(self.path('work'))), ['teacher-101.pt', 'teacher-102.pt'])
        result = contextcheck.read_json(self.path('list.json'))
        self.assertEqual((result['teachers'], result['words'], result['windows'], result['tokens'], result['contestedWindows']),
                         ([101, 102], 3, 5, 6, 4))
        self.assertEqual(len(result['groups']), 4)
        self.assertEqual(result['byWord'], {'read': {'perMillion': 100.0, 'tokens': 6, 'contested': 2.5, 'score': 2.5 / 6 * 100.0}})
        first = result['groups'][0]
        self.assertEqual((first['word'], first['pattern'], first['windows'], first['tokens'], first['contested']),
                         ('read', 'may _ more', 1, 2, 1.0))
        self.assertAlmostEqual(first['score'], 100.0 * 1.0 / 6)
        self.assertEqual(first['teachers'], {'R IY1 D': 0.5, 'R EH1 D': 0.5})
        self.assertEqual(first['splits'], {'1-1': 1})
        self.assertEqual(first['mapped'], {'none': 2})
        self.assertEqual(first['audio'], {'R IY1 D': 5})
        self.assertEqual(first['suggestion'], {'reading': 'R IY1 D', 'basis': 'the audio (5 of 5 tokens)'})
        self.assertEqual(first['examples'], [{'window': ['', 'we', 'may', 'read', 'more', '.', ''], 'snippet': 'We may [read] more.',
                                              'count': 2, 'teachers': {'R IY1 D': 1, 'R EH1 D': 1}}])
        groups = {group['pattern']: group for group in result['groups']}
        self.assertEqual(groups['had _ more']['suggestion'], {'reading': 'R EH1 D', 'basis': 'the tag mapping (1 of 1 tokens)'})
        self.assertEqual((groups['you _ more']['audio'], groups['you _ more']['suggestion']), ({'R EH1 D': 1}, None))
        self.assertEqual(groups['you _ more']['teachers'], {'R IY1 D': 0.5, 'slot 2 (no reading)': 0.5})
        self.assertEqual(contextcheck.reading_name([['A'], ['B']], None), 'none')
        with open(self.path('list.md'), encoding='utf-8') as file:
            report = file.read()
        self.assertTrue(report.startswith('# The labeling list\n'))
        self.assertIn('4 where the teachers split, in 4 groups', report)
        self.assertIn('### 1. read: `may _ more` - score 16.667\n', report)
        self.assertIn('- suggested: R IY1 D (the audio (5 of 5 tokens))\n', report)
        self.assertIn('- audio (the pattern\'s measured tokens): R EH1 D 1\n', report)
        self.assertIn('- suggested: none - meaning decides, or no evidence\n', report)
        self.assertIn('- audio (the pattern\'s measured tokens): none\n', report)
        self.assertIn('  - We may [read] more. (2x; teachers R IY1 D 1, R EH1 D 1)\n', report)
        self.assertIn('| read | 100.0 | 6 | 2.5 | 41.667 |\n', report)
        self.assertNotIn('### 5.', report)
        self.assertIn('list: 4 groups the teachers split on (4 of 5 windows); the top: read: may _ more 16.667', stdout.getvalue())

    def test_main_module(self):
        code, stdout, _ = run_module('picovox_train.contextcheck', ['--help'])
        self.assertEqual(code, 0)
        self.assertIn('The context labels\' checks', stdout)

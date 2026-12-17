# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import json
import os
import tempfile
import unittest
import unittest.mock

import numpy
import torch

from picovox_train import corpora, g2p, g2pmodel

from . import helpers
from .helpers import captured


# The tiny dictionary (corpora.read_dictionary's form) - a few dozen words, some with variants (one repeated), and words
# the G2P can't look up
DICTIONARY = {
    'cat': [['K', 'AE1', 'T']],
    'cats': [['K', 'AE1', 'T', 'S']],
    'dog': [['D', 'AO1', 'G']],
    'dogs': [['D', 'AO1', 'G', 'Z']],
    'read': [['R', 'IY1', 'D'], ['R', 'EH1', 'D'], ['R', 'IY1', 'D']],
    'lead': [['L', 'IY1', 'D'], ['L', 'EH1', 'D']],
    'the': [['DH', 'AH0']],
    'a': [['AH0']],
    'an': [['AE1', 'N']],
    'and': [['AH0', 'N', 'D']],
    'sat': [['S', 'AE1', 'T']],
    'mat': [['M', 'AE1', 'T']],
    'hat': [['HH', 'AE1', 'T']],
    'bat': [['B', 'AE1', 'T']],
    'rat': [['R', 'AE1', 'T']],
    'log': [['L', 'AO1', 'G']],
    'fog': [['F', 'AO1', 'G']],
    'bog': [['B', 'AO1', 'G']],
    'hog': [['HH', 'AO1', 'G']],
    'jog': [['JH', 'AA1', 'G']],
    'cog': [['K', 'AA1', 'G']],
    'tin': [['T', 'IH1', 'N']],
    'pin': [['P', 'IH1', 'N']],
    'win': [['W', 'IH1', 'N']],
    'bin': [['B', 'IH1', 'N']],
    'fin': [['F', 'IH1', 'N']],
    'sin': [['S', 'IH1', 'N']],
    'kin': [['K', 'IH1', 'N']],
    "'tis": [['T', 'IH1', 'Z']],
    "o'clock": [['AH0', 'K', 'L', 'AA1', 'K']],
    'x-ray': [['EH1', 'K', 'S', 'R', 'EY2']],
    'Upper': [['AH1', 'P', 'ER0']]
}

# The words file - unknown words' labels, the derived words' stems, and the book counts
WORDS = {
    'labels': {'catz': 'K AE1 T S', 'readin': 'R IY1 D IH0 N', 'leads': 'L IY1 D Z', 'lead\'d': 'L IY1 D', 'doggo': 'D AO1 G OW0',
               'cattish': 'K AE2 T IH0 SH', 'unknownwords': 'Y UW1 Z'},
    'stems': {'catz': ['cat', 'spelling'], 'readin': ['read', 'derived'], 'leads': ['lead', 'derived'],
              'lead\'d': ['lead', 'spelling'], 'doggo': ['dog', 'derived'], 'cattish': ['cat', 'derived'],
              'unknownwords': ['unknownword', 'derived']},
    'evalCounts': {'the': 100, 'cat': 20, 'read': 10, 'dog': 5, 'sat': 3},
    'weightCounts': {'a': 50, 'and': 40, 'lead': 4, 'mat': 2}
}

# The settings - a tiny model, two short stages (the second relabeled, with the boosts)
CONFIG = {
    'model': {'embed': 4, 'hidden': 4}, 'batch': 8, 'alpha': 0.5, 'uniform': 0.5, 'unknown': 0.3, 'threads': 1,
    'stages': [
        {'name': 'base', 'steps': 3, 'lr': 0.003, 'warmup': 1, 'seed': 1},
        {'name': 'focus', 'steps': 2, 'lr': 0.001, 'warmup': 1, 'seed': 2, 'topBoost': {'share': 0.3, 'count': 3},
         'relabel': 'RELABEL', 'focusBoost': {'share': 0.1}}
    ],
}


class TestG2p(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        directory = self.directory.name
        self.dictionary = {word: list(variants) for word, variants in DICTIONARY.items()}

        # The data and the settings, as objects (empty fixes and books by default)
        self.relabel_path = os.path.join(directory, 'g2p-relabel.json')
        self.files = {
            g2p.WORDS_PATH: WORDS,
            g2p.FIXES_PATH: {'fixes': {}},
            g2p.BOOKS_PATH: {'labels': {}, 'books': {}},
            self.relabel_path: {'relabel': {'lead': 'L EH1 D', 'cat': 'K AA1 T', 'unknownword': 'Y UW1'}},
            g2p.RECIPE_PATH: {'g2p': json.loads(json.dumps(CONFIG).replace('"RELABEL"', json.dumps(self.relabel_path)))}
        }
        self.patches = [helpers.json_files(g2p, self.files),
                        unittest.mock.patch.object(corpora, 'read_dictionary', lambda: self.dictionary)]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.directory.cleanup()

    def test_log_line(self):
        path = os.path.join(self.directory.name, 'log.txt')
        with captured() as (_, stderr):
            g2p.log_line(path, 'one')
            g2p.log_line(None, 'two')
        self.assertTrue(stderr.getvalue().endswith(' two\n'))
        with open(path, encoding='utf-8') as file:
            self.assertTrue(file.read().endswith(' one\n'))

    def test_load_config(self):
        self.assertEqual(g2p.load_config()['batch'], 8)

    def test_read_pronunciations(self):
        pronunciations = g2p.read_pronunciations()
        self.assertEqual(pronunciations['read'], [['R', 'IY1', 'D'], ['R', 'EH1', 'D']])
        self.assertIn('o\'clock', pronunciations)
        self.assertNotIn('\'tis', pronunciations)
        self.assertNotIn('x-ray', pronunciations)
        self.assertNotIn('Upper', pronunciations)

    def test_split_words(self):
        words = [f'word{index}' for index in range(200)]
        split = g2p.split_words(words)
        self.assertEqual(len(split['test']), 10)
        self.assertEqual(len(split['validation']), 6)
        self.assertEqual(split, g2p.split_words(list(reversed(words))))

    def test_load_data(self):
        data = g2p.load_data()
        self.assertEqual(data['first']['read'], ['R', 'IY1', 'D'])
        self.assertEqual(data['relabeled'], set())
        self.assertEqual(data['labels']['leads'], ['L', 'IY1', 'D', 'Z'])
        self.assertTrue(data['monitor'])
        self.assertFalse(set(data['monitor']) & set(WORDS['evalCounts']))

        # Relabeled targets - and the rule-labeled words derived from them follow
        data = g2p.load_data(self.relabel_path)
        self.assertEqual(data['relabeled'], {'lead', 'cat'})
        self.assertEqual(data['first']['lead'], ['L', 'EH1', 'D'])
        self.assertEqual(data['labels']['leads'], ['L', 'EH1', 'D', 'Z'])
        self.assertEqual(data['labels']['lead\'d'], ['L', 'EH1', 'D'])
        self.assertEqual(data['labels']['catz'], ['K', 'AA1', 'T', 'S'])
        self.assertEqual(data['labels']['cattish'], ['K', 'AE2', 'T', 'IH0', 'SH'])
        self.assertEqual(data['labels']['unknownwords'], ['Y', 'UW1', 'Z'])
        self.assertEqual(data['labels']['doggo'], ['D', 'AO1', 'G', 'OW0'])
        self.assertNotIn('unknownword', data['first'])

    def test_load_data_fixes(self):
        self.assertEqual(g2p.FIXES_PATH, os.path.join(g2p.ROOT, 'train', 'data', 'g2p-fixes.json'))
        self.files[g2p.FIXES_PATH] = {'fixes': {'cat': 'K AE1 T S', 'dog': 'D AA1 G', 'read': 'R EH1 D', 'lead': 'L IY1 D Z', 'zzz': 'Z'}}
        data = g2p.load_data()

        # The corrected pronunciation first, the wrong one dropped
        self.assertEqual(data['first']['dog'], ['D', 'AA1', 'G'])
        self.assertEqual(data['all']['dog'], [['D', 'AA1', 'G']])
        self.assertEqual(data['all']['read'], [['R', 'EH1', 'D']])
        self.assertNotIn('zzz', data['first'])

        # The derived words follow - a spelling variant, and a derived form with its -s suffix chosen again
        self.assertEqual(data['labels']['catz'], ['K', 'AE1', 'T', 'S', 'IH0', 'Z'])
        self.assertEqual(data['labels']['doggo'], ['D', 'AA1', 'G', 'OW0'])
        self.assertEqual(data['labels']['leads'], ['L', 'IY1', 'D', 'Z', 'IH0', 'Z'])
        self.assertEqual(data['labels']['readin'], ['R', 'EH1', 'D', 'IH0', 'N'])

        # The relabeled targets after the fixes
        data = g2p.load_data(self.relabel_path)
        self.assertEqual(data['first']['lead'], ['L', 'EH1', 'D'])
        self.assertEqual(data['first']['dog'], ['D', 'AA1', 'G'])

    def test_load_data_books(self):
        self.assertEqual(g2p.BOOKS_PATH, os.path.join(g2p.ROOT, 'train', 'data', 'g2p-books.json'))
        monitored = g2p.load_data()['monitor'][0]
        self.files[g2p.BOOKS_PATH] = {'description': 'books', 'labels': {'cat': 'K AA1 T', 'doggo': 'D AA1 G OW2', 'zork': 'Z AO1 R K'},
                                  'books': {'one': {'counts': {'zork': 7, 'zork\'s': 2, 'cat': 3, 'cat\'s': 1}},
                                            'two': {'counts': {'mat\'s': 1, 'dog\'s': 1, 'nope\'s': 1, monitored: 1}}}}
        self.dictionary['dog\'s'] = [['D', 'AO1', 'G', 'Z']]
        data = g2p.load_data()

        # The labels - a dictionary word's corrected (its derived words follow), and new words, a teacher's label replaced
        self.assertEqual(data['first']['cat'], ['K', 'AA1', 'T'])
        self.assertEqual(data['all']['cat'], [['K', 'AA1', 'T']])
        self.assertEqual(data['labels']['catz'], ['K', 'AA1', 'T', 'S'])
        self.assertEqual(data['first']['zork'], ['Z', 'AO1', 'R', 'K'])
        self.assertEqual(data['first']['doggo'], ['D', 'AA1', 'G', 'OW2'])
        self.assertNotIn('doggo', data['labels'])

        # The possessives the dictionary lacks - the stem's target with its -s suffix (a dictionary possessive kept)
        self.assertEqual(data['first']['zork\'s'], ['Z', 'AO1', 'R', 'K', 'S'])
        self.assertEqual(data['first']['cat\'s'], ['K', 'AA1', 'T', 'S'])
        self.assertEqual(data['first']['mat\'s'], ['M', 'AE1', 'T', 'S'])
        self.assertEqual(data['first']['dog\'s'], ['D', 'AO1', 'G', 'Z'])
        self.assertNotIn('nope\'s', data['first'])

        # The counts join the weights, and the books' words leave the monitoring set
        self.assertEqual(data['weightCounts']['zork'], 7)
        self.assertEqual(data['weightCounts']['mat'], 2)
        self.assertEqual(data['weightCounts']['mat\'s'], 1)
        self.assertNotIn(monitored, data['monitor'])
        self.assertEqual(data['evalSets'], {})
        self.assertEqual(data['heldOut'], {})

        # A book's weight scales its counts; an evaluation text's counts are a measure's - they don't train
        self.files[g2p.BOOKS_PATH] = {'labels': {}, 'books': {'one': {'counts': {'cat': 3, 'mat': 1}, 'weight': 2.5}}}
        monitored = g2p.load_data()['monitor'][0]
        self.files[g2p.BOOKS_PATH]['eval'] = {'held': {'counts': {'dog': 4, monitored: 1}}}
        data = g2p.load_data()
        self.assertEqual(data['weightCounts']['cat'], 7.5)
        self.assertEqual(data['weightCounts']['mat'], 4.5)
        self.assertNotIn('dog', data['weightCounts'])
        self.assertIn(monitored, data['monitor'])
        self.assertEqual(data['evalSets'], {'held': {'dog': 4, monitored: 1}})

        # The held-out words - the words that never train (not a dictionary word's, nor a labeled word's)
        self.files[g2p.BOOKS_PATH]['heldOut'] = {'zork': 'Z AO1 R K', 'blorp': 'B L AO1 R P', 'cat': 'K AE1 T', 'catz': 'K AE1 T S'}
        self.assertEqual(g2p.load_data()['heldOut'], {'blorp': ['B', 'L', 'AO1', 'R', 'P'], 'zork': ['Z', 'AO1', 'R', 'K']})

    def test_book_labels(self):
        self.assertEqual(g2p.book_labels({'cat': 'K AE1 T', 'film': 'F IH1 L M'}),
                         {'cat': ['K', 'AE1', 'T'], 'film': ['F', 'IH1', 'L', 'M']})
        with self.assertRaises(ValueError) as raised:
            g2p.book_labels({'cerium': 'S IH1 ER0 IY0 AH0 M', 'cat': 'K AE1 T', 'baptism': 'B AE1 P T IH2 Z M', 'nations': 'N EY1 SH N Z'})
        self.assertEqual(str(raised.exception), 'g2p-books.json: a conversion artifact in the label of baptism, cerium, nations')

    def test_load_data_books_relabeled(self):
        # A possessive the books added (add_books - no longer a label) follows its stem's relabel
        self.files[g2p.BOOKS_PATH] = {'labels': {}, 'books': {'one': {'counts': {'cat\'s': 1}}}}
        self.files[g2p.WORDS_PATH] = dict(WORDS, labels=dict(WORDS['labels'], **{'cat\'s': 'K AE1 T S'}),
                                          stems=dict(WORDS['stems'], **{'cat\'s': ['cat', 'derived']}))
        self.assertEqual(g2p.load_data()['first']['cat\'s'], ['K', 'AE1', 'T', 'S'])
        self.assertEqual(g2p.load_data(self.relabel_path)['first']['cat\'s'], ['K', 'AA1', 'T', 'S'])

    def test_command_book(self):
        books_path = os.path.join(self.directory.name, 'g2p-books.json')
        with open(books_path, 'w', encoding='utf-8') as file:
            json.dump({'description': 'The books', 'labels': {'zork': 'Z AO1 R K', 'cattish': 'K AE1 T IH0 SH'},
                       'heldOut': {'yon': 'Y AA1 N', 'blorp': 'B L AO1 R P'},
                       'books': {'other': {'title': 'Other', 'url': 'u', 'tokens': 1, 'counts': {'a': 1}}}}, file)
        text_path = os.path.join(self.directory.name, 'book.txt')
        with open(text_path, 'w', encoding='utf-8') as file:
            file.write('The cat’s zork, the Zork’s dog. Señor Blorp sat.')
        with captured() as (_, stderr):
            argv = ['book', text_path, '--name', 'tale', '--title', 'A Tale', '--url', 'https://x', '--books', books_path]
            self.assertEqual(g2p.main(argv), 0)
        self.assertIn('book tale: 9 tokens, 6 of its 8 words kept', stderr.getvalue())
        with open(books_path, encoding='utf-8') as file:
            text = file.read()
        self.assertEqual(text.splitlines()[:10], ['{', ' "description": "The books",', ' "labels": {',
                                                  '  "cattish": "K AE1 T IH0 SH",', '  "zork": "Z AO1 R K"', ' },',
                                                  ' "heldOut": {', '  "blorp": "B L AO1 R P",', '  "yon": "Y AA1 N"', ' },'])
        books = json.loads(text)
        self.assertEqual(books['books']['tale'], {'title': 'A Tale', 'url': 'https://x', 'tokens': 9, 'counts': {
            'cat\'s': 1, 'dog': 1, 'sat': 1, 'the': 2, 'zork': 1, 'zork\'s': 1}})
        self.assertEqual(list(books['books']), ['other', 'tale'])
        self.assertNotIn('eval', books)

        # A book with a weight, and an evaluation text
        with captured():
            self.assertEqual(g2p.main(argv[:3] + ['heavy'] + argv[4:] + ['--weight', '2.5']), 0)
            self.assertEqual(g2p.main(argv[:3] + ['held'] + argv[4:] + ['--eval']), 0)
        with open(books_path, encoding='utf-8') as file:
            text = file.read()
        books = json.loads(text)
        self.assertEqual(books['books']['heavy'], {**books['books']['tale'], 'weight': 2.5})
        self.assertEqual(list(books['books']), ['heavy', 'other', 'tale'])
        self.assertEqual(books['eval'], {'held': books['books']['tale']})
        self.assertEqual(text.splitlines()[-5:], [' },', ' "eval": {', '  "held": ' + json.dumps(books['eval']['held']), ' }', '}'])

    def test_training_items(self):
        data = g2p.load_data(self.relabel_path)
        settings = {'alpha': 0.5, 'uniform': 0.5, 'unknown': 0.0}
        items, probabilities = g2p.training_items(data, settings)
        self.assertEqual(len(items), len(data['first']) - len(data['monitor']))
        self.assertAlmostEqual(probabilities.sum(), 1.0)
        boosted = {**settings, 'unknown': 0.3, 'topBoost': {'share': 0.5, 'count': 2}, 'focusBoost': {'share': 0.2}}
        items_boosted, probabilities_boosted = g2p.training_items(data, boosted)
        self.assertEqual(len(items_boosted), len(items) + len(WORDS['labels']))
        self.assertAlmostEqual(probabilities_boosted.sum(), 1.0)
        index = [word for word, _ in items_boosted].index('the')
        self.assertGreater(probabilities_boosted[index], probabilities[index])

        # The focus boost needs relabeled words
        data['relabeled'] = set()
        _, unfocused = g2p.training_items(data, {**settings, 'focusBoost': {'share': 0.2}})
        self.assertTrue(numpy.array_equal(unfocused, probabilities))

    def test_model(self):
        self.assertEqual(g2p.model_config({'embed': '4', 'hidden': 5}), {'design': 'ar', 'embed': 4, 'hidden': 5, 'decoder': 10})
        self.assertEqual(g2p.model_config({'embed': 4, 'hidden': 5, 'decoder': 7})['decoder'], 7)
        torch.manual_seed(0)
        model = g2p.build_model({'embed': 4, 'hidden': 4})
        letters, targets = g2p.make_batch(['cat', '123', 'dogs'], [['K', 'AE1', 'T'], [], ['D', 'AO1', 'G', 'Z']])
        self.assertEqual(letters[1].tolist()[:1], [g2p.LETTER_IDS['\'']])
        self.assertEqual(targets[0].tolist(), [g2p.PHONE_IDS['K'], g2p.PHONE_IDS['AE1'], g2p.PHONE_IDS['T'], g2p.EOS, 0])
        loss, ends = model.loss(letters, targets)
        self.assertGreater(loss.item(), 0)
        self.assertEqual(tuple(ends.shape), (3, 8))

        # Greedy decoding stops at <eos> or the length limit
        results = model.decode(letters)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(len(phones) <= 3 * 4 + 6 for phones in results))
        with torch.no_grad():
            model.output.bias.fill_(0)
            model.output.bias[g2p.PHONE_IDS['K']] = 100.0
        self.assertEqual([len(phones) for phones in model.decode(letters)], [3 * 3 + 6, 3 * 1 + 6, 3 * 4 + 6])
        with torch.no_grad():
            model.output.bias[g2p.EOS] = 1000.0
        self.assertEqual(model.decode(letters), [[], [], []])
        self.assertEqual(g2p.predict(model, ['cat', 'dog'], batch_size=1), [[], []])
        self.assertEqual(g2p.word_ids('ab-c' + 'd' * 40), [2, 3, 4] + [5] * 29)

    def test_learning_rate(self):
        self.assertAlmostEqual(g2p.learning_rate(0, 100, 1.0, 10), 0.1)
        self.assertAlmostEqual(g2p.learning_rate(10, 100, 1.0, 10), 1.0)
        self.assertAlmostEqual(g2p.learning_rate(100, 100, 1.0, 10), 0.02)
        self.assertAlmostEqual(g2p.learning_rate(500, 100, 1.0, 10), 0.02)

    def test_evaluate(self):
        data = g2p.load_data()
        result = g2p.evaluate(lambda words: [data['all'][word][-1] if word != 'dog' else ['D'] for word in words], data)
        self.assertEqual(result['bookWrongDistinct'], 2)
        self.assertAlmostEqual(result['book'], 15 / 138)
        self.assertAlmostEqual(result['bookAny'], 5 / 138)
        self.assertEqual(result['wrong'], [['read', 10, 'R EH1 D', 'R IY1 D'], ['dog', 5, 'D', 'D AO1 G']])
        self.assertEqual(result['top10kWrong'], 2)
        self.assertEqual(g2p.describe(result), f'book err {100 * 15 / 138:.3f}% (any {100 * 5 / 138:.3f}%, 2 distinct), '
                                               f'top-10K wrong 2, monitor WER {100 * result["monitorWer"]:.2f}%')
        self.assertEqual(result['sets'], {})
        self.assertIsNone(result['heldOutWer'])

        # The held-out words' error - the dictionaries' conventions aside
        self.assertEqual(g2p.loose('AO1 R AH0 R EH2 K ER0 D IH0 K UH1 T S AA2'.split()), 'AA1 R ER0 AH0 K ER0 D AH0 K UH1 T S AA0')
        data['heldOut'] = {'blorp': ['B', 'L', 'AA1', 'R', 'P'], 'zork': ['Z', 'AO1', 'R', 'K'], 'yon': ['Y', 'AA1', 'N']}
        said = {'blorp': ['B', 'L', 'AO1', 'R', 'P'], 'zork': ['Z', 'ER1', 'K'], 'yon': ['Y', 'AO1', 'N']}
        result = g2p.evaluate(lambda words: [said.get(word, data['all'].get(word, [[]])[-1]) for word in words], data)
        self.assertAlmostEqual(result['heldOutWer'], 1 / 3)
        self.assertIn(f', monitor WER {100 * result["monitorWer"]:.2f}%, held-out WER 33.33%', g2p.describe(result))
        del data['heldOut']

        # The evaluation texts' errors - their dictionary words' tokens
        data['evalSets'] = {'held': {'dog': 6, 'cat': 3, 'the': 1, 'zork': 5}, 'other': {'cat': 2}}
        result = g2p.evaluate(lambda words: [data['all'][word][-1] if word != 'dog' else ['D'] for word in words], data)
        self.assertEqual(result['sets'], {'held': {'error': 0.6, 'wrongDistinct': 1, 'wrong': [['dog', 6]]},
                                          'other': {'error': 0.0, 'wrongDistinct': 0, 'wrong': []}})
        self.assertTrue(g2p.describe(result).endswith('%, held err 60.000% (1 distinct), other err 0.000% (0 distinct)'))

    def test_quantize(self):
        codes, values = g2p.bfloat16([1.0, 1.00390625, 1.01171875, -2.5, 0.0])
        self.assertEqual(codes.tolist(), [0x3F80, 0x3F80, 0x3F82, 0xC020, 0])
        self.assertEqual(values.tolist(), [1.0, 1.0, 1.015625, -2.5, 0.0])
        rng = numpy.random.default_rng(0)
        values = rng.normal(size=(3, 10))
        values[2] = 0.0
        integers, codes, dequantized = g2p.quantize_array(values, 6)
        self.assertEqual(integers.shape, (3, 10))
        self.assertEqual(len(codes), 3)
        self.assertTrue(numpy.abs(integers).max() <= 31)
        self.assertTrue((dequantized[2] == 0).all())
        self.assertLess(numpy.abs(dequantized - values).max(), 0.2)

    def test_train_evaluate(self):
        out = os.path.join(self.directory.name, 'g2p')
        with captured():
            self.assertEqual(g2p.main(['train', '--out', out]), 0)
        with open(os.path.join(out, 'done.json'), encoding='utf-8') as file:
            done = json.load(file)
        self.assertEqual(done['checkpoint'], os.path.join(out, 'focus.pt'))
        self.assertEqual(sorted(done['results']), ['base', 'focus'])
        self.assertEqual(set(done['results']['base']),
                         {'book', 'bookAny', 'bookWrongDistinct', 'top10kWrong', 'monitorWer', 'heldOutWer', 'wrong', 'sets'})
        with open(os.path.join(out, 'train.log'), encoding='utf-8') as file:
            log = file.read()
        self.assertIn('base: step 3/3 loss', log)
        self.assertIn(f'2 steps from {os.path.join(out, "base.pt")}', log)

        # Resumed - a stage of the same inputs kept (its checkpoint and digest there), one of other inputs (its relabels,
        # its steps - --steps for each stage) trained again
        def train_log(*arguments):
            with captured():
                self.assertEqual(g2p.main(['train', '--out', out, *arguments]), 0)
            with open(os.path.join(out, 'train.log'), encoding='utf-8') as file:
                return file.read()
        os.remove(os.path.join(out, 'focus.pt'))
        log = train_log()
        self.assertIn(f'base: done before ({os.path.join(out, "base.pt")})', log)
        self.assertEqual(log.count(f'2 steps from {os.path.join(out, "base.pt")}'), 2)
        self.assertIn(f'focus: done before ({os.path.join(out, "focus.pt")})', train_log())
        # (the recipe's description isn't an input)
        self.files[g2p.RECIPE_PATH]['g2p']['description'] = 'The G2P, reworded'
        self.assertEqual(train_log().count(f'focus: done before ({os.path.join(out, "focus.pt")})'), 2)
        self.files[self.relabel_path] = {'relabel': {'lead': 'L EH1 D'}}
        log = train_log()
        self.assertEqual(log.count(f'base: done before ({os.path.join(out, "base.pt")})'), 4)
        self.assertEqual(log.count(f'2 steps from {os.path.join(out, "base.pt")}'), 3)
        log = train_log('--steps', '1')
        self.assertIn('base: step 1/1 loss', log)
        self.assertIn(f'1 steps from {os.path.join(out, "base.pt")}', log)

        # The measures of a module (the committed one) and of a checkpoint
        module_path = g2pmodel.MODULE_PATH
        result_path = os.path.join(self.directory.name, 'result.json')
        with captured() as (_, stderr):
            self.assertEqual(g2p.main(['evaluate', module_path, '--out', result_path]), 0)
        self.assertIn(f'evaluate {module_path}: book err ', stderr.getvalue())
        with open(result_path, encoding='utf-8') as file:
            self.assertIn('monitorWer', json.load(file))
        with captured() as (_, stderr):
            self.assertEqual(g2p.main(['evaluate', os.path.join(out, 'focus.pt'), '--relabel', self.relabel_path, '--threads', '1']), 0)
        self.assertIn('focus.pt: book err ', stderr.getvalue())

    def test_main_module(self):
        code, _, stderr = helpers.run_module('picovox_train.g2p')
        self.assertEqual(code, 2)
        self.assertIn('the following arguments are required', stderr)

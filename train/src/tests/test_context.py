# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import collections
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import unittest.mock

import numpy
import torch

from picovox_train import RECIPE_PATH, ROOT, context, g2p, g2pmodel

from . import data_fixtures, helpers
from .helpers import captured, run_module


# The tiny context network's and reading stage's settings
CONTEXT_TINY = {'steps': 3, 'quantSteps': 2, 'batch': 8, 'embed': 4, 'hidden': 4, 'layer': 4, 'threads': 1, 'warmup': 1, 'teachers': 1,
                'itemDropout': 0.0}
G2P_TINY = {'steps': 3, 'batch': 8, 'threads': 1, 'warmup': 1, 'readingShare': 0.3, 'invariantShare': 0.3}


# A tiny G2P model (g2p.py's), seeded
def tiny_g2p(seed=0):
    torch.manual_seed(seed)
    return g2p.build_model({'embed': 4, 'hidden': 4})


# A context window around a word
def window(*items):
    padded = list(items) + [''] * (2 * context.WINDOW + 1 - len(items))
    return padded


# A window's items' tag numbers - a word's NN, the word in the middle's VB, a mark's and no item's none
def window_tags(items):
    return [0 if item in ('', '.') else 2 if index == context.WINDOW else 1 for index, item in enumerate(items)]


# Tiny labels (contextlabels.py's format) - read, lives, and the S/Z-only use; aligned examples over many books (both
# folds' sides), silver and seed examples, train and held out; the windows' items' tags
def tiny_labels():
    words = {
        'read': {'readings': [['R IY1 D'], ['R EH1 D']], 'order': [0, 1]},
        'lives': {'readings': [['L IH1 V Z'], ['L AY1 V Z']], 'order': [0, 1]},
        'use': {'readings': [['Y UW1 Z'], ['Y UW1 S']], 'order': [0, 1]}
    }
    examples = []
    for number in range(24):
        word = ('read', 'lives', 'use')[number % 3]
        slot = (number // 3) % 2
        before = 'will' if slot == 0 else 'had'
        examples.append({'window': window('', 'i', before, word, 'it', '.', ''), 'word': word, 'slot': slot,
                         'source': 'aligned', 'split': 'heldout' if number % 4 == 0 else 'train', 'group': f'pg{number}'})
    examples.append({'window': window('', '', 'the', 'read', '.', '', ''), 'word': 'read', 'slot': 1, 'source': 'silver',
                     'split': 'train', 'group': 'pg1'})
    examples.append({'window': window('', '', 'a', 'read', '.', '', ''), 'word': 'read', 'slot': 1, 'source': 'silver',
                     'split': 'heldout', 'group': 'pg2'})
    examples.append({'window': window('', 'she', 'will', 'read', '.', '', ''), 'word': 'read', 'slot': 0, 'source': 'seed',
                     'split': 'train', 'group': 'seed'})
    transfer = [window('', 'we', 'may', 'read', 'more', '.', ''), window('', '', 'their', 'lives', '.', '', '')]
    for example in examples:
        example['tags'] = window_tags(example['window'])
    return {'words': words, 'tags': ['NN', 'VB'], 'examples': examples, 'transfer': transfer,
            'transferTags': [window_tags(items) for items in transfer]}


# Tiny labels of the spelled head (spelled.py spelled_labels' format)
def tiny_spelled():
    return {
        'labels': {'ai': True, 'toc': True, 'html': True, 'bcdf': True, 'cat': False, 'dog': False, 'read': False, 'lives': False},
        'alone': ['dog'], 'read': ['lives'], 'heldOut': ['book'], 'counts': {'read': 5, 'lives': 2, 'cat': 3}, 'alpha': 0.5,
        'groups': {'shortSpelled': ['ai', 'toc'], 'shortDictionary': ['ai'], 'longSpelled': ['html'], 'synthetic': ['bcdf'],
                   'shortWords': ['cat', 'dog'], 'longWords': ['lives', 'read'], 'readAcronyms': ['lives']}
    }


# Whether two models' weights are identical
def same_weights(model, other):
    return all(torch.equal(parameter, other_parameter) for parameter, other_parameter in
               zip(model.state_dict().values(), other.state_dict().values()))


# A fake multiprocessing.Pool (data_fixtures.FakePool, run in this process) - each pool made is appended to pools, with
# the tasks it mapped
def fake_pool(pools):
    class RecordingPool(data_fixtures.FakePool):
        def __init__(self, processes):
            super().__init__(processes)
            self.tasks = None
            pools.append(self)

        def map(self, function, iterable, chunksize=1):
            self.tasks = list(iterable)
            return super().map(function, self.tasks, chunksize)
    return RecordingPool


class TestContext(unittest.TestCase):

    def setUp(self):
        self.threads = torch.get_num_threads()
        self.directory = tempfile.mkdtemp()

    def tearDown(self):
        torch.set_num_threads(self.threads)
        shutil.rmtree(self.directory)

    def path(self, name):
        return os.path.join(self.directory, name)

    def write_labels(self, labels=None):
        path = self.path('labels.json')
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(labels or tiny_labels(), file)
        return path

    def test_settings(self):
        self.assertEqual(context.RECIPE['g2p']['readings'], context.READINGS)
        self.assertNotIn('window', context.CONTEXT_SETTINGS)
        self.assertNotIn('readings', context.G2P_SETTINGS)
        self.assertNotIn('spelled', context.G2P_SETTINGS)
        self.assertEqual(set(context.SPELLED_HEAD) - set(context.G2P_SETTINGS['train'].split(',')), set())
        self.assertEqual(context.CONTEXT_CHAR_IDS['\''], 1)

    def test_add_reading_heads_and_load(self):
        model = context.add_reading_heads(tiny_g2p())
        self.assertEqual(model.config['readings'], context.READINGS)
        self.assertEqual(tuple(model.reading.weight.shape), (context.READINGS - 1, 8))
        self.assertEqual(float(model.ambiguity.bias.detach()), -4.0)

        # A checkpoint with the heads, and one without
        torch.save({'config': model.config, 'state': model.state_dict()}, self.path('heads.pt'))
        loaded = context.load_g2p(self.path('heads.pt'))
        self.assertTrue(hasattr(loaded, 'reading'))
        self.assertTrue(torch.equal(loaded.reading.weight, model.reading.weight))
        plain = tiny_g2p()
        torch.save({'config': plain.config, 'state': plain.state_dict()}, self.path('plain.pt'))
        self.assertFalse(hasattr(context.load_g2p(self.path('plain.pt')), 'reading'))

    def test_reading_loss(self):
        model = context.add_reading_heads(tiny_g2p())
        letters, targets = g2p.make_batch(['read', 'cat'], [['R', 'EH1', 'D'], ['K', 'AE1', 'T']])
        readings = torch.tensor([1, 0])
        loss, phone_loss, ambiguity_loss = context.reading_loss(model, letters, targets, readings, torch.tensor([1.0, 0.0]), 0.5)
        self.assertAlmostEqual(loss.item(), phone_loss.item() + 0.5 * ambiguity_loss.item(), places=5)

        # The reading input changes the decoder's start only for an alternate reading; reading 0 is the network without it
        _, _, state_default, _ = model.encode(letters, torch.tensor([0, 0]))
        _, _, state_alternate, _ = model.encode(letters, torch.tensor([2, 0]))
        _, _, state_plain, _ = model.encode(letters)
        self.assertFalse(torch.equal(state_default[0, 0], state_alternate[0, 0]))
        self.assertTrue(torch.equal(state_default[0, 1], state_alternate[0, 1]))
        self.assertTrue(torch.equal(state_default, state_plain))

    def test_predict_readings(self):
        model = context.add_reading_heads(tiny_g2p())
        with torch.no_grad():
            # Every step's best phone <eos> - every word done at once
            model.output.bias.zero_()
            model.output.bias[g2p.EOS] = 100.0
            self.assertEqual(g2p.predict(model, ['a', 'read'], [0, 1]), [[], []])

            # Never <eos> - each word ends at its limit (3 phones a letter plus 6), the shorter first
            model.output.bias[g2p.EOS] = -100.0
            model.output.bias[g2p.PHONE_IDS['K']] = 100.0
            phones = g2p.predict(model, ['a', 'abc'], [0, 2], batch_size=1)
        self.assertEqual(phones, [['K'] * 9, ['K'] * 15])
        phones = g2p.predict(model, ['a', 'abc'], [0, 0])
        self.assertEqual(phones, [['K'] * 9, ['K'] * 15])

    def test_ambiguity_logits(self):
        model = context.add_reading_heads(tiny_g2p())
        logits = context.ambiguity_logits(model, ['read', 'cat', 'lives'], batch_size=2)
        self.assertEqual(len(logits), 3)
        self.assertTrue(all(logit < 0 for logit in logits))

    def test_reading_targets(self):
        labels = tiny_labels()
        alternates = context.reading_targets(labels)
        self.assertIn(('read', ['R', 'EH1', 'D'], 1), alternates)
        self.assertFalse(any(reading == 0 for _, _, reading in alternates))
        with_defaults = context.reading_targets(labels, {'read': ['R', 'IY2', 'D']})
        self.assertIn(('read', ['R', 'IY2', 'D'], 0), with_defaults)
        self.assertIn(('lives', ['L', 'IH1', 'V', 'Z'], 0), with_defaults)

    def tiny_items(self):
        items = [('read', ['R', 'IY1', 'D']), ('lives', ['L', 'IH1', 'V', 'Z']), ('cat', ['K', 'AE1', 'T']), ('dog', ['D', 'AO1', 'G'])]
        return items, numpy.array([0.25, 0.25, 0.25, 0.25])

    def test_train_g2p(self):
        items, probabilities = self.tiny_items()
        lines = []
        model = context.train_g2p(tiny_g2p(), items, probabilities, tiny_labels(), tiny_spelled(), G2P_TINY, lines.append)
        self.assertTrue(hasattr(model, 'reading'))
        self.assertTrue(hasattr(model, 'spelled'))
        self.assertFalse(model.training)
        self.assertIn(f'parameters trained ({context.G2P_SETTINGS["train"]})', lines[0])
        self.assertIn('train-g2p: step 3/3', lines[-1])
        self.assertIn('spelled loss', lines[-1])

        # Only the recipe's tensors trained, from a model with the heads
        before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        context.train_g2p(model, items, probabilities, tiny_labels(), tiny_spelled(), G2P_TINY, lines.append)
        self.assertTrue(torch.equal(before['encoder.weight_ih_l0'], model.state_dict()['encoder.weight_ih_l0']))
        self.assertFalse(torch.equal(before['reading.weight'], model.state_dict()['reading.weight']))
        self.assertFalse(torch.equal(before['spelled.weight'], model.state_dict()['spelled.weight']))

    def test_train_g2p_spelled_apart(self):
        # The spelled head trains beside the rest - its labels change nothing but the head
        items, probabilities = self.tiny_items()
        other = tiny_spelled()
        other['labels'] = {word: not spelled for word, spelled in other['labels'].items()}
        first = context.train_g2p(tiny_g2p(), items, probabilities, tiny_labels(), tiny_spelled(), G2P_TINY, lambda text: None)
        second = context.train_g2p(tiny_g2p(), items, probabilities, tiny_labels(), other, G2P_TINY, lambda text: None)
        for (name, tensor), other_tensor in zip(first.state_dict().items(), second.state_dict().values()):
            self.assertEqual(torch.equal(tensor, other_tensor), name.split('.')[0] not in context.SPELLED_HEAD, name)

    def test_spelled_decisions(self):
        model = context.add_reading_heads(tiny_g2p())
        decisions = context.spelled_decisions(model, ['ai', 'toc', 'read'], batch_size=2)
        self.assertEqual(len(decisions), 3)
        self.assertTrue(all(len(decision) == 2 and all(isinstance(spelled, bool) for spelled in decision) for decision in decisions))
        self.assertEqual(context.spelled_decisions(model, ['read']), decisions[2:])

    def test_evaluate_g2p(self):
        model = context.add_reading_heads(tiny_g2p())
        labels = tiny_labels()

        def decode(_model, words, readings):
            return [labels['words'][word]['readings'][reading][0].split() if word == 'read' else ['X']
                    for word, reading in zip(words, readings)]
        with unittest.mock.patch.object(context, 'predict', decode), \
                unittest.mock.patch.object(context, 'ambiguity_logits',
                                           lambda _model, words: [1.0 if word in ('read', 'cat') else -1.0 for word in words]):
            result = context.evaluate_g2p(model, labels, ['cat', 'dog'], tiny_spelled())
        self.assertEqual(result['readingsRight'], 2)
        self.assertEqual(result['readings'], 6)
        self.assertEqual(result['ambiguousMissed'], ['lives', 'use'])
        self.assertEqual(result['falsePositives'], 1)
        self.assertEqual((result['spelled']['spelled'], result['spelled']['words'], result['spelled']['heldOut']), (4, 4, 1))

    def test_context_network(self):
        self.assertEqual(context.item_chars('read'), [context.CONTEXT_CHAR_IDS[char] for char in 'read'])
        self.assertEqual(len(context.item_chars('x' * 20 + 'ing')), context.MAX_CHARS)
        self.assertEqual(context.item_chars('a-b'), [context.CONTEXT_CHAR_IDS['a'], context.CONTEXT_CHAR_IDS['b']])
        chars, lengths = context.window_arrays([window('', 'i', 'will', 'read', '.', '', '')])
        self.assertEqual(chars.shape, (1, 2 * context.WINDOW + 1, context.MAX_CHARS))
        self.assertEqual(lengths.tolist(), [[0, 1, 4, 4, 1, 0, 0]])
        torch.manual_seed(0)
        model = context.build_context({'embed': 4, 'hidden': 4, 'layer': 4})
        self.assertEqual(model.config, {'embed': 4, 'hidden': 4, 'layer': 4, 'slots': context.READINGS})
        logits = model(torch.from_numpy(chars), torch.from_numpy(lengths))
        self.assertEqual(tuple(logits.shape), (1, context.READINGS))
        slots = context.context_predict(model, [window('', 'i', 'will', 'read'), window('read')] * 3, batch_size=4)
        self.assertEqual(len(slots), 6)
        self.assertTrue(all(0 <= slot < context.READINGS for slot in slots))

        # Items with no characters have zero vectors
        vectors = model.item_vectors(torch.zeros(2, context.MAX_CHARS, dtype=torch.long), torch.zeros(2, dtype=torch.long))
        self.assertTrue(torch.equal(vectors, torch.zeros(2, 4)))

    def test_weight_quantizer(self):
        torch.manual_seed(0)
        model = context.build_context({'embed': 4, 'hidden': 4, 'layer': 4})
        weight = model.layer.weight.detach().clone()
        bias = model.layer.bias.detach().clone()
        quantizer = context.WeightQuantizer(model, context.EXPORT)
        quantizer.quantize()
        _, _, dequantized = g2p.quantize_array(weight.double().numpy(), context.EXPORT['bits'])
        self.assertTrue(torch.equal(model.layer.weight.detach(), torch.from_numpy(dequantized).float()))
        self.assertTrue(torch.equal(model.layer.bias.detach(), bias))
        quantizer.restore()
        self.assertTrue(torch.equal(model.layer.weight.detach(), weight))

    def test_fold_labels(self):
        labels = tiny_labels()

        # Fold 0 - the labels' own split (their held-out books)
        self.assertEqual(context.fold_labels(labels, 0), labels)

        # The other folds - a fold's books' examples (every source's) held out by the book's hash; the labels' held-out
        # books' and the seeds' examples train
        def bucket(book):
            return 1 + int(hashlib.sha1(book.encode('utf-8')).hexdigest(), 16) % (context.FOLDS - 1)
        held = collections.Counter()
        for fold in range(1, context.FOLDS):
            folded = context.fold_labels(labels, fold)
            self.assertEqual(folded['words'], labels['words'])
            self.assertEqual(folded['transfer'], labels['transfer'])
            for example, original in zip(folded['examples'], labels['examples']):
                self.assertEqual({**example, 'split': original['split']}, original)
                if original['split'] == 'heldout' or original['source'] == 'seed':
                    self.assertEqual(example['split'], 'train')
                else:
                    self.assertEqual(example['split'], 'heldout' if bucket(original['group']) == fold else 'train')
                if example['split'] == 'heldout':
                    held[json.dumps(original)] += 1
        # (each of the other examples is held out in exactly one fold, and the aligned books are spread over several folds)
        others = [example for example in labels['examples'] if example['split'] == 'train' and example['source'] != 'seed']
        self.assertEqual(held, collections.Counter(json.dumps(example) for example in others))
        aligned = [example for example in others if example['source'] == 'aligned']
        self.assertGreater(len({bucket(example['group']) for example in aligned}), 1)

    def test_train_context(self):
        lines = []
        model = context.train_context(tiny_labels(), CONTEXT_TINY, lines.append)
        self.assertFalse(model.training)
        self.assertIn('train-context: ', lines[0])
        self.assertIn('step 5/5 (quantized)', lines[-1])

        # Without the quantization-aware steps
        model = context.train_context(tiny_labels(), dict(CONTEXT_TINY, quantSteps=0), lines.append)
        self.assertIn('step 3/3 loss', lines[-1])

        # The options off are the plain training, exactly (no teachers - the transfer windows unused)
        plain = context.train_context(tiny_labels(), CONTEXT_TINY, lines.append)
        same = context.train_context(tiny_labels(), dict(CONTEXT_TINY, itemDropout=0.0, distill=0.5, transferShare=0.5), lines.append, [])
        self.assertTrue(same_weights(plain, same))

        # The context items' dropout - deterministic, and it changes the training
        dropped = context.train_context(tiny_labels(), dict(CONTEXT_TINY, itemDropout=0.3), lines.append)
        self.assertTrue(same_weights(dropped, context.train_context(tiny_labels(), dict(CONTEXT_TINY, itemDropout=0.3), lines.append)))
        self.assertFalse(same_weights(plain, dropped))

        # Teachers - their mean probabilities over the examples, and with transferShare over the transfer windows too
        torch.manual_seed(0)
        teachers = [context.build_context(dict(context.CONTEXT_SETTINGS, **CONTEXT_TINY)) for _ in range(2)]
        lines = []
        distilled = context.train_context(tiny_labels(), dict(CONTEXT_TINY, distill=0.5, transferShare=0.0), lines.append, teachers)
        self.assertTrue(lines[0].endswith(', 2 teachers'))
        self.assertFalse(same_weights(plain, distilled))
        transferred = context.train_context(tiny_labels(), dict(CONTEXT_TINY, distill=0.5, transferShare=0.5), lines.append, teachers)
        self.assertFalse(same_weights(distilled, transferred))
        again = context.train_context(tiny_labels(), dict(CONTEXT_TINY, distill=0.5, transferShare=0.5), lines.append, teachers)
        self.assertTrue(same_weights(transferred, again))

        # No transfer windows in the labels - the examples alone
        labels = tiny_labels()
        del labels['transfer']
        alone = context.train_context(labels, dict(CONTEXT_TINY, distill=0.5, transferShare=0.5), lines.append, teachers)
        self.assertTrue(same_weights(distilled, alone))

        # The side task - the items' tags predicted by a layer that isn't the network's (the same parameters): without it
        # ("tags" 0) another training, with the items' dropout and with the transfer windows too
        lines = []
        untagged = context.train_context(tiny_labels(), dict(CONTEXT_TINY, tags=0.0), lines.append)
        self.assertFalse(same_weights(plain, untagged))
        self.assertEqual({name: tensor.shape for name, tensor in plain.state_dict().items()},
                         {name: tensor.shape for name, tensor in untagged.state_dict().items()})
        settings = dict(CONTEXT_TINY, tags=0.0, itemDropout=0.3)
        self.assertFalse(same_weights(dropped, context.train_context(tiny_labels(), settings, lines.append)))
        settings = dict(CONTEXT_TINY, tags=0.0, distill=0.5, transferShare=0.5)
        self.assertFalse(same_weights(transferred, context.train_context(tiny_labels(), settings, lines.append, teachers)))

    def test_teacher_probabilities(self):
        torch.manual_seed(0)
        teachers = [context.build_context({'embed': 4, 'hidden': 4, 'layer': 4}) for _ in range(2)]
        chars, lengths = context.window_arrays([window('', 'i', 'will', 'read', '.', '', '')] * 3)
        probabilities = context.teacher_probabilities(teachers, chars, lengths, batch_size=2)
        self.assertEqual(probabilities.shape, (3, context.READINGS))
        with torch.no_grad():
            logits = [teacher(torch.from_numpy(chars), torch.from_numpy(lengths)).double() for teacher in teachers]
            expected = sum(torch.softmax(teacher_logits, -1) for teacher_logits in logits) / 2
        self.assertTrue(numpy.allclose(probabilities, expected.numpy()))
        self.assertTrue(numpy.allclose(probabilities.sum(1), 1.0))

    def test_teachers_and_student(self):
        path = self.write_labels()
        log_path = self.path('train.log')
        self.assertEqual(context.teacher_seeds(dict(CONTEXT_TINY, seed=3, teachers=2)), [301, 302])
        self.assertEqual(context.teacher_seeds(dict(CONTEXT_TINY, teachers=0)), [])

        # A teacher - its seed's network, quantized
        settings = dict(context.CONTEXT_SETTINGS, **CONTEXT_TINY)
        with captured():
            state = context.teacher_task((path, 0, 301, settings, log_path))
            fold_state = context.teacher_task((path, 1, 301, settings, log_path))
        teacher = context.train_context(tiny_labels(), dict(settings, seed=301), lambda text: None)
        context.WeightQuantizer(teacher, context.EXPORT).quantize()
        self.assertTrue(all(torch.equal(value, teacher.state_dict()[name]) for name, value in state.items()))
        fold_teacher = context.train_context(context.fold_labels(tiny_labels(), 1), dict(settings, seed=301), lambda text: None)
        context.WeightQuantizer(fold_teacher, context.EXPORT).quantize()
        self.assertTrue(all(torch.equal(value, fold_teacher.state_dict()[name]) for name, value in fold_state.items()))
        with open(log_path, encoding='utf-8') as file:
            log = file.read()
        # (fold 0's - the network's own - without a fold prefix)
        self.assertIn(' teacher 301: train-context: ', log)
        self.assertNotIn('fold 0:', log)
        self.assertIn(' fold 1: teacher 301: train-context: ', log)

        # The student - no teachers: the plain training; teachers: toward them
        fold_set = context.fold_labels(tiny_labels(), 1)
        with captured():
            plain = context.train_student(tiny_labels(), 0, dict(CONTEXT_TINY, teachers=0), log_path, [])
            student = context.train_student(fold_set, 1, dict(CONTEXT_TINY, distill=0.5, transferShare=0.5), log_path, [fold_state])
        self.assertTrue(same_weights(plain, context.train_context(tiny_labels(), CONTEXT_TINY, lambda text: None)))
        built = context.build_context(settings)
        built.load_state_dict(fold_state)
        expected = context.train_context(fold_set, dict(CONTEXT_TINY, distill=0.5, transferShare=0.5), lambda text: None, [built])
        self.assertTrue(same_weights(student, expected))
        with open(log_path, encoding='utf-8') as file:
            self.assertIn(' fold 1: train-context: ', file.read())

    def test_evaluate_context(self):
        labels = tiny_labels()
        labels['examples'].append({'window': window('', '', 'x', 'unseen', '.', '', ''), 'word': 'unseen', 'slot': 0, 'source': 'seed',
                                   'split': 'heldout', 'group': 'seed'})
        result = context.evaluate_context(lambda windows: [0] * len(windows), labels)
        heldout = [example for example in labels['examples'] if example['split'] == 'heldout']
        self.assertEqual(sum(counts['total'] for counts in result['words'].values()), len(heldout))
        self.assertEqual(result['words']['seed/unseen'], {'right': 1, 'total': 1, 'majority': 1})
        self.assertEqual(result['words']['silver/read'], {'right': 0, 'total': 1, 'majority': 1})

    def test_describe_and_gate(self):
        result = {'words': {'aligned/read': {'right': 3, 'total': 4, 'majority': 2}, 'seed/read': {'right': 1, 'total': 1, 'majority': 0},
                            'aligned/lives': {'right': 1, 'total': 2, 'majority': 1}}}
        self.assertEqual(context.describe_heldout(result), 'held-out 5/7 (71.4%), word mean 65.0% (2 words)')
        labels = tiny_labels()
        self.assertEqual(context.gate_words(labels), ['read', 'lives'])
        passed, line = context.gate_result(result, labels)
        self.assertFalse(passed)
        self.assertTrue(line.startswith('held-out aligned 66.7% vs majority 50.0% (+20 needed): read 3/4 (majority 2), lives 1/2'))
        self.assertTrue(line.endswith(' - FAILED'))
        result['words']['aligned/lives']['right'] = 2
        passed, line = context.gate_result(result, labels)
        self.assertTrue(passed)
        self.assertFalse(line.endswith('FAILED'))
        passed, _ = context.gate_result({'words': {}}, labels)
        self.assertFalse(passed)

        # The per-word margins - the S/Z-only pairs marked, the words with few tokens or no labels left out
        margins = {'words': {'aligned/read': {'right': 30, 'total': 40, 'majority': 20},
                             'aligned/use': {'right': 20, 'total': 20, 'majority': 10},
                             'aligned/lives': {'right': 1, 'total': 2, 'majority': 1},
                             'seed/read': {'right': 30, 'total': 30, 'majority': 0},
                             'aligned/other': {'right': 30, 'total': 30, 'majority': 0}}}
        self.assertEqual(context.word_margins(margins, labels), 'per word (vs majority): read 30/40 (+25), use S/Z 20/20 (+50)')

    def save_models(self):
        g2p_model = context.add_reading_heads(tiny_g2p())
        items, probabilities = self.tiny_items()
        with unittest.mock.patch.dict(context.EXPORT, {'calibration': 16}):
            calibration = context.g2p_calibration(items, probabilities, tiny_labels(), tiny_spelled())
        torch.save({'config': g2p_model.config, 'state': g2p_model.state_dict(), 'calibration': calibration}, self.path('g2p.pt'))
        torch.manual_seed(1)
        context_model = context.build_context({'embed': 4, 'hidden': 4, 'layer': 4})
        torch.save({'config': context_model.config, 'state': context_model.state_dict()}, self.path('context.pt'))
        return g2p_model, context_model

    def test_export(self):
        self.save_models()
        args = ['export', '--g2p', self.path('g2p.pt'), '--context', self.path('context.pt'), '--out', self.path('g2pModel.js')]
        with captured() as (_, stderr):
            self.assertEqual(context.main(args), 0)
        self.assertIn('export: wrote', stderr.getvalue())
        with open(self.path('g2pModel.js'), encoding='utf-8') as file:
            text = file.read()
        self.assertTrue(text.startswith('// Generated by picovox_train.context export - do not edit\n//\n'
                                        '// The neural grapheme-to-phoneme model'))
        self.assertIn('7-bit weights', text)
        module = g2pmodel.parse_module(text)
        self.assertEqual(module['readings'], context.READINGS)
        self.assertEqual(module['context']['window'], context.WINDOW)
        self.assertEqual(module['context']['slots'], context.READINGS)
        self.assertIn('reading.weight', g2pmodel.unpack_tensors(module))
        self.assertIn('spelled_layer.weight', g2pmodel.unpack_tensors(module))
        self.assertIn('window_gru.weight_ih_l0', g2pmodel.unpack_tensors(module['context']))
        self.assertTrue(all(len(line) <= g2p.MODULE_LINE_LENGTH for line in text.split('\n')))

        # The module as the app runs it (g2pmodel.py) pronounces with it
        self.assertIsInstance(g2pmodel.G2p(module).pronounce('read'), list)
        self.assertIsInstance(g2pmodel.G2p(module).spelled('read'), bool)

        # A module whose weights don't round-trip isn't written
        os.remove(self.path('g2pModel.js'))
        with unittest.mock.patch.object(g2pmodel, 'unpack_tensors',
                                        lambda model: {item['name']: numpy.full(item['shape'], 1e9) for item in model['tensors']}), \
                captured() as (_, stderr):
            self.assertEqual(context.main(args), 1)
        self.assertIn('the module\'s weights differ', stderr.getvalue())
        self.assertFalse(os.path.exists(self.path('g2pModel.js')))

    def test_g2p_calibration(self):
        # EXPORT's count of words drawn by the training probabilities (reading 0), then every alternate reading target; and
        # the spelled head's strings, drawn as its batches
        items, probabilities = self.tiny_items()
        labels = tiny_labels()
        with unittest.mock.patch.dict(context.EXPORT, {'calibration': 16}):
            calibration = context.g2p_calibration(items, probabilities, labels, tiny_spelled())
        self.assertEqual(len(calibration['spelled']), 16)
        self.assertTrue(set(calibration['spelled']) <= set(tiny_spelled()['labels']))
        targets = context.reading_targets(labels)
        self.assertEqual(len(calibration['words']), 16 + len(targets))
        self.assertEqual(calibration['readings'], [0] * 16 + [reading for _, _, reading in targets])
        self.assertTrue(all(word in dict(items) for word in calibration['words'][:16]))
        self.assertEqual(calibration['phones'][16:], [list(phones) for _, phones, _ in targets])

    def test_g2p_covariances(self):
        # Every matrix but the embedding tables - square, symmetric, its layer's input width
        model = context.add_reading_heads(tiny_g2p()).eval()
        items, probabilities = self.tiny_items()
        with unittest.mock.patch.dict(context.EXPORT, {'calibration': 8}):
            covariances = context.g2p_covariances(model, context.g2p_calibration(items, probabilities, tiny_labels(), tiny_spelled()))
        state = model.state_dict()
        matrices = {name for name, tensor in state.items() if tensor.dim() == 2 and 'embed' not in name and name != 'reading.weight'}
        self.assertEqual(set(covariances), matrices)
        for name, covariance in covariances.items():
            self.assertEqual(covariance.shape, (state[name].shape[1], state[name].shape[1]), name)
            self.assertTrue(numpy.allclose(covariance, covariance.T), name)

        # GPTQ's rounding keeps the layers' outputs closer than the nearest rounding's (the output layer's, on its inputs)
        weights = state['output.weight'].double().numpy()
        nearest = g2p.quantize_array(weights, 3)[2]
        rounded = g2p.quantize_array(weights, 3, covariances['output.weight'])[2]
        def error(values):
            return numpy.trace((values - weights) @ covariances['output.weight'] @ (values - weights).T)
        self.assertLess(error(rounded), error(nearest))

    def test_encode_weights(self):
        # The smallest of the layouts, deflated or not
        quantized = g2p.quantize_state({'weight': torch.zeros(8, 8)}, context.EXPORT)
        encoding, text = context.encode_weights(quantized)
        self.assertEqual(encoding, {'layout': 'bytes', 'deflate': True})
        self.assertTrue(text)
        quantized = g2p.quantize_state({'weight': torch.randn(2, 3, generator=torch.Generator().manual_seed(1))}, context.EXPORT)
        encoding, _ = context.encode_weights(quantized)
        self.assertEqual(encoding, {'layout': 'packed', 'deflate': False})
        self.assertEqual(context.base64_lines('a' * 250), ['a' * 120, 'a' * 120, 'a' * 10])

    def test_js_pronouncer_and_heteronym_scores(self):
        module_path = g2pmodel.MODULE_PATH
        python = g2pmodel.G2p(g2pmodel.read_module())

        # tools/pronounceLines.js (lib/g2p.js - the Python port's pronunciations - the parity check's) and
        # tools/heteronyms.js (its report)
        def run(command, **kwargs):
            if command[1] == os.path.join(ROOT, 'tools', 'pronounceLines.js'):
                self.assertEqual(command[2], module_path)
                self.assertEqual({key: kwargs[key] for key in ('capture_output', 'text', 'check')},
                                 {'capture_output': True, 'text': True, 'check': True})
                words = kwargs['input'].split('\n')[:-1]
                return subprocess.CompletedProcess(command, 0, ''.join(' '.join(python.pronounce(word)) + '\n' for word in words))
            self.assertEqual(command, ['node', os.path.join(ROOT, 'tools', 'heteronyms.js'), '-m', module_path])
            return subprocess.CompletedProcess(command, 1, 'default 52/52\ncontext 51/54\nmissing 3/3\nnames 80/86\n')
        with unittest.mock.patch('subprocess.run', side_effect=run):
            pronounce = context.js_pronouncer(module_path)
            self.assertEqual(pronounce(['lead', 'hello']), [['L', 'IY1', 'D'], ['HH', 'AH0', 'L', 'OW1']])
            self.assertEqual(pronounce(['cat']), [python.pronounce('cat')])
            kinds, status = context.heteronym_scores(module_path)
        self.assertEqual(status, 1)
        self.assertEqual(kinds, {'default': (52, 52), 'context': (51, 54), 'missing': (3, 3), 'names': (80, 86)})

    def test_check(self):
        # Identical below the comment header
        copy = self.path('g2pModel.js')
        with open(g2pmodel.MODULE_PATH, encoding='utf-8') as file:
            text = file.read()
        with open(copy, 'w', encoding='utf-8') as file:
            file.write('// Another provenance\n' + text)
        with captured() as (stdout, _):
            self.assertEqual(context.main(['check', copy]), 0)
        self.assertIn('is identical to', stdout.getvalue())

        # A differing module - the regression set and the book measures within the tolerances, or not
        with open(copy, 'w', encoding='utf-8') as file:
            file.write(text.replace("'version': 1", "'version': 1 "))
        measures = {'book': 0.001, 'bookWrongDistinct': 10, 'top10kWrong': 5, 'monitorWer': 0.1, 'sets': {'held': {'error': 0.01}}}

        def run(new_kinds, status, new_measures):
            scores = {copy: (new_kinds, status),
                      g2pmodel.MODULE_PATH: ({'default': (48, 52), 'context': (44, 50), 'probe': (34, 38)}, 0)}
            evaluated = iter([new_measures, measures])
            with unittest.mock.patch.object(context, 'heteronym_scores', lambda path: scores[path]), \
                    unittest.mock.patch.object(context, 'js_pronouncer', lambda path: path), \
                    unittest.mock.patch.object(g2p, 'load_data', lambda relabel: {'relabel': relabel}), \
                    unittest.mock.patch.object(g2p, 'evaluate', lambda pronounce, data: next(evaluated)), \
                    unittest.mock.patch.object(g2p, 'describe', lambda result: f'book {result["book"]}'), captured() as (stdout, _):
                return context.main(['check', copy]), stdout.getvalue()
        status, output = run({'default': (47, 52), 'context': (44, 50)}, 0, dict(measures))
        self.assertEqual(status, 0)
        self.assertIn('within the tolerances', output)
        self.assertIn('regression set default 47/52 (committed 48), context 44/50 (committed 44)', output)

        # The probes aren't compared with the committed module's (the seeds' spread) - their minimum is their guard
        status, output = run({'default': (48, 52), 'context': (44, 50), 'probe': (27, 38)}, 0, dict(measures))
        self.assertEqual(status, 0)
        self.assertIn('probe 27/38 (committed 34); book 0.001 (committed: book 0.001) - within the tolerances', output)
        status, output = run({'default': (48, 52), 'context': (44, 50), 'probe': (26, 38)}, 1, dict(measures))
        self.assertEqual(status, 1)
        self.assertTrue(output.endswith('FAILED: the regression set is below its minimums\n'))

        # Below the tolerances
        status, output = run({'default': (40, 52), 'missing': (1, 3)}, 1, dict(measures, book=0.01, monitorWer=0.2))
        self.assertEqual(status, 1)
        self.assertIn('FAILED: the regression set is below its minimums; default 40/52 (committed 48); book 0.01', output)
        self.assertIn('monitorWer 0.2', output)
        self.assertIn('missing 1/3 (committed 0)', output)

        # An evaluation text's error past its tolerance
        status, output = run({'default': (48, 52)}, 0, dict(measures, sets={'held': {'error': 0.0104}}))
        self.assertEqual(status, 0)
        status, output = run({'default': (48, 52)}, 0, dict(measures, sets={'held': {'error': 0.011}}))
        self.assertEqual(status, 1)
        self.assertIn('FAILED: held 0.011 (committed 0.01, tolerance 0.0005)', output)

        # With no relabeled stage
        config = g2p.load_config()
        config['stages'][-1].pop('relabel', None)
        with unittest.mock.patch.object(g2p, 'load_config', lambda: config):
            status, _ = run({'default': (48, 52)}, 0, dict(measures))
        self.assertEqual(status, 0)

    def test_train_g2p_command(self):
        items, _ = self.tiny_items()
        data = {'first': dict(items), 'monitor': [], 'weightCounts': {'read': 5, 'cat': 3}, 'evalCounts': {'dog': 2}, 'labels': {},
                'stems': {}, 'relabeled': set()}
        plain = tiny_g2p()
        torch.save({'config': plain.config, 'state': plain.state_dict()}, self.path('init.pt'))
        config = {'alpha': 0.5, 'uniform': 0.1, 'unknown': 0.0, 'model': {'embed': 4, 'hidden': 4},
                  'stages': [{'name': 'one'}, {'name': 'focus', 'relabel': 'train/data/g2p-relabel.json'}]}
        relabels = []

        def load_data(relabel):
            relabels.append(relabel)
            return data
        log_path = self.path('train.log')
        spelled_data = []

        def spelled_labels(labels_data, settings):
            spelled_data.append((labels_data, settings))
            return tiny_spelled()
        with unittest.mock.patch.object(g2p, 'load_data', load_data), helpers.json_files(g2p, {RECIPE_PATH: {'g2p': config}}), \
                unittest.mock.patch.object(context.spelled_module, 'spelled_labels', spelled_labels), captured():
            self.assertEqual(context.main(['train-g2p', '--labels', self.write_labels(), '--init', self.path('init.pt'),
                                           '--out', self.path('g2p.pt'), '--settings', json.dumps(G2P_TINY), '--log', log_path]), 0)
        self.assertEqual(relabels, [os.path.join(ROOT, 'train/data/g2p-relabel.json')])
        self.assertEqual(spelled_data, [(data, context.SPELLED)])
        checkpoint = torch.load(self.path('g2p.pt'), weights_only=False)
        self.assertEqual(checkpoint['config']['readings'], context.READINGS)
        self.assertEqual(checkpoint['settings']['steps'], 3)
        calibration = checkpoint['calibration']
        self.assertEqual(len(calibration['words']), context.EXPORT['calibration'] + len(context.reading_targets(tiny_labels())))
        self.assertEqual(len(calibration['spelled']), context.EXPORT['calibration'])
        with open(log_path, encoding='utf-8') as file:
            log = file.read()
        self.assertIn('train-g2p: readings ', log)
        self.assertIn('train-g2p: spelled head - ', log)
        self.assertIn('/1 held-out words; alone - ', log)
        self.assertIn('/1 of its words found read', log)

        # The recipe's settings (the default config), no relabeled stage
        config['stages'][-1].pop('relabel')
        with unittest.mock.patch.object(g2p, 'load_data', load_data), unittest.mock.patch.object(g2p, 'load_config', lambda: config), \
                unittest.mock.patch.dict(context.G2P_SETTINGS, G2P_TINY), \
                unittest.mock.patch.object(context.spelled_module, 'spelled_labels', spelled_labels), captured():
            self.assertEqual(context.main(['train-g2p', '--labels', self.write_labels(), '--init', self.path('g2p.pt'),
                                           '--out', self.path('g2p2.pt')]), 0)
        self.assertIsNone(relabels[-1])

    def test_train_context_command(self):
        path = self.write_labels()
        log_path = self.path('train.log')
        network = {**context.CONTEXT_SETTINGS, **CONTEXT_TINY, 'threads': 2}

        # Train the network and its folds' (two folds) - its log's lines (none - nothing trained)
        def train(*arguments, out=self.path('context.pt'), folds=self.path('folds')):
            with unittest.mock.patch.object(context, 'FOLDS', 2), captured():
                self.assertEqual(context.main(['train-context', '--labels', path, '--out', out, '--folds', folds, '--settings',
                                               json.dumps(dict(CONTEXT_TINY, threads=2)), '--log', log_path, *arguments]), 0)
            if not os.path.exists(log_path):
                return None
            with open(log_path, encoding='utf-8') as file:
                text = file.read()
            os.remove(log_path)
            return text

        # The network - fold 0, the labels' own split, at its settings' threads (its log lines without a fold's prefix) - its
        # checkpoint and its held-out results; the other folds' networks one thread each
        log = train()
        checkpoint = torch.load(self.path('context.pt'), weights_only=False)
        self.assertEqual(checkpoint['config']['slots'], context.READINGS)
        self.assertEqual(checkpoint['settings'], network)
        self.assertIn(' teacher 101: train-context: ', log)
        self.assertIn(' train-context: held-out aligned', log)
        # (the other folds' networks plain - no teachers)
        self.assertNotIn(' fold 1: teacher', log)
        self.assertIn(' fold 1: train-context: step', log)
        self.assertNotIn('fold 0:', log)
        digests = [context.fold_digest(path, network), context.fold_digest(path, dict(network, threads=1, teachers=0))]
        for fold, digest in enumerate(digests):
            with open(self.path(os.path.join('folds', f'fold-{fold}.json')), encoding='utf-8') as file:
                result = json.load(file)
            self.assertIn('aligned/read', result['words'])
            self.assertEqual(result['digest'], digest)

        # Resumed - a fold with results from the same inputs (fold 0 with its checkpoint) isn't trained again; one from other
        # inputs (the labels or the settings) is
        self.assertIsNone(train())
        os.remove(self.path('context.pt'))
        log = train()
        self.assertIn(' train-context: held-out aligned', log)
        self.assertNotIn('fold 1:', log)
        with open(self.path(os.path.join('folds', 'fold-1.json')), 'w', encoding='utf-8') as file:
            json.dump({'digest': 'other'}, file)
        log = train()
        self.assertIn(' fold 1: train-context: step', log)
        self.assertNotIn(' train-context: held-out aligned', log)
        self.assertFalse(context.fold_done(self.path('none.json'), digests[0]))
        self.assertNotEqual(context.fold_digest(path, dict(network, lr=0.5)), digests[0])

        # In worker processes (-j): the network's teachers (one here - no pool), then every fold's network - the same results
        pools = []
        with unittest.mock.patch.object(context.multiprocessing, 'Pool', fake_pool(pools)):
            train('-j', '4', out=self.path('pooled.pt'), folds=self.path('pooled'))
        self.assertEqual([pool.processes for pool in pools], [2])
        self.assertEqual([(fold, len(states), checkpoint) for _, fold, _, _, states, _, _, checkpoint in pools[0].tasks],
                         [(0, 1, self.path('pooled.pt')), (1, 0, None)])
        pooled = torch.load(self.path('pooled.pt'), weights_only=False)['state']
        self.assertTrue(all(torch.equal(value, checkpoint['state'][name]) for name, value in pooled.items()))
        for fold in range(2):
            with open(self.path(os.path.join('folds', f'fold-{fold}.json')), encoding='utf-8') as sequential_file, \
                    open(self.path(os.path.join('pooled', f'fold-{fold}.json')), encoding='utf-8') as pooled_file:
                self.assertEqual(pooled_file.read(), sequential_file.read())

    def test_folds(self):
        # The folds' gate - every fold's aligned results, pooled
        path = self.write_labels()
        folds = self.path('folds')
        os.makedirs(folds)

        def write(fold, words):
            with open(os.path.join(folds, f'fold-{fold}.json'), 'w', encoding='utf-8') as file:
                json.dump({'words': words, 'digest': 'abc'}, file)
        write(0, {'aligned/read': {'right': 2, 'total': 2, 'majority': 1}})
        write(1, {'aligned/read': {'right': 1, 'total': 1, 'majority': 0}, 'aligned/lives': {'right': 3, 'total': 3, 'majority': 0},
                  'seed/read': {'right': 0, 'total': 9, 'majority': 9}})
        with unittest.mock.patch.object(context, 'FOLDS', 2), captured() as (stdout, _):
            self.assertEqual(context.main(['folds', folds, '--labels', path]), 0)
        self.assertEqual(stdout.getvalue(), '2 folds: held-out aligned 100.0% vs majority 16.7% (+20 needed): read 3/3 (majority 1), '
                                            'lives 3/3 (majority 0)\nper word (vs majority): \n')
        write(1, {'aligned/read': {'right': 0, 'total': 40, 'majority': 40}})
        with unittest.mock.patch.object(context, 'FOLDS', 2), captured() as (stdout, _):
            self.assertEqual(context.main(['folds', folds, '--labels', path]), 1)
        self.assertIn('per word (vs majority): read 2/42 (-93)', stdout.getvalue())

    def test_main_module(self):
        # The module run as a script (python -m)
        code, stdout, _ = run_module('picovox_train.context', ['--help'])
        self.assertEqual(code, 0)
        self.assertIn('The heteronym models', stdout)

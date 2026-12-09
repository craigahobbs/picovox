# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import os
import re
import tomllib
import unittest
import unittest.mock

from picovox_train import ROOT, SOURCE_DIR, root_relative


class TestPackage(unittest.TestCase):

    def test_root(self):
        self.assertTrue(os.path.isfile(os.path.join(ROOT, 'train', 'data', 'train.json')))
        self.assertEqual(SOURCE_DIR, os.path.join(ROOT, 'train', 'src'))

    def test_root_relative(self):
        # '/'-separated on every platform; a path the root can't reach (on Windows, another drive's) is itself
        self.assertEqual(root_relative(os.path.join(ROOT, 'train', 'data', 'train.json')), 'train/data/train.json')
        self.assertEqual(root_relative(os.path.join(os.path.dirname(ROOT), 'x.pt')), '../x.pt')
        with unittest.mock.patch('os.path.relpath', side_effect=ValueError('path is on mount')):
            self.assertEqual(root_relative('D:\\x.pt'), 'D:\\x.pt')

    def test_dependencies(self):
        # The package's dependencies are pinned as the training environment (train/requirements.txt) pins them
        with open(os.path.join(ROOT, 'train', 'pyproject.toml'), 'rb') as file:
            dependencies = tomllib.load(file)['project']['dependencies']
        with open(os.path.join(ROOT, 'train', 'requirements.txt'), encoding='utf-8') as file:
            pins = dict(re.findall(r'^([A-Za-z0-9_.-]+)==(\S+)$', file.read(), re.MULTILINE))
        self.assertTrue(dependencies)
        for dependency in dependencies:
            name, version = re.fullmatch(r'(\S+) == (\S+)', dependency).groups()
            self.assertEqual(pins.get(name), version, name)

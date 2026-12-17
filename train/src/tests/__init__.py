# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-module-docstring

import sys

from picovox_train import context, contextlabels, data


# On Windows the tests' corpora are read, not memory-mapped - a mapped file can't be removed there, so a test's
# temporary directory couldn't be cleaned up while one of its corpora is loaded (elsewhere they're mapped, as trained)
data.MMAP_MODE = None if sys.platform == 'win32' else data.MMAP_MODE

# The tests' context window is three items each side, whatever the recipe's - their sentences' windows are written out
context.WINDOW = contextlabels.WINDOW = 3

# The tests' gate margin is 20 points, whatever the recipe's - their expected lines are written out
context.GATE_MARGIN = 0.2

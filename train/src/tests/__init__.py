# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-module-docstring

from picovox_train import data


# The tests' corpora are read, not memory-mapped - on Windows a mapped file can't be removed, so a test's temporary
# directory couldn't be cleaned up while one of its corpora is loaded
data.MMAP_MODE = None

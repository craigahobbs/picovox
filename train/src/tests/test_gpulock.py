# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock

from picovox_train import filelock, gpulock

from . import helpers


# A command that exits 3 if it holds the lock (a lock of its own fails), else 4
HOLDS_LOCK = '''
import sys
from picovox_train import filelock
with open(sys.argv[1], 'a', encoding='utf-8') as other:
    sys.exit(4 if filelock.lock(other, wait=False) else 3)
'''


class TestGpulock(unittest.TestCase):

    def test_usage(self):
        for argv in ([], ['lock'], ['lock', 'true'], ['lock', 'x', 'true']):
            with helpers.captured() as (_, stderr):
                self.assertEqual(gpulock.main(argv), 2)
            self.assertEqual(stderr.getvalue(), 'usage: python -m picovox_train.gpulock LOCKFILE -- COMMAND [ARGUMENT ...]\n')

    def test_run(self):
        # The command runs holding the lock (its directory made) - its exit status; a command that isn't found exits 127
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'sub', 'gpu.lock')
            env = {**os.environ, 'PYTHONPATH': os.path.dirname(os.path.dirname(gpulock.__file__))}
            process = subprocess.run([sys.executable, '-m', 'picovox_train.gpulock', path, '--', sys.executable, '-c', HOLDS_LOCK, path],
                                     env=env, capture_output=True, text=True, check=False)
            self.assertEqual((process.returncode, process.stderr), (3, ''))
            process = subprocess.run([sys.executable, '-m', 'picovox_train.gpulock', path, '--', os.path.join(directory, 'missing')],
                                     env=env, capture_output=True, text=True, check=False)
            self.assertEqual(process.returncode, 127)
            self.assertRegex(process.stderr, r'gpulock: \[(Errno|WinError) 2\]')

        # (in this process, the exec - the lock's descriptor inherited)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'gpu.lock')
            with unittest.mock.patch.object(gpulock, 'WINDOWS', False), unittest.mock.patch('os.execvp') as execvp, \
                    unittest.mock.patch('os.set_inheritable') as set_inheritable:
                self.assertEqual(gpulock.main([path, '--', 'train', '--fast']), 127)
        execvp.assert_called_once_with('train', ['train', '--fast'])
        self.assertTrue(set_inheritable.call_args.args[1])
        with tempfile.TemporaryDirectory() as directory, helpers.captured() as (_, stderr), \
                unittest.mock.patch.object(gpulock, 'WINDOWS', False), \
                unittest.mock.patch('os.execvp', side_effect=FileNotFoundError(2, 'No such file or directory')):
            self.assertEqual(gpulock.main([os.path.join(directory, 'gpu.lock'), '--', 'missing']), 127)
        self.assertEqual(stderr.getvalue(), 'gpulock: [Errno 2] No such file or directory\n')

    def test_wait(self):
        # Another holder has the lock - the command waits for it, then runs
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'gpu.lock')
            with open(path, 'a', encoding='utf-8') as holder:
                filelock.lock(holder)
                timer = threading.Timer(0.3, holder.close)
                timer.start()
                with helpers.captured() as (_, stderr), unittest.mock.patch.object(gpulock, 'WINDOWS', False), \
                        unittest.mock.patch('os.execvp') as execvp:
                    self.assertEqual(gpulock.main([path, '--', 'true']), 127)
                timer.join()
        execvp.assert_called_once_with('true', ['true'])
        lines = stderr.getvalue().splitlines()
        self.assertEqual(lines[0], f'gpulock: waiting for {path} (true)')
        self.assertRegex(lines[1], f'^gpulock: acquired {re.escape(path)} after [0-9]+ s$')

    def test_windows(self):
        # On Windows - the command runs as a child process, holding the lock until it exits: its exit status; a command
        # that isn't found exits 127
        with tempfile.TemporaryDirectory() as directory, unittest.mock.patch.object(gpulock, 'WINDOWS', True):
            path = os.path.join(directory, 'gpu.lock')
            with unittest.mock.patch('subprocess.run', return_value=subprocess.CompletedProcess([], 5)) as run:
                self.assertEqual(gpulock.main([path, '--', 'train', '--fast']), 5)
            run.assert_called_once_with(['train', '--fast'], check=False)
            with helpers.captured() as (_, stderr), \
                    unittest.mock.patch('subprocess.run', side_effect=FileNotFoundError(2, 'No such file or directory')):
                self.assertEqual(gpulock.main([path, '--', 'missing']), 127)
        self.assertEqual(stderr.getvalue(), 'gpulock: [Errno 2] No such file or directory\n')

    def test_module_main(self):
        code, _, stderr = helpers.run_module('picovox_train.gpulock')
        self.assertEqual(code, 2)
        self.assertIn('usage:', stderr)

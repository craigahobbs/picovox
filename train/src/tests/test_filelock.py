# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import os
import sys
import tempfile
import threading
import types
import unittest
import unittest.mock

from picovox_train import filelock


class TestFilelock(unittest.TestCase):

    def test_lock(self):
        # This platform's lock - exclusive (another open of the file can't take it), released when the file closes
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'build.lock')
            with open(path, 'a', encoding='utf-8') as holder, open(path, 'a', encoding='utf-8') as other:
                self.assertTrue(filelock.lock(holder, wait=False))
                self.assertFalse(filelock.lock(other, wait=False))
                holder.close()
                self.assertTrue(filelock.lock(other, wait=False))

    def test_wait(self):
        # Waiting for another holder - the lock is taken when it closes the file
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'build.lock')
            with open(path, 'a', encoding='utf-8') as holder, open(path, 'a', encoding='utf-8') as other:
                self.assertTrue(filelock.lock(holder))
                timer = threading.Timer(0.3, holder.close)
                timer.start()
                self.assertTrue(filelock.lock(other))
                timer.join()

    def test_windows(self):
        # On Windows - a lock of the file's first byte, polled while another holds it
        msvcrt = types.SimpleNamespace(LK_NBLCK=2, locking=unittest.mock.Mock(side_effect=[OSError(13, 'denied'), None]))
        file = unittest.mock.Mock(fileno=unittest.mock.Mock(return_value=7))
        with unittest.mock.patch.object(filelock, 'WINDOWS', True), unittest.mock.patch.dict(sys.modules, {'msvcrt': msvcrt}), \
                unittest.mock.patch('time.sleep') as sleep:
            self.assertTrue(filelock.lock(file))
            sleep.assert_called_once_with(filelock.POLL_SECONDS)
            file.seek.assert_called_with(0)
            self.assertEqual(msvcrt.locking.call_args_list, [unittest.mock.call(7, 2, 1)] * 2)

            # (without wait, False if another holds it)
            msvcrt.locking.side_effect = OSError(13, 'denied')
            self.assertFalse(filelock.lock(file, wait=False))
            msvcrt.locking.side_effect = None
            self.assertTrue(filelock.lock(file, wait=False))
            sleep.assert_called_once()

    def test_posix(self):
        # On POSIX - an exclusive flock, without wait non-blocking
        fcntl = types.SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=unittest.mock.Mock())
        file = object()
        with unittest.mock.patch.object(filelock, 'WINDOWS', False), unittest.mock.patch.dict(sys.modules, {'fcntl': fcntl}):
            self.assertTrue(filelock.lock(file))
            fcntl.flock.assert_called_once_with(file, 2)
            self.assertTrue(filelock.lock(file, wait=False))
            fcntl.flock.assert_called_with(file, 6)
            fcntl.flock.side_effect = BlockingIOError
            self.assertFalse(filelock.lock(file, wait=False))

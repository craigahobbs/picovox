# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
A file's exclusive lock, on POSIX and Windows - an flock (fcntl), or on Windows a lock of the file's first byte
(msvcrt - waiting for it polls). Closing the file releases it.
"""

import importlib
import sys
import time


# Windows (msvcrt) or POSIX (fcntl)
WINDOWS = sys.platform == 'win32'

# Waiting for a lock on Windows - the poll's interval
POLL_SECONDS = 0.1


# Lock a file exclusively - waiting for another holder, or, without wait, False if another holds it
def lock(file, wait=True):
    if WINDOWS:
        msvcrt = importlib.import_module('msvcrt')
        file.seek(0)
        while True:
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                return True
            # (another's lock is a permission error - any other error is raised, not polled)
            except PermissionError:
                if not wait:
                    return False
                time.sleep(POLL_SECONDS)
    fcntl = importlib.import_module('fcntl')
    try:
        fcntl.flock(file, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True

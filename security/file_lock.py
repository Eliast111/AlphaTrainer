"""Bloqueio interprocessos para ficheiros de estado (Linux/Android)."""
from contextlib import contextmanager
from pathlib import Path
import fcntl

@contextmanager
def process_file_lock(target):
    lock_path = Path(str(target) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

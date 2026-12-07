"""Shared supervisor/worker wall clock; SDK-free and never refunds work."""
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path


class SharedDeadline:
    def __init__(self, started, hard_deadline, finalize_seconds=60., *, clock=time.monotonic, stop_exception=None):
        if not all(math.isfinite(x) for x in (started, hard_deadline, finalize_seconds)) or not 0 < finalize_seconds < hard_deadline-started:
            raise ValueError('Finalization reserve must fit inside shared wall budget')
        self.started, self.hard_deadline = started, hard_deadline
        self.finalize_seconds, self.clock = finalize_seconds, clock
        self.stop_exception = stop_exception

    @property
    def collection_deadline(self):
        return self.hard_deadline-self.finalize_seconds

    def check_collection(self, minimum_remaining=0.):
        from .pilot_loop import PilotStop
        if minimum_remaining < 0:
            raise ValueError('Admission reserve cannot be negative')
        if self.clock()+minimum_remaining >= self.collection_deadline:
            raise (self.stop_exception or PilotStop)('shared_collection_deadline')

    def remaining(self):
        return max(0., self.hard_deadline-self.clock())

    def arguments(self):
        return ['--supervisor-started', str(self.started), '--hard-deadline', str(self.hard_deadline),
                '--finalize-seconds', str(self.finalize_seconds)]


def wait_bounded(child, deadline, *, kill_group, term_signal, kill_signal, grace_seconds=15.):
    """SIGTERM grace consumes the wall budget; hard kill never adds a fresh grace."""
    import subprocess
    try:
        return child.wait(timeout=deadline.remaining()), False
    except subprocess.TimeoutExpired:
        kill_group(child.pid, term_signal)
        # At hard deadline there is no additional grace allowance.
        remaining = min(grace_seconds, deadline.remaining())
        if remaining:
            try:
                return child.wait(timeout=remaining), True
            except subprocess.TimeoutExpired:
                pass
        kill_group(child.pid, kill_signal)
        return child.wait(), True


@contextmanager
def lifecycle_timing(path, operation, *, clock=time.monotonic, **metadata):
    """Separate measured scopes from inference based on file timestamps."""
    started = clock()
    status = 'completed'
    try:
        yield
    except BaseException:
        status = 'raised'
        raise
    finally:
        record = dict(operation=operation, started_monotonic=started,
                      duration_seconds=max(0., clock()-started), status=status, **metadata)
        with Path(path).open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())

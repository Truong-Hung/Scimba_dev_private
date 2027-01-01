"""Host workers: jobs run in a separate interpreter, results and errors come back."""

import math
import operator
import os
import signal
import time

import numpy as np
import pytest

from scimba_jax.utils import host_workers


def test_a_job_runs_in_a_worker_and_its_error_comes_back():
    assert host_workers.submit(operator.add, 2, 3).result() == 5
    assert host_workers.submit(math.sqrt, 4.0).result() == 2.0
    with pytest.raises(ValueError):
        host_workers.submit(math.sqrt, -1.0).result()


@pytest.mark.skipif(host_workers.HOST_WORKERS == 0, reason="no workers here")
def test_a_killed_worker_leaves_its_jobs_to_the_caller():
    """Killed while it runs a job: that job and the next ones run inline, same bits."""
    host_workers.start()
    a = np.random.default_rng(0).standard_normal((200, 200))
    expected = np.linalg.svd(a)[1]
    jobs = [host_workers.submit(time.sleep, 2.0)]
    for pid in host_workers.worker_pids():
        os.kill(pid, signal.SIGKILL)
    assert jobs[0].result() is None  # run again, inline
    again = host_workers.submit(np.linalg.svd, a).result()[1]
    assert np.array_equal(again.view(np.int64), expected.view(np.int64))
    assert host_workers.worker_pids() == []

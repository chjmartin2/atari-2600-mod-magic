"""Bound the independent CPU work in one Trace search."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import os
from threading import Lock


_pool_in_use = Lock()


def worker_count():
    cores = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    # Respect explicit thread allocations without changing BLAS rounding or
    # the process-wide numerical configuration of an embedding application.
    limits = (os.getenv(name, '') for name in
              ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'OMP_NUM_THREADS'))
    threads_per_call = max((int(n) for n in limits if n.isdecimal()), default=1)
    return min(4, max(1, cores // max(1, threads_per_call)))


def ordered_work(function, items, workers):
    """Yield in input order, keeping at most one job per worker in flight."""
    if workers < 2 or len(items) < 2 or not _pool_in_use.acquire(blocking=False):
        yield from map(function, items)
        return
    workers = min(workers, len(items))
    remaining = iter(items)
    try:
        with ThreadPoolExecutor(workers, thread_name_prefix='trace') as pool:
            pending = deque(pool.submit(function, item) for item in islice(remaining, workers))
            try:
                for item in remaining:
                    yield pending.popleft().result()
                    pending.append(pool.submit(function, item))
                while pending:
                    yield pending.popleft().result()
            finally:
                for job in pending:
                    job.cancel()
    finally:
        _pool_in_use.release()

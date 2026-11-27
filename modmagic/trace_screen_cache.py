"""Bounded per-machine cache of completed exhaustive Trace layout comparisons."""
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
import sqlite3
import sys

import numpy as np

from . import trace_selector_native
from .distance_cache import database_path


@lru_cache(maxsize=1)
def _signature():
    root = Path(__file__).resolve().parent
    hardware = os.environ.get('PROCESSOR_IDENTIFIER') or platform.processor()
    signature = sha256(repr(('layout-scores-v1',sys.platform,platform.machine(),hardware,
                             np.__version__,np.intp().itemsize,os.getenv('NPY_DISABLE_CPU_FEATURES'),
                             os.getenv('NPY_ENABLE_CPU_FEATURES'))).encode())
    paths = [root/name for name in ('trace_screen_cache.py','flex_search.py','flex_candidates.py',
                                    'flex_trace.py','trace_codec.py','trace_selector_native.py')]
    native = trace_selector_native.library()
    if native is not None:
        paths.append(Path(native._name))
    try:
        for path in paths:
            signature.update(sha256(path.read_bytes()).digest())
    except OSError:
        return None
    return signature.digest()


def cache_key(raw,pool,routes,depth,force_codec,profiles):
    signature = _signature()
    if signature is None:
        return None
    recipe = repr((routes,depth,force_codec,profiles)).encode()
    return sha256(signature+sha256(raw).digest()+sha256(pool).digest()+recipe).digest()


def _path():
    return database_path().with_name('trace-layouts.sqlite3')


def lookup(key, count):
    if key is None:
        return None
    path = _path()
    try:
        if path.is_file():
            with closing(sqlite3.connect(path,timeout=.05)) as db:
                row = db.execute("SELECT scores, digest FROM layouts WHERE key=? AND typeof(scores)='blob' "
                                 "AND length(scores)=? AND typeof(digest)='blob' AND length(digest)=32",
                                 (key,8*count)).fetchone()
                if row and sha256(key+row[0]).digest()==row[1]:
                    values = np.frombuffer(row[0],'<f8')
                    if np.isfinite(values).all() and np.all(values>=0):
                        return values
    except (OSError,sqlite3.Error):
        pass
    return None


def store(key, values):
    if key is None:
        return
    path = _path()
    blob = np.asarray(values,dtype='<f8').tobytes()
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        with closing(sqlite3.connect(path,timeout=.05)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS layouts '
                       '(id INTEGER PRIMARY KEY, key BLOB UNIQUE, scores BLOB, digest BLOB)')
            db.execute('INSERT OR REPLACE INTO layouts(key,scores,digest) VALUES (?,?,?)',
                       (key,blob,sha256(key+blob).digest()))
            # At most 4,096 completed screens, each at most 144 binary64 scores.
            db.execute('DELETE FROM layouts WHERE id < '
                       '(SELECT id FROM layouts ORDER BY id DESC LIMIT 1 OFFSET 4095)')
    except (OSError,sqlite3.Error):
        pass

"""Small per-machine index of completed, exact native Zimtohrli comparisons."""
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
import sqlite3
import sys


_MAX_RESULTS = 4096


def database_path():
    root = os.environ.get('MODMAGIC_CACHE_DIR')
    if root:
        return Path(root) / 'zimtohrli.sqlite3'
    if sys.platform == 'win32' and os.environ.get('LOCALAPPDATA'):
        return Path(os.environ['LOCALAPPDATA']) / 'ModMagic' / 'Cache' / 'zimtohrli.sqlite3'
    root = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    return root / 'modmagic' / 'zimtohrli.sqlite3'


@lru_cache(maxsize=2)
def scorer_signature(library_path):
    """Fingerprint the analyzer, its parameters, DTW rules and optional kernels."""
    path = Path(library_path)
    try:
        binary = path.read_bytes()
    except OSError:
        return None
    hardware = (sys.platform, platform.machine(),
                os.environ.get('PROCESSOR_IDENTIFIER') or platform.processor())
    digest = sha256(repr(hardware).encode())
    digest.update(binary)
    if path.stem == 'zimtohrli_certified':
        try:
            digest.update(path.with_name('bounds.ptx').read_bytes())
        except OSError:
            digest.update(b'no GPU kernel')
    return digest.digest()


def lookup(path, key):
    try:
        if path.is_file():
            with closing(sqlite3.connect(path, timeout=.05)) as db:
                row = db.execute('SELECT distance FROM scores WHERE key = ?', (key,)).fetchone()
                if row and isinstance(row[0], (int, float)) and 0 <= row[0] <= 1:
                    return row[0]
    except (OSError, sqlite3.Error):
        pass  # A missing, read-only, busy or damaged index cannot block encoding.
    return None


def store(path, key, distance):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=.05)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS scores '
                       '(id INTEGER PRIMARY KEY, key BLOB UNIQUE NOT NULL, distance REAL NOT NULL)')
            db.execute('INSERT OR IGNORE INTO scores(key, distance) VALUES (?, ?)', (key, distance))
            db.execute('DELETE FROM scores WHERE id < '
                       '(SELECT id FROM scores ORDER BY id DESC LIMIT 1 OFFSET ?)', (_MAX_RESULTS - 1,))
    except (OSError, sqlite3.Error):
        pass

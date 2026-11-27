"""Measure an Encore visualization build in the bundled Stella core."""
from collections import Counter
from contextlib import closing, ExitStack
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

from .distance_cache import database_path
from .progress import report
from .stella_original import LIBRARY, _console


@lru_cache(maxsize=1)
def verifier_identity():
    digest=sha256()
    for path in (LIBRARY,Path(__file__),Path(__file__).with_name('stella_original.py')):
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _cached_proof(key, proof=None):
    """Share complete results between the Optimize worker and subsequent exports."""
    path=database_path().with_name('encore-timing.sqlite3')
    try:
        if proof is None and not path.is_file():
            return None
        path.parent.mkdir(parents=True,exist_ok=True)
        with closing(sqlite3.connect(path,timeout=.1)) as db:
            if proof is None:
                row=db.execute('SELECT receipt, checksum FROM timing WHERE id=?',(key,)).fetchone()
                if row and sha256(key+row[0]).digest()==row[1]:
                    return json.loads(row[0])
            else:
                data=json.dumps(proof,sort_keys=True,allow_nan=False).encode()
                db.execute('CREATE TABLE IF NOT EXISTS timing (id BLOB PRIMARY KEY, receipt BLOB, checksum BLOB)')
                db.execute('INSERT OR REPLACE INTO timing VALUES(?,?,?)',(key,data,sha256(key+data).digest()))
                db.commit()
    except (OSError,sqlite3.Error,ValueError,TypeError):
        pass
    return None


def check_encore(path, bank, symbols, tracker_frames, samples_per_frame, progress=None, *, fail_fast=False,
                 direct_sd=False, measure_dac=False):
    path, bank = Path(path), Path(bank)
    identity=dict(image_sha256=sha256(path.read_bytes()).hexdigest(),bank_sha256=sha256(bank.read_bytes()).hexdigest(),
                  tracker_frames=tracker_frames,samples_per_frame=samples_per_frame,
                  media_path='direct_sd' if direct_sd else 'staged')
    if sys.platform != 'win32' or ct.sizeof(ct.c_void_p) != 8 or not LIBRARY.is_file():
        return dict(identity,status='Timing measurement unavailable on this host')
    if (set(symbols)!={'played','ticks','underflows'} or
            any(type(addr) is not int or addr%4 or not 0x40000810<=addr<=0x40001dfc for addr in symbols.values()) or
            len(set(symbols.values()))!=3):
        return dict(identity,status='Timing measurement unavailable: missing or invalid ARM counter addresses')
    if type(tracker_frames) is not int or tracker_frames<=0 or samples_per_frame not in (131,262,524):
        raise ValueError('A timing check requires a positive tracker frame count and a supported playback rate.')
    identity['verifier_sha256']=verifier_identity()
    if measure_dac: identity['measure_dac_intervals']=True
    key=sha256(json.dumps([identity,symbols,fail_fast,bank.name.upper() if direct_sd else None],
                          sort_keys=True).encode()).digest()
    cached=_cached_proof(key)
    if cached is not None:
        report(progress,1,'Reused exact Encore player and bank timing measurement')
        return dict(cached,reused=True)
    with ExitStack() as stack:
        if direct_sd:
            from .encore_arm.verification_disk import write_test_card
            card=Path(stack.enter_context(tempfile.TemporaryDirectory()))/'encore.img'
            write_test_card(card,bank)
            console=_console(path,disk=card)
        else:
            console=_console(path,bank=bank)
        api,errors=stack.enter_context(console)
        address = api('encore_arm_ram', ct.c_void_p)()
        if not address:
            return dict(identity,status='Stella did not expose ARM RAM')
        played, ticks, underflows = (ct.c_uint32.from_address(address+symbols[name]-0x40000000)
                                    for name in ('played', 'ticks', 'underflows'))
        run = api('retro_run', None)
        overlap = api('encore_overlap_stat', ct.c_int64, ct.c_int, ct.c_int)
        stat = api('encore_stat',ct.c_uint64,ct.c_int,ct.c_int)
        expected = tracker_frames * samples_per_frame
        if expected >= 2**32:
            return dict(identity,status='Song exceeds the counters available in Stella')
        fields = Counter()
        previous = None
        wire=api('encore_wire',ct.c_bool,ct.c_char_p) if measure_dac else None
        for field in range(tracker_frames + 180):
            run()
            if errors:
                raise errors[0]
            if played.value:
                if wire and previous is None:
                    if not wire(b'NUL'): raise OSError('Cannot start the DAC interval counter.')
                    stack.callback(wire,None)
                if previous is not None:
                    fields[(ticks.value-previous) & 0xffffffff] += 1
                previous=ticks.value
            if field % 64 == 0:
                message='Checking direct-SD bus timing in Stella' if direct_sd else 'Checking Encore playback in Stella'
                fraction=min(.99, played.value/max(1, expected))
                report(progress, fraction, f'{message} · {fraction:.0%} of this replay')
            if (played.value>=expected and fields) or (fail_fast and
                    (underflows.value or fields.keys()-{262} or overlap(1,0) or overlap(3,0)<0)):
                break
        early_accesses, guard = overlap(1,0), overlap(3,0)
        passed = (played.value >= expected and not underflows.value and set(fields)=={262}
                  and not early_accesses and guard>=0)
        if direct_sd:
            passed=passed and stat(1,17)>0
        proof=dict(identity,status='Measured',passed=passed,played_samples=played.value,expected_samples=expected,
                   completed_song=played.value>=expected,audio_underruns=underflows.value,
                   field_scanlines={str(k):v for k,v in sorted(fields.items())},
                   staged_bank_bytes_read=stat(0,2),external_sd_commands=sum(stat(1,i) for i in range(64)),
                   early_bus_accesses=early_accesses,min_guarded_6507_cycles=guard)
        if wire:
            clock=api('encore_wire_clock',ct.c_uint64,ct.c_int)
            intervals={i:n for i in range(1024) if (n:=clock(i))}
            proof['dac_interval_color_clocks']={str(i):n for i,n in intervals.items()}
            proof['passed'] &= set(intervals)=={262*228//samples_per_frame}
    _cached_proof(key,proof)
    return proof


def check_encore_media(path, bank, symbols, frames, spf, details, progress=None, *, fail_fast=False):
    dac={'measure_dac':True} if details.get('lower_scene') else {}
    staged=check_encore(path,bank,symbols,frames,spf,progress,fail_fast=fail_fast,**dac)
    if fail_fast and staged.get('passed') is False:
        report(progress,None,'Staged timing failed; ending this candidate')
        return staged
    if details.get('lower_scene') or spf==524 and (details.get('custom_playfield') or
                     (details.get('event_format') in ('channel-lz-v3','grain-span','inline-span') and details.get('event_storage')=='bank')):
        # Direct SD executes FAT sector lookups inside the LZ decoder. The
        # staged verifier serves those bytes from a different code path.
        try:
            direct=check_encore(path,bank,symbols,frames,spf,progress,fail_fast=fail_fast,direct_sd=True,**dac)
        except (OSError,RuntimeError,ValueError) as exc:
            direct=dict(status=f'Direct-SD measurement unavailable: {exc}')
        return dict(staged,direct_sd=direct)
    return staged

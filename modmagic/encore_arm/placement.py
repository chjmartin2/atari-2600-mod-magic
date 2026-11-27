"""Select local instrument sectors and score storage for a direct-SD 2x player."""
from collections import Counter, defaultdict
from itertools import combinations
import os
from pathlib import Path
import re
import subprocess
import tempfile

from ..progress import report
from .build import FIRMWARE, find_zig
from .pack import PAGE, PLAYER_IMAGE_BYTES, EncoreCapacityError, _array, pack_tracker


def write_pages(pack, bank, sectors):
    mapping = bytearray(1024)
    data = bytearray()
    for index, sector in enumerate(sectors, 1):
        mapping[sector] = index
        data.extend(bank[sector*PAGE:(sector+1)*PAGE])
    header = '#define ENCORE_PAGE_MAP 1\n' + _array('local_page', mapping) + _array('hot_data', data)
    (pack/'hot.h').write_text(header, encoding='ascii')


def estimate(values):
    misses, minimum, first, reads, score_reads, minimum_at = values
    return dict(missed_pairs=misses, minimum_buffer_samples=minimum,
                first_missed_sample=first if misses else None, instrument_sector_reads=reads,
                score_sector_reads=score_reads, minimum_at_sample=minimum_at)


def rank(plan):
    nominal, slow = plan['nominal'], plan['slow_card']
    return (nominal['missed_pairs'], slow['missed_pairs'], -slow['minimum_buffer_samples'],
            -nominal['minimum_buffer_samples'], nominal['instrument_sector_reads']+nominal['score_sector_reads'])


class ReplayInterrupted(RuntimeError):
    """Windows stopped a placement helper before it produced a complete trace."""


def replay_output(args):
    """Run the placement simulation without attaching a console to the desktop app."""
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    for attempt in range(2):
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.PIPE, creationflags=flags)
        except subprocess.CalledProcessError as error:
            interrupted = os.name == 'nt' and error.returncode & 0xffffffff == 0xc000013a
            if interrupted and attempt == 0:
                continue
            if interrupted:
                raise ReplayInterrupted('Windows interrupted the Encore sector replay twice. '
                                   'The cartridge timing check did not complete.') from error
            detail = (error.stderr or '').strip() or f'exit code {error.returncode}'
            raise RuntimeError(f'Encore sector replay failed ({args[3]}): {detail}') from error


def plans(pack, media, budget, zig, embedded):
    compiler = find_zig(zig)
    runner = pack/('replay.exe' if os.name=='nt' else 'replay')
    env = dict(os.environ)
    env.setdefault('ZIG_GLOBAL_CACHE_DIR', str(Path(os.environ.get('LOCALAPPDATA', tempfile.gettempdir()))/'ModMagic/ZigCache'))
    env.setdefault('ZIG_LOCAL_CACHE_DIR', str(pack/'zig-cache'))
    subprocess.run([compiler,'cc','-O2','-DENCORE_RATE=4','-I',pack,'-I',FIRMWARE,
                    Path(__file__).with_name('placement_replay.c'),'-o',runner],env=env,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    text = replay_output([runner,media,str(min(64, budget//PAGE)),str(int(embedded))])
    paths = defaultdict(list)
    candidates = []
    for line in text.splitlines():
        strategy, sector, *costs = map(int,line.split())
        if sector>=0:
            paths[strategy].append(sector)
        candidates.append(dict(sectors=paths[strategy].copy(),nominal=estimate(costs[:6]),
                               slow_card=estimate(costs[6:]), search=('frequency','low_buffer')[strategy]))
    return runner, sorted(candidates,key=rank)


def refine_at_budget(runner, media, embedded, plan):
    pages = plan['sectors']
    args = [runner, media, str(len(pages)), str(int(embedded)), *map(str,pages)]
    values = list(map(int,replay_output(args).split()))
    return dict(nominal=estimate(values[:6]),slow_card=estimate(values[6:12]),
                sectors=values[12:],search='page exchanges')


def coaccess_order(bank, groups):
    """Fill each 512-byte sector with four distinct 128-byte fragments read together."""
    identity={}
    address={}
    edges=Counter()
    for group in groups:
        for tile in group:
            if tile not in address:
                start=tile*128
                address[tile]=identity.setdefault(bytes(bank[start:start+128]),tile)
        unique=sorted({address[tile] for tile in group})
        edges.update(combinations(unique,2))
    neighbors=defaultdict(dict)
    for (left,right),weight in edges.items():
        neighbors[left][right]=neighbors[right][left]=weight
    pairs=iter(edges.most_common())
    pending=dict.fromkeys(identity.values())
    order=[]
    while pending:
        sector=[]
        for (left,right),_ in pairs:
            if left in pending and right in pending:
                sector.extend((left,right))
                del pending[left],pending[right]
                break
        while len(sector)<4 and pending:
            scores=Counter()
            for tile in sector:
                scores.update({other:n for other,n in neighbors[tile].items() if other in pending})
            tile=max(scores,key=scores.get) if scores else next(iter(pending))
            del pending[tile]
            sector.append(tile)
        order.extend(sector)
    return order


def fragment_layouts(runner, media, bank, depth):
    if depth < 2:
        order = list(map(int, replay_output([runner, media, '0', 'tiles']).split()))
        return [('playback-ordered 128-byte fragments', order)]
    # Each group preserves the first access to each tile within its mix block.
    # Repeated identical groups cannot introduce a tile for the first time.
    first_seen = {}
    def groups():
        for line in replay_output([runner, media, '0', 'groups']).splitlines():
            group = tuple(map(int, line.split()))
            first_seen.update(dict.fromkeys(group))
            yield group
    grouped = coaccess_order(bank, groups())
    order = list(first_seen)
    layouts = [('playback-ordered 128-byte fragments', order)]
    if grouped and grouped != order:
        layouts.append(('co-access grouped 128-byte fragments', grouped))
    return layouts


def select_placement(fit, master, pack, progress, *, tile_order=None,slice_ticks=None,
                     layout_name=None):
    from .build import build_player
    winner = None
    compared = []
    timing_flags={} if slice_ticks is None else {'slice_ticks':slice_ticks}
    for embed in (False,True):
        details = pack_tracker(master,pack,fit.bank_name,hot_bytes=0,progress=progress,
                               appearance=fit.appearance,allow_source_led_filter=True,embed_score=embed,
                               tile_order=tile_order)
        if layout_name:
            details['sample_layout']=layout_name
        embedded = details['event_storage']=='embedded'
        media = pack/details['bank']
        bank = media.read_bytes()
        budget = fit.cache_budget
        write_pages(pack, bank, [])
        report(progress,None,f'Replaying direct-SD playback with {details["event_storage"]} score')
        runner,candidates = plans(pack,media,budget,fit.zig,embedded)
        while budget>=0:
            plan = next(p for p in candidates if len(p['sectors'])*PAGE<=budget)
            write_pages(pack,bank,plan['sectors'])
            size = len(plan['sectors'])*PAGE
            try:
                player = pack/'player.cu'
                build_player(pack,player,fit.count,zig=fit.zig,metrics=details,**timing_flags)
            except RuntimeError as exc:
                overflow = re.search(r"region ['`]?PROGRAM['`]?:?\s+overflowed by (\d+) bytes",str(exc),re.I)
                if overflow:
                    budget=(size-max(1,int(overflow[1])))//PAGE*PAGE
                    continue
                if 'CDFJ main stack reservation exceeded' in str(exc) or re.search(
                        r"region ['`]?(USER_RAM|ARM_GAP|TABLES)['`]?:?\s+overflowed",str(exc),re.I):
                    compared.append(dict(score=details['event_storage'],status='exceeds memory layout'))
                    break
                raise
            program=player.read_bytes()
            if plan['sectors'] and plan['slow_card']['missed_pairs']:
                report(progress,None,'Testing sector exchanges at the linked flash budget')
                trial=refine_at_budget(runner,media,embedded,plan)
                if rank(trial)<rank(plan):
                    write_pages(pack,bank,trial['sectors'])
                    metrics=dict(details)
                    try:
                        build_player(pack,player,fit.count,zig=fit.zig,metrics=metrics,**timing_flags)
                    except RuntimeError as exc:
                        if 'overflowed' not in str(exc):
                            raise
                    else:
                        details,plan,program=metrics,trial,player.read_bytes()
            comparison = replay_output(
                [runner, media, '0', str(int(embedded)), 'compare', *map(str, plan['sectors'])])
            plan['stella_sd_estimate'] = estimate(list(map(int, comparison.split())))
            details.update(hot_bytes=size,placement=plan)
            if slice_ticks is not None:
                details['player_slice_ticks']=slice_ticks
            plan['no_local_instrument_pages']=next(item['nominal'] for item in candidates if not item['sectors'])
            compared.append(dict(score=details['event_storage'],sample_layout=details['sample_layout'],
                                 local_bytes=size,nominal=plan['nominal'],
                                 slow_card=plan['slow_card']))
            if winner is None or rank(plan)<rank(winner[0]['placement']):
                winner=(details,program,bank)
            break
        else:
            compared.append(dict(score=details['event_storage'],status='exceeds program flash'))
        if embedded:
            break
        if details['score_total_bytes']>PLAYER_IMAGE_BYTES:
            compared.append(dict(score='embedded',status='score exceeds entire player image'))
            break
    if tile_order is None and (winner is None or winner[0]['placement']['slow_card']['missed_pairs']):
        report(progress,None,'Splitting instruments into lossless fragments in playback order')
        try:
            layouts = fragment_layouts(runner, media, bank, master.report.get('settings',{}).get('trace_depth',0))
        except ReplayInterrupted as error:
            if winner is None:
                raise
            compared.append(dict(sample_layout='fragment search', status=str(error)))
            report(progress,None,'Fragment search interrupted; checking the previously linked layout')
            layouts = []
        for label,sequence in layouts:
            report(progress,None,f'Testing {label}')
            try:
                split=select_placement(fit,master,pack,progress,tile_order=sequence,
                                       slice_ticks=slice_ticks,layout_name=label)
            except EncoreCapacityError:
                compared.append(dict(sample_layout=label,status='exceeds memory layout'))
                continue
            compared.extend(split[0]['placement']['comparisons'])
            if winner is None or rank(split[0]['placement']) < rank(winner[0]['placement']):
                winner=split
    if winner is None:
        raise EncoreCapacityError('No sector-map layout fits the physical Encore image.')
    winner[0]['placement'].update(comparisons=compared, model='direct-SD 31.4 kHz scanline estimate',
                                  nominal_sector_slots=69.484375,slow_sector_slots=71.25,
                                  sample_block=16,buffer_samples=1024,score_fetch_cost_calibrated=bool(winner[0]['note_id_bytes']))
    return winner

"""Encore direct-SD buffer estimates and static 6507 steady-state deadlines."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import os

from ..audio import FPS
from ..progress import report
from .gallery_kernel import assemble
from .kernel import riot_driver


@lru_cache(maxsize=1)
def gallery_driver():
    driver = Path(__file__).resolve().parents[2] / 'cdfjplus-driver.bin'
    return riot_driver(driver.read_bytes(), gallery=True)


def trace_pair(code, handler, dispatch_cycle=13, *, split=False):
    """Count a gallery dispatch through its ROM and RIOT segments, including WSYNC."""
    # At P10 both DAC registers have been written. A three-cycle RIOT JMP
    # enters the FASTJUMP, which takes three cycles to select the handler.
    clock = dispatch_cycle
    pc = handler if split else 0xf500
    counter = 0
    accumulator = 0
    # Bootstrap LDA abs,X / STA $80,X copies this head into RIOT RAM.
    copy = code.index(bytes.fromhex('95 80 ca 10 f8'))
    ram_source = int.from_bytes(code[copy-2:copy], 'little') - 0xf400
    cycles = {0xa9:2, 0xa2:2, 0xa0:2, 0xea:2, 0x86:3, 0x84:3, 0x85:3,
              0xa5:3, 0x4a:2, 0xaa:2, 0x69:2, 0x24:3, 0x0a:2, 0x8d:4, 0x4c:3, 0xa4:3, 0x8c:4, 0xa8:2, 0x2a:2, 0xe6:5, 0xd0:2}
    single = {0xea, 0x4a, 0xaa, 0x0a, 0x2a, 0xa8}
    dac = {25: [], 26: []}
    callback = None
    window = None
    for _ in range(2500):
        if callback is not None and pc>=0xf400 and window is None:
            window = clock-callback
        offset = pc-0xf400 if pc>=0xf400 else ram_source+pc-0x4080
        op = code[offset]
        clock += cycles[op]
        if op == 0x4c:
            pc = int.from_bytes(code[offset+1:offset+3], 'little')
            if pc == 0:
                if split:
                    return clock, dac, window
                pc = handler
            if pc == 0xf500 and not split:
                return clock, dac, clock-callback
            continue
        if op == 0xa9:
            accumulator = code[offset+1]
        if op == 0x85 and code[offset+1] == 0xfe:
            counter = accumulator
        if op == 0xe6:
            counter = (counter+1)&255
        if op == 0xd0 and counter:
            target = pc+2+int.from_bytes(code[offset+1:offset+2], 'little', signed=True)
            clock += 1 + ((pc+2)>>8 != target>>8)
            pc = target
            continue
        if op in (0x85, 0x86, 0x84):
            reg = code[offset+1]
            if reg in dac:
                dac[reg].append(clock)
            if reg == 2:
                clock = (clock//76+1)*76
        if op == 0x8d and code[offset+1:offset+3] == b'\xf3\x1f':
            callback = clock
        pc += 1 if op in single else 3 if op in (0x8d,0x8c) else 2
    raise ValueError('Gallery handler did not return to its dispatch point')


def kernel_deadlines(image, spf):
    if spf != 524 or len(image)!=32768 or image[:2048]!=gallery_driver():
        return None
    linked = image[0xc00:0x17f4]
    from .grid_kernel import assemble_grid
    from .wide_gallery import assemble as wide
    candidates = []
    for row_reflection in (False, True):
        code, handlers = assemble(linked[24], bool(linked[28]), row_reflection=row_reflection)
        candidates.append((code, handlers, 13))
    code, handlers = assemble_grid(linked[24])
    candidates.append((code, handlers, 27))
    for title in (True, False):
        code, table = wide(linked[20], title)
        candidates.append((code, sorted({row[0] for row in table}), 13))
    echo, targets = assemble(linked[24], bool(linked[28]), separate_masks=True)
    if linked.startswith(echo):
        # The full dispatch enters at P23; the sparse update enters at P13.
        paths = [trace_pair(echo, addr, 23 if index<6 else 13, split=True)
                 for index,addr in enumerate(targets) if addr]
        return dict(passed=all(end in (165,175) and dac[25]==[45,83,121,159]
                               and dac[26]==[48,86,124,162] for end,dac,_ in paths),
                    handlers=len(paths), dac_write_cycles=paths[0][1],
                    callback_to_rom_cycles=min(path[2] for path in paths))
    for code, handlers, dispatch in candidates:
        if not linked.startswith(code):
            continue
        paths = [trace_pair(code, handler, dispatch) for handler in handlers]
        def on_time(path):
            end, writes, _ = path
            return (end>dispatch and (end-dispatch)%152==0 and
                    all(writes[reg]==list(range(first,end,38)) for reg,first in [(25,45),(26,48)]))
        return dict(passed=all(on_time(path) for path in paths), handlers=len(paths),
                    dac_write_cycles=paths[0][1], callback_to_rom_cycles=min(path[2] for path in paths))
    return None


def analyze(image, bank, details, frames, spf):
    identity = dict(image_sha256=sha256(image).hexdigest(), bank_sha256=sha256(bank).hexdigest(),
                    tracker_frames=frames, samples_per_frame=spf, method='standalone-v1')
    for field,actual in [('bank_sha256',identity['bank_sha256']),('player_sha256',identity['image_sha256'])]:
        if details.get(field,actual)!=actual:
            return dict(identity,status='Timing failed: cartridge files differ from the build report',passed=False)
    kernel = kernel_deadlines(image,spf)
    plan = details.get('placement',{}) if spf==524 else {}
    estimates = {}
    for name in ('nominal','slow_card','stella_sd_estimate'):
        if name in plan:
            estimate = dict(plan[name])
            for key in ('minimum_at','first_missed'):
                sample = estimate.get(key+'_sample')
                if sample is not None:
                    estimate[key+'_seconds'] = sample/(spf*FPS)
            estimates[name] = estimate
    failed = any(estimates[k]['missed_pairs'] for k in ('nominal','slow_card') if k in estimates) or (kernel and not kernel['passed'])
    status = 'Timing unverified: no calibrated model for this configuration'
    if 'nominal' in estimates and 'slow_card' in estimates:
        status = 'Direct-SD buffer model passed; ARM bus margin unverified'
    if failed:
        status = 'Standalone timing model predicts a missed deadline'
    return dict(identity, raster=kernel, buffer=estimates, passed=False if failed else None,
                status=status)


def preflight(player, bank, symbols, frames, spf, details, progress=None, *, fail_fast=False):
    model = analyze(Path(player).read_bytes(), Path(bank).read_bytes(), details, frames, spf)
    report(progress,None,model['status'])
    if 'raster' not in model or os.environ.get('MODMAGIC_TIMING','auto').lower()=='standalone':
        return model
    from ..stella_original import LIBRARY
    if not LIBRARY.is_file():
        return model
    from ..visual_timing import check_encore_media
    try:
        measured = check_encore_media(player,bank,symbols,frames,spf,details,progress,fail_fast=fail_fast)
    except (RuntimeError,OSError,ValueError) as exc:
        return dict(model, measurement_error=str(exc))
    if measured.get('passed') is None:
        return dict(model, measurement_status=measured.get('status'))
    return dict(measured, standalone=model)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path,help='Exported Encore JSON manifest beside its CU and BIN')
    manifest = parser.parse_args().report
    details = json.loads(manifest.read_text(encoding='utf8'))
    player = manifest.with_suffix('.CU')
    if not player.is_file():
        player = manifest.parent/details['player']
    spf = details.get('samples_per_frame')
    if spf is None and details.get('frames'):
        spf, remainder = divmod(details.get('song_samples',0),details['frames'])
        if remainder or spf not in (131,262,524):
            parser.error('Build report does not specify a supported playback rate')
    result = analyze(player.read_bytes(),
                     (manifest.parent/details['bank']).read_bytes(),details,
                     details['frames'],spf)
    print(json.dumps(result,indent=2))
    raise SystemExit(1 if result['passed'] is False else 0)

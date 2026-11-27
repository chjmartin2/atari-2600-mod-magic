"""Build and compare 32 KiB ROM-wide Flexible Trace cartridges for Rhythm."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import struct

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np

from modmagic.arm_player import EVENTS, TABLE
from modmagic.convert import (
    SampleSettings, Settings, _build_rom, compile_events, plan_rom, prepare,
    render_result, save_result, write_wav,
)
from modmagic.flex_search import assign, blocks_for, refit
from modmagic.flex_trace import (
    FORMAT, ROM_SIZE, TAG, Book, WideGeometry, bytes_for_codes, decode,
    decode_blocks, read_codes, route_addresses, seed_skips,
)
from modmagic.mixed_trace import encode as select_trace24, training_for_song
from modmagic.mixer_fast import AUDIO
from modmagic.module import read_mod, sequence
from modmagic.shared_vq import layout
from modmagic.song_snr import HIGH_HZ, SongReference, band_energy, snr_db
from modmagic import trace_codec as trace24
from modmagic.trace_codec import POOL_SIZE, TRACE_FORMATS
from verify_demo import Arm


def freeze_layout(mod, timeline, settings, original, slots, bank, points, *, geometry=None, skips=None):
    geometry = geometry or WideGeometry(ROM_SIZE, points, 3)
    descriptor = Book(geometry, b'', seed_skips(geometry) if skips is None else skips)
    prepared = list(original[0])
    options = list(original[4])
    for sid in slots:
        pcm = prepare(mod.samples[sid-1], replace(options[sid-1], codec='pcm', bits=8), settings.filter)
        length = geometry.stream_size(len(pcm.pcm))
        marker = bytes((254, sid, 252))
        prepared[sid] = replace(pcm, packed=marker + bytes(length-3), bits=FORMAT, trace_book=descriptor)
        options[sid-1] = replace(options[sid-1], codec='traceflexwide', trace_width=3, trace_points=points)
    stream, events, frames = compile_events(timeline, prepared, settings)
    shared = layout(prepared, len(stream), waveform_bank=bank)
    plan = (prepared, stream, events, frames, options, [], shared.end)
    frozen = _build_rom(mod, timeline, settings, plan, shared=shared)
    return frozen, plan, shared, descriptor


def source_regions(frozen, plan, shared, slots, bank, all_wide):
    regions = np.full(ROM_SIZE, 'program/tables/fill', dtype='<U24')
    regions[EVENTS:EVENTS+len(plan[1])] = 'song events'
    regions[TABLE:TABLE+32*16] = 'excluded'
    for book,address in shared.books.items():
        regions[address:address+len(book)] = 'codebook'
    for book,address in shared.flex_descriptors.items():
        regions[address:address+book.geometry.descriptor_size] = 'excluded'
    payload_size = {address:len(data) for address,data in shared.blobs}
    for sid,(address,_) in enumerate(shared.pointers):
        if sid not in slots and not all_wide and sid and frozen.prepared[sid].bits in (4,8):
            regions[address:address+payload_size[address]] = 'fixed PCM'
    for sid,(address,_) in enumerate(shared.pointers):
        if sid in slots or all_wide or not sid or frozen.prepared[sid].bits not in (4,8):
            regions[address:address+payload_size[address]] = 'excluded'
    bank_address = next(address for data,address in shared.books.items() if data.startswith(bank))
    pool_only = np.zeros(ROM_SIZE, dtype=bool)
    pool_only[bank_address:bank_address+len(bank)] = True
    assert not np.any(pool_only & (regions == 'excluded'))
    return regions, pool_only


def encode(frozen, plan, shared, descriptor, slots, regions, permitted, paths, control=None):
    geometry = descriptor.geometry
    book = replace(descriptor, pool=frozen.rom)
    prepared = list(frozen.prepared)
    patches = {}
    usage = Counter()
    codes_by_slot = {}
    for number,sid in enumerate(slots, 1):
        sample = prepared[sid]
        target, weights = blocks_for(sample.pcm.astype(np.int8).tobytes(), geometry)
        codes = assign(book, target, weights, paths, eligible=permitted)
        if control is not None:
            # Keep the matched pool-only candidate if beam pruning displaced it.
            fallback = control[sid]
            loss = np.sum(weights*(decode_blocks(book,codes)-target)**2, axis=1)
            old_loss = np.sum(weights*(decode_blocks(book,fallback)-target)**2, axis=1)
            codes = np.where(old_loss<loss, fallback, codes)
        addresses = route_addresses(geometry, descriptor.skips, codes)
        if not np.all(permitted[addresses]):
            raise ValueError(f'Instrument {sid} references an ineligible ROM address.')
        played_order = np.where((codes >> geometry.mode_shift == geometry.reverse_mode)[:,None],
                                addresses[:,::-1], addresses)
        source,count = np.unique(regions[played_order.ravel()[:len(sample.pcm)]], return_counts=True)
        usage.update(dict(zip(source.tolist(),count.tolist())))
        selectors = bytes_for_codes(geometry, codes)
        address,_ = shared.pointers[sid]
        assert address not in patches and len(selectors) == len(sample.packed)
        patches[address] = selectors
        prepared[sid] = replace(sample, pcm=decode(book, selectors, len(sample.pcm)), packed=selectors)
        codes_by_slot[sid] = codes
        print(f'  Encoded {number}/{len(slots)} instruments', flush=True)
    patched_layout = replace(shared, blobs=[(address,patches.get(address,data)) for address,data in shared.blobs])
    return (prepared,*plan[1:]), patched_layout, codes_by_slot, dict(usage)


def verify_final(result, frozen, slots, permitted, callbacks, pcm):
    final_bytes = np.frombuffer(result.rom, np.uint8)
    assert np.array_equal(final_bytes[permitted],np.frombuffer(frozen.rom,np.uint8)[permitted])
    for sid in slots:
        address, length, _, tagged = struct.unpack_from('<4I',result.rom,TABLE+16*sid)
        sample = result.prepared[sid]
        descriptor = sample.trace_book
        desc_address = tagged & ~TAG
        assert tagged & TAG == TAG and length >> 16 == len(sample.pcm)
        assert result.rom[desc_address:desc_address+descriptor.geometry.descriptor_size] == descriptor.descriptor(0)
        selectors = result.rom[address:address+len(sample.packed)]
        codes = read_codes(descriptor.geometry,selectors)
        assert np.all(permitted[route_addresses(descriptor.geometry,descriptor.skips,codes)])
        rebuilt = decode(replace(descriptor,pool=result.rom),selectors,len(sample.pcm))
        np.testing.assert_array_equal(rebuilt,sample.pcm)
    arm = Arm(result.rom)
    arm.run()
    peak = 0
    for i in range(min(callbacks,len(pcm))):
        peak = max(peak,arm.run())
        assert (arm.read(AUDIO,1)-8)*3500 == int(pcm[i]), f'ARM differs at sample {i}'
    return peak


def shared_trace_members(prepared,shared,bank_mask):
    base = int(np.flatnonzero(bank_mask)[0])
    return [sid for sid,sample in enumerate(prepared)
            if sample.bits in TRACE_FORMATS and shared.pointers[sid][1] & ~TAG == base]


def trace_target(mod,settings,options,sid):
    return prepare(mod.samples[sid-1],replace(options[sid-1],codec='pcm',bits=8),settings.filter)


def refit_bank(mod,settings,frozen,descriptor,slots,codes,bank_mask,ordinary_slots):
    book = replace(descriptor,pool=frozen.rom)
    training = []
    for sid in slots:
        raw = frozen.prepared[sid].pcm.astype(np.int8).tobytes()
        target, weights = blocks_for(raw,descriptor.geometry)
        priority = frozen.sample_settings[sid-1].priority
        training.append((book,codes[sid],target,weights*priority))
    base = int(np.flatnonzero(bank_mask)[0])
    ordinary = []
    geometry = trace24.BLOCK
    for sid in ordinary_slots:
        sample = frozen.prepared[sid]
        if sample.bits != trace24.TRANSFORM_FORMAT:
            raise ValueError('Joint training currently supports ordinary transformed Trace24.')
        values = trace_target(mod,settings,frozen.sample_settings,sid).pcm
        width = (-len(values)) % geometry
        x = np.pad(values,(0,width)).reshape(-1,geometry).astype(float)
        w = (np.arange(x.size).reshape(x.shape)<len(values))*frozen.sample_settings[sid-1].priority
        raw = np.frombuffer(sample.packed[trace24.TRANSFORM_HEADER:],np.uint8).reshape(-1,3)
        selectors = raw.astype(np.int32) @ [1,256,65536]
        skips = np.frombuffer(sample.packed,'<u2',count=24,offset=POOL_SIZE).reshape(3,8)
        menu = np.frombuffer(sample.packed,np.int8,count=64,offset=trace24.HEADER).reshape(16,4)
        modes = selectors >> 20
        reverse = modes == trace24.REVERSE_MODE
        x[reverse] = x[reverse,::-1]
        w[reverse] = w[reverse,::-1]
        ordinary.append((base+trace24.addresses(selectors,skips),x,w,np.repeat(menu[modes],trace24.RUN,axis=1)))
    refitted = np.frombuffer(refit(frozen.rom,training,extra=ordinary),np.uint8)
    return refitted[bank_mask].tobytes()


def update_trace24(mod,settings,original,members,bank):
    prepared = list(original[0])
    for sid in members:
        old = prepared[sid]
        header = bank+old.packed[POOL_SIZE:trace24.TRANSFORM_HEADER]
        target = trace_target(mod,settings,original[4],sid)
        selectors = select_trace24(header,target.packed,old.bits)
        packed = header+selectors
        prepared[sid] = replace(old,packed=packed,pcm=trace24.decode(packed,len(target.pcm),transformed=True))
    return prepared,*original[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(
        'exports/Rhythm-SNR-Objectives/Rhythm_is_a_dancer-SNR-Full.modmagic.json'))
    parser.add_argument('--output',type=Path,default=Path('exports/Rhythm-FlexWideTrace'))
    parser.add_argument('--points',type=int,default=192)
    parser.add_argument('--paths',type=int,default=32)
    parser.add_argument('--callbacks',type=int,default=4192)
    parser.add_argument('--refit',action='store_true',help='Also refit the book from every instrument that shares it.')
    parser.add_argument('--shared-only',action='store_true',help='Test ordinary and wide Trace sharing one bank.')
    args = parser.parse_args()
    source = json.loads(args.project.read_text(encoding='utf8'))
    settings = Settings(**source['settings'])
    mod = read_mod(source['source'])
    timeline = sequence(mod)
    options = [SampleSettings(**item) for item in source['samples']]
    original = plan_rom(mod,timeline,settings,options)
    used = sorted({v.sample for _,voices in timeline.ticks for v in voices if v.sample})
    _, training, *_ = training_for_song(mod,settings.trace_source)
    bank = training[:POOL_SIZE]
    reference = SongReference(mod,timeline,settings)
    high_band = (HIGH_HZ,reference.rate/2)
    high_signal = band_energy(reference.values,reference.rate,*high_band)
    args.output.mkdir(exist_ok=True,parents=True)
    comparison = {
        'starting_project':str(args.project),'dither':settings.output_dither,
        'selector_bytes':3,'points_per_slice':args.points,'search_paths':args.paths,'builds':{},
    }
    if args.refit:
        comparison['refit_training'] = 'All Trace24 and FlexWideTrace instruments that share the waveform bank.'

    trace_slots = [sid for sid in used if original[0][sid].bits in TRACE_FORMATS]
    cases = [('Shared',trace_slots[1::2])] if args.shared_only else [('AllWide',used),('Mixed',trace_slots)]
    for label,slots in cases:
        frozen,plan,shared,descriptor = freeze_layout(mod,timeline,settings,original,slots,bank,args.points)
        regions,pool_only = source_regions(frozen,plan,shared,slots,bank,label=='AllWide')
        ordinary = shared_trace_members(frozen.prepared,shared,pool_only)
        control = None
        scopes = ('Codebook','ROM','Refit') if args.refit else ('Codebook','ROM')
        for scope in scopes:
            if scope=='Refit':
                updated = refit_bank(mod,settings,frozen,descriptor,slots,codes,pool_only,ordinary)
                updated_plan = update_trace24(mod,settings,original,ordinary,updated)
                retrained = freeze_layout(mod,timeline,settings,updated_plan,slots,updated,args.points)
                new_frozen,_,new_shared,_ = retrained
                new_regions,new_pool = source_regions(new_frozen,retrained[1],new_shared,slots,updated,label=='AllWide')
                assert shared_trace_members(new_frozen.prepared,new_shared,new_pool) == ordinary
                changed_layout = not np.array_equal(regions,new_regions) or not np.array_equal(pool_only,new_pool)
                regions,pool_only = new_regions,new_pool
                frozen,plan,shared,descriptor = retrained
                control = None if changed_layout else codes
            permitted = pool_only if scope=='Codebook' else regions!='excluded'
            name = f'Rhythm-{label}-{scope}'
            print(f'{name}: {shared.end:,} bytes, {int(permitted.sum()):,} eligible waveform bytes',flush=True)
            final_plan,final_layout,codes,usage = encode(
                frozen,plan,shared,descriptor,slots,regions,permitted,args.paths,control)
            if scope=='Codebook':
                control = codes
            result = _build_rom(mod,timeline,settings,final_plan,shared=final_layout)
            pcm = render_result(result)
            peak = verify_final(result,frozen,slots,permitted,args.callbacks,pcm)
            scores = reference.scores(pcm)
            scores['high_band_snr_db'] = snr_db(high_signal,band_energy(reference.error(pcm),reference.rate,*high_band))
            stats = dict(used_bytes=shared.end,wide_instruments=len(slots),eligible_bytes=int(permitted.sum()),
                         ordinary_trace_sharing_bank=ordinary,wide_slots=slots,
                         source_points=usage,arm_callbacks=min(args.callbacks,len(pcm)),
                         peak_arm_instructions=peak,**scores)
            result.report['wide_trace'] = stats
            path = args.output / (name+'.bin')
            save_result(result,path)
            write_wav(path.with_suffix('.wav'),pcm,round(reference.rate))
            comparison['builds'][name] = stats
            (args.output/'comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf8')
            print(json.dumps(stats),flush=True)


if __name__ == '__main__':
    main()

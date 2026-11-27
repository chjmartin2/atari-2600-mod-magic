"""Compare Trace24 gain-only and transform selectors with the same waveform pool."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from build_demo import ARM_ORIGIN, Thumb
from modmagic import led_filter, trace_codec as codec, trace_optimizer as opt
from modmagic.arm_player import Ops, Player
from modmagic.audio import sample_rate
from modmagic.convert import Prepared, SampleSettings, Settings, prepare, save_result, write_wav
from modmagic.module import read_mod, sequence
from modmagic.shared_vq import build_prepared, compile_shared_events
from validation.build_shared_vq import verify, verify_events
from validation.optimize_vq_codebooks import ListeningPassages, montage, preview
from validation.simulate_vq_strides import waveform_snr
from validation.trace_book_search import fit_bytes
from validation.trace_exhaustive import playback_weights
from validation.train_trace_book import NVRTC, TrainerCuda
from verify_demo import Arm


def loss(data, pool, skips, codes, transforms, extended=False):
    error = codec.decode_blocks(pool, skips, codes, transforms, extended=extended)-data.target
    edges = np.arange(codec.RUN, codec.BLOCK, codec.RUN)
    point = np.sum(data.weights*error**2, dtype=np.float64)
    joint = np.sum(np.minimum(data.weights[:, edges], data.weights[:, edges-1])*
                   (error[:, edges]-error[:, edges-1])**2, dtype=np.float64)
    return float(point+opt.JOIN_WEIGHT*joint)


def cpu_minima(data, pool, skips, transforms, extended=False):
    """Reference trellis for checking the CUDA cost with each playback mode."""
    positions = opt.START
    windows = ((positions[:, None]+codec.RUN+np.asarray(skips)[:, None]) & codec.POOL_MASK)
    results = np.full(len(data.target), np.inf)
    for mode, gains in enumerate(transforms):
        relative = np.arange(codec.RUN)
        if extended and mode == codec.DOUBLE_MODE:
            relative *= 2
        if extended and mode == codec.HALF_MODE:
            relative //= 2
        points = codec.pool_points(pool, (positions[:, None]+relative)&codec.POOL_MASK, mode, extended)
        x, w = (data.target[:, ::-1], data.weights[:, ::-1]) if mode in codec.reverse_modes(extended) else (data.target, data.weights)
        runs = [(points*gain)>>4 for gain in gains]
        costs = []
        for j, values in enumerate(runs):
            span = slice(j*codec.RUN, (j+1)*codec.RUN)
            costs.append(np.sum(w[:, None, span]*(values[None]-x[:, None, span])**2, axis=-1))
        tail = costs[-1]
        for j in (2, 1, 0):
            edge = (j+1)*codec.RUN
            target_jump = x[:, edge]-x[:, edge-1]
            importance = opt.JOIN_WEIGHT*np.minimum(w[:, edge], w[:, edge-1])
            jump = runs[j+1][windows[j], 0]-runs[j][:, -1, None]
            tail = costs[j]+np.min(tail[:, windows[j]]+importance[:, None, None]*(jump-target_jump[:, None, None])**2, axis=-1)
        results = np.minimum(results, tail.min(1))
    return results.sum()


def verify_points(pool, skips, transforms, extended=False, *, half_stride=False):
    """Exercise every point of every transform through the emitted Thumb routine."""
    rng = np.random.default_rng(262)
    codes = rng.integers(1 << 20, size=16, dtype=np.int32)+(np.arange(16, dtype=np.int32)<<20)
    if extended or half_stride:
        codes[codec.HALF_MODE] = (codec.HALF_MODE<<20) | codec.POOL_MASK
    if extended:
        codes[codec.DOUBLE_MODE] = (codec.DOUBLE_MODE<<20) | (codec.POOL_MASK-7)
    expected = codec.decode_blocks(pool, skips, codes, transforms, extended=extended,
                                   half_stride=half_stride).ravel()
    book = codec.make_book(pool.astype(np.int8).tobytes(), skips, transforms)
    base = 0x40000000
    code_address, book_address = 0x2400, 0x3000
    thumb = Thumb()
    ops = Ops(thumb)
    thumb.literal(7, base)
    ops.ld(1,7,4)
    ops.ld(3,7,3)
    Player.trace_point(thumb, True, extended, half_stride=half_stride)
    ops.st(0,7,5)
    thumb.emit(0x4770)
    rom = bytearray(32768)
    command = thumb.build()
    rom[ARM_ORIGIN:ARM_ORIGIN+len(command)] = command
    rom[book_address:book_address+len(book)] = book
    packed = codec.pack_codes(codes)
    rom[code_address:code_address+len(packed)] = packed
    arm = Arm(rom)
    arm.write(base,code_address,4)
    arm.write(base+12,book_address,4)
    for index, value in enumerate(expected):
        arm.write(base+16,index,4)
        arm.run()
        assert arm.read(base+20,4) == int(value)&0xffffffff, (index, value)
    return len(expected)


def fit(gpu, data, initial, skips, transforms, passes, label, extended=False):
    pool = initial
    codes = gpu.assign(data, pool, skips, transforms, extended=extended)
    history = [loss(data, pool, skips, codes, transforms, extended)]
    for turn in range(passes):
        proposal = fit_bytes(data, pool, skips, codes, transforms, extended=extended)
        assert loss(data, proposal, skips, codes, transforms, extended) <= history[-1]+1e-7
        reassigned = gpu.assign(data, proposal, skips, transforms, extended=extended)
        score = loss(data, proposal, skips, reassigned, transforms, extended)
        assert score <= history[-1]+1e-7
        history.append(score)
        pool, codes = proposal, reassigned
        if (turn+1)%4 == 0 or turn+1 == passes:
            print(f'{label} pass {turn+1}/{passes}: {score:.6f}', flush=True)
    return pool, codes, history


def main(args):
    prior = ROOT/'Rhythm-Trace24-Deep-Search'
    setup = json.loads((ROOT/'Rhythm-Auto-Codebook-Comparison/report.json').read_text())
    mod = read_mod(ROOT/'examples/Rhythm_is_a_dancer.mod')
    assert hashlib.sha256(mod.path.read_bytes()).hexdigest() == setup['source_sha256']
    timeline, settings = sequence(mod), Settings(**setup['settings'])
    used = setup['used_instruments']
    focus = set(setup['focus_instruments'])
    options = [replace(SampleSettings(**o), codec='pcm', bits=8, divide=1, tail_limit=0, vq_usage=False)
               for o in setup['sample_settings']]
    blank = Prepared(np.zeros(1, np.int16), b'\x88', 1, 4, 1)
    reference = [blank]+[prepare(s, o, settings.filter) if sid in used else blank
                         for sid,(s,o) in enumerate(zip(mod.samples,options,strict=True),1)]
    compiled = compile_shared_events(timeline, reference, settings, 256)
    _, events, frames, _, _ = compiled
    rate = round(sample_rate(settings))
    weights = playback_weights(reference, events, frames, settings)
    data = opt.Training.from_samples([(reference[sid].pcm, weights[sid], 2.6 if sid in focus else 1.)
                                      for sid in used])
    source = (prior/'deep-waveform-book.dat').read_bytes()
    pool = np.frombuffer(source, np.int8, count=codec.POOL_SIZE).astype(np.int16)
    skips = np.frombuffer(source, '<u2', offset=codec.POOL_SIZE).reshape(3,8)
    active = data.weights.any(axis=1)
    gpu = TrainerCuda(args.nvrtc)
    picked = np.flatnonzero(active)[::997]
    probe = opt.Training(data.target[picked], data.weights[picked])
    tested = 0
    menus = [('transforms',codec.TRANSFORMS,False)]
    if args.extended:
        menus.append(('extended',codec.EXTENDED_TRANSFORMS,True))
    else:
        menus.insert(0,('gains',None,False))
    for _, table, extended in menus:
        if table is None:
            continue
        choices = gpu.assign(probe,pool,skips,table,extended=extended)
        np.testing.assert_allclose(loss(probe,pool,skips,choices,table,extended),
                                   cpu_minima(probe,pool,skips,table,extended), rtol=3e-6)
        tested += verify_points(pool,skips,table,extended)
    print(f'CPU trellis agrees with GPU. Thumb verified all {tested:,} mode/point pairs.', flush=True)
    report = dict(source_sha256=setup['source_sha256'], starting_book_sha256=hashlib.sha256(source).hexdigest(),
                  gain_presets=codec.TRANSFORMS, reverse_mode=codec.REVERSE_MODE,
                  thumb_mode_points_checked=tested, comparisons={})
    if args.extended:
        report.update(extended_gain_presets=codec.EXTENDED_TRANSFORMS, extended_transforms=codec.EXTENDED_NAMES,
                      extended_reverse_modes=codec.EXTENDED_REVERSE_MODES)
    path = args.output/'report.json'
    sizes = [len(reference[sid].pcm) for sid in used]
    starts = np.cumsum([0]+[(n+codec.BLOCK-1)//codec.BLOCK for n in sizes])
    ranges = [(round(t*rate),round((t+setup['clip_seconds'])*rate)) for t in setup['holdout']['starts']]
    held = ListeningPassages(reference,events,frames,settings,ranges,focus,led_filter.schedule(timeline,settings,frames))
    native = preview(timeline,settings,reference,events,frames)
    write_wav(args.output/'reference.wav',montage(native,ranges,rate),rate)
    results = {}
    for label,table,extended in menus:
        new_pool, codes, history = fit(gpu,data,pool,skips,table,args.passes,label,extended)
        results[label] = (new_pool,codes,table,history,extended)
    variants = [] if args.extended else [('waveform-finalist',pool,np.load(prior/'deep-waveform-selectors.npy'),None,None,False)]
    for label, (fitted, codes, table, history, extended) in results.items():
        variants.extend(((label+'-same-book',pool,gpu.assign(data,pool,skips,table,extended=extended),table,history[:1],extended),
                         (label+'-refit',fitted,codes,table,history,extended)))

    def render(values,codes,table,extended):
        book = codec.make_book(values.astype(np.int8).tobytes(),skips,table)
        prepared = list(reference)
        transformed = table is not None
        bits = codec.EXTENDED_FORMAT if extended else codec.TRANSFORM_FORMAT if transformed else codec.FORMAT
        for i,sid in enumerate(used):
            payload = book+codec.pack_codes(codes[starts[i]:starts[i+1]])
            prepared[sid] = replace(reference[sid], pcm=codec.decode(payload,sizes[i],transformed=transformed,extended=extended),
                                    packed=payload,bits=bits)
        return book, prepared, preview(timeline,settings,prepared,events,frames)

    for name,values,codes,table,history,extended in variants:
        book, prepared, rendered = render(values,codes,table,extended)
        item = dict(snr_db=waveform_snr(native,rendered), holdout=held.measure(prepared), book_bytes=len(book),
                    training_loss=history, mode_usage=np.bincount(codes[active]>>20,minlength=16).tolist())
        if name.endswith('-refit'):
            rom = build_prepared(mod,timeline,settings,options,prepared,compiled,1280)
            checked, proof = verify(rom,args.verify_seconds)
            np.testing.assert_array_equal(checked, rendered)
            proof.update(verify_events(rom))
            item['rom'] = dict(rom.report['shared_vq'], **proof, arm_bytes=rom.report['arm_bytes'], bytes=len(rom.rom))
            save_result(rom,args.output/f'Rhythm-{name}.bin')
            np.save(args.output/f'{name}-selectors.npy',codes,allow_pickle=False)
            (args.output/f'{name}-book.dat').write_bytes(book)
        write_wav(args.output/f'{name}.wav',montage(rendered,ranges,rate),rate)
        report['comparisons'][name] = item
        print(f'{name}: {item["snr_db"]:.6f} dB; modes {item["mode_usage"]}',flush=True)
        path.write_text(json.dumps(report,indent=2),encoding='utf8')
    if args.extended:
        fitted, _, table, _, _ = results['extended']
        report['ablation_fixed_fitted_pool'] = {}
        for mode, label in enumerate(codec.EXTENDED_NAMES[4:],12):
            codes = gpu.assign(data,fitted,skips,table,extended=True,enabled=0xffff^(1<<mode))
            assert not np.any(codes>>20 == mode)
            _, _, rendered = render(fitted,codes,table,True)
            score = waveform_snr(native,rendered)
            report['ablation_fixed_fitted_pool'][label] = dict(snr_db=score, training_loss=loss(data,fitted,skips,codes,table,True))
            print(f'Without {label}: {score:.6f} dB',flush=True)
            path.write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--passes',type=int,default=12)
    parser.add_argument('--extended',action='store_true',help='Compare 12 gains plus 4 transforms to 8 gains plus 8 transforms')
    parser.add_argument('--verify-seconds',type=float,default=2.)
    parser.add_argument('--nvrtc',type=Path,default=NVRTC)
    args = parser.parse_args()
    if args.passes < 1 or args.verify_seconds <= 0:
        parser.error('Use positive fitting passes and verification duration.')
    args.output.mkdir(parents=True,exist_ok=False)
    main(args)

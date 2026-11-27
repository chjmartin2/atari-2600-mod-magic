"""Train random and sample-seeded Trace24 books on an equal, long budget."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from modmagic import led_filter, trace_codec as codec, trace_optimizer as opt
from modmagic.audio import sample_rate
from modmagic.convert import Prepared, SampleSettings, Settings, prepare, write_wav
from modmagic.module import read_mod, sequence
from modmagic.shared_vq import compile_shared_events
from validation.compare_trace_transforms import cpu_minima, loss
from validation.optimize_vq_codebooks import ListeningPassages, preview
from validation.simulate_vq_strides import waveform_snr
from validation.trace_book_search import fit_bytes, menu_proposals
from validation.trace_exhaustive import playback_weights
from validation.train_trace_book import NVRTC, TrainerCuda


TABLE = codec.TRANSFORMS
MINIBATCH = 8
BLOCK_UPDATES = 500
WARMUP = 32
POLISH = 32


def unpack_book(path):
    book = path.read_bytes()
    if len(book) != codec.TRANSFORM_HEADER or not np.array_equal(
            np.frombuffer(book, np.int8, offset=codec.HEADER).reshape(16, 4), TABLE):
        raise ValueError(f'Unexpected transform table in {path}')
    return (np.frombuffer(book, np.int8, count=codec.POOL_SIZE).astype(np.int16),
            np.frombuffer(book, '<u2', offset=codec.POOL_SIZE, count=24).reshape(3, 8))


def stochastic_update(gpu, data, state, skips, rate):
    pool = np.rint(state).astype(np.int16)
    codes = gpu.assign(data, pool, skips, TABLE)
    points = codec.addresses(codes, skips)
    mode = codes >> 20
    gain = np.repeat(np.asarray(TABLE)[mode], codec.RUN, axis=1)/16
    reverse = mode == codec.REVERSE_MODE
    target, weight = data.target.copy(), data.weights.copy()
    target[reverse], weight[reverse] = target[reverse, ::-1], weight[reverse, ::-1]
    error = target - np.floor(pool[points]*gain)
    slope = weight*gain
    count = np.bincount(points.ravel(), (slope*gain).ravel(), minlength=codec.POOL_SIZE)
    correction = np.bincount(points.ravel(), (slope*error).ravel(), minlength=codec.POOL_SIZE)
    regularizer = .08*count.max()
    step = correction/np.maximum(count+regularizer, 1e-12)
    return np.clip(state+rate*np.clip(step,-8,8),-128,127)


def train(gpu, data, pool, skips, updates, rng, record):
    active = np.flatnonzero(data.weights.any(axis=1))
    assignment_count = 0

    def evaluate(p, s):
        nonlocal assignment_count
        codes = gpu.assign(data, p, s, TABLE)
        assignment_count += 1
        return loss(data,p,s,codes,TABLE), p, s, codes

    def polish(incumbent, passes):
        for _ in range(passes):
            score, p, s, codes = incumbent
            candidate = fit_bytes(data,p,s,codes,TABLE)
            assert loss(data,candidate,s,codes,TABLE) <= score+1e-7
            trial = evaluate(candidate,s)
            if trial[0] <= score:
                incumbent = trial
        return incumbent

    def swap(incumbent, join):
        _, p, s, codes = incumbent
        menu = tuple(map(int,s[join]))
        indices = np.sort(rng.choice(active,min(len(active),768),replace=False))
        subset = opt.Training(data.target[indices],data.weights[indices])
        ranked = gpu.skip_costs(subset,p,s,codes[indices],join,TABLE)
        for row in menu_proposals(ranked,menu,3):
            changed = s.copy()
            changed[join] = row
            alternative = polish(evaluate(p,changed),1)
            if alternative[0] < incumbent[0]:
                incumbent = alternative
        return incumbent

    current = evaluate(pool,skips)
    original = current
    record('initial',0,current,assignment_count)
    for i in range(WARMUP//8):
        current = swap(polish(current,8), i%3)
    record('warmup',0,current,assignment_count)
    accepted = 0
    for start in range(0,updates,BLOCK_UPDATES):
        state = current[1].astype(np.float64)
        stop = min(updates,start+BLOCK_UPDATES)
        for step in range(start,stop):
            indices = rng.choice(active,MINIBATCH,replace=False)
            sample = opt.Training(data.target[indices],data.weights[indices])
            rate = .12/(1+2*step/updates)
            state = stochastic_update(gpu,sample,state,current[2],rate)
        proposal = polish(evaluate(np.rint(state).astype(np.int16),current[2]),2)
        if proposal[0]<current[0]:
            current = proposal
            accepted += 1
        previous = current
        current = swap(current,(start//BLOCK_UPDATES)%3)
        record('minibatches',stop,current,assignment_count,accepted_epochs=accepted,
               epoch_loss=proposal[0],skip_changed=not np.array_equal(current[2],previous[2]),
               pool_bytes_changed=int(np.count_nonzero(current[1]!=original[1])))
    for i in range(POLISH//8):
        current = swap(polish(current,8),i%3)
    record('polished',updates,current,assignment_count,accepted_epochs=accepted)
    return current


def main(args):
    setup = json.loads((ROOT/'Rhythm-Auto-Codebook-Comparison/report.json').read_text())
    mod = read_mod(ROOT/'examples/Rhythm_is_a_dancer.mod')
    source_hash = hashlib.sha256(mod.path.read_bytes()).hexdigest()
    if source_hash != setup['source_sha256']:
        raise ValueError('The comparison settings belong to another source.')
    timeline, settings = sequence(mod), Settings(**setup['settings'])
    used, focus = setup['used_instruments'], set(setup['focus_instruments'])
    options = [replace(SampleSettings(**o),codec='pcm',bits=8,divide=1,tail_limit=0,vq_usage=False)
               for o in setup['sample_settings']]
    blank = Prepared(np.zeros(1,np.int16),b'\x88',1,4,1)
    reference = [blank]+[prepare(s,o,settings.filter) if sid in used else blank
                         for sid,(s,o) in enumerate(zip(mod.samples,options,strict=True),1)]
    _, events, frames, _, _ = compile_shared_events(timeline,reference,settings,256)
    weights = playback_weights(reference,events,frames,settings)
    data = opt.Training.from_samples([(reference[sid].pcm,weights[sid],2.6 if sid in focus else 1.) for sid in used])
    sizes = [len(reference[sid].pcm) for sid in used]
    starts = np.cumsum([0]+[(n+codec.BLOCK-1)//codec.BLOCK for n in sizes])
    rate = round(sample_rate(settings))
    native = preview(timeline,settings,reference,events,frames)
    ranges = [(round(t*rate),round((t+setup['clip_seconds'])*rate)) for t in setup['holdout']['starts']]
    held = ListeningPassages(reference,events,frames,settings,ranges,focus,led_filter.schedule(timeline,settings,frames))
    gpu = TrainerCuda(args.nvrtc)
    random_pool, random_skips = unpack_book(ROOT/'Rhythm-Trace24-Random/random-book.dat')
    warm_pool, trained_skips = unpack_book(ROOT/'Rhythm-Trace24-Transforms/transforms-refit-book.dat')
    source_pool = opt.seed_pool(data,np.random.default_rng(261115))
    initializations = {'random-pool-and-skips':(random_pool,random_skips),
                       'random-pool-trained-skips':(random_pool,trained_skips),
                       'sample-snippets-trained-skips':(source_pool,trained_skips),
                       'warm-trained-book':(warm_pool,trained_skips)}
    picked = np.flatnonzero(data.weights.any(axis=1))[::997]
    check = opt.Training(data.target[picked],data.weights[picked])
    codes = gpu.assign(check,random_pool,random_skips,TABLE)
    np.testing.assert_allclose(loss(check,random_pool,random_skips,codes,TABLE),
                               cpu_minima(check,random_pool,random_skips,TABLE),rtol=3e-6)
    # Check each transformed skip score against direct decoding, including
    # reversal and gain changes at joins.
    codes = (codes&((1<<20)-1)) | (np.resize(np.arange(12,16,dtype=np.int32),len(codes))<<20)
    reverse = (codes>>20)==codec.REVERSE_MODE
    for join in range(3):
        got = gpu.skip_costs(check,random_pool,random_skips,codes,join,TABLE)
        menu = random_skips.copy()
        menu[join,0] = 125
        proposal = codes&~(7<<(11+3*join))
        decoded = codec.decode_blocks(random_pool,menu,proposal,TABLE)
        error = decoded-check.target
        w = check.weights.copy()
        error[reverse], w[reverse] = error[reverse,::-1], w[reverse,::-1]
        cut = (join+1)*codec.RUN
        ref = np.sum(w[:,cut:]*error[:,cut:]**2,axis=1)
        for edge in range(cut,codec.BLOCK,codec.RUN):
            ref += opt.JOIN_WEIGHT*np.minimum(w[:,edge-1],w[:,edge])*(error[:,edge]-error[:,edge-1])**2
        np.testing.assert_allclose(got[:,125],ref,atol=1e-8,rtol=3e-6)
    print('GPU assignment and transformed skip ranking passed the CPU cross-checks.',flush=True)
    report = dict(source_sha256=source_hash,minibatch_updates_per_start=args.updates,minibatch_slices=MINIBATCH,
                  exact_warmup_passes=WARMUP,exact_final_passes=POLISH,selector_bits=24,
                  book_bytes=codec.TRANSFORM_HEADER,training_seed=261122,initializations={})

    def save_report():
        temp = args.output/'report.tmp'
        temp.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
        temp.replace(args.output/'report.json')

    for name in args.seeds or initializations:
        pool, skips = initializations[name]
        rows = report['initializations'][name] = []
        begin = time.monotonic()
        print(name,flush=True)

        def record(stage,updates,rollup,assignments,**extra):
            score, p, s, codes = rollup
            row = dict(stage=stage,updates=updates,full_reassignments=assignments,training_loss=score,**extra)
            rows.append(row)
            if stage != 'minibatches' or updates in (1000,2500,5000,7500,args.updates):
                book = codec.make_book(p.astype(np.int8).tobytes(),s,TABLE)
                prepared = list(reference)
                for i,sid in enumerate(used):
                    payload = book+codec.pack_codes(codes[starts[i]:starts[i+1]])
                    prepared[sid] = replace(reference[sid],pcm=codec.decode(payload,sizes[i],transformed=True),
                                            packed=payload,bits=codec.TRANSFORM_FORMAT)
                audio = preview(timeline,settings,prepared,events,frames)
                row['snr_db'] = waveform_snr(native,audio)
                row['holdout'] = held.measure(prepared)
                row['skip_offsets'] = ((s.astype(int)+1024)%2048-1024).tolist()
                best_snr = max((r.get('snr_db',-np.inf) for r in rows[:-1]),default=-np.inf)
                if row['snr_db'] > best_snr:
                    (args.output/f'{name}-best-book.dat').write_bytes(book)
                    np.save(args.output/f'{name}-best-selectors.npy',codes,allow_pickle=False)
                if stage == 'polished':
                    (args.output/f'{name}-final-book.dat').write_bytes(book)
                    np.save(args.output/f'{name}-final-selectors.npy',codes,allow_pickle=False)
                    if name == 'random-pool-and-skips':
                        write_wav(args.output/'Rhythm-Random-Trained.wav',audio,rate)
            row['seconds'] = round(time.monotonic()-begin,2)
            save_report()
            snr = f', {row["snr_db"]:.4f} dB' if 'snr_db' in row else ''
            print(f'{name}: {stage}, {updates:,} updates, loss {score:.5f}{snr}, {row["seconds"]:.1f}s',flush=True)

        train(gpu,data,pool,skips,args.updates,np.random.default_rng(261122),record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--updates',type=int,default=10000)
    parser.add_argument('--seeds',nargs='+', choices=('random-pool-and-skips','random-pool-trained-skips',
                        'sample-snippets-trained-skips','warm-trained-book'))
    parser.add_argument('--nvrtc',type=Path,default=NVRTC)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('Use a positive update budget.')
    args.output.mkdir(parents=True,exist_ok=False)
    main(args)

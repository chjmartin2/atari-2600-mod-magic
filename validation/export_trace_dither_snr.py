"""Build a verified Trace24 cartridge and listening comparison from an SNR checkpoint."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from modmagic import led_filter, trace_codec as codec
from modmagic.audio import sample_rate
from modmagic.convert import render_result, save_result, write_wav
from modmagic.shared_vq import build_prepared
from validation.build_shared_vq import verify, verify_events
from validation.compare_trace_transform_menus import ADDRESS_MASK, ALL_MODES, CURRENT_TO_ALL, FLAT_MODES
from validation.compare_trace_transforms import verify_points
from validation.optimize_trace_dither_snr import BandSNR, HALF_STRIDE_MENU, IntegerMix, Trial, load_inputs
from validation.train_trace_book import NVRTC


def pack(prepared, used, state, half_stride=False, *, extended=False):
    if extended:
        real_to_virtual, table, layout = np.arange(16), codec.EXTENDED_TRANSFORMS, codec.EXTENDED_FORMAT
    elif half_stride:
        real_to_virtual = FLAT_MODES + HALF_STRIDE_MENU
        table, layout = codec.HALF_STRIDE_TRANSFORMS, codec.HALF_STRIDE_FORMAT
    else:
        real_to_virtual, table, layout = CURRENT_TO_ALL, codec.TRANSFORMS, codec.TRANSFORM_FORMAT
    virtual_to_real = np.full(len(ALL_MODES), -1, np.int32)
    virtual_to_real[np.asarray(real_to_virtual)] = np.arange(16)
    mode = virtual_to_real[state.codes >> 20]
    if np.any(mode < 0):
        raise ValueError('Checkpoint selectors do not match the export transform menu.')
    codes = (state.codes & ADDRESS_MASK) | (mode << 20)
    book = codec.make_book(state.pool.astype(np.int8).tobytes(), state.skips, table)
    result = list(prepared)
    expected = codec.decode_blocks(state.pool, state.skips, state.codes, ALL_MODES, extended=True)
    offset = 0
    for sid in used:
        native = prepared[sid]
        length = len(native.pcm)
        count = (length+codec.BLOCK-1)//codec.BLOCK
        payload = book + codec.pack_codes(codes[offset:offset+count])
        audio = codec.decode(payload, length, half_stride=half_stride, extended=extended, transformed=True)
        np.testing.assert_array_equal(audio, expected[offset:offset+count].ravel()[:length])
        result[sid] = replace(native, pcm=audio, packed=payload, bits=layout)
        offset += count
    assert offset == len(codes)
    return result, book, codes, verify_points(state.pool, state.skips, table, extended, half_stride=half_stride)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--renderer', type=Path, required=True)
    parser.add_argument('--verify-seconds', type=float, default=2.)
    parser.add_argument('--nvrtc', type=Path, default=NVRTC)
    args = parser.parse_args()
    mod, timeline, settings, options, used, native, compiled, original, _ = load_inputs()
    _, events, frames, _, _ = compiled
    report = json.loads(args.checkpoint.with_name('report.json').read_text(encoding='utf8'))
    with np.load(args.checkpoint, allow_pickle=False) as saved:
        state = Trial(saved['pool'], saved['skips'], saved['codes'])
        expected_energy = float(saved['error'])
    half_stride = 'half stride' in report['transform_menu']
    prepared, book, codes, thumb_points = pack(native, used, state, half_stride)
    control, _, _, _ = pack(native, used, original, False)
    switches = led_filter.schedule(timeline, settings, frames)
    rate = sample_rate(settings)
    render = IntegerMix(args.renderer, native, used, settings, events, frames, switches)
    scorer = BandSNR(args.nvrtc, render.reference, rate)
    result = build_prepared(mod, timeline, settings, options, prepared, compiled, 1280)
    print('Verifying emitted ARM output, then checking all song events.', flush=True)
    optimized, proof = verify(result, args.verify_seconds)
    proof.update(verify_events(result))
    preview = np.empty(render.count, np.int16)
    render.candidate(state, preview)
    np.testing.assert_array_equal(preview * 3500, optimized)
    optimized_energy = scorer.cpu_energy(16*preview-render.reference)
    np.testing.assert_allclose(optimized_energy, expected_energy, rtol=2e-7)
    playback = replace(result, prepared=control)
    prior = render_result(playback)
    prior_energy = scorer.cpu_energy(16*(prior//3500) - render.reference)
    target_energy = scorer.cpu_energy(render.reference)
    verified_scores = dict(original_db=float(10*np.log10(target_energy/prior_energy)),
                           optimized_db=float(10*np.log10(target_energy/optimized_energy)))
    result.report['dither_snr_search'] = dict(scoring_band_hz=report['scoring_band_hz'], **verified_scores,
                                             transform_menu=report['transform_menu'],
                                             waveform_bytes_changed=int(np.count_nonzero(state.pool != original.pool)),
                                             skip_offsets_changed=int(np.count_nonzero(state.skips != original.skips)),
                                             selectors_changed=int(np.count_nonzero(state.codes != original.codes)))
    result.report['verification'] = dict(proof, transform_points_checked=thumb_points,
                                         full_song_mixer_model_match=True)
    args.output.mkdir(parents=True, exist_ok=True)
    save_result(result, args.output / 'Rhythm-SNR-Optimized.bin')
    (args.output / 'optimized-book.dat').write_bytes(book)
    np.save(args.output / 'optimized-selectors.npy', codes, allow_pickle=False)
    a_b = []
    for start, length in ((76., 10.), (380.16, 10.)):
        lo, hi = round(start*round(rate)), round((start+length)*round(rate))
        for audio in (prior, optimized):
            a_b.extend((audio[lo:hi], np.zeros(round(rate), np.int16)))
    write_wav(args.output / 'Rhythm-SNR-A-B.wav', np.concatenate(a_b), round(rate))
    print(json.dumps(dict(result.report['dither_snr_search'], **result.report['verification'])), flush=True)


if __name__ == '__main__':
    main()

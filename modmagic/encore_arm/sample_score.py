"""MOD Magic 1.1 Sample Score export for the 2x Harmony Encore."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import wave

import numpy as np
from ..export_files import StagedExport
from ..module import read_mod, sequence
from ..progress import report
from ..visual_recipe import classic_recipe
from ..visual_timing import check_encore
from .build import build_player, FIRMWARE
from .classic import Design
from .pack import BANK_HEADER_BYTES, BANK_SIZE, _write_classic_assets, bank_filename
from .score_bank import assemble, hist, prepare, select_pages
from .score_trace import RATE, trace
from .score_optimize import optimize, decode, mix_gain
from .stage_screen import make_stage_page


def c_array(name, values, ctype):
    return (
        f"static const {ctype} {name}[]={{"
        + (",".join(map(str, values)) or "0")
        + "};\n"
    )


def fit_instruments(mod, events, blocks, progress):
    weights = hist(mod, events, blocks)
    divisors = [1] * len(mod.samples)
    while True:
        report(
            progress, None, "Fitting reusable instrument samples and play instructions"
        )
        ds, samples, books, maps, chunks = prepare(mod, events, weights, divisors)
        stream, steps, addresses, count = assemble(events, ds, maps)
        if BANK_HEADER_BYTES + 64 * len(chunks) + len(stream) <= BANK_SIZE:
            return ds, samples, books, maps, chunks, stream, steps, addresses, count
        # Price losing the next octave against actual squared playback gain and bytes recovered.
        choices = []
        for i, (sample, w, divisor) in enumerate(zip(mod.samples, weights, divisors)):
            if divisor >= 16 or not np.any(w):
                continue
            raw = sample.pcm[::divisor].astype(float)
            if len(raw) < 2:
                continue
            predicted = np.interp(
                np.arange(len(raw)), np.arange(0, len(raw), 2), raw[::2]
            )
            used = np.count_nonzero(maps[i + 1] >= 0)
            if used:
                choices.append(
                    (float(np.dot(w[::divisor], (raw - predicted) ** 2)) / used, i)
                )
        if not choices:
            raise ValueError("Sample Score exceeds 512 KiB. Turn off Sample Score and retry with standard search.")
        divisors[min(choices)[1]] *= 2


class LayoutError(ValueError):
    """A valid bank missed a flash or timing constraint."""


def link_fit(fit, search, stage, work, events, frames, blocks, recipe, zig,
             progress, name, content_named_bank):
    ds, samples, books, maps, chunks, stream, steps, addresses, count = fit
    pcm = b"".join(packet for packet, _ in chunks)
    classes = [int(k) for _, k in chunks]
    start = BANK_HEADER_BYTES + len(pcm)
    bank = bytearray(make_stage_page()) + pcm + stream
    used = len(bank)
    bank.extend(bytes(BANK_SIZE - used))
    header = b"MMSCORE1" + hashlib.sha256(bank).digest()[:24]
    bank[:32] = header
    if content_named_bank:
        name = hashlib.sha256(bank).hexdigest()[:8].upper() + ".BIN"
    media = stage.staged.with_name(name)
    media.write_bytes(bank)
    gain = (search["trials"][0]["gain"] if search.get("trials")
            else mix_gain(fit, events, frames*524, blocks))
    wav = stage.staged.with_suffix(".cu.wav")
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, round(RATE), 0, "NONE", "not compressed"))
        levels = decode(fit, frames*524, gain)
        out.writeframes((levels.astype("<i2") * 1900).tobytes())
    _write_classic_assets(work, {"visualization": recipe.data()})
    params = {
        "SCORE_START": start,
        "SCORE_END": used,
        "SONG_BLOCKS": blocks,
        "GAIN": gain,
        "AUDIO_BASE": BANK_HEADER_BYTES,
        "CHUNKS": len(chunks),
    }
    common = "".join(f"#define {k} {v}u\n" for k, v in params.items())
    common += f'#define SCORE_FAT_NAME "{name[:-4]:<8}BIN"\n'
    common += (
        c_array("signature", header, "uint8_t")
        + c_array("books", books, "int8_t")
        + c_array("classes", classes, "uint8_t")
        + c_array("steps", steps, "uint32_t")
        + c_array("addresses", addresses, "uint32_t")
    )
    failure = "No timing-safe layout found."
    focus = []
    cache_pages = 14
    # Classic scanlines and Echo Vault have shorter bus deadlines.
    # Echo also needs the firmware's distinct early and late budgets.
    assets = (work / "scope_assets.h").read_text(encoding="ascii")
    gallery = "#define ENCORE_GALLERY 1" in assets
    echo = "#define GALLERY_ECHO" in assets
    slice_ticks = 3480 if gallery and not echo else None
    for attempt in range(9):
        report(
            progress,
            None,
            f"Linking Sample Score player · layout {attempt + 1}",
        )
        pages = select_pages(events, ds, maps, cache_pages, blocks, focus)
        lut = np.zeros(1024, dtype=int)
        cache = bytearray()
        for pg in pages:
            sector = pg + BANK_HEADER_BYTES // 512
            if sector >= 1024:
                continue
            lut[sector] = len(cache) // 512 + 1
            cache.extend(bank[sector * 512 : (sector + 1) * 512])
        (work / "performance.h").write_text(
            common
            + c_array("local_page", lut, "uint8_t")
            + c_array("local_pcm", cache, "uint8_t"),
            encoding="ascii",
        )
        info = {}
        try:
            build_player(
                work,
                stage.staged,
                524,
                build_dir=work / "fw",
                metrics=info,
                slice_ticks=slice_ticks,
                zig=zig,
                source_overrides={"mix.c": FIRMWARE / "score_mix.c"},
            )
        except RuntimeError as exc:
            if "overflowed" not in str(exc):
                raise
            if not cache_pages:
                raise LayoutError(str(exc)) from exc
            cache_pages = max(0, cache_pages - 4)
            failure = str(exc)
            continue
        for direct in (False, True):
            proof = check_encore(
                stage.staged,
                media,
                info["timing_symbols"],
                frames,
                524,
                progress,
                direct_sd=direct,
                fail_fast=True,
            )
            if not proof.get("passed"):
                early = proof.get("early_bus_accesses", 0)
                underruns = proof.get("audio_underruns", 0)
                failure = (f"Sample Score missed timing on {proof.get('media_path','Encore')} "
                           f"playback ({early} early bus accesses, {underruns} underruns). "
                           "Try another display or turn off Sample Score for standard search.")
                if early:
                    if echo:
                        raise LayoutError(failure)
                    limit = slice_ticks or 1090
                    if limit <= 800:
                        raise LayoutError(failure)
                    slice_ticks = max(800, limit - (240 if limit > 1600 else 100))
                else:
                    focus.append(proof.get("played_samples", 0))
                break
            info["direct_sd" if direct else "timing_preflight"] = proof
        else:
            break
    else:
        raise LayoutError(failure)
    return info, name, used, slice_ticks, wav, bank, gain


def compile_score(source, player, *, zig=None, progress=None, recipe=None, stage_root=None,
                  content_named_bank=False, depth=1):
    """Build into a private staging directory. Publish only after both Stella checks pass."""
    source, player = Path(source).resolve(), Path(player).resolve()
    if player.suffix.lower() != ".cu":
        raise ValueError("Choose a .CU player filename.")
    name = None if content_named_bank else bank_filename(player.with_suffix(".BIN").name)
    if recipe is None:
        recipe = replace(classic_recipe(), design=Design(scene="Spectrum"),
                         classic_palette="Green/Yellow/Red")
    from .classic import ANALYZERS
    if recipe.mode != "classic" or (not recipe.design.scene and
            any(effect in ANALYZERS for effect, _, _ in recipe.design.bands())):
        raise ValueError("Choose a 31.4 kHz Encore visualization.")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    mod = read_mod(source)
    timeline = sequence(mod)
    frames = 4 * max(1, round(timeline.duration * RATE / (524 * 4)))
    blocks = (frames * 524 + 15) // 16
    stage = StagedExport(
        player,
        stage_root=stage_root,
        sidecars=[
            player.with_suffix(".json").name,
            player.with_suffix(".cu.wav").name,
        ],
    )
    try:
        with tempfile.TemporaryDirectory(dir=stage.staged.parent) as tmp:
            work = Path(tmp)
            events = []
            for ch in range(4):
                for start_block, h, s, v, pos, step in trace(
                    mod, ch, timeline.duration, frames, work, progress
                ):
                    events.append(
                        (
                            int(start_block),
                            ch,
                            int(s),
                            int(v),
                            int(pos),
                            int(round(step / 16)) * 16,
                        )
                    )
            events.sort()
            if not any(s and v for _, _, s, v, _, _ in events):
                raise ValueError("OpenMPT found no active voices. Try the standard tracker.")
            baseline = fit_instruments(mod, events, blocks, progress)
            selected, search = optimize(mod, events, blocks, baseline, depth,
                                        timeline.duration, work, progress)
            for fit in (selected, baseline):
                try:
                    (info, name, used, slice_ticks, wav, bank, gain) = link_fit(
                        fit, search, stage, work, events, frames, blocks, recipe, zig,
                        progress, name, content_named_bank)
                    break
                except LayoutError as exc:
                    if fit is baseline:
                        raise
                    report(progress, None, "Retrying the original fit for ARM timing")
                    search.update(selected=0, reason=str(exc))
            stage.sidecars.insert(0, name)
            ds, _, _, _, chunks, stream, _, _, count = fit
            if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
                raise ValueError("The MOD changed during conversion. Reopen it and convert again.")
            info.update(
                format="MOD Magic Sample Score 1.1",
                player_slice_ticks=slice_ticks if slice_ticks is not None else "firmware",
                player=player.name,
                bank=name,
                player_sha256=hashlib.sha256(stage.staged.read_bytes()).hexdigest(),
                bank_sha256=hashlib.sha256(bank).hexdigest(),
                source_sha256=source_hash,
                bank_bytes=BANK_SIZE,
                bank_used_bytes=used,
                score_total_bytes=len(stream),
                instrument_bytes=len(chunks)*64,
                gain=gain, optimization=search,
                commands=count,
                frames=frames,
                samples_per_frame=524,
                output_rate_hz=RATE,
                playback_rate="2x",
                duration_seconds=frames * 524 / RATE,
                divisors=ds[1:],
                preview_audio=wav.name,
                preview_rate_hz=round(RATE),
                preview_method="Packed Sample Score integer DAC model",
                visualizer={"scene": recipe.design.scene or "Playfield",
                            "palette": recipe.classic_palette},
                visualization=recipe.data(),
            )
            if search.get("trials"):
                result = search["trials"][search["selected"]]
                info.update(song_zimtohrli_dtw_distance=result["z"],
                            song_presence_distance=result["presence"])
            stage.staged.with_suffix(".json").write_text(
                json.dumps(info, indent=2), encoding="utf8"
            )
        return stage, info
    except BaseException:
        stage.close()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zig", type=Path)
    parser.add_argument("--effort", choices=("quick", "balanced", "deep", "exhaustive"), default="balanced")
    args = parser.parse_args()
    last = None

    def progress(value, message):
        nonlocal last
        if message != last:
            print(message, flush=True)
            last = message

    stage, info = compile_score(
        args.source, args.output, zig=args.zig, progress=progress,
        depth=("quick", "balanced", "deep", "exhaustive").index(args.effort)
    )
    try:
        stage.publish()
    finally:
        stage.close()
    print(f"Saved {args.output} and {info['bank']}")


if __name__ == "__main__":
    main()

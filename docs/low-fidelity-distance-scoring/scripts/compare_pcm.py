"""Score one or more candidate audio files against an original recording using LFDS."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile


def read_cue_groups(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig") as source:
        groups = json.load(source)
    if not isinstance(groups, dict):
        raise ValueError("Cue annotations must be a JSON object mapping instrument IDs to sample intervals.")
    return groups


def frontier(scores):
    def dominates(left, right):
        return all(a <= b for a, b in zip(left, right, strict=True)) and left != right

    return [i for i, score in enumerate(scores)
            if not any(dominates(other["values"], score["values"]) for other in scores)]


def evaluate(args):
    from lfds.audio_io import prepare_pcm8, read_audio
    from lfds.engine import AXES, ScoringSession
    from lfds.native_z import ZReference

    paths = ([args.anchor] if args.anchor else []) + args.candidates
    original = read_audio(args.reference, npy_rate=args.rate)
    rate = args.rate if args.rate is not None else original.rate_hz
    reference, source_info = prepare_pcm8(original, rate)
    reference_clock = (original.frames, original.rate_hz)
    del original

    groups = read_cue_groups(args.cues)
    if any(str(sid) not in groups for sid in args.protect):
        raise ValueError("Each --protect ID must appear in the supplied --cues file.")

    rows, decisions = [], []
    incumbent = 0
    with ZReference(reference, rate) as z_reference:
        for index, path in enumerate(paths):
            audio = read_audio(path, npy_rate=args.rate)
            pcm, preparation = prepare_pcm8(audio, rate, reference_frames=len(reference),
                                           reference_clock=reference_clock)
            del audio
            if index == 0:
                session = ScoringSession(reference, pcm, rate, dac=args.dac, dither=args.dither,
                                         instrument_groups=groups)
            score = session.measure(pcm, z=z_reference.score(pcm))
            score.update(index=index, path=str(path), preparation=preparation)
            rows.append(score)
            if index:
                comparison = session.compare(rows[incumbent], score, protected_ids=args.protect)
                comparison.update(incumbent_index=incumbent, challenger_index=index)
                decisions.append(comparison)
                if comparison["quality_decision"] == "challenger_improves":
                    incumbent = index

    report = dict(method="Low Fidelity Distance Scoring", report_version=2,
                  profile="native PCM8, annotated mixed audio" if groups else "native PCM8, unannotated mixed audio",
                  mode="selection" if decisions else "measurement",
                  rate_hz=rate, frames=len(reference), duration_seconds=len(reference)/rate,
                  reference=str(args.reference), reference_preparation=source_info,
                  reference_pcm8_sha256=session.reference_hash,
                  axes=[key for key, _, _ in AXES], axis_units={key: unit for key, _, unit in AXES},
                  guard_calibration_dac=args.dac, guard_calibration_dither=args.dither,
                  instrument_cues=groups, protected_instruments=args.protect, candidates=rows,
                  decisions=decisions, five_axis_frontier=frontier(rows),
                  selected_index=incumbent if decisions else None,
                  selected_path=str(paths[incumbent]) if decisions else None)
    # Keep the established pairwise JSON fields for callers comparing two renders.
    if len(rows) == 2:
        report.update(decisions[0])
        report["inputs"] = dict(reference=str(args.reference), incumbent=str(paths[0]), trial=str(paths[1]))
    return report


def summary(report):
    lines = [f"Low Fidelity Distance Scoring   {report['duration_seconds']:.3f} s   {report['rate_hz']:g} Hz",
             "    RMS        MAE    Level dB   Spectrum dB         Z    Presence  Candidate"]
    for row in report["candidates"]:
        rms, mae, level, spectral, z = row["values"]
        lines.append(f"{rms:7.3f}  {mae:9.3f}  {level:10.4f}  {spectral:11.4f}  "
                     f"{z:8.6f}  {row['presence']:10.6f}  [{row['index']}] {row['path']}")
    for decision in report["decisions"]:
        reasons = []
        if decision["worsened_axes"]:
            reasons.append("higher " + ", ".join(decision["worsened_axes"]))
        if not decision["presence_preserved"]:
            protected = decision["worsened_protected_instruments"]
            reasons.append("presence worsened" + (" for instrument(s) " + ", ".join(map(str, protected))
                                                  if protected else ""))
        if decision["detail_veto"]:
            veto = decision["detail_veto"]
            reasons.append(f"{veto['role']} guard at {veto['start_seconds']:.3f} s")
        detail = " (" + ", ".join(reasons) + ")" if reasons else ""
        lines.append(f"[{decision['challenger_index']}] vs [{decision['incumbent_index']}]  "
                     f"{decision['quality_decision']}{detail}")
    if report["selected_index"] is not None:
        lines.append(f"Selected [{report['selected_index']}] {report['selected_path']}")
    return "\n".join(lines)


def write_report(path, payload):
    output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w",
                                         encoding="utf-8", suffix=".tmp")
    temporary = Path(output.name)
    try:
        with output:
            output.write(payload + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="File order sets the starting encode. The comparison concerns audio quality.")
    parser.add_argument("reference", type=Path, help="Original input recording")
    parser.add_argument("candidates", nargs="+", type=Path, help="One or more aligned output recordings")
    parser.add_argument("--anchor", type=Path, help="Start with this encode before considering the candidates")
    parser.add_argument("--rate", type=float, help="Analysis rate, also the source clock for headerless PCM8 .npy files")
    parser.add_argument("--dac", choices=("generic", "single", "dual"), default="generic",
                        help="Guard calibration: fixed 0.25 dB for ordinary audio, or an Atari DAC profile")
    parser.add_argument("--dither", action="store_true", help="Use dither in Atari DAC guard calibration")
    parser.add_argument("--cues", type=Path, help="JSON object of instrument IDs and [start,end) analysis sample intervals")
    parser.add_argument("--protect", nargs="+", type=int, default=[], metavar="ID",
                        help="Also veto regressions in these annotated instruments' presence scores")
    parser.add_argument("--format", choices=("text", "json"), default="json", help="Console output format")
    parser.add_argument("--output", type=Path, help="Save the complete JSON report at this path")
    parser.add_argument("--atari-root", type=Path, help=argparse.SUPPRESS)  # Legacy invocation, scoring is local.
    args = parser.parse_args()
    if args.rate is not None and (not math.isfinite(args.rate) or args.rate <= 160):
        parser.error("--rate must be finite and above 160 Hz")
    if args.dither and args.dac == "generic":
        parser.error("--dither calibrates a single or dual Atari DAC; supply --dac single or --dac dual")
    inputs = [args.reference, *args.candidates, args.anchor, args.cues]
    if args.output and any(args.output.resolve() == path.resolve() for path in inputs if path):
        parser.error("--output must be a different file from the audio inputs and cue annotations")
    try:
        report = evaluate(args)
        payload = json.dumps(report, indent=2, allow_nan=False) if args.output or args.format == "json" else None
        if args.output:
            write_report(args.output, payload)
        print(summary(report) if args.format == "text" else payload)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"LFDS could not score these files: {exc}\n")


if __name__ == "__main__":
    main()

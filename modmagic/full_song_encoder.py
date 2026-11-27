"""Run the full-song Trace optimization and export its best fitting mix."""
from dataclasses import replace
import math

import numpy as np

from .convert import _build_rom, plan_rom, trace_layout
from .flex_trace import FORMAT
from .progress import report
from .section_search import as_fixed_section
from .section_trace import SectionBook
from .trace_codec import TRANSFORM_FORMAT


def pack_section_winner(prepared, bank, section_ids):
    """Convert the search's section packets to the cartridge's descriptors."""
    result = []
    for sid, sample in enumerate(prepared):
        if sid in section_ids:
            result.append(replace(sample, bits=FORMAT, packed=sample.packed[len(bank):],
                                  trace_book=SectionBook(bank)))
        elif sample.bits == FORMAT:
            result.append(replace(sample, trace_book=SectionBook(bank, sample.trace_book.geometry.points)))
        else:
            result.append(as_fixed_section(sample))
    return result


def convert_full_song(mod, timeline, settings, options, progress=None):
    from validation.research_trace_engine import Research
    from validation.research_trace_regions import pages
    from .song_snr import FULL_BAND, render_plan

    if settings.mixer_rate != 15734:
        raise ValueError('Full-song Trace optimization requires one mixer update per scanline.')

    report(progress, None, 'Preparing the starting mix for full-song optimization')
    baseline = plan_rom(mod, timeline, settings, options, allow_overflow=True,
                        progress=progress, sections=False)
    for sample in baseline[0]:
        if sample.bits == FORMAT and as_fixed_section(sample) is sample:
            raise ValueError('Full-song Trace optimization requires a 2,048-byte pool and three-byte Trace selectors at supported lengths.')
    search = Research.for_converter(mod, timeline, settings, baseline, progress)
    if any(sample.bits in (TRANSFORM_FORMAT, FORMAT) and as_fixed_section(sample).trace_book.pool != search.book
           for sample in baseline[0]):
        raise ValueError('Full-song Trace optimization requires one shared initial Trace bank.')
    baseline_score = search.best_score

    report(progress, None, 'Allocating cartridge bytes across instruments')
    search.allocate()
    if search.budget(search.best) > 32768:
        raise ValueError('Full-song optimization found no mix that fits in 32 KiB.')
    report(progress, None, 'Refitting the Trace codebook against the full song')
    search.polish(3, learn=False)
    report(progress, None, 'Tuning Trace gains, routes and pattern selectors')
    search.polish(10, learn=True)

    result = search.build(search.best)
    if settings.trace_sections and search.trace_members(search.best):
        report(progress, None, 'Allocating variable-length Trace sections')
        pages(search, search.best)
        if hasattr(search, 'section_winner'):
            prepared, bank, sections = search.section_winner
            packed = pack_section_winner(prepared, bank, sections)
            score = search.score(packed)
            if score > search.best_score and search.budget(packed) <= 32768:
                stream, events, frames = search.compiled(packed)
                shared = trace_layout(packed, stream, settings)
                plan = (packed, stream, events, frames, result.sample_settings, [], shared.end)
                try:
                    candidate = _build_rom(mod, timeline, settings, plan, shared=shared)
                except ValueError as exc:
                    if not str(exc).startswith('ARM code overlaps graphics tables.'):
                        raise
                else:
                    result = candidate
                    search.best_score = score

    report(progress, None, 'Verifying the optimized mix with the converter renderer')
    pcm = render_plan(timeline, settings, result.prepared, result.events, result.frames, progress)
    np.testing.assert_array_equal(pcm, search.render(result.prepared))
    measured = search.reference.score(pcm, FULL_BAND)
    result.report['full_song_optimization'] = {
        'starting_snr_db': baseline_score if math.isfinite(baseline_score) else None,
        'optimized_snr_db': measured if measured is not None and math.isfinite(measured) else None,
        'evaluated_mixes': search.evaluations,
    }
    return result

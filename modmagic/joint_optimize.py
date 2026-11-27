"""Search explicit four-voice arrangements and sample packets under one cartridge budget."""
from dataclasses import replace
from itertools import chain, combinations, islice
import time

import numpy as np

from .convert import prepare
from .control_bake import baked_proposals
from .detail_refine import complementary_proposals, detail_proposals, excerpt_proposals
from .joint_rewrite import Rewrite, joint_proposals
from .packed_events import UnplayableRewrite
from .progress import report
from .slack_controls import control_upgrades
from .slack_quality import quality_upgrades
from .sample_regions import region_proposals
from .z_encoder import CandidateDoesNotFit


class SearchTimeUp(Exception):
    """A voluntary search deadline. User cancellation propagates separately."""


def until(progress, deadline):
    def checkpoint(fraction, message):
        report(progress, fraction, message)
        if deadline is not None and time.monotonic() >= deadline:
            raise SearchTimeUp()
    return checkpoint


def _restore_history(result, base, search):
    data = dict(result.report)
    for field in ('z_refinement', 'z_restart'):
        if field in base.report:
            data.setdefault(field, base.report[field])
    data['z_optimization'] = dict(base.report.get('z_optimization', {}),
                                  distance=search.song_rows[data['rom_sha256']][-1],
                                  occupied_bytes=data['used_bytes'])
    return replace(result, report=data)


def _reinvest(mod, settings, donor, exclude, priorities):
    """Try higher-precision packets at the same geometry against the rewritten controls."""
    for sid in priorities:
        opt = donor.sample_settings[sid-1]
        if sid in exclude or opt.locked or opt.mute or opt.force_codec or opt.codec == 'native':
            continue
        current = donor.prepared[sid]
        for bits in (8, 4):
            if bits == current.bits:
                continue
            revised = replace(opt, codec='pcm', bits=bits, divide=current.divide)
            packet = prepare(mod.samples[sid-1], revised, settings.filter)
            extra = len(packet.packed) - len(current.packed)
            if (len(packet.pcm) != len(current.pcm) or packet.loop_start != current.loop_start
                    or not 0 < extra <= 32768 - donor.report['used_bytes']):
                continue
            bank, options = donor.prepared.copy(), donor.sample_settings.copy()
            bank[sid], options[sid-1] = packet, revised
            yield sid, bank, options


def _complementary_pairs(base, rows, before, depth):
    """Combine disjoint packet upgrades whose measured error changes can offset each other."""
    offered = 0
    for (left, a), (right, b) in combinations(rows, 2):
        if any(x > old and y > old for old, x, y in zip(before, a, b)):
            continue
        if set(left.instruments) & set(right.instruments):
            continue
        if left.events is not base.events and right.events is not base.events:
            continue
        changed = [{i for i, (p, q) in enumerate(zip(base.prepared, move.prepared)) if p is not q}
                   for move in (left, right)]
        if changed[0] & changed[1] or 0 in changed[1]:
            continue
        bank, options = left.prepared.copy(), left.options.copy()
        for sid in changed[1]:
            bank[sid], options[sid-1] = right.prepared[sid], right.options[sid-1]
        yield Rewrite(left.label + ' + ' + right.label, 'paired quality upgrades',
                      (*left.instruments, *right.instruments), bank,
                      right.events if left.events is base.events else left.events, options,
                      left.estimated_saving + right.estimated_saving, False)
        offered += 1
        if offered >= 4 * depth:
            return


def _spend_trials(base, singles, rows, before, depth):
    # Make room for pairs even when the inexpensive single-edit generator
    # offers more options than the physical packing budget can examine.
    tried_pairs = set()
    def pairs():
        for move in _complementary_pairs(base, rows, before, depth):
            if move.label not in tried_pairs:
                tried_pairs.add(move.label)
                yield move
    for index, move in enumerate(singles, 1):
        yield move
        if index % 8 == 0:
            yield from islice(pairs(), 2)
    yield from pairs()


def _quality_choices(samples, controls):
    # Interleave a few sample edits with individual note edits. Both searches
    # get time even when only the other one has a long list of proposals.
    samples, controls = iter(samples), iter(controls)
    while True:
        yield from islice(samples, 3)
        control = next(controls, None)
        if control is None:
            yield from samples
            return
        yield control


def _spend_quality(mod, settings, base, evaluate, search, checked, challenge, log):
    """Spend the selected cartridge's headroom and reprice from every accepted winner."""
    depth = settings.trace_depth + 1
    while base.report['used_bytes'] < 32768:
        checked(None, f"Looking for quality upgrades in {32768 - base.report['used_bytes']:,} free bytes")
        log['rounds'] += 1
        presence = evaluate.presence_details(base)
        priorities = sorted((sid for sid in presence if sid), key=lambda sid: (-presence[sid], sid))
        before = search.song_rows[base.report['rom_sha256']][:4]
        rows = []
        samples = quality_upgrades(mod, settings, base, priorities=priorities, depth=depth, progress=checked)
        controls = control_upgrades(base, evaluate, depth=depth, progress=checked)
        singles = _quality_choices(samples, controls)
        for move in _spend_trials(base, singles, rows, before, depth):
            if log['proposals'] >= log['trial_limit']:
                log['stop_reason'] = 'trial_limit'
                return base
            log['proposals'] += 1
            trial = challenge(base, move.prepared, move.options, move.events, move.instruments,
                              move.label, 'quality_spend')
            if trial is None:
                continue
            log['packed_trials'] += 1
            if search.selected_result is trial:
                log['accepted'].append(dict(label=move.label, before_bytes=base.report['used_bytes'],
                                            after_bytes=trial.report['used_bytes'], decision=search.screened[-1]['decision'],
                                            rom_sha256=trial.report['rom_sha256']))
                base = trial
                break
            errors = search.screened[-1]['errors4']
            if move.kind != 'paired quality upgrades' and any(v < old for v, old in zip(errors, before)):
                rows.append((move, errors))
        else:
            log['stop_reason'] = 'no_verified_upgrade'
            return base
    log['stop_reason'] = 'full'
    return base


def finish_search(mod, timeline, settings, incumbent, build, evaluate, search, progress=None, *, deadline=None):
    """Shared production and benchmark entry. The first measured seed is always playable."""
    depth = settings.trace_depth + 1
    if incumbent.report['rom_sha256'] not in search.song_rows:
        evaluate(incumbent, 'five-axis starting point', ())
    search.promote(incumbent)
    selected = incumbent
    started = time.monotonic()
    # Keep time for the actual winner, even when the preceding exploration
    # creates room late. A tiny wall budget still returns its verified seed.
    remaining = max(0., deadline - started) if deadline is not None else 0.
    reserve = remaining * (.5 if incumbent.report['used_bytes'] <= 32736 else .2)
    checked = until(progress, deadline - reserve if deadline is not None else None)
    old_progress = evaluate.progress
    profile = build.event_profile
    seen = {incumbent.report['rom_sha256']}
    audit = dict(proposed=0, overflow=0, unplayable=0, duplicates=0, tested=[], budget_expired=False)

    def challenge(base, bank, options, events, instruments, label, kind, exact=False):
        nonlocal selected
        checked(None, f'Packing {label}')
        audit['proposed'] += 1
        try:
            trial = build.build_events(bank, options, events, base.frames)
        except UnplayableRewrite:
            audit['unplayable'] += 1
            return None
        except CandidateDoesNotFit:
            trial = None
            if (kind in ('quality_spend', 'musical_detail') and base.report.get('event_compaction')
                    and events is base.events):
                # A historical player can have its own instruction format. Only
                # reuse that fixed layout for a packet edit with identical events.
                from .z_cartridge import FixedSectionLayout
                trial = FixedSectionLayout(base).try_build(bank, options)
            if trial is None:
                audit['overflow'] += 1
                return None
        key = trial.report['rom_sha256']
        if kind == 'repack':
            audit['unchanged_schedule_bytes'] = trial.report['used_bytes']
            if not base.report.get('joint_event_schedule'):
                trial.report.pop('joint_event_schedule', None)
        if key in seen:
            audit['duplicates'] += 1
            return None
        seen.add(key)
        if exact and not np.array_equal(evaluate.pcm8(base), evaluate.pcm8(trial)):
            if kind == 'repack':
                raise ValueError('Packing the unchanged event schedule altered the rendered song.')
            # A predictor can miss a join with fractional phase. Treat it as
            # a lossy alternative and require the ordinary mixed-audio tests.
            exact = False
        edge = dict(parent=base.report['rom_sha256'], child=key, instrument=instruments[0] if instruments else 0,
                    axis=3, edit=label)
        selected = search.consider(trial, selected, evaluate, stage=label, edge=edge,
                                   affected_cues=instruments)
        audit['tested'].append(dict(kind=kind, label=label, instruments=list(instruments),
                                    rom_sha256=key, used_bytes=trial.report['used_bytes'],
                                    verified_exact=exact, accepted=selected is trial))
        return trial

    try:
        evaluate.progress = checked
        build.set_event_profile(incumbent.report.get('event_approximation', {}).get('profile'))
        # Establish a fair byte price for the original instructions. Historic
        # cartridges can have a different packer or a hand-compacted layout.
        donors = []
        repacked = challenge(incumbent, incumbent.prepared, incumbent.sample_settings, incumbent.events, (),
                             'Repack unchanged playback instructions', 'repack', exact=True)
        if repacked is not None and repacked.report['used_bytes'] < incumbent.report['used_bytes']:
            donors.append((repacked, 'repack', ()))
        measured_detail = []
        singles = chain(detail_proposals(incumbent,settings,evaluate,depth,checked),
                        excerpt_proposals(mod,incumbent,settings,evaluate,depth,checked))
        for move in singles:
            trial = challenge(incumbent,move.prepared,move.options,move.events,move.instruments,
                              move.label,move.kind)
            if trial is not None:
                measured_detail.append((move,search.screened[-1]['errors4']))
        before_detail = search.song_rows[incumbent.report['rom_sha256']][:4]
        for move in complementary_proposals(incumbent,measured_detail,before_detail,depth):
            challenge(incumbent,move.prepared,move.options,move.events,move.instruments,
                      move.label,move.kind)
        proposals = chain(joint_proposals(incumbent, depth=depth, progress=checked),
                          baked_proposals(incumbent, depth=depth, progress=checked),
                          region_proposals(mod, settings, incumbent, depth=depth, progress=checked))
        for proposal in proposals:
            trial = challenge(incumbent, proposal.prepared, proposal.options, proposal.events,
                              proposal.instruments, proposal.label, proposal.kind, proposal.exact)
            if trial is not None and trial.report['used_bytes'] < incumbent.report['used_bytes']:
                donors.append((trial, proposal.label, proposal.instruments))
        if donors:
            presence = evaluate.presence_details(incumbent)
            priorities = sorted((sid for sid in presence if sid), key=lambda sid: (-presence[sid], sid))
            # Keep both the cheapest rewrite and the one closest to the retained mix.
            candidates = {r['child']: r for r in search.screened}
            donors.sort(key=lambda pair: pair[0].report['used_bytes'])
            strongest = min(donors, key=lambda pair: candidates[pair[0].report['rom_sha256']]['errors4'][3])
            chosen = list({d[0].report['rom_sha256']: d for d in [strongest, *donors[:depth]]}.values())
            for donor, label, affected in chosen:
                upgrades = _reinvest(mod, settings, donor, affected, priorities)
                for sid, bank, options in islice(upgrades, 2 * depth):
                    challenge(donor, bank, options, donor.events, (*affected, sid),
                              f'{label} + restore sample {sid}', 'reinvest')
        selected = _restore_history(selected, incumbent, search)
        selected = search.explore(mod, settings, selected, build, evaluate, checked)
    except SearchTimeUp:
        audit['exploration_budget_expired'] = True
        audit['budget_expired'] = deadline is not None and time.monotonic() >= deadline
        selected = search.selected_result
    finally:
        evaluate.progress = old_progress
        build.set_event_profile(profile)
    free = 32768 - selected.report['used_bytes']
    spend = dict(initial_free_bytes=free, final_free_bytes=free, reserved_seconds=reserve,
                 rounds=0, proposals=0, trial_limit=48*depth, packed_trials=0, accepted=[])
    prior_overflow, prior_duplicates, prior_unplayable = audit['overflow'], audit['duplicates'], audit['unplayable']
    try:
        checked = until(progress, deadline)
        evaluate.progress = checked
        build.set_event_profile(selected.report.get('event_approximation', {}).get('profile'))
        selected = _spend_quality(mod, settings, selected, evaluate, search, checked, challenge, spend)
    except SearchTimeUp:
        spend['stop_reason'] = 'time_budget'
        audit['budget_expired'] = True
        selected = search.selected_result
    finally:
        evaluate.progress = old_progress
        build.set_event_profile(profile)
    spend.update(final_free_bytes=32768-selected.report['used_bytes'], overflow=audit['overflow']-prior_overflow,
                 duplicates=audit['duplicates']-prior_duplicates, unplayable=audit['unplayable']-prior_unplayable)
    audit['quality_spend'] = spend
    result = _restore_history(selected, incumbent, search)
    audit['elapsed_seconds'] = time.monotonic() - started
    result.report['joint_search'] = audit
    return result

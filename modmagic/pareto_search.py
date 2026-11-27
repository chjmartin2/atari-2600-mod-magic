"""Explore legal neighbours of measured minima in discrete encoder settings."""
from dataclasses import replace
import hashlib
from itertools import islice

import numpy as np

from .pareto_space import ParetoSpace, dominates
from .progress import report
from .section_search import as_fixed_section
from .section_trace import SectionBook
from .z_encoder import CandidateDoesNotFit, _sample_edits, _storage_id


class ParetoSearch:
    def __init__(self, scorer, callback=None):
        self.space = ParetoSpace(scorer.original, scorer.rate, scorer.presence_groups())
        self.callback = callback
        self.local = {}
        self.parents = {}
        self.song_rows = {}
        self._whole_z = {}
        self._partial_parents = {}
        self.screened = []
        self.edges = []
        self.pending_edge = None
        self.incumbents = {}
        self.selected_result = None
        self.incumbent_history = []
        self.measured_scopes = {}
        self.sequence = 0
        if callback:
            callback(self.space.summary())

    @staticmethod
    def _keep_extremes(records, axes):
        # Keep the playable representatives small. The complete numeric archive
        # survives even for instruments with hundreds of distinct packet choices.
        if records:
            keys = {min(records, key=lambda k: (records[k][0][i], k)) for i in range(axes)}
            for key in records.keys() - keys:
                del records[key]

    def record(self, result, stage, instruments, pcm, z, spans):
        key = result.report['rom_sha256']
        event = self.space.observe(pcm, z, candidate_id=key, occupied_bytes=result.report['used_bytes'],
                                   stage=stage, instruments=instruments, spans=spans)
        self.measured_scopes[(key, tuple(sorted(set(instruments))))] = event['scope']
        if not event['fresh']:
            return
        self.sequence = event['sequence']
        if not instruments and self.pending_edge is not None and self.pending_edge['child'] == key:
            event['branch'] = self.pending_edge
        if self.callback:
            self.callback(event)
        if not instruments:
            self.song_rows[key] = tuple(event['values'])
            self._whole_z[hashlib.sha256(np.ascontiguousarray(pcm)).digest()] = z
            records = self.parents
            entry = (event['values'], result)
            axes = 5
        elif len(instruments) == 1:
            sid = instruments[0]
            records = self.local.setdefault(sid, {})
            entry = ([*event['values'], event['bytes']], result.prepared[sid], result.sample_settings[sid-1])
            axes = 6
        else:
            return
        for obsolete in event['removed']:
            records.pop(obsolete, None)
        if event['on_frontier']:
            records[key] = entry
            self._keep_extremes(records, axes)

    def promote(self, result, instruments=()):
        """Record an incumbent change after the encoder has applied its acceptance rules."""
        key = result.report['rom_sha256']
        scope = self.measured_scopes[key, tuple(sorted(set(instruments)))]
        if scope == 'song':
            self.selected_result = result
        if self.incumbents.get(scope) == key:
            return
        self.incumbents[scope] = key
        event = dict(after=self.sequence, scope=scope, incumbent=key)
        self.incumbent_history.append(event)
        if self.callback:
            self.callback(event.copy())

    def _publish_screen(self, row):
        row['after'] = self.sequence
        self.screened.append(row)
        if self.callback:
            self.callback(dict(screened_trial=row.copy()))

    def consider(self, trial, incumbent, evaluate, *, stage, edge, instruments=(), explore_z=False, affected_cues=()):
        """Screen one packed ROM. A four-coordinate veto cannot promote a cartridge."""
        key = trial.report['rom_sha256']
        before = self.song_rows[incumbent.report['rom_sha256']]
        pcm = None
        known_z = None
        viable = True
        row = dict(edge, stage=stage, bytes=trial.report['used_bytes'], incumbent=incumbent.report['rom_sha256'])
        if hasattr(evaluate, 'pcm8'):
            report(getattr(evaluate, 'progress', None), None, f'Checking four mix errors · {stage}')
            pcm = evaluate.pcm8(trial)
            errors, worst = self.space.song_errors(pcm)
            digest = hashlib.sha256(np.ascontiguousarray(pcm)).digest()
            known_z = self._whole_z.get(digest)
            if known_z is None and hasattr(evaluate, 'cached_whole_z'):
                known_z = evaluate.cached_whole_z(digest)
            row.update(errors4=list(errors), worst_cue_instrument=worst)
            viable = all(value <= old for value, old in zip(errors, before[:4], strict=True))
            if not viable and known_z is None and not explore_z:
                # A different set of edits may benefit from the losing candidate's
                # bank. Retain the best observed parent on each measured cheap axis.
                self._partial_parents[key] = (errors, trial)
                self._keep_extremes(self._partial_parents, 4)
                row.update(z_source='skipped', decision='four-axis veto')
                self._publish_screen(row)
                return incumbent

        if instruments:
            evaluate(trial, stage, instruments)
        # Complete map edges have two fully measured endpoints. A partial
        # parent's actual ID is always available in the screening audit.
        show_edge = edge['parent'] in self.song_rows and key not in self.song_rows
        self.pending_edge = edge if show_edge else None
        try:
            if known_z is None:
                evaluate(trial, stage, ())
                row['z_source'] = 'scored'
            else:
                self.record(trial, stage, (), pcm, known_z, ((0, len(pcm)),))
                row['z_source'] = 'cached'
        finally:
            self.pending_edge = None
        if show_edge:
            self.edges.append(edge)
        self._partial_parents.pop(key, None)
        after = self.song_rows[key]
        row.setdefault('errors4', list(after[:4]))
        row['z'] = after[4]
        wins_tie = before == after and trial.report['used_bytes'] < incumbent.report['used_bytes']
        if dominates(after, before) or wins_tie:
            identical = wins_tie and pcm is not None and np.array_equal(pcm, evaluate.pcm8(incumbent))
            protected = identical or evaluate.preserves(incumbent, trial)
            if protected and not identical and (incumbent.report.get('joint_event_schedule')
                                               or trial.report.get('joint_event_schedule')):
                if hasattr(evaluate, 'rewrite_cue_owners'):
                    owners = evaluate.rewrite_cue_owners(incumbent, trial, (*instruments, *affected_cues))
                else:
                    owners = (sid for sid in evaluate.presence_groups() if sid)
                affected_cues = tuple(sorted(set(affected_cues).union(owners)))
            if protected and affected_cues and not identical:
                original = evaluate.presence_details(incumbent, affected_cues)
                revised = evaluate.presence_details(trial, affected_cues)
                worsened = [sid for sid, old in original.items()
                            if sid not in revised or not evaluate.presence_accepts(revised[sid], old)]
                if worsened:
                    row['worsened_instrument_cues'] = worsened
                    protected = False
            if protected:
                incumbent = trial
                self.promote(trial)
                row['decision'] = 'identical playback, smaller ROM' if identical else 'selected'
            elif getattr(evaluate, 'last_detail_veto', None):
                row['decision'] = 'musical detail veto'
                row['musical_detail_veto'] = evaluate.last_detail_veto
            else:
                row['decision'] = 'presence veto'
        else:
            row['decision'] = 'five-axis veto' if viable else 'four-axis veto'
        self._publish_screen(row)
        return incumbent

    def _alternatives(self, mod, settings, parent, sid, axis):
        packet = parent.prepared[sid]
        current = _storage_id(packet)
        values = self.local.get(sid, {})
        for key in sorted(values, key=lambda k: (values[k][0][axis], k)):
            _, candidate, option = values[key]
            if _storage_id(candidate) != current:
                yield 'local minimum', candidate, option
        # Resuming a previously optimized ROM may skip the sample sweep. Visit
        # the two immediate selector/gain neighbours even with no local history.
        option = parent.sample_settings[sid-1]
        section = as_fixed_section(packet)
        if isinstance(section.trace_book, SectionBook) or packet.bits in (4, 8, 16):
            yield from islice(_sample_edits(mod, sid, settings, packet, option, None, 1), 2)

    def explore(self, mod, settings, incumbent, build, evaluate, progress):
        from .z_cartridge import FixedSectionLayout
        evaluate(incumbent, 'five-axis starting point', ())
        self.promote(incumbent)
        presence = evaluate.presence_details(incumbent)
        active = [i for i in sorted(presence, key=lambda k: (-presence[k], k))
                  if i and not incumbent.sample_settings[i-1].locked and not incumbent.sample_settings[i-1].mute
                  and len(mod.samples[i-1].pcm)]
        if not active:
            return incumbent
        depth = settings.trace_depth + 1
        attempts = set()
        measured_ids = set(self.song_rows)
        original_layout = build.fixed_sections
        original_profile = build.event_profile
        selected = incumbent
        try:
            for turn in range(5 * depth):
                axis = (3, 2, 1, 0, 4)[turn % 5]
                # Equal coordinates break deterministically. The next step can
                # branch from a newly discovered whole-song extreme immediately.
                parents = self.parents if axis == 4 else self.parents | self._partial_parents
                key = min(parents, key=lambda k: (parents[k][0][axis], k))
                parent = parents[key][1]
                build.set_event_profile(parent.report.get('event_approximation', {}).get('profile'))
                build.fixed_sections = FixedSectionLayout(parent) if parent.report.get('event_compaction') else None
                start = turn % len(active)
                measured = False
                for sid in active[start:] + active[:start]:
                    for label, packet, option in self._alternatives(mod, settings, parent, sid, axis):
                        signature = (key, sid, _storage_id(packet))
                        if signature in attempts or signature[2] == _storage_id(parent.prepared[sid]):
                            continue
                        attempts.add(signature)
                        prepared, options = parent.prepared.copy(), parent.sample_settings.copy()
                        prepared[sid], options[sid-1] = packet, option
                        if isinstance(packet.trace_book, SectionBook):
                            prepared = [as_fixed_section(p) for p in prepared]
                        try:
                            if parent.report.get('joint_event_schedule'):
                                old = parent.prepared[sid]
                                if (len(old.pcm), old.divide, old.loop_start) != (len(packet.pcm), packet.divide,
                                                                                 packet.loop_start):
                                    continue
                                trial = build.build_events(prepared, options, parent.events, parent.frames)
                                trial.report['joint_event_schedule'] = parent.report['joint_event_schedule']
                            else:
                                trial = build(prepared, options)
                        except CandidateDoesNotFit:
                            continue
                        trial_id = trial.report['rom_sha256']
                        if trial_id in measured_ids:
                            continue
                        measured_ids.add(trial_id)
                        stage = f'Pareto neighbour · sample {sid} · {label}'
                        report(progress, None, stage)
                        edge = dict(parent=key, child=trial_id, instrument=sid, axis=axis, edit=label)
                        selected = self.consider(trial, selected, evaluate, stage=stage, edge=edge,
                                                 instruments=(sid,), explore_z=axis == 4)
                        measured = True
                        break
                    if measured:
                        break
        finally:
            build.set_event_profile(original_profile)
            build.fixed_sections = original_layout
        if selected is not incumbent:
            data = dict(selected.report)
            for field in ('z_refinement', 'z_restart'):
                if field in incumbent.report:
                    data[field] = incumbent.report[field]
            data['z_optimization'] = dict(incumbent.report['z_optimization'],
                                          distance=self.song_rows[data['rom_sha256']][-1],
                                          occupied_bytes=data['used_bytes'])
            selected = replace(selected, report=data)
        return selected

    def summary(self, selected):
        totals = dict(trials=len(self.screened), whole_z_skipped=0, whole_z_cached=0, whole_z_scored=0)
        for row in self.screened:
            totals['whole_z_' + row['z_source']] += 1
        return dict(self.space.summary(), branches=self.edges.copy(), selected=selected.report['rom_sha256'],
                    screened=self.screened.copy(), screening=totals,
                    incumbents=self.incumbents.copy(), incumbent_history=self.incumbent_history.copy())

    def close(self):
        self.space.close()

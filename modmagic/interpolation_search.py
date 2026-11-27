"""Compare source-sample interpolation proposals using the exporter's whole-song scorer."""
from .joint_optimize import SearchTimeUp
from .progress import WorkUnits, report
from .z_encoder import CandidateDoesNotFit


FACTORS = tuple(range(2, 9))
NATIVE_LABEL = 'Original PCM8 · native sample lengths'


def search_interpolations(planner, measure, progress=None, *, checkpoint=None, anchor_z=None,
                          individual_native=False):
    ids = tuple(planner.eligible_ids)
    audit = dict(factors=list(FACTORS), instruments=list(ids), complete=False, trials=[])
    if not ids:
        audit.update(complete=True, reason='No eligible instruments')
        return audit
    outcomes = {}
    solo_factors=(1,*FACTORS) if individual_native else FACTORS
    total = 1 + len(FACTORS) + (len(ids) * len(solo_factors) if len(ids) > 1 else 0)

    def trial(factors, label):
        key = tuple(sorted(factors.items()))
        if key in outcomes:
            return outcomes[key]
        done = len(outcomes)
        message = WorkUnits(f'Interpolation {done+1}/{total} · {label}', done, total, 'interpolation candidates')
        report(checkpoint or progress, None, message)
        entry = dict(name=label, factors=dict(key))
        try:
            bank = planner.trial(factors)
            row = measure(bank, label)
        except CandidateDoesNotFit as exc:
            entry.update(status='infeasible', reason=str(exc))
            row = None
        if row is None:
            entry.setdefault('status', 'infeasible')
            entry.setdefault('reason', 'Cartridge did not fit the physical player')
        else:
            entry.update(status='guard veto' if row['guard_vetoes'] else 'scored',
                         rom_sha256=row['rom_sha256'], whole_z=row['whole_z'])
            if 'bank_used_bytes' in row:
                entry['bank_used_bytes'] = row['bank_used_bytes']
        audit['trials'].append(entry)
        result = entry.get('whole_z') if entry['status'] == 'scored' else None
        outcomes[key] = result
        return result

    try:
        native = trial(dict.fromkeys(ids, 1), NATIVE_LABEL)
        for factor in FACTORS:
            trial(dict.fromkeys(ids, factor), f'Interpolation · all eligible instruments {factor}×')

        # Audition each instrument in the same mix. Only individually beneficial
        # edits enter the combination pass, which must earn its own song score.
        improvements = []
        for sid in ids:
            scores = []
            for factor in solo_factors:
                z = trial({sid: factor}, f'Interpolation · instrument {sid} at {factor}×')
                if z is not None:
                    scores.append((z, factor))
            if scores:
                z, factor = min(scores)
                if anchor_z is None or z < anchor_z:
                    improvements.append((z, sid, factor))
        if len(improvements) > 1:
            improvements.sort()
            best_z, sid, factor = improvements[0]
            retained = {sid: factor}
            total += len(improvements) - 1
            for _, sid, factor in improvements[1:]:
                proposal = {**retained, sid: factor}
                label = ', '.join(f'#{i} {k}×' for i, k in sorted(proposal.items()))
                z = trial(proposal, 'Interpolation · combined '+label)
                if z is not None and z < best_z:
                    retained, best_z = proposal, z
        report(progress,None,WorkUnits('Completed whole-song interpolation comparisons',
                                      len(outcomes),len(outcomes),'interpolation candidates'))
        audit.update(complete=True, native_z=native)
    except SearchTimeUp:
        audit['reason'] = 'Search time limit reached'
    return audit

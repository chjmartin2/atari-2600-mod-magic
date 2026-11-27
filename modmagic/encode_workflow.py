"""User choices about how to search, independent of cartridge playback settings."""
from dataclasses import dataclass, replace
import math


WORKFLOWS = ('Optimize cartridge', 'Optimize all samples, then refine cartridge')
FIT_MIX_SCOPE = 'sample-fit:song'


def _sample_pass_event(event):
    """Keep fitted mixes and the final export's independent reference windows in separate scopes."""
    if event.get('scope','').startswith('fit:'):
        return event
    event=dict(event)
    if event.get('scope')=='song':
        event['scope']=FIT_MIX_SCOPE
    if event.get('selected') and event.get('selected_scope','song')=='song':
        event['selected_scope']=FIT_MIX_SCOPE
    for field in ('frontiers','incumbents'):
        if 'song' in event.get(field,{}):
            mapping=dict(event[field])
            mapping[FIT_MIX_SCOPE]=mapping.pop('song')
            event[field]=mapping
    if event.get('points'):
        event['points']=[_sample_pass_event(row) for row in event['points']]
    return event


@dataclass(frozen=True)
class EncodeWorkflow:
    fit_samples: bool = False
    use_saved: bool = True
    compare_grain_scores: bool = False

    def inputs(self, settings, options):
        if self.use_saved:
            return settings,options
        return (replace(settings,trace_source='') if settings.trace_source else settings,
                [replace(o,trace_reuse=False) if o.trace_reuse else o for o in options])

    def sample_pass(self, mod, timeline, settings, options, progress, playback_spf, cues, on_candidate):
        if not self.fit_samples:
            return None, None
        from .fit import FORMAT_CHOICES, fit_cartridge
        formats = tuple(FORMAT_CHOICES.values())
        if settings.cartridge_target == 'tracker':
            # The physical Encore stores these packets directly. Other dictionaries
            # expand to PCM on the SD bank and cannot buy extra storage space.
            formats = (('pcm', 8), ('pcm', 4), ('vq16', 8))
        publish=(lambda event:on_candidate(_sample_pass_event(event))) if on_candidate else None
        _, audit, bank = fit_cartridge(mod, timeline, settings, options, progress, quality='best fit',
                                     formats=formats, playback_spf=playback_spf, reference_cues=cues,
                                     on_candidate=publish, return_bank=True)
        fields=('fits','used_bytes','changes','optimization_objective','note','instruments','openmpt48_fit',
                'song_zimtohrli_dtw_distance','song_total_snr_db')
        summary = {k: audit[k] for k in fields if k in audit}
        # The fitter uses positive infinity for mathematically exact SNR. JSON
        # readers need the same null + exact flag used by cartridge sample rows.
        def json_snr(row):
            result=dict(row)
            for key in ('snr_db','openmpt_cue_snr_db','song_total_snr_db'):
                snr=result.get(key)
                if snr is not None and not math.isfinite(snr):
                    result[key]=None
                    result[key.removesuffix('_db')+'_exact']=snr==math.inf
            return result
        summary=json_snr(summary)
        if 'instruments' in summary:
            summary['instruments']=[json_snr(row) for row in summary['instruments']]
        summary['rom_sha256'] = bank.report['rom_sha256'] if bank is not None else None
        return bank, summary

    def summary(self, sample_pass=None):
        details=dict(use_saved_cartridges=self.use_saved, optimize_all_samples=self.fit_samples,
                     sample_pass=sample_pass)
        if self.compare_grain_scores:
            details['compare_grain_scores']=True
        return details

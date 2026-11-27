"""Fitting start points with trained dictionaries, using the user's instrument constraints."""
from dataclasses import replace

from .convert import prepare
from .playback_analysis import prepare_for_song
from .progress import report
from .z_encoder import _vq_seed, CandidateDoesNotFit


def trained_starts(mod,timeline,settings,requested,incumbent,build,progress=None):
    """Train dictionaries only after their byte-identical geometry is known to fit."""
    # Use the already packed samples for muted, locked, explicitly constrained
    # or special-codec instruments. The optional seeds cannot change these.
    used={v.sample for _,voices in timeline.ticks for v in voices if v.sample and v.volume}
    editable=sorted(i for i in used if not (requested[i-1].locked or requested[i-1].mute
                    or requested[i-1].force_codec or requested[i-1].trace_reuse)
                    and requested[i-1].codec in ('pcm','auto','vq16'))
    if not editable or all(incumbent.prepared[i].bits==8 and incumbent.prepared[i].divide==1
                           for i in editable):
        return
    profile=incumbent.report.get('event_approximation',{}).get('profile')
    build.set_event_profile(profile)

    def train(result):
        prepared=result.prepared.copy()
        options=result.sample_settings.copy()
        changed=False
        for i in editable:
            if prepared[i].bits!=16:
                continue
            opt=replace(options[i-1],codec='vq16',bits=8)
            sample=prepare_for_song(mod,build.timeline,settings,options,i-1,opt,progress)
            if sample.bits==16 and sample.packed!=prepared[i].packed:
                prepared[i],options[i-1]=sample,opt
                changed=True
        if changed:
            try:
                return build(prepared,options)
            except CandidateDoesNotFit:
                # Training can change dictionary sharing across instruments.
                pass
        return None

    trained=train(incumbent)
    if trained is not None:
        yield trained,'Trained VQ16 on the starting layout'
    profiles=[profile]
    if (profile is None and incumbent.report['event_bytes']>incumbent.report['sample_bytes']
            and not any(requested[i-1].locked for i in used)):
        profiles.append('row-exact')
    for profile in profiles:
        build.set_event_profile(profile)
        for mixed in (True,False):
            kind='trained VQ16 and PCM4' if mixed else 'PCM4'
            for divisor in (1,2,3,4,6,8,12,16):
                prepared=incumbent.prepared.copy()
                options=incumbent.sample_settings.copy()
                label=f'{kind}, /{divisor}, {profile or "exact"} controls'
                report(progress,None,'Packing '+label)
                try:
                    for i in editable:
                        original=requested[i-1]
                        opt=replace(original,bits=4,codec='pcm',divide=max(divisor,original.divide))
                        if settings.start or settings.end:
                            opt=replace(opt,tail_limit=0)
                        sample=prepare(mod.samples[i-1],opt,settings.filter)
                        if mixed and 256+(len(sample.pcm)+15)//16 < len(sample.packed):
                            clean=prepare(mod.samples[i-1],replace(opt,bits=8),settings.filter)
                            sample=_vq_seed(clean)
                            opt=replace(opt,codec='vq16',bits=8)
                        prepared[i],options[i-1]=sample,opt
                    result=build(prepared,options)
                except ValueError as exc:
                    if isinstance(exc,CandidateDoesNotFit) or '65,535 points' in str(exc):
                        continue
                    raise
                if mixed:
                    fitted=train(result)
                    if fitted is not None:
                        yield fitted,label
                    else:
                        yield result,label
                else:
                    yield result,label
                break

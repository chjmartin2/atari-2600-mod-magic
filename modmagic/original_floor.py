"""Find compatible Original Harmony masters and compare their actual DAC output."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import struct

from .convert import REFERENCE_FIELDS, SampleSettings, Settings
from .progress import report


def _compatible_settings(saved, requested):
    if requested.trace_source and requested.trace_source!=saved.trace_source:
        return False
    if requested.trace_pool_limit and requested.trace_pool_limit!=saved.trace_pool_limit:
        return False
    if not requested.trace_sections and saved.trace_sections:
        return False
    if requested.event_codec!='auto' and requested.event_codec!=saved.event_codec:
        return False
    search={'auto_fit','trace_depth','trace_source','trace_pool_limit','trace_sections','event_codec','output_dither',*REFERENCE_FIELDS}
    return all(value==getattr(saved,k) for k,value in asdict(requested).items() if k not in search)


def _accepts_samples(info, options, archive, *, fresh_bits=8):
    stored=[SampleSettings(**fields) for fields in info.get('samples',[])]
    original=[SampleSettings(**fields) for fields in info.get('encoder_requested_samples',info.get('samples',[]))]
    if len(stored)!=len(options) or len(original)!=len(options):
        return False
    if any((o.locked or o.force_codec) and s!=o for o,s in zip(options,stored)):
        return False
    if list(options) in (stored,original):
        return True
    if not archive:
        return False
    # Historical curated masters saved the optimized packet controls as inputs.
    # Only the untouched Studio recipe may adopt those choices. Source gain,
    # loop and mute must still match both the archived request and its packets.
    fresh=SampleSettings(bits=fresh_bits)
    for opt,actual,old in zip(options,stored,original):
        if opt!=fresh:
            if opt!=old or opt!=actual:
                return False
        elif any(getattr(source,k)!=getattr(fresh,k) for source in (actual,old)
                 for k in ('gain','normalize','mute','trim','preserve_loop','priority')):
            return False
    return True


def _adapt(seed, mod, timeline, settings):
    from .original_master import retime_original_seed
    if Settings(**seed.report['settings']).output_dither!=settings.output_dither:
        from .original_master import retarget_original_seed
        seed=retarget_original_seed(seed,mod,timeline,settings)
    seed=retime_original_seed(seed,mod,timeline,settings)
    if settings.reference_mode=='native8':
        from .original_master import native_scoring_seed
        seed=native_scoring_seed(seed)
    return replace(seed,report=dict(seed.report,settings=asdict(settings)))


def floor_decision(check, before_bytes=None, after_bytes=None):
    """Preserve watched details and instrument presence before comparing DTW."""
    before,after=check['incumbent'],check['trial']
    a=(before[-1],before[0]); b=(after[-1],after[0])
    eligible=check['presence_preserved'] and check['detail_preserved']
    compact=(before_bytes is not None and after_bytes is not None and after_bytes<before_bytes and
             check['incumbent_pcm8_sha256']==check['trial_pcm8_sha256'])
    select=eligible and (b<a or (a==b and check['no_regression'] and (not check['equivalent_axes'] or compact)))
    tradeoff=(not check['no_regression'] if select else
              any(y<x for x,y in zip(before,after)) or check['trial_presence']<check['incumbent_presence'])
    return dict(selected=select,tradeoff=bool(tradeoff),lossless_compaction=compact)


def original_floor(mod,timeline,settings,options,target,previous,profile_seed,progress,*,fresh_bits=8,strict_previous=False):
    """Verify each usable master and elect a compatible starting ROM on the original mix."""
    from .z_cartridge import read_cartridge,read_cartridge_bytes,verified_master_path
    candidates=[]
    audit=dict(candidates=[],comparisons=[])
    if settings.cartridge_target!='harmony':
        raise ValueError('An Original Harmony quality floor needs the 32 KiB tracker.')
    if not mod.path.is_file():
        if strict_previous:raise ValueError('The source MOD is required to verify the starting cartridge.')
        return None,audit
    requested=[asdict(o) for o in options]
    archive_options=options
    def include(seed,label,recover=False):
        nonlocal archive_options
        if recover and list(options)==seed.sample_settings and seed.report.get('encoder_requested_samples'):
            archive_options=[SampleSettings(**x) for x in seed.report['encoder_requested_samples']]
        original_hash=seed.report['rom_sha256']
        adapted=_adapt(seed,mod,timeline,settings)
        key=adapted.report['rom_sha256']
        for i,(other,_,_) in enumerate(candidates):
            if other==key:
                if label=='verified master':
                    candidates[i]=(key,label,adapted)
                    audit['candidates'][i]['verified_master']=True
                return
        candidates.append((key,label,adapted))
        audit['candidates'].append(dict(source=label,original_rom_sha256=original_hash,rom_sha256=key,
                                        dither_rebuilt=seed.report['settings'].get('output_dither',False)!=settings.output_dither,
                                        clock_migrated=bool(adapted.report.get('clock_migration'))))

    if previous is not None:
        old=Settings(**previous.report['settings'])
        if _compatible_settings(old,settings) and _accepts_samples(previous.report,options,False):
            try:
                source=read_cartridge_bytes(previous.rom,previous.report,mod,timeline,old)
                include(source,'in-memory export',True)
            except (ValueError,KeyError,TypeError,IndexError,struct.error) as exc:
                if strict_previous:raise
                audit.setdefault('unavailable',[]).append(dict(source='in-memory export',reason=str(exc)))
        elif strict_previous:
            raise ValueError('The existing cartridge must match the source, settings and sample options.')
    files=[]
    if profile_seed and profile_seed[2]==requested and _compatible_settings(Settings(**profile_seed[1]),settings):
        files.append(('project',Path(profile_seed[0])))
    if target is not None: files.append(('last export',Path(target)))
    files.append(('verified master',verified_master_path(mod)))
    for label,path in files:
        if not path.is_file() and label!='project':continue
        archive=label=='verified master'
        try:
            info=json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
            old=Settings(**info['settings'])
            if label!='project' and info.get('encoder_objective')!='zimtohrli-presence':
                audit.setdefault('unavailable',[]).append(dict(source=label,reason='Different optimization objective.'))
                continue
            if not _compatible_settings(old,settings):
                audit.setdefault('unavailable',[]).append(dict(source=label,reason='Different playback settings or explicit search controls.'))
                continue
            if not _accepts_samples(info,archive_options if archive else options,archive,fresh_bits=fresh_bits):
                audit.setdefault('unavailable',[]).append(dict(source=label,reason='Different requested instrument settings.'))
                continue
            report(progress,None,f'Verifying Original Harmony {label}')
            seed=read_cartridge(path,mod,timeline,old)
            try:
                include(seed,label,not archive)
            except ValueError as exc:
                if old.output_dither==settings.output_dither:raise
                audit.setdefault('unavailable',[]).append(dict(source=label,reason=str(exc)))
        except (OSError,ValueError,KeyError,TypeError,IndexError,struct.error) as exc:
            if label=='project':raise
            audit.setdefault('unavailable',[]).append(dict(source=label,reason=str(exc)))
    if not candidates:return None,audit
    candidates.sort(key=lambda item:item[1]!='verified master')
    best=candidates[0][2]
    audit['anchor']=best.report['rom_sha256']
    if len(candidates)>1:
        from .song_snr import SongReference
        from .z_context import ZRenderScorer
        from .z_render import make_renderer
        from .pareto_space import ParetoSpace
        from .musical_detail import compare_decoded_pcm
        scorer=ZRenderScorer(SongReference(mod,timeline,settings,progress),timeline,settings,render=make_renderer(),progress=progress)
        try:
            space=ParetoSpace(scorer.original,scorer.rate,scorer.presence_groups())
            current_z=scorer(best,'current Original Harmony quality floor')
            for key,label,trial in candidates[1:]:
                trial_z=scorer(trial,label)
                check=compare_decoded_pcm(scorer,space,scorer.pcm8(best),scorer.pcm8(trial),before_z=current_z,after_z=trial_z)
                choice=floor_decision(check,best.report['used_bytes'],trial.report['used_bytes'])
                audit['comparisons'].append(dict(check,trial_rom=key,baseline_rom=best.report['rom_sha256'],**choice))
                if choice['selected']:best,current_z=trial,trial_z
        finally:
            scorer.close()
    audit['selected']=best.report['rom_sha256']
    audit['selection_rule']='Start from the verified source master when compatible. Preserve watched cues and instrument presence, then compare whole-song stock DTW and RMS for ties.'
    return replace(best,report=dict(best.report,original_quality_floor=audit)),audit

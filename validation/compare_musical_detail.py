"""Evaluate separated cues, fixed historical ROMs and deliberately damaged mixtures."""
import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modmagic.musical_detail import DetailCue
from modmagic.audio import SCANLINE_RATE
from modmagic.pareto_space import ParetoSpace
from modmagic.z_scoring import StandardSongScorer


def controlled(rate=SCANLINE_RATE):
    t = np.arange(round(4*rate))/rate
    melody = 8*np.sin(2*np.pi*391.3*t) + 4*np.sin(2*np.pi*782.6*t)
    beat = t%.5
    drums = (65*np.exp(-beat/.075)*np.sin(2*np.pi*(62*beat + 1.4*(1.-np.exp(-beat/.024))))
             + 18*np.exp(-beat/.033)*np.random.default_rng(347).standard_normal(len(t)))
    def pcm(x):
        return np.clip(np.rint(x),-128,127).astype(np.int8)
    return {k:pcm(x) for k,x in dict(reference=melody+drums, mute_lead=drums, mute_drums=melody,
             half_lead=.5*melody+drums,half_drums=melody+.5*drums,louder_mix=1.5*(melody+drums)).items()}


def score_group(vectors,rate):
    original = vectors['reference']
    detail = DetailCue(original,rate)
    space = ParetoSpace(original,rate,{1:[(0,len(original))]})
    try:
        with StandardSongScorer(original,rate) as z:
            values = {}
            for name, candidate in vectors.items():
                axes, _ = space.song_errors(candidate)
                diff = original.astype(float)-candidate
                signal, noise = float(np.dot(original.astype(float),original)), float(np.dot(diff,diff))
                values[name] = dict(rms=float(axes[0]),mae=float(axes[1]),level_db=float(axes[2]),
                                    spectral_db=float(axes[3]),z=z.score(candidate),
                                    snr_db=10*np.log10(signal/noise) if noise else None,**detail.losses(candidate))
            return values
    finally:
        space.close()


def spectrum(pcm,rate):
    """Fixed dBFS scale for every version, including the signed error against the reference."""
    from PIL import Image
    n = 1024
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(pcm.astype(float),(n//2,n//2)),n)[::128]
    window = np.hanning(n)
    mag = np.abs(np.fft.rfft(frames*window,axis=1))*2/(128*window.sum())
    db = 20*np.log10(np.maximum(mag,1e-6))
    part = db[:,np.fft.rfftfreq(n,1/rate)<=4000]
    tone = np.rint(np.clip((part+63)/60,0,1)*255).astype(np.uint8).T[::-1]
    image = Image.fromarray(tone).convert('P')
    stops = np.array([[12,17,28],[34,42,80],[50,90,121],[51,157,152],[212,183,100],[255,239,182]])
    palette = np.stack([np.interp(np.linspace(0,len(stops)-1,256),np.arange(len(stops)),channel)
                        for channel in stops.T],axis=1).astype(np.uint8)
    image.putpalette(palette.ravel())
    output = BytesIO()
    image.save(output,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(output.getvalue()).decode('ascii')


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    history = ROOT/'work/metric-history/spectral'
    manifest = json.loads((history/'analysis.json').read_bytes())
    spans = {k:v for k,v in manifest['window_samples'].items() if k!='whole'}
    rate = manifest['rate']
    sessions = {name:{} for name in spans}
    with np.load(history/'mixed-pcm8.npz',allow_pickle=False) as archive:
        for name in archive.files:
            pcm = archive[name]
            assert pcm.dtype==np.int8 and sha256(pcm).hexdigest()==manifest['candidate'][name]['full_pcm8_sha256']
            for span,(a,b) in spans.items():
                sessions[span][name] = pcm[a:b].copy()
                if span=='cue':
                    assert sha256(pcm[a:b]).hexdigest()==manifest['candidate'][name]['cue_pcm8_sha256']
    sessions['controls'] = controlled(rate)
    scores = {name:score_group(vectors,rate) for name,vectors in sessions.items()}
    info = dict(rate_hz=rate, windows_samples=spans, synthetic_rate_hz=rate,
                variants=manifest['candidate'], scores=scores)
    (out/'scores.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    # The listening report embeds one native, signed PCM8 cue per switch position.
    # Identically clocked audio sources permit instantaneous sample-aligned switching.
    selected = ('reference','source_dual','current_dual','section_refit','vq-d2-b5-t2-s2',
                'omit4_dual','restore4_dual','louder4_dual')
    audio = {k:base64.b64encode(sessions['cue'][k]).decode('ascii') for k in selected}
    model = dict(scores={k:scores['cue'][k] for k in selected}, bytes=audio,rate=rate)
    for name,path in (('current','rhythm'),('retained','rhythm-retained')):
        if (out/path/'cue.npz').is_file():
            with np.load(out/path/'cue.npz',allow_pickle=False) as recent:
                assert np.array_equal(recent['reference'],sessions['cue']['reference'])
                for k in ('before','after'):
                    if k=='after' and np.array_equal(recent[k],recent['before']):
                        continue
                    key = name+'_'+k
                    model['bytes'][key] = base64.b64encode(recent[k]).decode('ascii')
                    model['scores'][key] = score_group({'reference':recent['reference'],k:recent[k]},rate)[k]
    for name in ('gui','retained'):
        study = out/('hook-'+name)
        if (study/'trial.json').is_file():
            trial = json.loads((study/'trial.json').read_bytes())
            key = trial['selected_by'].get('tone')
            if key:
                pcm = np.load(study/key[:12]/'cue.npy',allow_pickle=False)
                model['bytes']['hook_'+name] = base64.b64encode(pcm).decode('ascii')
                model['scores']['hook_'+name] = score_group({'reference':sessions['cue']['reference'],'hook':pcm},rate)['hook']
    model['spectra'] = {}
    ref = sessions['cue']['reference'].astype(np.int16)
    for name,encoded in model['bytes'].items():
        pcm = np.frombuffer(base64.b64decode(encoded),np.int8)
        model['spectra'][name] = [spectrum(pcm,rate),spectrum(ref-pcm,rate)]
    template = (ROOT/'validation/musical_detail_player.html').read_text(encoding='utf-8')
    (out/'Listen - Rhythm detail.html').write_text(template.replace('/*DATA*/null',json.dumps(model)),encoding='utf-8')
    print(json.dumps({'controls':scores['controls'], 'cue':{k:scores['cue'][k] for k in selected}},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)

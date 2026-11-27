"""Live five-axis measurements from the 48 kHz recording and its reference-defined cues."""
import math
import numpy as np

from .pareto_space import update_frontier


class RecordingReference:
    """Fixed reference power for comparisons with a succession of recordings."""
    block = 262144

    def __init__(self, reference):
        self.reference = reference
        sums = np.zeros(2)
        for i in range(0, len(reference), self.block):
            ref = reference[i:i+self.block].astype(np.float64)
            sums += ref.sum(), np.dot(ref, ref)
        self.power = sums[1] - sums[0]**2 / len(reference)

    def errors(self, audio):
        # Preserve the original block boundaries, sums, dot products and
        # reduction order. Scratch is private to this comparison's worker.
        n = len(self.reference)
        scratch = np.empty(min(n, self.block), np.float64)
        sums = np.zeros(3)
        for i in range(0, n, self.block):
            ref = self.reference[i:i+self.block]
            error = scratch[:len(ref)]
            np.subtract(ref, audio[i:i+len(ref)], dtype=np.float64, out=error)
            total = error.sum()
            squares = np.dot(error, error)
            np.abs(error, out=error)
            sums += total, squares, error.sum()
        noise = sums[1] - sums[0]**2 / n
        snr = float(10*np.log10(self.power/noise)) if min(self.power, noise) > 0 else None
        return dict(snr_db=snr, rms=math.sqrt(sums[1]/n), mae=float(sums[2]/n))


def recording_errors(reference, audio):
    return RecordingReference(reference).errors(audio)


class OpenMPTTrace:
    def __init__(self, callback=None):
        self.callback=callback
        self.points=[]
        self.frontiers={}
        self.leaders={}
        self.history=[]

    def add(self,key,name,used,errors,cues,z,vetoes,scope='song',*,auto_leader=True):
        values=[errors['rms'],errors['mae']]
        missing=[]
        for role in ('tone','attack'):
            observed=[cue[role] for cue in cues if cue[role] is not None]
            if not observed:
                missing.append(len(values))
            values.append(max(observed,default=0.))
        values.append(z)
        frontier=self.frontiers.setdefault(scope,{})
        update_frontier(frontier,key,values)
        row=dict(id=key,values=values,stage=name,bytes=used,metric_set='openmpt48',scope=scope,
                 sequence=len(self.points)+1,missing_axes=missing,guard_vetoes=vetoes)
        self.points.append(row)
        leader=self.leaders.get(scope)
        event=dict(row,frontier=list(frontier))
        if auto_leader and not vetoes and (leader is None or z<leader[1]):
            self.leaders[scope]=(key,z)
            self.history.append(dict(after=row['sequence'],scope=scope,incumbent=key))
            event['incumbents']={scope:key}
        if self.callback:
            self.callback(event)

    def summary(self,selected,scope='song',previous=None):
        previous=previous or {}
        offset=len(previous.get('points',[]))
        return dict(points=[*previous.get('points',[]),*(dict(p,sequence=p['sequence']+offset) for p in self.points)],
                    frontiers={**previous.get('frontiers',{}),**{k:list(v) for k,v in self.frontiers.items()}},
                    incumbents={**previous.get('incumbents',{}),**{k:v[0] for k,v in self.leaders.items()},scope:selected},
                    incumbent_history=[*previous.get('incumbent_history',[]),
                        *(dict(c,after=c['after']+offset) for c in self.history)],
                    selected=selected,selected_scope=scope)

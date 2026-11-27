"""Stock Zimtohrli comparisons of continuous four-channel renders."""
from collections import OrderedDict, defaultdict
import hashlib

import numpy as np

from .convert import render_result
from .dac import volume_dac
from .progress import report
from .z_scoring import StandardSongScorer


def _diverse_cues(pcm, width):
    """Select contrasting passages in the source, including detail inside a long sample."""
    length=len(pcm)
    if length <= width:
        return ((0,length),)
    starts=np.unique(np.linspace(0,length-width,min(96,2+length//width),dtype=np.int64))
    if len(starts)<=4:
        return tuple((int(s),int(s)+width) for s in starts)
    # Closely spaced spectra are averaged within each passage. Centering the
    # log-band powers makes a louder copy a poor source of novelty.
    size=min(512,width)
    taper=np.hanning(size)
    edges=np.unique(np.geomspace(1,size//2+1,15).astype(int))[:-1]
    profiles=[]
    rms=[]
    for start in starts:
        clip=pcm[start:start+width].astype(np.float32)
        blocks=np.lib.stride_tricks.sliding_window_view(clip,size)[::max(1,size//2)]
        power=np.mean(np.abs(np.fft.rfft(blocks*taper))**2,axis=0)
        bands=np.log1p(np.add.reduceat(power,edges))
        profiles.append(bands-bands.mean())
        rms.append(np.sqrt(np.mean(clip**2)))
    # Drop near-silent padding from scene selection. Tracker-triggered quiet
    # instruments still have their own independent cues.
    eligible=np.flatnonzero(np.asarray(rms)>=max(1.,.02*max(rms)))
    if not len(eligible):
        return ((0,width),)
    features=np.asarray(profiles)[eligible]
    first=int(np.argmin(np.sum((features-np.median(features,axis=0))**2,axis=1)))
    chosen=[first]
    nearest=np.full(len(features),np.inf)
    for _ in range(min(4,len(features))-1):
        nearest=np.minimum(nearest,np.sum((features-features[chosen[-1]])**2,axis=1))
        nearest[chosen]=-1
        chosen.append(int(np.argmax(nearest)))
    return tuple(sorted((int(starts[eligible[i]]),int(starts[eligible[i]])+width) for i in chosen))


class ZRenderScorer:
    """Score sample edits in their musical context and complete mixes on the full timeline."""

    def __init__(self, reference, timeline, settings, *, render=render_result, progress=None):
        self.original = np.asarray(reference.full_mix_values, dtype=np.int8)
        self.rate = reference.rate
        self.render = render
        self.dac = volume_dac(settings.dual_volume)
        self.output_dither = settings.output_dither
        self.progress = progress
        self.on_measurement = None
        self._render_cache = OrderedDict()
        self._distances = {}
        self._whole_scorer = None
        self._passage_scorers = OrderedDict()
        self._presence_references = {}
        self._presence_losses = {}
        self._presence_summaries=OrderedDict()
        self._presence_groups = None
        self._original_owners = getattr(reference, 'voice_owners', None)
        self._owner_schedule = None
        self._packet_owners = {}
        self.presence_evaluations = 0
        self._contexts = {}
        self.whole_evaluations = 0
        self.passage_evaluations = 0
        self.detail_seed = None
        self._detail_watch = None
        self.last_detail_veto = None

        # Segments include held notes and retriggers. Silence and zero tracker gains
        # are omitted when choosing passages, but all four voices remain in the PCM.
        end = settings.start + len(self.original) / self.rate
        segments = defaultdict(list)
        current = [None] * 4
        for time, voices in timeline.ticks:
            if time >= end:
                break
            for channel, voice in enumerate(voices):
                note = (voice.sample, voice.trigger) if voice.sample and voice.volume else None
                previous = current[channel]
                if previous is not None and previous[:2] == note:
                    continue
                if previous is not None and time > settings.start:
                    segments[previous[0]].append((max(0., previous[2]-settings.start),
                                                  time-settings.start))
                current[channel] = (*note, time) if note else None
        for previous in current:
            if previous:
                segments[previous[0]].append((max(0., previous[2]-settings.start),end-settings.start))
        self._segments = {sid: sorted(set(ranges)) for sid, ranges in segments.items()}
        self.active_instruments = frozenset(self._segments)

    def windows(self, instruments):
        instruments = tuple(sorted(set(instruments)))
        if instruments in self._contexts:
            return self._contexts[instruments]
        length = len(self.original)
        width = min(length, round(2.88 * self.rate))
        segments = sorted({pair for sid in instruments for pair in self._segments.get(sid, ())})
        if not segments or length <= width:
            spans = ((0, length),)
        else:
            longest = max(segments, key=lambda r: r[1] - r[0])
            anchors = (segments[0][0], segments[len(segments)//2][0], segments[-1][0],
                       (longest[0] + longest[1]) / 2)
            # Include the approach to a note. Overlapping passages are measured once.
            starts = sorted({min(length-width, max(0, round((t-.08)*self.rate))) for t in anchors})
            spans = []
            for start in starts:
                if spans and start < spans[-1][1]:
                    spans[-1] = (spans[-1][0], start+width)
                else:
                    spans.append((start,start+width))
            spans = tuple(spans)
        self._contexts[instruments] = spans
        return spans

    def pcm8(self, result):
        key = id(result)
        if key in self._render_cache:
            self._render_cache.move_to_end(key)
            return self._render_cache[key][1]
        if hasattr(self.render, 'pcm8'):
            pcm=self.render.pcm8(result)
        else:
            pcm=self.dac.pcm8(self.render(result),validate=True)
        if pcm.shape != self.original.shape or pcm.dtype != np.int8:
            raise ValueError('Expected a complete, sample-synchronous Atari render.')
        # Keep actual objects to prevent Python from reusing a cached object id.
        self._render_cache[key] = (result,pcm)
        if len(self._render_cache) > 3:
            self._render_cache.popitem(last=False)
        return pcm

    def presence_groups(self):
        if self._presence_groups is None:
            width=min(len(self.original),max(1,round(self.rate)))
            def span(t):
                start=min(len(self.original)-width,max(0,round((t-.12)*self.rate)))
                return start,start+width
            groups={}
            for sid,segments in self._segments.items():
                longest=max(segments,key=lambda pair:pair[1]-pair[0])
                times=(segments[0][0],segments[len(segments)//2][0],segments[-1][0],sum(longest)/2)
                groups[sid]=tuple(sorted({span(time) for time in times}))
            groups[0]=_diverse_cues(self.original,width)
            self._presence_groups=groups
        return self._presence_groups

    def presence_details(self,result,instruments=()):
        key=id(result)
        if key in self._presence_summaries:
            self._presence_summaries.move_to_end(key)
            scores=self._presence_summaries[key][1]
            return {sid:scores[sid] for sid in instruments if sid in scores} if instruments else scores.copy()
        scores=self.presence_details_pcm8(self.pcm8(result),instruments)
        if not instruments:
            self._presence_summaries[key]=(result,scores.copy())
            if len(self._presence_summaries)>3:
                self._presence_summaries.popitem(last=False)
        return scores

    def presence_details_pcm8(self,pcm,instruments=()):
        from .presence_metric import PresenceReference
        groups=self.presence_groups()
        scores={}
        for sid in sorted(set(instruments) or groups.keys()):
            spans=groups.get(sid,())
            if not spans:
                continue
            losses=[]
            for start,end in spans:
                span=(start,end)
                reference=self._presence_references.get(span)
                if reference is None:
                    reference=PresenceReference(self.original[start:end],self.rate)
                    self._presence_references[span]=reference
                clip=pcm[start:end]
                key=(span,hashlib.sha256(clip).digest())
                if key not in self._presence_losses:
                    self._presence_losses[key]=reference.score(clip)
                    self.presence_evaluations+=1
                losses.append(self._presence_losses[key])
            scores[sid]=sum(losses)/len(losses)
        return scores

    def presence(self,result,instruments=()):
        return self.balance_presence(self.presence_details(result,instruments))

    def rewrite_cue_owners(self, before, after, packet_ids):
        """Find original voices sounding through the edited packets in a shared schedule."""
        if self._original_owners is None or before.events != after.events:
            # Changed controls may alter phase long after the first changed frame.
            return self.active_instruments
        if self._owner_schedule is not after.events and self._owner_schedule != after.events:
            rewritten = dict(after.events)
            physical, original = [0]*4, [0]*4
            owners = defaultdict(set)
            for frame in sorted(self._original_owners.keys() | rewritten.keys()):
                for ch, sid in self._original_owners.get(frame, {}).items():
                    original[ch] = sid
                for ch, rec in rewritten.get(frame, {}).items():
                    physical[ch] = rec[0]
                for packet, owner in zip(physical, original):
                    if packet and owner:
                        owners[packet].add(owner)
            self._owner_schedule, self._packet_owners = after.events, owners
        # The trial and incumbent can descend from different search branches.
        # Include every packet that actually changed across the comparison.
        changed = set(packet_ids)
        for sid, (old, new) in enumerate(zip(before.prepared, after.prepared, strict=True)):
            if old is not new and (old.loop_start != new.loop_start or not np.array_equal(old.pcm, new.pcm)):
                changed.add(sid)
        return set().union(*(self._packet_owners.get(sid, ()) for sid in changed))

    @staticmethod
    def balance_presence(scores):
        # Give each tracker instrument one vote, independent of note count or
        # gain. Also retain a contribution from the worst-reproduced quarter.
        voices=sorted(v for i,v in scores.items() if i)
        if not voices:
            return scores.get(0,0.)
        worst=voices[3*len(voices)//4:]
        balanced=.75*sum(voices)/len(voices)+.25*sum(worst)/len(worst)
        return .8*balanced+.2*scores[0] if 0 in scores else balanced

    def measure_pcm8(self,pcm):
        """Measure a time-aligned, fully rendered candidate supplied by the sample tuner."""
        return self.whole_distance_pcm8(pcm),self.balance_presence(self.presence_details_pcm8(pcm))

    @staticmethod
    def presence_accepts(candidate,incumbent):
        return candidate <= incumbent+1e-9

    @staticmethod
    def packet_activity(pcm):
        """Distinguish silence, a constant source gated by notes, and a waveform."""
        if np.any(pcm!=pcm[0]):
            return 2
        return int(pcm[0]!=0)

    def detail_watch(self):
        if self._detail_watch is None and self.detail_seed is not None:
            from .musical_detail import DetailWatch
            self._detail_watch = DetailWatch(self.original, self.pcm8(self.detail_seed), self.rate,
                                             self.dac, self.presence_groups(), self.progress,
                                             dither=self.output_dither)
        return self._detail_watch

    def preserves(self,before,after):
        self.last_detail_veto = None
        donors=[]
        for sid in self._segments:
            previous=before.prepared[sid]
            revised=after.prepared[sid]
            if previous is not revised and self.packet_activity(revised.pcm)<self.packet_activity(previous.pcm):
                return False
            if (len(revised.packed)<len(previous.packed)
                    and not np.array_equal(revised.pcm,previous.pcm)):
                donors.append(sid)
        old=self.presence_details(before)
        new=self.presence_details(after)
        # A mix-wide improvement can hide a missing phrase in the instrument
        # that paid for the change. A smaller packet must preserve its own
        # mixed appearances as well as the aggregate.
        if not (self.presence_accepts(self.balance_presence(new),self.balance_presence(old))
                and all(self.presence_accepts(new[i],old[i]) for i in donors)):
            return False
        if getattr(self, 'detail_seed', None) is not None:
            watch = self.detail_watch()
            if not watch.preserves(self.pcm8(before), self.pcm8(after)):
                self.last_detail_veto = watch.vetoes[-1]
                return False
        return True

    def __call__(self, result, stage, instruments=()):
        report(self.progress, None, f'Zimtohrli: {stage}')
        pcm = self.pcm8(result)
        spans = self.windows(instruments) if instruments else ((0,len(self.original)),)
        total = 0.
        for start, end in spans:
            clip = pcm[start:end]
            key = (start,end,hashlib.sha256(clip).digest())
            if key not in self._distances:
                if not instruments:
                    self.whole_evaluations += 1
                    distance = self.whole_distance_pcm8(clip)
                else:
                    self.passage_evaluations += 1
                    span=(start,end)
                    if span not in self._passage_scorers:
                        self._passage_scorers[span]=StandardSongScorer(self.original[start:end],self.rate)
                        if len(self._passage_scorers)>12:
                            self._passage_scorers.popitem(last=False)[1].close()
                    self._passage_scorers.move_to_end(span)
                    distance=self._passage_scorers[span].score(clip)
                self._distances[key] = distance
            total += (end-start) * self._distances[key]
        distance = total / sum(b-a for a,b in spans)
        if self.on_measurement is not None:
            self.on_measurement(result, stage, instruments, pcm, distance, spans)
        return distance

    def whole_distance_pcm8(self, clip):
        """Stock DTW distance for a complete, sample-aligned signed PCM8 mix."""
        if clip.dtype!=np.int8 or clip.shape!=self.original.shape:
            raise ValueError('A full native PCM8 mix is required.')
        if self._whole_scorer is None:
            self._whole_scorer = StandardSongScorer(self.original,self.rate)
        return self._whole_scorer.score(clip)

    def cached_whole_z(self, pcm8_digest):
        """A full-duration DTW distance can already exist from a short song's local audition."""
        return self._distances.get((0, len(self.original), pcm8_digest))

    def close(self):
        if self._whole_scorer is not None:
            self._whole_scorer.close()
        self._render_cache.clear()
        for scorer in self._passage_scorers.values():
            scorer.close()
        self._passage_scorers.clear()
        self._presence_references.clear()
        self._presence_losses.clear()
        self._presence_summaries.clear()

    def measurements(self):
        return dict(native_rate=self.rate, reference_pcm8_sha256=hashlib.sha256(self.original).hexdigest(),
                    reference_frames=len(self.original), whole_evaluations=self.whole_evaluations,
                    passage_evaluations=self.passage_evaluations,presence_evaluations=self.presence_evaluations,
                    presence_native_sample_intervals=self.presence_groups() if self.presence_evaluations else {},
                    local_statistic='duration-weighted mean of stock DTW distances on merged native-sample intervals',
                    native_sample_intervals={','.join(map(str,ids)): spans for ids,spans in self._contexts.items()})

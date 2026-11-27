"""Interactive, asynchronous sample tuning on a private project draft."""
from dataclasses import asdict,replace
import queue
import threading
import time
from .status_layout import reserve_lines
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from .convert import plan_rom,Result,render_result,sample_storage,trace_layout
from .sample_preview import audition,PITCHES
from .module import CLOCK
from .audio import FPS,sample_rate,samples_per_frame
from .fit import FIT_OBJECTIVES, PRESENCE_Z, FORMAT_CHOICES as FORMATS, LIMITS, acceptable, usage_profiles, fit_cartridge
from .progress import Relay, Cancelled, StageEstimate, optimization_progress
from . import led_filter
from .playback_analysis import PlaybackAnalysis
from .song_snr import AUDIBLE_BAND, FULL_BAND, HIGH_HZ, LOW_HZ, SongReference, format_snr, render_plan
from .flex_search import DEPTHS
from .flex_trace import PATTERN_POINTS, POOL_SIZES, SELECTOR_BYTES

BG='#10151f';PANEL='#192230';INK='#e5edf7';MUTED='#9baac0';ACCENT='#66e0c2'


def format_name(option):
    return next((name for name,(codec,bits) in FORMATS.items()
                 if option.codec==codec and (codec!='pcm' or option.bits==bits)),option.codec)

def explicit_options(options):
    return [replace(o,codec='pcm') if o.codec=='auto' else o for o in options]


def _evaluate_draft(mod,timeline,settings,options,i,context,pitch,built,cached_scores,
                    song_reference,song_score_cache,playback_spf=None,*,progress):
    """Measure one tuner revision. Send auditions as soon as their audio is ready."""
    updated={}
    def fidelity(analysis,option,prepared):
        key=(tuple(asdict(option).values()),prepared.packed,prepared.trace_book)
        cached=cached_scores.get(analysis.index)
        if cached is not None and cached[0]==key:
            return cached[1]
        metrics=analysis.fidelity(option,prepared,progress)
        updated[analysis.index]=(key,metrics)
        return metrics

    source=mod.samples[i];option=options[i]
    period=(CLOCK/context[0][0]*2**(source.finetune/96) if context else 428) if pitch=='Song pitch' else PITCHES[pitch]
    audition_source=(replace(source,volume=min(64,round(context[0][1]*4/settings.gain)))
                     if pitch=='Song pitch' and context else source)
    analysis=PlaybackAnalysis(mod,timeline,settings,options,i)
    prepared=built.prepared[i+1] if built is not None else analysis.prepared(option,progress)
    metrics=fidelity(analysis,option,prepared)
    args=dict(filtered=settings.filter,period=period,master_gain=settings.gain,mixer_rate=settings.mixer_rate,prepared=prepared)
    a=audition(audition_source,option,atari=False,**args)
    b=audition(audition_source,option,atari=True,playback_spf=playback_spf,
               output_dither=settings.output_dither,dual_volume=settings.dual_volume,**args)
    progress(None,'Sample ready; calculating exact cartridge size')
    size=b[3]['stored_bytes']
    if built is not None:
        entries={row['sample']:row['stored_bytes'] for row in built.report['sample_analysis']}
        sizes=[entries.get(sid,0) for sid in range(1,len(options)+1)]
        size=sizes[i]
    progress.candidate(('quick',(i,None if built is not None else prepared,analysis.reference,metrics,a[:2],b[:2],size)))
    if built is not None:
        prepared,events,frames=built.prepared,built.events,built.frames
        used=built.report['used_bytes']
        resolved=options
    else:
        prepared,stream,events,frames,resolved,_,used=plan_rom(mod,timeline,settings,options,True,progress)
        sizes=sample_storage(prepared,trace_layout(prepared,stream,settings))[1:]
    progress.candidate(('size',(used,sizes)))
    snapshot=(settings.output_dither,settings.dual_volume,settings.trace_depth,settings.reference_mode,
              settings.reference_wav,settings.reference_wav_sha256,playback_spf,
              built.report['rom_sha256'] if built is not None else None,
              tuple(tuple(asdict(o).values()) for o in resolved))
    new_reference=None
    if song_score_cache is not None and song_score_cache[0]==snapshot:
        score=song_score_cache[1]
    elif settings.reference_mode=='openmpt48':
        from .openmpt_reference import load_reference
        from .openmpt_fit import RecordingSNR,instrument_snr,plan_bank
        from .openmpt_output import at_playback_rate,record_cartridge
        from .target_recording import pad_to_frames
        source,_=load_reference(mod,timeline,settings,progress)
        bank=built or plan_bank(timeline,settings,prepared,events,frames)
        audio=record_cartridge(bank,samples_per_frame=playback_spf,physical_encore=settings.cartridge_target=='tracker')
        length=max(len(source),len(audio))
        audio=pad_to_frames(audio,length)
        master=RecordingSNR(pad_to_frames(source,length))
        physical=at_playback_rate(bank,playback_spf,physical_encore=settings.cartridge_target=='tracker')
        score={FULL_BAND:master.full_snr(master.errors.errors(audio)),AUDIBLE_BAND:master.band_snr(audio),
               'instrument_cue_snr':instrument_snr(physical,master.source,audio)}
    else:
        if song_reference is None:
            new_reference=song_reference=SongReference(mod,timeline,settings,progress)
        pcm=render_plan(timeline,settings,prepared,events,frames,progress)
        score=song_reference.scores(pcm)
    progress.candidate(('song_snr',score))
    used={voice.sample for _,voices in timeline.ticks for voice in voices if voice.sample}
    for sid in sorted(used-{i+1}):
        analysis=PlaybackAnalysis(mod,timeline,settings,options,sid-1)
        metrics=fidelity(analysis,options[sid-1],prepared[sid])
        progress.candidate(('instrument_snr',(sid-1,sizes[sid-1],metrics)))
    return new_reference,(snapshot,score),updated


def _fit_draft(mod,timeline,settings,options,constraints,*,progress):
    fitted,report,bank=fit_cartridge(mod,timeline,settings,options,progress,**constraints,return_bank=True,
                                     on_candidate=lambda event:progress.candidate(('map',event)))
    return fitted,report,settings,bank


def _mix_draft(mod,timeline,draft_settings,settings,options,built,playback_spf=None,*,progress):
    # A short audition must use the dictionaries that will be in the full draft.
    from .convert import compile_events
    from .audio import playback_rate
    from .openmpt_output import at_playback_rate
    if built is not None:
        prepared,opts=built.prepared,built.sample_settings
    else:
        prepared,_,_,_,opts,_,_=plan_rom(mod,timeline,draft_settings,options,True,progress)
    _,events,frames=compile_events(timeline,prepared,settings,progress)
    switches=led_filter.schedule(timeline,settings,frames)
    report=dict(samples_per_frame=samples_per_frame(settings),settings=asdict(settings),
                led_filter=any(switches.values()),filter_events=list(switches.items()))
    result=Result(b'',prepared,events,frames,report,opts)
    result=at_playback_rate(result,playback_spf,physical_encore=settings.cartridge_target=='tracker')
    return render_result(result,progress),round(playback_rate(result.report))


class SampleTuner(tk.Toplevel):
    def __init__(self,app):
        # A previous destroyed Tk window may still be in a widget reference
        # cycle. Finalize it on the Tk thread before starting the next worker.
        import gc
        gc.collect()
        super().__init__(app);self.app=app;self.mod=app.mod;self.timeline=app.timeline
        self.settings=replace(app.settings(),auto_fit=False)
        self.target=app.cartridge_target.get()
        self.playback_spf=app.playback_spf()
        from .tracker import rom_budget
        self.rom_capacity=rom_budget(self.settings)
        self.opening_settings=self.settings
        self.original=[replace(o) for o in app.options];self.options=[replace(o) for o in app.options]
        # Include edits currently visible in the old panel, without committing.
        ids=app.samples.selection()
        if ids:
            from .convert import SampleSettings
            self.options[int(ids[0])]=SampleSettings(**{k:v.get() for k,v in app.svars.items()})
        # Legacy Auto can silently switch to VQ even with auto_fit=False.
        # Tuner drafts use explicit codecs so audition and export agree.
        self.options=explicit_options(self.options)
        self.built_z=app.matching_z_result(app.settings(),self.original)
        self.fitted_bank=None
        self.fitted_settings=None
        self.built_options=explicit_options(self.original)
        self.opening=[replace(o) for o in self.options]
        self.profiles=usage_profiles(self.timeline,self.settings)
        self.revision=0;self.pending=None;self.running=False;self.closed=False;self.loading=False
        self.cancel=threading.Event();self.messages=queue.Queue();self.debounce=None;self.timer=None
        self.quick=None;self.want_play=None;self.undo=[];self.last_report=None;self.quality_rows={}
        self.validated_revision=-1
        self.restore_validation=False;self.stopped=False
        self.song_reference=None
        self.song_score_cache=None
        self.instrument_scores={}
        self.instrument_cues={}
        self.mix_was_valid=False
        self.want_mix=False
        self.title('MOD MAGIC - Sample Tuner');self.configure(bg=BG)
        self.geometry(f'{min(1180,self.winfo_screenwidth()-80)}x{min(780,self.winfo_screenheight()-80)}')
        self.minsize(900,640);self.transient(app)
        self.format=tk.StringVar();self.divide=tk.IntVar(value=1);self.gain=tk.DoubleVar(value=1)
        self.quality_db=tk.IntVar(value=12);self.locked=tk.BooleanVar();self.mute=tk.BooleanVar()
        self.normalize=tk.BooleanVar();self.pitch=tk.StringVar(value='Song pitch')
        self.trace_pool=tk.IntVar(value=2048);self.trace_points=tk.IntVar(value=192)
        self.trace_width=tk.IntVar(value=3);self.priority=tk.DoubleVar(value=1.)
        self.trace_reuse=tk.BooleanVar()
        self.replay=tk.BooleanVar(value=False)
        self.fit_limit='balanced';self.fit_divide=16;self.fit_formats=set(FORMATS)
        self.fit_objective=PRESENCE_Z;self.fit_started=None;self.fit_fraction=0.
        self.fit_map_token=None
        self.fit_estimate=StageEstimate()
        self.fit_progress=tk.StringVar()
        self.status=tk.StringVar(value='Select an instrument. Changes stay here until Apply settings.')
        self.budget=tk.StringVar(value='Calculating exact ROM budget...')
        self.snr_label='Excerpt SNR' if self.settings.start or self.settings.end else 'Whole-song SNR'
        self.song_snr=tk.StringVar(value=f'{self.snr_label}: measuring…')
        self.detail=tk.StringVar();self.rate_text=tk.StringVar();self.gain_text=tk.StringVar()
        self.quality_text=tk.StringVar();self.heading=tk.StringVar()
        self.build_ui()
        populated=[i for i,s in enumerate(self.mod.samples) if len(s.pcm)]
        for i in populated:self.tree.insert('','end',iid=str(i),values=self.row(i))
        self.index=int(ids[0]) if ids and int(ids[0]) in populated else (populated[0] if populated else None)
        if self.index is not None:self.tree.selection_set(str(self.index));self.select()
        self.protocol('WM_DELETE_WINDOW',self.close)
        self.timer=self.after(30,self.poll)
        # Modal only for project editing: all tuner controls stay usable while
        # workers run. Cancel closes the draft without changing the project.
        if app.winfo_viewable():self.grab_set()

    def build_ui(self):
        top=ttk.Frame(self,padding=(18,12));top.pack(fill='x')
        ttk.Label(top,text='SAMPLE TUNER',font=('Segoe UI',20,'bold'),foreground=ACCENT).pack(side='left')
        ttk.Label(top,text=self.mod.title,foreground=MUTED).pack(side='right')
        bottom=ttk.Frame(self,padding=(18,10));bottom.pack(side='bottom',fill='x')
        self.budget_label=ttk.Label(bottom,textvariable=self.budget,foreground=ACCENT);self.budget_label.pack(anchor='w')
        reserve_lines(ttk.Label(bottom,textvariable=self.song_snr,foreground=ACCENT,wraplength=900)).pack(anchor='w')
        self.bar=ttk.Progressbar(bottom,maximum=self.rom_capacity);self.bar.pack(fill='x',pady=5)
        status_label=ttk.Label(bottom,textvariable=self.status,wraplength=1100,foreground=MUTED)
        reserve_lines(status_label)
        status_label.pack(anchor='w',fill='x')
        bottom.bind('<Configure>',lambda e:status_label.configure(wraplength=max(100,e.width-36)))
        fit_row=ttk.Frame(bottom);fit_row.pack(fill='x',pady=(4,0))
        self.fit_bar=ttk.Progressbar(fit_row,maximum=100,length=130)
        ttk.Label(fit_row,textvariable=self.fit_progress,foreground=ACCENT).pack(side='left',padx=(0,8))
        self.cancel_fit_button=ttk.Button(fit_row,text='Cancel optimization',command=self.stop)
        actions=ttk.Frame(bottom);actions.pack(fill='x',pady=(10,0))
        ttk.Button(actions,text='Optimization...',command=self.open_optimization,style='Accent.TButton').pack(
            side='left',padx=(0,8))
        ttk.Button(actions,text='Search map',command=self.show_search_map).pack(side='left')
        ttk.Button(actions,text='Undo optimization',command=self.undo_fit).pack(side='left',padx=8)
        ttk.Button(actions,text='Apply settings',command=self.apply,style='Accent.TButton').pack(side='right')
        ttk.Button(actions,text='Cancel',command=self.close).pack(side='right',padx=8)
        body=ttk.Panedwindow(self,orient='horizontal');body.pack(fill='both',expand=True,padx=18)
        left=ttk.Frame(body);viewport=ttk.Frame(body,padding=(18,0,0,0));body.add(left,weight=3);body.add(viewport,weight=4)
        canvas=tk.Canvas(viewport,bg=BG,highlightthickness=0,width=580)
        vertical=ttk.Scrollbar(viewport,orient='vertical',command=canvas.yview)
        vertical.pack(side='right',fill='y');canvas.pack(fill='both',expand=True)
        canvas.configure(yscrollcommand=vertical.set);right=ttk.Frame(canvas)
        window=canvas.create_window(0,0,window=right,anchor='nw')
        right.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>',lambda e:canvas.itemconfigure(window,width=e.width))
        canvas.bind('<MouseWheel>',lambda e:canvas.yview_scroll(-int(e.delta/120),'units'))
        ttk.Label(left,text='INSTRUMENTS',foreground=ACCENT).pack(anchor='w',pady=(0,8))
        holder=ttk.Frame(left);holder.pack(fill='both',expand=True)
        columns=('id','name','format','divide','bytes','snr','cue','protect')
        self.tree=ttk.Treeview(holder,columns=columns,show='headings',selectmode='browse')
        for key,label,width in zip(columns,('#','Instrument','Format','Rate','Bytes','Sample SNR','Cue SNR','Lock'),(28,100,86,40,65,76,72,38)):
            self.tree.heading(key,text=label);self.tree.column(key,width=width,minwidth=28,stretch=key=='name')
        scroll=ttk.Scrollbar(holder,orient='vertical',command=self.tree.yview)
        scroll.pack(side='right',fill='y');self.tree.pack(fill='both',expand=True)
        self.tree.configure(yscrollcommand=scroll.set);self.tree.bind('<<TreeviewSelect>>',self.select)
        self.tree.tag_configure('risk',foreground='#ffb38a')
        self.snr_help=reserve_lines(ttk.Label(left,foreground=MUTED,wraplength=480))
        self.snr_help.pack(anchor='w',pady=8)
        self.snr_columns()
        ttk.Button(left,text='Reset all to opening settings',command=self.reset_all).pack(anchor='w',pady=(0,8))
        ttk.Label(right,textvariable=self.heading,font=('Segoe UI',14,'bold')).pack(anchor='w')
        self.wave=tk.Canvas(right,height=130,bg=PANEL,highlightthickness=0);self.wave.pack(fill='x',pady=10)
        self.wave.bind('<Configure>',lambda e:self.draw_wave())
        play=ttk.Frame(right);play.pack(fill='x')
        ttk.Button(play,text='Original',command=lambda:self.play(False)).pack(side='left')
        ttk.Button(play,text='Processed',command=lambda:self.play(True),style='Accent.TButton').pack(side='left',padx=6)
        ttk.Button(play,text='Stop',command=self.stop).pack(side='left')
        ttk.Checkbutton(play,text='Replay on change',variable=self.replay).pack(side='left',padx=6)
        pitch=ttk.Frame(right);pitch.pack(fill='x',pady=(8,0))
        ttk.Label(pitch,text='Audition pitch').pack(side='left')
        box=ttk.Combobox(pitch,textvariable=self.pitch,values=('Song pitch',*PITCHES),state='readonly',width=17)
        box.pack(side='left',padx=8);box.bind('<<ComboboxSelected>>',lambda e:self.request())
        ttk.Button(pitch,text='Preview in song (6 s)',command=self.mix_preview).pack(side='left')
        reserve_lines(ttk.Label(right,textvariable=self.detail,foreground=ACCENT,wraplength=590)).pack(fill='x',pady=10)
        controls=ttk.Frame(right);controls.pack(fill='x')
        ttk.Label(controls,text='Storage format').grid(row=0,column=0,sticky='w')
        self.format_box=ttk.Combobox(controls,textvariable=self.format,values=tuple(FORMATS),state='readonly',width=18)
        self.format_box.grid(row=0,column=1,sticky='ew',padx=(12,0));self.format_box.bind('<<ComboboxSelected>>',self.edit)
        controls.columnconfigure(1,weight=1)
        self.rate_slider=self.scale(right,'Sample rate / detail',self.divide,1,16,1,self.rate_text)
        self.gain_slider=self.scale(right,'Instrument gain',self.gain,0,4,.05,self.gain_text)
        trace_row=ttk.Frame(right);trace_row.pack(fill='x',pady=4)
        self.trace_controls=[]
        for column,(label,var,values) in enumerate((
            ('Pool bytes',self.trace_pool,POOL_SIZES),
            ('Pattern points',self.trace_points,PATTERN_POINTS),
            ('Selector bytes',self.trace_width,SELECTOR_BYTES),
            ('Priority',self.priority,(.25,.5,1.,2.,4.)),
        )):
            ttk.Label(trace_row,text=label).grid(row=0,column=column,sticky='w',padx=(0,8))
            field=ttk.Combobox(trace_row,textvariable=var,values=values,width=8,state='readonly')
            field.grid(row=1,column=column,sticky='w',padx=(0,8))
            field.bind('<<ComboboxSelected>>',self.edit)
            if column<3:self.trace_controls.append(field)
        self.trace_reuse_box=ttk.Checkbutton(right,text='Reuse imported waveform pool',
                                              variable=self.trace_reuse,command=self.edit)
        self.trace_reuse_box.pack(anchor='w')
        self.native_slider=self.scale(right,'Native quality target',self.quality_db,6,30,1,self.quality_text)
        native_row=ttk.Frame(right);native_row.pack(fill='x',pady=(0,6))
        self.native_quality_box=ttk.Combobox(native_row,textvariable=self.quality_db,
            values=tuple(range(6,31)),state='readonly',width=5)
        self.native_quality_box.pack(side='left')
        self.native_quality_box.bind('<<ComboboxSelected>>',self.edit)
        ttk.Label(native_row,text='dB').pack(side='left',padx=5)
        self.native_button=ttk.Button(native_row,text='Use Native /1',command=self.use_native)
        self.native_button.pack(side='right')
        flags=ttk.Frame(right);flags.pack(fill='x',pady=6)
        for text,var in (('Protect from optimizer',self.locked),('Mute',self.mute),('Normalize',self.normalize)):
            ttk.Checkbutton(flags,text=text,variable=var,command=self.edit).pack(side='left',padx=(0,8))
        ttk.Button(right,text='Reset this instrument',command=self.reset_selected).pack(anchor='w')

    def scale(self,parent,label,variable,low,high,step,text):
        row=ttk.Frame(parent);row.pack(fill='x',pady=3)
        ttk.Label(row,text=label).pack(side='left');ttk.Label(row,textvariable=text,foreground=MUTED).pack(side='right')
        slider=tk.Scale(parent,from_=low,to=high,resolution=step,variable=variable,orient='horizontal',
                        showvalue=False,command=self.edit,bg=BG,fg=INK,troughcolor='#27384c',highlightthickness=0)
        slider.pack(fill='x');return slider

    def row(self,i):
        o=self.options[i];quality=self.quality_rows.get(i)
        return (i+1,self.mod.samples[i].name,format_name(o),f'/{o.divide}',
                quality[0] if quality else '-',format_snr(quality[1].get('snr_db')) if quality else '—',
                format_snr(self.instrument_cues.get(i+1)),
                'Yes' if o.locked else '')

    def snr_columns(self):
        master=self.settings.reference_mode=='openmpt48'
        self.tree.configure(displaycolumns=tuple(col for col in self.tree['columns'] if master or col!='cue'))
        cue=' Cue SNR compares the four-voice TIA mix to OpenMPT where the instrument plays.' if master else ''
        self.snr_help.configure(text='Sample SNR measures scheduled reads before TIA output.'+cue+
                                ' Orange marks samples outside the balanced limits.')

    def select(self,event=None):
        ids=self.tree.selection()
        if not ids:return
        index=int(ids[0])
        if event is not None and self.index==index:return
        self.index=index;o=self.options[self.index];self.loading=True
        self.format.set(format_name(o));self.divide.set(o.divide);self.gain.set(o.gain)
        self.quality_db.set(round(o.quality_db));self.locked.set(o.locked);self.mute.set(o.mute);self.normalize.set(o.normalize)
        self.trace_pool.set(o.trace_pool);self.trace_points.set(o.trace_points)
        self.trace_width.set(o.trace_width);self.priority.set(o.priority)
        self.trace_reuse.set(o.trace_reuse)
        self.loading=False;self.heading.set(f'{self.index+1:02}  {self.mod.samples[self.index].name}')
        self.labels();self.request()

    def labels(self):
        native=self.format.get()=='Native /1'
        for field in self.trace_controls:
            field.configure(state='readonly' if self.format.get()=='Flexible Trace' else 'disabled')
        self.trace_reuse_box.configure(state='normal' if self.format.get()=='Flexible Trace' and
                                       self.settings.trace_source and self.trace_pool.get()==2048 else 'disabled')
        self.rate_slider.configure(state='disabled' if native else 'normal')
        self.native_slider.configure(state='normal' if native else 'disabled')
        self.rate_text.set(f'/{self.divide.get()}  |  {100/self.divide.get():.0f}% of source rate')
        self.native_quality_box.configure(state='readonly' if native else 'disabled')
        self.native_button.configure(state='disabled' if native else 'normal')
        self.gain_text.set(f'{self.gain.get():.2f}x')
        self.quality_text.set(f'{self.quality_db.get()} dB  (higher = more detail)' if native
                              else 'Native only — choose Use Native /1 below')

    def use_native(self):
        self.format.set('Native /1');self.edit()

    def edit(self,event=None):
        if self.loading or self.index is None:return
        codec,bits=FORMATS[self.format.get()]
        if codec=='native':self.divide.set(1)
        updated=replace(self.options[self.index],codec=codec,bits=bits,divide=self.divide.get(),gain=round(self.gain.get(),2),
                        quality_db=self.quality_db.get(),locked=self.locked.get(),mute=self.mute.get(),normalize=self.normalize.get(),
                        vq_usage=True if codec=='vq16' else self.options[self.index].vq_usage,
                        trace_pool=self.trace_pool.get(),trace_points=self.trace_points.get(),
                        trace_width=self.trace_width.get(),priority=self.priority.get(),
                        force_codec=self.options[self.index].force_codec and codec==self.options[self.index].codec,
                        trace_reuse=self.trace_reuse.get() and self.trace_pool.get()==2048)
        self.labels()
        if updated==self.options[self.index]:return
        self.options[self.index]=updated;self.quality_rows.pop(self.index,None)
        self.tree.item(str(self.index),values=self.row(self.index));self.last_report=None
        self.request()

    def reset_selected(self):
        if self.index is None:return
        self.options[self.index]=replace(self.opening[self.index]);self.quality_rows.pop(self.index,None)
        self.tree.item(str(self.index),values=self.row(self.index));self.select()

    def reset_all(self):
        self.options=[replace(o) for o in self.opening];self.quality_rows.clear();self.last_report=None
        for i in self.tree.get_children():self.tree.item(i,values=self.row(int(i)),tags=())
        self.select()

    def sync_playback(self):
        """Keep the private draft and invalidate auditions made for an old clock."""
        if self.mod is not self.app.mod or self.target!=self.app.cartridge_target.get():
            if self.playback_spf is not None:
                self.playback_spf=None
                self.stop_work()
                self.quick=None
            self.status.set('Song or cartridge changed. Reopen the tuner for the current selection.')
            return
        spf=self.app.playback_spf()
        current=replace(self.app.settings(),auto_fit=False)
        if self.playback_spf==spf and current==self.opening_settings:
            return
        def update_rate(settings):
            # Keep draft-only fit settings when the new player supports them.
            dither=(settings.output_dither if current.cartridge_target=='harmony' and current.mixer_rate==15734
                    and settings.output_dither!=self.opening_settings.output_dither else current.output_dither)
            depth=current.trace_depth if settings.trace_depth==self.opening_settings.trace_depth else settings.trace_depth
            return replace(current,trace_depth=depth,output_dither=dither)
        self.settings=update_rate(self.settings)
        self.snr_columns()
        self.undo=[(options,update_rate(settings)) for options,settings in self.undo]
        from .tracker import rom_budget
        self.rom_capacity=rom_budget(current)
        self.bar.configure(maximum=self.rom_capacity)
        self.opening_settings=current
        self.playback_spf=spf
        self.built_z=self.app.matching_z_result(current,self.original)
        self.fitted_bank=None
        self.song_reference=self.song_score_cache=self.last_report=None
        self.instrument_scores.clear()
        self.quality_rows.clear()
        self.profiles=usage_profiles(self.timeline,self.settings)
        for i in self.tree.get_children():self.tree.item(i,values=self.row(int(i)),tags=())
        self.request()

    def request(self):
        if self.closed or self.index is None or self.playback_spf is None:return
        self.stopped=False;self.restore_validation=False
        if self.fit_started is not None:self.finish_fit('Optimization canceled')
        self.revision+=1;self.cancel.set();self.quick=None;self.pending=None
        self.instrument_cues={}
        for item in self.tree.get_children():self.tree.set(item,'cue','—')
        self.app.stop_audio();self.want_mix=False;self.want_play=True if self.replay.get() else None
        if self.debounce:self.after_cancel(self.debounce)
        self.detail.set('Preparing sample comparison...');self.budget.set('Calculating draft ROM budget...')
        self.song_snr.set(f'{self.snr_label}: measuring…')
        self.debounce=self.after(160,self.evaluate)

    def enqueue(self,kind,fn,args):
        self.restore_validation=kind in ('fit','mix') and self.validated_revision==self.revision
        self.stopped=False
        self.revision+=1;self.cancel.set();self.pending=(self.revision,kind,fn,args);self.kick()

    def kick(self):
        if self.running or self.pending is None or self.closed:return
        from .worker_process import run_isolated
        revision,kind,fn,args=self.pending;self.pending=None;self.cancel=threading.Event();self.running=True
        # A canceled worker may finish after Tk destroys the draft. Its last
        # references must belong to the queue, never to the window or widgets.
        messages=self.messages
        relay=Relay(lambda f,m:messages.put((revision,'progress',(f,m))),self.cancel)
        def run():
            def publish(event):
                messages.put((revision,*event))
            try:messages.put((revision,kind,run_isolated(fn,args,relay,on_candidate=publish)))
            except Cancelled:pass
            except Exception as error:messages.put((revision,'error',str(error)))
            finally:messages.put((revision,'finished',None))
        threading.Thread(target=run,daemon=True).start()

    def evaluate(self):
        self.debounce=None
        i=self.index
        args=(self.mod,self.timeline,self.settings,[replace(o) for o in self.options],i,
              self.profiles.get(i+1,()),self.pitch.get(),self.current_z_build(),self.instrument_scores.copy(),
              self.song_reference,self.song_score_cache,self.playback_spf)
        self.enqueue('budget',_evaluate_draft,args)

    def poll(self):
        if self.closed:return
        # A large frontier can deliver many complete candidates at once. Give
        # the canvas and Stop button event-loop time between queue batches.
        deadline=time.monotonic()+.008
        try:
            while time.monotonic()<deadline:
                revision,kind,value=self.messages.get_nowait()
                if kind=='finished':
                    self.running=False
                    if self.stopped and self.playback_spf is not None:self.status.set('Stopped.')
                    continue
                if revision!=self.revision:continue
                if kind=='progress':
                    fraction,message=value
                    if self.fit_started is not None:
                        self.fit_estimate.observe(message,time.monotonic())
                        if fraction is not None:self.fit_fraction=max(self.fit_fraction,fraction)
                    self.status.set(message)
                    if self.fit_map_token is not None:self.app.search_progress(self.fit_map_token,message)
                elif kind=='map':
                    if self.fit_map_token is not None:self.app.search_event(self.fit_map_token,value)
                elif kind=='error':
                    if self.fit_started is not None:
                        self.finish_fit('Optimization failed')
                        if self.validated_revision==self.fit_previous_revision:self.validated_revision=revision
                        else:self.request()
                        if self.winfo_viewable():messagebox.showwarning('Optimization failed',value,parent=self)
                    else:
                        self.detail.set('Cannot preview these settings: '+value)
                    self.status.set(value)
                elif kind=='quick':
                    i,prepared,reference,metrics,a,b,size=value
                    if prepared is None:prepared=self.current_z_build().prepared[i+1]
                    self.quick=(i,prepared,reference,metrics,a,b)
                    self.quality_rows[i]=(size,metrics)
                    self.tree.item(str(i),values=self.row(i),tags=() if acceptable(metrics) else ('risk',))
                    state='Within balanced limits' if acceptable(metrics) else 'Quality loss: audition carefully'
                    if self.options[i].mute:state='Muted'
                    self.detail.set(f'Isolated sample SNR {format_snr(metrics["snr_db"])}  |  Level {metrics["level_db"]:+.1f} dB\n'
                                    f'Played error {metrics["played_error"]:.2f}  |  Spectral error {metrics["spectral_error"]:.2f}  |  {state}\n'
                                    f'Song reads {metrics["used_points"]:,} / {metrics["stored_points"]:,} stored points at audible volume')
                    self.draw_wave()
                    if self.want_play is not None:self.play(self.want_play)
                elif kind=='size':
                    self.validated_revision=revision
                    used,sizes=value;self.show_budget(used)
                    for i in self.tree.get_children():self.tree.set(i,'bytes',f'{sizes[int(i)]:,}')
                    if self.want_mix:self.mix_preview()
                elif kind=='song_snr':
                    self.instrument_cues=value.get('instrument_cue_snr',{})
                    for sid,snr in self.instrument_cues.items():
                        if self.tree.exists(str(sid-1)):self.tree.set(str(sid-1),'cue',format_snr(snr))
                    master=self.settings.reference_mode=='openmpt48'
                    high=HIGH_HZ if master else min(HIGH_HZ,int(sample_rate(self.settings)/2))
                    measured=' vs OpenMPT at 48 kHz' if master else ' vs native PCM8'
                    dither='on' if self.settings.output_dither and self.settings.cartridge_target!='tracker' else 'off'
                    cue=''
                    if master and self.index+1 in value.get('instrument_cue_snr',{}):
                        cue=f'  |  Sample #{self.index+1} mixed cue {format_snr(value["instrument_cue_snr"][self.index+1])}'
                    self.song_snr.set(f'{self.snr_label}{measured}  |  Total {format_snr(value[FULL_BAND])}  |  '
                                      f'{LOW_HZ}-{high:,} Hz {format_snr(value[AUDIBLE_BAND])}{cue}  |  Output dither {dither}')
                elif kind=='instrument_snr':
                    i,size,metrics=value
                    self.quality_rows[i]=(size,metrics)
                    if self.tree.exists(str(i)):
                        self.tree.item(str(i),values=self.row(i),tags=() if acceptable(metrics) else ('risk',))
                elif kind=='budget':
                    new_reference,self.song_score_cache,updated=value
                    if new_reference is not None:self.song_reference=new_reference
                    self.instrument_scores.update(updated)
                    self.status.set(self.last_report['note'] if self.last_report else 'Draft only. Audition freely; Apply settings commits the choices. Original uses the source sample; Processed includes the TIA quantizer.')
                elif kind=='fit':
                    options,report,settings,bank=value
                    if not report['fits']:
                        self.finish_fit('100% complete | No valid fit')
                        if self.validated_revision==self.fit_previous_revision:self.validated_revision=revision
                        else:self.request()
                        self.status.set(report['note'])
                        if self.winfo_viewable():messagebox.showwarning('Cartridge size exceeded',report['note'],parent=self)
                        continue
                    self.finish_fit('100% complete')
                    self.undo.append(([replace(o) for o in self.options],self.settings))
                    self.options=options;self.settings=settings;self.last_report=report
                    self.fitted_bank=bank;self.fitted_settings=settings
                    self.quality_rows={x['sample']-1:(x['bytes'],x) for x in report['instruments']}
                    for i in self.tree.get_children():
                        q=self.quality_rows.get(int(i));self.tree.item(i,values=self.row(int(i)),tags=('risk',) if q and not acceptable(q[1]) else ())
                    self.select();self.status.set(report['note'])
                    self.show_budget(report['used_bytes'])
                elif kind=='mix':
                    if self.mix_was_valid:self.validated_revision=revision
                    if self.want_mix:
                        self.app.play(value[0],value[1],sample=True);self.status.set('Playing processed six-second excerpt with all four voices. Excerpt begins with retriggered samples.')
                    self.want_mix=False
        except queue.Empty:pass
        if self.fit_started is not None:
            now=time.monotonic()
            elapsed=int(now-self.fit_started)
            self.fit_bar['value']=100*self.fit_fraction
            self.fit_progress.set(optimization_progress(self.fit_fraction,self.fit_estimate.remaining(now))+
                                  f' | {elapsed//60}:{elapsed%60:02d} elapsed')
        self.kick();self.timer=self.after(30,self.poll)

    def show_budget(self,used):
        remaining=self.rom_capacity-used
        self.budget.set(f'Draft ROM: {used:,} / {self.rom_capacity:,} bytes  |  '+(f'{remaining:,} free' if remaining>=0 else f'{-remaining:,} over budget'))
        self.budget_label.configure(foreground=ACCENT if remaining>=0 else '#ffb38a');self.bar['value']=min(self.rom_capacity,used)

    def draw_wave(self):
        if not hasattr(self,'wave'):return
        c=self.wave;c.delete('all')
        if self.quick is None:return
        _,prepared,reference,_,_,_=self.quick;w=max(1,c.winfo_width());extent=max(1,len(reference.pcm))
        for p,center,color,label in ((reference,38,MUTED,'Original 8-bit /1 at current gain'),(prepared,102,ACCENT,'Stored waveform')):
            c.create_line(0,center,w,center,fill='#344257');c.create_text(6,center-28,text=label,fill=color,anchor='w')
            ids=np.linspace(0,len(p.pcm)-1,min(600,len(p.pcm))).astype(int);points=[]
            for index in ids:points.extend((index*p.divide/extent*w,center-float(p.pcm[index])*.19))
            if len(points)>3:c.create_line(*points,fill=color)

    def play(self,processed):
        if self.playback_spf is None:return
        if self.quick is None:
            if self.stopped:self.request()
            self.want_play=processed;return
        self.want_play=None;pcm,rate=self.quick[5 if processed else 4]
        self.app.play(pcm,rate,sample=True)
        self.status.set((f'Processed through the TIA at {self.playback_spf*FPS:,.2f} Hz.' if processed else 'Original source sample at 44,100 Hz.')
                        +' Loops audition for 3 seconds; one-shots play to the end.')

    def stop(self):
        self.app.stop()

    def stop_work(self):
        if self.closed:return False
        active=bool(self.running or self.pending or self.debounce or self.want_play is not None or self.want_mix)
        valid=self.validated_revision==self.revision or self.restore_validation
        self.revision+=1
        if valid:self.validated_revision=self.revision
        self.restore_validation=False;self.stopped=True
        self.cancel.set();self.pending=None;self.want_play=None;self.want_mix=False;self.replay.set(False)
        if self.debounce:
            self.after_cancel(self.debounce);self.debounce=None
        if self.fit_started is not None:
            self.finish_fit('Optimization stopped')
        if not valid:
            self.budget.set('Draft budget check stopped.')
        if self.quick is None:self.detail.set('Sample comparison stopped.')
        if 'measuring' in self.song_snr.get():self.song_snr.set(f'{self.snr_label}: stopped')
        self.status.set('Stopping…' if self.running else 'Stopped.')
        return active

    def show_search_map(self):
        if self.grab_current() is self:
            self.grab_release()
        self.app.show_search_map()

    def open_optimization(self):
        if self.fit_started is not None:return
        window=tk.Toplevel(self)
        window.title(f'Optimize to fit {self.rom_capacity//1024} KiB')
        window.transient(self);window.resizable(False,False)
        panel=ttk.Frame(window,padding=18);panel.pack(fill='both',expand=True)

        def choice(row,label,variable,values,width=45):
            ttk.Label(panel,text=label).grid(row=row,column=0,sticky='w',padx=(0,14),pady=4)
            box=ttk.Combobox(panel,textvariable=variable,values=values,state='readonly',width=width)
            box.grid(row=row,column=1,sticky='ew',pady=4)
            return box

        divide=tk.StringVar(value=f'/{self.fit_divide}')
        choice(0,'Max sample reduction',divide,tuple(f'/{n}' for n in range(1,17)))
        names={'No fidelity minimum':'best fit',**{k.title():k for k in LIMITS if k!='best fit'}}
        limit=tk.StringVar(value=next(label for label,key in names.items() if key==self.fit_limit))
        choice(1,'Fidelity limits',limit,tuple(names))
        objective=tk.StringVar(value=FIT_OBJECTIVES[self.fit_objective])
        choice(2,'Optimize for',objective,tuple(FIT_OBJECTIVES.values()))
        depth=tk.StringVar(value=DEPTHS[self.settings.trace_depth].name)
        choice(3,'Search depth',depth,tuple(level.name for level in DEPTHS))
        dither=tk.BooleanVar(value=self.settings.output_dither)
        check=ttk.Checkbutton(panel,text='Dither final TIA output',variable=dither)
        check.grid(row=4,columnspan=2,sticky='w',pady=5)
        if self.settings.cartridge_target=='tracker':
            dither.set(False);check.state(['disabled'])
            ttk.Label(panel,text='The physical Encore player uses undithered dual-volume output.',foreground=MUTED).grid(row=5,columnspan=2,sticky='w')
        elif self.settings.mixer_rate!=15734:
            check.state(['disabled'])
            ttk.Label(panel,text='Dither requires one mixer update per scanline.',foreground=MUTED).grid(row=5,columnspan=2,sticky='w')

        formats=ttk.LabelFrame(panel,text='Allowed sample formats',padding=8)
        formats.grid(row=6,columnspan=2,sticky='ew',pady=(8,4))
        enabled={label:tk.BooleanVar(value=label in self.fit_formats) for label in FORMATS}
        presets={'All formats':set(FORMATS),'PCM only':{'PCM 8-bit','PCM 4-bit'},
                 'VQ16 only':{'VQ16 shapes'},'Native /1 only':{'Native /1'},
                 'Trace24 only':{'Trace24'},'Flexible Trace only':{'Flexible Trace'}}
        preset=tk.StringVar()
        preset_box=ttk.Combobox(formats,textvariable=preset,values=tuple(presets),state='readonly')
        preset_box.grid(row=0,columnspan=2,sticky='ew',pady=(0,6))
        formats.columnconfigure(0,weight=1);formats.columnconfigure(1,weight=1)

        def selected():
            return {label for label,var in enabled.items() if var.get()}

        def update_preset():
            labels=selected()
            preset.set(next((label for label,members in presets.items() if members==labels),'Custom'))
            go.state(['!disabled' if labels else 'disabled'])

        def apply_preset(event):
            members=presets[preset.get()]
            for label,var in enabled.items():var.set(label in members)
            update_preset()

        preset_box.bind('<<ComboboxSelected>>',apply_preset)
        for i,(label,var) in enumerate(enabled.items()):
            ttk.Checkbutton(formats,text=label,variable=var,command=update_preset).grid(
                row=1+i//2,column=i%2,sticky='w',padx=(0,12))

        ttk.Label(panel,text='Protected and muted instruments keep their settings. Total SNR removes DC offset.',
                  foreground=MUTED,wraplength=460).grid(row=7,columnspan=2,sticky='w',pady=(4,8))
        actions=ttk.Frame(panel);actions.grid(row=8,columnspan=2,sticky='e')

        def close():
            window.destroy()
            if self.winfo_viewable():self.grab_set()

        def start():
            self.fit_formats=selected()
            self.fit_limit=names[limit.get()]
            self.fit_divide=int(divide.get()[1:])
            self.fit_objective=next(key for key,label in FIT_OBJECTIVES.items() if label==objective.get())
            settings=replace(self.settings,output_dither=dither.get(),
                             trace_depth=next(i for i,level in enumerate(DEPTHS) if level.name==depth.get()))
            close()
            self.optimize(settings)

        ttk.Button(actions,text='Cancel',command=close).pack(side='left',padx=6)
        go=ttk.Button(actions,text='Go',command=start,style='Accent.TButton')
        go.pack(side='left')
        update_preset()
        window.protocol('WM_DELETE_WINDOW',close)
        window.bind('<Escape>',lambda _:close())
        window.grab_set();go.focus_set()

    def finish_fit(self,message):
        self.fit_started=None
        if self.fit_map_token is not None:
            self.app.end_search_map(self.fit_map_token,message)
            self.fit_map_token=None
        self.fit_progress.set(message)
        self.fit_bar['value']=100 if message.startswith('100%') else 0
        self.cancel_fit_button.pack_forget()

    def optimize(self,settings=None):
        if self.fit_started is not None or self.playback_spf is None:return
        if self.debounce:self.after_cancel(self.debounce);self.debounce=None
        self.app.stop_audio();self.want_play=None;self.want_mix=False
        options=[replace(o) for o in self.options]
        settings=settings or self.settings
        constraints=dict(quality=self.fit_limit,formats=tuple(FORMATS[label] for label in self.fit_formats),
                         max_divide=self.fit_divide,objective=self.fit_objective,playback_spf=self.playback_spf,
                         reference_cues=self.app.reference_cues)
        # The shared map is a sibling window. Release the draft's Tk grab so
        # its Stop and camera controls remain clickable during the calculation.
        if self.grab_current() is self:self.grab_release()
        self.fit_map_token=self.app.begin_search_map()
        self.fit_previous_revision=self.revision
        self.fit_started=time.monotonic();self.fit_fraction=0.
        self.fit_estimate=StageEstimate()
        self.fit_bar['value']=0
        self.fit_bar.pack(side='left',padx=(0,8))
        self.cancel_fit_button.pack(side='left')
        self.fit_progress.set('0% complete')
        self.status.set('Comparing formats and rates for each instrument. Editing a control cancels this proposal.')

        self.enqueue('fit',_fit_draft,(self.mod,self.timeline,settings,options,constraints))

    def undo_fit(self):
        if not self.undo:return
        self.options,self.settings=self.undo.pop();self.quality_rows.clear();self.last_report=None
        for i in self.tree.get_children():self.tree.item(i,values=self.row(int(i)),tags=())
        self.select()

    def current_z_build(self):
        if (self.fitted_bank is not None and self.settings==self.fitted_settings
                and self.options==self.fitted_bank.sample_settings):
            return self.fitted_bank
        if self.options==self.built_options and self.settings==self.opening_settings:
            return self.built_z
        return None

    def mix_preview(self):
        if self.index is None or self.playback_spf is None:return
        if self.validated_revision!=self.revision:
            if self.stopped:
                self.request();self.want_mix=True
            self.status.set('Wait for the draft budget check before previewing the song.');return
        self.mix_was_valid=True
        self.want_mix=True
        if self.debounce:self.after_cancel(self.debounce);self.debounce=None
        self.app.stop_audio();self.want_play=None;options=[replace(o) for o in self.options]
        start=next((t for t,voices in self.timeline.ticks if t>=self.settings.start and
                    any(v.sample==self.index+1 and v.volume for v in voices)),self.settings.start)
        end=min(self.settings.end or self.timeline.duration,start+6)
        if end<=start:self.status.set('This instrument has no playable excerpt.');return
        settings=replace(self.settings,start=start,end=end)
        built=self.current_z_build()
        self.enqueue('mix',_mix_draft,(self.mod,self.timeline,self.settings,settings,options,built,self.playback_spf))

    def apply(self):
        # Reject a stale draft rather than overwrite external/programmatic edits.
        if self.app.mod is not self.mod or self.app.options!=self.original or replace(self.app.settings(),auto_fit=False)!=self.opening_settings:
            self.status.set('The project changed outside this window. Close and reopen the tuner to avoid overwriting it.');return
        if self.validated_revision!=self.revision:
            if self.stopped:self.request()
            self.status.set('Wait for the current sample and budget check before applying.');return
        if self.built_z is not None and self.current_z_build() is self.built_z:
            self.app.status.set('The tuner matches the current Zimtohrli trial.')
            self.close()
            return
        changed_export=(self.settings.output_dither!=self.opening_settings.output_dither or
                        self.settings.trace_depth!=self.opening_settings.trace_depth)
        self.app.remember_sample_change(include_export_settings=changed_export)
        self.app.options=[replace(o) for o in self.options]
        if self.settings.output_dither!=self.opening_settings.output_dither:
            self.app.output_dither.set(self.settings.output_dither)
        if self.settings.trace_depth!=self.opening_settings.trace_depth:
            self.app.trace_depth.set(DEPTHS[self.settings.trace_depth].name)
        # Preserve deliberate tuner choices when exporting; never run the old
        # unconstrained greedy downsampler behind the user's back.
        self.app.fit.set(False);self.app.optimization_notes={}
        self.app.invalidate();self.app.fill_samples();self.app.select_sample()
        if self.last_report:self.app.show_report(self.last_report)
        self.app.status.set('Sample Tuner settings applied. Export auto-downsampling is off to preserve your choices. Convert to build, or Undo sample change to restore instruments.')
        self.close()

    def close(self):
        if self.closed:return
        if self.fit_map_token is not None:self.finish_fit('Optimization stopped')
        self.closed=True;self.cancel.set();self.pending=None;self.app.stop_audio()
        if self.debounce:self.after_cancel(self.debounce)
        if self.timer:self.after_cancel(self.timer)
        if getattr(self.app,'sample_tuner',None) is self:self.app.sample_tuner=None
        self.grab_release();self.destroy()

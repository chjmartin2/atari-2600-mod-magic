"""Local Tk desktop workbench. Run with python -m modmagic.gui."""
from .storage import exports_directory
from pathlib import Path
from dataclasses import asdict, replace
import json, math, os, queue, shutil, subprocess, tempfile, threading, time, webbrowser
from .status_layout import reserve_lines
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from .convert import SampleSettings, Settings, write_wav, saved_settings_match, seed_settings_match, estimate_size as _estimate_size
from .themes import THEMES, rgb
from .sample_preview import audition, sample_info, PITCHES
from .sample_editor import PacketRequest, packet_key
from .audio import FPS, playback_rate, sample_rate
from .encore_arm import DEFAULT_PLAYBACK_RATE, RATES
from .encode_workflow import EncodeWorkflow, WORKFLOWS
from .presets import single_scope, scope96
from .visual_recipe import Recipe, apply_controls, classic_recipe, default_recipe, output_issue
from .progress import BuildStep, Cancelled, Relay, StageEstimate, StepMessage, optimization_progress
from .worker_process import run_isolated
from . import workbench_jobs as jobs
from .song_snr import format_snr
from .flex_trace import PATTERN_POINTS, POOL_SIZES, SELECTOR_BYTES
from .flex_search import DEPTHS
from build_demo import ROOT

from .studio import Studio, set_style, BG, PANEL, INK, MUTED, TEAL as ACCENT
DISPLAY_MODES={'Full display':'full','96-point scope (flicker)':'scope96','Player scopes 2x2 + title':'player-scopes','Solid scopes + title':'solid-scopes','Wide scopes + title':'wide-scopes','Stacked scopes + title':'stacked','Simple scopes':'simple','Audio only':'none'}

def estimate_size(mod,timeline,settings,options,progress=None):
    return run_isolated(_estimate_size,(mod,timeline,settings,options),progress)


class Activity(ttk.Frame):
    """A task's current phase, separate from the ROM-capacity gauge."""
    def __init__(self,parent,title):
        super().__init__(parent)
        self.title=title; self.running=False; self.started=None; self.message='Idle'
        self.fraction=None; self.local_fraction=None; self.last_text=None; self.overall=False
        self.stage_estimate=StageEstimate()
        self.text=ttk.Label(self,foreground=MUTED,wraplength=1200); self.text.pack(anchor='w',fill='x')
        reserve_lines(self.text)
        self.bind('<Configure>',lambda event:self.text.configure(wraplength=max(100,event.width)))
        self.bar=ttk.Progressbar(self,maximum=100,mode='determinate')
        self.bar.pack(fill='x',pady=(2,0)); self.refresh()

    def start(self,message,overall=False):
        self.running=True; self.started=time.monotonic(); self.overall=overall; self.fraction=None
        self.stage_estimate=StageEstimate()
        self.bar['value']=0
        self.update_progress(0. if overall else None,message)

    def update_progress(self,fraction,message):
        self.message=message
        self.stage_estimate.observe(message,time.monotonic())
        measured=self.overall or isinstance(message,StepMessage)
        self.local_fraction=None if measured or self.fraction is not None else fraction
        if fraction is not None and measured:
            self.fraction=max(self.fraction or 0.,min(1.,fraction))
            self.bar['value']=self.fraction*100
        self.refresh()

    def finish(self,message,error=False):
        self.elapsed=time.monotonic()-self.started if self.started is not None else 0
        self.running=False
        self.bar['value']=0 if error else 100
        self.fraction=1. if self.overall and not error else None; self.local_fraction=None
        self.message=message; self.refresh()

    def refresh(self):
        elapsed=(time.monotonic()-self.started if self.running else getattr(self,'elapsed',0)) if self.started is not None else 0
        percent=''
        remaining=self.stage_estimate.remaining(time.monotonic()) if self.running else None
        if self.overall and self.fraction is not None:
            percent=' - '+optimization_progress(self.fraction,remaining)
        elif remaining is not None:
            percent=f' - ~{remaining//60}:{remaining%60:02d} left in this batch'
        elif self.local_fraction is not None:
            percent=f' - {self.local_fraction:.0%} of this stage'
        timing=f' — {int(elapsed)//60}:{int(elapsed)%60:02} elapsed' if self.started is not None else ''
        text=f'{self.title}: {self.message}{percent}{timing}'
        if text!=self.last_text:self.text.configure(text=text);self.last_text=text


class App(tk.Tk):
    def __init__(self):
        from . import __version__
        super().__init__(); self.title(f'ATARI 2600 MOD MAGIC {__version__}')
        self.geometry(f'{min(1220,self.winfo_screenwidth()-48)}x{min(820,self.winfo_screenheight()-76)}'); self.minsize(800,550)
        self.configure(bg=BG); self.mod=self.timeline=self.result=None; self.options=[]
        self.input_pcm=self.output_pcm=None; self.output_path=None; self.playing=False; self.busy=False; self.sample_playback=False
        self.player_preview_path=None
        self.player_report={}
        self.pending_export=None
        self.size_tasks=queue.Queue(); self.size_revision=0; self.size_after=None; self.selecting_sample=False
        self.progress_tasks=queue.Queue(); self.size_running=False; self.size_cancel=threading.Event()
        self.work_revision=0; self.work_cancel=threading.Event()
        self.delivery_lock=threading.Lock(); self.closing=False; self.stop_pending=False
        self.stella_previews=[]
        self.stella_media=None
        self.pareto_view=None
        self.visual_recipe=default_recipe()
        self.use_studio_visualization=True
        self.pareto_queue=queue.SimpleQueue()
        self.pareto_running=False
        self.map_token=0; self.work_map_token=None
        self.sample_undo=[]; self.optimization_notes={}
        self.size_text=tk.StringVar(value="Open a MOD to estimate its cartridge size.")
        self.tasks=queue.Queue(); self.temp=tempfile.TemporaryDirectory(prefix='modmagic-')
        self.status=tk.StringVar(value='Open a four-channel MOD to begin.'); self.metrics=tk.StringVar(value='Four-channel Amiga tracker modules')
        self.name=tk.StringVar(value='Open a module'); self.seek=tk.DoubleVar(value=0)
        self.theme=tk.StringVar(value='Rainbow'); self.cycle=tk.BooleanVar(value=True); self.brightness=tk.IntVar(value=0)
        self.normalize_mod=tk.BooleanVar(value=True); self.gain=tk.DoubleVar(value=1.0); self.scope_gain=tk.IntVar(value=4); self.start=tk.DoubleVar(value=0); self.end=tk.DoubleVar(value=0)
        defaults=scope96()
        self.scope_window_ms=tk.IntVar(value=10); self.scope_demo=None; self.scope_preview=None
        self.mixer_rate=tk.IntVar(value=defaults.mixer_rate); self.visual_fps=tk.IntVar(value=defaults.visual_fps); self.rom_spectrum=tk.BooleanVar(value=defaults.spectrum)
        self.channel_scopes=tk.BooleanVar(value=defaults.channel_scopes); self.master_scope=tk.BooleanVar(value=defaults.master_scope)
        self.display_mode=tk.StringVar(value=next(label for label,code in DISPLAY_MODES.items() if code==defaults.display_mode))
        self.output_description=tk.StringVar()
        self.fit=tk.BooleanVar(value=False); self.filtered=tk.BooleanVar(value=True)
        self.output_dither=tk.BooleanVar(value=True)
        self.dual_volume=tk.BooleanVar(value=defaults.dual_volume)
        self.zimtohrli_dtw=tk.BooleanVar(value=False)
        self.reference_mode=tk.StringVar(value='openmpt48')
        self.sample_score=tk.BooleanVar(value=True)
        self.workflow_choice=tk.StringVar(value=WORKFLOWS[0])
        self.use_saved_cartridge=tk.BooleanVar(value=True)
        self.compare_grain_scores=tk.BooleanVar(value=False)
        self.input_pcm_mode=None
        self.reference_wav=tk.StringVar()
        self.reference_wav_sha256=tk.StringVar()
        self.reference_mod_sha256=tk.StringVar()
        self.candidate_cartridges=()
        self.reference_cues=()
        self.trace_source=tk.StringVar()
        self.trace_depth=tk.StringVar(value=DEPTHS[1].name)
        self.cartridge_target=tk.StringVar(value='harmony')
        self.encore_arm_rate=tk.StringVar(value=DEFAULT_PLAYBACK_RATE)
        self.harmony_rate=DEFAULT_PLAYBACK_RATE
        self.cartridge_target.trace_add('write',lambda *args:self.target_changed())
        self.trace_pool_limit=tk.IntVar(value=0)
        self.trace_sections=tk.BooleanVar(value=True)
        self.stella=tk.StringVar(value=r'C:\Program Files\Stella\Stella.exe')
        if self.tk.call('tk', 'windowingsystem') == 'win32':
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('RetroComputerist.ModMagic')
            self.iconbitmap(default=str(ROOT / 'modmagic/assets/mod-magic.ico'))
        else:
            self.iconphoto(True, tk.PhotoImage(file=ROOT / 'modmagic/assets/cartridge.png'))
        set_style(self)
        self.build_ui(); self.after(70,self.poll); self.after(50,self.animate)
        for var in (self.normalize_mod,self.gain,self.scope_gain,self.scope_window_ms,self.brightness,self.visual_fps,self.rom_spectrum,self.channel_scopes,self.master_scope,self.display_mode): var.trace_add('write',lambda *args:self.invalidate())
        self.mixer_rate.trace_add('write',lambda *args:self.mixer_changed())
        self.output_dither.trace_add('write',lambda *args:self.invalidate())
        self.reference_mode.trace_add('write',lambda *args:self.reference_changed())
        self.dual_volume.trace_add('write',lambda *args:self.invalidate())
        for var in (self.trace_source,self.trace_depth,self.trace_pool_limit,self.trace_sections):
            var.trace_add('write',lambda *args:self.invalidate())
        for var in (self.sample_score,self.workflow_choice,self.use_saved_cartridge,self.compare_grain_scores):
            var.trace_add('write',lambda *args:self.invalidate())
        for var in (self.start,self.end): var.trace_add('write',lambda *args:self.excerpt_changed())
        for var in self.svars.values(): var.trace_add('write',lambda *args:self.sample_edited())
        self.protocol('WM_DELETE_WINDOW',self.close)

    def button(self,parent,text,fn,accent=False):
        b=ttk.Button(parent,text=text,command=fn,style='Accent.TButton' if accent else 'TButton'); b.pack(side='left',padx=(0,7)); return b

    def build_ui(self):
        self.studio=Studio(self, DISPLAY_MODES, Activity)
        self.draw_swatches(); self.refresh_output_description()

    def target_bytes(self):
        return 512*1024 if self.cartridge_target.get()=='encore-arm' else 32*1024

    def target_changed(self):
        if not hasattr(self, 'studio'):
            return
        self.invalidate()
        if self.mod: self.fill_samples()

    def build_sample_controls(self,sample_tab):
        self.svars={'codec':tk.StringVar(value='pcm'),'quality_db':tk.DoubleVar(value=12),'bits':tk.IntVar(value=8),'divide':tk.IntVar(value=1),'gain':tk.DoubleVar(value=1),'trim':tk.IntVar(value=0),'tail_limit':tk.IntVar(value=0),
                    'normalize':tk.BooleanVar(),'mute':tk.BooleanVar(),'preserve_loop':tk.BooleanVar(value=True),'locked':tk.BooleanVar(),'vq_usage':tk.BooleanVar(),
                    'trace_pool':tk.IntVar(value=2048),'trace_points':tk.IntVar(value=192),
                    'trace_width':tk.IntVar(value=3),'trace_reuse':tk.BooleanVar(),'priority':tk.DoubleVar(value=1.),
                    'force_codec':tk.BooleanVar()}
        self.sample_label=ttk.Label(sample_tab,text='Select an instrument',font=('Segoe UI Semibold',13),wraplength=255)
        reserve_lines(self.sample_label).pack(anchor='w',pady=(0,8))
        self.tuner_button=ttk.Button(sample_tab,text='Open Sample Tuner',command=self.open_sample_tuner,style='Accent.TButton')
        self.tuner_button.pack(fill='x',pady=(0,6))
        self.pitch=tk.StringVar(value='C-3 (428)')
        pitch_box=ttk.Combobox(sample_tab,textvariable=self.pitch,values=list(PITCHES),state='readonly',width=16)
        self.field(sample_tab,'Sample audition pitch',pitch_box); pitch_box.bind('<<ComboboxSelected>>',lambda e:self.refresh_sample())
        for key,name in [('gain','Input gain (0–4)'),('trim','Trim to source points (0 for entire sample)')]:
            self.field(sample_tab,name,ttk.Entry(sample_tab,textvariable=self.svars[key],width=14))
        for key,name in [('normalize','Normalize before encoding'),('preserve_loop','Preserve loop'),('mute','Mute instrument'),('locked','Lock format and sample rate')]:
            ttk.Checkbutton(sample_tab,text=name,variable=self.svars[key]).pack(anchor='w',pady=2)
        ttk.Button(sample_tab,text='Apply sample changes',command=self.apply_sample).pack(fill='x',pady=(7,4))
        self.optimize_button=ttk.Button(sample_tab,text='Optimize sample',command=self.optimize_selected)
        self.optimize_button.pack(fill='x',pady=2)
        ttk.Button(sample_tab,text='Undo sample change',command=self.undo_sample_change).pack(fill='x',pady=(2,7))
        self.optimization_text=tk.StringVar(value='Select an instrument to see its tuning history.')
        reserve_lines(ttk.Label(sample_tab,textvariable=self.optimization_text,foreground=MUTED,wraplength=255)).pack(anchor='w',fill='x',pady=5)
        advanced=ttk.Frame(sample_tab)
        def toggle():
            if advanced.winfo_manager():
                advanced.pack_forget()
                self.codec_toggle.configure(text='Show codec controls')
            else:
                advanced.pack(fill='x',pady=6)
                self.codec_toggle.configure(text='Hide codec controls')
        self.codec_toggle=ttk.Button(sample_tab,text='Show codec controls',command=toggle)
        self.codec_toggle.pack(fill='x',pady=2)
        self.codec_controls=advanced
        self.field(advanced,'PCM precision (bits)',ttk.Combobox(advanced,textvariable=self.svars['bits'],values=(4,8),state='readonly',width=12))
        codec_box=ttk.Combobox(advanced,textvariable=self.svars['codec'],values=('pcm','vq16','native','trace24','traceflex','auto'),state='readonly',width=12)
        self.field(advanced,'Compression',codec_box)
        codec_box.bind('<<ComboboxSelected>>',self.codec_changed)
        for key,label,values in (
            ('trace_pool','Flexible Trace waveform bytes',POOL_SIZES),
            ('trace_points','Flexible Trace points per pattern',PATTERN_POINTS),
            ('trace_width','Flexible Trace bytes per pattern',SELECTOR_BYTES),
            ('priority','Instrument fidelity priority',(.25,.5,1,2,4)),
        ):
            self.field(advanced,label,ttk.Combobox(advanced,textvariable=self.svars[key],values=values,state='readonly',width=12))
        ttk.Checkbutton(advanced,text='Reuse imported waveform pool',variable=self.svars['trace_reuse']).pack(anchor='w',pady=4)
        self.field(advanced,'Native quality target (dB)',ttk.Combobox(advanced,textvariable=self.svars['quality_db'],values=(6,9,12,15,18,24,30),state='readonly',width=12))
        self.field(advanced,'Downsample divisor',ttk.Combobox(advanced,textvariable=self.svars['divide'],values=tuple(range(1,17)),state='readonly',width=12))
        ttk.Button(advanced,text='Restore optimized tail',command=self.restore_tail).pack(fill='x',pady=4)
        group=ttk.Menubutton(advanced,text='Apply to all unlocked samples')
        menu=tk.Menu(group,tearoff=False)
        for title,command in [('4-bit PCM',lambda:self.all_bits(4)),('8-bit PCM',lambda:self.all_bits(8)),
                              ('Native at /1',self.compress_samples),('Trace24 at /1',self.trace_samples),
                              ('Selected divisor',self.all_divisors)]:
            menu.add_command(label=title,command=command)
        group.configure(menu=menu); group.pack(fill='x',pady=4)
    def field(self,parent,label,widget):
        ttk.Label(parent,text=label).pack(anchor='w',pady=(7,2)); widget.pack(anchor='w')

    def select_rate(self, index):
        if self.busy or index not in (0,1,2):
            return
        rate=('0.5x','1x','2x')[index]
        target=self.cartridge_target.get()
        if target=='encore-arm':
            self.encore_arm_rate.set(rate)
            self.invalidate()
        elif target=='harmony':
            self.harmony_rate=rate
            mode=7867 if index==0 else 15734
            if self.mixer_rate.get()!=mode:
                self.mixer_rate.set(mode)
            else:
                self.invalidate()

    def selected_rate(self):
        target=self.cartridge_target.get()
        if target=='encore-arm':
            return self.encore_arm_rate.get()
        return '0.5x' if self.mixer_rate.get()==7867 else '2x' if self.harmony_rate=='2x' else '1x'

    def playback_spf(self):
        return RATES[self.selected_rate()]

    def active_reference_mode(self):
        return self.reference_mode.get()

    def encode_workflow(self):
        return EncodeWorkflow(self.workflow_choice.get()==WORKFLOWS[1],self.use_saved_cartridge.get(),
                              self.cartridge_target.get()=='encore-arm' and self.compare_grain_scores.get())

    def settings(self):
        size=self.target_bytes()//1024
        settings=Settings(normalize_mod=self.normalize_mod.get(),cartridge_target=self.cartridge_target.get(),size_kib=size,theme=self.theme.get(),cycle=self.cycle.get(),brightness=self.brightness.get(),gain=self.gain.get(),scope_gain=self.scope_gain.get(),
                        start=self.start.get(),end=self.end.get(),auto_fit=self.fit.get(),filter=self.filtered.get(),
                        reference_mode=self.active_reference_mode(),reference_wav=self.reference_wav.get(),
                        reference_wav_sha256=self.reference_wav_sha256.get(),reference_mod_sha256=self.reference_mod_sha256.get(),
                        mixer_rate=self.mixer_rate.get(),spectrum=self.rom_spectrum.get() if self.mixer_rate.get()==15734 and self.display_mode.get()=='Full display' else False,
                        channel_scopes=self.channel_scopes.get(),master_scope=self.master_scope.get(),
                        display_mode=DISPLAY_MODES[self.display_mode.get()],
                        output_dither=self.output_dither.get() and self.mixer_rate.get()==15734,
                        dual_volume=self.dual_volume.get() and self.mixer_rate.get()==15734 and DISPLAY_MODES[self.display_mode.get()]=='scope96',
                        trace_source=self.trace_source.get() if self.use_saved_cartridge.get() else '',
                        trace_depth=next(i for i,depth in enumerate(DEPTHS) if depth.name==self.trace_depth.get()),
                        trace_pool_limit=self.trace_pool_limit.get(),
                        trace_sections=self.trace_sections.get(),
                        scope_window_ms=self.scope_window_ms.get() if self.window_compatible() else 0,
                        visual_fps=self.visual_fps.get() if self.mixer_rate.get()==15734 else 60)
        recipe=self.active_visual_recipe()
        if recipe is not None:
            settings=apply_controls(settings,recipe,settings.cartridge_target,self.selected_rate())
        if settings.cartridge_target=='encore-arm':
            return replace(scope96(settings),cartridge_target='tracker',size_kib=512,auto_fit=True,
                           dual_volume=True,output_dither=False,filter=False)
        if settings.cartridge_target=='harmony' and self.selected_rate()=='2x':
            return replace(scope96(settings),dual_volume=True)
        if settings.mixer_rate==7867 and settings.display_mode not in ('full','simple','none'):
            return replace(settings,display_mode='full')
        return settings

    def open_visualization_studio(self):
        from .visualization_studio import VisualizationStudio
        window=getattr(self,'visualization_window',None)
        if window is not None and window.winfo_exists():
            window.lift()
            return
        self.visualization_window=VisualizationStudio(self)

    def active_visual_recipe(self):
        recipe=self.visual_recipe if self.use_studio_visualization else None
        if self.cartridge_target.get()=='encore-arm':
            return classic_recipe(recipe)
        return None if recipe and recipe.mode == 'classic' else recipe

    def window_compatible(self):
        return (self.mixer_rate.get()==15734 and self.display_mode.get()=='Simple scopes'
                and self.master_scope.get() and not self.channel_scopes.get()
                and self.visual_fps.get() in (15,30))

    def open_scope_preview(self):
        if self.busy:return
        if not self.window_compatible():
            self.status.set('Choose Single scope + colors before opening the window preview.');return
        if not self.scope_window_ms.get():self.scope_window_ms.set(10)
        def show(mixed):
            from .scope_preview import ScopePreview
            self.scope_demo=mixed
            if self.scope_preview is not None and self.scope_preview.winfo_exists():
                self.scope_preview.resume(); self.scope_preview.lift();return
            self.scope_preview=ScopePreview(self,mixed)
        if self.scope_demo is not None:show(self.scope_demo);return
        def render(progress):
            return run_isolated(jobs.scope_demo, (ROOT/'examples'/'Mod-Magic-Demo.mod',), progress)
        self.work('Preparing demo scope preview',render,show,with_progress=True)

    def optimize_fit(self):
        if not self.mod or self.busy:return
        try:
            settings=self.settings();fingerprint=asdict(settings)
            baseline=[asdict(o) for o in self.options]
            options=[SampleSettings(**o) for o in baseline]
            selected=self.samples.selection();draft=None
            if selected:
                draft={k:v.get() for k,v in self.svars.items()}
                options[int(selected[0])]=SampleSettings(**draft)
            mod,timeline=self.mod,self.timeline
        except (ValueError,tk.TclError) as error:
            messagebox.showerror('Optimize to fit',str(error));return
        token=self.begin_search_map()
        self.work_map_token=token
        def done(value):
            self.end_search_map(token,'Fit complete' if value[1].get('fits',True) else 'No fitting plan')
            try:
                same=(self.mod is mod and asdict(self.settings())==fingerprint
                      and [asdict(o) for o in self.options]==baseline)
                if selected and self.samples.selection()==selected:
                    same=same and {k:v.get() for k,v in self.svars.items()}==draft
            except (ValueError,tk.TclError):same=False
            if not same:
                self.status.set('Settings changed during fitting. Run Optimize to fit again.');return
            fitted,report=value
            if not report.get('fits',report['used_bytes']<=32768):
                self.show_report(report)
                self.status.set(report['note'])
                if self.winfo_viewable():messagebox.showwarning('Could not fit 32 KiB',report['note'],parent=self)
                return
            if fitted!=self.options:self.remember_sample_change()
            self.options=fitted;self.optimization_notes={};self.fit.set(False)
            for change in report['changes']:
                if isinstance(change,dict):
                    before,after=change['before'],change['after']
                    self.optimization_notes[change['sample']-1]=(f"Fit to 32 KiB: {before['codec']} /{before['divide']} -> "
                        f"{after['codec']} {after['bits']}-bit /{after['divide']}. Undo sample change restores the previous settings.")
            self.invalidate();self.fill_samples();self.select_sample();self.show_report(report)
            self.status.set(f"Fits: {report['used_bytes']:,}/32,768 bytes. "
                            'Open Sample Tuner to audition and trade space for quality. Export auto-downsampling is off. Undo restores instruments.')
        count,cues=self.playback_spf(),tuple(self.reference_cues)
        self.work('Optimizing samples to fit 32 KiB',
                  lambda progress:run_isolated(jobs.fit_song,(mod,timeline,settings,options,count,cues),progress,
                      on_candidate=lambda event:self.pareto_queue.put((token,event))),
                  done,with_progress=True,overall=True)

    def open_sample_tuner(self):
        if not self.mod or self.busy:
            self.status.set('Open a MOD and wait for the current operation before opening Sample Tuner.');return
        existing=getattr(self,'sample_tuner',None)
        if existing is not None and existing.winfo_exists():existing.lift();return
        from .tuner import SampleTuner
        try:self.sample_tuner=SampleTuner(self)
        except (ValueError,tk.TclError) as error:messagebox.showerror('Sample Tuner',str(error))

    def apply_scope96(self):
        if self.busy:return
        try:preset=scope96(self.settings())
        except (ValueError,tk.TclError):
            messagebox.showerror('96-point scope preset','Enter valid numeric settings first.');return
        for key in ('mixer_rate','visual_fps','channel_scopes','master_scope','scope_window_ms'):
            var=getattr(self,key);value=getattr(preset,key)
            if var.get()!=value:var.set(value)
        self.rom_spectrum.set(False)
        self.display_mode.set(next(label for label,code in DISPLAY_MODES.items() if code==preset.display_mode))
        self.invalidate()
        self.status.set('96-point mixed scope below title: 30 Hz flicker, 10 Hz waveform updates. Instrument settings and audio choices preserved.')

    def apply_single_scope(self):
        if self.busy:return
        try: preset=single_scope(self.settings())
        except (ValueError,tk.TclError):
            messagebox.showerror('Single scope preset','Enter valid numeric settings first.');return
        # Only preset-owned fields change; instruments and audio processing stay
        # under their existing controls. Changing mixer rate uses the normal
        # callback to restore any tails optimized for the old rate.
        for key in ('mixer_rate','visual_fps','theme','cycle','brightness','channel_scopes','master_scope'):
            var=getattr(self,key);value=getattr(preset,key)
            if var.get()!=value:var.set(value)
        self.rom_spectrum.set(preset.spectrum)
        self.display_mode.set(next(label for label,code in DISPLAY_MODES.items() if code==preset.display_mode))
        if not self.scope_window_ms.get():self.scope_window_ms.set(10)
        self.invalidate()
        self.status.set(f'Single scope + colors at {sample_rate():,.2f} Hz with {FPS/2:.2f} Hz visuals.')

    def select_display_mode(self, _event):
        if DISPLAY_MODES[self.display_mode.get()]=='scope96':
            self.channel_scopes.set(False)
            self.master_scope.set(True)
        elif DISPLAY_MODES[self.display_mode.get()] in ('stacked','wide-scopes','solid-scopes','player-scopes','scope96'):
            self.channel_scopes.set(True)
            self.master_scope.set(True)

    def refresh_output_description(self):
        try:
            rate=sample_rate(self.mixer_rate.get()); fast=self.mixer_rate.get()==15734
            requested_refresh=self.visual_fps.get() if fast else 60
            display=DISPLAY_MODES[self.display_mode.get()] if fast else 'full'
            analyzer=fast and display=='full' and self.rom_spectrum.get()
            refresh=10 if display=='scope96' else 4 if display=='player-scopes' else 15 if display in ('stacked','wide-scopes','solid-scopes','player-scopes','scope96') else min(requested_refresh,30) if analyzer else requested_refresh
            spectrum=' + spectrum analyzer' if analyzer else ''
            self.visual_fps_box.configure(state='readonly' if fast and display not in ('none','stacked','wide-scopes','solid-scopes','player-scopes','scope96') else 'disabled')
            target=self.cartridge_target.get()
            fixed=target=='encore-arm' or self.selected_rate()=='2x'
            self.display_mode_box.configure(state='readonly' if fast and not fixed else 'disabled')
            self.dual_volume_check.configure(state='normal' if display=='scope96' and not fixed else 'disabled')
            self.rom_spectrum_check.configure(state='normal' if fast and display=='full' else 'disabled')
            self.channel_scopes_check.configure(state='normal' if display not in ('none','scope96') else 'disabled')
            self.master_scope_check.configure(state='normal' if display not in ('none','scope96') else 'disabled')
            compatible=self.window_compatible()
            self.scope_window_box.configure(state='readonly' if compatible else 'disabled')
            self.scope_preview_button.configure(state='normal' if compatible else 'disabled')
            mode='' if fast else '\nLegacy display without spectrum analyzer.'
            if analyzer and requested_refresh>30: mode+=f'\nAnalyzer refreshes at {FPS/2:.2f} Hz.'
            stops=self.mod and self.timeline.stopped and (not self.end.get() or self.end.get()>=self.timeline.duration)
            ending='Stops at F00.' if stops else 'Song loops.'
            count=(4 if self.channel_scopes.get() else 0)+int(self.master_scope.get())
            visuals=(f'Title + {count} scopes{spectrum}' if display=='full' else
                     f'Title above 96-point mixed scope; alternating fields at {FPS/2:.2f} Hz' if display=='scope96' else
                     'Title + four 20-point player scopes in 2x2 + mixed scope' if display=='player-scopes' else
                     f'Title + {count} continuous scopes; buffered audio' if display=='solid-scopes' else
                     f'Title + {count} scopes (four across top, full-width mix below)' if display=='wide-scopes' else
                     f'ATARI 2600 MOD MAGIC title + {count} stacked scopes' if display=='stacked' else
                     f'{count} simple scopes; no title or analyzer' if display=='simple' else 'Audio only; blank display')
            window=f'\nScope window: {self.scope_window_ms.get()} ms.' if compatible and self.scope_window_ms.get() else ''
            dac='31 levels, AUDV0 + AUDV1' if display=='scope96' and self.dual_volume.get() else '16 levels, AUDV0'
            visual_rate=FPS*refresh/60 if display!='none' else 0
            self.output_description.set(f'{rate:,.2f} Hz mono · {dac}\n{visuals}\n{visual_rate:.2f} fps · NTSC 262 lines · '+ending+mode+window)
            target=self.cartridge_target.get()
            from .low_scenes import SCENES, label
            recipe=self.active_visual_recipe()
            if recipe and recipe.mode in SCENES:
                levels=31 if target=='encore-arm' else 16
                self.output_description.set(f'{FPS*self.playback_spf():,.2f} Hz mono · {levels} levels\n'
                                            f'{label(recipe.mode)} · {recipe.layers[0].theme if recipe.layers else "Rainbow"}')
            elif target=='encore-arm':
                effects=recipe.design.scene or ' + '.join(effect for effect,_,_ in recipe.design.bands())
                self.output_description.set(f'{FPS*self.playback_spf():,.2f} Hz mono · 31 dual-TIA levels\n'
                                            f'{effects} · {recipe.classic_palette}')
            elif target=='harmony' and self.selected_rate()=='2x':
                from .original_playfield import SCENES as playfields
                visual=recipe.mode if recipe and recipe.mode in playfields else 'Title and 96-point mixed scope (High Resolution)'
                self.output_description.set(f'{FPS*self.playback_spf():,.2f} Hz mono · 31 dual-TIA levels\n'
                                            f'{visual} · NTSC 262 lines')
            if self.mod:
                seconds=int(self.timeline.duration)
                self.metrics.set(f'{seconds//60}:{seconds%60:02}  ·  4 channels  ·  {self.active_sample_count} active instruments  ·  {len(self.mod.orders)} orders')
        except (ValueError,tk.TclError): pass

    def work(self,description,fn,done,with_progress=False,overall=False,discard=None):
        if self.busy: return
        self.stop_pending=False
        self.busy=True; self.status.set(description)
        self.work_revision+=1; revision=self.work_revision; self.work_cancel=threading.Event()
        self.work_activity.start(description,overall)
        self.studio.update()
        self.schedule_size()
        cancelled=self.work_cancel
        relay=Relay(lambda fraction,message:self.progress_tasks.put(('work',revision,fraction,message)),cancelled)
        def run():
            value=error=None
            try:
                if cancelled.is_set(): raise Cancelled()
                value=fn(relay) if with_progress else fn()
            except Exception as exc:
                error=exc
            with self.delivery_lock:
                if not self.closing:
                    self.tasks.put((revision,done,discard,value,error))
                    return
            if discard and value is not None: discard(value)
        threading.Thread(target=run,name='workbench-operation').start()

    def schedule_size(self):
        if self.selecting_sample: return
        self.stop_pending=False
        self.size_revision+=1
        self.size_cancel.set()
        if self.size_after: self.after_cancel(self.size_after)
        self.size_after=self.after(350,self.preview_size)
        if self.mod:
            self.size_text.set('Calculating ROM usage for current settings...')
            self.size_activity.start('Waiting for current operation' if self.busy else 'Waiting for latest settings')

    def matching_z_result(self,settings,options):
        result=self.result
        if (result is not None and ('z_optimization' in result.report or 'openmpt48_search' in result.report)
                and saved_settings_match(result.report.get('settings'),settings)
                and result.sample_settings==options):
            return result
        return None

    def preview_size(self):
        self.size_after=None
        if not self.mod: return
        if self.busy or self.size_running:
            self.size_after=self.after(100,self.preview_size); return
        selected=self.cartridge_target.get()
        if self.player_preview_path or selected=='encore-arm' or selected=='harmony' and self.selected_rate()=='2x':
            if self.player_preview_path:
                info=self.player_report
                encore='bank_used_bytes' in info
                used=info['bank_used_bytes'] if encore else info['used_bytes']
                self.studio.size(used,measured=True,capacity=info['bank_bytes'] if encore else info['rom_bytes'],
                                 label='Encore sample bank' if encore else 'Packed ROM')
                self.size_text.set(self.studio.capacity_note.cget('text'))
                self.size_activity.finish('Measured cartridge size')
            else:
                hint='Convert to measure the packed sample bank.' if selected=='encore-arm' else 'Convert to measure the double-rate player and instruments together.'
                self.studio.size(pending=hint)
                self.size_text.set(hint)
                self.size_activity.finish('Measured during conversion')
            return
        revision=self.size_revision
        try:
            settings=self.settings(); options=[SampleSettings(**asdict(x)) for x in self.options]
            ids=self.samples.selection(); draft=False
            if ids:
                i=int(ids[0]); opt=SampleSettings(**{k:v.get() for k,v in self.svars.items()})
                draft=opt!=options[i]; options[i]=opt
        except (ValueError,tk.TclError):
            self.size_text.set('ROM size unavailable: enter valid numeric settings.')
            self.size_activity.finish('Enter valid numeric settings',error=True); return
        built=self.result
        if built and (not saved_settings_match(built.report.get('settings'),settings) or built.sample_settings!=options):
            built=None
        if built is not None:
            report=built.report
            used=report['used_bytes']
            fixed=used-report['event_bytes']-report['sample_bytes']-report['alignment_bytes']
            sizes={row['sample']:row['stored_bytes'] for row in report['sample_analysis']}
            self.show_size(dict(report,fixed_bytes=fixed,requested_bytes=used,error=None,
                                sample_sizes=[sizes.get(sid,0) for sid in range(1,len(options)+1)]),False,None)
            self.size_activity.finish('Measured cartridge size')
            return
        mod,timeline=self.mod,self.timeline
        self.size_running=True; self.size_cancel=threading.Event()
        self.size_activity.start('Starting ROM size calculation')
        relay=Relay(lambda fraction,message:self.progress_tasks.put(('size',revision,fraction,message)),self.size_cancel)
        def run():
            try: self.size_tasks.put((revision,estimate_size(mod,timeline,settings,options,progress=relay),draft,None))
            except Cancelled: self.size_tasks.put((revision,None,draft,Cancelled()))
            except Exception as e: self.size_tasks.put((revision,None,draft,str(e)))
        threading.Thread(target=run,name='workbench-size').start()

    def show_size(self,value,draft,error):
        if error:
            self.size_text.set('ROM size unavailable: '+error); self.size_label.configure(foreground='#ff937f'); self.studio.size(pending='Size estimate unavailable. See Advanced for details.'); return
        used=value['used_bytes']; capacity=self.target_bytes(); free=capacity-used
        fit=f" | Auto-fit: {value['requested_bytes']:,} -> {used:,} bytes" if value['auto_fit_changes'] else ''
        space=f'{free:,} free' if free>=0 else f'{-free:,} OVER budget'
        note=' | Unapplied sample edits included' if draft else ''
        if value.get('event_bytes_saved',0)>0:
            note+=f" | Lossless events save {value['event_bytes_saved']:,} bytes"
        if value.get('native_samples',0): note+=f" | Native /1: {value['native_dictionary_samples']} dictionaries; PCM fallback as needed"
        if value.get('compressed_samples',0): note+=f" | VQ16: {value['compressed_samples']} instruments"
        if value.get('trace_samples',0): note+=f" | Trace24: {value['trace_samples']} instruments"
        if value.get('flex_trace_samples',0): note+=f" | Flexible Trace: {value['flex_trace_samples']} instruments"
        self.size_text.set(f"ROM usage: {used:,} / {capacity:,} bytes ({used/capacity:.1%}) | {space} | Samples {value['sample_bytes']:,} + events {value['event_bytes']:,} + reserved {value['fixed_bytes']:,} + padding {value['alignment_bytes']} bytes{fit}{note} | BIN file: {capacity//1024} KiB"+((' | '+value['error']) if value['error'] else ''))
        self.size_label.configure(foreground=ACCENT if free>=0 else '#ff937f'); self.studio.size(used,measured=self.result is not None and not draft)
        for i,n in enumerate(value['sample_sizes']):
            if self.samples.exists(str(i)): self.samples.set(str(i),'bytes',n)

    def show_search_map(self):
        if self.pareto_view is None:
            from .pareto_view import ParetoView
            self.pareto_view = ParetoView(self)
        self.pareto_view.show()

    def begin_search_map(self):
        self.map_token+=1
        if self.pareto_view is None:
            from .pareto_view import ParetoView
            self.pareto_view=ParetoView(self)
        self.pareto_view.reset()
        self.pareto_running=True
        return self.map_token

    def search_event(self,token,event):
        if self.pareto_running and token==self.map_token:
            self.pareto_view.update_state(event)
            self.studio.request_monitor()

    def search_progress(self,token,message):
        if self.pareto_running and token==self.map_token:
            self.pareto_view.show_progress(message)

    def end_search_map(self,token,message):
        if self.pareto_running and token==self.map_token:
            self.drain_search_map(finish=True)
            self.pareto_view.finish(message)
            self.pareto_running=False

    def finish_export_map(self,token,info):
        if token is None or not self.pareto_running or token!=self.map_token:
            return
        self.drain_search_map(finish=True)
        if state:=info.get('pareto_search'):
            self.pareto_view.update_state(state)
        self.end_search_map(token,'Cartridge ready')
        self.studio.request_monitor()

    def drain_search_map(self,finish=False):
        deadline=time.monotonic()+.008
        while finish or time.monotonic()<deadline:
            try:
                token,event = self.pareto_queue.get_nowait()
            except queue.Empty:
                break
            self.search_event(token,event)

    def poll(self):
        self.drain_search_map()
        search_stage = None
        try:
            while True:
                kind,revision,fraction,message=self.progress_tasks.get_nowait()
                if kind=='size' and revision==self.size_revision and self.size_running:
                    self.size_activity.update_progress(fraction,message)
                elif kind=='work' and revision==self.work_revision and self.busy and not self.work_cancel.is_set():
                    self.work_activity.update_progress(fraction,message)
                    if self.pareto_running:
                        search_stage = message
        except queue.Empty: pass
        if search_stage:self.search_progress(self.work_map_token,search_stage)
        try:
            while True:
                revision,value,draft,error=self.size_tasks.get_nowait()
                self.size_running=False
                if revision==self.size_revision:
                    if isinstance(error,Cancelled): self.size_activity.finish('Superseded',error=True)
                    else:
                        self.size_activity.finish('Failed' if error else ('Calculated; does not fit' if value['used_bytes']>self.target_bytes() else 'Complete'),error=bool(error))
                        self.show_size(value,draft,error)
        except queue.Empty: pass
        try:
            revision,done,discard,value,error=self.tasks.get_nowait()
            self.busy=False
            if self.work_cancel.is_set() or revision!=self.work_revision or isinstance(error,Cancelled):
                if discard and value is not None: discard(value)
                self.work_activity.finish('Stopped',error=True)
                self.status.set('Stopped.')
            else:
                try:
                    if error: raise error
                    done(value)
                    self.work_activity.finish('Complete')
                except Exception as exc:
                    error=exc
            if error and not self.work_cancel.is_set() and not isinstance(error,Cancelled):
                self.end_search_map(self.work_map_token,'Search interrupted')
                self.work_activity.finish('Failed: '+str(error),error=True)
                self.status.set(str(error)); messagebox.showerror('MOD MAGIC',str(error))
            self.work_map_token=None
        except queue.Empty: pass
        if (self.stop_pending and not self.busy and not self.size_running and not self.sample_preview_running()
                and not getattr(getattr(self,'sample_tuner',None),'running',False)):
            self.stop_pending=False
            self.status.set('Stopped.')
            if self.size_activity.running: self.size_activity.finish('Stopped',error=True)
        self.size_activity.refresh(); self.work_activity.refresh()
        state=(self.busy,self.size_running,self.playing,id(self.mod),id(self.result))
        if state!=getattr(self,'_transport_state',None):
            self._transport_state=state; self.studio.update()
        self.after(70,self.poll)

    def open_mod(self,path=None,*,project=None):
        if self.busy: return
        path=path or filedialog.askopenfilename(filetypes=[('Amiga MOD','*.mod'),('All files','*.*')])
        if not path: return
        self.stop_audio()
        reopen=bool(project and project.get('use_saved_cartridge',True) and project.get('starting_cartridge')
                    and project['settings'].get('cartridge_target','harmony') in ('harmony','tracker'))
        def read(progress=None):
            if reopen:
                return run_isolated(jobs.read_tracker_project,(path,project),progress)
            return run_isolated(jobs.read_song,(path,),progress)
        def done(value):
            self.pending_project=project
            if reopen:
                song,saved,note=value
                self.loaded(song)
                if saved and self.cartridge_target.get()=='encore-arm':
                    from .encore_arm.export import can_export_master
                    from .tracker import same_encore_master_settings
                    if not can_export_master(saved[0].report) or not same_encore_master_settings(saved[0].report.get('settings'), self.settings()):
                        self.starting_cartridge=None
                    self.status.set(project.get('migration_note') or 'Project opened. Convert to hear the Encore player.')
                elif saved and self.selected_rate()!='2x':
                    self.built(saved,verb='Reopened')
                elif not saved:
                    self.starting_cartridge=None
                    self.status.set(note)
            else:
                self.loaded(value)
        self.work('Reading instruments and resolving tracker effects…',read,done,with_progress=True)

    def loaded(self,pair):
        self.discard_pending_export()
        first_mod = self.mod is None
        self.mod,self.timeline=pair; self.options=[SampleSettings(bits=8) for _ in range(31)]
        self.active_sample_count=len({v.sample for _,voices in self.timeline.ticks for v in voices
                                      if v.sample and v.volume>0 and v.frequency>0 and len(self.mod.samples[v.sample-1].pcm)})
        self.trace_source.set('')
        self.sample_undo=[]; self.optimization_notes={}
        self.optimization_text.set('Selected instrument tuning history appears here.')
        self.input_pcm=self.output_pcm=self.result=None; self.output_path=None
        self.player_preview_path=None
        self.reference_wav.set('');self.reference_wav_sha256.set('');self.reference_mod_sha256.set('')
        self.candidate_cartridges=();self.reference_cues=()
        if self.pareto_view is not None: self.pareto_view.reset()
        self.starting_cartridge=None
        self.start.set(0); self.end.set(0); self.seek.set(0); self.slider.configure(to=self.timeline.duration)
        self.name.set(self.mod.title.strip() or self.mod.path.stem); self.refresh_output_description()
        self.fill_samples(); self.draw_timeline(); self.progress['value']=0
        self.show_report({'warnings':self.timeline.warnings,'unsupported_effects':self.timeline.unsupported})
        self.status.set('Ready to encode.'); self.studio.update()
        data=getattr(self,'pending_project',None)
        self.sample_score.set(data.get('sample_score',False) if data else True)
        if data:
            self.visual_recipe=Recipe.read(data.get('visualization', data['settings'].get('visualization')))
            self.use_studio_visualization=data.get('use_studio_visualization',True)
        elif not first_mod:
            self.visual_recipe=default_recipe()
            self.use_studio_visualization=True
        window=getattr(self,'visualization_window',None)
        if window is not None and window.winfo_exists():
            window.show_recipe(self.visual_recipe)
        if data:
            self.pending_project=None
            self.workflow_choice.set(WORKFLOWS[bool(data.get('optimize_all_samples',False))])
            self.use_saved_cartridge.set(data.get('use_saved_cartridge',True))
            self.compare_grain_scores.set(data.get('compare_grain_scores',False))
            self.encore_arm_rate.set(data.get('encore_arm_rate','1x'))
            self.harmony_rate=data.get('harmony_output_rate','1x')
            self.candidate_cartridges=tuple(data.get('candidate_cartridges',()))
            self.reference_cues=tuple(tuple(span) for span in data.get('reference_cues',()))
            self.cartridge_target.set(data.get('output_target','harmony'))
            for k,v in asdict(Settings(**data['settings'])).items():
                if k in ('cartridge_target','size_kib'):
                    continue
                if k=='display_mode': v=next(label for label,code in DISPLAY_MODES.items() if code==v)
                if k=='trace_depth': v=DEPTHS[v].name
                var={'auto_fit':self.fit,'filter':self.filtered,'spectrum':self.rom_spectrum}.get(k,getattr(self,k,None))
                if hasattr(var,'set') and var.get()!=v: var.set(v)
            self.options=[SampleSettings(**x) for x in data['samples']]
            self.clear_excerpt_tails()
            if data.get('starting_cartridge'):
                self.starting_cartridge=(Path(data['starting_cartridge']),asdict(self.settings()),
                                         [asdict(o) for o in self.options])
            self.fill_samples(); self.draw_swatches()
            if data.get('migration_note'): self.status.set(data['migration_note'])
        self.select_sample(); self.schedule_size(); self.refresh_output_description(); self.studio.update()
        self.status.set((data or {}).get('migration_note') or 'Ready to encode.')

    def fill_samples(self):
        selected=self.samples.selection(); self.samples.delete(*self.samples.get_children())
        rows={row['sample']:row for row in self.result.report.get('sample_analysis',())} if self.result else {}
        for i,(s,o) in enumerate(zip(self.mod.samples,self.options)):
            if not len(s.pcm): continue
            row=rows.get(i+1,{})
            n=row.get('stored_bytes','-')
            format_label={'native':'Native','auto':'Auto','vq16':'VQ16','trace24':'Trace24','traceflex':'Trace'}.get(o.codec,o.bits)
            self.samples.insert('', 'end',iid=str(i),values=(i+1,s.name,len(s.pcm),'Yes' if s.loop_start<s.loop_end else 'No',
                                format_label,row.get('stored_divide',row.get('divisor',row.get('divide',o.divide))),n))
        if selected and self.samples.exists(selected[0]): self.samples.selection_set(selected)

    def select_sample(self,event=None):
        ids=self.samples.selection()
        if not ids: return
        i=int(ids[0]); s=self.mod.samples[i]; self.sample_label.configure(text=f'{i+1:02} · {s.name.strip() or "Unnamed sample"}')
        self.selecting_sample=True
        for k,v in asdict(self.options[i]).items(): self.svars[k].set(v)
        self.selecting_sample=False
        self.optimization_text.set(self.optimization_notes.get(i,'Optimize evaluates the instrument at its pitches and volumes in the song.'))
        self.refresh_sample(); self.schedule_size()

    def apply_sample(self):
        if self.busy or not self.samples.selection(): return
        try:
            i=int(self.samples.selection()[0]); opt=SampleSettings(**{k:v.get() for k,v in self.svars.items()})
            if opt.codec=='traceflex':
                from .flex_search import geometry_for
                geometry_for(opt)
                self.apply_instrument(i,opt)
                self.status.set('Flexible Trace settings applied. Open Sample Tuner to hear the trained sample.')
                return
            def apply(prepared):
                self.apply_instrument(i,opt)
                self.status.set(f'Sample {i+1}: {len(prepared.packed):,} stored bytes after preparation. Reconvert to update ROM.')
            self.with_sample_packet(i,opt,apply)
        except Exception as e: messagebox.showerror('Sample settings',str(e))

    def apply_instrument(self,i,opt):
        if opt!=self.options[i]: self.remember_sample_change()
        self.options[i]=opt; self.invalidate(); self.fill_samples(); self.refresh_sample()

    def codec_changed(self,event=None):
        self.svars['force_codec'].set(False)
        if self.svars['codec'].get()=='vq16':self.svars['vq_usage'].set(True)
        if self.svars['codec'].get()=='native':
            self.svars['bits'].set(8); self.svars['divide'].set(1)
        self.schedule_size()

    def choose_trace_source(self):
        if not self.mod or self.busy:return
        path=filedialog.askopenfilename(title='Choose a Trace24 ROM with its build report',
                                        filetypes=[('Harmony ROM','*.bin')],initialdir=ROOT)
        if path:
            try:
                from .mixed_trace import training_for_song
                training_for_song(self.mod,path)
                self.trace_source.set(path)
            except (ValueError, OSError, KeyError) as error:
                messagebox.showerror('Trace24 training ROM',str(error))

    def trace_samples(self):
        if not self.mod or self.busy:return
        self.remember_sample_change()
        self.options=[replace(o,codec='trace24',bits=8,divide=1,vq_usage=False)
                      if len(s.pcm) and not (o.locked or o.mute) else o
                      for s,o in zip(self.mod.samples,self.options)]
        self.fit.set(False)
        self.invalidate(); self.fill_samples(); self.select_sample()

    def all_bits(self,bits):
        if not self.mod or self.busy: return
        self.remember_sample_change()
        for o in self.options:
            if not o.locked: o.bits=bits; o.codec='pcm'; o.force_codec=False
        self.invalidate(); self.fill_samples(); self.select_sample()

    def remember_sample_change(self,*,include_export_settings=False):
        export_settings=(self.output_dither.get(),self.trace_depth.get()) if include_export_settings else None
        self.sample_undo.append(([SampleSettings(**asdict(o)) for o in self.options],
                                 dict(self.optimization_notes),export_settings))
        self.sample_undo=self.sample_undo[-20:]

    def compress_samples(self):
        if not self.mod or self.busy: return
        self.remember_sample_change()
        for opt in self.options:
            if not opt.locked: opt.codec='native'; opt.bits=8; opt.divide=1; opt.force_codec=False
        self.invalidate(); self.fill_samples(); self.select_sample()
        self.status.set('Native /1 compression enabled for unlocked samples. Quality is protected; oversized songs report overflow. Use Atari sample to audition. Undo restores settings.')

    def undo_sample_change(self):
        if self.busy or not self.sample_undo: return
        self.options,self.optimization_notes,export_settings=self.sample_undo.pop()
        if export_settings is not None:
            dither,depth=export_settings
            self.output_dither.set(dither);self.trace_depth.set(depth)
        self.clear_excerpt_tails()
        self.invalidate(); self.fill_samples(); self.select_sample()
        self.status.set('Restored previous sample settings. Reconvert to update the ROM.')

    def clear_excerpt_tails(self):
        try: excerpt=bool(self.start.get() or self.end.get())
        except (ValueError,tk.TclError): excerpt=True
        count=0
        if excerpt:
            for i,option in enumerate(self.options):
                if option.tail_limit:
                    option.tail_limit=0; count+=1; self.optimization_notes.pop(i,None)
            if hasattr(self,'svars'):
                self.selecting_sample=True; self.svars['tail_limit'].set(0); self.selecting_sample=False
        return count

    def excerpt_changed(self):
        if self.reference_mode.get()=='openmpt48':self.input_pcm=None
        count=self.clear_excerpt_tails(); self.invalidate()
        if count:
            self.optimization_text.set('Restored optimized tails because excerpt playback restarts instruments at its beginning. Optimize can still reduce divisors for this excerpt.')
            self.status.set(f'Excerpt changed: restored {count} optimized sample tails to preserve restarted notes.')

    def mixer_changed(self):
        count=0
        for i,option in enumerate(self.options):
            if option.tail_limit:
                option.tail_limit=0; count+=1; self.optimization_notes.pop(i,None)
        self.selecting_sample=True; self.svars['tail_limit'].set(0); self.selecting_sample=False
        self.invalidate()
        if count:
            self.optimization_text.set('Restored optimized tails after changing mixer rate. Optimize again to analyze the new playback timing.')
            self.status.set(f'Mixer rate changed: restored {count} optimized sample tails. Optimize again for the new rate.')

    def all_divisors(self):
        if not self.mod or self.busy: return
        try:
            divisor=self.svars['divide'].get()
            if divisor not in range(1,17): raise ValueError('Choose an integer divisor from 1 through 16.')
            self.remember_sample_change(); count=0
            for sample,option in zip(self.mod.samples,self.options):
                if len(sample.pcm) and not option.locked and option.codec!='native':
                    option.divide=divisor; count+=1
            self.invalidate(); self.fill_samples(); self.select_sample()
            self.status.set(f'Applied /{divisor} to {count} unlocked legacy samples (native samples remain /1), across every occurrence. Undo sample change restores the previous settings.')
        except (ValueError,tk.TclError) as e: messagebox.showerror('Downsample divisor',str(e))

    def restore_tail(self):
        if not self.mod or self.busy or not self.samples.selection(): return
        i=int(self.samples.selection()[0])
        if not self.options[i].tail_limit and not self.svars['tail_limit'].get(): return
        self.remember_sample_change(); self.options[i].tail_limit=0
        self.optimization_notes.pop(i,None)
        self.invalidate(); self.fill_samples(); self.select_sample()
        self.status.set(f'Sample {i+1}: restored the optimized tail. Manual trim settings remain in effect.')

    def optimize_selected(self):
        if not self.mod or self.busy or not self.samples.selection(): return
        try:
            i=int(self.samples.selection()[0]); settings=self.settings()
            baseline=[asdict(o) for o in self.options]
            options=[SampleSettings(**o) for o in baseline]
            options[i]=SampleSettings(**{k:v.get() for k,v in self.svars.items()})
            draft=asdict(options[i]); fingerprint=asdict(settings)
            mod,timeline=self.mod,self.timeline
        except (ValueError,tk.TclError) as e: messagebox.showerror('Optimize sample',str(e)); return
        token=self.work_map_token=self.begin_search_map()
        count,cues=self.playback_spf(),tuple(self.reference_cues)
        def done(proposal):
            self.end_search_map(token,'Instrument comparison complete')
            try:
                same=asdict(self.settings())==fingerprint and [asdict(o) for o in self.options]==baseline
                if self.samples.selection()==(str(i),): same=same and {k:v.get() for k,v in self.svars.items()}==draft
            except (ValueError,tk.TclError): same=False
            if not same:
                self.status.set('Sample settings changed during analysis. Click Optimize sample again to use the current settings.'); return
            text=(f'Sample {i+1}: {proposal.before_bytes:,} -> {proposal.after_bytes:,} bytes '
                  f'({proposal.before_bytes-proposal.after_bytes:,} saved); /{options[i].divide} -> /{proposal.option.divide}; '
                  f'{proposal.before_seconds:.3f}s -> {proposal.after_seconds:.3f}s at C-3. '
                  + ' '.join(proposal.reasons))
            if proposal.option!=self.options[i]: self.remember_sample_change()
            self.options[i]=proposal.option; self.optimization_notes[i]=text
            self.invalidate(); self.fill_samples(); self.select_sample()
            self.show_report(dict(sample=i+1,optimization=dict(before_bytes=proposal.before_bytes,after_bytes=proposal.after_bytes,
                before_seconds=proposal.before_seconds,after_seconds=proposal.after_seconds,quality=proposal.quality,
                reasons=proposal.reasons,settings=asdict(proposal.option))))
            self.status.set(f'Sample {i+1} optimized: {proposal.before_bytes-proposal.after_bytes:,} bytes saved. Compare Original sample / Atari sample, or Undo sample change.')
        self.work(f'Analyzing sample {i+1} throughout the song and comparing divisor choices.',
                  lambda progress:run_isolated(jobs.optimize_instrument,(mod,timeline,settings,options,i,count,cues),progress,
                      on_candidate=lambda event:self.pareto_queue.put((token,event))),
                  done,with_progress=True)

    def invalidate(self):
        if self.playing: self.stop_audio()
        self.discard_pending_export()
        self.player_preview_path=None
        self.player_report={}
        self.result=None; self.output_pcm=None; self.output_path=None; self.draw_swatches(); self.refresh_output_description()
        tuner=getattr(self,'sample_tuner',None)
        if tuner is not None and not tuner.closed:
            tuner.sync_playback()
        self.status.set('Settings changed. Convert again to update the ROM and comparison audio.')
        self.schedule_size(); self.refresh_sample()
        self.studio.update()
        self.studio.size(pending='Estimate pending' if self.mod else 'Open a module to estimate its size.')

    def convert_selected(self):
        self.build_selected(publish=False)

    def export_selected(self):
        if self.busy or not self.mod: return
        if self.pending_export is not None:
            destination=self.choose_export_destination(self.pending_export.target)
            if destination is not None:
                self.publish_pending_export(destination)
        else:
            self.build_selected(publish=True)

    def build_selected(self, *, publish):
        if self.busy or not self.mod:
            return
        target=self.cartridge_target.get()
        recipe=self.active_visual_recipe()
        issue=output_issue(recipe,target,self.selected_rate()) if recipe is not None else None
        if issue:
            self.status.set(issue)
            use_builtin=messagebox.askyesno(
                'Visualization requires a different cartridge display',
                f'{issue}\n\nUse the built-in cartridge display for this project? '
                'Your Studio recipe will remain available for editing and preview. '
                'Use Apply to project in the Studio to try it again.',
                default=messagebox.NO, parent=self)
            if not use_builtin:
                return
            self.use_studio_visualization=False
            self.invalidate()
        if target=='encore-arm':
            self.build_encore_player(publish=publish,choose_destination=publish)
        elif target=='harmony' and self.selected_rate()=='2x':
            self.build_harmony_2x(publish=publish,choose_destination=publish)
        elif target=='harmony':
            self.build_rom(publish=publish,choose_destination=publish)

    def discard_pending_export(self):
        if self.pending_export is not None:
            self.pending_export.close()
            self.pending_export=None

    def choose_export_destination(self, suggested):
        suffix=suggested.suffix.lower()
        folder=getattr(self,'export_directory',suggested.parent)
        while not folder.is_dir() and folder!=folder.parent:
            folder=folder.parent
        selected=filedialog.asksaveasfilename(
            parent=self,title='Save Encore player and companion files' if suffix=='.cu' else 'Save cartridge and companion files',
            initialdir=str(folder),initialfile=suggested.name,defaultextension=suffix,
            filetypes=[('Encore player' if suffix=='.cu' else 'Harmony cartridge','*'+suffix)])
        if not selected:
            return None
        target=Path(selected).resolve()
        if target.suffix.lower()!=suffix:
            messagebox.showerror('Export cartridge',f'Choose a filename ending in {suffix.upper()}.',parent=self)
            return None
        if target==self.mod.path.resolve():
            messagebox.showerror('Export cartridge','Choose a filename that preserves the source MOD.',parent=self)
            return None
        return target

    def publish_pending_export(self,destination=None):
        try:
            stage=self.pending_export
            selected=stage.target if destination is None else destination
            names=stage.destination_names(selected)
            if destination is not None:
                protected={self.mod.path.resolve()}
                if getattr(self,'starting_cartridge',None):
                    master=self.starting_cartridge[0]
                    protected.update((master.resolve(),master.with_suffix('.json').resolve()))
                if self.trace_source.get():
                    master=Path(self.trace_source.get())
                    protected.update((master.resolve(),master.with_suffix('.json').resolve()))
                paths=[selected.with_name(name) for name in names.values()]
                if any(path.resolve() in protected for path in paths):
                    raise ValueError('Choose a filename that preserves the source MOD and saved master.')
                if not selected.exists():
                    existing=[path.name for path in paths if path.is_file() and path.suffix.lower() in ('.json','.wav')]
                    if existing and not messagebox.askyesno(
                            'Replace companion files?', 'Replace these files in the selected folder?\n\n'+'\n'.join(existing),
                            default=messagebox.NO,parent=self):
                        return
            path=stage.publish(destination)
        except (OSError,ValueError) as exc:
            self.status.set('Could not save. The converted cartridge is ready to export again.')
            messagebox.showerror('Export cartridge',str(exc),parent=self)
            return
        self.pending_export=None
        self.export_directory=path.parent
        if self.player_preview_path is not None:
            self.player_preview_path=path
            for field in ('player','preview_audio'):
                if self.player_report.get(field) in names:
                    self.player_report[field]=names[self.player_report[field]]
            bank=self.player_report.get('bank')
            self.status.set(f'Saved {path.name} and {bank} in {path.parent}. Copy both to the SD card.'
                            if bank else f'Saved {path}')
        else:
            self.output_path=path
            self.status.set(f'Saved {path} | {self.result_summary()}')
        self.studio.update()

    def player_destination(self, name):
        from hashlib import sha256
        source=self.mod.path
        identity=sha256(source.read_bytes()).hexdigest()[:12]
        return exports_directory()/f'{source.stem}-{identity}'/name

    def player_request_matches(self,source,target,rate,controls,options):
        try:
            return (self.mod and self.mod.path==source and self.cartridge_target.get()==target
                    and self.selected_rate()==rate and self.settings()==controls and self.options==options)
        except (ValueError,tk.TclError):
            return False

    def build_rom(self, *, full_song=False, standard_z=None, publish=True, choose_destination=False):
        if not self.mod or self.busy or self.cartridge_target.get()!='harmony' or self.selected_rate()=='2x': return
        try: settings=self.settings()
        except ValueError as exc: messagebox.showerror('Settings',str(exc)); return
        except tk.TclError: messagebox.showerror('Settings','Enter valid numeric settings.'); return
        options=[SampleSettings(**asdict(x)) for x in self.options]
        requested_rate=self.selected_rate()
        fingerprint=asdict(settings)
        if (full_song or standard_z is not None) and settings.reference_mode=='openmpt48':
            self.status.set('These comparison builds use native PCM8. Convert uses the selected OpenMPT reference.')
            return
        workflow=self.encode_workflow()
        measure_dtw=self.zimtohrli_dtw.get()
        mod,timeline=self.mod,self.timeline
        optimize_z=not full_song and standard_z is not False
        previous=self.result if optimize_z and workflow.use_saved else None
        matching_request=bool(previous and previous.report.get('encoder_requested_samples')==[asdict(o) for o in options])
        if previous and (not seed_settings_match(previous.report.get('settings'),settings)
                         or (previous.sample_settings!=options and not matching_request)):
            previous=None
        folder=exports_directory()
        stem=''.join(c if c.isalnum() or c in '-_' else '_' for c in mod.path.stem)
        mode='-Harmony-Dual' if settings.dual_volume else '-Harmony'
        suffix=('-OpenMPT48' if settings.reference_mode=='openmpt48' else
                '-SNR' if full_song else '-Quick' if standard_z is False else '-Z-Trial' if standard_z else '')
        if settings.mixer_rate==7867:
            mode+='-Half'
        extension='.bin'
        target=folder/(stem+mode+suffix+extension)
        requested=[asdict(o) for o in options]
        profile_seed=getattr(self,'starting_cartridge',None) if workflow.use_saved else None
        candidates,cues=tuple(self.candidate_cartridges),tuple(self.reference_cues)
        path=target
        if settings.trace_source and path.resolve()==Path(settings.trace_source).resolve():
            path=folder/(stem+mode+suffix+'-Next'+extension)
        if choose_destination:
            path=self.choose_export_destination(path)
            if path is None: return
        token=self.begin_search_map() if optimize_z and standard_z is None else None
        self.work_map_token=token
        def build(progress):
            from .export_files import stage_export
            result, pcm = run_isolated(jobs.build_audio,
                (mod, timeline, settings, options, target, previous, profile_seed, full_song, standard_z, measure_dtw,
                 candidates,cues,workflow),
                progress, on_candidate=(lambda event:self.pareto_queue.put((token,event))) if token else None)
            saving = BuildStep(progress, 3, 3, 'Prepare cartridge, build report and audio preview')
            staged = stage_export(result, pcm, path, progress=saving,stage_root=self.temp.name)
            return result, pcm, staged
        def done(value):
            result, pcm, staged = value
            self.finish_export_map(token,result.report)
            try:
                current=(self.mod is mod and self.cartridge_target.get()=='harmony' and
                         self.selected_rate()==requested_rate and asdict(self.settings())==fingerprint and self.encode_workflow()==workflow and
                         [asdict(o) for o in self.options]==requested)
            except (ValueError,tk.TclError):
                current=False
            if not current:
                staged.close()
                self.status.set('Settings changed during conversion. Convert again for the current settings.'); return
            self.discard_pending_export()
            self.pending_export=staged
            self.built((result,pcm,staged.staged),verb='Ready to audition')
            if publish: self.publish_pending_export(path if choose_destination else None)
        self.work('Converting to BIN',build,done,with_progress=True,discard=lambda value:value[2].close())

    def build_harmony_2x(self, *, choose_master=False, publish=True, choose_destination=False):
        if not self.mod or self.busy or self.cartridge_target.get() != 'harmony':
            return
        from .harmony2x_export import compatible_master, default_name, stage_player
        try:
            controls = self.settings()
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror('Original Harmony 2×', str(exc))
            return
        source = self.mod.path
        workflow=self.encode_workflow()
        master = None
        if choose_master:
            selected = filedialog.askopenfilename(title='Choose the saved 1× master for this MOD (keep its JSON beside it)',
                         initialdir=exports_directory(),filetypes=[('Original Harmony scanline-rate master','*.bin')])
            if not selected:
                return
            master = Path(selected)
            self.select_rate(2)
            controls=self.settings()
        elif (workflow.use_saved and self.result and self.output_path and compatible_master(self.result.report)
                and saved_settings_match(self.result.report.get('settings'),controls)
                and self.options == self.result.sample_settings):
            master = self.output_path
        target = self.player_destination(default_name(source))
        if choose_destination:
            target=self.choose_export_destination(target)
            if target is None: return
        requested_rate=self.selected_rate()
        options = [replace(o) for o in self.options]
        candidates, cues = tuple(self.candidate_cartridges), tuple(self.reference_cues)
        token=self.work_map_token=self.begin_search_map()
        def build(progress):
            return stage_player(source, target, master=master, controls=controls, options=options,
                                exact_master=choose_master,workflow=EncodeWorkflow() if choose_master else workflow,
                                candidate_cartridges=candidates, reference_cues=cues,
                                progress=progress, isolated=True,stage_root=self.temp.name,
                                on_candidate=lambda e:self.pareto_queue.put((token,e)))
        def done(value):
            staged, info = value
            self.finish_export_map(token,info)
            if not self.player_request_matches(source,'harmony',requested_rate,controls,options) or self.encode_workflow()!=workflow:
                staged.close()
                self.status.set('Settings changed during conversion. Convert again for the current settings.')
                return
            self.player_built(staged,info,publish,destination=target if choose_destination else None)
        self.work('Building Original Harmony 2× player', build, done, with_progress=True,
                  discard=lambda value:value[0].close())

    def sample_score_reason(self):
        """Explain why a project needs the standard tracker."""
        from .encore_arm.classic import ANALYZERS
        if self.start.get() or self.end.get():
            return 'an excerpt is selected'
        if not self.normalize_mod.get() or self.gain.get()!=1:
            return 'manual output levels are selected'
        if self.reference_wav.get() or self.reference_cues or self.compare_grain_scores.get():
            return 'custom reference or grain scoring is selected'
        if any(option != SampleSettings(bits=8) for option in self.options):
            return 'instrument settings were edited'
        recipe=self.active_visual_recipe()
        if recipe.mode!='classic' or (not recipe.design.scene and
                any(effect in ANALYZERS for effect,_,_ in recipe.design.bands())):
            return 'the display uses precomputed tracker cues'
        return ''

    def build_encore_player(self, *, publish=True, choose_destination=False):
        if not self.mod or self.busy or self.cartridge_target.get()!='encore-arm':
            return
        from .encore_arm.export import default_player_name, stage_player
        try:
            controls = self.settings()
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror('Encore player', str(exc))
            return
        rate = self.encore_arm_rate.get()
        workflow=self.encode_workflow()
        source = self.mod.path
        target = self.player_destination(default_player_name(source, rate))
        if choose_destination:
            target=self.choose_export_destination(target)
            if target is None: return
        if rate=='2x' and self.sample_score.get() and not self.sample_score_reason():
            from .encore_arm.sample_score import compile_score
            recipe=self.active_visual_recipe()
            options=[replace(option) for option in self.options]
            def compile_current(progress):
                return compile_score(source,target,recipe=recipe,progress=progress,
                                     stage_root=self.temp.name,content_named_bank=True,depth=controls.trace_depth)
            def accept(value):
                staged,info=value
                if (not self.player_request_matches(source,'encore-arm',rate,controls,options)
                        or not self.sample_score.get() or self.sample_score_reason()):
                    staged.close()
                    self.status.set('Settings changed. Convert again to update the cartridge.')
                    return
                self.player_built(staged,info,publish,destination=target if choose_destination else None)
            self.work('Compiling Encore Sample Score',compile_current,accept,with_progress=True,
                      discard=lambda value:value[0].close())
            return
        master = None
        seed=getattr(self,'starting_cartridge',None)
        from .tracker import same_encore_master_settings
        if workflow.use_saved and seed and same_encore_master_settings(seed[1],controls) and seed[2]==[asdict(o) for o in self.options]:
            master=seed[0]
        options = [replace(o) for o in self.options]
        cues=tuple(self.reference_cues)
        token=self.work_map_token=self.begin_search_map()
        def build(progress):
            return stage_player(source, target, rate, master=master, options=options,
                                controls=controls, reference_cues=cues, progress=progress, isolated=True,stage_root=self.temp.name,workflow=workflow,
                                on_candidate=lambda e:self.pareto_queue.put((token,e)))
        def done(value):
            staged, info = value
            self.finish_export_map(token,info)
            if not self.player_request_matches(source,'encore-arm',rate,controls,options) or self.encode_workflow()!=workflow:
                staged.close()
                self.status.set('Settings changed during conversion. Convert again for the current settings.')
                return
            self.player_built(staged,info,publish,destination=target if choose_destination else None)
        self.work('Building Harmony Encore player', build, done, with_progress=True,
                  discard=lambda value:value[0].close())

    def player_built(self,staged,info,publish,*,destination=None):
        self.discard_pending_export()
        self.pending_export=staged
        self.player_preview_path=staged.staged
        self.player_report=info
        self.result=self.output_path=self.output_pcm=None
        self.show_report(info)
        note=f'Ready to audition {staged.target.name}. Play Atari mix or preview in Stella.'
        score=info.get('score_compression')
        if score:
            note=(f"{staged.target.name} uses {score['after']['score_bytes']:,} score bytes. "
                  f"{score['changed_triggers']:,} of {score['triggers']:,} grain starts changed.")
        elif info.get('score_fit_comparisons'):
            note=f"{staged.target.name} kept the exact score after comparing lossy grain starts."
        search=info.get('optimization', {})
        if search.get('trials'):
            selected='Optimized bank' if search['selected'] else 'Original fit retained'
            note=f"{selected} after {len(search['trials'])} mixes. See Build report for scores."
        self.status.set(note)
        self.studio.update()
        if self.size_after is not None:
            self.after_cancel(self.size_after)
        self.preview_size()
        if publish: self.publish_pending_export(destination)

    def built(self,value,*,verb='Saved'):
        self.result,self.output_pcm,self.output_path=value
        self.player_preview_path=None
        self.options=[replace(o) for o in self.result.sample_settings]
        self.progress['value']=self.result.report['used_bytes']; self.fill_samples(); self.show_report(self.result.report); self.select_sample(); self.schedule_size()
        self.status.set(f'{verb} {self.output_path.name} | {self.result_summary()}')
        self.studio.update(); self.studio.size(self.result.report['used_bytes'],measured=True)

    def result_summary(self):
        report=self.result.report
        status=f'{report["free_bytes"]:,} bytes free | Full-band SNR {format_snr(report.get("song_total_snr_db"))}'
        spend=report.get('joint_search', {}).get('quality_spend')
        if spend and spend['final_free_bytes']:
            reason={'time_budget':'search time reached', 'trial_limit':'trial limit reached',
                    'no_verified_upgrade':'no tested upgrade passed'}.get(spend['stop_reason'], spend['stop_reason'])
            status+=f" | {reason.capitalize()} in free-space search ({spend['packed_trials']} trials scored)"
        for field,name in (('song_zimtohrli_dtw_distance','Zimtohrli DTW'),('song_presence_distance','Instrument presence loss'),
                           ('song_zimtohrli_distance','Zimtohrli aligned')):
            if field in report:
                distance=report[field]
                label=f'{distance:.6f}' if distance is not None else 'unavailable (see build report)'
                status+=f' | {name} {label}'
        return status

    def show_report(self,data):
        self.report.delete('1.0','end'); self.report.insert('end',json.dumps(data,indent=2,ensure_ascii=False))
        self.studio.report_storage(data)

    def reference_changed(self):
        self.input_pcm=None
        self.invalidate()

    def play_original(self):
        if not self.mod or self.busy: return
        mode=self.active_reference_mode()
        preview=self.player_report if self.player_preview_path else {}
        start=preview.get('preview_start_seconds',self.start.get())
        end=preview.get('preview_end_seconds',self.end.get())
        cache_key=(mode,start,end) if mode=='openmpt48' else mode
        if self.input_pcm_mode!=cache_key:
            self.input_pcm=None
        self.input_pcm_mode=cache_key
        if mode=='openmpt48':
            if self.input_pcm is not None:
                self.play(self.input_pcm,48000,start);return
            args=(self.mod,self.timeline,replace(self.settings(),start=start,end=end))
            def load(progress):
                return run_isolated(jobs.openmpt_listening_reference,args,progress)
            def ready(pcm):
                self.input_pcm=pcm;self.play(pcm,48000,start)
            self.work('Rendering the signed16 OpenMPT reference…',load,ready,with_progress=True)
            return
        if self.input_pcm is not None: self.play(self.input_pcm,44100); return
        from .original_playback import decode_original
        source, duration, directory = self.mod.path, self.timeline.duration, self.temp.name
        def decode(progress):
            return decode_original(source, duration, directory, progress=progress)
        def done(pcm): self.input_pcm=pcm; self.play(pcm,44100)
        self.work('Rendering original MOD through libopenmpt…',decode,done,with_progress=True)

    def play_converted(self):
        if self.player_preview_path and self.player_report.get('preview_audio'):
            import wave
            path=self.player_preview_path.with_name(self.player_report['preview_audio'])
            try:
                with wave.open(str(path),'rb') as source:
                    rate=source.getframerate()
                    pcm=np.frombuffer(source.readframes(source.getnframes()),dtype='<i2')
            except (OSError,wave.Error) as exc:
                messagebox.showerror('Cartridge preview',str(exc))
                return
            self.play(pcm,rate,self.player_report.get('preview_start_seconds',self.start.get()))
            return
        if self.output_pcm is None or self.result is None: self.status.set('Convert first to hear the Atari mix.'); return
        rate=self.result.report.get('preview_rate_hz',round(playback_rate(self.result.report)))
        self.play(self.output_pcm,rate,self.start.get())

    def play(self,pcm,rate,offset=0,sample=False):
        import winsound
        window=getattr(self,'visualization_window',None)
        if window is not None and window.winfo_exists():
            window.stop_audio()
        self.stop_audio(); self.sample_playback=sample; start=0 if sample else max(0,self.seek.get()-offset); index=min(len(pcm),int(start*rate))
        if index>=len(pcm): start=0; index=0
        path=Path(self.temp.name)/'playing.wav'; write_wav(path,pcm[index:],rate)
        winsound.PlaySound(str(path),winsound.SND_FILENAME|winsound.SND_ASYNC)
        self.playing=True; self.play_clock=time.monotonic(); self.play_start=start+offset
        self.play_pcm=pcm; self.play_rate=rate; self.play_offset=offset
        self.status.set('Playing. Click the timeline to reposition; press the desired playback button to resume there.')

    def stop_audio(self):
        try:
            import winsound
            winsound.PlaySound(None,0)
        except ImportError: pass
        self.playing=False

    def stop(self):
        self.stop_audio()
        self.stop_sample_preview()
        self.work_cancel.set()
        self.size_cancel.set()
        self.size_revision += 1
        if self.size_after is not None:
            self.after_cancel(self.size_after)
            self.size_after=None
        if self.size_activity.running:
            if self.size_running: self.size_activity.update_progress(None,'Stopping…')
            else: self.size_activity.finish('Stopped',error=True)
            self.size_text.set('ROM size calculation stopped.')
        if self.busy:
            self.work_activity.update_progress(None,'Stopping…')
        if self.pareto_view is not None:
            self.pareto_view.stop_motion()
            if self.pareto_running:
                self.pareto_view.finish('Search stopped')
                self.pareto_running=False
        tuner=getattr(self,'sample_tuner',None)
        if tuner is not None and tuner.winfo_exists():
            tuner.stop_work()
        if self.scope_preview is not None and self.scope_preview.winfo_exists():
            self.scope_preview.pause()
        for process in self.stella_previews:
            if process.poll() is None:
                try: process.terminate()
                except ProcessLookupError: pass
        self.stella_previews.clear()
        self.stop_pending=self.busy or self.size_running or self.sample_preview_running() or bool(getattr(tuner,'running',False))
        self.status.set('Stopping…' if self.stop_pending else 'Stopped.')

    def sample_edited(self):
        if self.selecting_sample: return
        self.schedule_size(); self.refresh_sample()

    def stop_sample_preview(self):
        request=getattr(self,'packet_request',None)
        if request is not None:
            request.stop()
            if not request.future.done():
                self.sample_details.set('Sample preparation stopped.')

    def sample_preview_running(self):
        return any(not finished.is_set() for finished in getattr(self,'packet_workers',()))

    def editor_packet(self,i,opt,settings,built,*,explicit=False):
        request=getattr(self,'packet_request',None)
        if built is not None or opt.codec in ('auto','pcm'):
            if request is not None:
                request.stop()
                self.packet_request=None
            if built is not None:
                return built.prepared[i+1],None
            from .playback_analysis import prepare_for_song
            return prepare_for_song(self.mod,self.timeline,settings,self.options,i,opt),None
        key=packet_key(self.mod,self.timeline,settings,self.options,i,opt)
        if request is not None and request.key==key and request.future.done():
            if request.future.exception() is None or (not explicit and not request.cancelled.is_set()):
                return request.future.result(),request
        if (request is None or request.key!=key or
            (explicit and (request.cancelled.is_set() or request.future.done()))):
            if request is not None:
                request.stop()
            request=self.packet_request=PacketRequest(self,key,self.mod,self.timeline,settings,self.options,i,opt)
        return None,request

    def with_sample_packet(self,i,opt,action):
        settings=self.settings()
        built=self.matching_z_result(settings,self.options) if opt==self.options[i] else None
        packet,request=self.editor_packet(i,opt,settings,built,explicit=True)
        if packet is not None:
            action(packet)
            return
        request.start()
        def ready(prepared):
            if request.cancelled.is_set() or self.samples.selection()!=(str(i),):
                return
            draft=SampleSettings(**{k:v.get() for k,v in self.svars.items()})
            if request.key==packet_key(self.mod,self.timeline,self.settings(),self.options,i,draft):
                action(prepared)
        self.work(f'Preparing sample {i+1}',request.wait,ready,with_progress=True)

    def refresh_sample(self):
        if not hasattr(self,'sample_details') or not self.mod or not self.samples.selection():
            self.stop_sample_preview()
            self.packet_request=None
            return
        try:
            i=int(self.samples.selection()[0]); sample=self.mod.samples[i]
            opt=SampleSettings(**{k:v.get() for k,v in self.svars.items()})
            draft=opt!=self.options[i]
            settings=self.settings()
            built=None if draft else self.matching_z_result(settings,self.options)
            if built is None and opt.codec=='traceflex':
                self.stop_sample_preview()
                self.packet_request=None
                if not self.result or draft or 'z_optimization' in self.result.report:
                    self.sample_details.set('Open Sample Tuner to train and audition this Flexible Trace draft.')
                    self.waveform.delete('all')
                    return
                prepared=self.result.prepared[i+1]
            else:
                prepared,request=self.editor_packet(i,opt,settings,built)
                if prepared is None:
                    self.sample_details.set('Sample preparation stopped.' if request.cancelled.is_set() else 'Preparing stored waveform…')
                    self.draw_sample_comparison(sample.pcm,(),opt.divide)
                    return
            info=sample_info(sample,prepared,opt,PITCHES[self.pitch.get()])
            state='Unapplied edits' if draft else ('Built ROM settings' if self.result else 'Current settings; auto-fit may change on build')
            changes=[]
            if info['muted']: changes.append('MUTED')
            elif info['prepared_silent']:
                changes.append('SILENT source sample' if info['source_silent'] else 'WARNING: preparation reduced this sample to silence; increase precision or gain, or reduce downsampling')
            if info['explicitly_trimmed']: changes.append(f"Explicit trim: {info['explicitly_trimmed']:,} source points")
            if info['loop_tail_removed']: changes.append(f"Unreachable loop tail removed: {info['loop_tail_removed']:,} points")
            if info['optimized_tail_removed']: changes.append(f"Optimized tail removed: {info['optimized_tail_removed']:,} source points")
            if not changes: changes.append('No sample-length trimming')
            if built is not None:
                row=next((row for row in built.report.get('sample_analysis',()) if row['sample']==i+1),None)
                if row is not None: info['stored_bytes']=row['stored_bytes']
            self.sample_details.set(f"{state} | {info['codec'].upper()} | Source {info['source_points']:,} pts / {info['source_seconds']:.3f}s -> stored {info['stored_points']:,} pts / {info['stored_seconds']:.3f}s, {info['stored_bytes']:,} bytes. "+'; '.join(changes))
            self.draw_sample_comparison(sample.pcm,prepared.pcm,prepared.divide)
        except (ValueError,OSError,RuntimeError,tk.TclError) as e:
            self.sample_details.set('Sample preview unavailable: '+str(e))

    def audition_sample(self,atari=False):
        if not self.mod or self.busy or not self.samples.selection(): return
        try:
            i=int(self.samples.selection()[0]); opt=SampleSettings(**{k:v.get() for k,v in self.svars.items()})
            built=self.matching_z_result(self.settings(),self.options) if opt==self.options[i] else None
            if built is None and opt.codec=='traceflex':
                self.open_sample_tuner()
                return
            settings=self.settings()
            def play(prepared):
                pcm,rate,_,info=audition(self.mod.samples[i],opt,atari=atari,filtered=settings.filter,
                    period=PITCHES[self.pitch.get()],master_gain=settings.gain,mixer_rate=settings.mixer_rate,
                    playback_spf=self.playback_spf(),prepared=prepared,output_dither=settings.output_dither,
                    dual_volume=settings.dual_volume)
                self.play(pcm,rate,sample=True); self.refresh_sample()
                self.status.set(('Atari' if atari else 'Original')+' sample audition at '+self.pitch.get()+': isolated voice at mix gain; '+('3-second loop preview.' if (info['loop'] if atari else self.mod.samples[i].loop_start<self.mod.samples[i].loop_end) else 'complete one-shot.'))
            self.with_sample_packet(i,opt,play)
        except Exception as e: messagebox.showerror('Sample audition',str(e))

    def draw_sample_comparison(self,source,processed,divide):
        c=self.waveform; c.delete('all'); w=max(100,c.winfo_width()); total=max(1,len(source))
        for pcm,y,color,label,scale in ((source,30,MUTED,'Original',1),(processed,78,ACCENT,'Stored Atari sample',divide)):
            c.create_line(0,y,w,y,fill='#3a485a'); c.create_text(5,y-22,text=label,anchor='nw',fill=color,font=('Segoe UI',8))
            if len(pcm):
                ids=np.linspace(0,len(pcm)-1,min(w,len(pcm))).astype(int); points=[]
                for idx in ids: points.extend((min(w,idx*scale/total*w),y-float(pcm[idx])*.14))
                if len(points)>=4:c.create_line(*points,fill=color)

    def seek_click(self,event):
        if not self.timeline: return
        self.stop_audio()
        self.seek.set(max(0,min(self.timeline.duration,(event.x-49)/max(1,self.timeline_canvas.winfo_width()-61)*self.timeline.duration)))
        self.studio.cursor()

    def seek_changed(self):
        if self.playing: self.stop_audio()
        self.studio.cursor()

    def animate(self):
        if self.playing:
            pos=self.play_start+time.monotonic()-self.play_clock
            if pos-self.play_offset>=len(self.play_pcm)/self.play_rate: self.stop_audio()
            elif not self.sample_playback: self.seek.set(pos)
        duration=self.timeline.duration if self.timeline else 0; pos=self.seek.get()
        if self.playing and self.sample_playback:
            pos=time.monotonic()-self.play_clock; duration=len(self.play_pcm)/self.play_rate
        self.clock.configure(text=f'{int(pos)//60}:{int(pos)%60:02} / {int(duration)//60}:{int(duration)%60:02}')
        if self.playing and not self.sample_playback: self.studio.cursor()
        if not self.spectrum.winfo_ismapped():
            self.after(50 if self.playing else 250,self.animate)
            return
        self.spectrum.delete('all'); self.spectrum.create_text(10,12,text='Playback spectrum',anchor='w',fill=MUTED,font=('Segoe UI',9))
        if self.playing:
            idx=int((pos-self.play_offset)*self.play_rate); a=self.play_pcm[max(0,idx-512):idx]
            if len(a)>16:
                power=np.abs(np.fft.rfft(a*np.hanning(len(a))))/max(1,len(a))/32768
                edges=np.geomspace(1,max(2,len(power)-1),33).astype(int); width=(self.spectrum.winfo_width()-20)/32
                colors=THEMES[self.theme.get()]
                for i in range(32):
                    p=power[edges[i]:max(edges[i]+1,edges[i+1])]; height=max(0,min(62,62+18*np.log10(max(1e-5,float(np.max(p))))))
                    self.spectrum.create_rectangle(10+i*width,88-height,8+(i+1)*width,88,fill=rgb(colors[i%len(colors)]),outline='')
        self.after(50 if self.playing else 250,self.animate)

    def draw_timeline(self):
        if hasattr(self,'studio'):
            self.studio.timeline()

    def draw_wave(self,pcm):
        c=self.waveform; c.delete('all'); w=max(100,c.winfo_width()); h=100
        c.create_line(0,50,w,50,fill='#3a485a')
        if len(pcm):
            ids=np.linspace(0,len(pcm)-1,min(w,len(pcm))).astype(int); points=[]
            for x,v in zip(np.linspace(0,w,len(ids)),pcm[ids]): points.extend((x,h/2-float(v)*.34))
            if len(points)>=4: c.create_line(*points,fill=ACCENT)

    def draw_swatches(self):
        if not hasattr(self,'swatches'): return
        c=self.swatches; c.delete('all'); colors=THEMES[self.theme.get()]; w=max(1,c.winfo_width())
        try: brightness=self.brightness.get()
        except (ValueError,tk.TclError): brightness=0
        for i,col in enumerate(colors): c.create_rectangle(i*w/len(colors),0,(i+1)*w/len(colors),25,fill=rgb(col,brightness),outline='')

    def preview_stella(self):
        player = getattr(self,'player_preview_path',None)
        rom = player or self.output_path
        if not rom:
            messagebox.showinfo('Preview in Stella', 'Open a MOD and click Convert. When the cartridge is ready, click Preview in Stella. You can preview before exporting.', parent=self)
            return
        executable=Path(self.stella.get())
        from .stella_play import playback_command
        try:
            for old in self.stella_previews:
                if old.poll() is None:
                    old.terminate()
                    old.wait(timeout=2)
            self.stella_previews.clear()
            if self.stella_media is not None:
                self.stella_media.cleanup()
                self.stella_media=None
            if self.pending_export is not None:
                # The child may still be opening the bank when Export or a new conversion removes the stage.
                self.stella_media=tempfile.TemporaryDirectory(prefix='stella-cart-',dir=self.temp.name)
                directory=Path(self.stella_media.name)
                for name in (rom.name,*self.pending_export.sidecars):
                    if Path(name).suffix.lower()!='.wav':
                        shutil.copyfile(rom.with_name(name),directory/name)
                rom=directory/rom.name
            args = playback_command(executable, rom, {} if player else self.result.report, Path(self.temp.name)/'stella')
            env=os.environ.copy()
            if args[1:3]==['-m','modmagic.stella_original']:
                from .stella_sdl import sdl_path
                try:
                    env['SDL2_PATH']=str(sdl_path(executable))
                except OSError:
                    self.stella_setup('The built-in cartridge player needs SDL2.dll from the 64-bit Windows Stella installation to open its video and audio window.')
                    return
            elif not executable.is_file():
                self.stella_setup('This cartridge opens in desktop Stella. MOD Magic could not find Stella.exe at the location shown on the Advanced tab.')
                return
            with tempfile.NamedTemporaryFile(dir=self.temp.name, suffix='.log', delete=False) as log:
                log_path=Path(log.name)
                process=subprocess.Popen(args, cwd=ROOT, env=env, stderr=log)
            self.stella_previews.append(process)
            self.status.set('Opening cartridge in Stella…')
            self.after(350,self.watch_stella,process,log_path)
        except subprocess.TimeoutExpired:
            self.status.set('The previous Stella preview is still closing. Try playback again in a moment.')
        except (OSError,ValueError) as e: messagebox.showerror('Stella launch',f'{e}\n\n{rom}')

    def stella_setup(self, reason):
        dialog=tk.Toplevel(self)
        dialog.title('Set up Stella preview')
        dialog.transient(self)
        frame=ttk.Frame(dialog,padding=18)
        frame.pack()
        instructions=('Install the 64-bit Windows edition of Stella, then click Preview in Stella again. '
                      'For Windows Sandbox, install Stella inside the sandbox. '
                      'If Stella is already installed in another folder, choose its executable below.')
        ttk.Label(frame,text=reason+'\n\n'+instructions,wraplength=440,justify='left').pack(anchor='w',pady=(0,16))
        row=ttk.Frame(frame)
        row.pack(fill='x')
        def browse():
            path=filedialog.askopenfilename(parent=dialog,title='Choose Stella.exe',filetypes=[('Stella executable','Stella.exe')])
            if path:
                self.stella.set(path)
                dialog.destroy()
                self.after_idle(self.preview_stella)
        ttk.Button(row,text='Stella downloads',command=lambda:webbrowser.open('https://stella-emu.github.io/downloads.html')).pack(side='left')
        ttk.Button(row,text='Choose Stella.exe…',command=browse).pack(side='left',padx=6)
        ttk.Button(row,text='Close',command=dialog.destroy).pack(side='right')
        dialog.grab_set()
        self.status.set('Stella preview needs setup.')

    def watch_stella(self,process,log_path):
        if process not in self.stella_previews:
            if process.poll() is not None:
                log_path.unlink(missing_ok=True)
            return
        code=process.poll()
        if code is None:
            self.after(700,self.watch_stella,process,log_path)
            return
        self.stella_previews.remove(process)
        try:
            if code:
                with log_path.open('rb') as log:
                    log.seek(max(0,log_path.stat().st_size-1800))
                    reason=log.read().decode(errors='replace').strip()
                reason=reason or f'Stella exited with code {code}.'
                if 'Open the audio output' in reason:
                    reason+='\n\nEnable a Windows audio output device, then try preview again.'
                elif 'SDL2.dll' in reason or 'WinError 193' in reason:
                    reason+='\n\nInstall the 64-bit Windows edition of Stella and choose its Stella.exe on the Advanced tab.'
                self.status.set('Stella preview failed.')
                messagebox.showerror('Stella preview failed',reason,parent=self)
            elif self.status.get()=='Opening cartridge in Stella…':
                self.status.set('Stella preview closed.')
        finally:
            log_path.unlink(missing_ok=True)

    def save_project(self):
        if not self.mod: return
        path=filedialog.asksaveasfilename(defaultextension='.modmagic.json',filetypes=[('MOD MAGIC project','*.modmagic.json')])
        if path:
            try:
                project=dict(source=str(self.mod.path.resolve()),settings=asdict(self.settings()),samples=[asdict(x) for x in self.options],
                             visualization=self.visual_recipe.data(),
                             use_studio_visualization=self.use_studio_visualization,
                             use_saved_cartridge=self.use_saved_cartridge.get(),optimize_all_samples=self.encode_workflow().fit_samples,
                             compare_grain_scores=self.compare_grain_scores.get(),sample_score=self.sample_score.get(),
                             encore_arm_rate=self.encore_arm_rate.get(),harmony_output_rate=self.harmony_rate,
                             output_target=self.cartridge_target.get())
                if self.candidate_cartridges:project['candidate_cartridges']=list(self.candidate_cartridges)
                if self.reference_cues:project['reference_cues']=list(self.reference_cues)
                if self.pending_export is None and self.output_path and self.matching_z_result(self.settings(),self.options):
                    project['starting_cartridge']=str(self.output_path.resolve())
                elif (self.starting_cartridge and saved_settings_match(self.starting_cartridge[1],self.settings())
                      and self.starting_cartridge[2]==project['samples']):
                    project['starting_cartridge']=str(self.starting_cartridge[0].resolve())
                Path(path).write_text(json.dumps(project,indent=2),encoding='utf8')
            except Exception as e: messagebox.showerror('Save project',str(e))

    def load_project(self,path=None):
        if self.busy: return
        path=path or filedialog.askopenfilename(filetypes=[('MOD MAGIC project','*.json')])
        if not path: return
        try:
            path=Path(path)
            data=json.loads(path.read_text(encoding='utf-8-sig'))
            for flag in ('use_saved_cartridge','optimize_all_samples','use_studio_visualization','compare_grain_scores','sample_score'):
                if flag in data and type(data[flag]) is not bool:
                    raise ValueError(f'The project setting {flag} needs a true or false value.')
            if data.get('encore_arm_rate','1x') not in RATES:
                raise ValueError('Unknown Encore ARM playback rate.')
            if data.get('harmony_output_rate','1x') not in RATES:
                raise ValueError('Unknown Original Harmony playback rate.')
            if len(data['samples'])!=31: raise ValueError('Project must contain 31 sample settings.')
            notes=[]
            target=data.get('output_target') or data['settings'].get('cartridge_target','harmony')
            if target in ('encore','tracker','encore-tracker'):
                notes.append('This project now builds the physical Harmony Encore ARM player.')
                if target!='tracker':
                    data.pop('starting_cartridge',None)
                data['encore_arm_rate']='0.5x' if target=='tracker' and data['settings'].get('mixer_rate')==7867 else '1x'
                target='encore-arm'
            if target not in ('harmony','encore-arm'):
                raise ValueError(f'Unknown cartridge target {target!r}.')
            data['output_target']=target
            if 'mixer_rate' not in data['settings']:
                data['settings'].update(mixer_rate=7867,spectrum=False,visual_fps=60)
                cleared=sum(bool(sample.get('tail_limit',0)) for sample in data['samples'])
                for sample in data['samples']: sample['tail_limit']=0
                notes.append('Legacy project uses one update every two scanlines.'+(f' Restored {cleared} optimized tails; Optimize again before rebuilding.' if cleared else ''))
            Settings(**data['settings']); migrated=0
            Recipe.read(data.get('visualization', data['settings'].get('visualization')))
            for sample in data['samples']:
                if sample.get('divide',1)==32: sample['divide']=16; migrated+=1
                option=SampleSettings(**sample)
                if option.divide not in range(1,17): raise ValueError('Sample divisors must be integers from 1 through 16.')
            if migrated: notes.append(f'Changed {migrated} legacy /32 settings to the new maximum /16.')
            if notes: data['migration_note']='Loaded project. '+' '.join(notes)+' Reconvert to refresh the ROM.'
            source=Path(data['source'])
            if not source.is_absolute() and (path.parent/source).is_file():
                source=path.parent/source
            if not source.is_file(): raise ValueError('Source MOD is missing at '+str(source))
            ref=data['settings'].get('reference_wav')
            if ref:data['settings']['reference_wav']=str((path.parent/Path(ref)).resolve())
            data['candidate_cartridges']=[str((path.parent/Path(p)).resolve()) for p in data.get('candidate_cartridges',())]
            if data.get('starting_cartridge'):
                cartridge=Path(data['starting_cartridge'])
                data['starting_cartridge']=str(cartridge if cartridge.is_absolute() else path.parent/cartridge)
            self.open_mod(source.resolve(),project=data)
        except Exception as e: messagebox.showerror('Load project',str(e))

    def close(self):
        with self.delivery_lock:
            self.closing=True
        self.stop()
        window=getattr(self,'visualization_window',None)
        if window is not None and window.winfo_exists():window.close()
        self.discard_pending_export()
        while True:
            try: _,_,discard,value,_=self.tasks.get_nowait()
            except queue.Empty: break
            if discard and value is not None: discard(value)
        if self.pareto_view is not None:
            self.pareto_view.close()
        tuner=getattr(self,'sample_tuner',None)
        if tuner is not None and tuner.winfo_exists():tuner.close()
        if self.scope_preview is not None and self.scope_preview.winfo_exists():self.scope_preview.close()
        self.size_activity.bar.stop(); self.work_activity.bar.stop()
        for timer in self.tk.call('after','info'): self.after_cancel(timer)
        self.destroy()

def main():
    app=App()
    import sys
    if sys.argv[1:]==['--encore-studio']:
        from .encore_arm import classic, gallery
        app.cartridge_target.set('encore-arm')
        app.select_rate(2)
        if app.visual_recipe.mode!='classic':
            scene='Vector Highway'
            app.visual_recipe=replace(classic_recipe(),classic_palette=gallery.SCENES[scene][0],
                                      design=classic.Design(scene=scene,background='Black'))
        app.after_idle(app.open_visualization_studio)
    elif len(sys.argv)>1:
        path=Path(sys.argv[1])
        opener=app.load_project if path.suffix.lower()=='.json' else app.open_mod
        app.after(150,opener,path)
    app.mainloop()

if __name__=='__main__': main()

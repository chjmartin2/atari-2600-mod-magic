"""Presentation for the desktop encoder. All transport and build actions use the workbench jobs."""
from itertools import islice
from pathlib import Path
from .status_layout import reserve_lines
import tkinter as tk
from tkinter import ttk

import numpy as np

from .audio import sample_rate
from .encode_workflow import WORKFLOWS
from .flex_search import DEPTHS
from .flex_trace import POOL_SIZES
from .pareto_view import RADAR_DIRECTIONS, radar_outline, scope_fields, _scope_title
from .themes import THEMES


BG = '#191613'
PANEL = '#2b2520'
SCREEN = '#151311'
EDGE = '#615248'
INK = '#fff3d8'
MUTED = '#d0beaa'
ORANGE = '#ff9d47'
TEAL = '#e5b85c'
CHANNELS = (TEAL, '#edac64', '#9bbbe9', '#dc9ab7')
MONO = ('Consolas', 10)
TARGETS = {
    'Original Harmony tracker':'harmony',
    'Harmony Encore ARM player':'encore-arm',
}
RATE_LABELS = tuple(f'{factor:g}× · {sample_rate()*factor:,.2f} Hz' for factor in (.5,1,2))


def set_style(app):
    style = ttk.Style(app)
    style.theme_use('clam')
    style.configure('.', background=BG, foreground=INK, font=('Segoe UI', 10),
                    bordercolor=EDGE, lightcolor=BG, darkcolor=BG, focuscolor=ORANGE)
    style.configure('TLabelframe', background=BG, bordercolor=EDGE)
    style.configure('TLabelframe.Label', foreground=TEAL, font=('Consolas', 10, 'bold'))
    style.configure('TFrame', background=BG)
    style.configure('TLabel', background=BG)
    style.configure('TButton', background='#433a32', foreground=INK, padding=(12, 6), borderwidth=1)
    style.map('TButton', background=[('active', '#554638'), ('pressed', '#68503b')],
              foreground=[('disabled', '#87939b')])
    style.configure('Accent.TButton', background=ORANGE, foreground='#191b1d',
                    font=('Segoe UI Semibold', 11), padding=(13, 9), borderwidth=0)
    style.map('Accent.TButton', background=[('disabled', '#64503d'), ('active', '#ffbf78')],
              foreground=[('disabled', '#d3c4b5'), ('!disabled', '#191b1d')])
    style.configure('Studio.TNotebook', background=BG, borderwidth=0, bordercolor=BG, tabmargins=0)
    style.configure('Studio.TNotebook.Tab', background=BG, foreground=MUTED, padding=(17, 8),
                    font=('Consolas', 10, 'bold'), borderwidth=0, lightcolor=BG, darkcolor=BG, bordercolor=BG)
    style.map('Studio.TNotebook.Tab', background=[('selected', PANEL), ('active', '#433a32')],
              foreground=[('selected', ORANGE), ('active', INK)])
    style.configure('TRadiobutton', background=PANEL, foreground=INK)
    style.map('TRadiobutton', background=[('active', PANEL)])
    style.configure('TCheckbutton', background=BG, foreground=INK)
    style.map('TCheckbutton', background=[('active', BG)])
    style.configure('Panel.TCheckbutton', background=PANEL)
    style.map('Panel.TCheckbutton', background=[('active', PANEL)])
    style.configure('TMenubutton', background='#433a32', foreground=INK, arrowcolor=INK, padding=(12, 6))
    for cls in ('TEntry', 'TCombobox', 'TSpinbox'):
        style.configure(cls, fieldbackground=SCREEN, foreground=INK, arrowcolor=INK,
                        selectbackground='#78552c', selectforeground=INK, padding=5)
        style.map(cls, fieldbackground=[('readonly', SCREEN), ('disabled', PANEL)],
                  foreground=[('disabled', '#84929b')])
    style.configure('TScale', troughcolor=SCREEN, background=TEAL)
    style.configure('Horizontal.TProgressbar', background=TEAL, troughcolor=SCREEN, thickness=5,
                    borderwidth=0, lightcolor=TEAL, darkcolor=TEAL)
    style.configure('Treeview', background=SCREEN, fieldbackground=SCREEN, foreground=INK,
                    rowheight=28, borderwidth=0)
    style.map('Treeview', background=[('selected', '#75432c')], foreground=[('selected', '#ffffff')])
    style.configure('Treeview.Heading', background='#42382e', foreground=MUTED, relief='flat')
    app.option_add('*TCombobox*Listbox.background', SCREEN)
    app.option_add('*TCombobox*Listbox.foreground', INK)
    app.option_add('*TCombobox*Listbox.selectBackground', '#78552c')


def label(parent, text='', *, var=None, size=10, color=INK, bold=False, bg=None, mono=False, **kwargs):
    font = ('Consolas' if mono else ('Segoe UI Semibold' if bold else 'Segoe UI'), size)
    widget = tk.Label(parent, text=text, textvariable=var, font=font, fg=color,
                    bg=bg or parent.cget('background'), anchor='w', justify='left',
                    borderwidth=0, highlightthickness=0, **kwargs)
    return reserve_lines(widget) if kwargs.get('wraplength') else widget


def panel(parent, **kwargs):
    return tk.Frame(parent, bg=PANEL, highlightbackground=EDGE, highlightthickness=1, **kwargs)


def card_heading(parent, text):
    rail = tk.Frame(parent, bg='#38312a')
    rail.pack(fill='x')
    tk.Frame(rail, bg=ORANGE, width=4).pack(side='left', fill='y')
    label(rail, text.upper(), size=11, mono=True, bold=True).pack(side='left', padx=12, pady=7)


def caption(parent, text):
    widget = label(parent, text, size=9, color=MUTED)
    widget.pack(anchor='w', fill='x', padx=17, pady=(7, 3))
    return widget


def form_choice(parent, var, options, **kwargs):
    box = ttk.Combobox(parent, textvariable=var, values=tuple(options), state='readonly', **kwargs)
    box.pack(fill='x', padx=17, pady=(0, 4))
    return box


def scroll_body(parent, bg=BG):
    """Use the window height available, keeping controls reachable on small displays."""
    canvas = tk.Canvas(parent, bg=bg, highlightthickness=0, borderwidth=0)
    scrollbar = ttk.Scrollbar(parent, orient='vertical', command=canvas.yview)
    canvas.pack(side='left', fill='both', expand=True)
    pane = tk.Frame(canvas, bg=bg)
    window = canvas.create_window(0, 0, window=pane, anchor='nw')
    def size(_event=None):
        height = pane.winfo_reqheight()
        width = max(1, canvas.winfo_width())
        canvas.itemconfigure(window, width=width)
        canvas.configure(scrollregion=(0, 0, width, height))
        if height > canvas.winfo_height()+2:
            if not scrollbar.winfo_manager():
                scrollbar.pack(side='right', fill='y')
        elif scrollbar.winfo_manager():
            scrollbar.pack_forget()
    def wheel(event):
        if scrollbar.winfo_manager():
            canvas.yview_scroll(-int(event.delta / 120), 'units')
            return 'break'
    canvas.configure(yscrollcommand=scrollbar.set, yscrollincrement=24)
    pane.bind('<Configure>', size)
    canvas.bind('<Configure>', size)
    pane._scroll_wheel = wheel
    return pane


def channel_levels(mod, timeline):
    """Integrate source PCM energy over each tracker tick, including offsets, retriggers and loops."""
    times = np.fromiter((t for t, _ in timeline.ticks), float)
    durations = np.diff(times, append=timeline.duration).clip(0)
    energies = [np.r_[0., np.cumsum(sample.pcm.astype(float) ** 2)] for sample in mod.samples]
    levels = np.zeros((len(times), 4))
    tick_ids = np.arange(len(times))
    for ch in range(4):
        voices = [voices[ch] for _, voices in timeline.ticks]
        samples = np.fromiter((v.sample for v in voices), int)
        triggers = np.fromiter((v.trigger for v in voices), int)
        resets = np.r_[True, (np.diff(triggers) != 0) | (np.diff(samples) != 0)]
        last_reset = np.maximum.accumulate(np.where(resets, tick_ids, 0))
        steps = np.fromiter((v.frequency for v in voices), float) * durations
        elapsed = np.r_[0., np.cumsum(steps)[:-1]]
        starts = elapsed - elapsed[last_reset] + np.fromiter((v.offset for v in voices), int)[last_reset]
        volume = np.fromiter((v.volume for v in voices), int) / 64.
        for sid in np.unique(samples[samples > 0]):
            selected = (samples == sid) & (steps > 0)
            sample, energy = mod.samples[sid-1], energies[sid-1]
            lo = np.maximum(0, starts[selected].astype(int))
            hi = np.maximum(lo + 1, (starts[selected] + steps[selected]).astype(int))
            def integrated(position):
                if sample.loop_start >= sample.loop_end:
                    return energy[np.minimum(position, len(energy)-1)]
                cycle = sample.loop_end - sample.loop_start
                extra = np.maximum(0, position - sample.loop_end)
                turns, offset = np.divmod(extra, cycle)
                return (energy[np.minimum(position, sample.loop_end)] +
                        turns * (energy[sample.loop_end] - energy[sample.loop_start]) +
                        energy[sample.loop_start + offset] - energy[sample.loop_start])
            rms = np.sqrt(np.maximum(0, integrated(hi)-integrated(lo)) / (hi-lo))
            levels[selected,ch] = rms * volume[selected]
    return times, levels


class Studio:
    def __init__(self, app, displays, activity):
        self.app = app
        self.displays = displays
        self.activity = activity
        self.monitor_timer = None
        self.physical_dual=tk.BooleanVar(master=app,value=True)
        self.physical_dither=tk.BooleanVar(master=app,value=False)
        self._buttons = []
        self._titlebar()
        self.book = ttk.Notebook(app, style='Studio.TNotebook', takefocus=True)
        self.book.pack(fill='both', expand=True, padx=18, pady=(0, 0))
        pages = []
        for name in ('Encode', 'Instruments', 'Cartridge display', 'Advanced', 'Build report'):
            page = ttk.Frame(self.book)
            self.book.add(page, text=name)
            pages.append(page)
        self._encoder(pages[0])
        self._instruments(pages[1])
        self._display(pages[2])
        self._advanced(pages[3])
        self._report(pages[4])
        self._footer()
        self.book.bind('<<NotebookTabChanged>>', self.change_tab)
        app.bind('<MouseWheel>', self._wheel, add='+')
        app.bind('<Control-o>', lambda _: app.open_mod())
        app.bind('<Control-s>', lambda _: app.save_project())
        app.bind('<Control-Return>', lambda _: self.convert.invoke())
        app.bind('<Control-Shift-Return>', lambda _: self.export.invoke())
        self.update()

    def change_tab(self,event):
        a=self.app
        if self.book.index('current')==1 and a.mod and not a.samples.selection():
            first=a.samples.get_children()
            if first: a.samples.selection_set(first[0])
        self.update()

    def _wheel(self, event):
        widget = event.widget
        if isinstance(widget, (tk.Text, ttk.Treeview, ttk.Combobox, ttk.Spinbox)):
            return
        while widget is not None:
            if hasattr(widget, '_scroll_wheel'):
                return widget._scroll_wheel(event)
            widget = getattr(widget, 'master', None)

    def _titlebar(self):
        a = self.app
        bar = tk.Frame(a, bg=BG)
        bar.pack(fill='x', padx=22, pady=(8, 5))
        self.logo = tk.PhotoImage(master=a, file=Path(__file__).with_name('assets') / 'cartridge.png')
        badge = tk.Frame(bar, bg=BG)
        badge.pack(side='left')
        tk.Label(badge, image=self.logo, bg=BG).pack(side='left')
        legend = tk.Frame(badge, bg=BG)
        legend.pack(side='left', padx=(6, 12))
        label(legend, 'MOD MAGIC', size=21, bold=True).pack(anchor='w')
        label(legend, 'ATARI 2600  /  MOD COMPILER', size=9, mono=True, color=TEAL).pack(anchor='w')
        fascia = tk.Canvas(a, height=12, highlightthickness=0, bg='#754127')
        fascia.pack(before=bar, fill='x')
        def draw_fascia(event):
            fascia.delete('all')
            for y, shade in ((1, '#bc8657'), (4, '#965b35'), (8, '#603721'), (11, '#39271d')):
                fascia.create_line(0, y, event.width, y, fill=shade)
            for x in range(22, event.width, 84):
                fascia.create_line(x, 5, x+24, 5, x+38, 7, x+69, 7, fill='#915831')
        fascia.bind('<Configure>', draw_fascia)
        project = ttk.Menubutton(bar, text='Project')
        menu = tk.Menu(project, tearoff=False, bg=PANEL, fg=INK, activebackground='#5b4635',
                       activeforeground=INK)
        menu.add_command(label='Open MOD…', accelerator='Ctrl+O', command=a.open_mod)
        menu.add_command(label='Load project…', command=a.load_project)
        menu.add_command(label='Visualization Studio…', command=a.open_visualization_studio)
        menu.add_command(label='Save project…', accelerator='Ctrl+S', command=a.save_project)
        menu.add_separator()
        self.project_menu=menu
        menu.add_command(label='Export 2× from saved 1× master…',
                         command=lambda: a.build_harmony_2x(choose_master=True,choose_destination=True))
        menu.add_separator()
        menu.add_command(label='Licenses and credits…', command=self._licenses)
        project.configure(menu=menu)
        project.pack(side='right', padx=(8, 0))
        ttk.Button(bar, text='Open MOD', command=a.open_mod).pack(side='right')
        vents = tk.Canvas(bar, bg=BG, height=34, width=1, highlightthickness=0)
        vents.pack(side='left', fill='x', expand=True, padx=20)
        def draw_vents(event):
            vents.delete('all')
            for y in range(3, 33, 6):
                vents.create_line(0, y, event.width, y, fill='#4a4138', width=1)
                vents.create_line(0, y+2, event.width, y+2, fill='#0c0b0a', width=2)
        vents.bind('<Configure>', draw_vents)


    def _licenses(self):
        root = Path(__file__).resolve().parents[1]
        window = tk.Toplevel(self.project_menu)
        window.title('MOD Magic · Licenses and credits')
        tabs = ttk.Notebook(window)
        tabs.pack(fill='both', expand=True)
        for title, filename in (('Credits', 'THIRD_PARTY.md'), ('GNU GPL', 'LICENSE'),
                                ('Stella', 'native/stella_overlap/Copyright.txt')):
            panel = ttk.Frame(tabs)
            tabs.add(panel, text=title)
            body = tk.Text(panel, wrap='word', width=84, height=26, padx=12, pady=10)
            scroll = ttk.Scrollbar(panel, command=body.yview)
            body.configure(yscrollcommand=scroll.set)
            scroll.pack(side='right', fill='y')
            body.pack(fill='both', expand=True)
            body.insert('1.0', (root / filename).read_text(encoding='utf-8'))
            body.configure(state='disabled')

    def _encoder(self, outer):
        a = self.app
        page = scroll_body(outer)
        content = tk.Frame(page, bg=BG)
        content.pack(fill='x', pady=(13, 8))
        content.columnconfigure(0, weight=1)
        left = tk.Frame(content, bg=BG)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 12))
        right = tk.Frame(content, bg=BG, width=307)
        right.grid(row=0, column=1, sticky='new')
        right.columnconfigure(0, minsize=307)
        # The title and cue readout belong to the open song.
        song = panel(left)
        song.pack(fill='x')
        titlebar = tk.Frame(song, bg=PANEL)
        titlebar.pack(fill='x', padx=16, pady=(12, 0))
        self.song_label = label(titlebar, var=a.name, size=19, bold=True)
        self.song_label.pack(side='left', fill='x', expand=True)
        demo = Path(__file__).resolve().parents[1] / 'examples' / 'Mod-Magic-Demo.mod'
        self.demo = ttk.Button(titlebar, text='Try demo', command=lambda: a.open_mod(demo))
        self.demo.pack(side='right')
        metadata=tk.Frame(song,bg=PANEL)
        metadata.pack(fill='x',padx=17,pady=(0,9))
        self.song_meta = label(metadata, var=a.metrics, color=MUTED, size=9)
        self.song_meta.pack(side='left')
        a.clock = label(metadata, '0:00 / 0:00', color=TEAL, mono=True, size=9)
        a.clock.pack(side='right')
        a.timeline_canvas = tk.Canvas(song, bg=SCREEN, height=151, highlightthickness=0)
        a.timeline_canvas.pack(fill='x', padx=16)
        a.timeline_canvas.bind('<Configure>', lambda _: self.timeline())
        a.timeline_canvas.bind('<Button-1>', a.seek_click)
        a.slider = ttk.Scale(song, from_=0, to=1, variable=a.seek, command=lambda _: a.seek_changed())
        a.slider.pack(fill='x', padx=16, pady=(2, 2))
        transport = tk.Frame(song, bg=PANEL)
        transport.pack(fill='x', padx=16, pady=(2, 12))
        self.original_audio=ttk.Button(transport, text='▶  Original · 44.1 kHz', command=a.play_original)
        self._buttons.append((self.original_audio, 'song'))
        self.atari_audio = ttk.Button(transport, text='▶  Atari mix', command=a.play_converted)
        self._buttons.append((self.atari_audio, 'audio'))
        for button, _ in self._buttons:
            button.pack(side='left', padx=(0, 5))
        ttk.Button(transport, text='■ Stop', command=a.stop).pack(side='left')
        self._search_card(left)

        build = panel(right)
        build.grid(row=0, column=0, sticky='ew')
        card_heading(build, 'Build cartridge')
        caption(build, 'Cartridge target')
        self.target_label=tk.StringVar()
        self.target_box=form_choice(build,self.target_label,tuple(TARGETS))
        self.target_box.bind('<<ComboboxSelected>>',lambda _event:a.cartridge_target.set(TARGETS[self.target_label.get()]))
        self.mapper_hint=label(build, '', size=9, color=TEAL, wraplength=265)
        self.mapper_hint.pack(fill='x', padx=17)
        caption(build,'Playback rate')
        self.rate_box=form_choice(build,None,RATE_LABELS)
        self.rate_box.bind('<<ComboboxSelected>>',lambda event:a.select_rate(self.rate_box.current()))
        ttk.Button(build, text='Visualization Studio…', command=a.open_visualization_studio).pack(
            fill='x', padx=16, pady=(3, 4))
        caption(build, 'Optimization')
        self.score_check=ttk.Checkbutton(build,text='Use Sample Score when available',
                                        variable=a.sample_score,style='Panel.TCheckbutton')
        self.workflow_box=form_choice(build,a.workflow_choice,WORKFLOWS)
        self.normalize_check=ttk.Checkbutton(build,text="Normalize MOD",variable=a.normalize_mod,style="Panel.TCheckbutton")
        self.normalize_check.pack(anchor="w",padx=17,pady=(3,0))
        self.seed_check=ttk.Checkbutton(build,text='Use matching saved cartridges',variable=a.use_saved_cartridge,
                                       style='Panel.TCheckbutton')
        self.seed_check.pack(anchor='w',padx=16,pady=(2,0))
        self.grain_check=ttk.Checkbutton(build,text='Compare lossy grain scores',variable=a.compare_grain_scores,
                                       style='Panel.TCheckbutton')
        caption(build, 'Search effort')
        self.effort_box=form_choice(build, a.trace_depth, [d.name for d in DEPTHS])
        self.effort_note = label(build, '', color=MUTED, size=9, wraplength=267)
        self.effort_note.pack(fill='x', padx=17, pady=(0, 9))
        actions = tk.Frame(build, bg=PANEL)
        actions.pack(fill='x', padx=16, pady=(0, 5))
        actions.columnconfigure((0, 1), weight=1, uniform='actions')
        self.convert = ttk.Button(actions, text='Convert', command=a.convert_selected, style='Accent.TButton')
        self.convert.grid(row=0, column=0, sticky='ew', padx=(0, 3))
        self.export = ttk.Button(actions, text='Export .BIN', command=a.export_selected)
        self.export.grid(row=0, column=1, sticky='nsew', padx=(3, 0))
        self.emulator = ttk.Button(build, text='Preview in Stella', command=a.preview_stella)
        self.emulator.pack(fill='x', padx=16, pady=(0, 13))
        self._buttons.extend(((self.convert, 'song'), (self.export, 'song'), (self.emulator, 'preview')))
        data = panel(right)
        data.grid(row=2, column=0, sticky='ew', pady=(12, 0))
        card_heading(data, 'ROM usage')
        self.bytes = label(data, '—', size=16, bold=True, mono=True)
        self.bytes.pack(fill='x', padx=17)
        a.progress = ttk.Progressbar(data, maximum=32768)
        a.progress.pack(fill='x', padx=17, pady=(5, 6))
        self.capacity_note = label(data, 'Open a module to estimate its size.', size=9, color=MUTED, wraplength=265)
        self.capacity_note.pack(fill='x', padx=17, pady=(0, 12))

        measure = panel(right)
        measure.grid(row=3, column=0, sticky='ew', pady=(12, 0))
        card_heading(measure, 'Playback quality')
        self.measures = {}
        for i, (title, field) in enumerate((('Full-band SNR', 'song_total_snr_db'), ('Zimtohrli (DTW)', 'song_zimtohrli_dtw_distance'),
                                            ('Instrument loss', 'song_presence_distance'))):
            row = tk.Frame(measure, bg=PANEL)
            row.pack(fill='x', padx=17, pady=(0, 9 if i == 2 else 3))
            label(row, title, color=MUTED, size=9).pack(side='left')
            number = label(row, '—', color=TEAL, mono=True, size=10)
            number.pack(side='right')
            self.measures[field] = number

    def _search_card(self, left):
        a = self.app
        card = panel(left)
        card.pack(fill='x', pady=(12, 0))
        bar = tk.Frame(card, bg=PANEL)
        bar.pack(fill='x', padx=16, pady=(9, 2))
        label(bar, 'Quality search', size=14, bold=True).pack(side='left')
        ttk.Button(bar, text='Search map ↗', command=a.show_search_map).pack(side='right')
        self.monitor = tk.Canvas(card, height=147, bg=PANEL, highlightthickness=0)
        self.monitor.pack(fill='x', padx=12, pady=(0, 7))
        self.monitor.bind('<Configure>', lambda _: self.request_monitor())
        self.monitor.bind('<Map>', lambda _: self.request_monitor())
        a.work_activity = self.activity(card, 'Operation')
        a.work_activity.pack(fill='x', padx=16, pady=(0, 12))

    def _instruments(self, outer):
        a = self.app
        wrap = tk.Frame(outer, bg=BG)
        wrap.pack(fill='both', expand=True, pady=11)
        wrap.columnconfigure(0, weight=1)
        wrap.columnconfigure(1, minsize=298)
        wrap.rowconfigure(0, weight=1)
        left = panel(wrap)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 12))
        card_heading(left, 'Instruments')
        tools = tk.Frame(left, bg=PANEL)
        tools.pack(side='bottom', fill='x', padx=14, pady=(0, 11))
        a.button(tools, 'Original sample', lambda: a.audition_sample(False))
        self.atari_sample=a.button(tools, 'Atari sample', lambda: a.audition_sample(True))
        a.waveform = tk.Canvas(left, height=100, bg=SCREEN, highlightthickness=0)
        a.waveform.pack(side='bottom', fill='x', padx=14, pady=7)
        a.waveform.bind('<Configure>', lambda _: a.refresh_sample())
        a.sample_details = tk.StringVar(value='Select an instrument to inspect its waveform.')
        detail = label(left, var=a.sample_details, size=9, color=MUTED, wraplength=500)
        detail.pack(side='bottom', fill='x', padx=14, pady=(4, 0))
        detail.bind('<Configure>', lambda e: detail.configure(wraplength=max(120, e.width)))
        columns = ('id', 'name', 'source', 'loop', 'bits', 'divide', 'bytes')
        grid = tk.Frame(left, bg=SCREEN)
        grid.pack(fill='both', expand=True, padx=14)
        a.samples = ttk.Treeview(grid, columns=columns, show='headings', selectmode='browse', height=8)
        for col, title, width in zip(columns, ('#', 'Instrument', 'Points', 'Loop', 'Codec', 'Divisor', 'Bytes'),
                                     (34, 128, 65, 44, 66, 48, 58)):
            a.samples.column(col, width=width, minwidth=32, stretch=col == 'name')
            a.samples.heading(col, text=title)
        sb = ttk.Scrollbar(grid, command=a.samples.yview)
        sb.pack(side='right', fill='y')
        horizontal = ttk.Scrollbar(grid, orient='horizontal', command=a.samples.xview)
        def adjust_x(lo, hi):
            horizontal.set(lo,hi)
            if float(lo)>0 or float(hi)<1:
                if not horizontal.winfo_manager(): horizontal.pack(side='bottom',fill='x',before=a.samples)
            else:
                horizontal.pack_forget()
        a.samples.configure(yscrollcommand=sb.set, xscrollcommand=adjust_x)
        a.samples.pack(fill='both', expand=True)
        a.samples.bind('<<TreeviewSelect>>', a.select_sample)
        a.samples.bind('<Double-1>', lambda _: a.open_sample_tuner())
        right = ttk.Frame(wrap, width=298)
        right.grid(row=0, column=1, sticky='nsew')
        a.build_sample_controls(scroll_body(right))

    def _display(self, outer):
        a = self.app
        page = scroll_body(outer)
        frame = tk.Frame(page, bg=BG)
        frame.pack(fill='x', pady=(12, 9))
        for col in range(2):
            frame.columnconfigure(col, weight=1, uniform='display')
        mode = panel(frame)
        mode.grid(row=0, column=0, sticky='new', padx=(0, 6))
        card_heading(mode, 'Cartridge screen')
        caption(mode, 'Visualizer')
        a.display_mode_box = form_choice(mode, a.display_mode, self.displays)
        a.display_mode_box.bind('<<ComboboxSelected>>', a.select_display_mode)
        caption(mode, 'Palette')
        self.palette_box = form_choice(mode, a.theme, THEMES)
        self.palette_box.bind('<<ComboboxSelected>>', lambda _: a.invalidate())
        a.swatches = tk.Canvas(mode, height=27, bg=SCREEN, highlightthickness=0)
        a.swatches.pack(fill='x', padx=17, pady=8)
        a.swatches.bind('<Configure>', lambda _: a.draw_swatches())
        self.palette_cycle=ttk.Checkbutton(mode, text='Cycle palette colors', variable=a.cycle, command=a.invalidate, style='Panel.TCheckbutton')
        self.palette_cycle.pack(anchor='w', padx=16)
        caption(mode, 'Brightness')
        self.brightness_box=ttk.Spinbox(mode, from_=-3, to=3, textvariable=a.brightness, width=6)
        self.brightness_box.pack(anchor='w', padx=17, pady=(0, 10))
        card = panel(frame)
        card.grid(row=0, column=1, sticky='new', padx=(6, 0))
        card_heading(card, 'Scope controls')
        a.channel_scopes_check = ttk.Checkbutton(card, text='Show four channel scopes', variable=a.channel_scopes, style='Panel.TCheckbutton')
        a.master_scope_check = ttk.Checkbutton(card, text='Show mixed audio scope', variable=a.master_scope, style='Panel.TCheckbutton')
        a.rom_spectrum_check = ttk.Checkbutton(card, text='Include ROM spectrum analyzer', variable=a.rom_spectrum, style='Panel.TCheckbutton')
        for widget in (a.channel_scopes_check, a.master_scope_check, a.rom_spectrum_check):
            widget.pack(anchor='w', padx=16, pady=2)
        caption(card, 'Scope gain')
        self.gain_box=form_choice(card, a.scope_gain, (1, 2, 4, 8))
        caption(card, 'Scope window (ms, 0 for legacy)')
        a.scope_window_box = form_choice(card, a.scope_window_ms, (0, *range(5, 26)))
        caption(card, 'Screen refresh (Hz)')
        a.visual_fps_box = form_choice(card, a.visual_fps, (15, 30, 60))
        a.scope_preview_button = ttk.Button(card, text='Preview scope / adjust window', command=a.open_scope_preview)
        a.scope_preview_button.pack(anchor='w', padx=17, pady=(5, 12))
        presets = tk.Frame(mode, bg=PANEL)
        presets.pack(fill='x', padx=16, pady=(3, 10))
        self.presets=[a.button(presets, '96-point scope + title', a.apply_scope96),
                      a.button(presets, 'Single scope + colors', a.apply_single_scope)]
        self.display_cards = (mode, card)
        self.encore_display = panel(frame)
        card_heading(self.encore_display, 'Encore playfield')
        ttk.Button(self.encore_display, text='Design in Visualization Studio…',
                   command=a.open_visualization_studio).pack(anchor='w', padx=16, pady=10)
        a.spectrum = tk.Canvas(page, height=92, bg=SCREEN, highlightthickness=0)
        a.spectrum.pack(fill='x', pady=4)
        label(page, var=a.output_description, color=MUTED, size=9, wraplength=850).pack(fill='x', pady=5)

    def _advanced(self, outer):
        a = self.app
        page = scroll_body(outer)
        frame = tk.Frame(page, bg=BG)
        frame.pack(fill='x', pady=12)
        for col in range(2):
            frame.columnconfigure(col, weight=1, uniform='advanced')
        mix = panel(frame)
        mix.grid(row=0, column=0, sticky='new', padx=(0, 6))
        card_heading(mix, 'Audio and selection')
        for title, variable in (('Excerpt start (seconds)', a.start), ('Excerpt end (0 for entire song)', a.end),
                                ('Master gain (0.1–4)', a.gain)):
            caption(mix, title)
            ttk.Entry(mix, textvariable=variable, width=16).pack(anchor='w', padx=17)
        self.reference_check=ttk.Checkbutton(mix,text='OpenMPT reference · 192 kHz render',
                            variable=a.reference_mode,onvalue='openmpt48',offvalue='native8',
                            style='Panel.TCheckbutton')
        self.reference_check.pack(anchor='w',padx=16,pady=3)
        a.dual_volume_check = ttk.Checkbutton(mix, text='Dual TIA volume registers (31 levels)', variable=a.dual_volume,style='Panel.TCheckbutton')
        a.dual_volume_check.pack(anchor='w', padx=16)
        for title, var, command in (('Dither TIA output', a.output_dither, None),
                                   ('Anti-alias before downsampling', a.filtered, a.invalidate)):
            button=ttk.Checkbutton(mix, text=title, variable=var, command=command,style='Panel.TCheckbutton')
            button.pack(anchor='w', padx=16, pady=3)
            if var is a.output_dither:
                self.dither=button
            else:
                self.filter_check=button
        caption(mix, 'Stella executable')
        ttk.Entry(mix, textvariable=a.stella).pack(fill='x', padx=17, pady=(0, 13))
        enc = panel(frame)
        enc.grid(row=0, column=1, sticky='new', padx=(6, 0))
        card_heading(enc, 'Encoder tools')
        caption(enc, 'Trace pool size (bytes, 0 for automatic)')
        self.trace_pool_box=form_choice(enc, a.trace_pool_limit, (0, *POOL_SIZES))
        for title, var, command in (('Variable Trace sections', a.trace_sections, None),
                                   ('Legacy automatic downsampling', a.fit, a.invalidate),
                                   ('Measure time-warped Z on comparison builds', a.zimtohrli_dtw, None)):
            button=ttk.Checkbutton(enc, text=title, variable=var, command=command,style='Panel.TCheckbutton')
            button.pack(anchor='w', padx=16, pady=2)
            if var is a.fit: self.legacy_fit=button
        trained = tk.Frame(enc, bg=PANEL)
        trained.pack(fill='x', padx=16, pady=4)
        self.import_training=a.button(trained, 'Import trained ROM…', a.choose_trace_source)
        a.button(trained, 'Clear', lambda: a.trace_source.set(''))
        label(enc, var=a.trace_source, size=8, color=MUTED, wraplength=285).pack(fill='x', padx=17)
        caption(enc, 'Original Harmony tools · comparison builds use native PCM8')
        self.legacy = []
        for title, command in (('Optimize to fit 32 KiB', a.optimize_fit), ('Quick build', lambda: a.build_rom(standard_z=False)),
                               ('Compare SNR build', lambda: a.build_rom(full_song=True)),
                               ('Compare Z-only build', lambda: a.build_rom(standard_z=True))):
            btn = ttk.Button(enc, text=title, command=command)
            btn.pack(fill='x', padx=17, pady=2)
            self.legacy.append(btn)
        tk.Frame(enc, bg=PANEL, height=10).pack()
        a.size_activity = self.activity(page, 'Size calculation')
        a.size_activity.pack(fill='x', pady=4)
        a.size_label = label(page, var=a.size_text, size=9, color=MUTED, wraplength=840)
        a.size_label.pack(fill='x', pady=6)

    def _report(self, page):
        a = self.app
        wrap = tk.Frame(page, bg=BG)
        wrap.pack(fill='both', expand=True, pady=(12, 0))
        label(wrap, 'Build report', size=17, bold=True).pack(anchor='w', pady=(0, 8))
        self.build_details=label(wrap,'',size=10,color=TEAL)
        reserve_lines(self.build_details)
        self.build_details.bind('<Configure>',lambda event:self.build_details.configure(wraplength=max(180,event.width-6)))
        sb = ttk.Scrollbar(wrap)
        sb.pack(side='right', fill='y')
        a.report = tk.Text(wrap, bg=SCREEN, fg=INK, insertbackground=INK, selectbackground='#685640',
                           wrap='word', relief='flat', padx=14, pady=10, font=MONO, yscrollcommand=sb.set)
        a.report.pack(fill='both', expand=True)
        sb.configure(command=a.report.yview)
        a.report.insert('1.0', 'Build a cartridge to inspect the encoder measurements.')

    def report_storage(self, report):
        rows=[]
        timing = report.get('timing_preflight', {})
        comparison = report.get('placement', {}).get('stella_sd_estimate')
        if comparison is not None:
            rows.append(f"Stella SD model: {comparison['missed_pairs']:,} predicted missed pairs, "
                        f"{comparison['minimum_buffer_samples']:,} samples minimum reserve")
        if timing.get('method') == 'standalone-v1':
            rows.append(timing['status'])
            stress = timing.get('buffer', {}).get('slow_card', {})
            when = stress.get('minimum_at_seconds')
            if when is not None:
                rows.append(f"Slow SD model: {stress['minimum_buffer_samples']} samples left at {when:.3f} s")
        rate_fit=report.get('rate_optimization')
        if rate_fit:
            reserve=report['placement']['slow_card']['minimum_buffer_samples']
            count=len(rate_fit['candidates'])
            rows.append(f'31.4 kHz Encore · {count} timed instrument bank{"s" if count!=1 else ""} · '
                        f'{reserve:,} samples minimum reserve in the slower SD model')
            if rate_fit.get('packet_budget') is not None:
                rows.append(f'Repacked instrument budget {rate_fit["packet_budget"]:,} bytes · '
                            f'{report["sample_layout"]} sample storage')
        target=report.get('openmpt48_search')
        if target:
            full=sum('whole_z' in row for row in target['candidates'])
            rows.append(f'48 kHz OpenMPT source · {full} complete cartridge recordings compared · '
                        f"{len(target['guard_windows_48k'])} tone and attack windows")
            interpolation = target.get('interpolation')
            if interpolation and interpolation.get('trials'):
                selection = interpolation.get('selected_factors', {})
                factors = ', '.join(f'#{sid} {factor}×' for sid, factor in
                                    sorted(selection.items(), key=lambda item:int(item[0])))
                native_z = interpolation.get('native_z')
                native = f' · native PCM8 Z {native_z:.6f}' if native_z is not None else ''
                rows.append(f'Sample interpolation · {factors or "no expanded instruments selected"}{native}')
                proof = report.get('timing_preflight') or {}
                if (proof.get('passed') and 'expected_samples' in proof and 'audio_underruns' in proof
                        and interpolation.get('physical_timing')):
                    rows.append(f"Stella verified {proof['expected_samples']:,} output samples · "
                                f"{proof['audio_underruns']} underruns")
            scoring=target.get('full_song_scoring',{})
            methods=[]
            if 'search_elapsed_seconds' in target:
                methods.append(f"Search {target['search_elapsed_seconds']:.1f} s")
            if count:=scoring.get('cuda_certified'):
                methods.append(f"{count} GPU-certified on {scoring.get('gpu') or 'CUDA'}")
            if count:=scoring.get('unrestricted_cpu'):
                methods.append(f'{count} scored on CPU')
            if count:=scoring.get('cache_hits'):
                methods.append(f'{count} reused exact scores')
            if methods:
                rows.append(' · '.join(methods))
        floor=report.get('original_quality_floor',{})
        if floor.get('selected') and floor.get('exported'):
            candidates=floor.get('candidates',[])
            seed=next((c for c in candidates if c['rom_sha256']==floor['selected']),{})
            source=('verified master' if seed.get('verified_master') else seed.get('source','previous cartridge'))
            outcome=('Retained' if floor['selected']==floor['exported'] else 'Improved on')
            rows.append(f'{outcome} the {source} at the selected playback settings.')
            last=next((c for c in candidates if c['source']=='last export'),None)
            comparison=next((c for c in floor.get('comparisons',[]) if last and c['trial_rom']==last['rom_sha256']),None)
            if comparison and report.get('song_zimtohrli_dtw_distance') is not None:
                rows.append(f"Last export Z {comparison['trial'][-1]:.6f}   ·   Selected cartridge Z {report['song_zimtohrli_dtw_distance']:.6f}")
        if rows:
            self.build_details.configure(text='\n'.join(rows))
            if not self.build_details.winfo_manager():
                self.build_details.pack(before=self.app.report,side='top',fill='x',pady=(0,9))
        else:
            self.build_details.pack_forget()

    def _footer(self):
        a = self.app
        footer = tk.Frame(a, bg=BG)
        footer.pack(before=self.book,side='bottom', fill='x', padx=20, pady=(4, 8))
        status = label(footer, var=a.status, size=9, color=MUTED)
        reserve_lines(status)
        status.pack(side='left', fill='x', expand=True)
        status.bind('<Configure>', lambda e: status.configure(wraplength=max(120, e.width-8)))
        self.footer_stop = ttk.Button(footer, text='Stop operation', command=a.stop)
        self.footer_stop.pack(side='right')

    def update(self):
        a = self.app
        openmpt=a.active_reference_mode()=='openmpt48'
        self.original_audio.configure(text='▶  OpenMPT · 48 kHz' if openmpt else '▶  Original · 44.1 kHz')
        target=a.cartridge_target.get()
        self.project_menu.entryconfigure('Export 2× from saved 1× master…',
                                        state='normal' if a.mod and target=='harmony' and a.use_saved_cartridge.get() and not a.busy else 'disabled')
        self.reference_check.configure(text='OpenMPT reference · supplied 48 kHz WAV' if a.reference_wav.get()
                                       else 'OpenMPT reference · 192 kHz render')
        self.reference_check.state(['disabled'] if a.busy else ['!disabled'])
        encore = target == 'encore-arm'
        self.target_label.set(next(name for name, code in TARGETS.items() if code == target))
        fixed_scope = encore or a.selected_rate() == '2x'
        self.target_box.configure(state='disabled' if a.busy else 'readonly')
        eligible=encore and a.selected_rate()=='2x'
        if eligible and not self.score_check.winfo_manager():
            self.score_check.pack(before=self.workflow_box,anchor='w',padx=16)
        elif not eligible:
            self.score_check.pack_forget()
        self.score_check.state(['disabled'] if a.busy else ['!disabled'])
        prefer_score=eligible and a.sample_score.get()
        try:
            reason=a.sample_score_reason() if prefer_score else ''
        except (tk.TclError,ValueError):
            reason='check the current settings'
        score_active=prefer_score and not reason
        self.workflow_box.configure(state='disabled' if a.busy or score_active else 'readonly')
        self.effort_box.configure(state='disabled' if a.busy else 'readonly')
        self.normalize_check.state(['disabled'] if a.busy else ['!disabled'])
        self.seed_check.state(['disabled'] if a.busy or score_active else ['!disabled'])
        self.import_training.state(['!disabled'] if a.use_saved_cartridge.get() and a.mod and not a.busy else ['disabled'])
        self.export.configure(text='Export .CU' if encore else 'Export .BIN')
        if getattr(self, '_target_state', None) != (target, fixed_scope):
            self._target_state = (target, fixed_scope)
            for card in self.display_cards:
                card.grid_remove() if encore else card.grid()
            if encore:
                self.encore_display.grid(row=0, column=0, columnspan=2, sticky='ew')
            else:
                self.encore_display.grid_remove()
            a.display_mode_box.configure(textvariable='' if fixed_scope else a.display_mode)
            if fixed_scope:
                a.display_mode_box.set('Classic playfield scope' if encore else '96-point scope (flicker)')
            a.dual_volume_check.configure(variable=self.physical_dual if fixed_scope else a.dual_volume)
            self.dither.configure(variable=self.physical_dither if encore else a.output_dither)
            self.filter_check.configure(variable=self.physical_dither if encore else a.filtered)
            self.dither.state(['disabled'] if encore else ['!disabled'])
            self.filter_check.state(['disabled'] if encore else ['!disabled'])
            self.legacy_fit.state(['disabled'] if fixed_scope else ['!disabled'])
            for preset in self.presets:
                preset.state(['disabled'] if fixed_scope else ['!disabled'])
        if fixed_scope:
            for widget in (a.display_mode_box,a.dual_volume_check,a.rom_spectrum_check,a.channel_scopes_check,
                           a.master_scope_check,a.visual_fps_box,a.scope_window_box,a.scope_preview_button):
                widget.state(['disabled'])
        rate_label = RATE_LABELS[('0.5x','1x','2x').index(a.selected_rate())]
        if self.rate_box.get() != rate_label:
            self.rate_box.set(rate_label)
        self.rate_box.configure(state='disabled' if a.busy else 'readonly')
        self.mapper_hint.configure(text='512 KiB sample bank + 32 KiB .CU player' if encore else '32 KiB tracker cartridge')
        if encore and not self.grain_check.winfo_manager():
            self.grain_check.pack(after=self.seed_check,anchor='w',padx=16)
        elif not encore:
            self.grain_check.pack_forget()
        self.grain_check.state(['disabled'] if a.busy else ['!disabled'])
        for widget in (a.tuner_button, a.codec_toggle, a.optimize_button, self.atari_sample):
            widget.state(['disabled'] if not a.mod or a.busy else ['!disabled'])
        if a.mod:
            self.demo.pack_forget()
        elif not self.demo.winfo_manager():
            self.demo.pack(side='right')
        for index,btn in enumerate(self.legacy):
            btn.state(['disabled'] if fixed_scope or a.busy or not a.mod or (openmpt and index>0) else ['!disabled'])
        availability = {
            'song': a.mod is not None,
            'audio': bool(a.player_report.get('preview_audio')) if a.player_preview_path else a.output_pcm is not None,
            'preview': True,
        }
        for btn, kind in self._buttons:
            btn.state(['!disabled'] if availability[kind] and not a.busy else ['disabled'])
        if a.busy or a.playing or a.size_running or getattr(a,'sample_preview_running', lambda: False)():
            if not self.footer_stop.winfo_manager():
                self.footer_stop.pack(side='right')
        else:
            self.footer_stop.pack_forget()
        for key, item in self.measures.items():
            value = (a.player_report.get(key) if a.player_preview_path else a.result.report.get(key) if a.result else None)
            text = ('—' if value is None else f'{value:.2f} dB' if key.endswith('_db') else f'{value:.6f}')
            item.configure(text=text)
        depth = next((i for i, d in enumerate(DEPTHS) if d.name == a.trace_depth.get()), 0)
        seconds = (60, 120, 240, 480)[depth]
        text = ('Widest sample and playback search.' if depth == 3 else
                ('Short search for a first listen.' if depth == 0 else 'More sample and playback alternatives.'))
        if encore:
            text='Mix four tracker voices on the cartridge ARM. Copy both exported files to the SD card.'
        elif openmpt and depth==3:
            text='Full-song OpenMPT comparison for every single-instrument refit that passes the cue checks.'
        elif openmpt:
            text = (f'Compare the starting cartridge and up to {2+depth} '
                    'instrument refits that pass the cue checks.')
        else:
            text += f' Up to {seconds//60} min of optional search after the first fit.'
        if a.encode_workflow().fit_samples:
            text='Search codecs and rates for each used instrument, then compare and refine the fitted bank during conversion.'
        if score_active:
            text=('Original Sample Score fit using half-rate reductions.',
                  'Compare decoded instrument rates and check the best bank against the original fit.',
                  'Try finer instrument rates and score several complete mixes against OpenMPT.',
                  'Search the widest rate grid and refine the bank with full-song comparisons.')[depth]
        elif prefer_score:
            text=f'Standard tracker active because {reason}.'
        self.effort_note.configure(text=text)
        self.request_monitor()

    def size(self, used=None, *, measured=False, pending='', capacity=None, label=None):
        a = self.app
        cap = capacity or (a.result.report.get('rom_bytes',a.target_bytes()) if measured and a.result else a.target_bytes())
        self.bytes.configure(text=f'{used / 1024:,.2f} / {cap // 1024} KiB' if used is not None else f'— / {cap // 1024} KiB')
        a.progress.configure(maximum=cap, value=min(used, cap) if used is not None else 0)
        note = pending
        if used is not None:
            delta = cap - used
            note = (label or ('Packed ROM' if measured else 'Settings estimate')) + '  ·  '
            note += f'{delta:,} bytes free' if delta >= 0 else f'{-delta:,} bytes over budget. Convert to search for a fit.'
        self.capacity_note.configure(text=note, fg=MUTED if used is None or used <= cap else ORANGE)

    def request_monitor(self):
        if self.monitor_timer is None and not self.app.closing:
            self.monitor_timer = self.app.after(100, self.draw_monitor)

    def draw_monitor(self):
        self.monitor_timer = None
        a, c = self.app, self.monitor
        if not c.winfo_exists() or not c.winfo_ismapped():
            return
        c.delete('all')
        model = a.pareto_view
        latest = getattr(model, 'latest_scope', None)
        key = latest if a.pareto_running or latest in ('openmpt:output','openmpt:mapper') else None
        key = key or 'song'
        scope = model.scopes.get(key) if model else None
        fields = scope_fields(key,scope)
        w = c.winfo_width()
        cx, cy, radius = min(112, w*.22), 70, 50
        def outline(radii, color, width=1):
            points = radar_outline(cx, cy, radius, radii)
            c.create_line(*points, fill=color, width=width)
        for scale in (.33, .66, 1):
            outline([scale]*5, '#534637')
        for i, (dx, dy) in enumerate(RADAR_DIRECTIONS):
            c.create_line(cx, cy, cx+dx*radius, cy+dy*radius, fill='#4c3d31')
            c.create_text(cx+dx*(radius+19), cy+dy*(radius+10), text=fields[i][0], fill=MUTED, font=('Consolas', 8))
        incumbent = None
        if scope is not None and scope.points:
            incumbent = scope.points.get(scope.chosen) or scope.points.get(scope.incumbent)
            last = list(islice(reversed(scope.order), 20))
            def draw_point(point, color, thickness):
                outline(scope.residual_radii(point["values"]), color, thickness)
            for ident in reversed(last):
                draw_point(scope.points[ident], '#78634d', 1)
            if incumbent:
                draw_point(incumbent, ORANGE, 2)
        c.create_oval(cx-2, cy-2, cx+2, cy+2, fill=TEAL, outline='')
        x = max(170, min(218, w*.42))
        detail_x = w - 200 if w >= 635 else w
        text_width = max(75,detail_x-x-8)
        current_search = a.pareto_running or a.result is not None or a.player_preview_path is not None
        state = ('Whole-song search' if current_search else 'Previous whole-song search') if key == 'song' else _scope_title(key)
        c.create_text(x, 21, anchor='nw', text=state if scope else 'Five-factor comparison', fill=INK,
                      font=('Segoe UI Semibold', 12), width=text_width)
        if scope:
            count = len(scope.points)
            words = f'{count:,} measured · {len(scope.frontier):,} on frontier'
            if scope.points.get(scope.latest,{}).get('guard_vetoes'):
                words += '\nLatest trial failed a cue guard'
            if incumbent and key == 'song':
                words += f"\nSelected DTW Z  {incumbent['values'][4]:.6f}"
        else:
            words = 'Measurements appear while encoding.\nThe center represents zero error.'
        c.create_text(x, 49, anchor='nw', text=words, fill=MUTED, font=('Segoe UI', 9), width=text_width)
        if w>=635:
            for i,(axis,_,unit) in enumerate(fields):
                y=22+i*22
                c.create_text(detail_x,y,anchor='w',text=axis,fill=MUTED,font=('Consolas',9))
                value=incumbent['values'][i] if incumbent else None
                number='—'
                if value is not None and i not in incumbent.get('missing_axes',()):
                    number=(f'{value:.6f}' if i==4 else f'{value:.4f}' if unit=='FS' else f'{value:.2f}') + (' '+unit if unit else '')
                c.create_text(w-12,y,anchor='e',text=number,fill=CHANNELS[i%4],font=('Consolas',9))
        if scope:
            c.create_line(x, 97, x+16, 97, fill=ORANGE, width=2)
            c.create_text(x+22, 97, anchor='w', text='Selected', fill=MUTED, font=('Segoe UI', 8))
            c.create_line(x+84, 97, x+100, 97, fill='#a28b71')
            c.create_text(x+106, 97, anchor='w', text='Trials', fill=MUTED, font=('Segoe UI', 8))

    def timeline(self):
        a, c = self.app, self.app.timeline_canvas
        c.delete('all')
        width, height = max(120, c.winfo_width()), max(140, c.winfo_height())
        left, right = 49, width-12
        top, bottom = 19, height-6
        total = a.timeline.duration if a.timeline else 0
        for i in range(5):
            x = left + (right-left)*i/4
            c.create_line(x, top, x, bottom, fill='#41382f', dash=(2, 4))
            if total:
                t = int(total*i/4)
                c.create_text(x, 9, text=f'{t//60}:{t%60:02}', fill=MUTED, anchor='e' if i == 4 else 'w',
                              font=('Consolas', 8))
        for ch, color in enumerate(CHANNELS):
            center = top+(bottom-top)*(ch+.5)/4
            c.create_rectangle(9, center-4, 12, center+4, fill=color, outline='')
            c.create_text(17, center, text=f'{ch+1:02}', anchor='w', fill=color, font=('Consolas', 9))
            c.create_line(left, center, right, center, fill='#43392f')
        if not a.timeline or not a.timeline.ticks:
            c.create_rectangle(left+9, (top+bottom)/2-17, right-9, (top+bottom)/2+17, fill=SCREEN, outline='')
            c.create_text((left+right)/2, (top+bottom)/2, text='Open a MOD to see its four channels', fill=MUTED,
                          font=('Segoe UI', 11))
            return
        if getattr(self, '_level_source', None) is not a.timeline:
            self._tick_levels = channel_levels(a.mod, a.timeline)
            self._level_source = a.timeline
        times, values = self._tick_levels
        count = max(2, (right-left)//2)
        bins = np.clip((times / max(total, .001) * count).astype(int), 0, count-1)
        before = np.clip(np.searchsorted(times, np.arange(count) * total/count, side='right')-1, 0, len(times)-1)
        levels = values[before].copy()
        np.maximum.at(levels, bins, values)
        maximum = max(1, levels.max())
        x = np.linspace(left, right, len(levels))
        for ch, color in enumerate(CHANNELS):
            center = top+(bottom-top)*(ch+.5)/4
            y = levels[:,ch] / maximum * (bottom-top)/9.3
            coords = np.column_stack((x, center-y)).ravel().tolist()
            if len(coords) >= 4:
                lower = np.column_stack((x[::-1], center+y[::-1])).ravel().tolist()
                c.create_polygon(coords+lower, fill=('#284f50','#554434','#364a60','#513e51')[ch], outline='')
                c.create_line(coords, fill=color)
        self.cursor()

    def cursor(self):
        a, c = self.app, self.app.timeline_canvas
        c.delete('cursor')
        if a.timeline and a.timeline.duration > 0:
            x = 49+(c.winfo_width()-61)*a.seek.get()/a.timeline.duration
            c.create_line(x, 17, x, c.winfo_height()-6, fill=INK, tags='cursor')

"""Dedicated editor and looping demo preview inside MOD MAGIC."""
from dataclasses import replace
from pathlib import Path
import time
from .status_layout import reserve_lines
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from .themes import THEMES
from .encore_arm.classic import PALETTES
from .encore_arm import classic, gallery
from .visual_recipe import (EFFECTS, FLASH, LEGACY, PLAYFIELD_EFFECTS, PLAYFIELD_LAYOUTS, STAMP_EFFECTS, ZONE_LAYOUTS,
                            ZONE_RENDERERS, Layer, Presets, Recipe, ZoneEffect, available_modes,
                            output_issue, classic_recipe, playfield_slots, zone_defaults, zone_slots)
from .visual_render import Analysis, HEIGHT, RATE, WIDTH, demo_channels
from .visual_raster import cartridge_picture

from . import low_scenes

LABELS = {**LEGACY, 'encore-scope': '96-point scope with controls', 'encore-effects': 'Sprite effects',
          'continuous-scope': 'Continuous 20-point scope', 'continuous-effects': 'Continuous effects'}
WAVEFORM_MODES = ('encore-scope', 'continuous-scope')
EFFECT_MODES = ('encore-effects', 'continuous-effects')
ZONE_LABELS = {effect: EFFECTS[effect] for effect in (*PLAYFIELD_EFFECTS, *STAMP_EFFECTS)}
ZONE_LABELS['scope'] = 'Master scope'
ZONE_CHOICES = {label: effect for effect, label in ZONE_LABELS.items()}


class VisualizationStudio(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title('Visualization Studio')
        self.geometry('1130x720')
        self.minsize(960, 650)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.timer = None
        self.playing = False
        self.audio_playing = False
        self.seconds = 0.
        self.started = time.monotonic()
        self.demo_report = None
        self.checking = False
        self.audio = demo_channels()
        self.recipe = app.visual_recipe
        try:
            self.presets = Presets()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.presets = None
            messagebox.showerror('Visualization presets', str(exc), parent=self)

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        controls = ttk.Frame(self, padding=12)
        controls.grid(row=0, column=0, sticky='ns')
        display = ttk.Frame(self, padding=(0, 12, 12, 12))
        display.grid(row=0, column=1, sticky='nsew')
        display.columnconfigure(0, weight=1)
        display.rowconfigure(1, weight=1)

        self.mode = tk.StringVar(self)
        self.title_text = tk.StringVar(self)
        self.subtitle = tk.StringVar(self)
        self.atari = tk.BooleanVar(self)
        self.title_enabled = tk.BooleanVar(self,value=True)
        self.cycle = tk.BooleanVar(self)
        self.brightness = tk.StringVar(self)
        self.fps = tk.StringVar(self)
        recipe_options = ttk.LabelFrame(controls, text='Cartridge display', padding=7)
        recipe_options.pack(fill='x')
        self.mode_box = self.choice(recipe_options, 0, 'Display', self.mode, ())
        self.mode_widgets = recipe_options.grid_slaves(row=0)
        self.mode_box.bind('<<ComboboxSelected>>', self.choose_mode)
        self.title_entry = self.entry(recipe_options, 1, 'Title', self.title_text)
        self.subtitle_entry = self.entry(recipe_options, 2, 'Subtitle', self.subtitle)
        self.branding = ttk.Checkbutton(recipe_options, text='ATARI 2600', variable=self.atari,
                                       command=self.show_controls)
        self.branding.grid(row=3, column=0, sticky='w')
        ttk.Checkbutton(recipe_options, text='Cycle palette', variable=self.cycle).grid(row=3, column=1, sticky='w')
        self.theme = tk.StringVar(self)
        self.palette_box = self.choice(recipe_options, 4, 'Palette', self.theme, tuple(THEMES))
        self.title_switch = ttk.Checkbutton(recipe_options,text='Show title',variable=self.title_enabled,
                                            command=self.show_controls)
        self.title_switch.grid(row=5,column=0,sticky='w')
        self.title_widgets = [w for row in (1, 2, 3, 5) for w in recipe_options.grid_slaves(row=row)]

        self.band_panel = ttk.LabelFrame(controls,text='31.4 kHz playfield studio',padding=7)
        self.band_layout=tk.StringVar(self)
        self.top_effect=tk.StringVar(self)
        self.bottom_effect=tk.StringVar(self)
        self.top_height=tk.StringVar(self)
        self.capture_window=tk.StringVar(self)
        self.background_ink=tk.StringVar(self)
        self.rotate_ink=tk.BooleanVar(self)
        layout_box=self.choice(self.band_panel,0,'Layout',self.band_layout,('Full screen','Top and bottom'))
        layout_box.bind('<<ComboboxSelected>>',lambda _: self.show_controls())
        band_choices=tuple(e for e in classic.EFFECTS if e!='Beat bar')
        for row,label,var in ((1,'Main / top effect',self.top_effect),(2,'Bottom effect',self.bottom_effect)):
            self.choice(self.band_panel,row,label,var,band_choices).bind(
                '<<ComboboxSelected>>',lambda _: self.show_controls())
        self.choice(self.band_panel,3,'Top height (of 16)',self.top_height,tuple(range(1,16)))
        self.split_controls=self.band_panel.grid_slaves(row=2)+self.band_panel.grid_slaves(row=3)
        self.capture_box=self.choice(self.band_panel,4,'Live window (ms)',self.capture_window,('Classic',*range(1,21)))
        self.choice(self.band_panel,5,'Background',self.background_ink,tuple(classic.BACKGROUNDS))
        ttk.Checkbutton(self.band_panel,text='Rotate foreground palette',variable=self.rotate_ink).grid(
            row=6,column=0,columnspan=2,sticky='w')

        for w in self.band_panel.grid_slaves():
            w.grid_configure(row=int(w.grid_info()['row'])+1)
        self.scene=tk.StringVar(self,value='Classic bands')
        self.marquee=tk.StringVar(self,value='PULSE')
        self.choice(self.band_panel,0,'Scene',self.scene,('Classic bands','Straight Beat Bar',*(s for s in gallery.SCENES if s!='Checker Grid'))).bind(
            '<<ComboboxSelected>>',self.choose_scene)
        self.marquee_entry=self.entry(self.band_panel,8,'Marquee text',self.marquee)
        self.grid_filled=tk.BooleanVar(self,value=True)
        self.grid_fill_box=ttk.Checkbutton(self.band_panel,text='Fill scopes to center',variable=self.grid_filled)
        self.grid_fill_box.grid(row=9,column=0,columnspan=2,sticky='w')
        self.scene_caption=reserve_lines(ttk.Label(self.band_panel,wraplength=255,justify='left'))
        self.scene_caption.grid(row=10,column=0,columnspan=2,sticky='w',pady=4)

        self.scene_controls={r:tuple(self.band_panel.grid_slaves(row=r)) for r in (1,2,3,4,5,8)}
        ttk.Button(self.band_panel,text='Browse scene gallery...',command=self.browse_scenes).grid(
            row=11,column=0,columnspan=2,sticky='ew')

        self.effects = ttk.LabelFrame(controls, text='Screen elements', padding=7)
        self.effects.pack(fill='x', pady=8)
        self.enabled = {}
        self.positions = {}
        self.channels = [tk.BooleanVar(self, value=True) for _ in range(4)]
        self.filled = tk.BooleanVar(self)
        self.window_ms = tk.StringVar(self)
        self.position_rows = {}
        self.position_boxes = {}
        for effect in ('scope', 'background', 'spectrum', *STAMP_EFFECTS):
            row = ttk.Frame(self.effects)
            self.position_rows[effect] = row
            self.enabled[effect] = tk.BooleanVar(self)
            self.positions[effect] = tk.IntVar(self)
            name = {'scope': 'Channel waveforms', 'background': 'Master waveform'}.get(effect, EFFECTS[effect])
            ttk.Checkbutton(row, text=name, variable=self.enabled[effect]).pack(side='left')
            shift = tk.Scale(row, from_=-24, to=24, orient='horizontal', length=88,
                             variable=self.positions[effect], highlightthickness=0)
            if effect == 'spectrum':
                shift.configure(from_=-24,to=0)
            shift.pack(side='right')
            self.position_boxes[effect] = shift
        self.channel_row = ttk.Frame(self.effects)
        for i, enabled in enumerate(self.channels, 1):
            ttk.Checkbutton(self.channel_row, text=str(i), variable=enabled).pack(side='left')
        self.window_row = ttk.Frame(self.effects)
        ttk.Label(self.window_row, text='Audio window (ms)').pack(side='left')
        self.window_box = ttk.Combobox(self.window_row, textvariable=self.window_ms, width=5, state='readonly')
        self.window_box.pack(side='right')
        self.scope_position = ttk.Frame(self.effects)
        ttk.Label(self.scope_position, text='Vertical offset in sprite rows').pack(side='left')
        self.scope_shift = tk.IntVar(self)
        tk.Scale(self.scope_position, from_=-4, to=4, orient='horizontal', length=88,
                 variable=self.scope_shift, highlightthickness=0).pack(side='right')
        self.fill_button = ttk.Checkbutton(self.effects, text='Filled', variable=self.filled)
        self.zone_panel = ttk.Frame(self.effects, padding=6)
        self.zone_renderer = tk.StringVar(self)
        renderer_box = self.choice(self.zone_panel, 0, 'Renderer', self.zone_renderer,
                                   tuple(ZONE_RENDERERS.values()))
        renderer_box.bind('<<ComboboxSelected>>', lambda _: self.change_renderer())
        self.renderer_widgets=self.zone_panel.grid_slaves(row=0)
        self.renderer_layouts = {}
        self.zone_layout = tk.StringVar(self)
        self.zone_layout_box = self.choice(self.zone_panel, 1, 'Screen layout', self.zone_layout,
                                           tuple(label for label, _ in ZONE_LAYOUTS.values()))
        self.zone_layout_box.bind('<<ComboboxSelected>>', lambda _: self.choose_zone_layout())
        self.zone_map = tk.BooleanVar(self, value=True)
        self.selected_zone = 0
        self.zone_hitboxes = []
        ttk.Checkbutton(self.zone_panel, text='Show zone map', variable=self.zone_map).grid(row=2, column=0, columnspan=2, sticky='w')
        self.zone_controls = []
        for index in range(3):
            row = ttk.Frame(self.zone_panel)
            enabled, filled, effect = tk.BooleanVar(self), tk.BooleanVar(self), tk.StringVar(self)
            check = ttk.Checkbutton(row, variable=enabled, command=self.show_zones)
            check.grid(row=0, column=0, sticky='w')
            picker = ttk.Combobox(row, textvariable=effect, state='readonly', width=20)
            picker.grid(row=0, column=1, sticky='e', padx=(3, 0))
            picker.bind('<<ComboboxSelected>>', lambda _: self.show_zones())
            fill = ttk.Checkbutton(row, text='Filled', variable=filled)
            fill.grid(row=1, column=1, sticky='w')
            self.zone_controls.append((row, check, picker, fill, enabled, effect, filled))

        self.field_view = tk.StringVar(self, value='Alternating fields')
        self.target_text = tk.StringVar(self)
        reserve_lines(ttk.Label(controls, textvariable=self.target_text, wraplength=270)).pack(anchor='w')
        self.field_panel = ttk.Frame(controls)
        self.field_panel.pack(fill='x')
        ttk.Label(self.field_panel, text='Preview display').pack(anchor='w', pady=(12, 2))
        ttk.Combobox(self.field_panel, textvariable=self.field_view, state='readonly',
                     values=('Alternating fields', 'Field A', 'Field B', 'Merged fields')).pack(fill='x')

        preset_bar = ttk.Frame(display)
        preset_bar.grid(row=0, column=0, sticky='ew', pady=(0, 6))
        self.preset_name = tk.StringVar(self)
        self.preset_box = ttk.Combobox(preset_bar, state='readonly', textvariable=self.preset_name, width=18)
        self.preset_box.pack(side='left', padx=(0, 4))
        for text, action in (('Load', self.load_preset), ('Save…', self.save_preset), ('Make default', self.make_default),
                             ('Import…', self.import_preset), ('Export…', self.export_preset)):
            ttk.Button(preset_bar, text=text, command=action).pack(side='left', padx=1)
        self.refresh_presets()

        self.canvas = tk.Canvas(display, bg='#080a10', highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky='nsew')
        self.canvas.bind('<Button-1>', self.select_zone_on_map)
        transport = ttk.Frame(display)
        transport.grid(row=2, column=0, sticky='ew', pady=7)
        ttk.Button(transport, text='Play / pause demo', command=self.toggle).pack(side='left')
        ttk.Button(transport, text='Restart', command=self.restart).pack(side='left', padx=4)
        ttk.Button(transport, text='Check demo ROM', command=self.check_demo).pack(side='left', padx=4)
        ttk.Label(transport, text='Mod-Magic-Demo.mod').pack(side='left', padx=5)
        self.apply_button = ttk.Button(transport, text='Apply to project', command=self.apply)
        self.apply_button.pack(side='right')
        self.status = tk.StringVar(self)
        # Budget, scene detail, measurement and apply hint each have their own line.
        reserve_lines(ttk.Label(display, textvariable=self.status, wraplength=580, justify='left'),
                      count=4).grid(row=3, column=0, sticky='w')
        self.show_recipe(self.recipe)
        self.animate()

    @staticmethod
    def entry(parent, row, label, variable):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=(0, 7))
        widget = ttk.Entry(parent, width=22, textvariable=variable)
        widget.grid(row=row, column=1, sticky='ew', pady=1)
        return widget

    @staticmethod
    def choice(parent, row, label, variable, choices):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=(0, 7))
        widget = ttk.Combobox(parent, state='readonly', values=choices, textvariable=variable, width=22)
        widget.grid(row=row, column=1, sticky='ew', pady=1)
        return widget

    def target(self):
        return self.app.cartridge_target.get(), self.app.selected_rate()

    def update_modes(self):
        target, rate = self.target()
        modes = available_modes(target, rate)
        self.labels = {**LABELS, **({'full': 'Five waveforms'} if rate == '0.5x' else {})}
        self.modes = {label: mode for mode, label in self.labels.items()}
        custom = ('encore-scope', 'encore-effects')
        if rate != '2x':
            custom += ('continuous-scope', 'continuous-effects')
        self.mode_box.configure(values=[self.labels[key] for mode in modes for key in
                                        (custom if mode == 'custom' else (mode,))])
        classic = modes == ('classic',)
        for widget in (*self.mode_widgets, *self.title_widgets):
            widget.grid_remove() if classic else widget.grid()
        self.palette_box.configure(values=PALETTES if classic else tuple(THEMES))
        speed = {'0.5x': '7.85 kHz', '1x': '15.7 kHz', '2x': '31.4 kHz'}[rate]
        self.target_text.set(f'{"Harmony Encore" if target == "encore-arm" else "Original Harmony"} · {speed}')
        self.target_key = target, rate
        return modes

    def show_recipe(self, recipe):
        modes = self.update_modes()
        if 'classic' in modes:
            recipe = classic_recipe(recipe)
        elif recipe.mode == 'classic':
            recipe = Recipe()
        self.recipe = recipe
        mode = recipe.mode
        self.layout_notice = ''
        unsupported_effect = mode == 'custom' and any(layer.effect not in ('scope', *STAMP_EFFECTS)
                                                       for layer in recipe.layers)
        if mode not in modes or unsupported_effect or recipe.continuous and self.target()[1] == '2x':
            self.layout_notice = 'The previous layout is unavailable for this target. Choose an available layout.'
            mode = modes[0]
        elif mode == 'custom':
            waveform = not recipe.layers or recipe.layers[0].effect == 'scope'
            mode = (WAVEFORM_MODES if waveform else EFFECT_MODES)[int(recipe.continuous)]
        self.mode.set(self.labels[mode])
        for variable, value in ((self.title_text, recipe.title), (self.subtitle, recipe.subtitle),
                                (self.atari, recipe.atari), (self.title_enabled,recipe.show_title),(self.cycle, recipe.cycle),
                                (self.brightness, recipe.brightness), (self.fps, recipe.fps)):
            variable.set(value)
        base = recipe.layers[0] if recipe.layers else Layer()
        self.theme.set(recipe.classic_palette if mode == 'classic' else base.theme)
        design=recipe.design
        self.scene.set(design.scene or ('Straight Beat Bar' if design.bands()==[('Beat bar',0,16)] else 'Classic bands'))
        self.marquee.set(design.marquee)
        self.grid_filled.set(design.grid_filled)
        self.band_layout.set('Full screen' if design.top_rows==16 else 'Top and bottom')
        self.top_effect.set(design.top)
        self.bottom_effect.set(design.bottom)
        self.top_height.set(design.top_rows if design.top_rows<16 else 12)
        self.capture_window.set(design.window_ms or (8 if design.scene in gallery.WINDOW_SCENES else 'Classic'))
        self.background_ink.set(design.background)
        self.rotate_ink.set(design.rotate)
        self.window_ms.set(base.window_ms)
        self.filled.set(any(layer.filled for layer in recipe.layers))
        self.scope_shift.set(round(base.y*24/192) if base.effect == 'scope' else 0)
        layers = {layer.effect: layer for layer in recipe.layers}
        defaults = ('scope', 'background', 'spectrum') if recipe.mode != 'dashboard' else ()
        for effect, enabled in self.enabled.items():
            enabled.set(effect in layers or effect in defaults
                        or (effect == 'circle' and not any(key in layers for key in STAMP_EFFECTS)))
            self.positions[effect].set(layers[effect].y if effect in layers else 0)
        for index, enabled in enumerate(self.channels, 1):
            enabled.set(str(index) in layers.get('scope', Layer()).channels)
        self.zone_layout.set(ZONE_LAYOUTS[recipe.zone_layout][0])
        self.zone_renderer.set(ZONE_RENDERERS[recipe.zone_renderer])
        self.renderer_layouts = {recipe.zone_renderer: recipe.zone_layout}
        self.selected_zone = 0
        defaults = (ZoneEffect('grid'),ZoneEffect('scope'),ZoneEffect('spectrum')) if mode=='playfield' else zone_defaults('feature')
        for index, (_, _, _, _, enabled, effect, filled) in enumerate(self.zone_controls):
            zone = recipe.zones[index] if index < len(recipe.zones) else defaults[index]
            enabled.set(zone.enabled)
            effect.set(ZONE_LABELS[zone.effect])
            filled.set(zone.filled)
        self.show_controls()

    def browse_scenes(self):
        from PIL import Image
        window=tk.Toplevel(self)
        window.title('Encore playfield scenes')
        window.transient(self)
        panel=ttk.Frame(window,padding=10)
        panel.pack()
        demo=Analysis(self.audio,1.6)
        photos=[]
        def select(scene):
            self.scene.set(scene)
            self.choose_scene(None)
            window.destroy()
        for i,(name,(theme,_)) in enumerate((n,v) for n,v in gallery.SCENES.items() if n!='Checker Grid'):
            design=classic.Design(scene=name,marquee=self.marquee.get() or 'PULSE')
            rgb,_=gallery.preview(replace(classic_recipe(),design=design,classic_palette=theme),demo)
            thumb=Image.fromarray(rgb).resize((144,108),Image.Resampling.NEAREST)
            photos.append(tk.PhotoImage(master=window,data=b'P6\n144 108\n255\n'+thumb.tobytes(),format='PPM'))
            ttk.Button(panel,text=name,image=photos[-1],compound='top',
                       command=lambda n=name: select(n)).grid(row=i//5,column=i%5,padx=3,pady=4)
        window.thumbnails=photos
        window.bind('<Escape>',lambda _:window.destroy())
        window.focus_set()

    def choose_scene(self, _event):
        if self.scene.get() in gallery.SCENES:
            self.theme.set(gallery.SCENES[self.scene.get()][0])
            self.rotate_ink.set(self.scene.get() in gallery.ROTATING)
            if self.scene.get() in gallery.WINDOW_SCENES and self.capture_window.get()=='Classic':
                self.capture_window.set(8)
        self.show_controls()

    def choose_mode(self, _event):
        mode=self.modes[self.mode.get()]
        if mode in low_scenes.SCENES:
            self.palette_box.configure(values=tuple(THEMES))
            self.theme.set(low_scenes.theme_for(mode))
        self.layout_notice = ''
        self.show_controls()

    def show_controls(self):
        mode = self.modes[self.mode.get()]
        self.band_panel.pack_forget()
        from .original_playfield import SCENES as original_scenes
        if mode in low_scenes.SCENES or mode in original_scenes:
            self.effects.pack_forget()
            self.field_panel.pack_forget()
            self.palette_box.configure(values=tuple(THEMES))
            for widget in self.title_widgets: widget.grid_remove()
            return
        for widget in self.title_widgets:
            widget.grid_remove() if mode=='classic' else widget.grid()
        if mode=='classic':
            self.palette_box.configure(values=PALETTES)
        if mode == 'classic':
            self.effects.pack_forget()
            self.field_panel.pack_forget()
            if self.target()[1]=='2x':
                self.band_panel.pack(before=self.mode_box.master,fill='x',pady=(0,8))
                scene=self.scene.get()
                curated=scene in gallery.SCENES
                straight=scene=='Straight Beat Bar'
                self.grid_fill_box.grid() if scene=='Five Scopes' else self.grid_fill_box.grid_remove()
                for row,widgets in self.scene_controls.items():
                    visible=(row==8 and scene=='Pulse Type') or (row==5 and scene in gallery.WINDOW_SCENES) or (not curated and not straight and row!=8)
                    for w in widgets:
                        w.grid() if visible else w.grid_remove()
                dimensions={'Five Scopes':'40 columns · 1 scanline per step','Pulse Type':'40 x 16',
                            'Spectrum':'10 bands · 20 bars'}.get(scene,'96 rows')
                self.scene_caption.configure(text=(gallery.SCENES[scene][1]+'  •  '+dimensions+' · 15 fps') if curated else '')
                if straight:return
                if curated:
                    self.capture_box.configure(values=tuple(range(1,21)),state='readonly')
                    return
                for widget in self.split_controls:
                    widget.grid() if self.band_layout.get()=='Top and bottom' else widget.grid_remove()
                effects=[self.top_effect.get()]
                if self.band_layout.get()=='Top and bottom':
                    effects.append(self.bottom_effect.get())
                live=any(e not in (*classic.ANALYZERS,'Off') for e in effects)
                if effects==['Beat bar']:
                    live=False  # Full-screen bar meters all samples over three fields.
                self.capture_box.configure(values=('Classic',*range(1,21)),state='readonly' if live else 'disabled')
            return
        self.field_panel.pack(fill='x')
        self.effects.pack(fill='x', pady=8)
        title_state = ['!disabled'] if self.title_enabled.get() else ['disabled']
        self.title_entry.state(title_state)
        self.branding.state(title_state)
        self.subtitle_entry.state(['disabled'] if not self.title_enabled.get() or
                                 self.atari.get() and not self.subtitle.get() else ['!disabled'])
        for widget in self.renderer_widgets:
            widget.grid_remove() if mode=='playfield' else widget.grid()
        for row in (*self.position_rows.values(), self.zone_panel, self.channel_row, self.window_row,
                    self.scope_position, self.fill_button):
            row.pack_forget()
        if mode == 'dashboard':
            self.effects.configure(text='Screen elements · vertical offset in lines')
            for effect in ('scope', 'background', 'spectrum'):
                low, high = {'scope': (-6, 5), 'background': (-24, 24), 'spectrum': (-24, 0)}[effect]
                self.position_boxes[effect].configure(from_=low, to=high, resolution=1)
                self.position_rows[effect].pack(fill='x', padx=6, pady=3)
                if effect == 'scope':
                    self.channel_row.pack(fill='x', padx=6)
        elif mode in EFFECT_MODES:
            self.effects.configure(text='Effects · vertical offset within the band')
            for effect in STAMP_EFFECTS:
                self.position_boxes[effect].configure(from_=-24, to=24, resolution=8)
                self.position_rows[effect].pack(fill='x', padx=6, pady=3)
        elif mode in ('zones','playfield'):
            self.effects.pack_configure(before=self.mode_box.master)
            self.effects.configure(text='Screen layout and zones')
            self.zone_panel.pack(fill='x')
            self.change_renderer()
        else:
            self.effects.configure(text='Waveform')
        if mode not in ('zones','playfield'):
            self.effects.pack_configure(after=self.mode_box.master)
        if mode in (*WAVEFORM_MODES, *EFFECT_MODES, 'zones','playfield') or mode == 'simple' and self.target()[1] == '1x':
            values = tuple(range(5, 26)) if mode == 'simple' else tuple(range(7, 15))
            if self.window_ms.get() not in tuple(map(str, values)):
                self.window_ms.set(12)
            self.window_box.configure(values=values)
            self.window_row.pack(fill='x', padx=6, pady=4)
        if mode in (*WAVEFORM_MODES, *EFFECT_MODES):
            self.fill_button.configure(text='Filled circle' if mode in EFFECT_MODES else 'Fill to center')
            self.fill_button.pack(anchor='w', padx=6, pady=4)
        if mode in WAVEFORM_MODES:
            self.scope_position.pack(fill='x', padx=6, pady=4)

    def selected_layout(self):
        return next(key for key, (label, _) in ZONE_LAYOUTS.items() if label == self.zone_layout.get())

    def selected_renderer(self):
        return next(key for key, label in ZONE_RENDERERS.items() if label == self.zone_renderer.get())

    def choose_zone_layout(self):
        self.renderer_layouts[self.selected_renderer()] = self.selected_layout()
        self.show_zones()

    def change_renderer(self):
        renderer=self.selected_renderer()
        layouts=PLAYFIELD_LAYOUTS if renderer=='playfield' else tuple(key for key in ZONE_LAYOUTS if key!='overview')
        previous=self.selected_layout()
        desired=self.renderer_layouts.get(renderer,previous)
        if desired not in layouts:
            desired = 'triple' if previous=='feature' else 'stacked'
        self.zone_layout_box.configure(values=[ZONE_LAYOUTS[key][0] for key in layouts])
        self.zone_layout.set(ZONE_LAYOUTS[desired][0])
        self.choose_zone_layout()

    def show_zones(self):
        slots = ZONE_LAYOUTS[self.selected_layout()][1]
        full=self.modes[self.mode.get()]=='playfield'
        allowed=PLAYFIELD_EFFECTS if full else ('scope',*STAMP_EFFECTS)
        live = [index for index, (_, _, _, _, enabled, effect, _) in enumerate(self.zone_controls[:len(slots)])
                if enabled.get() and ZONE_CHOICES[effect.get()] == 'scope']
        for index, (row, check, picker, fill, enabled, effect, _) in enumerate(self.zone_controls):
            if index >= len(slots):
                row.grid_remove()
                continue
            row.grid(row=index+3, column=0, columnspan=2, sticky='ew', pady=3)
            row.columnconfigure(1, weight=1)
            check.configure(text=slots[index][0])
            waveform = ZONE_CHOICES[effect.get()] == 'scope'
            another_live = any(other != index for other in live)
            picker.configure(values=[ZONE_LABELS[key] for key in allowed
                                     if full or key != 'scope' or waveform or not another_live])
            check.state(['disabled'] if not full and waveform and another_live and not enabled.get() else ['!disabled'])
            fill.grid() if ZONE_CHOICES[effect.get()] in ('scope','grid','tracks','circle') else fill.grid_remove()

    def error(self, exc):
        messagebox.showerror('Visualization Studio', str(exc), parent=self)

    def refresh_presets(self):
        if self.presets is not None:
            self.preset_box.configure(values=sorted(self.presets.items))

    def load_preset(self):
        if self.presets is not None and self.preset_name.get() in self.presets.items:
            self.show_recipe(self.presets.items[self.preset_name.get()])

    def save_preset(self, default=False):
        if self.presets is None:
            self.error('The preset library could not be opened.')
            return
        name = self.preset_name.get() if default else ''
        if not name:
            name = simpledialog.askstring('Visualization preset', 'Preset name', parent=self)
        if name:
            try:
                self.presets.save(name, self.committed_recipe(), default=default)
                self.refresh_presets()
                self.preset_name.set(name)
            except (OSError, ValueError) as exc:
                self.error(exc)

    def make_default(self):
        self.save_preset(default=True)

    def import_preset(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[('Visualization preset', '*.json')])
        if path:
            try:
                self.show_recipe(Presets.import_recipe(path))
            except (OSError, ValueError, AttributeError) as exc:
                self.error(exc)

    def export_preset(self):
        path = filedialog.asksaveasfilename(parent=self, defaultextension='.json',
                                           filetypes=[('Visualization preset', '*.json')])
        if path:
            try:
                Presets.export(path, self.committed_recipe())
            except (OSError, ValueError) as exc:
                self.error(exc)

    def committed_recipe(self):
        mode = self.modes[self.mode.get()]
        continuous = mode.startswith('continuous-')
        theme = self.theme.get()
        if mode in low_scenes.SCENES:
            return Recipe(mode=mode, layers=(Layer(theme=theme),), title='', atari=False,
                          show_title=False, fps=60)
        if mode == 'classic':
            design=classic.Design()
            if self.target()[1]=='2x':
                if self.scene.get()=='Straight Beat Bar':
                    return replace(classic_recipe(),classic_palette=theme,design=classic.Design('Beat bar',background=self.background_ink.get(),rotate=self.rotate_ink.get()))
                design=classic.Design(self.top_effect.get(),self.bottom_effect.get(),
                    16 if self.band_layout.get()=='Full screen' else int(self.top_height.get()),
                    0 if self.capture_window.get()=='Classic' else int(self.capture_window.get()),
                    self.background_ink.get(),self.rotate_ink.get(),
                    self.scene.get() if self.scene.get() in gallery.SCENES else '',self.marquee.get(),
                    grid_filled=self.grid_filled.get() if self.scene.get()=='Five Scopes' else True)
            return replace(classic_recipe(), classic_palette=theme,design=design)
        zone_layout = self.selected_layout() if mode in ('zones','playfield') else 'feature'
        zone_renderer = self.selected_renderer() if mode in ('zones','playfield') else 'sprites'
        zones = ()
        old = {layer.effect: layer for layer in self.recipe.layers}
        if mode in ('zones','playfield'):
            layers = (Layer(theme=theme, window_ms=int(self.window_ms.get()),
                            points=20 if zone_renderer == 'playfield' else 96),)
            count = len(ZONE_LAYOUTS[zone_layout][1])
            zones = tuple(ZoneEffect(ZONE_CHOICES[effect.get()], enabled.get(), filled.get())
                          for _, _, _, _, enabled, effect, filled in self.zone_controls[:count])
        elif mode == 'dashboard':
            channels = ''.join(str(i) for i, enabled in enumerate(self.channels, 1) if enabled.get())
            layers = tuple(Layer(effect=effect, theme=theme, y=self.positions[effect].get(),
                                 channels=channels if effect == 'scope' else '1234',
                                 layout='Small' if effect == 'scope' else 'Mixed')
                           for effect in ('scope', 'background', 'spectrum') if self.enabled[effect].get())
        elif mode in EFFECT_MODES:
            layers = tuple(replace(old.get(effect, Layer(effect=effect)), theme=theme, layout='Mixed',
                                   channels='1234', window_ms=int(self.window_ms.get()), y=self.positions[effect].get(),
                                   filled=self.filled.get() if effect == 'circle' else False)
                           for effect in STAMP_EFFECTS if self.enabled[effect].get())
            mode = 'custom'
        elif mode in WAVEFORM_MODES:
            layers = (Layer(theme=theme, filled=self.filled.get(), window_ms=int(self.window_ms.get()),
                            y=self.scope_shift.get()*8, points=20 if continuous else 96),)
            mode = 'custom'
        else:
            layers = (Layer(theme=theme, window_ms=int(self.window_ms.get()) if mode == 'simple' else 12),)
        return Recipe(mode=mode, title=self.title_text.get(), subtitle=self.subtitle.get(),
                      atari=self.atari.get(), show_title=self.title_enabled.get(),
                      cycle=self.cycle.get(), brightness=int(self.brightness.get()),
                      fps=int(self.fps.get()), continuous=continuous, layers=layers,
                      zone_layout=zone_layout, zone_renderer=zone_renderer, zones=zones)

    def apply(self):
        try:
            recipe = self.committed_recipe()
            if issue := output_issue(recipe, *self.target()):
                raise ValueError(issue)
            self.app.visual_recipe = recipe
            self.app.use_studio_visualization = True
            self.app.invalidate()
            self.app.refresh_output_description()
            self.app.status.set('Visualization applied. Convert to build the cartridge with these settings.')
            self.close()
        except ValueError as exc:
            self.error(exc)

    def check_demo(self):
        if self.app.busy:
            self.error('Wait for the current encoder operation to finish.')
            return
        try:
            from .visual_recipe import apply_controls
            from .convert import Settings
            from .visual_render import DEMO
            recipe = self.committed_recipe()
            target, rate = self.app.cartridge_target.get(), self.app.selected_rate()
            issue = output_issue(recipe, target, rate)
            if issue:
                raise ValueError(issue)
            if recipe.mode == 'native':
                selected = self.app.settings()
                controls = apply_controls(Settings(display_mode=selected.display_mode,
                                                   mixer_rate=selected.mixer_rate,
                                                   channel_scopes=selected.channel_scopes,
                                                   master_scope=selected.master_scope,
                                                   scope_gain=selected.scope_gain,
                                                   scope_window_ms=selected.scope_window_ms,
                                                   spectrum=selected.spectrum,
                                                   visual_fps=selected.visual_fps,
                                                   theme=selected.theme, cycle=selected.cycle,
                                                   brightness=selected.brightness), recipe, target, rate)
            else:
                controls = apply_controls(Settings(), recipe, target, rate)
            key = (recipe, target, rate)
        except ValueError as exc:
            self.error(exc)
            return
        self.checking = True

        def build(progress):
            destination = Path(self.app.temp.name) / ('VISDEMO.CU' if target == 'encore-arm' else 'VISDEMO.BIN')
            if target == 'encore-arm':
                from .encore_arm.export import stage_player
                stage, info = stage_player(DEMO, destination, rate, controls=controls,
                                           progress=progress, stage_root=self.app.temp.name)
            elif rate == '2x':
                from .harmony2x_export import stage_player
                stage, info = stage_player(DEMO, destination, controls=controls, progress=progress,
                                           stage_root=self.app.temp.name)
            else:
                from .convert import SampleSettings, convert
                from .module import read_mod, sequence
                demo = read_mod(DEMO)
                if rate == '0.5x':
                    controls_half = replace(controls, mixer_rate=7867, spectrum=False, scope_window_ms=0)
                else:
                    controls_half = controls
                return convert(demo, sequence(demo), controls_half, [SampleSettings(bits=8)]*31,
                               progress=progress).report
            try:
                return info
            finally:
                stage.close()

        def done(info):
            self.checking = False
            self.demo_report = (key, info)

        self.app.work('Checking demo visualization cartridge', build, done, with_progress=True)

    def toggle(self):
        if self.playing:
            self.seconds = (time.monotonic() - self.started) % (self.audio.shape[1] / RATE)
            self.stop_audio()
        else:
            self.playing = True
            try:
                import winsound
                import numpy as np
                from .convert import write_wav
                path = Path(self.app.temp.name) / 'visualization-demo.wav'
                self.app.stop_audio()
                pcm = np.clip(self.audio.sum(axis=0)*.6, -1, 1)
                pcm = np.roll(pcm, -round(self.seconds*RATE))
                write_wav(path, (pcm*32767).astype(np.int16), RATE)
                winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
                self.audio_playing = True
            except (ImportError, OSError, RuntimeError):
                self.audio_playing = False
            self.started = time.monotonic() - self.seconds

    def restart(self):
        self.stop_audio()
        self.seconds = 0.
        self.toggle()

    def stop_audio(self):
        if self.audio_playing:
            self.app.stop_audio()
        self.audio_playing = False
        self.playing = False

    def animate(self):
        wait = 67
        try:
            if self.target() != self.target_key:
                self.show_recipe(self.committed_recipe())
            recipe = self.committed_recipe()
            wait = 16 if self.playing and (recipe.mode == 'classic' or recipe.mode in low_scenes.SCENES) else 33 if self.playing and recipe.zone_renderer == 'playfield' else (
                80 if self.playing or self.field_view.get() == 'Alternating fields' else 125)
            if recipe.mode=='classic' and recipe.design.scene and self.playing:
                wait=33
            now = time.monotonic()
            seconds = now - self.started if self.playing else self.seconds
            target, rate = self.target()
            issue = output_issue(recipe, target, rate)
            field = {'Field A': 0, 'Field B': 1, 'Merged fields': None,
                     'Alternating fields': int(now*12) & 1}[self.field_view.get()]
            mode = recipe.mode
            if mode == 'native':
                mode = self.app.settings().display_mode
            picture, raster_note = cartridge_picture(recipe, mode, target, rate, Analysis(self.audio, seconds), field)
            scale = max(1, min(self.canvas.winfo_width()//WIDTH, self.canvas.winfo_height()//HEIGHT))
            canvas = self.canvas
            if recipe.mode in low_scenes.SCENES or recipe.mode=='classic' and recipe.design.scene:
                from PIL import Image
                h=max(1,min(canvas.winfo_height(),3*canvas.winfo_width()//4))
                w=max(1,h*4//3)
                bitmap=Image.fromarray(picture).resize((w,h),Image.Resampling.NEAREST)
                self.picture=tk.PhotoImage(data=f'P6\n{w} {h}\n255\n'.encode()+bitmap.tobytes(),format='PPM')
            else:
                ppm = f'P6\n{WIDTH} {HEIGHT}\n255\n'.encode() + picture.tobytes()
                self.picture = tk.PhotoImage(data=ppm, format='PPM').zoom(scale)
            x, y = canvas.winfo_width()//2, (canvas.winfo_height()-self.picture.height())//2
            canvas.delete('all')
            canvas.create_image(x, y, image=self.picture, anchor='n')
            self.zone_hitboxes.clear()
            if recipe.mode in ('zones','playfield') and self.zone_map.get():
                self.draw_zone_map(recipe, x-WIDTH*scale//2, y, scale)
            self.apply_button.state(['disabled'] if issue else ['!disabled'])
            detail = issue or self.layout_notice or raster_note
            if recipe.mode in low_scenes.SCENES and not issue:
                from .low_kernel import kernel
                art_bytes=len(kernel(recipe.mode,recipe.layers[0].theme))
                if recipe.mode in low_scenes.FINE:
                    if target=='harmony':
                        from pathlib import Path
                        runtime='meter-original.bin' if low_scenes.review_playfield.original_meters(recipe.mode) else 'fine-original.bin'
                        art_bytes+=(Path(__file__).parent/'encore_arm/firmware'/runtime).stat().st_size
                    else:
                        detail+=' · ARM graphics included in linked build size'
                elif rate=='0.5x':
                    art_bytes+=768
                detail+=f' · {art_bytes:,} bytes of display code and tables'
            if recipe.design.scene and not issue:
                detail+=f' · {gallery.table_bytes(recipe.design, recipe.classic_palette):,} bytes of scene tables'
            slots = {'0.5x': 131, '1x': 262, '2x': 524}[rate]
            report = self.app.player_report if self.app.player_preview_path else getattr(self.app.result, 'report', {})
            measurement = ''
            if report and recipe == self.app.active_visual_recipe():
                measurement = self.measurement(report, 'Project ROM')
            elif self.demo_report and self.demo_report[0] == (recipe, target, rate):
                measurement = self.measurement(self.demo_report[1], 'Demo ROM')
            if self.checking:
                if self.app.busy:
                    measurement = '\nChecking demo ROM…'
                else:
                    self.checking = False
            bank = ' + 512 KiB sample bank' if target == 'encore-arm' else ''
            active = '' if self.app.use_studio_visualization else '\nApply to project to use this layout.'
            self.status.set(f'Player flash {FLASH//1024} KiB{bank} · {slots} audio updates/frame · 76 CPU cycles/scanline\n'
                            f'{detail}{measurement}{active}')
        except (ValueError, tk.TclError) as exc:
            self.apply_button.state(['disabled'])
            self.status.set(str(exc))
        self.timer = self.after(wait, self.animate)

    def draw_zone_map(self, recipe, x, y, scale):
        canvas = self.canvas
        if recipe.show_title:
            canvas.create_rectangle(x+10*scale, y+7*scale, x+150*scale, y+35*scale,
                                    outline='#687b8d', dash=(3, 4))
        full=recipe.mode=='playfield'
        slots=zip(playfield_slots(recipe),recipe.zones) if full else zone_slots(recipe)
        for index, ((label, left, top, width, height), zone) in enumerate(slots):
            playfield=recipe.zone_renderer=='playfield'
            if playfield:
                left,width=0,WIDTH
            origin=0 if full else 73 if playfield else 76
            x0, y0 = x+(left if playfield else 32+left)*scale, y+(origin+top*4)*scale
            x1, y1 = x0+width*scale, y0+height*4*scale
            color = '#7edcca' if zone.enabled else '#687b8d'
            key = f'zone-{index}'
            selected = index == self.selected_zone
            canvas.create_rectangle(x0, y0, x1, y1, outline=color, dash=() if selected else (4, 3),
                                    width=2 if selected else 1, tags=key)
            canvas.create_text(x0+5, y0+4, text=label if zone.enabled else f'{label} · Off',
                               fill=color, anchor='nw', tags=key)
            self.zone_hitboxes.append((x0, y0, x1, y1))

    def select_zone_on_map(self, event):
        for index, (x0, y0, x1, y1) in enumerate(self.zone_hitboxes):
            if x0 <= event.x < x1 and y0 <= event.y < y1:
                self.selected_zone = index
                self.zone_controls[index][2].focus_set()
                break

    @staticmethod
    def measurement(report, label):
        free = report.get('program_free_bytes', report.get('free_bytes'))
        fields = [f'{free:,} program bytes free'] if free is not None else []
        visualizer=report.get('visualizer', {})
        refresh=visualizer.get('updates_per_second',visualizer.get('waveform_updates_per_second'))
        if refresh is not None and report.get('visualizer', {}).get('updates_adapt_to_audio'):
            fields.insert(0, f'up to {refresh:.1f} visual updates/s')
        elif refresh is not None:
            fields.insert(0, f'{refresh:.1f} visual updates/s')
        if 'bank_used_bytes' in report:
            fields.append(f'{report["bank_bytes"]-report["bank_used_bytes"]:,} bank bytes free')
        timing = report.get('timing_preflight', {})
        placement = report.get('placement', {})
        comparison = placement.get('stella_sd_estimate')
        if comparison is not None:
            fields.append(f"Stella SD model: {comparison['missed_pairs']:,} predicted missed pairs")
        rate_fit = report.get('rate_optimization', {})
        if rate_fit.get('packet_budget') is not None:
            fields.append(f'Instruments repacked for 31.4 kHz ({rate_fit["packet_budget"]:,}-byte budget)')
        if report.get('sample_layout') == 'playback-ordered 128-byte fragments':
            fields.append('128-byte sample fragments in playback order')
        if 'nominal' in placement:
            nominal = placement['nominal']
            if nominal['missed_pairs']:
                rate = report.get('output_rate_hz')
                when = f', first at {nominal["first_missed_sample"]/rate:.1f}s' if rate else ''
                fields.append(f'Direct SD model predicts {nominal["missed_pairs"]:,} missed pairs{when}')
            else:
                fields.append(f'Direct SD minimum estimated reserve {nominal["minimum_buffer_samples"]:,} samples')
            if placement['slow_card']['missed_pairs']:
                fields.append(f'Slower SD model predicts {placement["slow_card"]["missed_pairs"]:,} missed pairs')
        underruns = timing.get('audio_underruns', timing.get('producer_underruns'))
        if underruns is not None:
            fields.append(f'Stella: {underruns:,} underruns')
            margin = timing.get('min_guarded_6507_cycles', 0)
            if margin > 0:
                fields.append(f'{margin} cycles minimum guard')
            if timing.get('passed') is False:
                fields.append('timing check failed')
        elif timing.get('status'):
            fields.append(timing['status'])
        direct=timing.get('direct_sd',{})
        if 'early_bus_accesses' in direct:
            fields.append(f'Direct SD in Stella: {direct["early_bus_accesses"]:,} early bus accesses, '
                          f'{direct["audio_underruns"]:,} underruns')
        elif direct.get('status'):
            fields.append(direct['status'])
        return f'\n{label} · ' + ' · '.join(fields) if fields else ''

    def close(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
        self.stop_audio()
        self.destroy()

"""Animated pixel preview from the bundled demo's actual unquantized mix."""
import time
import tkinter as tk
from tkinter import ttk
import numpy as np
from .audio import sample_rate
from .scope_window import trace, counts
from .themes import palette, rgb


class ScopePreview(tk.Toplevel):
    def __init__(self,app,mixed):
        super().__init__(app);self.app=app;self.mixed=mixed;self.timer=None
        self.title('Single scope preview');self.configure(bg='#10151f')
        self.geometry('760x460');self.minsize(500,350)
        ttk.Label(self,text='Demo music: Mod-Magic-Demo.mod',font=('Segoe UI',12,'bold')).pack(pady=(12,4))
        ttk.Label(self,text='20 columns repeated side by side, as on the cartridge. Visual approximation of NTSC colors.').pack()
        self.canvas=tk.Canvas(self,bg='black',highlightthickness=0);self.canvas.pack(fill='both',expand=True,padx=16,pady=12)
        self.label=ttk.Label(self);self.label.pack()
        self.value=tk.IntVar(value=app.scope_window_ms.get())
        self.slider=tk.Scale(self,from_=5,to=25,resolution=1,orient='horizontal',
            variable=self.value,bg='#10151f',fg='#e5edf7',highlightthickness=0,
            troughcolor='#27384c',command=self.change)
        self.slider.pack(fill='x',padx=24)
        self.transport=ttk.Button(self,text='Pause preview',command=self.toggle)
        self.transport.pack(pady=3)
        ttk.Label(self,text='Changes apply to the converter. Uses demo audio; does not change music playback speed.').pack(pady=(4,12))
        self.started=time.monotonic();self.paused_at=None;self.protocol('WM_DELETE_WINDOW',self.close)
        self.update_label();self.animate()

    def update_label(self):
        ms=self.app.scope_window_ms.get()
        self.label.configure(text=f'{ms} ms across each half  |  10 ms recommended')

    def change(self,value):
        self.app.scope_window_ms.set(int(float(value)));self.update_label()

    def animate(self):
        if self.timer:self.after_cancel(self.timer);self.timer=None
        if self.paused_at is not None:return
        app=self.app;c=self.canvas;c.delete('all')
        if not app.window_compatible() or not app.scope_window_ms.get():
            c.create_text(max(1,c.winfo_width())/2,max(1,c.winfo_height())/2,
                text='Select Single scope + colors to use the window preview.',fill='white')
        else:
            ms=app.scope_window_ms.get();fps=app.visual_fps.get();stride=262*(60//fps)
            if self.value.get()!=ms:self.value.set(ms)
            self.update_label()
            frame=int((time.monotonic()-self.started)*sample_rate()/stride)
            start=(frame*stride)%len(self.mixed)
            values=self.mixed[(start+np.arange(sum(counts(ms))))%len(self.mixed)]
            ys=trace(values,ms,app.scope_gain.get())
            colors=palette(app.theme.get(),app.cycle.get(),app.brightness.get())
            # Enlarge the entire 160 x 192 visible area, preserving the trace's
            # vertical location and its one-scanline pixel thickness.
            sx=max(1,c.winfo_width())/160;sy=max(1,c.winfo_height())/192
            phase=(frame*(60//fps)//16)%4
            for half in (0,80):
                previous=ys[0]
                for x,y in enumerate(ys):
                    for row in range(min(previous,y),max(previous,y)+1):
                        c.create_rectangle((half+x*4)*sx,row*sy,(half+x*4+4)*sx,(row+1)*sy,
                            fill=rgb(colors[phase*256+row]),outline='')
                    previous=y
        self.timer=self.after(33,self.next_frame)

    def next_frame(self):
        self.timer=None
        self.animate()

    def pause(self):
        if self.paused_at is not None:return False
        self.paused_at=time.monotonic()
        if self.timer:self.after_cancel(self.timer);self.timer=None
        self.transport.configure(text='Resume preview')
        return True

    def resume(self):
        if self.paused_at is None:return
        self.started+=time.monotonic()-self.paused_at
        self.paused_at=None
        self.transport.configure(text='Pause preview')
        self.animate()

    def toggle(self):
        if self.paused_at is None:self.pause()
        else:self.resume()

    def close(self):
        if self.timer:self.after_cancel(self.timer);self.timer=None
        self.destroy()

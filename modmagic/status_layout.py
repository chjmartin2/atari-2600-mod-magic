"""Reserve a two-line minimum for wrapping Tk and ttk status labels."""
import tkinter as tk
from tkinter import font, ttk

def reserve_lines(widget, count=2):
    # A transparent strut gives compound labels a minimum content height.
    # Unlike a fixed label height, longer diagnostics can still grow naturally.
    name=widget.cget('font') or ttk.Style(widget).lookup('TLabel','font') or 'TkDefaultFont'
    height=font.Font(root=widget,font=name).metrics('linespace')*count
    widget._line_strut=tk.PhotoImage(master=widget,width=1,height=height)
    widget.configure(image=widget._line_strut,compound='left')
    return widget

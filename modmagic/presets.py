"""User-facing cartridge presets; instrument preparation remains independent."""
from dataclasses import replace
from .convert import Settings


def scope96(settings=None):
    """Title above the mixed sprite scope; keep instrument and audio choices."""
    return replace(settings if settings is not None else Settings(dual_volume=True),
        mixer_rate=15734,display_mode='scope96',channel_scopes=False,master_scope=True,
        spectrum=False,visual_fps=30,scope_window_ms=0,diagnostic_grid=False)


def single_scope(settings=None):
    """Colored master scope with scanline-rate audio and existing audio choices."""
    return replace(settings if settings is not None else Settings(),
        mixer_rate=15734,display_mode='simple',channel_scopes=False,master_scope=True,
        spectrum=False,visual_fps=30,theme='Rainbow',cycle=True,brightness=0,
        diagnostic_grid=False,dual_volume=False)

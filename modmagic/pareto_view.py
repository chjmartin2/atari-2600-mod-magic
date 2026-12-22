"""Live Tk projections of the converter's measured five-dimensional search."""

from dataclasses import dataclass, field
from itertools import combinations
import math
import time
from .status_layout import reserve_lines
import tkinter as tk
from tkinter import ttk
from .encode_workflow import FIT_MIX_SCOPE


BG = "#10141e"
PANEL = "#161c29"
PLOT = "#0b111c"
BORDER = "#303c50"
TEXT = "#f2f3f1"
MUTED = "#b2bdcf"
SUBTLE = "#8595ae"
MINT = "#78f4d2"
AMBER = "#ffbc79"
VIOLET = "#c6a1ff"
DIM_POINT = "#7c8ba5"
AXES = (
    ("RMS", "Waveform RMS", "PCM8"),
    ("MAE", "Mean absolute error", "PCM8"),
    ("Level", "Local level gap", "dB"),
    ("Spectrum", "Worst instrument-cue spectrum", "dB"),
    ("Z", "Zimtohrli", ""),
)
FIT_AXES = (
    ("Level", "Playback level gap", "dB"),
    ("Attack", "Sample attack error", ""),
    ("Played", "Playback waveform error", ""),
    ("Spectrum", "Playback spectral error", ""),
    ("DAC", "DAC probe error", ""),
)
OPENMPT_AXES = (
    ("RMS", "Waveform RMS error", "FS"),
    ("MAE", "Mean absolute waveform error", "FS"),
    ("Tone", "Worst watched tonal loss", "dB"),
    ("Attack", "Worst watched attack loss", "dB"),
    ("Z", "Zimtohrli distance", ""),
)


def scope_fields(key, scope):
    if scope and scope.metric_set=='openmpt48':
        return OPENMPT_AXES
    return FIT_AXES if key.startswith('fit:') else AXES
AXIS_COLORS = ("#75ebd5", "#93c8fe", "#f5a1bc", "#ffbf83", "#cdb2ff")
PRIMARY = (0, 3, 4)
DEFAULT_CAMERA = (0.72, 0.48, 1.12)
PROJECTIONS = (PRIMARY, (1, 2, 4), (0, 1, 3)) + tuple(
    p for p in combinations(range(5), 3) if p not in (PRIMARY, (1, 2, 4), (0, 1, 3))
)
FOLLOW = "Follow search"
LATEST = "Latest measurement"
RADAR_DIRECTIONS = tuple((math.sin(i * math.tau / 5), -math.cos(i * math.tau / 5)) for i in range(5))


def radar_outline(cx, cy, radius, fractions):
    """Connect one point per spoke in clockwise order and close the outline."""
    vertices = [(cx + radius * f * dx, cy + radius * f * dy)
                for f, (dx, dy) in zip(fractions, RADAR_DIRECTIONS, strict=True)]
    return vertices + vertices[:1]


def _axis_title(axes, fields=AXES):
    return "  /  ".join(fields[i][0] for i in axes)


def _scope_title(key):
    if key == "song":
        return "Whole song"
    if key == FIT_MIX_SCOPE:
        return "Sample optimization · whole song"
    if key.startswith("openmpt:"):
        return {"openmpt:cues":"OpenMPT cue screening","openmpt:mapper":"Cartridge comparison",
                "openmpt:output":"Exported player"}.get(key,key)
    if key.startswith("fit:"):
        return f"Fit screening · sample #{key.partition(':')[2]}"
    if key.startswith("sample:"):
        group, _, cue_id = key.partition(":")[2].partition("@")
        ids = group.split(",")
        label = ("Sample " if len(ids) == 1 else "Samples ") + ", ".join("#" + s.strip() for s in ids)
        return label + (f" · cues {cue_id[:8]}" if cue_id else "")
    return key


def _value(i, value, fields=AXES):
    precision = (4 if fields is FIT_AXES and i != 0 else 6 if i == 4 else 3)
    return f"{value:.{precision}f}"


def _backend_name(backend):
    if not isinstance(backend, dict):
        return str(backend or "")
    workers = backend.get("workers")
    return "  ·  ".join(
        filter(
            None,
            (
                backend.get("backend"),
                backend.get("device"),
                f"{workers} CPU worker" + ("s" if workers != 1 else "") if workers else "",
            ),
        )
    )


@dataclass
class _Scope:
    metric_set: str = ""
    points: dict = field(default_factory=dict)
    order: list = field(default_factory=list)
    frontier: set = field(default_factory=set)
    sorted_fronts: dict = field(default_factory=dict)
    chosen: str = ""
    incumbent: str = ""
    latest: str = ""
    parents: dict = field(default_factory=dict)
    bounds: list = field(default_factory=lambda: [[math.inf, -math.inf] for _ in AXES])

    def put(self, record):
        ident = str(record["id"])
        values = tuple(float(v) for v in record["values"])
        if len(values) != 5 or not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Expected five finite nonnegative error coordinates.")
        self.metric_set=record.get('metric_set',self.metric_set)
        point = {k: record[k] for k in ("stage", "label", "bytes", "worst_cue_instrument",
                                         "missing_axes", "guard_vetoes", "cue_48k") if k in record}
        point.update(id=ident, values=values)
        previous = self.points.get(ident)
        if previous and previous["values"] != values:
            raise ValueError("A measured candidate cannot change coordinates within one scope.")
        if previous is None:
            self.order.append(ident)
        self.points[ident] = point
        self.latest = ident
        for limits, value in zip(self.bounds, values):
            limits[0] = min(limits[0], value)
            limits[1] = max(limits[1], value)

    def set_frontier(self, identifiers):
        self.frontier = set(identifiers)
        self.sorted_fronts.clear()

    def ordered_frontier(self, axis):
        if axis not in self.sorted_fronts:
            self.sorted_fronts[axis] = sorted(
                (k for k in self.frontier if k in self.points),
                key=lambda k: (self.points[k]["values"][axis], k),
            )
        return self.sorted_fronts[axis]

    def coordinates(self, point):
        return tuple(self.coordinate(i, value) for i, value in enumerate(point["values"]))

    def residual_radii(self, values):
        return tuple(value / hi if hi > 0 else 0. for value, (_, hi) in zip(values, self.bounds))

    def expanded(self, axis):
        lo, hi = self.bounds[axis]
        return 0 < lo < hi and lo > hi * 0.45

    def coordinate(self, axis, value):
        lo, hi = self.bounds[axis]
        if self.expanded(axis):
            # Reserve a visible segment from the true zero to the observed
            # minimum; use the remaining space to compare close candidates.
            knee = 0.32
            return knee * value / lo if value <= lo else knee + (1 - knee) * (value - lo) / (hi - lo)
        return value / hi if hi > 0 else 0.0


def _sample_evenly(items, n):
    """Keep both ends of a long series when displaying a bounded subset."""
    if len(items) <= n:
        return items
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


class _Camera:
    def __init__(self, bounds, yaw, pitch, zoom):
        x0, y0, x1, y1 = bounds
        # Orbit around the cube diagonal. The bounded tilt keeps all three
        # error axes strictly uphill at every azimuth, including a full turn.
        ca, sa = math.cos(yaw), math.sin(yaw)
        a, b, c = 1 / math.sqrt(2), 1 / math.sqrt(6), 1 / math.sqrt(3)
        self.right = (a*ca + b*sa, -2*b*sa, -a*ca + b*sa)
        forward = (-a*sa + b*ca, -2*b*ca, a*sa + b*ca)
        tilt = max(-0.40, min(0.40, pitch * 0.34))
        ct, st = math.cos(tilt), math.sin(tilt)
        self.up = tuple(c*ct + n*st for n in forward)
        self.depth = tuple(n*ct - c*st for n in forward)
        corners = [self.plane(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        width = 2 * max(abs(x) for x, _, _ in corners)
        height = -min(y for _, y, _ in corners)
        self.scale = min((x1-x0)/width, (y1-y0)/height) * min(zoom/1.25, 1.)
        self.cx, self.cy = (x0+x1)/2, y1

    def plane(self, x, y, z):
        return (x*self.right[0] + y*self.right[1] + z*self.right[2],
                -(x*self.up[0] + y*self.up[1] + z*self.up[2]),
                x*self.depth[0] + y*self.depth[1] + z*self.depth[2])

    def __call__(self, xyz):
        x, y, z = self.plane(*xyz)
        return self.cx + self.scale * x, self.cy + self.scale * y, z


class ParetoView:
    """Modeless viewer. Call the public methods on Tk's event-loop thread."""

    def __init__(self, parent):
        self.parent = parent
        self.window = None
        self.scopes = {}
        self.latest_scope = "song"
        self.backend = ""
        self.end_message = ""
        self.activity = ""
        self.screened_count = 0
        self.skipped_z = 0
        self.scope_key = FOLLOW
        self.axes = PRIMARY
        self.focus_id = ""
        self._draw_timer = None
        self._replay_timer = None
        self._drag = None
        self._hit = []
        self._mini_areas = []
        self._orbit_time = time.monotonic()
        self._dirty = True
        self.yaw, self.pitch, self.zoom = DEFAULT_CAMERA

    def show(self):
        if self.window is None or not self.window.winfo_exists():
            self._build()
        self.window.deiconify()
        self.window.lift()
        self.window.focus_set()
        self._orbit_time = time.monotonic()
        self._changed()

    def close(self):
        if self.window is not None and self.window.winfo_exists():
            self._cancel_replay()
            self._cancel_draw()
            self.window.withdraw()

    def reset(self):
        self._cancel_replay()
        self.scopes.clear()
        self.scope_key = FOLLOW
        self.latest_scope = "song"
        self.focus_id = self.backend = self.end_message = self.activity = ""
        self.screened_count = self.skipped_z = 0
        self._changed()

    def finish(self, message=None):
        self.end_message = message or "Search complete"
        self._changed()

    def _cancel_replay(self):
        if self._replay_timer is not None:
            self.window.after_cancel(self._replay_timer)
            self._replay_timer = None

    def replay(self, archive, delay_ms):
        self.reset()
        self.update_state({"backend": archive.get("backend")})
        events = iter(_replay_events(archive))
        def advance():
            self._replay_timer = None
            event = next(events, None)
            if event is None:
                self.update_state(archive)
                self.finish("Recorded search")
            else:
                self.update_state(event)
                self._replay_timer = self.window.after(delay_ms, advance)
        advance()

    def stop_motion(self):
        """Freeze replay and camera at the last measurement while keeping it inspectable."""
        if self._replay_timer is not None:
            self._cancel_replay()
            self.end_message = "Replay stopped"
        self._drag = None
        if self.window is not None and self.window.winfo_exists():
            self.auto_var.set(False)
            self._cancel_draw()
            self._dirty = True
            self._frame()

    def _stop(self):
        self.stop_motion()
        stop = getattr(self.parent, "stop", None)
        if stop is not None:
            stop()

    def show_progress(self, message):
        """Expose what the encoder is working on between measured candidates."""
        message = str(message or "")
        if self.activity != message:
            self.activity = message
            self._changed()

    def update_state(self, snapshot):
        """Receive a measured-point event or a complete saved converter summary."""
        if not isinstance(snapshot, dict):
            return
        if snapshot.get("backend"):
            self.backend = _backend_name(snapshot["backend"])
        if "screening" in snapshot:
            self.screened_count = snapshot["screening"]["trials"]
            self.skipped_z = snapshot["screening"]["whole_z_skipped"]
        if "screened_trial" in snapshot:
            trial = snapshot["screened_trial"]
            self.screened_count += 1
            if trial["z_source"] == "skipped":
                self.skipped_z += 1
                self.latest_scope = "song"
                self.activity = f"{trial['stage']} · four-error screen"
        if "points" in snapshot:
            points = snapshot.get("points", ())
            for point in points:
                self._record(point)
            for key, ids in snapshot.get("frontiers", {}).items():
                scope = self.scopes.setdefault(key, _Scope())
                scope.set_frontier(ids)
            for branch in snapshot.get("branches", ()):
                self._record_branch(branch)
            if snapshot.get("selected"):
                self.select_candidate(snapshot["selected"],snapshot.get("selected_scope","song"))
        elif "id" in snapshot and "values" in snapshot:
            self._record(snapshot)
        # A decision about another scope can arrive while a sample is being
        # measured. Follow the measurements while keeping each scope's winner.
        for key, ident in snapshot.get("incumbents", {}).items():
            self.scopes.setdefault(key, _Scope()).incumbent = ident
        if "incumbent" in snapshot and "scope" in snapshot:
            self.scopes.setdefault(snapshot["scope"], _Scope()).incumbent = snapshot["incumbent"]
        self._changed()

    def select_candidate(self, ident, scope="song"):
        """Mark an explicitly chosen cartridge, independently of frontier status."""
        group = self.scopes.setdefault(scope, _Scope())
        group.chosen = str(ident)
        if self.scope_key == FOLLOW and ident in group.points:
            self.latest_scope = scope
        self._changed()

    def _record_branch(self, branch):
        self.scopes.setdefault("song", _Scope()).parents[branch["child"]] = dict(branch)

    def _record(self, point):
        key = str(point.get("scope", "song"))
        group = self.scopes.setdefault(key, _Scope())
        group.put(point)
        if "frontier" in point:
            group.set_frontier(point["frontier"])
        if point.get("selected") is True:
            group.chosen = group.latest
        if point.get("branch"):
            self._record_branch(point["branch"])
        if point.get("backend"):
            self.backend = _backend_name(point["backend"])
        self.latest_scope = key

    def _current(self):
        key = self.latest_scope if self.scope_key == FOLLOW else self.scope_key
        return key, self.scopes.get(key)

    def _fields(self):
        return scope_fields(*self._current())

    def _cancel_draw(self):
        if self._draw_timer is not None:
            self.window.after_cancel(self._draw_timer)
            self._draw_timer = None

    def _changed(self):
        self._dirty = True
        if self.window is not None and self.window.winfo_exists() and self.window.state() != "withdrawn":
            if self._draw_timer is None:
                self._draw_timer = self.window.after(20, self._frame)

    def _frame(self):
        self._draw_timer = None
        if not self.window.winfo_viewable():
            return
        now = time.monotonic()
        _, group = self._current()
        if self._dirty:
            self._refresh_widgets(group)
            self._dirty = False
        orbit = self.auto_var.get() and self._drag is None and group is not None and len(group.points) > 1
        if orbit:
            self.yaw += min(0.25, now - self._orbit_time) * 0.105
        self._orbit_time = now
        self._plot(group)
        if orbit and self._draw_timer is None:
            self._draw_timer = self.window.after(130, self._frame)

    @staticmethod
    def _text(parent, text="", *, size=10, color=TEXT, bg=BG, bold=False, mono=False, **kw):
        family = "Consolas" if mono else "Segoe UI"
        return tk.Label(
            parent,
            text=text or " ",
            anchor="w",
            bg=bg,
            fg=color,
            bd=0,
            font=(family, size, "bold" if bold else "normal"),
            **kw,
        )

    def _build(self):
        w = self.window = tk.Toplevel(self.parent)
        w.withdraw()
        w.title("MOD Magic · Pareto search")
        w.configure(bg=BG)
        width = min(1180, w.winfo_screenwidth() - 40)
        height = min(810, w.winfo_screenheight() - 90)
        w.geometry(f"{width}x{height}")
        w.minsize(min(780, width), min(610, height))
        w.protocol("WM_DELETE_WINDOW", self.close)
        w.bind("<Map>", lambda _e: self._changed() if _e.widget is w else None)
        w.bind("<Escape>", lambda _e: self.close())
        self.auto_var = tk.BooleanVar(w, True)
        self.trail_var = tk.BooleanVar(w, True)
        self.scope_var = tk.StringVar(w, FOLLOW)
        self.axes_var = tk.StringVar(w, _axis_title(self.axes))
        self.pick_var = tk.StringVar(w, LATEST)
        style = ttk.Style(w)
        style.configure(
            "Pareto.TCombobox",
            fieldbackground=PLOT,
            background=BORDER,
            foreground=TEXT,
            arrowcolor=TEXT,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
        )
        style.map(
            "Pareto.TCombobox",
            fieldbackground=[("readonly", PLOT)],
            foreground=[("readonly", TEXT)],
            selectbackground=[("readonly", PLOT)],
            selectforeground=[("readonly", TEXT)],
        )
        style.configure("Pareto.TButton", foreground=TEXT, background=BORDER, padding=(8, 3))
        style.map("Pareto.TButton", background=[("active", "#405169")])
        header = tk.Frame(w, bg=BG)
        header.pack(fill="x", padx=21, pady=(14, 8))
        self._text(header, "MOD MAGIC  /  CONVERTER", size=9, color=MINT, bold=True, mono=True).pack(
            anchor="w"
        )
        line = tk.Frame(header, bg=BG)
        line.pack(fill="x")
        self._text(line, "Pareto search", size=26, bold=True).pack(side="left")
        self.run_label = self._text(line, color=AMBER, mono=True, size=10)
        reserve_lines(self.run_label)
        self.run_label.pack(side="right", fill="x", expand=True, padx=(12,0))
        self.run_label.configure(anchor="e",justify="right")
        self.scope_label = self._text(header, color=MUTED, size=10)
        reserve_lines(self.scope_label)
        self.scope_label.pack(anchor="w")

        controls = tk.Frame(w, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)
        controls.pack(fill="x", padx=20, pady=(0, 9))
        controls.columnconfigure(1, weight=1)
        selectors = tk.Frame(controls, bg=PANEL)
        selectors.grid(row=0, column=0, sticky="w")
        self.scope_combo = self._combo(
            selectors, "Scope", self.scope_var, 20, self._change_scope, self._refresh_scopes
        )
        self.axis_combo = self._combo(selectors, "Projection", self.axes_var, 26, self._change_axes)
        self.axis_combo.configure(values=[_axis_title(p) for p in PROJECTIONS])
        actions = tk.Frame(controls, bg=PANEL)
        actions.grid(row=0, column=1, sticky="ew")
        for label, var in [("Orbit", self.auto_var), ("Search path", self.trail_var)]:
            cb = tk.Checkbutton(
                actions,
                text=label,
                variable=var,
                bg=PANEL,
                fg=TEXT,
                activebackground=PANEL,
                activeforeground=MINT,
                selectcolor=PLOT,
                highlightthickness=0,
                takefocus=True,
                command=self._changed,
            )
            cb.pack(side="left", padx=(6, 0))
        ttk.Button(actions, text="Reset view", style="Pareto.TButton", command=self._reset_camera).pack(
            side="right", padx=9
        )
        self.stop_button = ttk.Button(actions, text="Stop", style="Pareto.TButton", command=self._stop)
        self.stop_button.pack(side="right", padx=(3, 0))

        def fit_toolbar(event):
            wrap = event.width < selectors.winfo_reqwidth() + actions.winfo_reqwidth() + 2
            if wrap and actions.grid_info()["row"] == 0:
                actions.grid(row=1, column=0, columnspan=2, pady=(0, 4))
            elif not wrap and actions.grid_info()["row"] == 1:
                actions.grid(row=0, column=1, columnspan=1, pady=0)

        controls.bind("<Configure>", fit_toolbar)

        body = tk.Frame(w, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=(0, 8))
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        plotbox = tk.Frame(body, bg=PLOT, highlightthickness=1, highlightbackground=BORDER)
        plotbox.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        self.canvas = tk.Canvas(plotbox, bg=PLOT, highlightthickness=0, takefocus=True)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._changed())
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._move)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<KeyPress>", self._key)
        sidebar = tk.Frame(body, bg=PANEL, highlightbackground=BORDER, highlightthickness=1, width=342)
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(0, weight=1)
        self.profile = tk.Canvas(sidebar, bg=PANEL, highlightthickness=0, width=316, height=255)
        self.profile.grid(row=0, column=0, sticky="nsew", padx=8, pady=(4, 0))
        self.profile.bind("<Configure>", lambda _e: self._changed())
        tk.Frame(sidebar, bg=BORDER, height=1).grid(row=1, column=0, sticky="ew")
        detail_area = tk.Frame(sidebar, bg=PANEL)
        detail_area.grid(row=2, column=0, sticky="ew")
        detail_area.columnconfigure(0, weight=1)
        viewport = tk.Canvas(detail_area, bg=PANEL, bd=0, highlightthickness=0, height=1, width=1)
        viewport.grid(row=0, column=0, sticky="ew")
        style.configure("Pareto.Vertical.TScrollbar", background=BORDER, troughcolor=PLOT, arrowcolor=MUTED,
                        bordercolor=PANEL, darkcolor=PANEL, lightcolor=BORDER)
        style.map("Pareto.Vertical.TScrollbar", background=[("active", "#405169")])
        scrollbar = ttk.Scrollbar(detail_area, orient="vertical", command=viewport.yview,
                                  style="Pareto.Vertical.TScrollbar")
        viewport.configure(yscrollcommand=scrollbar.set, yscrollincrement=12)
        detail = tk.Frame(viewport, bg=PANEL)
        detail.columnconfigure(0, weight=1)
        detail_window = viewport.create_window(0, 0, anchor="nw", window=detail)

        def size_detail(_event):
            # Reserve space for the chart when high DPI or long measurement names enlarge the fields.
            available = sidebar.winfo_height() - 7
            if available <= 0:
                return
            chart_min = min(200, round(available * 2 / 3))
            natural = detail.winfo_reqheight()
            height = min(natural, max(1, available - chart_min))
            if int(viewport.cget("height")) != height:
                viewport.configure(height=height)
            if natural > height:
                if not scrollbar.winfo_manager():
                    scrollbar.grid(row=0, column=1, sticky="ns")
            elif scrollbar.winfo_manager():
                scrollbar.grid_remove()
                viewport.yview_moveto(0)
            viewport.configure(scrollregion=(0, 0, viewport.winfo_width(), natural))

        def size_fields(event):
            viewport.itemconfigure(detail_window, width=event.width)
            for label in (self.point_label, self.point_status):
                label.configure(wraplength=max(1, event.width - 32))

        self.count_label = self._text(detail, color=MINT, size=13, bold=True, bg=PANEL)
        self.count_label.grid(row=2, column=0, sticky="w", padx=14, pady=(3, 0))
        self.distinct_label = self._text(detail, color=MUTED, size=9, bg=PANEL)
        self.distinct_label.grid(row=3, column=0, sticky="w", padx=14)
        self._text(detail, "MEASUREMENT", size=9, bold=True, mono=True, color=MUTED, bg=PANEL).grid(
            row=4, column=0, sticky="w", padx=14, pady=(3, 1)
        )
        self.pick_combo = ttk.Combobox(
            detail,
            textvariable=self.pick_var,
            state="readonly",
            style="Pareto.TCombobox",
            width=21,
            postcommand=self._refresh_picks,
        )
        self.pick_combo.grid(row=5, column=0, sticky="ew", padx=14)
        self.pick_combo.bind("<<ComboboxSelected>>", self._change_pick)
        self.point_label = self._text(detail, size=11, bold=True, bg=PANEL, wraplength=308, justify="left")
        reserve_lines(self.point_label)
        self.point_label.grid(row=6, column=0, sticky="ew", padx=14, pady=(5, 1))
        self.point_status = self._text(
            detail, "\n", size=9, color=AMBER, bg=PANEL, wraplength=308, justify="left"
        )
        # Measure two lines in the actual status font before candidate updates replace the text.
        status_gap = 5
        detail.rowconfigure(7, minsize=self.point_status.winfo_reqheight() + status_gap)
        self.point_status.grid(row=7, column=0, sticky="new", padx=14, pady=(0, status_gap))
        self.metric_names = []
        self.metric_labels = []

        def wrap_metric(event):
            available = max(1, event.width - 4)
            if int(event.widget.cget("wraplength")) != available:
                event.widget.configure(wraplength=available)

        for i, (_, name, unit) in enumerate(AXES):
            field = tk.Frame(detail, bg=PANEL)
            field.grid(row=8 + i, column=0, sticky="ew", padx=14)
            field.columnconfigure(0, weight=1)
            metric_name = self._text(field, name, size=9, bg=PANEL, color=MUTED, justify="left")
            metric_name.grid(row=0, column=0, sticky="ew")
            metric_name.bind("<Configure>", wrap_metric)
            self.metric_names.append(metric_name)
            val = self._text(field, "—", size=10, bg=PANEL, color=AXIS_COLORS[i], mono=True)
            val.grid(row=0, column=1, sticky="e")
            self.metric_labels.append(val)
        self.bytes_label = self._text(
            detail, size=9, bg=PANEL, color=MUTED, mono=True, wraplength=218, justify="left"
        )
        reserve_lines(self.bytes_label)
        self.bytes_label.grid(row=13, column=0, sticky="w", padx=14, pady=(3, 3))
        sidebar.bind("<Configure>", size_detail)
        detail.bind("<Configure>", size_detail)
        viewport.bind("<Configure>", size_fields)

        def scroll_detail(event):
            if scrollbar.winfo_manager():
                steps = -1 if (event.num == 4 or getattr(event, "delta", 0) > 0) else 1
                viewport.yview_scroll(steps * 3, "units")
                return "break"

        wheel_targets = [viewport, detail]
        for widget in detail.winfo_children():
            if widget != self.pick_combo:
                wheel_targets.extend([widget, *widget.winfo_children()])
        for widget in wheel_targets:
            for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(sequence, scroll_detail)

        legend = tk.Frame(w, bg=BG)
        legend.pack(fill="x", padx=21, pady=(0, 10))
        self.front_legend = self._text(legend, "●  5D frontier", size=9, color=MINT)
        self.front_legend.pack(side="left", padx=(0, 13))
        for title, clr in [
            ("•  Dominated", MUTED),
            ("→  Tested edit", "#e89da4"),
            ("◎  Latest", AMBER),
        ]:
            self._text(legend, title, size=9, color=clr).pack(side="left", padx=(0, 13))
        self.chosen_legend = self._text(legend, "◇  Selected ROM", size=9, color=VIOLET)
        self.chosen_legend.pack(side="left", padx=(0, 13))
        self._text(
            legend, "Drag to orbit  ·  Wheel to zoom  ·  Click to inspect", size=9, color=SUBTLE
        ).pack(side="right")

    def _combo(self, parent, name, var, width, on_change, post=None):
        f = tk.Frame(parent, bg=PANEL)
        f.pack(side="left", padx=(9, 3), pady=7)
        self._text(f, name, size=9, color=MUTED, bg=PANEL).pack(side="left", padx=(0, 5))
        c = ttk.Combobox(f, width=width, textvariable=var, state="readonly", style="Pareto.TCombobox")
        if post:
            c.configure(postcommand=post)
        c.pack(side="left")
        c.bind("<<ComboboxSelected>>", on_change)
        return c

    def _refresh_scopes(self):
        self.scope_names = {FOLLOW: FOLLOW}
        for key in self.scopes:
            self.scope_names[_scope_title(key)] = key
        self.scope_combo.configure(values=tuple(self.scope_names))

    def _change_scope(self, _event):
        self.scope_key = self.scope_names.get(self.scope_var.get(), FOLLOW)
        self.focus_id = ""
        self._changed()

    def _change_axes(self, _event):
        index = self.axis_combo.current()
        if index >= 0:
            self.axes = PROJECTIONS[index]
        self._changed()

    def _refresh_picks(self):
        _, scope = self._current()
        self.pick_names = {LATEST: ""}
        if scope:
            for i, point in enumerate(scope.points.values(), 1):
                self.pick_names[f"{i} · {point.get('stage') or point['id'][:10]}"] = point["id"]
        self.pick_combo.configure(values=tuple(self.pick_names))

    def _change_pick(self, _event):
        self.focus_id = self.pick_names.get(self.pick_var.get(), "")
        if self.focus_id and self.scope_key == FOLLOW:
            self.scope_key = self.latest_scope
        self._changed()

    def _refresh_widgets(self, scope):
        key, _ = self._current()
        fields = self._fields()
        fit = key.startswith("fit:")
        activity = (
            self.end_message
            or self.activity
            or ("Mapping candidates" if self.scopes else "Waiting for measurements")
        )
        self.run_label.configure(text=activity,wraplength=max(240,self.window.winfo_width()-325))
        count = len(scope.points) if scope else 0
        frontier_name = "5D frontier" if key in ("song",FIT_MIX_SCOPE) or fields is OPENMPT_AXES else "Quality + bytes frontier"
        if fit:
            frontier_name = "Quality + packet bytes frontier"
        self.front_legend.configure(text="●  " + frontier_name)
        self.chosen_legend.configure(text="◇  Selected packet" if fit else "◇  Selected ROM")
        scopes = len(self.scopes)
        total = sum(len(group.points) for group in self.scopes.values())
        live = (f"Now measuring {_scope_title(self.latest_scope)}"
                if self.scope_key != FOLLOW and self.latest_scope != key and not self.end_message else "")
        self.scope_label.configure(
            wraplength=max(300,self.window.winfo_width()-48),
            text="  ·  ".join(
                v
                for v in (
                    _scope_title(key),
                    (f"{total} measurement" + ("s" if total != 1 else "") +
                     f" across {scopes} scope" + ("s" if scopes != 1 else "")) if scopes else "",
                    f"{self.screened_count} screened · {self.skipped_z} Z checks skipped" if self.screened_count else "",
                    live,
                    self.backend,
                )
                if v
            )
        )
        self.scope_var.set(FOLLOW if self.scope_key == FOLLOW else _scope_title(key))
        self.axis_combo.configure(values=[_axis_title(p, fields) for p in PROJECTIONS])
        self.axes_var.set(_axis_title(self.axes, fields))
        self.count_label.configure(text=f"{len(scope.frontier) if scope else 0} of {count} on frontier")
        distinct = (
            len({scope.points[k]["values"] for k in scope.frontier if k in scope.points}) if scope else 0
        )
        self.distinct_label.configure(
            text=f"{distinct} distinct 5D " + ("position" if distinct == 1 else "positions")
        )
        focus = self.focus_id if scope and self.focus_id in scope.points else ""
        ident = (focus or scope.latest) if scope else ""
        point = scope.points.get(ident, {}) if scope else {}
        self.pick_var.set(
            LATEST
            if not focus
            else next(
                (
                    f"{i} · {p.get('stage') or k[:10]}"
                    for i, (k, p) in enumerate(scope.points.items(), 1)
                    if k == ident
                ),
                LATEST,
            )
        )
        self.point_label.configure(text=point.get("label") or point.get("stage") or "Awaiting a candidate")
        tags = []
        if point:
            tags.append("On frontier" if ident in scope.frontier else "Dominated")
            if ident == scope.chosen:
                tags.append("Selected packet" if fit else "Selected ROM")
            elif ident == scope.incumbent:
                tags.append("Screening best" if fit else "Current best")
            if ident == scope.latest:
                tags.append("Latest")
            if point.get('guard_vetoes'):
                tags.append('Cue guard veto')
            if point.get('cue_48k'):
                first,past=point['cue_48k']
                tags.append(f'Reference cue {first/48000:.2f}–{past/48000:.2f} s')
        self.point_status.configure(text=" · ".join(tags) or " ")
        for i, val in enumerate(self.metric_labels):
            v = point.get("values")
            _, name, unit = fields[i]
            self.metric_names[i].configure(text=name)
            measure = (_value(i, v[i], fields) + (" " + unit if unit else "")) if v else "—"
            if i in point.get('missing_axes',()):
                measure='No reference evidence'
            if not fit and i == 3 and point.get("worst_cue_instrument"):
                measure += f" · #{point['worst_cue_instrument']}"
            val.configure(text=measure)
        used = point.get("bytes")
        size_unit = "packet bytes" if fit else "B"
        self.bytes_label.configure(text=f"{used:,} {size_unit}  ·  {ident[:8]}" if isinstance(used, (int, float)) else " ")
        self._draw_profile(scope)

    def _draw_profile(self, scope):
        """Plot each candidate's residuals on five linear, zero-anchored spokes."""
        c = self.profile
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 40 or h < 50:
            return
        fields = self._fields()
        key, _ = self._current()
        best_id = (scope.chosen or scope.incumbent) if scope else ""
        best = scope.points.get(best_id) if scope else None
        if best is None:
            best_label = "Awaiting best"
        elif key.startswith("fit:"):
            best_label = "Screening best"
        elif key.startswith("sample:"):
            best_label = "Local best"
        else:
            best_label = "Current best"
        title = c.create_text(6, 5, text="Residuals", anchor="nw", fill=TEXT, font=("Segoe UI", 13, "bold"))
        legend = c.create_text(w-7, 15, text=best_label, anchor="e",
                               fill=VIOLET if best else MUTED, font=("Segoe UI", 9, "bold"))
        legend_left = c.bbox(legend)[0]
        if best:
            c.create_line(legend_left-22, 15, legend_left-5, 15, fill=VIOLET, width=2.8)
            legend_left -= 22
        trials = c.create_text(legend_left-13, 15, text="Other trials", anchor="e",
                               fill=MUTED, font=("Segoe UI", 9))
        trials_left = c.bbox(trials)[0]
        if trials_left - 20 > c.bbox(title)[2]:
            c.create_line(trials_left-17, 15, trials_left-4, 15, fill=DIM_POINT, width=1)
        else:
            c.delete(trials)

        top, bottom = 49, h - 46
        directions = RADAR_DIRECTIONS
        radius = max(1., min((w - 70) / (2 * directions[1][0]), (bottom - top) / (1 + directions[2][1])))
        cx = w / 2
        cy = (top + bottom) / 2 + (1 - directions[2][1]) * radius / 2
        perimeter = radar_outline(cx, cy, radius, [1.] * 5)
        maxima = [limits[1] for limits in scope.bounds] if scope and scope.points else [0.] * 5

        def shape(values):
            return radar_outline(cx, cy, radius, scope.residual_radii(values))

        c.create_line(*perimeter, fill="#425067", width=1.1, tags="star-grid")
        for i, ((x,y), (dx,dy)) in enumerate(zip(perimeter,directions)):
            c.create_line(cx, cy, x, y, fill="#334155", width=1)
            for fraction in (.5, 1.):
                tx, ty = cx+(x-cx)*fraction, cy+(y-cy)*fraction
                c.create_line(tx-2*dy, ty+2*dx, tx+2*dy, ty-2*dx, fill=AXIS_COLORS[i])
            lx = min(w-32, max(32, x + 12*dx))
            ly = y+13*dy
            c.create_text(lx, ly, text=fields[i][0], fill=AXIS_COLORS[i],
                          font=("Segoe UI", 9, "bold"), tags="star-axis")
            if scope and scope.points and h>=230:
                c.create_text(lx, ly+(12 if dy>=0 else -12), text=_value(i,maxima[i],fields),
                              fill=MUTED, font=("Consolas", 8), tags="star-limit")
        if scope and scope.points:
            # Identical measurements share one outline. On long searches,
            # sample distinct shapes while retaining the latest and inspected.
            distinct = list(dict.fromkeys(point["values"] for point in scope.points.values()))
            if len(distinct) > 128:
                c.itemconfigure(trials, text="Trial sample")
            traces = dict.fromkeys(_sample_evenly(distinct, 128))
            traces[scope.points[scope.latest]["values"]] = None
            inspected = scope.points.get(self.focus_id)
            if inspected:
                traces.pop(inspected["values"], None)
            if best:
                traces.pop(best["values"], None)
            for values in traces:
                c.create_line(*shape(values), fill=DIM_POINT, width=1, tags="star-residual")
            if inspected and (best is None or inspected["values"] != best["values"]):
                c.create_line(*shape(inspected["values"]), fill=AMBER, width=1.4, dash=(3, 3), tags="star-residual")
            if best:
                outline = shape(best["values"])
                c.create_line(*outline, fill=PANEL, width=5.5, joinstyle="round")
                c.create_line(*outline, fill=VIOLET, width=2.8, joinstyle="round", tags="star-best")
                for x, y in outline[:-1]:
                    c.create_oval(x-2, y-2, x+2, y+2, outline="", fill=VIOLET)
                if not any(best["values"]):
                    c.create_oval(cx-6, cy-6, cx+6, cy+6, outline=VIOLET, width=2)
        c.create_oval(cx-3.5, cy-3.5, cx+3.5, cy+3.5, outline=PANEL, width=1.2,
                      fill=MINT, tags="star-zero")
        c.create_text(w/2, h-9, text="Center = zero error   ·   Tips = worst observed",
                      fill=MUTED, font=("Segoe UI", 9))

    def _plot(self, scope):
        c = self.canvas
        c.delete("all")
        self._hit = []
        self._mini_areas = []
        w, h = c.winfo_width(), c.winfo_height()
        if w < 16 or h < 16:
            return
        mini_h = max(82, min(136, h * 0.23))
        main_h = h - mini_h
        fields = self._fields()
        c.create_text(15, 11, text="3D PROJECTION", fill=MUTED, font=("Consolas", 9, "bold"), anchor="nw")
        scale = "Breaks expand the measured ranges" if scope and any(scope.expanded(a) for a in self.axes) else "Linear axes from zero"
        c.create_text(
            15, 31, text=_axis_title(self.axes, fields), fill=TEXT, font=("Segoe UI", 13, "bold"), anchor="nw"
        )
        if not scope or not scope.points:
            c.create_text(
                w / 2,
                main_h / 2 - 12,
                text="Waiting for the first measured candidate",
                fill=MUTED,
                font=("Segoe UI", 14),
                width=w - 40,
                justify="center",
            )
            c.create_text(
                w / 2,
                main_h / 2 + 17,
                text="The converter publishes points after all five errors are available.",
                fill=SUBTLE,
                font=("Segoe UI", 10),
                width=w - 45,
                justify="center",
            )
        else:
            self._diagram(scope, self.axes, (0, 47, w, main_h - 25), self.yaw, self.pitch, large=True)
        c.create_text(
            13,
            main_h - 15,
            text=f"{scale} · Frontier links follow {fields[self.axes[0]][0]}",
            anchor="w",
            fill=SUBTLE,
            font=("Segoe UI", 9),
        )
        c.create_line(0, main_h, w, main_h, fill=BORDER)
        c.create_line(w / 2, main_h, w / 2, h, fill=BORDER)
        alternatives = sorted(
            (p for p in PROJECTIONS if p != self.axes), key=lambda p: len(set(p) & set(self.axes))
        )[:2]
        for index, axes in enumerate(alternatives):
            x = w * index / 2
            self._mini_areas.append((x, main_h, x + w / 2, h, axes))
            c.create_text(
                x + 12,
                main_h + 8,
                text=_axis_title(axes, fields),
                anchor="nw",
                fill=MUTED,
                font=("Consolas", 9, "bold"),
            )
            if scope and scope.points:
                self._diagram(
                    scope,
                    axes,
                    (x + 8, main_h + 23, x + w / 2 - 8, h - 7),
                    self.yaw + (0.34 if index == 0 else -0.36),
                    self.pitch,
                    large=False,
                )

    def _diagram(self, scope, axes, bounds, yaw, pitch, *, large):
        c = self.canvas
        fields = self._fields()
        x0, y0, x1, y1 = bounds
        padx = min(49, (x1 - x0) * 0.11) if large else 6
        pady = 13 if large else 1
        camera = _Camera(
            (x0 + padx, y0 + pady, x1 - padx, y1 - pady), yaw, pitch, self.zoom if large else 0.97
        )

        def path(lines, color, width=1, **kwargs):
            xy = [v for position in lines for v in camera(position)[:2]]
            if len(xy) >= 4:
                c.create_line(*xy, fill=color, width=width, **kwargs)

        divisions = 5 if large else 3
        for n in range(divisions + 1):
            t = n / divisions
            for a in ([(0, 0, t), (1, 0, t)], [(t, 0, 0), (t, 0, 1)]):
                path(a, "#263c4c" if n in (0, divisions) else "#1c2a3b")
            if large:
                for a in (
                    [(0, t, 0), (0, t, 1)],
                    [(0, 0, t), (0, 1, t)],
                    [(t, 0, 0), (t, 1, 0)],
                    [(0, t, 0), (1, t, 0)],
                ):
                    path(a, "#1a2737")
        unit_axes = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        ox, oy, _ = camera((0, 0, 0))
        for end, axis in zip(unit_axes, axes):
            path([(0, 0, 0), end], AXIS_COLORS[axis], 1.4 if large else 1)
            if large:
                px, py, _ = camera(end)
                if scope.expanded(axis):
                    dx, dy = px - ox, py - oy
                    length = math.hypot(dx, dy)
                    if length > 1:
                        for t in (.30, .32):
                            x, y = ox + dx*t, oy + dy*t
                            tx, ty = 3*(dx-dy)/length, 3*(dx+dy)/length
                            c.create_line(x-tx, y-ty, x+tx, y+ty, fill=AXIS_COLORS[axis], width=1.4)
                tail = (
                    min(x1 - 34, max(x0 + 35, px)),
                    min(y1 - 4, max(y0 + 5, py - 7 if py < oy else py + 9)),
                )
                text = fields[axis][0] + " " + _value(axis, scope.bounds[axis][1], fields)
                c.create_text(*tail, text=text, fill=AXIS_COLORS[axis], font=("Consolas", 8, "bold"))
        focus = self.focus_id if self.focus_id in scope.points else scope.latest
        # Drawing is bounded; the exact frontier and every measurement stay inspectable.
        shown = _sample_evenly(scope.order, 125 if large else 25)
        front = _sample_evenly(scope.ordered_frontier(axes[0]), 110 if large else 35)
        branches = (
            _sample_evenly(list(scope.parents.values()), 36 if large else 12)
            if self.trail_var.get()
            else []
        )
        kept = dict.fromkeys(
            [
                *shown,
                *front,
                scope.latest,
                scope.chosen,
                focus,
                *(k for b in branches for k in (b["parent"], b["child"])),
            ]
        )
        coords = {}
        for k in kept:
            if k in scope.points:
                position = scope.coordinates(scope.points[k])
                coords[k] = tuple(position[a] for a in axes)
        if self.trail_var.get() and len(shown) > 1:
            path([coords[k] for k in shown], "#4c4666" if large else "#37334e", 1, dash=(3, 4))
        if large:
            for k in _sample_evenly(front, 20):
                x, y, z = coords[k]
                path([(x, 0, z), (x, y, z)], "#294246")
                a, b, _ = camera((x, 0, z))
                c.create_oval(a - 2, b - 1, a + 2, b + 1, outline="", fill="#527f76")
        if len(front) > 1:
            trace = [coords[k] for k in front]
            for color, width in (("#173f42", 7), ("#2d766c", 3), (MINT, 1.4)):
                path(trace, color, width if large else max(1, width * 0.5), joinstyle="round")
        for b in branches:
            if b["parent"] in coords and b["child"] in coords:
                path(
                    [coords[b["parent"]], coords[b["child"]]],
                    "#e89da4",
                    1.8 if large else 1,
                    arrow="last",
                    arrowshape=(8, 9, 3) if large else (3, 4, 1),
                    tags="edit",
                )
        placed = sorted(((camera(p), k) for k, p in coords.items()), key=lambda row: row[0][2])
        for (x, y, _), k in placed:
            is_front = k in scope.frontier
            size = (4 if is_front else 2.6) if large else (2.1 if is_front else 1.3)
            if is_front and large:
                c.create_oval(x - 7, y - 7, x + 7, y + 7, fill="#18433f", outline="")
            c.create_oval(
                x - size, y - size, x + size, y + size, fill=MINT if is_front else DIM_POINT, outline=""
            )
            if large:
                self._hit.append((x, y, k))
        if large:
            for k, color, radius in (
                (scope.latest, AMBER, 8.5),
                (scope.chosen, VIOLET, 10.5),
                (self.focus_id, TEXT, 13),
            ):
                if k not in coords:
                    continue
                x, y, _ = camera(coords[k])
                if color == VIOLET:
                    c.create_polygon(
                        x,
                        y - radius,
                        x + radius,
                        y,
                        x,
                        y + radius,
                        x - radius,
                        y,
                        outline=color,
                        fill="",
                        width=2,
                    )
                else:
                    c.create_oval(x - radius, y - radius, x + radius, y + radius, outline=color, width=1.5)
        radius = 5 if large else 2.5
        c.create_polygon(ox, oy-radius, ox+radius, oy, ox, oy+radius, ox-radius, oy,
                         fill=PLOT, outline=TEXT, width=1.5, tags="zero-target")
        if large:
            c.create_text(ox, oy+12, text="PERFECT  ·  0", fill=TEXT, font=("Consolas", 9, "bold"),
                          tags="zero-label")
        else:
            c.create_text(ox+7, oy, text="0", anchor="w", fill=TEXT, font=("Consolas", 8),
                          tags="zero-label")

    def _reset_camera(self):
        self.yaw, self.pitch, self.zoom = DEFAULT_CAMERA
        self._changed()

    def _press(self, e):
        self.canvas.focus_set()
        self._drag = (e.x, e.y, self.yaw, self.pitch)

    def _move(self, e):
        if not self._drag:
            return
        x, y, yaw, pitch = self._drag
        if abs(e.x - x) + abs(e.y - y) > 3:
            self.auto_var.set(False)
            self.yaw = yaw + (e.x - x) * 0.009
            self.pitch = max(-1.15, min(1.15, pitch - (e.y - y) * 0.008))
            self._changed()

    def _release(self, e):
        if not self._drag:
            return
        x, y, _, _ = self._drag
        self._drag = None
        if abs(x - e.x) + abs(y - e.y) > 4:
            return
        for x0, y0, x1, y1, axes in self._mini_areas:
            if x0 <= e.x <= x1 and y0 <= e.y <= y1:
                self.axes = axes
                self._changed()
                return
        if self._hit:
            x, y, k = min(self._hit, key=lambda p: (p[0] - e.x) ** 2 + (p[1] - e.y) ** 2)
            if math.hypot(x - e.x, y - e.y) <= 12:
                self.focus_id = k
                if self.scope_key == FOLLOW:
                    self.scope_key = self.latest_scope
                self._changed()

    def _wheel(self, e):
        self.zoom = max(0.55, min(1.25, self.zoom * (1.09 if e.delta > 0 else 1 / 1.09)))
        self._changed()
        return "break"

    def _key(self, e):
        actions = {"Left": (-0.12, 0), "Right": (0.12, 0), "Up": (0, 0.1), "Down": (0, -0.1)}
        if e.keysym in actions:
            a, b = actions[e.keysym]
            self.auto_var.set(False)
            self.yaw += a
            self.pitch = max(-1.15, min(1.15, self.pitch + b))
            self._changed()
        elif e.keysym == "Home":
            self._reset_camera()
        elif e.keysym == "space":
            self.auto_var.set(not self.auto_var.get())
            self._changed()
        else:
            return
        return "break"


def _replay_events(archive):
    """Replay the measured frontier and the decisions known at each measurement."""
    from .pareto_space import dominates

    fronts = {}
    branches = {branch["child"]: branch for branch in archive.get("branches", ())}
    decisions = {}
    for change in archive.get("incumbent_history", ()):
        decisions.setdefault(change["after"], {})[change["scope"]] = change["incumbent"]
    screens = {}
    for trial in archive.get("screened", ()):
        screens.setdefault(trial["after"], []).append(trial)
    for index, row in enumerate(archive["points"], 1):
        key = row["scope"]
        vector = tuple(row["values"])
        if key.startswith(("sample:", "fit:")):
            vector += (row["bytes"],)
        front = fronts.setdefault(key, {})
        if not any(dominates(other, vector) for other in front.values()):
            for ident in [k for k, v in front.items() if dominates(vector, v)]:
                del front[ident]
            front[row["id"]] = vector
        event = dict(row, frontier=list(front))
        if key == "song" and row["id"] in branches:
            event["branch"] = branches[row["id"]]
        sequence = row.get("sequence", index)
        if sequence in decisions:
            event["incumbents"] = decisions[sequence]
        yield event
        for trial in screens.get(sequence, ()):
            yield {"screened_trial": trial}


def main():
    """Open a completed cartridge report, optionally replaying its real measurements."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Saved cartridge JSON report or Pareto archive")
    parser.add_argument(
        "--replay-ms",
        type=int,
        default=0,
        metavar="MS",
        help="Replay measured candidates at this interval (zero opens the finished map)",
    )
    args = parser.parse_args()
    if args.replay_ms < 0:
        parser.error("--replay-ms must be nonnegative")
    try:
        data = json.loads(args.report.read_bytes())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    archive = data.get("pareto_search", data) if isinstance(data, dict) else {}
    if not isinstance(archive, dict) or "points" not in archive or "frontiers" not in archive:
        parser.error("This report does not contain a measured Pareto search.")

    root = tk.Tk()
    root.withdraw()
    ttk.Style(root).theme_use("clam")
    view = ParetoView(root)
    view.show()
    view.window.title(f"MOD Magic · {args.report.stem} · Pareto search")
    view.window.protocol("WM_DELETE_WINDOW", root.destroy)
    view.window.bind("<Escape>", lambda _e: root.destroy())

    if args.replay_ms:
        view.replay(archive, args.replay_ms)
    else:
        view.update_state(archive)
        view.finish("Recorded search")
    root.mainloop()


if __name__ == "__main__":
    main()

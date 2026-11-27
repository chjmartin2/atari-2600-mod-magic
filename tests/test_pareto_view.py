"""The live projection displays engine decisions and the measurements behind them."""

from itertools import product
import math
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk
import unittest

from modmagic.pareto_view import FIT_AXES, FOLLOW, PRIMARY, PROJECTIONS, ParetoView, _Camera, _Scope, _replay_events


def point(ident, scope, values, size=1300):
    return dict(id=ident, scope=scope, stage="Trial " + ident, values=values, bytes=size)


class TestMeasuredReplay(unittest.TestCase):
    def test_finished_sample_pass_cannot_pin_the_export_incumbent(self):
        from modmagic.encode_workflow import FIT_MIX_SCOPE, _sample_pass_event
        view=ParetoView(None)
        fitted=point("fitted","song",[.1]*5)
        export=point("export","song",[.2]*5)
        view.update_state(_sample_pass_event(dict(points=[fitted],frontiers={'song':['fitted']},
                                                  incumbents={'song':'fitted'},selected='fitted')))
        view.update_state(export)
        view.update_state(dict(scope='song',incumbent='export'))
        self.assertEqual(view._current()[0],'song')
        self.assertEqual(view.scopes[FIT_MIX_SCOPE].chosen,'fitted')
        self.assertEqual(view.scopes[FIT_MIX_SCOPE].frontier,{'fitted'})
        self.assertFalse(view.scopes['song'].chosen)
        self.assertEqual(view.scopes['song'].incumbent,'export')

    def test_single_zero_corner_stays_lowest_for_entire_orbit_and_zoom(self):
        scope = _Scope()
        scope.put(point("a","song",[25,18,1.32,3.7,.014]))
        scope.put(point("b","song",[26,19,1.33,3.5,.013]))
        self.assertEqual(scope.coordinates({"values": [0]*5}), (0.,)*5)
        for axis in range(5):
            self.assertGreater(scope.coordinate(axis, scope.bounds[axis][0]), 0.)
            self.assertLess(scope.coordinate(axis, scope.bounds[axis][0]), 1.)
        points = [p for p in product((0., .32, 1.), repeat=3) if p != (0.,0.,0.)]
        for yaw, pitch, zoom in product(range(0,360,7), (-1.15,0.,1.15), (.55,1.,1.25)):
            bounds = (10,18,340,217)
            camera = _Camera(bounds,math.radians(yaw),pitch,zoom)
            ox, oy, _ = camera((0,0,0))
            self.assertTrue(bounds[0] < ox < bounds[2] and bounds[1] < oy <= bounds[3])
            for p in points:
                self.assertLess(camera(p)[1], oy)

    def test_history_keeps_scope_specific_dominance_and_edit_lineage(self):
        first = point("a", "song", [1, 1, 1, 1, 0.1])
        worse = point("b", "song", [2, 2, 2, 2, 0.2], 1000)
        archive = dict(
            points=[first, worse, dict(first, scope="sample:3"), dict(worse, scope="sample:3")],
            branches=[dict(parent="a", child="b", axis=3, instrument=3, edit="Gain")],
        )
        replay = list(_replay_events(archive))
        self.assertEqual([r["frontier"] for r in replay], [["a"], ["a"], ["a"], ["a", "b"]])
        self.assertEqual(replay[1]["branch"]["parent"], "a")
        self.assertNotIn("branch", replay[3])
        fit_replay=list(_replay_events(dict(points=[dict(first,scope="fit:3"),dict(worse,scope="fit:3")])))
        self.assertEqual(fit_replay[-1]["frontier"], ["a","b"])

    def test_replay_uses_only_decisions_made_by_that_measurement(self):
        first = point("a", "song", [1] * 5)
        alternative = point("b", "song", [2] * 5)
        sample = point("s", "sample:1", [3] * 5)
        archive = dict(points=[first, alternative, sample], selected="b",
                       incumbents={"song": "b", "sample:1": "s"}, incumbent_history=[
                           dict(after=1, scope="song", incumbent="a"),
                           dict(after=3, scope="sample:1", incumbent="s"),
                           dict(after=3, scope="song", incumbent="b")])
        view = ParetoView(None)
        events = iter(_replay_events(archive))
        view.update_state(next(events))
        self.assertEqual(view.scopes["song"].incumbent, "a")
        view.update_state(next(events))
        self.assertEqual(view.scopes["song"].incumbent, "a")
        view.update_state(next(events))
        self.assertEqual(view.scopes["song"].incumbent, "b")
        self.assertEqual(view._current()[0], "sample:1")
        self.assertEqual(view.scopes["sample:1"].incumbent, "s")
        self.assertFalse(view.scopes["song"].chosen)


class TestLiveProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as error:
            raise unittest.SkipTest(f"No Tk display: {error}") from error
        cls.root.withdraw()
        ttk.Style(cls.root).theme_use("clam")

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        self.view = ParetoView(self.root)
        self.assertIsNone(self.view.window)
        self.view.show()
        self.view.auto_var.set(False)
        self.flush()

    def tearDown(self):
        self.view.close()
        self.view.window.destroy()
        self.root.update_idletasks()

    def flush(self):
        done = tk.BooleanVar(self.root, False)
        self.root.after(65, done.set, True)
        self.root.wait_variable(done)

    def test_empty_window_and_hidden_ingestion(self):
        view = self.view
        self.assertTrue(view.window.winfo_viewable())
        self.assertEqual(view._hit, [])
        self.assertEqual(view.count_label.cget("text"), "0 of 0 on frontier")
        view.show_progress("Scoring a full render")
        self.flush()
        self.assertEqual(view.run_label.cget("text"), "Scoring a full render")
        view.close()
        view.update_state(dict(point("a", "song", [0] * 5), frontier=["a"]))
        self.assertIsNone(view._draw_timer)
        view.show()
        self.flush()
        self.assertEqual(len(view._hit), 1)
        self.assertEqual(view.metric_labels[4].cget("text"), "0.000000")
        view.reset()
        self.flush()
        self.assertFalse(view.scopes)
        self.assertEqual(view._hit, [])

    def test_projection_preserves_hidden_axes_and_draws_measured_edit(self):
        view = self.view
        # B appears worse on all three primary axes. Its MAE in five dimensions improves.
        a = point("a", "song", [1, 2, 1, 1, 0.1])
        b = point("b", "song", [2, 1, 2, 2, 0.2])
        branch = dict(parent="a", child="b", axis=1, instrument=2, edit="Gain")
        view.update_state(dict(backend=dict(backend="CUDA", device="Test GPU", workers=2)))
        view.update_state(dict(a, frontier=["a"]))
        view.update_state(dict(b, frontier=["a", "b"], branch=branch))
        view.select_candidate("a")
        self.flush()
        self.assertEqual(view.scopes["song"].frontier, {"a", "b"})
        self.assertEqual(view.scopes["song"].chosen, "a")
        self.assertGreater(len(view.canvas.find_withtag("edit")), 0)
        self.assertEqual(view.count_label.cget("text"), "2 of 2 on frontier")
        self.assertIn("CUDA", view.scope_label.cget("text"))
        self.assertEqual(view.metric_labels[1].cget("text"), "1.000 PCM8")
        x, y, _ = next(p for p in view._hit if p[2] == "a")
        for event in ("<ButtonPress-1>", "<ButtonRelease-1>"):
            view.canvas.event_generate(event, x=round(x), y=round(y))
        self.flush()
        self.assertEqual(view.focus_id, "a")
        self.assertIn("Selected ROM", view.point_status.cget("text"))
        self.assertEqual(view.metric_labels[1].cget("text"), "2.000 PCM8")
        x0, y0, x1, y1, axes = view._mini_areas[0]
        for event in ("<ButtonPress-1>", "<ButtonRelease-1>"):
            view.canvas.event_generate(event, x=int((x0 + x1) / 2), y=int((y0 + y1) / 2))
        self.flush()
        self.assertEqual(view.axes, axes)
        self.assertNotEqual(view.axes, PRIMARY)
        last = view.yaw
        view.canvas.event_generate("<ButtonPress-1>", x=80, y=70)
        view.canvas.event_generate("<B1-Motion>", x=105, y=86)
        view.canvas.event_generate("<ButtonRelease-1>", x=105, y=86)
        self.assertNotEqual(view.yaw, last)

    def test_openmpt_packet_scope_shows_cue_and_live_counts_between_points(self):
        view=self.view
        view.update_state(dict(point("a","fit:5",[.1,.01,2.,3.,.001]),metric_set='openmpt48',
                               cue_48k=(48000,72000),frontier=['a']))
        status='Allocating ROM space (5/9) · budget trial 2 of up to 5 · Searching Trace selectors 128/512 blocks'
        view.show_progress(status)
        self.flush()
        self.assertEqual(view.run_label.cget('text'),status)
        self.assertIn('packet bytes',view.bytes_label.cget('text'))
        self.assertIn('1.00–1.50 s',view.point_status.cget('text'))
        self.assertIn('packet bytes',view.front_legend.cget('text'))
        self.assertEqual(view.metric_names[2].cget('text'),'Worst watched tonal loss')
        self.assertEqual(len(view.scopes['fit:5'].points),1)

    def test_wrapping_packet_status_keeps_chart_and_metrics_in_place(self):
        view=self.view
        def measure(key, stage, **tags):
            view.update_state(dict(point(key,'fit:1',[.1,.01,2.,3.,.001]),stage=stage,
                                   metric_set='openmpt48',frontier=[key],**tags))
            self.flush()
            return (view.profile.winfo_height(), view.point_status.winfo_rooty(),
                    view.metric_names[0].winfo_rooty())

        short=measure('a','traceflex 8-bit /1')
        short_height=view.point_status.winfo_reqheight()
        wrapped=measure('b','trace24 8-bit /1',cue_48k=(48000,72000),
                        incumbents={'fit:1':'b'},guard_vetoes=['tone'])
        self.assertGreater(view.point_status.winfo_reqheight(),short_height)
        self.assertEqual(wrapped,short)
        self.assertEqual(measure('c','traceflex 8-bit /1'),short)

    def test_follow_scope_and_reopen_final_report(self):
        view = self.view
        a = point("a", "song", [1] * 5)
        b = point("a", "sample:1", [2] * 5)
        view.update_state(dict(b, frontier=["a"]))
        self.flush()
        self.assertIn("bytes", view.front_legend.cget("text"))
        self.assertEqual(view.scope_key, FOLLOW)
        view.update_state(dict(points=[a, b], frontiers={"song": ["a"], "sample:1": ["a"]}, selected="a"))
        view.finish("Recorded search")
        self.flush()
        self.assertEqual(view._current()[0], "song")
        view._refresh_scopes()
        view.scope_var.set("Sample #1")
        view.scope_combo.event_generate("<<ComboboxSelected>>")
        self.flush()
        self.assertEqual(view._current()[0], "sample:1")
        self.assertEqual(view.metric_labels[0].cget("text"), "2.000 PCM8")
        self.assertEqual(view.run_label.cget("text"), "Recorded search")

    def test_target_in_all_projections_and_after_camera_interactions(self):
        view=self.view
        view.update_state(dict(point("a","song",[1,2,3,4,.1]), frontier=["a"]))
        view.update_state(dict(point("b","song",[2,3,4,5,.2]), frontier=["a"]))
        for axes in PROJECTIONS:
            view.axes_var.set("  /  ".join(("RMS","MAE","Level","Spectrum","Z")[a] for a in axes))
            view._change_axes(None)
            view._key(SimpleNamespace(keysym="Left"))
            view._key(SimpleNamespace(keysym="Down"))
            view._wheel(SimpleNamespace(delta=120))
            view._press(SimpleNamespace(x=50,y=50))
            view._move(SimpleNamespace(x=99,y=250))
            view._release(SimpleNamespace(x=99,y=250))
            self.flush()
            markers=view.canvas.find_withtag("zero-target")
            self.assertEqual(len(markers),3)
            target_y=view.canvas.coords(markers[0])[3]
            self.assertTrue(all(y < target_y for _,y,_ in view._hit))

    def test_stop_freezes_recorded_replay_and_invokes_live_owner(self):
        view=self.view
        a=point("a","song",[1]*5)
        b=point("b","song",[2]*5)
        view.replay(dict(points=[a,b],frontiers={"song":["a"]}),50)
        self.assertIsNotNone(view._replay_timer)
        view.stop_button.invoke()
        self.flush()
        self.assertFalse(view.auto_var.get())
        self.assertIsNone(view._draw_timer)
        self.assertIsNone(view._replay_timer)
        self.assertEqual(list(view.scopes["song"].points),["a"])
        self.assertEqual(view.run_label.cget("text"),"Replay stopped")
        calls=[]
        self.root.stop=lambda:calls.append("stop")
        try:
            view.stop_button.invoke()
            self.assertEqual(calls,["stop"])
        finally:
            del self.root.stop

    def test_fit_scope_uses_sample_measurements_in_every_projection(self):
        view = self.view
        view.update_state(dict(point("fit1","fit:6",[.78,.04,.17,.1,.03],81), frontier=["fit1"]))
        self.flush()
        self.assertIn("Fit screening · sample #6", view.scope_label.cget("text"))
        self.assertIn("packet bytes", view.bytes_label.cget("text"))
        self.assertIn("packet bytes", view.front_legend.cget("text"))
        self.assertEqual([m.cget("text") for m in view.metric_names],[name for _,name,_ in FIT_AXES])
        self.assertEqual(view.metric_labels[0].cget("text"),"0.780 dB")
        titles=[s[0] for s in FIT_AXES]
        for index,axes in enumerate(PROJECTIONS):
            view.axis_combo.current(index)
            view._change_axes(None)
            self.flush()
            expected="  /  ".join(titles[i] for i in axes)
            self.assertEqual(view.axes_var.get(),expected)
            canvas=[view.canvas.itemcget(k,"text") for k in view.canvas.find_all() if view.canvas.type(k)=="text"]
            self.assertIn(expected,canvas)
            self.assertNotIn("Zimtohrli"," ".join(canvas))
        profile=[view.profile.itemcget(k,"text") for k in view.profile.find_all() if view.profile.type(k)=="text"]
        self.assertTrue(all(name in profile for name in titles))
        view.update_state(dict(point("rom","song",[1]*5), frontier=["rom"]))
        self.flush()
        self.assertEqual(view.metric_names[-1].cget("text"),"Zimtohrli")
        view._refresh_scopes()
        view.scope_var.set("Whole song")
        view._change_scope(None)
        view.update_state(dict(point("fit2","fit:6",[1]*5), frontier=["fit1"]))
        self.flush()
        self.assertIn("3 measurements across 2 scopes",view.scope_label.cget("text"))
        self.assertIn("Now measuring Fit screening · sample #6",view.scope_label.cget("text"))


if __name__ == "__main__":
    unittest.main()

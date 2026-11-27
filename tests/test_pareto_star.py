"""The five-axis glyph shows residual size and the encoder's actual incumbent."""
import math
import tkinter as tk
from tkinter import ttk
import unittest

from modmagic.pareto_view import AXES, FIT_AXES, ParetoView


def observation(ident, values, scope="song"):
    return dict(id=ident, scope=scope, values=values, stage=ident, bytes=2000)


class TestResidualPolygon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as error:
            raise unittest.SkipTest(f"No Tk display: {error}")
        cls.root.withdraw()
        ttk.Style(cls.root).theme_use("clam")

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        self.open_map()

    def open_map(self):
        self.view = ParetoView(self.root)
        self.view.show()
        self.view.auto_var.set(False)
        self.flush()
        self.chart = self.view.profile

    def tearDown(self):
        self.close_map()

    def close_map(self):
        self.view.close()
        self.view.window.destroy()
        self.root.update_idletasks()

    def flush(self):
        self.root.update_idletasks()
        done = tk.BooleanVar(self.root, False)
        self.root.after(60, done.set, True)
        self.root.wait_variable(done)
        self.root.update_idletasks()

    def item(self, tag):
        items = self.chart.find_withtag(tag)
        self.assertEqual(len(items), 1, tag)
        return items[0]

    def vertices(self, item):
        coords = self.chart.coords(item)
        pairs = list(zip(coords[::2], coords[1::2]))
        self.assertEqual(len(pairs), 6)
        self.assertEqual(pairs[0], pairs[-1])
        return pairs[:-1]

    def center(self):
        marker = self.item("star-zero")
        self.assertEqual(self.chart.type(marker), "oval")
        self.assertTrue(self.chart.itemcget(marker, "fill"))
        x0, y0, x1, y1 = self.chart.coords(marker)
        return (x0 + x1) / 2, (y0 + y1) / 2

    def test_adjacent_spokes_and_linear_residuals_with_nonzero_observed_floor(self):
        worst = [24.0, 16.0, 4.0, 6.0, .032]
        fractions = [.05, .2, .4, .7, .9]
        measured = [f * value for f, value in zip(fractions, worst)]
        self.view.update_state(dict(points=[observation("outer", worst), observation("best", measured)],
                                    selected="best"))
        self.flush()
        outer = self.vertices(self.item("star-grid"))
        best = self.vertices(self.item("star-best"))
        center = self.center()
        radii = [math.dist(center, xy) for xy in outer]
        self.assertLess(max(radii) - min(radii), 1.)
        # Each edge advances by one spoke around the perimeter.
        for i, (x, y) in enumerate(outer):
            nx, ny = outer[(i+1) % 5]
            dx, dy = x-center[0], y-center[1]
            cosine = (dx*(nx-center[0]) + dy*(ny-center[1])) / (radii[i]*radii[(i+1) % 5])
            self.assertAlmostEqual(cosine, math.cos(math.radians(72)), delta=.015)
        for (x, y), (ox, oy), f in zip(best, outer, fractions):
            self.assertAlmostEqual(x, center[0]+f*(ox-center[0]), delta=.5)
            self.assertAlmostEqual(y, center[1]+f*(oy-center[1]), delta=.5)
        residuals = self.chart.find_withtag("star-residual")
        self.assertTrue(any(self.vertices(item) == outer for item in residuals))
        self.assertEqual(self.chart.itemcget(self.item("star-best"), "dash"), "")
        self.assertNotIn(self.chart.itemcget(self.item("star-best"), "fill"),
                         {self.chart.itemcget(item, "fill") for item in residuals})
        self.assertGreater(float(self.chart.itemcget(self.item("star-best"), "width")),
                           max(float(self.chart.itemcget(item, "width")) for item in residuals))

    def test_inspection_and_latest_sample_do_not_change_incumbent(self):
        view = self.view
        view.update_state(observation("A", [6., 8., 2., 2., .05]))
        view.update_state(dict(scope="song", incumbent="A"))
        view.update_state(observation("B", [8., 6., 3., 1., .06]))
        self.flush()
        original = self.chart.coords(self.item("star-best"))
        view._refresh_picks()
        view.pick_var.set(next(name for name, ident in view.pick_names.items() if ident == "B"))
        view._change_pick(None)
        self.flush()
        self.assertEqual(view.focus_id, "B")
        self.assertEqual(self.chart.coords(self.item("star-best")), original)
        view.update_state(dict(scope="song", incumbent="B"))
        self.flush()
        self.assertNotEqual(self.chart.coords(self.item("star-best")), original)
        view.update_state(observation("packet", [.2, .3, .4, .1, 0.], "fit:6"))
        view.update_state(dict(scope="fit:6", incumbent="packet"))
        view._refresh_scopes()
        view.scope_var.set(next(name for name, key in view.scope_names.items() if key == "fit:6"))
        view._change_scope(None)
        self.flush()
        self.assertEqual({self.chart.itemcget(k, "text") for k in self.chart.find_withtag("star-axis")},
                         {a[0] for a in FIT_AXES})
        # An axis on which every residual is zero stays at the filled center.
        self.assertIn(self.center(), self.vertices(self.item("star-best")))
        view.scope_var.set("Whole song")
        view._change_scope(None)
        self.flush()
        self.assertEqual({self.chart.itemcget(k, "text") for k in self.chart.find_withtag("star-axis")},
                         {a[0] for a in AXES})
        self.assertNotEqual(self.chart.coords(self.item("star-best")), original)

    def test_size_and_axis_labels_remain_visible_at_compact_window_size(self):
        self.view.update_state(dict(points=[observation("A", [0.]*5)], selected="A"))
        for size in ("1180x810", "800x620"):
            self.view.window.geometry(size)
            self.flush()
            w, h = self.chart.winfo_width(), self.chart.winfo_height()
            self.assertGreaterEqual(h, 200)
            self.assertGreaterEqual(w, 320)
            self.assertLessEqual(self.chart.winfo_rooty()+h,
                                 self.view.window.winfo_rooty()+self.view.window.winfo_height())
            labels = self.chart.find_withtag("star-axis")
            self.assertEqual(len(labels), 5)
            for item in labels:
                left, top, right, bottom = self.chart.bbox(item)
                self.assertTrue(0 <= left < right <= w and 0 <= top < bottom <= h,
                                (size, self.chart.itemcget(item, "text"), self.chart.bbox(item), (w,h)))
            for xy in self.vertices(self.item("star-best")):
                self.assertEqual(xy, self.center())

    def test_high_dpi_pins_chart_and_scrolls_all_fields_into_view(self):
        previous = self.root.tk.call("tk", "scaling")
        self.addCleanup(self.root.tk.call, "tk", "scaling", previous)
        self.close_map()
        self.root.tk.call("tk", "scaling", 1.66)
        self.open_map()
        measurement = observation("selected", [28.022, 19.154, 1.642, 3.824, .014255])
        measurement["stage"] = "Pareto neighbour · sample 4 · local minimum"
        self.view.update_state(dict(points=[measurement], selected="selected"))
        self.view.window.geometry("800x620")
        self.flush()
        self.root.update_idletasks()
        self.assert_toolbar_fits(wrapped=True)
        viewport = self.view.count_label.master.master
        scrollbar = next(w for w in viewport.master.winfo_children() if isinstance(w, ttk.Scrollbar))
        self.assertTrue(scrollbar.winfo_ismapped())
        self.assertGreaterEqual(self.chart.winfo_height(), 200)
        self.assertGreaterEqual(self.chart.winfo_width(), 320)
        self.assertEqual(len(self.chart.find_withtag("star-axis")), 5)
        star_position = self.chart.winfo_rooty()
        self.view.count_label.event_generate("<MouseWheel>", delta=-120)
        self.assertGreater(viewport.yview()[0], 0.)
        viewport.yview_moveto(1.)
        self.root.update_idletasks()
        last = self.view.bytes_label
        self.assertLessEqual(last.winfo_rooty() + last.winfo_height(),
                             viewport.winfo_rooty() + viewport.winfo_height())
        self.assertEqual(self.chart.winfo_rooty(), star_position)
        for value in self.view.metric_labels:
            self.assertEqual(value.winfo_width(), value.winfo_reqwidth())
        self.view.window.geometry("1180x810")
        self.flush()
        self.root.update_idletasks()
        self.assert_toolbar_fits(wrapped=False)
        self.assertFalse(scrollbar.winfo_ismapped())
        self.assertEqual(viewport.yview(), (0.0, 1.0))

    def assert_toolbar_fits(self, wrapped):
        actions = self.view.stop_button.master
        controls = actions.master
        action_widgets = actions.winfo_children()
        self.assertEqual({w.cget("text") for w in action_widgets}, {"Stop", "Reset view", "Orbit", "Search path"})
        self.assertEqual(actions.grid_info()["row"], int(wrapped))
        for w in [self.view.scope_combo, self.view.axis_combo, *action_widgets]:
            self.assertTrue(w.winfo_ismapped())
            self.assertGreaterEqual(w.winfo_width(), w.winfo_reqwidth())
            self.assertGreaterEqual(w.winfo_rootx(), controls.winfo_rootx())
            self.assertLessEqual(w.winfo_rootx() + w.winfo_width(),
                                 controls.winfo_rootx() + controls.winfo_width())
            self.assertLessEqual(w.winfo_rooty() + w.winfo_height(),
                                 controls.winfo_rooty() + controls.winfo_height())

    def test_archive_with_no_recorded_instrument_winner_shows_only_residuals(self):
        scope = "sample:4"
        rows = [observation("A", [6., 8., 2., 2., .05], scope),
                observation("B", [8., 6., 3., 1., .06], scope)]
        self.view.update_state(dict(points=rows, frontiers={scope:["A","B"]}))
        self.flush()
        self.assertFalse(self.chart.find_withtag("star-best"))
        self.assertEqual(len(self.chart.find_withtag("star-residual")), 2)
        self.view.update_state(dict(points=rows, incumbents={scope:"B"}))
        self.flush()
        self.assertEqual(len(self.chart.find_withtag("star-best")), 1)


if __name__ == "__main__":
    unittest.main()

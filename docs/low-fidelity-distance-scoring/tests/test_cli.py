"""Exercise the shipped entry point on ordinary recordings in a separate working directory."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np


RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "compare_pcm.py"


class AudioComparison(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        t = np.arange(16000) / 16000
        self.signal = np.sin(2 * np.pi * 330 * t) * (0.3 + 0.1 * np.cos(2 * np.pi * 4 * t))
        for name, gain in (("source", 1), ("quiet", 0.4), ("identical", 1), ("later", 0.65)):
            self.wav(name, self.signal * gain)

    def wav(self, name, samples):
        with wave.open(str(self.folder / (name + ".wav")), "wb") as sink:
            sink.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            sink.writeframes(np.rint(samples * 32768).astype("<i2").tobytes())

    def invoke(self, *args):
        return subprocess.run([sys.executable, "-B", str(RUNNER), *args], cwd=self.folder,
                              capture_output=True, text=True, encoding="utf-8")

    def test_one_output_is_a_measurement(self):
        run = self.invoke("source.wav", "identical.wav")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertIsNone(report["selected_index"])
        self.assertEqual(report["candidates"][0]["values"], [0.] * 5)
        self.assertEqual(report["candidates"][0]["presence"], 0.)

    def test_batch_keeps_original_watch_and_records_order(self):
        run = self.invoke("source.wav", "--anchor", "quiet.wav", "identical.wav", "later.wav",
                          "--format", "text", "--output", "comparison.json")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads((self.folder / "comparison.json").read_bytes())
        self.assertEqual(report["selected_path"], "identical.wav")
        self.assertIn("Selected [1]", run.stdout)
        self.assertEqual(report["five_axis_frontier"], [1])
        self.assertEqual([d["quality_decision"] for d in report["decisions"]],
                         ["challenger_improves", "keep_anchor"])
        self.assertEqual([d["incumbent_index"] for d in report["decisions"]], [0, 1])
        self.assertEqual(len({r["watch_seed_pcm8_sha256"] for r in report["candidates"]}), 1)

    def test_legacy_pair_and_exact_tie(self):
        samples = np.rint(128 * self.signal).astype("int8")
        np.save(self.folder / "clip.npy", samples)
        run = self.invoke("clip.npy", "clip.npy", "clip.npy", "--rate", "15734.26", "--dac", "dual", "--dither")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["quality_decision"], "quality_tie")
        self.assertEqual(report["selected_index"], 0)
        self.assertEqual(report["incumbent"], report["trial"])

    def test_guard_can_veto_a_five_axis_improvement(self):
        t = np.arange(32000) / 16000
        original = 48 * np.sin(2 * np.pi * 220 * t) + (t >= 1) * 9 * np.sin(2 * np.pi * 675 * t)
        np.save(self.folder / "original.npy", np.rint(original).astype("int8"))
        for step in (16, 8, 4):
            pcm = (np.rint(original / step) * step).astype("int8")
            np.save(self.folder / f"q{step}.npy", pcm)
        (self.folder / "cues.json").write_text('{"1":[[16000,32000]]}')
        run = self.invoke("original.npy", "q16.npy", "q8.npy", "q4.npy", "--rate", "16000",
                          "--cues", "cues.json", "--protect", "1")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["selected_path"], "q8.npy")
        final = report["decisions"][-1]
        self.assertTrue(all(delta < 0 for delta in final["delta"]))
        self.assertTrue(final["presence_preserved"])
        self.assertEqual(final["detail_veto"]["role"], "attack")

    def test_mismatched_duration_writes_no_partial_result(self):
        self.wav("short", self.signal[:-1])
        output = self.folder / "comparison.json"
        output.write_text("previous report", encoding="utf-8")
        run = self.invoke("source.wav", "quiet.wav", "short.wav", "--output", str(output))
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("duration", run.stderr)
        self.assertEqual(output.read_text(), "previous report")


if __name__ == "__main__":
    unittest.main()

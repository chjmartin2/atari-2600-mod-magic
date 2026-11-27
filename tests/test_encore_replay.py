"""Encore placement helper regressions."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from modmagic.encore_arm import placement


class EncoreReplayTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Windows console exit code')
    def test_interrupted_trace_restarts_without_a_console_or_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory)/'interrupted'
            script = (
                "import ctypes, pathlib, sys; k=ctypes.windll.kernel32; "
                "assert not k.GetConsoleWindow(); p=pathlib.Path(sys.argv[1]); "
                "first=not p.exists(); p.touch(); "
                "print('partial' if first else 'complete',flush=True); "
                "k.ExitProcess(0xc000013a if first else 0)"
            )
            self.assertEqual(placement.replay_output([sys.executable,'-c',script,str(marker)]).strip(),'complete')

    def test_deep_placement_derives_first_access_and_shared_groups_from_one_trace(self):
        bank=b''.join(bytes([n])*128 for n in range(7))
        with patch.object(placement,'replay_output',return_value='3 1\n3 4 1\n\n6 1\n') as run:
            layouts=placement.fragment_layouts('replay','media',bank,2)
        run.assert_called_once_with(['replay','media','0','groups'])
        self.assertEqual(layouts[0][1],[3,1,4,6])

    def test_decoder_errors_are_reported_without_retry(self):
        failure=subprocess.CalledProcessError(2,[],stderr='instrument sector outside bank')
        with patch.object(subprocess,'check_output',side_effect=failure) as run:
            with self.assertRaisesRegex(RuntimeError,'instrument sector outside bank'):
                placement.replay_output(['replay','media','0','tiles'])
        self.assertEqual(run.call_count,1)

"""Exercise the same page planner and ring copy ranges used by the coordinator."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

class ContinuousTests(unittest.TestCase):
    def test_allocations_chunks_and_window_remapping(self):
        source = Path(__file__).with_name('continuous_cpu.cpp')
        with tempfile.TemporaryDirectory() as scratch:
            binary = Path(scratch) / 'continuous'
            subprocess.run([os.environ.get('CXX','c++'),'-std=c++20','-O2','-Wall','-Wextra',
                            '-Werror',str(source),'-o',str(binary)],check=True)
            subprocess.run([str(binary)],check=True)

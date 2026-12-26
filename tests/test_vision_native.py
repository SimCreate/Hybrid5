"""Offline coordinator tests for image boundaries and KV prefix identity."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeVisionTests(unittest.TestCase):
    def test_spans(self):
        source = Path(__file__).with_name("test_vision.cpp")
        with tempfile.TemporaryDirectory() as scratch:
            binary = Path(scratch) / "vision"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall",
                            "-Wextra", "-Werror", str(source), "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

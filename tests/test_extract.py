"""Exercise both local extractors on a tiny, synthetic four-rank checkpoint."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from extract_5090_weights import HDR, ENT, crc32c_bytes


def fixture(rank, path):
    names = [b"layers.0.ffn.experts.0", b"mtp.0.projection", b"shared", b"row"]
    header = HDR.pack(b"DSGB10W1", 2, 4096, rank, 4, len(names), 512, 4096, 8192,
                      16384, 24576, 4096, 0, b"fixture", b"fixture", b"")
    buf = bytearray(24576)
    buf[:len(header)] = header
    for i, name in enumerate(names):
        offset = 8192 + i * 4096
        ENT.pack_into(buf, 4096 + i * 512, name, b"", b"", 1, 1, 1, 0, 0, 0,
                      offset, 1, 2 if i == 3 else 1, 0, 0, 0, 0, 0, 1, 0, 0, 0)
        buf[offset] = rank + 1
    path.write_bytes(buf)


class ExtractTests(unittest.TestCase):
    def read(self, path, rank, world):
        blob = path.read_bytes()
        h = HDR.unpack_from(blob)
        self.assertEqual(h[3:5], (rank, world))
        self.assertEqual(h[10], len(blob))
        self.assertEqual(h[12], crc32c_bytes(blob[h[7]:h[7]+h[5]*512]))
        tensors = {}
        for i in range(h[5]):
            e = ENT.unpack_from(blob, h[7] + i * 512)
            tensors[e[0].rstrip(b"\0")] = blob[e[9]:e[9]+e[10]]
        return tensors

    def test_local_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            dest = src / "out"
            for r in range(4):
                fixture(r, src / f"rank{r}.dsw")
            for name in ["extract_5090_weights.py", "extract_mtp_5090.py"]:
                subprocess.run([sys.executable, "-B", ROOT / "tools" / name, src, dest],
                               stdout=subprocess.PIPE, check=True, timeout=30)
            self.assertEqual(self.read(dest / "coord_5090.dsw", 0, 1), {
                b"mtp.0.projection": bytes([1]), b"shared": bytes([1]), b"row": bytes([1, 2, 3, 4])})
            for r in range(4):
                self.assertEqual(self.read(dest / f"mtp_r{r}.dsw", r, 4),
                                 {b"mtp.0.projection": bytes([r+1])})

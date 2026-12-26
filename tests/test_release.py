"""Offline checks for the public launcher, profile selection and comparison tables."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import importlib.util
import json
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run


class ReleaseTests(TestCase):
    def setUp(self):
        self.example = json.loads((ROOT / "examples/network.json").read_text())

    def test_guard(self):
        original, guard = run.profile("original"), run.profile("guard16")
        changed = {k for k in guard if guard[k] != original.get(k)}
        self.assertEqual(changed, {"HYBRID5_ROUTE_PLAN", "HYBRID5_LOCAL_GUARD"})
        self.assertEqual(Path(guard["HYBRID5_LOCAL_GUARD"]).read_text().strip(), "16")
        self.assertEqual(Path(guard["HYBRID5_ROUTE_PLAN"]).read_text().split()[:3], ["4", "12", "6"])
        self.assertEqual(Path(original["HYBRID5_ROUTE_PLAN"]).read_text().split()[0], "0")

    def test_links(self):
        for rank in range(4):
            opts, data = run.network(self.example, rank, True)
            fleet = dict(line.split("=") for line in data.splitlines())
            self.assertEqual(opts["HYBRID5_R2_UP"], fleet["RANK2_NEXT_IP0"])
            self.assertEqual(opts["HYBRID5_R3_UP"], fleet["RANK3_PREV_IP1"])
            self.assertEqual(opts["HYBRID5_CROSS"], fleet["RANK1_PREV_IP0"])
            self.assertEqual(fleet["NEXT_DEV0"], self.example["worker_devices"][rank % 2][0])
            self.assertEqual(fleet["PREV_DEV1"], self.example["worker_devices"][1 - rank % 2][1])

    def test_example_cannot_launch(self):
        with self.assertRaises(ValueError):
            run.network(self.example, 0, False)

    def test_invalid_device(self):
        self.example["worker_devices"][1][0] = "bad\nKEY=value"
        with self.assertRaises(ValueError):
            run.network(self.example, 0, True)

    def test_vision_command(self):
        with tempfile.TemporaryDirectory() as directory:
            cmd = Path(directory) / "cmd.json"
            cmd.write_text('["python3", "-I", "vision_worker.py", "/model"]')
            args = ["run.py", "api", "--check", "--vision-command", str(cmd)]
            with patch.object(sys, "argv", args), patch("run.os.execve") as start, patch("builtins.print"):
                run.main()
                start.assert_not_called()
                cmd.write_text('[]')
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    run.main()

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = tmp / "net.json"
            config.write_text(json.dumps(self.example).replace("192.0.2.", "198.51.100."))
            for name in ("coord_5090.dsw", "engram_hashmap.bin", "rank2.dsw", "engram-l1-r2of4.bin",
                         "engram-l14-r2of4.bin", *(f"mtp_r{i}.dsw" for i in range(4))):
                (tmp / name).write_bytes(b"fixture")
            for role in ("relay", "coord", "r2"):
                if role == "r2" and not hasattr(os, "memfd_create"):
                    continue
                args = ["run.py", role, "--network", str(config), "--weights", str(tmp)]
                with patch.object(sys, "argv", args), patch.dict(os.environ, {"API_KEY": "fixture",
                        "HYBRID5_SERIAL_DRAFT": "1"}), patch("run.os.execve") as start, \
                        patch("run.os.umask"), patch("run.resource.setrlimit"):
                    run.main()
                binary, cmd, env = start.call_args.args
                self.assertEqual(Path(binary).name, "worker" if role == "r2" else role)
                self.assertNotIn("API_KEY", env)
                self.assertNotIn("HYBRID5_SERIAL_DRAFT", env)
                if role == "r2":
                    path = Path(env["HYBRID5_FLEET"])
                    try:
                        self.assertIn("RANK2_NEXT_IP0=", path.read_text())
                        self.assertIn("DSGB10_PF_OPT", env)
                    finally:
                        os.close(int(path.name))
                if role == "coord":
                    self.assertEqual(env["HYBRID5_HOT"], "608")
                    self.assertIn("HYBRID5_LOCAL_GUARD", env)
                    self.assertNotIn("HYBRID5_CONTINUOUS", env)
                    with patch.object(sys, "argv", args + ["--no-continuous"]), \
                            patch("run.os.execve") as fallback, patch("run.os.umask"), \
                            patch("run.resource.setrlimit"):
                        run.main()
                    self.assertEqual(fallback.call_args.args[2]["HYBRID5_CONTINUOUS"], "0")

    def test_both_tables(self):
        path = ROOT / "benchmarks/summarize.py"
        spec = importlib.util.spec_from_file_location("summary", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for ko in [True, False]:
            readme = (ROOT / ("README.ko.md" if ko else "README.md")).read_text()
            for table in mod.comparisons(ko):
                self.assertIn(table, readme)

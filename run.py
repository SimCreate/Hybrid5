#!/usr/bin/env python3
"""Run one local Hybrid5 process with the r49rc3 profiles."""
import argparse
import hashlib
from ipaddress import IPv4Address, IPv4Network
import json
import os
from pathlib import Path
import re
import resource
import sys

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT / "profiles/r49rc3"
ROLES = ("coord", "relay", "r0", "r1", "r2", "r3", "api")
OPTIONS = {"PIPE_CROSS": "1", "PIPE_MIN": "12288", "BATCH_MS": "12", "HOT": "608", "HOT_WIDTH": "8"}
FILES = {"PIPE_PLAN": "pipe", "BRIDGE_PLAN": "bridge", "BENCH_PLAN": "row",
         "HINT_PLAN": "hint", "SPEC_PLAN": "spec", "LOCAL_BATCH": "batch", "LOCAL_FAST": "fast"}


def verify_profile():
    manifest = (PROFILE / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != "d0e25d89e68aa342289a25ef334527094d3576556fa23f04fbc59d0a82452a55":
        raise ValueError("Unexpected r49rc3 profile manifest")
    for line in manifest.decode().splitlines():
        expected, name = line.split()
        if hashlib.sha256((PROFILE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Modified r49rc3 profile file {name}")


def profile(mode):
    files = dict(FILES, ROUTE_PLAN="route-" + mode)
    if mode == "guard16":
        files["LOCAL_GUARD"] = "guard16"
    settings = OPTIONS.copy()
    for key, name in files.items():
        path = PROFILE / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing {path}")
        settings[key] = str(path)
    return {"HYBRID5_" + k: v for k, v in settings.items()}


def network(cfg, rank, check):
    def address(value):
        addr = IPv4Address(value)
        if not check and addr in IPv4Network("192.0.2.0/24"):
            raise ValueError("Replace the documentation addresses in your private network file")
        return str(addr)

    def pair(items):
        if not isinstance(items, list) or len(items) != 2:
            raise ValueError("Expected two entries for each device or address pair")
        return items

    def devices(items):
        if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name in pair(items)):
            raise ValueError("Invalid device name")
        return items

    gid = int(cfg["gid_index"])
    if not 0 <= gid <= 255:
        raise ValueError("GID index outside 0..255")
    cord = cfg["coord"]
    left, right = devices(cord["devices"])
    rows = [devices(row) for row in pair(cfg["worker_devices"])]
    options = {"LEFT_DEV": left, "RIGHT_DEV": right, "GID_INDEX": str(gid),
               "COORD_LEFT": address(cord["left"]), "COORD_RIGHT": address(cord["right"]),
               "DEV_ROCEP1S0F0": rows[0][0], "DEV_ROCEP2P1S0F0": rows[0][1],
               "DEV_ROCEP1S0F1": rows[1][0]}
    fleet = {"GID_INDEX": str(gid)}
    for d in range(2):
        fleet[f"NEXT_DEV{d}"] = rows[rank % 2][d]
        fleet[f"PREV_DEV{d}"] = rows[1 - rank % 2][d]
    for i in range(4):
        for side in ("next", "prev"):
            for d, value in enumerate(pair(cfg[f"r{i}"][side])):
                fleet[f"RANK{i}_{side.upper()}_IP{d}"] = address(value)
    options.update(R2_UP=fleet["RANK2_NEXT_IP0"], R3_UP=fleet["RANK3_PREV_IP1"],
                   R2_DOWN=fleet["RANK2_PREV_IP0"], R3_DOWN=fleet["RANK3_NEXT_IP0"],
                   CROSS=fleet["RANK1_PREV_IP0"])
    return ({"HYBRID5_" + k: v for k, v in options.items()},
            "".join(f"{k}={v}\n" for k, v in fleet.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--network", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--vision-command", type=Path,
                        help="API only: private JSON argv for the native image worker")
    parser.add_argument("--mode", choices=("original", "guard16"), default="guard16")
    parser.add_argument("--no-continuous", action="store_true",
                        help="Use the original fixed batches on the coordinator")
    parser.add_argument("--check", action="store_true", help="validate configuration only")
    args = parser.parse_args()
    role = args.role
    is_worker = role in ("r0", "r1", "r2", "r3")
    rank = int(role[1]) if is_worker else 0
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("HYBRID5_", "DSGB10_")) and k != "API_KEY" and not k.endswith("_API_KEY")}
    if args.vision_command is not None:
        if role != "api":
            parser.error("--vision-command is only valid with api")
        argv = json.loads(args.vision_command.read_text())
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x and "\0" not in x for x in argv):
            parser.error("Expected a JSON array of nonempty arguments")
        env["HYBRID5_VISION_COMMAND"] = json.dumps(argv)
    if role != "api":
        verify_profile()
        if args.network is None:
            parser.error("--network is required for native roles")
        net, fleet = network(json.loads(args.network.read_text()), rank, args.check)
        env.update(net)
    if is_worker:
        env.update(dict(s.split("=", 1) for s in (PROFILE / "worker.env").read_text().splitlines() if s))
        required = [f"rank{rank}.dsw", "engram_hashmap.bin", f"engram-l1-r{rank}of4.bin",
                    f"engram-l14-r{rank}of4.bin"]
    elif role == "coord":
        env.update(profile(args.mode))
        if args.no_continuous:
            env["HYBRID5_CONTINUOUS"] = "0"
        required = ["coord_5090.dsw", "engram_hashmap.bin"] + [f"mtp_r{i}.dsw" for i in range(4)]
    elif role == "api":
        required = ["tokenizer.json"]
    else:
        required = []
    if args.check:
        print(role, "configuration OK (no weights, GPU or network accessed)")
        return
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if required:
        if args.weights is None:
            parser.error("--weights is required for this role")
        weights = args.weights.resolve()
        for filename in required:
            path = weights / filename
            if not path.is_file() or not path.stat().st_size:
                parser.error(f"Missing or empty file {path}")
    if role == "api":
        sys.path.insert(0, str(ROOT / "api"))
        import api_key
        api_key.read_key()
        env["HYBRID5_WEIGHTS_DIR"] = str(weights)
        command = [sys.executable, "-B", str(ROOT / "api/authenticated_api.py")]
    elif role == "coord":
        command = [str(ROOT / "build/coord"), "coord", str(weights), "19500"]
    elif role == "relay":
        command = [str(ROOT / "build/relay")]
    else:
        # Keep rank-specific link addresses in the worker process only.
        fd = os.memfd_create("hybrid5-fleet", flags=0)
        os.write(fd, fleet.encode())
        os.lseek(fd, 0, os.SEEK_SET)
        env.update(HYBRID5_ARTIFACTS=str(weights), HYBRID5_FLEET=f"/proc/self/fd/{fd}")
        command = [str(ROOT / "build/worker"), role]
    os.execve(command[0], command, env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        sys.exit(f"Hybrid5: {exc}")

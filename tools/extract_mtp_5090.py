#!/usr/bin/env python3
"""Extract per-rank mtp.* tensors from rank0..3.dsw into mtp_r{0..3}.dsw (~1.85 GiB each)."""

import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HDR = struct.Struct("<8sIIIIII QQQQ II 64s256s32s")
ENT = struct.Struct("<128s128s96s II 4Q QQ IIII II 4Q")

def align_up(x, a=4096):
    return (x + a - 1) // a * a

def crc32c_bytes(data: bytes) -> int:
    tbl = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if (c & 1) else (c >> 1)
        tbl.append(c)
    crc = 0xFFFFFFFF
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF

DSW_MTP_PY = r'''
import struct, sys
HDR = struct.Struct("<8sIIIIII QQQQ II 64s256s32s")
ENT = struct.Struct("<128s128s96s II 4Q QQ IIII II 4Q")
path = sys.argv[1]
out = sys.stdout.buffer
with open(path, "rb") as f:
    h = HDR.unpack(f.read(HDR.size))
    if h[:5] != (b"DSGB10W1", 2, 4096, int(sys.argv[2]), 4) or h[6] != 512:
        raise ValueError("Expected a matching rank from a four-way DSGB10W1 v2 checkpoint")
    n, toc_off = h[5], h[7]
    f.seek(toc_off)
    entries = []
    for _ in range(n):
        raw = f.read(512)
        e = ENT.unpack(raw[:ENT.size])
        name = e[0].split(b"\0", 1)[0].decode()
        if name.startswith("mtp."):
            entries.append((raw, e[9], e[10]))
    out.write(struct.pack("<I", len(entries)))
    for raw, off, nb in entries:
        out.write(raw)
        out.write(struct.pack("<Q", nb))
        f.seek(off)
        rem = nb
        while rem > 0:
            chunk = f.read(min(rem, 4 * 1024 * 1024))
            if not chunk:
                raise EOFError()
            out.write(chunk)
            rem -= len(chunk)
    out.flush()
'''

def fetch_and_pack(args):
    rank, dsw_path, out_dir = args
    out_path = os.path.join(out_dir, f"mtp_r{rank}.dsw")
    raw_bin = out_path + ".stream"
    print(f"[mtp r{rank}] streaming mtp.* from {dsw_path}...")
    cmd = [sys.executable, "-", dsw_path, str(rank)]
    with open(raw_bin, "wb") as fout:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=fout)
        proc.stdin.write(DSW_MTP_PY.encode())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"mtp fetch r{rank} rc={rc}")

    # Convert stream into valid DSGB10W1 v2 .dsw file
    tmp_path = out_path + ".tmp"
    with open(raw_bin, "rb") as fin:
        (n,) = struct.unpack("<I", fin.read(4))
        toc_off = 4096
        data_off = align_up(toc_off + n * 512)
        cur_off = data_off
        records = []
        with open(tmp_path, "wb") as fout:
            fout.seek(data_off)
            for _ in range(n):
                raw_ent = bytearray(fin.read(512))
                (nb,) = struct.unpack("<Q", fin.read(8))
                e = list(ENT.unpack(raw_ent[:ENT.size]))
                e[9] = cur_off
                e[10] = nb
                struct.pack_into(ENT.format, raw_ent, 0, *e)
                records.append(bytes(raw_ent))
                fout.seek(cur_off)
                rem = nb
                while rem > 0:
                    chunk = fin.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        raise EOFError("Incomplete MTP payload")
                    fout.write(chunk)
                    rem -= len(chunk)
                pad = align_up(nb) - nb
                if pad:
                    fout.write(b"\0" * pad)
                cur_off += align_up(nb)
            file_bytes = cur_off
            toc_blob = b"".join(records)
            toc_crc = crc32c_bytes(toc_blob)
            fout.seek(toc_off)
            fout.write(toc_blob)
            hdr = bytearray(4096)
            struct.pack_into(
                HDR.format, hdr, 0,
                b"DSGB10W1", 2, 4096, rank, 4, len(records), 512,
                toc_off, data_off, file_bytes - data_off, file_bytes,
                4096, toc_crc,
                b"DeepSeek-V4.1-Flash-1214-MTP",
                b"DeepSeek-V4.1-Flash-1214",
                b"2026-12-23T00:00:00Z",
            )
            fout.seek(0)
            fout.write(hdr)
    os.remove(raw_bin)
    os.rename(tmp_path, out_path)
    print(f"[mtp r{rank}] wrote {out_path} ({len(records)} tensors, {file_bytes/2**30:.2f} GiB)")

def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 " + sys.argv[0] + " RANK_DIR OUTPUT_DIR")
    rank_dir, out_dir = sys.argv[1:]
    os.umask(0o077)
    os.makedirs(out_dir, exist_ok=True)
    paths_in = [os.path.join(rank_dir, f"rank{i}.dsw") for i in range(4)]
    if not all(os.path.isfile(p) for p in paths_in):
        raise SystemExit("Missing one or more rank files")
    jobs = [(i, p, out_dir) for i, p in enumerate(paths_in)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(fetch_and_pack, jobs))

if __name__ == "__main__":
    main()

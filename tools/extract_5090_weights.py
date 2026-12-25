#!/usr/bin/env python3
"""Extract & merge all non-routed tensors (+ DSpark MTP) from rank0..3.dsw into coord_5090.dsw.

Runs a local reader on each of four mounted rank files to stream ONLY the ~4-5 GiB non-routed
tensors (skipping the 67.24 GiB layers.*.ffn.experts.* tensors), merges them into full
unsharded L1/L2/Natural tensors on the 5090 PC, and writes a valid DSGB10W1 v2 .dsw file.
"""

import os
import struct
import subprocess
import sys

HDR = struct.Struct("<8sIIIIII QQQQ II 64s256s32s")
ENT = struct.Struct("<128s128s96s II 4Q QQ IIII II 4Q")

def cstr(b):
    return b.split(b"\0", 1)[0].decode()

def align_up(x, a=4096):
    return (x + a - 1) // a * a

def crc32c_bytes(data: bytes) -> int:
    # Castagnoli CRC32C (polynomial 0x82F63B78)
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

# Local helper: streams (name_len, name, entry_bytes_512, payload_bytes) for all non-routed tensors
DSW_STREAM_PY = r'''
import struct, sys
HDR = struct.Struct("<8sIIIIII QQQQ II 64s256s32s")
ENT = struct.Struct("<128s128s96s II 4Q QQ IIII II 4Q")
path = sys.argv[1]
want_rep = int(sys.argv[2])
out = sys.stdout.buffer
with open(path, "rb") as f:
    h = HDR.unpack(f.read(HDR.size))
    if h[:5] != (b"DSGB10W1", 2, 4096, int(sys.argv[3]), 4) or h[6] != 512:
        raise ValueError("Expected a matching rank from a four-way DSGB10W1 v2 checkpoint")
    n, toc_off = h[5], h[7]
    f.seek(toc_off)
    entries = []
    for _ in range(n):
        raw = f.read(512)
        e = ENT.unpack(raw[:ENT.size])
        name = e[0].split(b"\0", 1)[0].decode()
        kind = e[11]
        # Skip main 40-layer routed experts (stay on Sparks!)
        if name.startswith("layers.") and ".ffn.experts." in name:
            continue
        # Only pull replicated tensors from rank 0
        if kind == 1 and not want_rep:
            continue
        entries.append((name, raw, e[9], e[10]))  # offset, nbytes
    out.write(struct.pack("<I", len(entries)))
    for name, raw, off, nb in entries:
        out.write(raw)
        out.write(struct.pack("<Q", nb))
        f.seek(off)
        rem = nb
        while rem > 0:
            chunk = f.read(min(rem, 4 * 1024 * 1024))
            if not chunk:
                raise EOFError(name)
            out.write(chunk)
            rem -= len(chunk)
    out.flush()
'''

def fetch_rank_non_routed(rank, dsw_path, out_dir):
    cache_path = os.path.join(out_dir, f"nonrouted_r{rank}.bin")
    want_rep = 1 if rank == 0 else 0
    print(f"[r{rank}] streaming non-routed tensors from {dsw_path} ...")
    cmd = [sys.executable, "-", dsw_path, str(want_rep), str(rank)]
    tmp = cache_path + ".tmp"
    with open(tmp, "wb") as fout:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=fout)
        proc.stdin.write(DSW_STREAM_PY.encode())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"fetch r{rank} failed rc={rc}")
    os.rename(tmp, cache_path)
    print(f"[r{rank}] fetched {os.path.getsize(cache_path)/2**30:.2f} GiB")
    return cache_path

def load_stream_index(path):
    idx = {}
    order = []
    with open(path, "rb") as f:
        (n,) = struct.unpack("<I", f.read(4))
        for _ in range(n):
            raw = f.read(512)
            e = ENT.unpack(raw[:ENT.size])
            (nb,) = struct.unpack("<Q", f.read(8))
            data_off = f.tell()
            f.seek(nb, os.SEEK_CUR)
            name = cstr(e[0])
            idx[name] = (raw, e, data_off, nb)
            order.append(name)
    return order, idx

def merge_tensor(name, parts, e0):
    """Merge 4 rank slices (or 1 replicated) into full unsharded bytes + updated shape."""
    dtype = e0[3]
    ndim = e0[4]
    shape = list(e0[5 : 5 + ndim])
    kind = e0[11]
    layout = e0[16]
    # Keep mtp routed experts per-rank? No, skip mtp.* for first pass or keep merged if needed:
    if kind == 1:  # Replicated
        return parts[0], shape, layout

    if kind == 2:  # Rows (both Natural, L1, L2 concatenate directly along dim 0!)
        # Exception: mtp routed experts [E, N_part, K/2] have dim 0 = E (128), split along dim 1!
        if name.startswith("mtp.") and ".ffn.experts." in name:
            # Split per expert along dim 1: each expert has len(p)//E bytes
            E = shape[0]
            out_shape = list(shape)
            out_shape[1] *= 4
            esize = len(parts[0]) // E
            buf = bytearray(len(parts[0]) * 4)
            pos = 0
            for ex in range(E):
                s = ex * esize
                for p in parts:
                    buf[pos : pos + esize] = p[s : s + esize]
                    pos += esize
            return bytes(buf), out_shape, layout
        out_shape = list(shape)
        out_shape[0] *= 4
        return b"".join(parts), out_shape, layout

    if kind == 4:  # RowsSeg (engram.wkv: 5 segments along dim 0, each rank has 1/4 of each segment)
        nseg = e0[13]  # 5
        out_shape = list(shape)
        out_shape[0] *= 4
        seg_bytes = len(parts[0]) // nseg
        buf = bytearray(len(parts[0]) * 4)
        pos = 0
        for s in range(nseg):
            off = s * seg_bytes
            for p in parts:
                buf[pos : pos + seg_bytes] = p[off : off + seg_bytes]
                pos += seg_bytes
        return bytes(buf), out_shape, layout

    if kind == 3:  # Cols
        if name.startswith("mtp.") and ".ffn.experts." in name:
            # Keep raw per-rank for mtp experts (or merge later); skip merging L3 cols for now
            return None, None, None
        out_shape = list(shape)
        out_shape[1] *= 4
        N, K_part = shape[0], shape[1]
        if layout == 1:  # L1 FP8 [N/8][K_part/64][512 B] -> interleave along K_part tiles per N/8 row-block!
            n_blocks = N // 8
            row_block_bytes = len(parts[0]) // n_blocks
            buf = bytearray(len(parts[0]) * 4)
            pos = 0
            for nb in range(n_blocks):
                off = nb * row_block_bytes
                for p in parts:
                    buf[pos : pos + row_block_bytes] = p[off : off + row_block_bytes]
                    pos += row_block_bytes
            return bytes(buf), out_shape, layout
        elif layout == 0:  # Natural 2D [N][K_part * elem]
            row_bytes = len(parts[0]) // N
            buf = bytearray(len(parts[0]) * 4)
            pos = 0
            for r in range(N):
                off = r * row_bytes
                for p in parts:
                    buf[pos : pos + row_bytes] = p[off : off + row_bytes]
                    pos += row_bytes
            return bytes(buf), out_shape, layout
        else:
            raise ValueError(f"Unsupported cols merge for {name} layout={layout}")

    raise ValueError(f"Unknown kind={kind} for {name}")

def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 " + sys.argv[0] + " RANK_DIR OUTPUT_DIR")
    rank_dir, out_dir = sys.argv[1:]
    os.umask(0o077)
    os.makedirs(out_dir, exist_ok=True)
    paths_in = [os.path.join(rank_dir, f"rank{i}.dsw") for i in range(4)]
    if not all(os.path.isfile(p) for p in paths_in):
        raise SystemExit("Missing one or more rank files")
    paths = [fetch_rank_non_routed(i, p, out_dir) for i, p in enumerate(paths_in)]
    order, idx0 = load_stream_index(paths[0])
    idxs = [idx0] + [load_stream_index(p)[1] for p in paths[1:]]
    files = [open(p, "rb") for p in paths]

    # Build merged coord_5090.dsw (DSGB10W1 v2, world=1, rank=0)
    out_path = os.path.join(out_dir, "coord_5090.dsw")
    tmp_path = out_path + ".tmp"
    records = []
    # First pass: compute merged tensors & write data region after reserving header+TOC
    # Reserve space for up to len(order) entries
    n_max = len(order)
    toc_off = 4096
    data_off = align_up(toc_off + n_max * 512)

    cur_off = data_off
    total_bytes = 0
    with open(tmp_path, "wb") as fout:
        fout.seek(data_off)
        for name in order:
            raw0, e0, off0, nb0 = idxs[0][name]
            kind = e0[11]
            # Skip mtp.* for now? No, keep non-expert mtp.*, skip mtp.*.ffn.experts.* L3 cols if needed
            if name.startswith("mtp.") and ".ffn.experts." in name:
                continue
            if kind == 1:
                files[0].seek(off0)
                parts = [files[0].read(nb0)]
            else:
                parts = []
                for r in range(4):
                    _, _, offr, nbr = idxs[r][name]
                    files[r].seek(offr)
                    parts.append(files[r].read(nbr))
            merged, out_shape, layout = merge_tensor(name, parts, e0)
            if merged is None:
                continue
            fout.seek(cur_off)
            fout.write(merged)
            pad = align_up(len(merged)) - len(merged)
            if pad:
                fout.write(b"\0" * pad)
            # Pack updated TocEntry (21 fields)
            sh4 = list(out_shape) + [0] * (4 - len(out_shape))
            ent = bytearray(512)
            struct.pack_into(
                ENT.format, ent, 0,
                e0[0], e0[1], b"full_5090",
                e0[3], len(out_shape), sh4[0], sh4[1], sh4[2], sh4[3],
                cur_off, len(merged),
                1,  # Replicated (world=1)
                e0[12], e0[13], 0,  # crc=0 (unchecked unless verify_crc)
                e0[15], layout,
                sh4[0], sh4[1], sh4[2], sh4[3],
            )
            records.append(bytes(ent))
            cur_off += align_up(len(merged))
            total_bytes += len(merged)
        file_bytes = cur_off
        # Write TOC
        fout.seek(toc_off)
        toc_blob = b"".join(records)
        fout.write(toc_blob)
        toc_crc = crc32c_bytes(toc_blob)
        # Write Header
        hdr = bytearray(4096)
        struct.pack_into(
            HDR.format, hdr, 0,
            b"DSGB10W1", 2, 4096, 0, 1, len(records), 512,
            toc_off, data_off, file_bytes - data_off, file_bytes,
            4096, toc_crc,
            b"DeepSeek-V4.1-Flash-1214-5090",
            b"DeepSeek-V4.1-Flash-1214",
            b"2026-12-23T00:00:00Z",
        )
        fout.seek(0)
        fout.write(hdr)

    for f in files:
        f.close()
    os.rename(tmp_path, out_path)
    print(f"WROTE {out_path}: {len(records)} tensors, {total_bytes/2**30:.2f} GiB (file {file_bytes/2**30:.2f} GiB)")

if __name__ == "__main__":
    main()

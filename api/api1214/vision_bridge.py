"""Ordered image expansion and a bounded, single-lane native encoder."""
import asyncio
import base64
import binascii
from collections import OrderedDict
import hashlib
import json
import os
import struct

IMAGE = 129264
ROW = 5120 * 2
MAX_IMAGES = 50
MAX_BYTES = 8 << 20
CACHE_BYTES = 256 << 20
U32 = struct.Struct("<I")


class ImageError(ValueError):
    pass


class Unavailable(RuntimeError):
    pass


def inline_data(record):
    # Never resolve paths or issue HTTP requests on behalf of a chat client.
    if "url" in record:
        url = record["url"]
        if not isinstance(url, str) or not url.startswith("data:image/"):
            raise ImageError("Use an inline base64 image data URL")
        head, sep, data = url.partition(",")
        if not sep or not head.endswith(";base64"):
            raise ImageError("Invalid image data URL")
    else:
        source = record.get("source", record)
        data = source.get("data") if isinstance(source, dict) else None
    if not isinstance(data, str) or not data or len(data) > 4*((MAX_BYTES+2)//3):
        raise ImageError("Expected nonempty base64 image data up to 8 MiB")
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ImageError("Invalid base64 image data") from exc
    if not raw or len(raw) > MAX_BYTES:
        raise ImageError("Expected nonempty image up to 8 MiB")
    return raw


class Encoder:
    def __init__(self):
        self.process = None
        self.lock = asyncio.Lock()
        self.cache = OrderedDict()
        self.size = 0

    async def close(self):
        p, self.process = self.process, None
        if p is not None and p.returncode is None:
            p.stdin.close()
            try:
                await asyncio.wait_for(p.wait(), 3)
            except asyncio.TimeoutError:
                if p.returncode is None:
                    p.kill()
                await p.wait()

    async def exchange(self, raw):
        if self.process is None or self.process.returncode is not None:
            argv = json.loads(os.environ.get("HYBRID5_VISION_COMMAND", "[]"))
            if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
                raise Unavailable("Native vision worker is not configured")
            self.process = await asyncio.create_subprocess_exec(
                *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        p = self.process
        p.stdin.write(U32.pack(len(raw)))
        p.stdin.write(raw)
        await p.stdin.drain()
        n, = U32.unpack(await p.stdout.readexactly(4))
        if not n:
            raise ImageError("Invalid or oversized still image, use PNG, JPEG, WebP or GIF")
        if not 4 <= n <= 1024:
            raise OSError("Invalid vision worker frame")
        return await p.stdout.readexactly(n * ROW)

    async def encode(self, raw):
        key = hashlib.sha256(raw).digest()
        async with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            try:
                value = await asyncio.wait_for(self.exchange(raw), 90)
            except (ImageError, Unavailable):
                raise
            except asyncio.CancelledError:
                await self.close()
                raise
            except (OSError, ValueError, asyncio.TimeoutError, asyncio.IncompleteReadError) as exc:
                await self.close()
                raise Unavailable("Native vision worker unavailable") from exc
            while self.size + len(value) > CACHE_BYTES:
                self.size -= len(self.cache.popitem(last=False)[1])
            self.cache[key] = value
            self.size += len(value)
            return value


encoder = Encoder()


async def expand(ids, records, limit, worker=encoder):
    if not 1 <= len(records) <= MAX_IMAGES:
        raise ImageError("Expected 1 to 50 images")
    positions = [i for i, token in enumerate(ids) if token == IMAGE]
    if len(positions) != len(records):
        raise ImageError("Image placeholder count mismatch")
    sources = [inline_data(record) for record in records]
    if sum(map(len, sources)) > 24 << 20:
        raise ImageError("Images exceed 24 MiB per request")
    rows, spans, result = [], [], []
    start = 0
    size = len(ids)
    for i, raw in zip(positions, sources):
        data = await worker.encode(raw)
        n = len(data) // ROW
        size += n - 1
        if size > limit:
            raise ImageError("Image and text tokens exceed the engine context window")
        result.extend(ids[start:i])
        spans.extend((len(result), n))
        result.extend([IMAGE]*n)
        rows.append(data)
        start = i + 1
    result.extend(ids[start:])
    return result, spans, rows

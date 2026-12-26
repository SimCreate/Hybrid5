"""Native 1214 image tower. Stdin: <u32 nbytes>+image. Stdout: <u32 rows>+BF16.

Run in an isolated process with a local read-only checkpoint. Zero rows
denotes invalid image data. Exit on model/transport failures, never send
an incomplete tensor or substitute text. No network or filesystem inputs
from the request are allowed.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

from PIL import Image
from safetensors import safe_open
import torch
import torch.nn.functional as F

U32 = struct.Struct("<I")
LIMIT = 8 << 20
REFERENCE = {
    "vision.py": "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c",
    "image_processor.py": "a7879f4e2459d35f23f6aa61d6eaa8d287e8a7c501bfe304864237b18ed2efe6",
}


def reference(root):
    path = root / "inference"
    for name, digest in REFERENCE.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected the original 1214 reference {name}")
    sys.path.append(str(path))
    import vision
    import image_processor as processor
    for module in (vision, processor):
        if Path(module.__file__).resolve().parent != path.resolve():
            raise ImportError("unexpected reference module")
    args = SimpleNamespace(**json.loads((path / "config.json").read_text()))
    if (args.dim, args.vision_n_layers, args.image_token_id, args.vision_max_n_token) != (5120, 32, 129264, 1024):
        raise ValueError("incompatible 1214 vision configuration")
    return args, vision, processor


def load(root, device):
    args, model, processor = reference(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    # No language weights, no conversion of the distributed DSW files.
    with torch.device("meta"):
        tower = model.ViT(args)
        aligner = model.Aligner(args)
    tensors = {}
    for prefix, module in (("vision.", tower), ("aligner.", aligner)):
        for key, param in module.named_parameters():
            tensors[prefix + key] = param
    delimiters = ("image_start", "image_newline", "image_end")
    weights = {}
    for name in list(tensors) + list(delimiters):
        shard = index[name]
        if Path(shard).name != shard:
            raise ValueError("invalid shard name")
        weights.setdefault(shard, []).append(name)
    markers = {}
    for shard, names in weights.items():
        with safe_open(root / shard, framework="pt", device="cpu") as f:
            for name in names:
                value = f.get_tensor(name)
                if name in delimiters:
                    markers[name] = value.to(device, torch.bfloat16).reshape(args.dim)
                else:
                    param = tensors[name]
                    if param.shape != value.shape:
                        raise ValueError("unexpected shape for " + name)
                    dtype = torch.float32 if 'norm' in name else torch.bfloat16
                    tensors[name] = value.to(device, dtype)
    for prefix, module in (("vision.", tower), ("aligner.", aligner)):
        module.load_state_dict({k[len(prefix):]: v for k, v in tensors.items()
                                if k.startswith(prefix)}, strict=True, assign=True)
        module.eval()
    # Use 4D SDPA so the reference full-image attention can use flash kernels.
    # Scope this change to the reference module in this dedicated worker.
    def attention(q, k, v):
        return F.scaled_dot_product_attention(*(t.contiguous()[None] for t in (q, k, v)))[0]
    class Functions:
        scaled_dot_product_attention = staticmethod(attention)
        def __getattr__(self, name):
            return getattr(F, name)
    model.F = Functions()
    print(f"Loaded {len(tensors)+len(markers)} native 1214 vision tensors", file=sys.stderr, flush=True)

    @torch.inference_mode()
    def encode(raw):
        try:
            with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG", "WEBP", "GIF")) as im:
                if im.width * im.height > 16_777_216 or getattr(im, "is_animated", False):
                    return b""
            patches, h, w, gh, gw = processor.load_image({"data": raw}, args)
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError, OverflowError, AssertionError):
            return b""
        with torch.device(device):
            x = aligner(tower(patches.to(device), h, w), h, w)
            grid = x.reshape(gh, gw, args.dim)
            nl = markers["image_newline"].expand(gh, 1, -1)
            rows = torch.cat([markers["image_start"][None],
                              torch.cat([grid, nl], dim=1).flatten(0, 1),
                              markers["image_end"][None]])
        if not 4 <= len(rows) <= 1024 or not torch.isfinite(rows).all():
            raise RuntimeError("invalid vision output")
        return rows.contiguous().view(torch.uint16).cpu().numpy().tobytes()
    return encode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2 if args.device == "cuda" else 12)
    encode = load(args.model.resolve(), args.device)
    stream, out = sys.stdin.buffer, sys.stdout.buffer
    while header := stream.read(U32.size):
        size, = U32.unpack(header)
        if not 0 < size <= LIMIT:
            raise ValueError("invalid frame length")
        raw = stream.read(size)
        if len(raw) != size:
            raise EOFError
        result = encode(raw)
        out.write(U32.pack(len(result) // (5120 * 2)))
        out.write(result)
        out.flush()


if __name__ == "__main__":
    main()

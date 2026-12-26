# Native image input for DeepSeek V4.1 Flash 1214

Hybrid5 r51vl2 uses the checkpoint's 32-layer ViT, 3×3 aligner and learned image boundary vectors. The language model receives their BF16 embeddings directly. The encoder runs on demand in its own process. The tested deployment used a GB10 GPU on the first Spark and the original four expert workers. The RTX 5090 keeps its existing text model and KV allocations.

## Configure the encoder

1. Rebuild the coordinator with `python3 build.py rtx` and update the API together. See [Setup](SETUP.md) for the base installation. Existing r50cb3 worker binaries and rank files remain compatible. The coordinator needs the 40 original `layers.*.ffn.gate.bias_vl` tensors in `coord_5090.dsw`.
2. Mount the original [DeepSeek-V4.1-Flash-1214 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) read-only on the encoder host. Keep the Safetensors index, shards containing `vision.*`, `aligner.*` and `image_*`, and the original `inference/config.json`, `vision.py` and `image_processor.py`. The worker verifies the two Python files against the tested reference hashes before import. Use trusted checkpoint files. No model weights are distributed here.
3. Install PyTorch with support for your GPU, NumPy, Pillow and safetensors in the worker environment. The tested runtime used PyTorch 2.13.0+cu130. Install [vision_worker.py](api/vision_worker.py) there as well. Keep stdout exclusively for binary frames. The worker requires no API key or network access.
4. On the API host, create a private `vision-command.json` containing a JSON argument array. This is executable configuration, so restrict write access to the service owner. The API spawns it directly without a local shell.

For an encoder on the same machine with adequate free GPU memory, use absolute paths such as these.

```json
["/opt/vision/bin/python", "-I", "-B", "-u", "/opt/Hybrid5/api/vision_worker.py", "/models/DeepSeek-V4.1-Flash-1214"]
```

For a separate Spark, configure an SSH alias with a verified host key and noninteractive authentication. Install the worker and dependencies on the Spark. The following example keeps image transport inside the SSH channel. No additional server port is required.

```json
["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8", "vision-spark", "/opt/vision/bin/python -I -B -u /opt/Hybrid5/api/vision_worker.py /models/DeepSeek-V4.1-Flash-1214"]
```

Start the authenticated API after the coordinator is ready.

```sh
.venv/bin/python run.py api --weights /path/to/tokenizer --vision-command ./vision-command.json
```

Without this option text requests still work. An image request returns HTTP 503 if the encoder is unconfigured or unavailable. The `vision_configured` field on `GET /health` reports configuration only. Run a real image probe to check the worker, transport and model together.

## Send an image

Keep `text` and `image` in the Harness model's input list. The OpenAI-compatible endpoint accepts interleaved text and inline images in user and tool messages, including replayed tool results. The example uses a local file on the client.

```python
import base64
from pathlib import Path

import httpx

raw = Path("screenshot.png").read_bytes()
image = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
key = (Path.home() / ".config/hybrid5/api-key").read_text().strip()
body = {
    "model": "deepseek-v4.1-flash-1214",
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Read the heading in this screenshot."},
        {"type": "image_url", "image_url": {"url": image}},
    ]}],
    "max_tokens": 128,
}
with httpx.Client(trust_env=False, timeout=180) as client:
    r = client.post("http://127.0.0.1:8080/v1/chat/completions",
                    headers={"Authorization": "Bearer " + key}, json=body)
    r.raise_for_status()
    result = r.json()
    print(result["choices"][0]["message"]["content"])
    print(result["hybrid5_stats"]["image_tokens"])
```

- The API accepts still PNG, JPEG, WebP or GIF images as Base64 data. It rejects remote URLs, file paths, animations and malformed images. The worker reads bytes only.
- Each image may contain up to 16,777,216 pixels and 8 MiB of file data. The request limit is 50 images and 24 MiB of decoded file data including prior turns. Each image contributes at most 1,024 positions to the 1,048,576-token context.
- The first image starts the worker and loads 266 tensors. A single encoder lane handles subsequent images. The API keeps an in-memory LRU of up to 256 MiB of image embeddings. The coordinator retains the latest image snapshot and checks the actual embedding bytes before prefix reuse.
- Image requests use solo prefill and decode. Concurrent text requests can queue behind them. A long leading text prefix can use the pipeline or ring before the first image. Text-only requests retain continuous batching. Image requests disable copy proposals and retain the neural drafter when enabled.

## Data path and validation

The API uses the [reference message order](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/README.md), including tool-result reordering. The worker receives a little-endian uint32 byte count followed by the file bytes and returns a uint32 row count followed by BF16 rows of width 5,120. A zero count signals an invalid image. The API expands each placeholder and sends the loopback daemon a JSON line with `vision_prompt_ids` and `image_spans` (alternating start and row count), followed by the ordered binary rows.

The coordinator checks span boundaries, injects embeddings into all four hyperconnections, excludes image positions from Engram lookups and residual updates, and uses each layer's vision router bias. Text-only daemon framing is unchanged. An older daemon cannot treat a vision request as a normal text prompt.

Run the CPU tests and the API tests with a local 1214 tokenizer.

```sh
python3 -m unittest discover -s tests
HYBRID5_WEIGHTS_DIR=/path/to/tokenizer .venv/bin/python -m unittest discover -s api/tests
```

Live checks on one RTX 5090 and four Sparks included changing the color at the same image position, reading a five-character code, reversing two images, SSE with a tool result and maximum reasoning effort, mixed text/image traffic, and an image after 131,000 repeated text tokens. A repeated 524-token request reused 522 positions. These checks cover functional behavior. They do not measure general vision accuracy.

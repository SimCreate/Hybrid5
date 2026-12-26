# Run Hybrid5 r51vl2 with the r49rc3 profiles

[English overview](README.md) · [한국어 개요](README.ko.md) · [Tuning profiles](profiles/r49rc3/)

This is a hardware-specific source release for one Linux RTX 5090 host and four Linux DGX Sparks with RoCEv2. It assumes you already have a compatible four-way DeepSeek V4.1 Flash 1214 conversion. Keep network settings, key files, checkpoints, generated files and logs outside the checkout. Use dedicated hosts and trusted peers. The native protocols have no HTTP authentication or TLS.

## 1. Build each role locally

Use Python 3.11 or newer, GNU binutils (including `nm`, `ar` and `objcopy`), a CUDA-compatible C++20 host compiler, CUDA toolkit, NVIDIA driver and libibverbs headers and library (e.g. `libibverbs-dev`). Set `CUDA_HOME` if the toolkit is outside `/usr/local/cuda`. Use the same checkout on each host.

| Tested host | Compiler and target | Run from the repository root | Produces |
|---|---|---|---|
| x86-64, RTX 5090 | GCC 15.2, CUDA 13.3, sm_120a | `python3 build.py rtx -j 3` | `build/coord` and `build/relay` |
| AArch64, GB10 | GCC 13.3, CUDA 13.0, sm_121a | `python3 build.py gb10 -j 2` | `build/worker` |

The worker uses Linux `memfd_create` and `/proc/self/fd`. Verify access to the RDMA devices and adequate locked memory on all nodes. Leave GPU and host memory available for weights, CUDA graphs, caches and RDMA buffers.

## 2. Prepare artifacts

Choose a local directory for each role. For worker rank `N`, replace `N` in the filenames below with its integer rank from 0 to 3.

| Role | Files in its `--weights` directory |
|---|---|
| Worker | `rankN.dsw`, `engram_hashmap.bin`, `engram-l1-rNof4.bin`, `engram-l14-rNof4.bin` |
| Coordinator | `coord_5090.dsw`, `mtp_r0.dsw` through `mtp_r3.dsw`, `engram_hashmap.bin`, optional learned gate `cfmlp_cml.bin` |
| API | Matching `tokenizer.json` |

The two [extraction tools](tools/) read locally accessible `rank0.dsw` through `rank3.dsw` in [DSGB10W1 v2 format](pico/shared/weights/dsw.h). They derive the coordinator and MTP files. Start with a fresh output directory and allow space for intermediate copies of non-routed weights. Tools write into this directory and can replace existing outputs. You must supply the original DSW shards, Engram data, tokenizer and any learned gate separately. These tools do not convert raw model checkpoints.

```sh
python3 tools/extract_5090_weights.py /path/to/ranks /path/to/new-coord-dir
python3 tools/extract_mtp_5090.py /path/to/ranks /path/to/new-coord-dir
```

## 3. Describe the private fabric

Copy [examples/network.json](examples/network.json) outside the checkout on each native host. Replace **all** sample addresses, the common GID index and local device names. The launcher uses the same address map on each host. Each `next` and `prev` array lists the two domain addresses of that rank's own interface.

| Link | Endpoints |
|---|---|
| Left branch | `coord.left` ↔ `r2.next[0]` |
| Right branch | `coord.right` ↔ `r3.prev[1]` |
| Worker links, both domains | `r2.prev` ↔ `r1.next`, `r1.prev` ↔ `r0.next`, `r0.prev` ↔ `r3.next` |

The example repeats the address in unused slots on the two coordinator links. The two `coord.devices` entries are left and right. The `worker_devices` rows describe functions 0 and 1, with domains 0 and 1 in each row. Even ranks use function 0 for NEXT and 1 for PREV. Odd ranks reverse them. Allow TCP bootstrap on 18628 and 19301–19305 only between the appropriate peers. Configure RoCEv2 separately. Keep the coordinator's local socket on 127.0.0.1 port 19500.

```sh
python3 run.py r2 --network /path/to/network.json --check
```

This checks configuration syntax and profile hashes. It does not probe links, GPU availability, rank files or the GID.

## 4. Prepare the local API

On the RTX host use a virtual environment. The tested API interpreter was Python 3.13. The following creates a random key once. Exclusive creation prevents overwriting an existing key.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r api/requirements.txt
.venv/bin/python - <<'PY'
from pathlib import Path
import os
import secrets

key = Path.home() / ".config" / "hybrid5" / "api-key"
key.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
with os.fdopen(os.open(key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
    print(secrets.token_hex(32), file=f)
PY
```

The key directory must be private to the account. The file must be owned by the caller, mode 0600 or 0400, with one printable ASCII token and no spaces. Never commit or log it.

## 5. Start the cluster

Use separate terminals or a supervisor. Each command stays in the foreground. Start the relay on the RTX host, then the four workers in quick succession in the order r0, r2, r3, r1, one per Spark. The links have finite connection timeouts.

```sh
# RTX host
python3 run.py relay --network /path/to/network.json

# Each Spark, using its own rank and directory
python3 run.py r0 --network /path/to/network.json --weights /path/to/artifacts
python3 run.py r2 --network /path/to/network.json --weights /path/to/artifacts
python3 run.py r3 --network /path/to/network.json --weights /path/to/artifacts
python3 run.py r1 --network /path/to/network.json --weights /path/to/artifacts
```

Wait for `[relay] connected r2 <-> r3`. Start the coordinator on the RTX host. Choose `original` for ordinary routing or `guard16` for the batched routing policy described in the [README](README.md).

Continuous batching is on by default with either routing mode. Append `--no-continuous` to the coordinator command to keep fixed batches. Each stream reserves contiguous 65,536-token pages for its input and effective maximum output. Up to 16 streams can use the 16 pages. If the oldest pending request cannot fit, it waits for space. The first prompt still finishes its initial prefill before decoding can admit another stream. A later long prefill can temporarily increase the interval between tokens.

```sh
python3 run.py coord --network /path/to/network.json --weights /path/to/coord --mode guard16
```

Once the coordinator reports `READY! Listening`, start the API on the same host.

```sh
.venv/bin/python run.py api --weights /path/to/tokenizer
```

For screenshots and other images, see [native vision](VISION.md) and add `--vision-command ./vision-command.json` to the API command.

Only `GET /health` allows a request without a bearer token. `GET /v1/models` and `POST /v1/chat/completions` require authentication. The example below avoids putting the key on a command line.

```sh
curl -fsS http://127.0.0.1:8080/health
.venv/bin/python - <<'PY'
from pathlib import Path
import httpx

key = (Path.home() / ".config/hybrid5/api-key").read_text().strip()
with httpx.Client(base_url="http://127.0.0.1:8080", trust_env=False, timeout=120,
                  headers={"Authorization": "Bearer " + key}) as client:
    model = client.get("/v1/models").raise_for_status().json()["data"][0]["id"]
    result = client.post("/v1/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": "What is 8 times 7?"}],
        "max_tokens": 64, "stream": False
    }).raise_for_status()
    print(result.json()["choices"][0]["message"])
PY
```

Default generation budgets are 32,768 tokens for chat and 65,536 for thinking or enabled tools. The API accounts for the rendered prompt and reserves eight tokens in the 1,048,576-token context window.

## 6. Run checks separately

The first command needs only Python. The API tests use a simulated daemon and a local tokenizer. The last command checks token IDs across mixed inputs and long synthetic prompts.

```sh
python3 -B -m unittest discover -s tests -v
export HYBRID5_WEIGHTS_DIR=/path/to/tokenizer
.venv/bin/python -B -m unittest discover -s api/tests -v
.venv/bin/python -B api/tests/check_tokenizer.py
```

The release checks covered both native builds, synthetic weight extraction, profile and launcher behavior, API authentication, output budgets and tokenization. Running the new launcher end to end with five connected machines and a full checkpoint remains unverified.

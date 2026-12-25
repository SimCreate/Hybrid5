# Code origins and licenses

[Release changes](CHANGES.md) · [MIT license](LICENSE) · [Original notice](NOTICE) · [DeepSeek license](LICENSE-deepseek)

Hybrid5 combines a five-node serving implementation with substantial code from Pico and its contributors. This is a source snapshot with a new Git history. Use the pinned links below to trace the code across projects. A commit visible through a project URL does not establish its merge status.

## Base and architecture-specific code

[Pico by Patrick Moorhead](https://github.com/Picom-code/pico-dgx-ds4/tree/3a862a4fdc373c04cb69c9d3a50e91833be06f7e) builds on [Andy Shu’s dsgx10](https://github.com/blaesus/dsgx10). We retained the original MIT license and notice. The notice describes the wider upstream distribution. Its Rust server, golden data, model files and third-party benchmark packages are outside this snapshot.

The 89 files in [pico](pico/) are the support code used to build the native processes. The build layers either `gb10` or `rtx` over `shared`. File comparisons were made at matching paths under the original `ds41f-4xgx10-switchless/engine` directory.

| Files | Evidence |
|---:|---|
| 58 | Identical to [Pico 3a862a4](https://github.com/Picom-code/pico-dgx-ds4/commit/3a862a4fdc373c04cb69c9d3a50e91833be06f7e). |
| 19 | Identical to [tu95 b644f4e](https://github.com/Picom-code/pico-dgx-ds4/commit/b644f4ebe27429208cab7692467b00a00b5f3f7e). See the list below. |
| 8 | GB10 integration files combining upstream code, fixes and sampling changes. |
| 4 | RTX adaptations to `dspark/dspark.cu`, `dspark/dspark.h`, `kernels/moe.cu` and `weights/io.h`, including the x86 host path. |

The full matches to tu95 in `pico/gb10` are grouped here by directory.

- `attn` — `attn.h`, `indexer.cu`, `prep.cu`
- `comm` — `collectives.cu`, `collectives.h`
- `kernels` — `dsk.h`, `l2pf.cu`, `prefill.cu`, `prefill_attn.cu`, `prefill_attn.h`, `prefill_index.cu`, `prefill_mhc.cu`
- `model` — `fused.cu`, `impl.h`, `model.h`, `ops.cu`, `ops.h`, `prefill.cu`, `prefill.h`

The eight remaining GB10 integration files include these contributions and related work.

- `comm/ring.h` contains tu95’s split transfers and the flag layout in [Rikka-Sei df76db3](https://github.com/Picom-code/pico-dgx-ds4/commit/df76db3c0bdb51c93cb5120295f15fcea3f36690).
- `kernels/common.cuh` and `kernels/moe.cu` combine tu95’s changes with load helpers from [Pico prefill](https://github.com/Picom-code/pico-dgx-ds4/blob/3a862a4fdc373c04cb69c9d3a50e91833be06f7e/ds41f-4xgx10-switchless/engine/kernels/prefill.cu#L59-L118).
- `model/model.cu` and `model/spec.cu` include tu95’s model work. Graph upload and synchronization in `spec.cu` match [Rikka-Sei 4c499cf](https://github.com/Picom-code/pico-dgx-ds4/commit/4c499cf936bf7f0bf2b5bd0600cb1f563100f090).
- `common/sample_rng.h`, `dspark/dspark.cu` and `model/sample.cu` share an open-interval sampler. [ofan’s Pico #3](https://github.com/Picom-code/pico-dgx-ds4/pull/3) documents the same upper-bound correction. See also [bonellisystems’ candidate filtering](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark/commit/75f8a37d1400ef5719c4b40f1a68e4eaf9c88b4f) for related work on Gumbel sampling.

## Adaptations in the Hybrid5 engine

The `src` directory includes adapted code as well as five-node logic. The following are important examples of overlapping implementations.

| Hybrid5 files | Source families in Pico and the GB10 changes |
|---|---|
| `attn_pf.cu` and `packed64.inc` | `kernels/prefill_attn.cu` and `attn/sparse_attn.cu` |
| `dense.cu`, `dense.hpp` and `ordered.inc` | `kernels/prefill.cu` and its declarations, including the ordered MoE down projection |
| `moe.cu` | `kernels/moe.cu` and low-precision matrix operations |
| `prefill.cu` and `model.cpp` | Model prefill and access to model state |
| `ring.cpp` and `relay.inc` | Ring bootstrap and RDMA transport in `comm/ring.cpp` |
| `daemon.cu` | Integrates attention, speculative decoding, DSpark, weight loading and communication code with the heterogeneous runtime |

The placement table contains expert indices from a calibration run. Calibration inputs and logs are excluded. Code matches identify shared material. They do not settle first authorship or rule out additional sources.

## DeepSeek and dependencies

[api/api1214/encoding.py](api/api1214/encoding.py) matches [DeepSeek’s 1214 encoding](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py) byte for byte. The accompanying [MIT notice](LICENSE-deepseek) is retained from the [same release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/LICENSE).

The model, tokenizer data, learned confidence weights, CUDA toolkit and driver, libibverbs, Python packages and their licenses are supplied separately. For attribution corrections please identify the relevant file, revision and public source without including operational data.

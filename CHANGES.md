# Hybrid5 r51vl2 native vision

- [Image worker](api/vision_worker.py) loads the checkpoint's own ViT, aligner and image delimiters. [The API](api/api1214/vision_bridge.py) validates inline data, caches embeddings and accounts for expanded positions.
- [The coordinator](src/daemon.cu) now injects image rows, applies per-layer vision routing and masks Engram over image spans. Prefix reuse distinguishes pictures with identical dimensions. Existing text-only requests retain continuous batching.
- [Configuration and validation](VISION.md) cover the optional worker, input limits, tool-result replay and the local daemon protocol.

## Hybrid5 r50cb3 continuous batching

The [coordinator scheduler](src/continuous.inc) admits requests during decoding, releases KV reservations on completion or disconnect, and restores the single-stream path when one request remains. It retains the r49rc3 profiles. See [validation and operating notes](CONTINUOUS.ko.md).

## Hybrid5 r49rc3 source release

This tree packages the 25 December 2026 Hybrid5 deployment for DeepSeek V4.1 Flash 1214. We checked the coordinator, worker, relay, authenticated API and profile manifests. Both measured r49rc3 modes reference the same native release manifest. See [code origins](THIRD_PARTY.md) for the upstream code used throughout the engine.

## Hybrid5 integration

- [The daemon](src/daemon.cu) places attention, shared experts, the output head and a local DSpark draft path on the RTX 5090. Four GB10 ranks serve routed experts and Engram data. Ranks 2 and 3 combine contributions from the other two ranks.
- [Hot expert placement](src/hot.hpp) and [local projection kernels](src/hot_moe.inc) let the coordinator help with selected W1/W3 computations. The [calibrated order](src/placement.inc) is checked in. The r49rc3 profile selects 608 entries.
- [Coordinator](src/pipe_coord.inc), [worker](src/pipe_worker.inc) and [cross-link](src/cross.hpp) code coordinate long prefills and shared expert work. [The relay](src/relay.cpp) bridges the two network branches.
- [Batch scheduling](src/batch_loop.inc), [draft packing](src/batch_draft.inc), [routing](src/route.hpp) and [the two plans](profiles/r49rc3/) support the original and guard16 modes.
- The [HTTP adapter](api/api1214/protocol.py) uses the 1214 tokenizer and DSML grammar. [The authentication layer](api/authenticated_api.py) handles bearer keys and default generation budgets.

## Packaging changes from the running cluster

- Replaced private SSH deployment and service management with [local build](build.py) and [per-process launch](run.py) commands. No remote login, process discovery or automatic service replacement is needed. [Network settings](src/network.hpp) replace fixed IP addresses and device names. The rank fleet file is generated in memory.
- Included the linked Pico components and headers for each architecture. The worker build retains its separate legacy prefill symbols, private state accessor and per-thread prefill variant selection. The build compiles from source in a temporary directory.
- Preserved all ten numeric profile files and the worker tuning options. The public launcher verifies a new manifest using repository-relative names. It filters inherited experiment flags and API key environment variables.
- Kept the authenticated ASGI entry point. The public API defaults to loopback. Direct execution of the backend module is disabled. Weight conversion tools accept locally accessible rank files. The original test suite uses synthetic credentials and replacement long prompts here.
- Excluded operational host information, compiled artifacts, private history, weights, session data, telemetry dashboards and original benchmark prompts. The published results reflect archived builds. See [benchmark methods](benchmarks/README.md).

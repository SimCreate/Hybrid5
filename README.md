# Hybrid5

English · [한국어](README.ko.md) · [Setup](SETUP.md) · [Measurements](benchmarks/README.md) · [Code origins](THIRD_PARTY.md)

Hybrid5 runs **DeepSeek V4.1 Flash 1214** across one RTX 5090 and four DGX Sparks. The RTX host coordinates generation and drafts tokens locally. The Sparks hold the routed experts and Engram shards. **r51vl2** adds [native image input](VISION.md) to the authenticated HTTP API. It supports screenshots from Harness tool results and keeps the r50cb3 workers and r49rc3 profiles.

During text-only decoding, new text requests can join an active batch when their input and output budgets fit in the shared KV cache. A single remaining stream returns to the original decode path. See [setup](SETUP.md), [single-stream results](benchmarks/continuous-solo.csv) and the [validation report in Korean](CONTINUOUS.ko.md). The historical measurements below cover r49rc3 and earlier builds.

With 16 simultaneous requests, Hybrid5 generated **4,096 tokens in 10.11 seconds** in the median guard16 run. That is **404.98 tokens/s across all requests**, up 16.16% from the original routing mode on the same five machines.

## What runs where

```text
                         Chat completions
                                │
                   RTX 5090 · coordinator
                  attention, KV, draft, head
                     ╱                   ╲
               Spark r2                Spark r3
                   │                       │
               Spark r1 ────────────── Spark r0
```

- **Decode** keeps the DSpark draft model on the RTX host. The coordinator also helps compute selected projections for frequently used experts. The profile requests 608 placements.
- **Prefill** pipelines long inputs across the coordinator and workers. Ranks 2 and 3 combine partial results from their branches.
- **Concurrent requests** share batched work. The default `guard16` mode keeps ordinary routing until every active sequence has generated at least 16 tokens. On eligible batches it keeps the top four experts and can choose two more from the top twelve to reuse expert weights. Use `--mode original` on the coordinator for standard routing.

Changing routing **can change answers**. In a small check, both modes scored 60/64 after format normalization, while 7/64 outputs differed. See [quality checks and limitations](benchmarks/README.md) and [implementation notes](CHANGES.md).

## Performance

### Hybrid5 versus four tuned Sparks

The December 25 measurements report the median of three runs per Hybrid5 mode. Both percentage columns compare **guard16** to the named reference. The four-Spark comparison includes changes to hardware, networking and software. The final column isolates the routing change on Hybrid5.

Rates are **tokens/s**. Concurrent rates are aggregate. Time to first token (TTFT) is in **seconds**, where lower is better. Positive percentages always indicate improvement.

| Workload | 4 Sparks | original | guard16 | vs 4 Sparks | vs original |
|---|---:|---:|---:|---:|---:|
| Decode · prose | 92.75 | 151.00 | **151.45** | +63.29% | +0.30% |
| Decode · code | 125.60 | 189.00 | **189.05** | +50.52% | +0.02% |
| Decode · sampled | 100.19 | 162.59 | **162.78** | +62.47% | +0.12% |
| Cached follow-up | 119.60 | 185.50 | **184.51** | +54.27% | -0.53% |
| Predicted edit | 181.07 | 464.65 | **464.33** | +156.44% | -0.07% |
| 4 streams | 156.85 | 226.46 | **238.14** | +51.83% | +5.16% |
| 8 streams | 194.94 | 273.78 | **317.49** | +62.87% | +15.97% |
| 16 streams | 263.69 | 348.63 | **404.98** | +53.58% | +16.16% |
| 16 streams · TTFT p95 (s) | 1.698 | 0.399 | **0.398** | +76.56% | +0.25% |
| Prefill · 21.6k | 13,402.5 | 18,601.1 | **18,575.6** | +38.60% | -0.14% |
| Prefill · 64.8k | 14,268.8 | 21,608.5 | **21,551.6** | +51.04% | -0.26% |
| Prefill · 173.8k | 14,232.4 | 22,013.9 | **22,080.1** | +55.14% | +0.30% |

### Earlier tuning on four Sparks

The December 15 comparison used the same four Sparks before and after tuning. The tuned column supplies the baseline above. These are historical single-run results. The single-request baseline uses a repeat after a generation mismatch.

| Workload | Before | Tuned | Improvement |
|---|---:|---:|---:|
| Decode · prose | 91.95 | 92.75 | +0.87% |
| Decode · code | 125.65 | 125.60 | -0.04% |
| Decode · sampled | 99.38 | 100.19 | +0.82% |
| Cached follow-up | 109.19 | 119.60 | +9.53% |
| Predicted edit | 178.14 | 181.07 | +1.64% |
| 4 streams | 150.54 | 156.85 | +4.19% |
| 8 streams | 175.74 | 194.94 | +10.93% |
| 16 streams | 194.54 | 263.69 | +35.55% |
| 16 streams · TTFT p95 (s) | 2.848 | 1.698 | +40.38% |
| Prefill · 21.6k | 9,257.4 | 13,402.5 | +44.78% |
| Prefill · 64.8k | 7,987.2 | 14,268.8 | +78.65% |
| Prefill · 173.8k | 8,383.6 | 14,232.4 | +69.76% |

[Per-run CSV](benchmarks/throughput.csv) · [Methods, cache conditions and caveats](benchmarks/README.md) · Regenerate both tables with `python3 benchmarks/summarize.py`.

## Check and build

Run these checks from the repository root without a GPU or weights. The sample configuration uses documentation addresses that the launcher rejects for a real run.

```sh
python3 -B -m unittest discover -s tests -v
python3 run.py coord --network examples/network.json --check
```

Build on Linux with a C++20 compiler, GNU binutils, CUDA and libibverbs development files. Run the matching command on each architecture.

```sh
# RTX 5090
python3 build.py rtx -j 3

# DGX Spark
python3 build.py gb10 -j 2
```

The [setup guide](SETUP.md) covers the RoCE links, per-rank weight files, startup order and a local API request. Supply your own compatible DSW and Engram artifacts and tokenizer. The native transports require a trusted private network.

We built and linked the coordinator, relay and worker on the target architectures and tested the API with a simulated daemon. The numbers above come from the archived deployment. We have not repeated a full five-node inference run with this repackaged source.

## Credits

Hybrid5 builds on [Pico](https://github.com/Picom-code/pico-dgx-ds4) and [dsgx10](https://github.com/blaesus/dsgx10). [Code origins](THIRD_PARTY.md) identifies inherited kernels, shared changes and the DeepSeek encoding. [Release changes](CHANGES.md) describes the five-node integration and the changes made to remove deployment-specific information.

[MIT](LICENSE) · [NOTICE](NOTICE) · [DeepSeek MIT](LICENSE-deepseek)

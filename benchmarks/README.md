# How to read the Hybrid5 benchmarks

[English tables](../README.md) · [한국어 표](../README.ko.md) · [CSV](throughput.csv) · [Calculation](summarize.py)

These measurements use DeepSeek V4.1 Flash 1214. They predate the release packaging changes. Run the following from the repository root to reproduce the tables from the recorded values. The CSV contains numeric results only. Original prompts, responses and service logs are excluded.

```sh
python3 benchmarks/summarize.py
python3 benchmarks/summarize.py --ko
```

## Comparisons

- **December 15, 2026** — Four DGX Sparks before and after tuning. Each cell represents one run. The initial baseline had a mismatched prose response and averaged 69.81 tokens/s on that pair. The table uses the single-request rerun (91.95 tokens/s) for all five single-request metrics and the initial run for concurrency and prefill. The recorded baseline edit reused 2,048 prompt tokens, while the tuned edit reused zero. Interpret this row with care.
- **December 25, 2026** — Four Sparks plus an RTX 5090. Three rounds rotated the order of r48rc4 (control), r49rc3 original and r49rc3 guard16. The CSV retains the control columns. The README uses the median of each r49rc3 metric independently. The two r49rc3 modes shared the same native release manifest and differ in their coordinator routing plan and initial guard.
- **Across dates** — Hardware, transport, software and cache conditions can differ. The comparison with the tuned Spark run measures the combined system change. Use the last column of the Hybrid5 table for the effect of switching modes. Three runs give limited information about variability. Small differences may be noise.

## Metric definitions

| Metric | Calculation |
|---|---|
| Single-request decode | Generated tokens after the first divided by elapsed seconds from first token to end. Prose and code each average two greedy 384-token cases. Sampled decode averages one prose and one code case. |
| Cached follow-up | Decode on a follow-up after priming roughly 43.2k input tokens. The historic test label was 32k. |
| Predicted edit | A 512-token completion with a supplied edit prediction. Treat it as a specialized workload. |
| Concurrent throughput | 256 tokens per stream times the number of streams, divided by whole-batch wall time. At 16 streams the median guard16 run took 10.114 seconds for 4,096 tokens. |
| TTFT p95 | For 16 streams the recorded convention takes the 15th smallest first-token time. The table gives seconds. This order statistic is specific to the benchmark. |
| Cold prefill | Uncached input tokens divided by time to first token. Includes request overhead. The three lengths are 21,607, 64,767 and 173,787 tokens, one fewer each on the initial Spark run. The original labels were 16k, 48k and 128k. |

Throughput improvement is `100 × (new / reference − 1)`. TTFT improvement is `100 × (1 − new / reference)`. The script computes deltas before formatting the displayed columns, using the recorded precision.

## Routing and answer quality

The guard operates on active sequences in a batch. Once all have generated at least 16 tokens, a decode step with at least six rows can use the alternate expert selection. Prefill and explicit copy paths keep ordinary routing. The plan is in [route-guard16](../profiles/r49rc3/route-guard16) and the batch check is in [batch_loop.inc](../src/batch_loop.inc).

A separate small check repeated 32 long problems twice. Both modes scored 60/64 after answer-format normalization and 16/64 under the original strict format check. Seven outputs differed. Consistency on the recorded example assertions went from 76/80 to 74/80. These results do not establish quality equivalence. Choose `original` when comparing against the original routing policy.

## 한국어 요약

12월 15일 Spark 4대의 단일 요청은 첫 기술 설명 응답에 불일치가 있어 재측정한 다섯 지표를 썼습니다. 동시 요청과 프리필은 첫 측정값을 유지했습니다. 코드 편집은 기존 구성에서 2,048토큰을 캐시로 재사용했고 최적화 구성에서는 재사용하지 않았습니다.

12월 25일에는 r48rc4와 r49rc3 두 모드의 순서를 바꿔 가며 각 세 번 실행했습니다. 표에는 r49rc3의 지표별 중앙값을 표시합니다. 단일 디코드는 첫 토큰 이후의 속도, 동시 처리량은 전체 생성 토큰 수를 배치 경과 시간으로 나눈 값입니다. 첫 토큰 p95는 원래 계산 방식에 따라 16개 중 15번째로 짧은 시간입니다. 프리필은 캐시되지 않은 입력 토큰 수를 첫 토큰까지 걸린 시간으로 나눴습니다.

긴 문제 32개를 두 번씩 확인한 결과 두 모드 모두 형식 정규화 후 60/64, 기존의 엄격한 형식 검사에서는 16/64였습니다. 출력이 7건 달랐고 예시의 일관성 검사 통과 수는 80건 중 76건에서 74건으로 줄었습니다. 이 결과만으로 두 모드의 품질이 같다고 단정할 수 없습니다.

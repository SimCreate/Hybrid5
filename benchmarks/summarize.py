"""Print both README comparisons from recorded per-run metrics (standard library only)."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

LABELS = {
    "prose_greedy_avg": ("Decode · prose", "디코드 · 기술 설명"),
    "code_greedy_avg": ("Decode · code", "디코드 · 코드"),
    "sampled_avg": ("Decode · sampled", "디코드 · 샘플링"),
    "warm_32k_tok_s": ("Cached follow-up", "캐시된 후속 요청"),
    "copy_edit_tok_s": ("Predicted edit", "원문 제공 코드 편집"),
    "c4_agg_tok_s": ("4 streams", "동시 4건 합계"),
    "c8_agg_tok_s": ("8 streams", "동시 8건 합계"),
    "c16_agg_tok_s": ("16 streams", "동시 16건 합계"),
    "c16_p95_ttft_s": ("16 streams · TTFT p95 (s)", "동시 16건 · 첫 토큰 p95(초)"),
    "pf_16k_tok_s": ("Prefill · 21.6k", "프리필 · 2.16만"),
    "pf_48k_tok_s": ("Prefill · 64.8k", "프리필 · 6.48만"),
    "pf_128k_tok_s": ("Prefill · 173.8k", "프리필 · 17.38만"),
}


def comparisons(ko=False):
    first = ["| 작업 | 기존 | 최적화 | 개선율 |" if ko else
             "| Workload | Before | Tuned | Improvement |", "|---|---:|---:|---:|"]
    second = ["| 작업 | Spark 4대 | original | guard16 | 4대 대비 | 모드 효과 |" if ko else
              "| Workload | 4 Sparks | original | guard16 | vs 4 Sparks | vs original |",
              "|---|---:|---:|---:|---:|---:|"]
    with Path(__file__).with_name("throughput.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if sorted(x["metric"] for x in rows) != sorted(LABELS):
        raise ValueError("Each workload must occur exactly once")
    for row in rows:
        key = row["metric"]
        name = LABELS[key][int(ko)]
        latency = key.endswith("ttft_s")
        if row["unit"] != ("s" if latency else "tok/s"):
            raise ValueError(f"Unexpected units in {key}")
        values = {k: float(v) for k, v in row.items() if k not in ("metric", "unit")}
        if not all(math.isfinite(v) and v > 0 for v in values.values()):
            raise ValueError(f"Invalid measurement in {key}")
        digits = 3 if latency else (1 if key.startswith("pf_") else 2)

        def show(x):
            return f"{x:,.{digits}f}"

        def improvement(before, after):
            delta = (after / before - 1) * (-100 if latency else 100)
            return f"{delta:+.2f}%"

        base, tuned = values["spark_before"], values["spark_tuned"]
        original, guard = (median(values[f"{mode}_{n}"] for n in (1, 2, 3))
                           for mode in ("original", "guard16"))
        first.append(f"| {name} | {show(base)} | {show(tuned)} | {improvement(base, tuned)} |")
        second.append(f"| {name} | {show(tuned)} | {show(original)} | **{show(guard)}** | "
                      f"{improvement(tuned, guard)} | {improvement(original, guard)} |")
    return "\n".join(first), "\n".join(second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ko", action="store_true")
    args = parser.parse_args()
    print(*comparisons(args.ko), sep="\n\n")

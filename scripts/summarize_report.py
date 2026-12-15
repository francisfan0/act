# print a summary of a bridge run report and exit nonzero on failure

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


# worst comparison per stage across layers and invocations
def stage_rows(rows: list[dict]) -> dict[str, dict]:
    by_stage: dict[str, dict] = {}
    for row in rows:
        phase = "prefill" if row["invocation_id"] == 0 else "decode"
        stage = f"{phase:7} " + re.sub(r"^layer\.\d+\.", "", row["producer"]) + "." + row["tensor"]
        cur = by_stage.get(stage)
        if cur is None or row.get("tolerance_ratio", 1e9) > cur.get("tolerance_ratio", -1):
            by_stage[stage] = row
    return by_stage


def print_checks(by_stage: dict[str, dict]) -> None:
    print("comparisons, pass when every element has |act - ref| <= atol + rtol*|ref|:")
    print(f"{'phase   stage.tensor':48} {'dtype':>7} {'max_abs':>10} {'max_rel':>10} {'atol=rtol':>9} "
          f"{'ratio':>9}  ok")
    for stage, row in by_stage.items():
        if "max_abs" in row:
            print(f"{stage:48} {row['dtype']:>7} {row['max_abs']:10.2e} {row['max_rel']:10.2e} "
                  f"{row['atol']:9.0e} {row['tolerance_ratio']:9.2e}  {'yes' if row['ok'] else 'NO'}")
        else:
            print(f"{stage:48} {row['error']}")


# per-invocation sim ticks parsed from ctl/sink log lines
def sim_ticks(log: str, num_invocations: int) -> list[int | None]:
    ends = [int(m.group(1)) for m in re.finditer(
        r"^\[\s*(\d+)\] <(?:ctl|sink)>\s+(?:decode invocation|generation finished|layer validation passed)",
        log, re.M)]
    if len(ends) != num_invocations:
        return [None] * num_invocations
    start = 0
    spans = []
    for end in ends:
        spans.append(end - start)
        start = end
    return spans


# print hop table per invocation, skipping repeated channel hops
def print_hops(invocations: list[dict]) -> None:
    shown: tuple | None = None
    for inv in invocations:
        hops = inv.get("hops")
        if not hops:
            continue
        channel = tuple((h["src"], h["dst"], h["payload"], h["bits_each"], h["count"], h["bits"])
                        for h in hops if h["kind"] == "channel")
        if channel == shown:
            kv = next(h for h in hops if h["kind"] == "kv_read")
            print(f"invocation {inv['invocation_id']} {inv['phase']}, cache {inv['cache_length']}: "
                  f"same channel hops, {kv['src']} -> {kv['dst']} {kv['bits_each']:,} bits each "
                  f"x {kv['count']} = {kv['bits']:,}")
            continue
        shown = channel
        print(f"hops, invocation {inv['invocation_id']} {inv['phase']}: "
              f"sequence {inv['sequence_length']}, cache {inv['cache_length']} "
              f"(bits each is one delivery; n is how many times the run sends it)")
        print(f"  {'from':<28} {'to':<28} {'payload':<12} {'each':>12} {'n':>4} {'bits':>14}")
        for hop in hops:
            print(f"  {hop['src']:<28} {hop['dst']:<28} {hop['payload']:<12} "
                  f"{hop['bits_each']:12,} {hop['count']:4} {hop['bits']:14,}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="summarize a validation report and exit nonzero on failure")
    parser.add_argument("--checks", action="store_true", help="print every tensor comparison")
    parser.add_argument("run_dir")
    parser.add_argument("log_path")
    args = parser.parse_args(argv)

    log = Path(args.log_path).read_text()
    report_path = Path(args.run_dir) / "report.json"
    problems = []
    if "ASSERTION failed" in log:
        problems.append("actsim reported a failed assertion")
    if not report_path.exists():
        problems.append(f"no report at {report_path}; the sink never ran")
        print(log, file=sys.stderr)
        print("\n".join(problems), file=sys.stderr)
        return 1

    report = json.loads(report_path.read_text())
    print(f"run {report['run_id']} ({report['mode']}, case {report['case']})")

    traffic, transfer = report.get("traffic"), report.get("transfer")
    if traffic:
        for problem in traffic.get("problems", []):
            problems.append(f"traffic: {problem}")
    if transfer:
        for problem in transfer["problems"][:5]:
            problems.append(f"transfer: {problem}")
    if traffic and transfer:
        spans = sim_ticks(log, len(traffic["invocations"]))
        print(f"{'inv':>4} {'phase':8} {'S':>4} {'cache':>5} {'channel bits':>16} {'kv-read bits':>16} "
              f"{'total bits':>16} {'sim ticks':>12}")
        for inv, span in zip(traffic["invocations"], spans):
            ticks = f"{span:12,}" if span is not None else f"{'':>12}"
            print(f"{inv['invocation_id']:4} {inv['phase']:8} {inv['sequence_length']:4} {inv['cache_length']:5} "
                  f"{inv['channel_bits']:16,} {inv['kv_read_bits']:16,} {inv['total_bits']:16,} {ticks}")
        total_ticks = f"{sum(spans):12,}" if all(span is not None for span in spans) else f"{'':>12}"
        print(f"{'all':4} {'':8} {'':4} {'':5} {traffic['channel_bits']:16,} {traffic['kv_read_bits']:16,} "
              f"{traffic['total_bits']:16,} {total_ticks}")
        link, port = transfer["link"], transfer["kv_port"]
        print(f"rates: links {link['bits_per_tick']} bits/tick + {link['latency_ticks']} latency, "
              f"KV port {port['bits_per_tick']} bits/tick + {port['latency_ticks']} latency")
        print_hops(traffic["invocations"])

    rows = report["rows"]
    by_stage = stage_rows(rows)
    failed = [row for row in by_stage.values() if not row["ok"]]
    if args.checks:
        print_checks(by_stage)
    elif failed:
        print(f"{len(failed)} comparison(s) failed:")
        print_checks({stage: row for stage, row in by_stage.items() if not row["ok"]})
    elif rows:
        worst = max(rows, key=lambda row: row.get("tolerance_ratio", float("inf")))
        print(f"numerics: {len(rows)} comparisons within tolerance, worst ratio "
              f"{worst['tolerance_ratio']:.2e} at {worst['producer']}.{worst['tensor']}")
    else:
        print("numerics: nothing compared")

    generation = report.get("generation")
    if generation:
        verdict = "no reference" if generation["agree"] is None else (
            "matches reference" if generation["agree"] else "DIFFERS")
        print(f"prompt {generation['prompt']!r} ({len(generation['prompt_ids'])} tokens) -> "
              f"{generation['text']!r} ({verdict})")
        cache_info = generation["cache_expected"]
        if cache_info["mismatched"]:
            print(f"KV cache: {len(cache_info['mismatched'])} of {cache_info['layers']} layers differ from "
                  f"length {cache_info['valid_length']} version {cache_info['version']}")
    for failure in report["failures"]:
        problems.append(f"bridge failure: {failure}")
    if report["unconsumed_artifacts"]:
        problems.append(f"unconsumed artifacts: {report['unconsumed_artifacts'][:5]}")
    if report["uncommitted_handles"]:
        problems.append(f"uncommitted handles: {report['uncommitted_handles'][:5]}")
    if not report["ok"]:
        problems.append("report marked not ok")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

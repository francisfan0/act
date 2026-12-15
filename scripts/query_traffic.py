# cli to query modeled channel and KV-read bits for Qwen3-0.6B

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.traffic import TrafficError, load_arch, query_generation, query_invocation, query_layer  # noqa: E402


def format_bits(bit_count: int) -> str:
    return f"{bit_count:,} bits ({bit_count // 8:,} B)"


def payload_summary(edges: list[dict]) -> list[dict]:
    order: list[str] = []
    acc: dict[str, dict] = {}
    for edge in edges:
        row = acc.get(edge["payload"])
        if row is None:
            row = {"payload": edge["payload"], "encoding": edge["encoding"], "edges": 0,
                   "elements_each": edge["elements"], "bits_each": edge["bits"], "bits": 0}
            acc[edge["payload"]] = row
            order.append(edge["payload"])
        row["edges"] += 1
        row["bits"] += edge["bits"]
    return [acc[name] for name in order]


def print_edges(edges: list[dict], indent: str = "  ") -> None:
    for edge in edges:
        print(f"{indent}{edge['src']} -> {edge['dst']}: {edge['payload']} "
              f"{edge['elements']:,} x {edge['encoding']} = {format_bits(edge['bits'])}")


def print_invocation(inv: dict, show_edges: bool) -> None:
    arch_layers = inv["layers"]
    print(f"invocation {inv['invocation_id']} {inv['phase']}: batch {inv['batch']}, "
          f"sequence {inv['sequence_length']}, cache {inv['cache_length']} "
          f"(positions {inv['position_start']}..{inv['cache_length'] - 1})")
    enc = inv["encoding"]
    print(f"encoding: activations {enc['activation']} ({enc['activation_bits']} bits), "
          f"token ids {enc['token_id']} ({enc['token_id_bits']} bits)")
    print(f"channel {format_bits(inv['channel_bits'])}")
    print(f"kv read {format_bits(inv['kv_read_bits'])}")
    print(f"total   {format_bits(inv['total_bits'])}")
    print("payloads:")
    for row in payload_summary(inv["edges"]):
        print(f"  {row['payload']:12} {row['edges']:3} edges  {row['elements_each']:,} x {row['encoding']} each  "
              f"{format_bits(row['bits'])}")
    if inv["kv_reads"]:
        first_read = inv["kv_reads"][0]
        print(f"  {'kv_cache':12} {len(inv['kv_reads']):3} reads  "
              f"{first_read['elements']:,} x {first_read['encoding']} each  "
              f"{format_bits(inv['kv_read_bits'])}")
    single_layer = bool(inv["edges"]) and inv["edges"][0]["src"].startswith("reference.layer.")
    if show_edges or single_layer:
        print("edges:")
        print_edges(inv["edges"])
        return
    top = [edge for edge in inv["edges"]
           if not edge["src"].startswith("layer.") and not edge["dst"].startswith("layer.")]
    into_stack = [edge for edge in inv["edges"] if edge["src"] == "embed"]
    print("top level:")
    print_edges(top + into_stack)
    layer_edges = [edge for edge in inv["edges"] if edge["src"].startswith("layer.00.")]
    if layer_edges:
        print("layer.00 (layers 01-26 repeat this, including the fork into the next block):")
        print_edges(layer_edges)
    if arch_layers > 1:
        last_producer = f"layer.{arch_layers - 1:02d}.mlp_residual_add"
        last_edges = [edge for edge in inv["edges"] if edge["src"] == last_producer]
        if last_edges:
            print(f"{last_producer} sends once, to final_norm, instead of forking:")
            print_edges(last_edges)


def print_generation(gen: dict, show_edges: bool) -> None:
    print(f"batch {gen['batch']}, prompt length {gen['prompt_length']}, "
          f"decode steps {gen['decode_steps']}, {gen['layers']} layers")
    enc = gen["encoding"]
    print(f"encoding: activations {enc['activation']} ({enc['activation_bits']} bits), "
          f"token ids {enc['token_id']} ({enc['token_id_bits']} bits)")
    print(f"{'inv':>4} {'phase':8} {'S':>5} {'T':>5} {'channel':>18} {'kv read':>18} {'total':>18}")
    for inv in gen["invocations"]:
        print(f"{inv['invocation_id']:4} {inv['phase']:8} {inv['sequence_length']:5} {inv['cache_length']:5} "
              f"{inv['channel_bits']:18,} {inv['kv_read_bits']:18,} {inv['total_bits']:18,}")
    print(f"{'all':4} {'':8} {'':5} {'':5} {gen['channel_bits']:18,} {gen['kv_read_bits']:18,} {gen['total_bits']:18,}")
    print(f"channel {format_bits(gen['channel_bits'])}")
    print(f"kv read {format_bits(gen['kv_read_bits'])}")
    print(f"total   {format_bits(gen['total_bits'])}")
    print("\nprefill:")
    print_invocation(gen["prefill"], show_edges)
    if gen["decode"] is not None and show_edges:
        print("\ndecode step 1:")
        print_invocation(gen["decode"], True)
    elif gen["decode"] is not None:
        print(f"\ndecode channel traffic stays {format_bits(gen['decode']['channel_bits'])} at sequence length 1. "
              f"The KV read on step 1 is {format_bits(gen['decode']['kv_read_bits'])} and grows with the cache.")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="query modeled channel and KV-read bits for Qwen3-0.6B")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, help="sequence length of one invocation")
    parser.add_argument("--cache", type=int, help="KV length attention reads; defaults to --seq")
    parser.add_argument("--prompt-len", type=int, help="prefill length for a full rollout")
    parser.add_argument("--decode-steps", type=int, default=0, help="cached decode steps after the prompt")
    parser.add_argument("--layer", type=int, help="one block, from the reference source to the layer sink")
    parser.add_argument("--phase", choices=["prefill", "decode"], default="prefill")
    parser.add_argument("--invocation-id", type=int, default=0)
    parser.add_argument("--edges", action="store_true", help="list every channel edge")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.prompt_len is not None and args.seq is not None:
            parser.error("use either --prompt-len or --seq")
        if args.layer is not None and args.prompt_len is not None:
            parser.error("--layer is one invocation; use --seq with it")
        load_arch()
        if args.prompt_len is not None:
            result = query_generation(args.batch, args.prompt_len, args.decode_steps)
        elif args.seq is None:
            parser.error("pass --seq, or --prompt-len with --decode-steps")
        elif args.layer is not None:
            result = query_layer(args.batch, args.seq, args.cache if args.cache is not None else args.seq,
                                 args.layer, phase=args.phase, invocation_id=args.invocation_id)
        else:
            result = query_invocation(args.batch, args.seq, args.cache if args.cache is not None else args.seq,
                                      phase=args.phase, invocation_id=args.invocation_id)
    except TrafficError as exc:
        print(f"traffic: {exc}", file=sys.stderr)
        return 1
    if args.json:
        json.dump(result, sys.stdout, indent=2)
        print()
        return 0
    if "invocations" in result and "prefill" in result:
        print_generation(result, args.edges)
    else:
        print_invocation(result, args.edges)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

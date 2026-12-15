# unit tests for traffic formulas (doesn't load the checkpoint)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.traffic import (  # noqa: E402
    Link,
    TrafficError,
    account,
    check_kv_cache,
    check_records,
    collapse_hops,
    evaluate,
    kv_read_bits,
    load_arch,
    load_link,
    query_generation,
    query_invocation,
    query_layer,
    transfer_time,
)


class FakeDType:
    def __init__(self, floating: bool):
        self.is_floating_point = floating


class FakeTensor:
    def __init__(self, shape, floating=True):
        self.shape = tuple(shape)
        self.dtype = FakeDType(floating)

    def numel(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count


def records_from(expected: dict) -> list[dict]:
    by_producer: dict[str, dict] = {}
    for edge in expected["edges"]:
        row = by_producer.get(edge["src"])
        if row is None:
            row = {
                "producer": edge["src"],
                "invocation_id": expected["invocation_id"],
                "phase": expected["phase"],
                "position_start": expected["position_start"],
                "sequence_length": expected["sequence_length"],
                "batch": expected["batch"],
                "modeled_bits": edge["bits"],
                "deliveries": 0,
                "kv_read_bits": None,
            }
            by_producer[edge["src"]] = row
        row["deliveries"] += 1
    for read in expected["kv_reads"]:
        by_producer[read["dst"]]["kv_read_bits"] = read["bits"]
    return list(by_producer.values())


def logits_bits(query: dict) -> int:
    return next(edge["bits"] for edge in query["edges"] if edge["payload"] == "logits")


def expect_error(fn, needle: str) -> None:
    try:
        fn()
    except TrafficError as exc:
        assert needle in str(exc), exc
        return
    raise AssertionError(f"expected TrafficError containing {needle!r}")


def main() -> None:
    arch = load_arch()
    assert arch.q_width == 2048 and arch.kv_width == 1024
    assert arch.activation_bits == 16 and arch.token_bits == 64

    inv = query_invocation(1, 4, 4, phase="prefill")
    num_layers = arch.layers
    assert len(inv["edges"]) == 1 + 2 + num_layers * 10 + (num_layers - 1) * 2 + 4
    assert len(inv["kv_reads"]) == num_layers
    assert inv["channel_bits"] == sum(e["bits"] for e in inv["edges"])
    assert inv["total_bits"] == inv["channel_bits"] + inv["kv_read_bits"]

    modules_out = sum(m["out_channel_bits"] for m in inv["modules"])
    modules_in = sum(m["in_channel_bits"] for m in inv["modules"])
    assert modules_out == modules_in == inv["channel_bits"]
    assert sum(m["kv_read_bits"] for m in inv["modules"]) == inv["kv_read_bits"]

    proj = next(e["elements"] for e in inv["edges"] if e["payload"] == "qkv_proj")
    heads = next(e["elements"] for e in inv["edges"] if e["payload"] == "qkv_heads")
    assert proj == heads == 4 * (arch.q_width + 2 * arch.kv_width)

    embed = [e for e in inv["edges"] if e["src"] == "embed"]
    assert len(embed) == 2 and embed[0]["bits"] == embed[1]["bits"] == 4 * arch.hidden * 16
    resid = [e for e in inv["edges"] if e["src"] == "layer.00.attention_residual_add"]
    assert len(resid) == 2
    early = [e for e in inv["edges"] if e["src"] == "layer.00.mlp_residual_add"]
    last = [e for e in inv["edges"] if e["src"] == f"layer.{num_layers - 1:02d}.mlp_residual_add"]
    assert len(early) == 2 and len(last) == 1 and last[0]["dst"] == "final_norm"

    short = query_invocation(1, 1, 1)
    long = query_invocation(1, 32, 32)
    assert logits_bits(short) == logits_bits(long) == arch.vocab * 16
    assert next(e["bits"] for e in long["edges"] if e["payload"] == "input_ids") == 32 * 64
    assert next(e["bits"] for e in long["edges"] if e["payload"] == "token_id") == 64

    grown = query_invocation(1, 4, 100)
    assert grown["channel_bits"] == inv["channel_bits"]
    assert grown["kv_read_bits"] == inv["kv_read_bits"] // 4 * 100
    q_edge = next(e for e in grown["edges"] if e["payload"] == "q_descriptor" and e["src"] == "layer.00.cache_update")
    assert q_edge["elements"] == arch.heads * 4 * arch.head_dim
    assert grown["kv_read_bits"] == num_layers * 2 * arch.kv_heads * 100 * arch.head_dim * 16

    wide = query_invocation(2, 4, 4)
    assert wide["channel_bits"] == 2 * inv["channel_bits"]
    assert wide["kv_read_bits"] == 2 * inv["kv_read_bits"]

    decode = query_invocation(1, 1, 9, phase="decode", invocation_id=4)
    assert decode["edges"][0]["src"] == "controller"
    assert decode["position_start"] == 8

    gen = query_generation(1, 5, 3)
    assert [(i["sequence_length"], i["cache_length"]) for i in gen["invocations"]] == [
        (5, 5), (1, 6), (1, 7), (1, 8)]
    assert gen["decode"]["edges"][0]["src"] == "controller"
    assert gen["channel_bits"] == sum(i["channel_bits"] for i in gen["invocations"])
    # decode channel traffic stays flat as the cache grows
    assert gen["invocations"][1]["channel_bits"] == gen["invocations"][3]["channel_bits"]
    assert gen["invocations"][3]["kv_read_bits"] > gen["invocations"][1]["kv_read_bits"]

    layer = query_layer(1, 4, 4, 2)
    assert layer["edges"][0]["src"] == "reference.layer.02.input"
    assert layer["edges"][-1]["dst"] == "layer_sink"
    assert len(layer["kv_reads"]) == 1
    hops = collapse_hops(inv["edges"], inv["kv_reads"])
    assert sum(h["bits"] for h in hops if h["kind"] == "channel") == inv["channel_bits"]
    assert sum(h["bits"] for h in hops if h["kind"] == "kv_read") == inv["kv_read_bits"]
    inside = next(h for h in hops if h["src"] == "qkv_projection" and h["dst"] == "qk_norm_rope")
    assert inside["count"] == num_layers and inside["bits_each"] == proj * 16
    boundary = [h for h in hops if h["dst"].startswith("next ")]
    assert sorted(h["count"] for h in boundary) == [num_layers - 1, num_layers - 1]
    assert [h for h in hops if h["dst"] == "final_norm"][0]["count"] == 1
    summary = evaluate(records_from(inv), "model")
    assert summary["problems"] == []
    assert summary["invocations"][0]["hops"] == hops
    assert evaluate(records_from(layer), "layer", 2)["problems"] == []
    broken = records_from(layer)
    broken[0]["deliveries"] = 1
    assert evaluate(broken, "layer", 2)["problems"]

    hidden = account("input_norm", {"hidden": FakeTensor((1, 4, arch.hidden))}, 4)
    assert hidden["bits"] == 4 * arch.hidden * 16
    q_tensor = FakeTensor((1, arch.heads, 4, arch.head_dim))
    cached = account("cache_update", {
        "q": q_tensor,
        "cache_k": FakeTensor((1, arch.kv_heads, 100, arch.head_dim)),
        "cache_v": FakeTensor((1, arch.kv_heads, 100, arch.head_dim)),
    }, 4)
    assert cached["bits"] == q_tensor.numel() * 16
    assert [row["name"] for row in cached["omitted"]] == ["cache_k", "cache_v"]
    ids = account("input_ids", {"input_ids": FakeTensor((1, 4), floating=False)}, 4)
    assert ids["bits"] == 4 * 64
    assert check_kv_cache(1, 100, arch.kv_heads * 100 * arch.head_dim, arch.kv_heads * 100 * arch.head_dim) == (
        2 * arch.kv_heads * 100 * arch.head_dim * 16)
    link = Link(bits_per_tick=64, latency_ticks=5, ticks_per_step=20)
    assert transfer_time(64 * 35, link) == (2, 40)
    assert transfer_time(64 * 15, link) == (1, 20)
    assert transfer_time(64 * 15 + 1, link) == (2, 40)
    assert load_link().ticks_per_step == 20
    assert load_link("kv_read").ticks_per_step == 20
    assert kv_read_bits(1, 100) == grown["kv_read_bits"] // num_layers

    expect_error(lambda: account("input_norm", {"hidden": FakeTensor((1, 3, arch.hidden))}, 4), "expected")
    expect_error(lambda: query_invocation(1, 4, 3), "shorter than sequence")
    missing = check_records([], inv)
    assert any("missing producers" in item for item in missing), missing
    print(f"traffic formulas ok: prefill S=4 channel {inv['channel_bits']:,} bits, "
          f"kv read {inv['kv_read_bits']:,} bits")


if __name__ == "__main__":
    main()

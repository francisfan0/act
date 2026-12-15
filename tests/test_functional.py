# in-process tests for the functional backend (needs the 'capital' reference capture)

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from runtime import functional as F  # noqa: E402
from runtime.traffic import evaluate as evaluate_traffic  # noqa: E402
from runtime.traffic import load_arch  # noqa: E402

LAYER = 2
OPS = F.OPS


def cid(op: str, layer: int = LAYER) -> int:
    return layer * 16 + OPS[op]


def step(rt, op, *inputs, layer=LAYER):
    for t in inputs:
        rt.transfer(t)
    if op == "attention":
        rt.kv_read(inputs[0])
    return rt.commit(cid(op, layer), rt.compute(cid(op, layer), tuple(inputs)))


# drive one block in graph order and return its output token
def run_layer(rt) -> int:
    block_in = rt.source_layer_input(LAYER)
    rt.fork(block_in, 2)
    tok = step(rt, "input_norm", block_in)
    for op in ("qkv_projection", "qk_norm_rope", "cache_update", "attention", "attention_output_projection"):
        tok = step(rt, op, tok)
    attn_resid = step(rt, "attention_residual_add", tok, block_in)
    rt.fork(attn_resid, 2)
    mlp_out = step(rt, "mlp", step(rt, "post_attention_norm", attn_resid))
    return step(rt, "mlp_residual_add", mlp_out, attn_resid)


def fresh(model_from=None):
    rt = F.Runtime(run_id="test", run_dir=Path(tempfile.mkdtemp()), case="capital")
    if model_from is not None:
        rt.model, rt.tokenizer = model_from.model, model_from.tokenizer
    rt.ensure_reference()
    rt.ensure_model()
    return rt


def expect_error(fn, needle):
    try:
        fn()
    except F.BridgeError as exc:
        assert needle in str(exc), f"expected {needle!r} in {exc}"
        return
    raise AssertionError(f"expected BridgeError containing {needle!r}")


def traffic_records(rt):
    return [{
        "producer": a.producer,
        "invocation_id": a.identity.invocation_id,
        "phase": a.identity.phase,
        "position_start": a.identity.position_start,
        "sequence_length": a.identity.sequence_length,
        "batch": a.meta["modeled_batch"],
        "modeled_bits": a.modeled_bits,
        "deliveries": a.deliveries,
        "kv_read_bits": a.meta.get("kv_read_bits"),
    } for a in rt.artifacts[1:] if a]


def main():
    torch.set_grad_enabled(False)
    base = fresh()

    # full layer matches reference and consumes every artifact once
    out = run_layer(base)
    rows = base.compare()["rows"]
    assert rows and all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]
    assert all(a.consumers_remaining == 0 for a in base.artifacts[1:] if a and a.token_id != out)
    summary = evaluate_traffic(traffic_records(base), "layer", LAYER)
    assert summary["problems"] == [], summary["problems"]
    cache = next(a for a in base.artifacts[1:] if a and a.output_port == "cache_update")
    assert cache.modeled_bits == base.tensor(cache.tensors["q"]).numel() * 16
    assert "cache_k" in cache.tensors and "cache_v" in cache.tensors
    attn = next(a for a in base.artifacts[1:] if a and a.output_port == "attention")
    assert attn.meta["kv_read_bits"] == summary["kv_read_bits"]
    assert base.kv_charges == {cache.token_id: summary["kv_read_bits"]}
    expect_error(lambda: base.kv_read(cache.token_id), "charged twice")
    expect_error(lambda: base.kv_read(attn.token_id), "needs a cache_update token")
    assert base.transfer_summary()["problems"], "the sink's link has not run yet"
    hidden = base.artifact(out).modeled_bits
    steps = base.transfer(out) - 1
    assert steps * F.LINK.ticks_per_step >= hidden // F.LINK.bits_per_tick + F.LINK.latency_ticks
    links = base.transfer_summary()
    assert links["problems"] == [] and links["bits"] == summary["channel_bits"], links
    expect_error(lambda: base.transfer(out), "already sent")
    assert base.finish_layer(out) == 1
    print(f"layer {LAYER}: {len(rows)} comparisons ok, traffic {summary['total_bits']:,} bits")

    # make sure a 1e-3 perturbation actually gets caught
    rt = fresh(base)
    run_layer(rt)
    mlp = next(a for a in rt.artifacts[1:] if a and a.producer.endswith(".mlp"))
    rt.tensors[mlp.tensors["hidden"]] += 1e-3
    bad = [r for r in rt.compare()["rows"] if not r["ok"]]
    assert [r["producer"] for r in bad] == [mlp.producer], bad
    print(f"perturbation detected at {bad[0]['producer']} (tolerance ratio {bad[0]['tolerance_ratio']:.1f})")

    # rejecting duplicate cache appends at commit
    rt = fresh(base)
    block_in = rt.source_layer_input(LAYER)
    rt.fork(block_in, 2)
    heads = step(rt, "qk_norm_rope", step(rt, "qkv_projection", step(rt, "input_norm", block_in)))
    rt.artifact(heads).consumers_remaining = 2
    step(rt, "cache_update", heads)
    handle = rt.compute(cid("cache_update"), (heads,))
    expect_error(lambda: rt.commit(cid("cache_update"), handle), "duplicate or missing append")
    print("duplicate cache append rejected")

    # rejecting delivery past registered consumer count
    expect_error(lambda: rt.compute(cid("cache_update"), (heads,)), "no consumers left")
    print("repeated delivery rejected")

    # rejecting joins across different invocations
    rt = fresh(base)
    tok_a = rt.source_layer_input(LAYER)
    tok_b = rt.source_layer_input(LAYER)
    other = rt.artifact(tok_b)
    other.identity = F.Identity(other.identity.run_id, other.identity.request_id, 1, "decode",
                                other.identity.position_start, other.identity.sequence_length)
    expect_error(lambda: rt.compute(cid("attention_residual_add"), (tok_a, tok_b)), "join identity mismatch")
    print("mismatched join rejected")

    # rejecting stale cache version in attention
    rt = fresh(base)
    block_in = rt.source_layer_input(LAYER)
    rt.fork(block_in, 2)
    tok = step(rt, "input_norm", block_in)
    for op in ("qkv_projection", "qk_norm_rope", "cache_update"):
        tok = step(rt, op, tok)
    rt.kv[("test", 1, LAYER)].version += 1
    expect_error(lambda: rt.compute(cid("attention"), (tok,)), "stale cache version")
    print("stale cache version rejected")

    # rejecting attention if KV read wasn't charged first
    rt = fresh(base)
    block_in = rt.source_layer_input(LAYER)
    rt.fork(block_in, 2)
    tok = step(rt, "input_norm", block_in)
    for op in ("qkv_projection", "qk_norm_rope", "cache_update"):
        tok = step(rt, op, tok)
    expect_error(lambda: rt.compute(cid("attention"), (tok,)), "KV read charged None")
    print("attention without a KV read rejected")

    # missing token ids and wrong-component commits
    expect_error(lambda: rt.artifact(9999), "missing token id 9999")
    handle = rt.compute(cid("input_norm"), (rt.source_layer_input(LAYER),))
    expect_error(lambda: rt.commit(cid("mlp"), handle), "belongs to component")
    print("missing token and wrong-component commit rejected")

    arch = load_arch()
    rt = fresh(base)
    src = rt.source_prompt(1)
    seq = rt.artifact(src).identity.sequence_length
    assert rt.artifact(src).modeled_bits == seq * arch.token_bits
    top = F.TOP_BASE * 16
    ops = F.TOP_OPS
    emb = rt.commit(top + ops["embed"], rt.compute(top + ops["embed"], (src,)))
    norm = rt.commit(top + ops["final_norm"], rt.compute(top + ops["final_norm"], (emb,)))
    logits = rt.commit(top + ops["lm_head"], rt.compute(top + ops["lm_head"], (norm,)))
    sel = rt.commit(top + ops["select"], rt.compute(top + ops["select"], (logits,)))
    assert rt.artifact(emb).modeled_bits == seq * arch.hidden * arch.activation_bits
    assert rt.artifact(norm).modeled_bits == seq * arch.hidden * arch.activation_bits
    assert rt.artifact(logits).modeled_bits == arch.vocab * arch.activation_bits
    assert tuple(rt.tensor(rt.artifact(logits).tensors["logits"]).shape) == (1, arch.vocab)
    assert rt.artifact(sel).modeled_bits == arch.token_bits
    print("embed, final norm, logits, and selected token match the bf16 / int64 widths")
    print("functional tests passed")


if __name__ == "__main__":
    main()

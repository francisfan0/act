# modeled channel and KV-read bit counts for Qwen3-0.6B (bf16 activations, int64 token ids)
# cache_len is position_start + seq (cache size after this invocation appends)

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from runtime.model import load_json

FLOAT = "float"
TOKEN = "token"

# output port -> logical channel payload (cache_k/cache_v stay in KV state, not sent)
PORT_PAYLOAD = {
    "input_ids": "input_ids",
    "hidden": "hidden",
    "embed": "hidden",
    "input_norm": "hidden",
    "qkv_projection": "qkv_proj",
    "qk_norm_rope": "qkv_heads",
    "cache_update": "q_descriptor",
    "attention": "attn_heads",
    "attention_output_projection": "hidden",
    "attention_residual_add": "hidden",
    "post_attention_norm": "hidden",
    "mlp": "hidden",
    "mlp_residual_add": "hidden",
    "final_norm": "hidden",
    "lm_head": "logits",
    "select": "token_id",
}

# kept on the artifact for reference checks, not sent on the channel
OMITTED = {"cache_update": ("cache_k", "cache_v")}
OMITTED_REASON = "retained cache snapshot, not sent on the channel"


class TrafficError(Exception):
    pass


@dataclass(frozen=True)
class Arch:
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    activation_encoding: str
    activation_bits: int
    token_encoding: str
    token_bits: int

    @property
    def q_width(self) -> int:
        # head_dim is explicit in config, not hidden // heads
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim


def load_arch() -> Arch:
    model = load_json("model.json")
    enc = load_json("traffic.json")
    arch = Arch(
        layers=model["num_hidden_layers"],
        hidden=model["hidden_size"],
        heads=model["num_attention_heads"],
        kv_heads=model["num_key_value_heads"],
        head_dim=model["head_dim"],
        vocab=model["vocab_size"],
        activation_encoding=enc["activation_encoding"],
        activation_bits=enc["activation_bits"],
        token_encoding=enc["token_id_encoding"],
        token_bits=enc["token_id_bits"],
    )
    if arch.activation_bits % 8 or arch.token_bits % 8:
        raise TrafficError("encoding widths must be a whole number of bytes")
    if min(arch.layers, arch.hidden, arch.heads, arch.kv_heads, arch.head_dim, arch.vocab) < 1:
        raise TrafficError("model dimensions used for traffic must be positive")
    return arch


@dataclass(frozen=True)
class Link:
    bits_per_tick: int
    latency_ticks: int
    ticks_per_step: int


def load_link(section: str = "transfer") -> Link:
    timing = load_json("timing.json")
    cfg = timing[section]
    # each countdown step is one guard and one assignment
    link = Link(cfg["bits_per_tick"], cfg["latency_ticks"], 2 * timing["act_statement_delay"])
    if link.bits_per_tick < 1 or link.latency_ticks < 0 or link.ticks_per_step < 1:
        raise TrafficError(f"invalid transfer link {link}")
    return link


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


# returns (countdown steps, simulated ticks) for one link delivery
def transfer_time(bits: int, link: Link) -> tuple[int, int]:
    ticks = link.latency_ticks + _ceil_div(bits, link.bits_per_tick)
    steps = _ceil_div(ticks, link.ticks_per_step)
    return steps, steps * link.ticks_per_step


def _width(arch: Arch, kind: str) -> int:
    return arch.activation_bits if kind == FLOAT else arch.token_bits


def _encoding_name(arch: Arch, kind: str) -> str:
    return arch.activation_encoding if kind == FLOAT else arch.token_encoding


# maps payload name -> list of (tensor name, kind, shape fn)
def _rules(arch: Arch) -> dict[str, list[tuple]]:
    hidden, head_dim = arch.hidden, arch.head_dim
    num_heads, num_kv_heads, vocab = arch.heads, arch.kv_heads, arch.vocab
    q_width, kv_width = arch.q_width, arch.kv_width
    return {
        "hidden": [("hidden", FLOAT, lambda b, s: (b, s, hidden))],
        "qkv_proj": [
            ("q", FLOAT, lambda b, s: (b, s, q_width)),
            ("k", FLOAT, lambda b, s: (b, s, kv_width)),
            ("v", FLOAT, lambda b, s: (b, s, kv_width)),
        ],
        "qkv_heads": [
            ("q", FLOAT, lambda b, s: (b, num_heads, s, head_dim)),
            ("k", FLOAT, lambda b, s: (b, num_kv_heads, s, head_dim)),
            ("v", FLOAT, lambda b, s: (b, num_kv_heads, s, head_dim)),
        ],
        "q_descriptor": [("q", FLOAT, lambda b, s: (b, num_heads, s, head_dim))],
        "attn_heads": [("hidden_heads", FLOAT, lambda b, s: (b, s, q_width))],
        "logits": [("logits", FLOAT, lambda b, s: (b, vocab))],
        "token_id": [("token_id", TOKEN, lambda b, s: (b,))],
        "input_ids": [("input_ids", TOKEN, lambda b, s: (b, s))],
    }


def _elements(shape: tuple[int, ...]) -> int:
    n = 1
    for dim in shape:
        n *= dim
    return n


# returns (elements, bits, encoding) for one copy of a payload
def payload_bits(payload: str, batch: int, seq: int, arch: Arch | None = None) -> tuple[int, int, str]:
    arch = arch or load_arch()
    rules = _rules(arch)[payload]
    kind = rules[0][1]
    elements = 0
    for _name, rule_kind, shape_fn in rules:
        if rule_kind != kind:
            raise TrafficError(f"payload {payload} mixes encodings")
        elements += _elements(shape_fn(batch, seq))
    return elements, elements * _width(arch, kind), _encoding_name(arch, kind)


# compute bits for a commit's tensors and check shapes against the formula
def account(port: str, tensors: dict, seq: int, arch: Arch | None = None) -> dict:
    arch = arch or load_arch()
    if port not in PORT_PAYLOAD:
        raise TrafficError(f"no traffic rule for output port {port}")
    if seq < 1:
        raise TrafficError(f"sequence length must be positive, got {seq}")
    payload = PORT_PAYLOAD[port]
    rules = _rules(arch)[payload]
    omitted = OMITTED.get(port, ())
    present = set(tensors)
    expected = {name for name, _kind, _fn in rules}
    extra = present - expected - set(omitted)
    missing = expected - present
    if extra or missing:
        raise TrafficError(f"port {port} tensors {sorted(present)}, expected {sorted(expected)}"
                           + (f" plus optional {list(omitted)}" if omitted else ""))
    batch = int(tensors[rules[0][0]].shape[0])
    if batch < 1:
        raise TrafficError(f"port {port} batch {batch}")
    rows = []
    total = 0
    for name, kind, shape_fn in rules:
        tensor = tensors[name]
        want = shape_fn(batch, seq)
        if tuple(tensor.shape) != want:
            raise TrafficError(f"port {port} tensor {name} shape {tuple(tensor.shape)}, expected {want}")
        floating = bool(tensor.dtype.is_floating_point)
        if floating != (kind == FLOAT):
            raise TrafficError(f"port {port} tensor {name} is {'floating' if floating else 'integer'}, "
                               f"expected {'floating' if kind == FLOAT else 'integer'}")
        elements = int(tensor.numel())
        if elements != _elements(want):
            raise TrafficError(f"port {port} tensor {name} has {elements} elements, shape {want}")
        bits = elements * _width(arch, kind)
        rows.append({"name": name, "shape": list(want), "elements": elements,
                     "encoding": _encoding_name(arch, kind), "bits": bits})
        total += bits
    omitted_rows = []
    for name in omitted:
        if name not in tensors:
            continue
        tensor = tensors[name]
        omitted_rows.append({"name": name, "shape": list(tensor.shape), "elements": int(tensor.numel()),
                             "reason": OMITTED_REASON})
    return {"batch": batch, "payload": payload, "bits": total, "tensors": rows, "omitted": omitted_rows}


# verify K/V cache element counts and return KV read bits
def check_kv_cache(batch: int, cache_len: int, k_numel: int, v_numel: int, arch: Arch | None = None) -> int:
    arch = arch or load_arch()
    expected_per_tensor = batch * arch.kv_heads * cache_len * arch.head_dim
    if k_numel != expected_per_tensor or v_numel != expected_per_tensor:
        raise TrafficError(f"KV cache has K {k_numel} and V {v_numel} elements, "
                           f"formula {expected_per_tensor} each for batch {batch} cache length {cache_len}")
    return kv_read_bits(batch, cache_len, arch)


def kv_read_bits(batch: int, cache_len: int, arch: Arch | None = None) -> int:
    arch = arch or load_arch()
    return 2 * batch * arch.kv_heads * cache_len * arch.head_dim * arch.activation_bits


def _require_positive(batch: int, seq: int, cache: int) -> None:
    if batch < 1 or seq < 1:
        raise TrafficError(f"batch and sequence length must be positive, got batch {batch} seq {seq}")
    if cache < seq:
        raise TrafficError(f"cache length {cache} is shorter than sequence length {seq}; "
                           "attention reads the cache after this invocation's tokens are appended")


def _edge(src: str, dst: str, payload: str, batch: int, seq: int, arch: Arch) -> dict:
    elements, bits, encoding = payload_bits(payload, batch, seq, arch)
    return {"src": src, "dst": dst, "payload": payload, "elements": elements, "encoding": encoding,
            "bits": bits, "bytes": bits // 8, "kind": "channel"}


def _internal(prefix: str, batch: int, seq: int, arch: Arch) -> list[dict]:
    pairs = (
        (f"{prefix}.input_norm", f"{prefix}.qkv_projection", "hidden"),
        (f"{prefix}.qkv_projection", f"{prefix}.qk_norm_rope", "qkv_proj"),
        (f"{prefix}.qk_norm_rope", f"{prefix}.cache_update", "qkv_heads"),
        (f"{prefix}.cache_update", f"{prefix}.attention", "q_descriptor"),
        (f"{prefix}.attention", f"{prefix}.attention_output_projection", "attn_heads"),
        (f"{prefix}.attention_output_projection", f"{prefix}.attention_residual_add", "hidden"),
        (f"{prefix}.attention_residual_add", f"{prefix}.post_attention_norm", "hidden"),
        (f"{prefix}.attention_residual_add", f"{prefix}.mlp_residual_add", "hidden"),
        (f"{prefix}.post_attention_norm", f"{prefix}.mlp", "hidden"),
        (f"{prefix}.mlp", f"{prefix}.mlp_residual_add", "hidden"),
    )
    return [_edge(src, dst, payload, batch, seq, arch) for src, dst, payload in pairs]


def _kv(prefix: str, batch: int, cache: int, arch: Arch) -> dict:
    elements = 2 * batch * arch.kv_heads * cache * arch.head_dim
    bits = elements * arch.activation_bits
    return {"src": f"{prefix}.kv_cache", "dst": f"{prefix}.attention", "payload": "kv_cache",
            "elements": elements, "encoding": arch.activation_encoding, "bits": bits,
            "bytes": bits // 8, "kind": "kv_read"}


def _modules(edges: list[dict], kv_reads: list[dict]) -> list[dict]:
    order: list[str] = []
    acc: dict[str, dict] = {}

    def touch(name: str) -> dict:
        row = acc.get(name)
        if row is None:
            row = {"name": name, "in_channel_bits": 0, "out_channel_bits": 0, "kv_read_bits": 0}
            acc[name] = row
            order.append(name)
        return row

    for edge in edges:
        touch(edge["src"])["out_channel_bits"] += edge["bits"]
        touch(edge["dst"])["in_channel_bits"] += edge["bits"]
    for read in kv_reads:
        touch(read["dst"])["kv_read_bits"] += read["bits"]
    return [acc[name] for name in order]


def _encoding(arch: Arch) -> dict:
    return {"activation": arch.activation_encoding, "activation_bits": arch.activation_bits,
            "token_id": arch.token_encoding, "token_id_bits": arch.token_bits}


def _pack(edges: list[dict], kv_reads: list[dict], batch: int, seq: int, cache: int,
          phase: str, invocation_id: int, arch: Arch) -> dict:
    channel = sum(edge["bits"] for edge in edges)
    kv = sum(read["bits"] for read in kv_reads)
    return {
        "batch": batch,
        "sequence_length": seq,
        "cache_length": cache,
        "position_start": cache - seq,
        "phase": phase,
        "invocation_id": invocation_id,
        "layers": arch.layers,
        "encoding": _encoding(arch),
        "edges": edges,
        "kv_reads": kv_reads,
        "modules": _modules(edges, kv_reads),
        "channel_bits": channel,
        "channel_bytes": channel // 8,
        "kv_read_bits": kv,
        "kv_read_bytes": kv // 8,
        "total_bits": channel + kv,
        "total_bytes": (channel + kv) // 8,
    }


# full-model channel edges and KV reads for one prefill or decode step
def query_invocation(batch: int, seq: int, cache: int, *, phase: str = "prefill",
                     invocation_id: int = 0, arch: Arch | None = None) -> dict:
    arch = arch or load_arch()
    _require_positive(batch, seq, cache)
    if phase == "prefill":
        src = "source"
    elif phase == "decode":
        src = "controller"
    else:
        raise TrafficError(f"phase must be prefill or decode, got {phase}")
    edges = [
        _edge(src, "embed", "input_ids", batch, seq, arch),
        _edge("embed", "layer.00.input_norm", "hidden", batch, seq, arch),
        _edge("embed", "layer.00.attention_residual_add", "hidden", batch, seq, arch),
    ]
    for i in range(arch.layers):
        prefix = f"layer.{i:02d}"
        edges.extend(_internal(prefix, batch, seq, arch))
        if i + 1 < arch.layers:
            nxt = f"layer.{i + 1:02d}"
            edges.append(_edge(f"{prefix}.mlp_residual_add", f"{nxt}.input_norm", "hidden", batch, seq, arch))
            edges.append(_edge(f"{prefix}.mlp_residual_add", f"{nxt}.attention_residual_add",
                               "hidden", batch, seq, arch))
        else:
            edges.append(_edge(f"{prefix}.mlp_residual_add", "final_norm", "hidden", batch, seq, arch))
    edges.append(_edge("final_norm", "lm_head", "hidden", batch, seq, arch))
    edges.append(_edge("lm_head", "select", "logits", batch, seq, arch))
    edges.append(_edge("select", "controller", "token_id", batch, seq, arch))
    kv_reads = [_kv(f"layer.{i:02d}", batch, cache, arch) for i in range(arch.layers)]
    return _pack(edges, kv_reads, batch, seq, cache, phase, invocation_id, arch)


# single-block traffic from reference source to layer sink
def query_layer(batch: int, seq: int, cache: int, layer: int, *, phase: str = "prefill",
                invocation_id: int = 0, arch: Arch | None = None) -> dict:
    arch = arch or load_arch()
    _require_positive(batch, seq, cache)
    if not 0 <= layer < arch.layers:
        raise TrafficError(f"layer {layer} is outside 0..{arch.layers - 1}")
    prefix = f"layer.{layer:02d}"
    src = f"reference.layer.{layer:02d}.input"
    edges = [
        _edge(src, f"{prefix}.input_norm", "hidden", batch, seq, arch),
        _edge(src, f"{prefix}.attention_residual_add", "hidden", batch, seq, arch),
        *_internal(prefix, batch, seq, arch),
        _edge(f"{prefix}.mlp_residual_add", "layer_sink", "hidden", batch, seq, arch),
    ]
    return _pack(edges, [_kv(prefix, batch, cache, arch)], batch, seq, cache, phase, invocation_id, arch)


# prefill plus decode_steps cached decode invocations (ignores early EOS)
def query_generation(batch: int, prompt_len: int, decode_steps: int, arch: Arch | None = None) -> dict:
    arch = arch or load_arch()
    if prompt_len < 1 or decode_steps < 0:
        raise TrafficError(f"prompt length must be positive and decode steps non-negative, "
                           f"got prompt {prompt_len} decode {decode_steps}")
    full = [query_invocation(batch, prompt_len, prompt_len, phase="prefill", invocation_id=0, arch=arch)]
    for step in range(1, decode_steps + 1):
        full.append(query_invocation(batch, 1, prompt_len + step, phase="decode",
                                     invocation_id=step, arch=arch))
    summary_fields = ("invocation_id", "phase", "batch", "sequence_length", "cache_length", "position_start",
                      "channel_bits", "channel_bytes", "kv_read_bits", "kv_read_bytes", "total_bits", "total_bytes")
    channel = sum(inv["channel_bits"] for inv in full)
    kv = sum(inv["kv_read_bits"] for inv in full)
    return {
        "batch": batch,
        "prompt_length": prompt_len,
        "decode_steps": decode_steps,
        "layers": arch.layers,
        "encoding": _encoding(arch),
        "invocations": [{key: inv[key] for key in summary_fields} for inv in full],
        "prefill": full[0],
        "decode": full[1] if len(full) > 1 else None,
        "channel_bits": channel,
        "channel_bytes": channel // 8,
        "kv_read_bits": kv,
        "kv_read_bytes": kv // 8,
        "total_bits": channel + kv,
        "total_bytes": (channel + kv) // 8,
    }


# split module name into (layer, role), with layer=None outside the block stack
def _endpoint(name: str) -> tuple[int | None, str]:
    if name.startswith("layer."):
        _prefix, layer, role = name.split(".", 2)
        return int(layer), role
    if name.startswith("reference.layer."):
        return int(name.split(".")[2]), "reference"
    return None, name


# group identical hops across layers into one row with a count
def collapse_hops(edges: list[dict], kv_reads: list[dict]) -> list[dict]:
    order: list[tuple] = []
    acc: dict[tuple, dict] = {}

    def add(src: str, dst: str, payload: str, bits: int, kind: str) -> None:
        key = (src, dst, payload, bits, kind)
        row = acc.get(key)
        if row is None:
            row = {"src": src, "dst": dst, "payload": payload, "bits_each": bits, "count": 0, "kind": kind}
            acc[key] = row
            order.append(key)
        row["count"] += 1

    for edge in edges:
        src_layer, src = _endpoint(edge["src"])
        dst_layer, dst = _endpoint(edge["dst"])
        if src_layer is not None and dst_layer is not None and src_layer != dst_layer:
            dst = f"next {dst}"
        add(src, dst, edge["payload"], edge["bits"], "channel")
    for read in kv_reads:
        _layer, src = _endpoint(read["src"])
        _layer, dst = _endpoint(read["dst"])
        add(src, dst, read["payload"], read["bits"], "kv_read")
    rows = [acc[key] for key in order]
    for row in rows:
        row["bits"] = row["bits_each"] * row["count"]
    return rows


# compare one invocation's committed artifacts against expected traffic
def check_records(records: list[dict], expected: dict) -> list[str]:
    problems = []
    by_producer: dict[str, dict] = {}
    for rec in records:
        producer = rec["producer"]
        if producer in by_producer:
            problems.append(f"duplicate producer {producer}")
        by_producer[producer] = rec
    expected_deliveries = Counter(edge["src"] for edge in expected["edges"])
    missing = set(expected_deliveries) - set(by_producer)
    extra = set(by_producer) - set(expected_deliveries)
    if missing:
        problems.append(f"missing producers: {sorted(missing)}")
    if extra:
        problems.append(f"unexpected producers: {sorted(extra)}")
    seen = set()
    for edge in expected["edges"]:
        rec = by_producer.get(edge["src"])
        if rec is None or edge["src"] in seen:
            continue
        seen.add(edge["src"])
        if rec["modeled_bits"] != edge["bits"]:
            problems.append(f"{edge['src']}: commit modeled_bits {rec['modeled_bits']}, "
                            f"formula {edge['bits']} ({edge['payload']})")
    for src, expected_count in expected_deliveries.items():
        rec = by_producer.get(src)
        if rec is not None and rec["deliveries"] != expected_count:
            problems.append(f"{src}: delivered to {rec['deliveries']} consumers, formula {expected_count}")
    for read in expected["kv_reads"]:
        rec = by_producer.get(read["dst"])
        if rec is None:
            problems.append(f"no artifact for KV reader {read['dst']}")
            continue
        if rec.get("kv_read_bits") != read["bits"]:
            problems.append(f"{read['dst']}: kv_read_bits {rec.get('kv_read_bits')}, formula {read['bits']}")
    return problems


# roll committed records up per invocation and verify against the formulas
def evaluate(records: list[dict], topology: str, layer: int | None = None, arch: Arch | None = None) -> dict:
    arch = arch or load_arch()
    if topology not in ("model", "layer"):
        raise TrafficError(f"topology must be model or layer, got {topology}")
    groups: dict[int, list[dict]] = {}
    for rec in records:
        groups.setdefault(rec["invocation_id"], []).append(rec)
    problems = []
    invocations = []
    if not groups:
        problems.append("no committed artifacts")
    for inv_id in sorted(groups):
        recs = groups[inv_id]
        seqs = {r["sequence_length"] for r in recs}
        phases = {r["phase"] for r in recs}
        starts = {r["position_start"] for r in recs}
        batches = {r["batch"] for r in recs}
        if len(seqs) != 1 or len(phases) != 1 or len(starts) != 1 or len(batches) != 1:
            problems.append(f"invocation {inv_id} mixes sequence {sorted(seqs)}, phase {sorted(phases)}, "
                            f"position {sorted(starts)}, batch {sorted(batches)}")
            continue
        seq, phase, start, batch = seqs.pop(), phases.pop(), starts.pop(), batches.pop()
        cache = start + seq
        if topology == "model":
            expected = query_invocation(batch, seq, cache, phase=phase, invocation_id=inv_id, arch=arch)
        else:
            if layer is None:
                problems.append("layer topology needs a layer index")
                continue
            expected = query_layer(batch, seq, cache, layer, phase=phase, invocation_id=inv_id, arch=arch)
        inv_problems = check_records(recs, expected)
        problems.extend(f"invocation {inv_id}: {item}" for item in inv_problems)
        measured_channel = sum(r["modeled_bits"] * r["deliveries"] for r in recs)
        measured_kv = sum(r.get("kv_read_bits") or 0 for r in recs)
        invocations.append({
            "invocation_id": inv_id,
            "phase": phase,
            "batch": batch,
            "sequence_length": seq,
            "cache_length": cache,
            "channel_bits": measured_channel,
            "kv_read_bits": measured_kv,
            "total_bits": measured_channel + measured_kv,
            "formula_channel_bits": expected["channel_bits"],
            "formula_kv_read_bits": expected["kv_read_bits"],
            "matches_formula": not inv_problems,
            "hops": collapse_hops(expected["edges"], expected["kv_reads"]),
        })
    return {
        "encoding": _encoding(arch),
        "topology": topology,
        "layer": layer,
        "invocations": invocations,
        "channel_bits": sum(inv["channel_bits"] for inv in invocations),
        "kv_read_bits": sum(inv["kv_read_bits"] for inv in invocations),
        "total_bits": sum(inv["total_bits"] for inv in invocations),
        "problems": problems,
    }

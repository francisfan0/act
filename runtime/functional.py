# functional backend behind ACT token ids: compute into pending storage, then commit to publish
# kv cache state lives separately and only mutates on cache_update commits

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from runtime.model import ROOT, load_json, load_model
from runtime.traffic import TrafficError, account, check_kv_cache, evaluate as evaluate_traffic
from runtime.traffic import kv_read_bits, load_link, transfer_time

STAGES = load_json("stage_map.json")
LINK = load_link()
KV_PORT = load_link("kv_read")
OPS = STAGES["ops"]
TOP_BASE = STAGES["top_level_layer_base"]
TOP_OPS = STAGES["top_level_ops"]
OP_NAMES = {v: k for k, v in OPS.items()}
TOP_NAMES = {v: k for k, v in TOP_OPS.items()}
INVALID = STAGES["invalid_token_id"]
MAX_TOKEN = (1 << STAGES["token_id_width"]) - 1


class BridgeError(Exception):
    pass


@dataclass(frozen=True)
class Identity:
    run_id: str
    request_id: int
    invocation_id: int
    phase: str
    position_start: int
    sequence_length: int

    def join_key(self) -> tuple:
        return (self.run_id, self.request_id, self.invocation_id, self.position_start, self.sequence_length)


@dataclass
class Artifact:
    token_id: int
    identity: Identity
    producer: str
    component_id: int
    output_port: str
    parents: tuple[int, ...]
    payload_kind: str
    tensors: dict[str, int]
    meta: dict
    consumers_remaining: int = 1
    deliveries: int = 1
    modeled_bits: int = 0
    transfers: int = 0

    def record(self, store: "Runtime") -> dict:
        return {
            "token_id": self.token_id,
            **self.identity.__dict__,
            "producer_instance_id": self.producer,
            "component_id": self.component_id,
            "output_port": self.output_port,
            "parent_token_ids": list(self.parents),
            "payload_kind": self.payload_kind,
            "tensor_handles": self.tensors,
            "tensor_meta": {k: store.tensor_meta(h) for k, h in self.tensors.items()},
            "deliveries": self.deliveries,
            "modeled_bits": self.modeled_bits,
            "transfers": self.transfers,
            **self.meta,
        }


@dataclass
class Pending:
    component_id: int
    identity: Identity
    parents: tuple[int, ...]
    payload_kind: str
    tensors: dict[str, torch.Tensor]
    meta: dict
    committed: bool = False


@dataclass
class KVState:
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    valid_length: int = 0
    version: int = 0


def component_name(cid: int) -> tuple[int | None, str]:
    layer, op = divmod(cid, 16)
    if layer < TOP_BASE:
        if op not in OP_NAMES:
            raise BridgeError(f"component {cid}: layer {layer} has no op {op}")
        return layer, OP_NAMES[op]
    if layer == TOP_BASE and op in TOP_NAMES:
        return None, TOP_NAMES[op]
    raise BridgeError(f"unknown component id {cid}")


def producer_id(cid: int) -> str:
    layer, op = component_name(cid)
    return op if layer is None else f"layer.{layer:02d}.{op}"


@dataclass
class Runtime:
    run_id: str
    run_dir: Path
    case: str
    prompt: str | None = None
    max_decode_steps: int = 0
    eos_ids: tuple[int, ...] = ()
    model: object = None
    tokenizer: object = None
    reference: dict = field(default_factory=dict)
    artifacts: list[Artifact | None] = field(default_factory=lambda: [None])
    tensors: list[torch.Tensor | None] = field(default_factory=lambda: [None])
    pending: list[Pending | None] = field(default_factory=lambda: [None])
    kv: dict[tuple, KVState] = field(default_factory=dict)
    kv_charges: dict[int, int] = field(default_factory=dict)
    journal: list[dict] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    seq: int = 0

    # journal and failures

    def log(self, event: str, **fields) -> None:
        self.seq += 1
        self.journal.append({"seq": self.seq, "event": event, "host_wall_time": time.time(), **fields})

    def fail(self, message: str) -> int:
        self.failures.append(message)
        self.log("failure", message=message)
        print(f"qwen bridge: FAILURE: {message}", file=sys.stderr, flush=True)
        return INVALID

    # artifact and tensor tables

    def put_tensor(self, tensor: torch.Tensor) -> int:
        self.tensors.append(tensor)
        return len(self.tensors) - 1

    def tensor(self, handle: int) -> torch.Tensor:
        tensor = self.tensors[handle] if 0 < handle < len(self.tensors) else None
        if tensor is None:
            raise BridgeError(f"missing tensor handle {handle}")
        return tensor

    def tensor_meta(self, handle: int) -> dict:
        tensor = self.tensor(handle)
        return {"shape": list(tensor.shape), "dtype": str(tensor.dtype).replace("torch.", ""),
                "bytes": tensor.numel() * tensor.element_size(), "device": str(tensor.device)}

    def artifact(self, token_id: int) -> Artifact:
        art = self.artifacts[token_id] if 0 < token_id < len(self.artifacts) else None
        if art is None:
            raise BridgeError(f"missing token id {token_id}")
        return art

    def publish(self, identity: Identity, producer: str, cid: int, port: str, parents: tuple,
                kind: str, tensors: dict[str, torch.Tensor], meta: dict | None = None) -> int:
        token_id = len(self.artifacts)
        if token_id > MAX_TOKEN:
            raise BridgeError(f"token id {token_id} overflows {STAGES['token_id_width']} bits")
        try:
            accounted = account(port, tensors, identity.sequence_length)
        except TrafficError as exc:
            raise BridgeError(f"{producer}: {exc}") from exc
        meta = dict(meta or {})
        meta["modeled_batch"] = accounted["batch"]
        meta["modeled_payload"] = accounted["payload"]
        meta["modeled_tensors"] = accounted["tensors"]
        if accounted["omitted"]:
            meta["modeled_omitted"] = accounted["omitted"]
        handles = {k: self.put_tensor(t) for k, t in tensors.items()}
        art = Artifact(token_id, identity, producer, cid, port, parents, kind, handles, meta,
                       modeled_bits=accounted["bits"])
        self.artifacts.append(art)
        stored = sum(self.tensor_meta(h)["bytes"] for h in handles.values())
        fields = dict(bytes=stored, modeled_bits=accounted["bits"])
        if "kv_read_bits" in meta:
            fields["kv_read_bits"] = meta["kv_read_bits"]
            fields["cache_length"] = meta["cache_length"]
        self.log("commit", token_id=token_id, producer=producer, port=port, parents=list(parents),
                 identity=identity.__dict__, **fields)
        return token_id

    def consume(self, token_id: int, consumer: str) -> Artifact:
        art = self.artifact(token_id)
        if art.consumers_remaining <= 0:
            raise BridgeError(f"{consumer}: token {token_id} from {art.producer} has no consumers left "
                              "(repeated delivery?)")
        art.consumers_remaining -= 1
        self.log("receive", token_id=token_id, consumer=consumer, remaining=art.consumers_remaining)
        return art

    # sources and controller helpers

    def ensure_model(self) -> None:
        if self.model is None:
            torch.set_grad_enabled(False)
            self.model, self.tokenizer = load_model()
            self.log("model_loaded")

    def ensure_reference(self) -> None:
        if self.prompt is not None:
            return
        if not self.reference:
            path = ROOT / "runs" / "reference" / self.case / "capture.pt"
            if not path.exists():
                raise BridgeError(f"no reference capture at {path}; run reference/capture.py {self.case}")
            self.reference = torch.load(path, weights_only=False)

    def prompt_ids(self) -> torch.Tensor:
        if self.prompt is not None:
            self.ensure_model()
            ids = self.tokenizer(self.prompt, return_tensors="pt", add_special_tokens=False).input_ids
            if ids.shape[1] == 0:
                raise BridgeError("custom prompt tokenizes to nothing")
            return ids
        self.ensure_reference()
        return self.reference["input_ids"].clone()

    def prefill_identity(self, request_id: int) -> Identity:
        return Identity(self.run_id, request_id, 0, "prefill", 0, int(self.prompt_ids().shape[1]))

    def source_prompt(self, request_id: int) -> int:
        ident = self.prefill_identity(request_id)
        return self.publish(ident, "source", -1, "input_ids", (), "input_ids", {"input_ids": self.prompt_ids()})

    # returns 1 to keep decoding, 2 to stop
    def continue_after(self, token_id: int) -> int:
        art = self.artifact(token_id)
        if art.payload_kind != "next_token":
            raise BridgeError(f"controller expected a selected token, got {art.payload_kind} from {art.producer}")
        vocab_id = int(self._get_tensor(art, "token_id").item())
        if art.identity.invocation_id >= self.max_decode_steps:
            reason = "max_decode_steps"
        elif vocab_id in self.eos_ids:
            reason = "eos"
        else:
            reason = None
        self.log("controller", token_id=token_id, vocab_id=vocab_id, invocation_id=art.identity.invocation_id,
                 decision="end" if reason else "continue", reason=reason)
        return 2 if reason else 1

    # next decode step using the selected token at seq_len=1
    def decode_input(self, token_id: int) -> int:
        art = self.consume(token_id, "controller")
        ident = art.identity
        next_ident = Identity(ident.run_id, ident.request_id, ident.invocation_id + 1, "decode",
                              ident.position_start + ident.sequence_length, 1)
        next_token = self._get_tensor(art, "token_id").reshape(1, 1).clone()
        return self.publish(next_ident, "controller", -1, "input_ids", (token_id,), "input_ids",
                            {"input_ids": next_token})

    # feed one layer's reference input for single-layer validation
    def source_layer_input(self, layer: int) -> int:
        ident = self.prefill_identity(1)
        hidden = self.reference["tensors"][f"layers.{layer}.input"].clone()
        return self.publish(ident, f"reference.layer.{layer:02d}.input", -1, "hidden", (), "hidden",
                            {"hidden": hidden})

    def fork(self, token_id: int, num_consumers: int) -> int:
        art = self.artifact(token_id)
        if num_consumers < 2:
            raise BridgeError(f"fork of token {token_id} needs at least two consumers, got {num_consumers}")
        if art.consumers_remaining != 1:
            raise BridgeError(f"fork of token {token_id}: expected one unclaimed consumer, "
                              f"found {art.consumers_remaining}")
        art.consumers_remaining = num_consumers
        art.deliveries = num_consumers
        self.log("fork", token_id=token_id, consumers=num_consumers, modeled_bits=art.modeled_bits,
                 delivered_bits=art.modeled_bits * num_consumers)
        return 1

    # charge one link delivery, returns countdown steps + 1
    def transfer(self, token_id: int) -> int:
        art = self.artifact(token_id)
        if art.transfers >= art.deliveries:
            raise BridgeError(f"transfer of token {token_id} from {art.producer}: already sent to all "
                              f"{art.deliveries} registered consumers")
        art.transfers += 1
        steps, ticks = transfer_time(art.modeled_bits, LINK)
        self.log("transfer", token_id=token_id, producer=art.producer, modeled_bits=art.modeled_bits,
                 steps=steps, ticks=ticks)
        return steps + 1

    # charge attention's KV read for a cache_update token, returns countdown steps + 1
    def kv_read(self, token_id: int) -> int:
        art = self.artifact(token_id)
        if art.output_port != "cache_update":
            raise BridgeError(f"KV read needs a cache_update token, got {art.output_port} from {art.producer}")
        if token_id in self.kv_charges:
            raise BridgeError(f"KV read for token {token_id} from {art.producer} charged twice")
        cache_len = art.identity.position_start + art.identity.sequence_length
        bits = kv_read_bits(art.meta["modeled_batch"], cache_len)
        steps, ticks = transfer_time(bits, KV_PORT)
        self.kv_charges[token_id] = bits
        self.log("kv_read", token_id=token_id, producer=art.producer, cache_length=cache_len, kv_read_bits=bits,
                 steps=steps, ticks=ticks)
        return steps + 1

    def transfer_summary(self) -> dict:
        invocations: dict[int, dict] = {}
        problems = []
        for art in self.artifacts[1:]:
            if art is None:
                continue
            if art.transfers != art.deliveries:
                problems.append(f"token {art.token_id} from {art.producer}: {art.transfers} transfers, "
                                f"{art.deliveries} deliveries")
            _steps, ticks = transfer_time(art.modeled_bits, LINK)
            inv = invocations.setdefault(art.identity.invocation_id, {
                "invocation_id": art.identity.invocation_id, "transfers": 0, "bits": 0, "link_ticks": 0,
                "kv_reads": 0, "kv_read_bits": 0, "kv_read_ticks": 0})
            inv["transfers"] += art.transfers
            inv["bits"] += art.modeled_bits * art.transfers
            inv["link_ticks"] += ticks * art.transfers
            if art.token_id in self.kv_charges:
                bits = self.kv_charges[art.token_id]
                inv["kv_reads"] += 1
                inv["kv_read_bits"] += bits
                inv["kv_read_ticks"] += transfer_time(bits, KV_PORT)[1]
        rows = [invocations[k] for k in sorted(invocations)]
        total = {key: sum(row[key] for row in rows)
                 for key in ("transfers", "bits", "link_ticks", "kv_reads", "kv_read_bits", "kv_read_ticks")}
        return {"link": LINK.__dict__, "kv_port": KV_PORT.__dict__, "invocations": rows, **total,
                "problems": problems}

    # compute and commit

    def compute(self, cid: int, inputs: tuple[int, ...]) -> int:
        self.ensure_model()
        layer, op = component_name(cid)
        name = producer_id(cid)
        arts = [self.consume(t, name) for t in inputs]
        idents = {a.identity.join_key() for a in arts}
        if len(idents) != 1:
            raise BridgeError(f"{name}: join identity mismatch: " +
                              "; ".join(f"token {a.token_id} {a.identity.join_key()}" for a in arts))
        ident = arts[0].identity
        self.log("compute_start", component=name, inputs=list(inputs))
        kind, tensors, meta = self._dispatch(layer, op, arts)
        self.pending.append(Pending(cid, ident, tuple(inputs), kind, tensors, meta))
        self.log("compute_done", component=name, handle=len(self.pending) - 1)
        return len(self.pending) - 1

    def commit(self, cid: int, handle: int) -> int:
        pending = self.pending[handle] if 0 < handle < len(self.pending) else None
        if pending is None:
            raise BridgeError(f"missing pending handle {handle}")
        if pending.committed:
            raise BridgeError(f"pending handle {handle} committed twice")
        if pending.component_id != cid:
            raise BridgeError(f"pending handle {handle} belongs to component {pending.component_id}, "
                              f"commit requested by {cid}")
        layer, op = component_name(cid)
        meta = dict(pending.meta)
        if op == "cache_update":
            meta.update(self._apply_cache(layer, pending))
        pending.committed = True
        token = self.publish(pending.identity, producer_id(cid), cid, op, pending.parents,
                             pending.payload_kind, pending.tensors, meta)
        self.pending[handle] = None
        return token

    # layer ops

    def _layer(self, layer: int):
        return self.model.model.layers[layer]

    def _get_tensor(self, art: Artifact, key: str) -> torch.Tensor:
        if key not in art.tensors:
            raise BridgeError(f"token {art.token_id} ({art.payload_kind} from {art.producer}) has no tensor {key}")
        return self.tensor(art.tensors[key])

    def _hidden(self, art: Artifact) -> torch.Tensor:
        hidden = self._get_tensor(art, "hidden")
        want = (1, art.identity.sequence_length, self.model.config.hidden_size)
        if tuple(hidden.shape) != want:
            raise BridgeError(f"token {art.token_id}: hidden shape {tuple(hidden.shape)}, expected {want}")
        return hidden

    def _positions(self, ident: Identity) -> torch.Tensor:
        return torch.arange(ident.position_start, ident.position_start + ident.sequence_length).unsqueeze(0)

    def _run_top_op(self, op: str, art: Artifact):
        model = self.model
        if op == "embed":
            return "hidden", {"hidden": model.model.embed_tokens(self._get_tensor(art, "input_ids"))}, {}
        if op == "final_norm":
            return "hidden", {"hidden": model.model.norm(self._hidden(art))}, {}
        if op == "lm_head":
            # only need the last position to pick the next token
            return "logits", {"logits": model.lm_head(self._hidden(art)[:, -1:, :])[:, 0, :]}, {}
        if op == "select":
            logits = self._get_tensor(art, "logits")
            if tuple(logits.shape) != (1, model.config.vocab_size):
                raise BridgeError(f"token {art.token_id}: logits shape {tuple(logits.shape)}")
            return "next_token", {"token_id": logits.argmax(dim=-1)}, {}
        raise BridgeError(f"top-level op {op} is not implemented")

    def _run_attention(self, layer: int, attn, art: Artifact):
        from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

        cache_key = (art.identity.run_id, art.identity.request_id, layer)
        state = self.kv.get(cache_key)
        if state is None:
            raise BridgeError(f"layer {layer}: no KV state for {cache_key}")
        if state.version != art.meta.get("cache_version"):
            raise BridgeError(f"layer {layer}: stale cache version {art.meta.get('cache_version')}, "
                              f"current {state.version}")
        end_pos = art.identity.position_start + art.identity.sequence_length
        if state.valid_length != end_pos:
            raise BridgeError(f"layer {layer}: cache holds {state.valid_length} positions, query ends at {end_pos}")
        query = self._get_tensor(art, "q")
        seq_len, cache_len = query.shape[2], state.valid_length
        mask = torch.zeros(1, 1, seq_len, cache_len, dtype=query.dtype)
        query_positions = torch.arange(art.identity.position_start, end_pos).unsqueeze(1)
        mask.masked_fill_(torch.arange(cache_len).unsqueeze(0) > query_positions, torch.finfo(query.dtype).min)
        attn_out, _ = eager_attention_forward(attn, query, state.k, state.v, mask, scaling=attn.scaling)
        try:
            kv_bits = check_kv_cache(query.shape[0], cache_len, state.k.numel(), state.v.numel())
        except TrafficError as exc:
            raise BridgeError(f"layer {layer} attention: {exc}") from exc
        charged = self.kv_charges.get(art.token_id)
        if charged != kv_bits:
            raise BridgeError(f"layer {layer} attention: KV read charged {charged} bits before compute, "
                              f"reads {kv_bits}")
        hidden_heads = attn_out.reshape(1, seq_len, -1).contiguous()
        return "attn_heads", {"hidden_heads": hidden_heads}, {
            "cache_version": state.version, "cache_length": cache_len, "kv_read_bits": kv_bits}

    def _dispatch(self, layer, op, arts):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

        art = arts[0]
        if layer is None:
            return self._run_top_op(op, art)

        decoder_layer = self._layer(layer)
        attn = decoder_layer.self_attn
        if op == "input_norm":
            return "hidden", {"hidden": decoder_layer.input_layernorm(self._hidden(art))}, {}
        if op == "post_attention_norm":
            return "hidden", {"hidden": decoder_layer.post_attention_layernorm(self._hidden(art))}, {}
        if op == "qkv_projection":
            hidden = self._hidden(art)
            return "qkv_bundle", {"q": attn.q_proj(hidden), "k": attn.k_proj(hidden), "v": attn.v_proj(hidden)}, {}
        if op == "qk_norm_rope":
            q, k, v = self._get_tensor(art, "q"), self._get_tensor(art, "k"), self._get_tensor(art, "v")
            head_shape = (1, art.identity.sequence_length, -1, attn.head_dim)
            q = attn.q_norm(q.view(head_shape)).transpose(1, 2)
            k = attn.k_norm(k.view(head_shape)).transpose(1, 2)
            v = v.view(head_shape).transpose(1, 2)
            cos, sin = self.model.model.rotary_emb(v, self._positions(art.identity))
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            return "qkv_heads", {"q": q, "k": k, "v": v}, {}
        if op == "cache_update":
            # hold new K/V until commit so KV state stays untouched here
            return "q_and_cache", {
                "q": self._get_tensor(art, "q"),
                "k_new": self._get_tensor(art, "k"),
                "v_new": self._get_tensor(art, "v"),
            }, {}
        if op == "attention":
            return self._run_attention(layer, attn, art)
        if op == "attention_output_projection":
            return "hidden", {"hidden": attn.o_proj(self._get_tensor(art, "hidden_heads"))}, {}
        if op in ("attention_residual_add", "mlp_residual_add"):
            if len(arts) != 2:
                raise BridgeError(f"layer {layer} {op} needs two inputs, got {len(arts)}")
            return "hidden", {"hidden": self._hidden(arts[0]) + self._hidden(arts[1])}, {}
        if op == "mlp":
            return "hidden", {"hidden": decoder_layer.mlp(self._hidden(art))}, {}
        raise BridgeError(f"layer op {op} is not implemented")

    def _apply_cache(self, layer: int, pending: Pending) -> dict:
        ident = pending.identity
        cache_key = (ident.run_id, ident.request_id, layer)
        state = self.kv.setdefault(cache_key, KVState())
        if ident.position_start != state.valid_length:
            raise BridgeError(f"layer {layer}: append at position {ident.position_start}, but cache holds "
                              f"{state.valid_length} positions (duplicate or missing append)")
        k_new, v_new = pending.tensors.pop("k_new"), pending.tensors.pop("v_new")
        state.k = k_new if state.k is None else torch.cat([state.k, k_new], dim=2)
        state.v = v_new if state.v is None else torch.cat([state.v, v_new], dim=2)
        state.valid_length += ident.sequence_length
        state.version += 1
        # torch.cat allocates new tensors so earlier snapshots stay immutable
        pending.tensors["cache_k"], pending.tensors["cache_v"] = state.k, state.v
        self.log("cache_append", layer=layer, request_id=ident.request_id, positions=[ident.position_start,
                 ident.position_start + ident.sequence_length], valid_length=state.valid_length, version=state.version)
        return {"cache_version": state.version, "cache_valid_length": state.valid_length}

    # reference validation

    # compare committed artifacts to reference (decode step k uses prefix "decode<k>.")
    def compare(self) -> dict:
        if self.prompt is not None:
            return {"rows": []}
        self.ensure_reference()
        ref = self.reference["tensors"]
        rows = []
        for art in self.artifacts[1:]:
            if art is None or art.component_id < 0:
                continue
            layer, op = component_name(art.component_id)
            inv = art.identity.invocation_id
            prefix = "" if inv == 0 else f"decode{inv}."
            for name, ref_key, got in self._reference_pairs(layer, op, art):
                ref_key = prefix + ref_key
                if ref_key not in ref:
                    continue
                want = ref[ref_key]
                base = {"producer": art.producer, "invocation_id": inv, "tensor": name, "reference": ref_key}
                if tuple(got.shape) != tuple(want.shape):
                    rows.append({**base, "ok": False, "error": f"shape {tuple(got.shape)} vs {tuple(want.shape)}"})
                    continue
                diff = (got.float() - want.float()).abs()
                atol, rtol = TOLERANCE["logits" if op == "lm_head" else "stage"]
                ratio = float((diff / (atol + rtol * want.float().abs())).max())
                rel = diff / want.float().abs().clamp_min(atol)
                rows.append({**base, "dtype": str(got.dtype).replace("torch.", ""), "max_abs": float(diff.max()),
                             "max_rel": float(rel.max()), "atol": atol, "rtol": rtol,
                             "tolerance_ratio": ratio, "ok": ratio <= 1.0})
        return {"rows": rows}

    def _reference_pairs(self, layer, op, art: Artifact):
        if layer is None:
            if op == "embed":
                yield "hidden", "embed", self._get_tensor(art, "hidden")
            elif op == "final_norm":
                yield "hidden", "final_norm", self._get_tensor(art, "hidden")
            elif op == "lm_head":
                yield "logits", "logits_last", self._get_tensor(art, "logits")
                # decode only, compared against uncached full-prefix recompute
                yield "logits_vs_full_prefix", "logits_full_prefix", self._get_tensor(art, "logits")
            return
        layer_prefix = f"layers.{layer}."
        simple_ops = {"input_norm": "input_norm", "attention_output_projection": "attn_out",
                      "attention_residual_add": "resid1", "post_attention_norm": "post_norm",
                      "mlp": "mlp_out", "mlp_residual_add": "layer_out"}
        if op in simple_ops:
            yield "hidden", layer_prefix + simple_ops[op], self._get_tensor(art, "hidden")
        elif op == "qkv_projection":
            for tensor_name in ("q", "k", "v"):
                yield tensor_name, layer_prefix + f"{tensor_name}_proj", self._get_tensor(art, tensor_name)
        elif op == "qk_norm_rope":
            yield "q", layer_prefix + "q_rope", self._get_tensor(art, "q")
            if art.identity.phase == "prefill":
                # decode reference only has the full cache, covered by cache_update
                yield "k", layer_prefix + "k_cache", self._get_tensor(art, "k")
                yield "v", layer_prefix + "v_cache", self._get_tensor(art, "v")
        elif op == "cache_update":
            yield "cache_k", layer_prefix + "k_cache", self._get_tensor(art, "cache_k")
            yield "cache_v", layer_prefix + "v_cache", self._get_tensor(art, "cache_v")
        elif op == "attention":
            yield "hidden_heads", layer_prefix + "attn_core", self._get_tensor(art, "hidden_heads")

    def _common_report(self, final_token: int, mode: str) -> tuple[dict, bool]:
        report = self.compare()
        leftovers = [{"token_id": art.token_id, "producer": art.producer, "remaining": art.consumers_remaining}
                     for art in self.artifacts[1:] if art is not None and art.token_id != final_token
                     and art.consumers_remaining != 0]
        unfinished = [idx for idx, pending in enumerate(self.pending) if pending is not None]
        report.update({
            "run_id": self.run_id, "case": self.case, "mode": mode,
            "final_token": self.artifact(final_token).record(self),
            "artifacts": len(self.artifacts) - 1, "failures": self.failures,
            "unconsumed_artifacts": leftovers, "uncommitted_handles": unfinished,
            "retained_tensor_bytes": sum(t.numel() * t.element_size() for t in self.tensors[1:] if t is not None),
            "cache": {f"{cache_key[0]}/req{cache_key[1]}/layer{cache_key[2]}": {
                "valid_length": state.valid_length, "version": state.version}
                for cache_key, state in self.kv.items()},
        })
        rows = report["rows"]
        ok = not self.failures and all(row["ok"] for row in rows) and not leftovers and not unfinished
        return report, ok

    def _print_worst(self, rows: list[dict]) -> None:
        worst = max(rows, key=lambda r: r.get("tolerance_ratio", float("inf")), default=None)
        if worst:
            print(f"qwen bridge: {len(rows)} comparisons, worst {worst['producer']}.{worst['tensor']} "
                  f"(invocation {worst['invocation_id']}) max_abs {worst.get('max_abs')} "
                  f"tolerance ratio {worst.get('tolerance_ratio')}", file=sys.stderr, flush=True)
        else:
            print("qwen bridge: nothing compared", file=sys.stderr, flush=True)

    def traffic_summary(self, topology: str, layer: int | None = None) -> dict:
        if topology == "layer" and layer is None:
            layers = set()
            for art in self.artifacts[1:]:
                if art is None or art.component_id < 0:
                    continue
                found, _op = component_name(art.component_id)
                if found is not None:
                    layers.add(found)
            if len(layers) != 1:
                return {"topology": topology, "layer": None, "invocations": [], "channel_bits": 0,
                        "kv_read_bits": 0, "total_bits": 0,
                        "problems": [f"expected one layer, found {sorted(layers)}"]}
            layer = next(iter(layers))
        records = []
        for art in self.artifacts[1:]:
            if art is None:
                continue
            records.append({
                "producer": art.producer,
                "invocation_id": art.identity.invocation_id,
                "phase": art.identity.phase,
                "position_start": art.identity.position_start,
                "sequence_length": art.identity.sequence_length,
                "batch": art.meta.get("modeled_batch"),
                "modeled_bits": art.modeled_bits,
                "deliveries": art.deliveries,
                "kv_read_bits": art.meta.get("kv_read_bits"),
            })
        return evaluate_traffic(records, topology, layer)

    def finish_layer(self, token_id: int) -> int:
        traffic = self.traffic_summary("layer")
        transfer = self.transfer_summary()
        report, ok = self._common_report(token_id, "layer")
        report["traffic"] = traffic
        report["transfer"] = transfer
        ok = ok and not traffic["problems"] and not transfer["problems"] and bool(report["rows"])
        report["ok"] = ok
        self.write(report)
        self._print_worst(report["rows"])
        return 1 if ok else 2

    # called by controller with the final selected token
    def finish_generate(self, token_id: int) -> int:
        traffic = self.traffic_summary("model")
        transfer = self.transfer_summary()
        final = self.artifact(token_id)
        report, ok = self._common_report(token_id, "generate")
        report["traffic"] = traffic
        report["transfer"] = transfer
        if traffic["problems"] or transfer["problems"]:
            ok = False
        selected_artifacts = sorted(
            (art for art in self.artifacts[1:] if art is not None and art.payload_kind == "next_token"),
            key=lambda art: art.identity.invocation_id,
        )
        generated_ids = [int(self._get_tensor(art, "token_id").item()) for art in selected_artifacts]
        prompt = self.prompt_ids()[0].tolist()
        generation_info = {
            "prompt": self.prompt if self.prompt is not None else self.reference["prompt"],
            "prompt_ids": prompt,
            "generated_ids": generated_ids,
            "text": self.tokenizer.decode(generated_ids),
            "invocations": [{
                "invocation_id": art.identity.invocation_id,
                "phase": art.identity.phase,
                "position_start": art.identity.position_start,
                "sequence_length": art.identity.sequence_length,
                "selected_id": vocab_id,
            } for art, vocab_id in zip(selected_artifacts, generated_ids)],
        }

        # each layer should have every position appended once
        expect_len = final.identity.position_start + final.identity.sequence_length
        expect_version = final.identity.invocation_id + 1
        mismatched_caches = {
            key: state for key, state in report["cache"].items()
            if (state["valid_length"], state["version"]) != (expect_len, expect_version)
        }
        if len(report["cache"]) != self.model.config.num_hidden_layers or mismatched_caches:
            ok = False
        generation_info["cache_expected"] = {
            "valid_length": expect_len,
            "version": expect_version,
            "layers": len(report["cache"]),
            "mismatched": mismatched_caches,
        }

        if self.prompt is None:
            ref_ids = [int(self.reference["first_generated_id"])] + list(self.reference["generated_ids"])
            num_generated = len(generated_ids)
            generation_info["reference_ids"] = ref_ids[:num_generated]
            generation_info["reference_text"] = self.tokenizer.decode(ref_ids[:num_generated])
            generation_info["agree"] = generated_ids == ref_ids[:num_generated]
            ok = ok and generation_info["agree"] and bool(report["rows"])
        else:
            generation_info["agree"] = None
            generation_info["note"] = "custom prompt: no reference capture, numerics not validated"
        report["generation"] = generation_info
        report["ok"] = bool(ok)
        self.write(report)
        self._print_worst(report["rows"])
        print(f"qwen bridge: generated {generated_ids} {generation_info['text']!r}", file=sys.stderr, flush=True)
        return 1 if ok else 2

    def write(self, report: dict) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with open(self.run_dir / "journal.jsonl", "w") as f:
            for entry in self.journal:
                f.write(json.dumps(entry) + "\n")
        with open(self.run_dir / "artifacts.jsonl", "w") as f:
            for art in self.artifacts[1:]:
                if art is not None:
                    f.write(json.dumps(art.record(self)) + "\n")
        with open(self.run_dir / "report.json", "w") as f:
            json.dump(report, f, indent=2)


# elementwise |act - ref| <= atol + rtol * |ref| (max-scaled bounds hide errors next to ~6.5e3 outliers)
# logits get 1e-4 since lm_head only runs the last position and cached vs full-prefix drifts up to ~5e-5
TOLERANCE = {"stage": (1e-5, 1e-5), "logits": (1e-4, 1e-4)}

RUNTIME: Runtime | None = None


def runtime() -> Runtime:
    global RUNTIME
    if RUNTIME is None:
        prompt = os.environ.get("QWEN_PROMPT") or None
        case = "custom" if prompt is not None else os.environ.get("QWEN_CASE", "capital")
        cases = {c["name"]: c for c in load_json("prompts.json")["cases"]}
        default_steps = cases[case]["decode_steps"] if case in cases else 0
        steps = int(os.environ.get("QWEN_DECODE_STEPS", default_steps))
        if prompt is None and case in cases and steps > default_steps:
            raise BridgeError(f"case {case} has a reference for {default_steps} decode steps, {steps} requested")
        eos = load_json("model.json")["eos_token_ids"]
        run_id = os.environ.get("QWEN_RUN_ID", time.strftime("run-%Y%m%d-%H%M%S"))
        run_dir = Path(os.environ.get("QWEN_RUN_DIR", ROOT / "runs" / run_id))
        RUNTIME = Runtime(run_id=run_id, run_dir=run_dir, case=case, prompt=prompt,
                          max_decode_steps=steps, eos_ids=tuple(eos))
        RUNTIME.log("run_start", case=case, prompt=prompt, max_decode_steps=steps, eos_token_ids=eos)
    return RUNTIME


# bridge entry points log errors and return 0
def guarded(fn):
    def wrapper(*args):
        rt = runtime()
        try:
            return fn(rt, *[int(x) for x in args])
        except BridgeError as exc:
            return rt.fail(f"{fn.__name__}{tuple(int(x) for x in args)}: {exc}")
        except Exception as exc:  # noqa: BLE001 (every failure must reach the report)
            return rt.fail(f"{fn.__name__}{tuple(int(x) for x in args)}: {type(exc).__name__}: {exc}")
    wrapper.__name__ = fn.__name__
    return wrapper


@guarded
def init(rt: Runtime) -> int:
    rt.ensure_reference()
    rt.ensure_model()
    return 1


@guarded
def source_prompt(rt: Runtime, request_id: int) -> int:
    return rt.source_prompt(request_id)


@guarded
def source_layer(rt: Runtime, layer: int) -> int:
    return rt.source_layer_input(layer)


@guarded
def fork(rt: Runtime, token_id: int, n: int) -> int:
    return rt.fork(token_id, n)


@guarded
def transfer(rt: Runtime, token_id: int) -> int:
    return rt.transfer(token_id)


@guarded
def kv_read(rt: Runtime, token_id: int) -> int:
    return rt.kv_read(token_id)


@guarded
def compute1(rt: Runtime, cid: int, a: int) -> int:
    return rt.compute(cid, (a,))


@guarded
def compute2(rt: Runtime, cid: int, a: int, b: int) -> int:
    return rt.compute(cid, (a, b))


@guarded
def commit(rt: Runtime, cid: int, handle: int) -> int:
    return rt.commit(cid, handle)


@guarded
def continue_after(rt: Runtime, token_id: int) -> int:
    return rt.continue_after(token_id)


@guarded
def decode_input(rt: Runtime, token_id: int) -> int:
    return rt.decode_input(token_id)


@guarded
def finish_layer(rt: Runtime, token_id: int) -> int:
    return rt.finish_layer(token_id)


@guarded
def finish_generate(rt: Runtime, token_id: int) -> int:
    return rt.finish_generate(token_id)

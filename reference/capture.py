# capture per-layer intermediates from unmodified Qwen3 into runs/reference/<case>/

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers.models.qwen3 import modeling_qwen3  # noqa: E402

from runtime.model import load_json, load_model, model_config  # noqa: E402

RUNS = ROOT / "runs" / "reference"


def _cpu(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to("cpu", torch.float32).clone()


# wraps eager_attention_forward and hooks each module to log intermediates
class Recorder:
    def __init__(self, model, tensors: dict[str, torch.Tensor], prefix: str = ""):
        self.model = model
        self.tensors = tensors
        self.prefix = prefix
        self.handles = []
        self._orig_attn = modeling_qwen3.eager_attention_forward

    def _put(self, key: str, t: torch.Tensor) -> None:
        key = self.prefix + key
        if key in self.tensors:
            raise RuntimeError(f"reference key {key} captured twice")
        self.tensors[key] = _cpu(t)

    def _out(self, module, key: str):
        # returning None keeps the hook from replacing the module output
        def hook(mod, args, out):
            self._put(key, out[0] if isinstance(out, tuple) else out)

        self.handles.append(module.register_forward_hook(hook))

    def _in(self, module, key: str):
        def hook(mod, args, kwargs):
            self._put(key, args[0] if args else kwargs["hidden_states"])

        self.handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))

    def __enter__(self):
        backbone = self.model.model
        self._out(backbone.embed_tokens, "embed")
        for layer_idx, layer in enumerate(backbone.layers):
            layer_prefix = f"layers.{layer_idx}."
            attn = layer.self_attn
            self._in(layer, layer_prefix + "input")
            self._out(layer, layer_prefix + "layer_out")
            self._out(layer.input_layernorm, layer_prefix + "input_norm")
            self._out(attn.q_proj, layer_prefix + "q_proj")
            self._out(attn.k_proj, layer_prefix + "k_proj")
            self._out(attn.v_proj, layer_prefix + "v_proj")
            self._in(attn.o_proj, layer_prefix + "attn_core")
            self._out(attn.o_proj, layer_prefix + "attn_out")
            self._in(layer.post_attention_layernorm, layer_prefix + "resid1")
            self._out(layer.post_attention_layernorm, layer_prefix + "post_norm")
            self._out(layer.mlp, layer_prefix + "mlp_out")
        self._out(backbone.norm, "final_norm")

        orig_attn = self._orig_attn

        def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            layer_prefix = f"layers.{module.layer_idx}."
            self._put(layer_prefix + "q_rope", query)
            self._put(layer_prefix + "k_cache", key)
            self._put(layer_prefix + "v_cache", value)
            return orig_attn(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)

        modeling_qwen3.eager_attention_forward = wrapped
        return self

    def __exit__(self, *exc):
        modeling_qwen3.eager_attention_forward = self._orig_attn
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def git_rev(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def capture_case(model, tokenizer, case: dict) -> dict:
    ids = tokenizer(case["prompt"], return_tensors="pt", add_special_tokens=False).input_ids
    out: dict = {"prompt": case["prompt"], "input_ids": ids.clone()}

    tensors: dict[str, torch.Tensor] = {}
    out["tensors"] = tensors
    with torch.no_grad():
        with Recorder(model, tensors):
            prefill = model(input_ids=ids, use_cache=True)
        logits = _cpu(prefill.logits)
        tensors["logits_last"] = logits[:, -1, :]

        # cached greedy decode (prefixed decode<k>.), checked against full-prefix recompute
        cache = prefill.past_key_values
        seq = ids.clone()
        next_tok = int(logits[0, -1].argmax())
        steps = []
        for step in range(case["decode_steps"]):
            seq = torch.cat([seq, torch.tensor([[next_tok]])], dim=1)
            pos = seq.shape[1] - 1
            prefix = f"decode{step + 1}."
            with Recorder(model, tensors, prefix):
                cached = model(
                    input_ids=torch.tensor([[next_tok]]),
                    past_key_values=cache,
                    use_cache=True,
                    cache_position=torch.tensor([pos]),
                )
            cache = cached.past_key_values
            full = model(input_ids=seq, use_cache=False)
            cached_logits = _cpu(cached.logits[:, -1, :])
            full_logits = _cpu(full.logits[:, -1, :])
            tensors[prefix + "logits_last"] = cached_logits
            tensors[prefix + "logits_full_prefix"] = full_logits
            steps.append({
                "position": pos,
                "input_token": next_tok,
                "logits_cached": cached_logits,
                "logits_full_prefix": full_logits,
                "max_abs_cached_vs_full": float((cached_logits - full_logits).abs().max()),
                "greedy_cached": int(cached_logits.argmax()),
                "greedy_full_prefix": int(full_logits.argmax()),
            })
            next_tok = int(cached_logits.argmax())
        out["decode"] = steps
        out["generated_ids"] = [s["greedy_cached"] for s in steps]
        out["first_generated_id"] = int(logits[0, -1].argmax())
    return out


def manifest(case: dict, cap: dict, tokenizer) -> dict:
    cfg = model_config()
    toolchain = load_json("toolchain.json")
    first = cap["first_generated_id"]
    return {
        "case": case["name"],
        "created_unix": time.time(),
        "model_id": cfg["model_id"],
        "checkpoint_revision": cfg["revision"],
        "tokenizer_revision": cfg["tokenizer_revision"],
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "device": "cpu",
        "dtype": "float32",
        "attention_backend": cfg["attention"],
        "generation": {"do_sample": False, "chat_template": cfg["chat_template"], "decode_steps": case["decode_steps"]},
        "act_toolchain": toolchain["repos"],
        "prompt": case["prompt"],
        "input_ids": cap["input_ids"][0].tolist(),
        "prompt_length": int(cap["input_ids"].shape[1]),
        "greedy_ids": [first] + cap["generated_ids"],
        "greedy_text": tokenizer.decode([first] + cap["generated_ids"]),
        "decode_checks": [
            {k: s[k] for k in ("position", "input_token", "max_abs_cached_vs_full", "greedy_cached", "greedy_full_prefix")}
            for s in cap["decode"]
        ],
        "tensor_key_count": len(cap["tensors"]),
        "tensor_bytes": int(sum(t.numel() * t.element_size() for t in cap["tensors"].values())),
        "project_git_revision": git_rev(ROOT),
    }


def main() -> int:
    cases = {c["name"]: c for c in load_json("prompts.json")["cases"]}
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=list(cases))
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    model, tokenizer = load_model()
    for name in args.cases:
        if name not in cases:
            print(f"unknown case {name}; known: {', '.join(cases)}", file=sys.stderr)
            return 2
        case = cases[name]
        captured = capture_case(model, tokenizer, case)
        out_dir = RUNS / name
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(captured, out_dir / "capture.pt")
        run_manifest = manifest(case, captured, tokenizer)
        with open(out_dir / "manifest.json", "w") as f:
            json.dump(run_manifest, f, indent=2)
        print(f"{name}: {run_manifest['prompt_length']} prompt tokens, greedy {run_manifest['greedy_text']!r}, "
              f"{run_manifest['tensor_bytes'] / 2**20:.1f} MiB captured -> {out_dir}")
        for step in run_manifest["decode_checks"]:
            print(f"  decode pos {step['position']}: cached vs full-prefix max abs {step['max_abs_cached_vs_full']:.3e}, "
                  f"greedy {step['greedy_cached']} / {step['greedy_full_prefix']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

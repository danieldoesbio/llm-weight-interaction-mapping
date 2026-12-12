"""Stage-1 checks: machine facts, model-pair weight diffs, MPS timing, numerical sanity.

Usage: python checks.py [BASE:INSTRUCT ...] [-o checks.json]
Pairs are directory names under ./models; default is every known pair that is present.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import platform
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import psutil
import torch
import transformers
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
KNOWN_PAIRS = ("Qwen2.5-1.5B:Qwen2.5-1.5B-Instruct", "SmolLM2-1.7B:SmolLM2-1.7B-Instruct")
CONFIG_KEYS = (
    "model_type", "num_hidden_layers", "hidden_size", "num_attention_heads",
    "num_key_value_heads", "intermediate_size", "vocab_size", "tie_word_embeddings",
    "torch_dtype", "dtype", "max_position_embeddings",
)
TYPE_MAP = {
    "self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v",
    "self_attn.o_proj": "o", "mlp.gate_proj": "gate", "mlp.up_proj": "up",
    "mlp.down_proj": "down", "input_layernorm": "norms", "post_attention_layernorm": "norms",
}
TYPE_ORDER = ("q", "k", "v", "o", "gate", "up", "down", "norms")
LAYER_RE = re.compile(r"layers\.(\d+)\.(.+)\.(weight|bias)$")
CHATML_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
COUNTRIES = (
    "France", "Japan", "Brazil", "Canada", "Egypt", "Kenya", "Norway", "Peru", "India",
    "Spain", "Italy", "Chile", "Ghana", "Nepal", "Poland", "Greece", "Turkey", "Mexico",
    "Sweden", "Austria", "Vietnam", "Morocco", "Ireland", "Portugal", "Finland",
    "Thailand", "Hungary", "Denmark", "Iceland", "Uruguay", "Jordan", "Belgium",
)
SANITY_PROMPTS = (
    "What is the capital of France?", "Name a primary color.",
    "What is two plus two?", "Give one synonym for happy.",
)
FWD_BATCH, FWD_LEN, FWD_WARMUP, FWD_REPS = 64, 64, 2, 5
GEN_BATCH, GEN_NEW_TOKENS, TOP_K = 32, 24, 100
DEVICE = "mps"
log = logging.getLogger("checks")


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def machine_facts() -> dict[str, Any]:
    disk, vm = shutil.disk_usage(ROOT), psutil.virtual_memory()
    return {
        "macos": platform.mac_ver()[0],
        "chip": sh("sysctl -n machdep.cpu.brand_string"),
        "arch": platform.machine(),
        "ram_gb": round(vm.total / 2**30, 1),
        "ram_available_gb": round(vm.available / 2**30, 1),
        "disk_free_gb": round(disk.free / 2**30, 1),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "pmset_sleep": sh("pmset -g | grep -i sleep").splitlines(),
    }


def memory_snapshot() -> dict[str, float]:
    gb = 2**30
    return {
        "process_rss_gb": round(psutil.Process().memory_info().rss / gb, 2),
        "mps_allocated_gb": round(torch.mps.current_allocated_memory() / gb, 2),
        "mps_driver_allocated_gb": round(torch.mps.driver_allocated_memory() / gb, 2),
        "system_available_gb": round(psutil.virtual_memory().available / gb, 2),
    }


def load_state(model_dir: Path) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        state.update(load_file(shard))
    return state


def config_facts(model_dir: Path, state: dict[str, torch.Tensor]) -> dict[str, Any]:
    cfg = json.loads((model_dir / "config.json").read_text())
    facts = {k: cfg[k] for k in CONFIG_KEYS if k in cfg}
    dtypes = Counter(str(t.dtype) for t in state.values())
    return {
        **facts,
        "n_tensors": len(state),
        "parameter_count_stored": sum(t.numel() for t in state.values()),
        "native_dtype": dict(dtypes),
        "has_lm_head_tensor": any(k.endswith("lm_head.weight") for k in state),
        "weights_gb": round(sum(f.stat().st_size for f in model_dir.glob("*.safetensors")) / 2**30, 2),
    }


def sq_norms(base: torch.Tensor, inst: torch.Tensor) -> tuple[float, float]:
    b, i = base.double(), inst.double()
    return float((i - b).pow(2).sum()), float(b.pow(2).sum())


def rel(diff_sq: float, base_sq: float) -> float:
    return round((diff_sq / base_sq) ** 0.5, 6) if base_sq > 0 else float("nan")


def embedding_diff(base: torch.Tensor, inst: torch.Tensor, tok: Any) -> dict[str, Any]:
    b, d = base.double(), inst.double() - base.double()
    row_rel = d.norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)
    ids = {t: tok.convert_tokens_to_ids(t) for t in CHATML_TOKENS}
    ids = {t: i for t, i in ids.items() if isinstance(i, int) and 0 <= i < b.shape[0] and i != tok.unk_token_id}
    rows = list(ids.values())
    return {
        "overall_rel_frobenius": rel(float(d.pow(2).sum()), float(b.pow(2).sum())),
        "row_rel_median": round(float(row_rel.median()), 6),
        "row_rel_max": round(float(row_rel.max()), 6),
        "row_rel_argmax_token": tok.convert_ids_to_tokens(int(row_rel.argmax())),
        "chatml_rows_rel_frobenius": rel(float(d[rows].pow(2).sum()), float(b[rows].pow(2).sum())) if rows else None,
        "chatml_per_token": {t: {"id": i, "rel": round(float(row_rel[i]), 6)} for t, i in ids.items()},
    }


def weight_diff(base: dict[str, torch.Tensor], inst: dict[str, torch.Tensor], tok: Any) -> dict[str, Any]:
    same = set(base) == set(inst) and all(base[k].shape == inst[k].shape for k in base)
    acc: dict[int, dict[str, list[float]]] = {}
    other: dict[str, float] = {}
    for name in sorted(set(base) & set(inst)):
        if base[name].shape != inst[name].shape:
            continue
        d_sq, b_sq = sq_norms(base[name], inst[name])
        m = LAYER_RE.search(name)
        kind = TYPE_MAP.get(m.group(2)) if m else None
        if kind is None:
            other[name] = rel(d_sq, b_sq)
            continue
        cell = acc.setdefault(int(m.group(1)), {}).setdefault(kind, [0.0, 0.0])
        cell[0], cell[1] = cell[0] + d_sq, cell[1] + b_sq
    table = [
        {"layer": layer, **{k: rel(*acc[layer][k]) for k in TYPE_ORDER if k in acc[layer]}}
        for layer in sorted(acc)
    ]
    emb_key = next(k for k in base if k.endswith("embed_tokens.weight"))
    return {
        "identical_names_and_shapes": same,
        "only_in_base": sorted(set(base) - set(inst)),
        "only_in_instruct": sorted(set(inst) - set(base)),
        "metric": "||instruct - base||_F / ||base||_F (weights and biases pooled per type)",
        "per_layer": table,
        "non_layer_tensors": other,
        "embedding": embedding_diff(base[emb_key], inst[emb_key], tok),
    }


def timed(fn: Callable[[], Any]) -> tuple[float, Any]:
    torch.mps.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.mps.synchronize()
    return time.perf_counter() - start, out


def load_model(model_dir: Path, dtype: torch.dtype, device: str) -> Any:
    return AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device).eval()


def chat_batch(tok: Any, questions: tuple[str, ...], device: str) -> Any:
    texts = [
        tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        for q in questions
    ]
    return tok(texts, return_tensors="pt", padding=True).to(device)


@torch.no_grad()
def greedy(model: Any, tok: Any, enc: Any, n_new: int, force_len: bool) -> torch.Tensor:
    out = model.generate(
        **enc, max_new_tokens=n_new, min_new_tokens=n_new if force_len else 0, do_sample=False,
        temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, use_cache=True,
        pad_token_id=tok.pad_token_id,
    )
    return out[:, enc["input_ids"].shape[1]:]


@torch.no_grad()
def perf(models: dict[str, Any], tok: Any) -> dict[str, Any]:
    base, inst, resident = models["base"], models["instruct"], models["resident"]
    mem = memory_snapshot()
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(0, inst.config.vocab_size, (FWD_BATCH, FWD_LEN), generator=gen).to(DEVICE)
    fwd = lambda: resident.model(input_ids=ids, use_cache=False).last_hidden_state  # noqa: E731
    for _ in range(FWD_WARMUP):
        timed(fwd)
    runs = [timed(fwd) for _ in range(FWD_REPS)]
    fwd_s = [t for t, _ in runs]
    hidden_finite = bool(torch.isfinite(runs[-1][1].float()).all())

    def copy_from(parent: Any) -> None:
        for dst, src in zip(resident.parameters(), parent.parameters()):
            dst.copy_(src)

    copy_s = [timed(lambda p=p: copy_from(p))[0] for p in (inst, base, inst)]
    enc = chat_batch(tok, tuple(f"What is the capital of {c}?" for c in COUNTRIES[:GEN_BATCH]), DEVICE)
    gen_s = [timed(lambda: greedy(resident, tok, enc, GEN_NEW_TOKENS, True))[0] for _ in range(2)]
    return {
        "memory_three_fp16_copies_loaded": mem,
        "memory_after_timing": memory_snapshot(),
        "forward_64x64_seconds": [round(t, 4) for t in fwd_s],
        "forward_64x64_tokens_per_s": round(FWD_BATCH * FWD_LEN * FWD_REPS / sum(fwd_s)),
        "forward_hidden_all_finite": hidden_finite,
        "copy_all_params_seconds": [round(t, 4) for t in copy_s],
        "n_param_tensors": sum(1 for _ in resident.parameters()),
        "parameter_count_loaded": sum(p.numel() for p in resident.parameters()),
        "generate_batch": GEN_BATCH,
        "generate_prompt_tokens": int(enc["input_ids"].shape[1]),
        "generate_24_new_tokens_seconds_cold_warm": [round(t, 3) for t in gen_s],
        "generate_new_tokens_per_s_warm": round(GEN_BATCH * GEN_NEW_TOKENS / gen_s[-1]),
    }


@torch.no_grad()
def sanity(inst_mps: Any, model_dir: Path, tok: Any) -> dict[str, Any]:
    cpu = load_model(model_dir, torch.float32, "cpu")
    rows = []
    for prompt in SANITY_PROMPTS:
        enc = chat_batch(tok, (prompt,), "cpu")
        ref = cpu(**enc).logits[0, -1].log_softmax(-1)
        raw = inst_mps(**enc.to(DEVICE)).logits[0, -1].float().cpu()
        got = raw.log_softmax(-1)
        top = ref.topk(TOP_K).indices
        rows.append({
            "prompt": prompt,
            "top1_cpu_fp32": tok.decode(int(ref.argmax())),
            "top1_mps_fp16": tok.decode(int(got.argmax())),
            "top1_agree": bool(ref.argmax() == got.argmax()),
            "max_abs_logprob_diff_full_vocab": round(float((ref - got).abs().max()), 5),
            f"max_abs_logprob_diff_top{TOP_K}": round(float((ref[top] - got[top]).abs().max()), 5),
            "top1_logprob_diff": round(float((ref.max() - got[ref.argmax()]).abs()), 5),
            "mps_nan_or_inf": bool(not torch.isfinite(raw).all()),
        })
    del cpu
    return {
        "per_prompt": rows,
        "all_top1_agree": all(r["top1_agree"] for r in rows),
        "any_nan_or_inf": any(r["mps_nan_or_inf"] for r in rows),
        "max_abs_logprob_diff_full_vocab": max(r["max_abs_logprob_diff_full_vocab"] for r in rows),
    }


def check_pair(pair: str) -> dict[str, Any]:
    base_dir, inst_dir = (MODELS / name for name in pair.split(":"))
    tok = AutoTokenizer.from_pretrained(inst_dir, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_tok = AutoTokenizer.from_pretrained(base_dir)
    base_sd, inst_sd = load_state(base_dir), load_state(inst_dir)
    result: dict[str, Any] = {
        "config": {"base": config_facts(base_dir, base_sd), "instruct": config_facts(inst_dir, inst_sd)},
        "tokenizer": {
            "vocab_identical": base_tok.get_vocab() == tok.get_vocab(),
            "base_has_chat_template": base_tok.chat_template is not None,
            "pad_token": tok.pad_token, "eos_token": tok.eos_token,
        },
        "weight_diff": weight_diff(base_sd, inst_sd, tok),
    }
    del base_sd, inst_sd
    gc.collect()
    log.info("%s: weight diff done, loading 3 fp16 copies on MPS", pair)
    models = {
        "base": load_model(base_dir, torch.float16, DEVICE),
        "instruct": load_model(inst_dir, torch.float16, DEVICE),
        "resident": load_model(inst_dir, torch.float16, DEVICE),
    }
    result["perf"] = perf(models, tok)
    log.info("%s: perf done", pair)
    result["sanity_fp16_mps_vs_fp32_cpu"] = sanity(models["instruct"], inst_dir, tok)
    question = SANITY_PROMPTS[0]
    enc = chat_batch(tok, (question,), DEVICE)
    reply = tok.decode(greedy(models["instruct"], tok, enc, GEN_NEW_TOKENS, False)[0], skip_special_tokens=True)
    result["chat_generation"] = {
        "prompt": question, "templated_input": tok.decode(enc["input_ids"][0]), "reply": reply,
    }
    del models
    gc.collect()
    torch.mps.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", nargs="*", help="BASE:INSTRUCT directory names under ./models")
    parser.add_argument("--output", "-o", type=Path, default=ROOT / "checks.json")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    pairs = args.pairs or [p for p in KNOWN_PAIRS if all((MODELS / n / "config.json").exists() for n in p.split(":"))]
    if not pairs or any(p.count(":") != 1 for p in pairs):
        log.error("no valid BASE:INSTRUCT pairs: %s", pairs)
        return 2
    report: dict[str, Any] = {"machine": machine_facts(), "pairs": {}}
    status = 0
    for pair in pairs:
        try:
            report["pairs"][pair] = check_pair(pair)
        except Exception as exc:  # keep partial results for the other pairs
            log.exception("pair %s failed", pair)
            report["pairs"][pair] = {"error": f"{type(exc).__name__}: {exc}"}
            status = 1
        args.output.write_text(json.dumps(report, indent=1))
    report["machine"]["disk_free_gb_end"] = round(shutil.disk_usage(ROOT).free / 2**30, 1)
    report["machine"]["ram_available_gb_end"] = round(psutil.virtual_memory().available / 2**30, 1)
    args.output.write_text(json.dumps(report, indent=1))
    log.info("wrote %s", args.output)
    return status


if __name__ == "__main__":
    sys.exit(main())

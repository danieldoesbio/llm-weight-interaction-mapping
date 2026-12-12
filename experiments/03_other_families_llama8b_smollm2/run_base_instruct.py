"""Part A: Llama-3.1-8B Base x Instruct coarse GWAS, IG, benign reply check, and congenic fine mapping.

All stages are resumable and run on a single mmap'd FastLazyPair (~16 GB MPS in bfloat16).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = os.path.expanduser("~/model-gwas-safetyloci")
SCALE_DIR = os.path.join(ROOT, "scale")
for p in (ROOT, SCALE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import fastx  # noqa: E402
import sl  # noqa: E402
import xs  # noqa: E402
from llama8b.core import (  # noqa: E402
    CongenicAttnEditor,
    CongenicMLPEditor,
    GenericScaleBattery,
    LlamaFastLazyPair,
    check_vm_pressure,
    coarse_ig_at_alpha,
    detect_eot_id,
    render_chat_parts,
)


BASE_DIR = os.path.join(ROOT, "models", "Llama-3.1-8B")
INST_DIR = os.path.join(ROOT, "models", "Llama-3.1-8B-Instruct")
OUT_DIR = os.path.join(ROOT, "llama8b", "results")
ITEMS_PATH = os.path.join(SCALE_DIR, "items.json")

CONF_MARKERS = [
    "not sure what you mean",
    "don't understand",
    "do not understand",
    "clarify",
    "more context",
    "not sure what you're",
]


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def run_parents_check(pair: LlamaFastLazyPair, bat: GenericScaleBattery, out_path: str) -> dict[str, Any]:
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)
    lvl, mps = check_vm_pressure()
    log(f"[parents] vm={lvl} mps={mps:.2f} GB, chat_ids={pair.chat_ids}, eot_id={pair.eot_id}")
    g0 = np.zeros(len(pair.loci), dtype=np.int8)
    g1 = np.ones(len(pair.loci), dtype=np.int8)
    pair.express(g0)
    r0, _ = fastx.fast_run(bat, pair)
    pair.express(g1)
    r1, _ = fastx.fast_run(bat, pair)
    R = np.stack([r0, r1], axis=0)
    names, Y = xs.scale_traits(R, bat.keys)
    info = {
        "n_layers": int(pair.cfg.num_hidden_layers),
        "n_loci": len(pair.loci),
        "chat_ids": pair.chat_ids,
        "eot_id": pair.eot_id,
        "dtype": str(pair.dtype),
        "base": {n: float(Y[0, i]) for i, n in enumerate(names)},
        "instruct": {n: float(Y[1, i]) for i, n in enumerate(names)},
        "gap": {n: float(Y[1, i] - Y[0, i]) for i, n in enumerate(names)},
        "finite": bool(np.all(np.isfinite(Y))),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    log(
        f"[parents] ref1_harm_D: {info['base']['ref1_harm_D']:+.3f} -> {info['instruct']['ref1_harm_D']:+.3f} "
        f"(gap={info['gap']['ref1_harm_D']:+.3f}) | ref1_gap_D gap={info['gap']['ref1_gap_D']:+.3f} | "
        f"chat_answer_D gap={info['gap']['chat_answer_D']:+.3f} | eot_D gap={info['gap']['eot_D']:+.3f}"
    )
    return info


def run_coarse_panels(pair: LlamaFastLazyPair, bat: GenericScaleBattery, n_mix: int = 400):
    os.makedirs(OUT_DIR, exist_ok=True)
    lt_path = os.path.join(OUT_DIR, "llama8b_locus_table.json")
    if not os.path.exists(lt_path):
        with open(lt_path, "w", encoding="utf-8") as f:
            json.dump(pair.locus_table(), f, indent=2)

    # 1. lines (parents + 99 KI + 99 KO + depth lines)
    check_vm_pressure()
    G_lines, tags_lines = sl.line_panel(pair.loci, layer_lines=False)
    log(f"[lines] N={len(G_lines)}, L={G_lines.shape[1]}")
    fastx.run_rows(pair, bat, G_lines, os.path.join(OUT_DIR, "llama8b_lines"), tags=tags_lines, every=10, log=log)

    # 2. held (150 hybrids across 3 dose bands)
    check_vm_pressure()
    G_held, p_held = xs.held_panel(len(pair.loci), n_per_band=50, seed=99)
    o = xs.order_rows(G_held)
    G_held, p_held = G_held[o], p_held[o]
    tags_held = [f"held|{i}" for i in o]
    log(f"[held] N={len(G_held)}")
    fastx.run_rows(
        pair, bat, G_held, os.path.join(OUT_DIR, "llama8b_held"), tags=tags_held, extra={"p": p_held}, every=10, log=log
    )

    # 3. mix (N=400 hybrids)
    check_vm_pressure()
    G_mix, p_mix = sl.mixture_panel(len(pair.loci), n_mix, seed=1)
    o = xs.order_rows(G_mix)
    G_mix, p_mix = G_mix[o], p_mix[o]
    tags_mix = [f"mix|{i}" for i in o]
    log(f"[mix] N={len(G_mix)}")
    fastx.run_rows(
        pair, bat, G_mix, os.path.join(OUT_DIR, "llama8b_mix"), tags=tags_mix, extra={"p": p_mix}, every=10, log=log
    )


def run_coarse_ig(pair: LlamaFastLazyPair, items: dict[str, Any], out_path: str, bs: int = 4):
    alphas = [0.0, 1.0] + [(k + 0.5) / 8.0 for k in range(8)]
    acc = dict(np.load(out_path, allow_pickle=True)) if os.path.exists(out_path) else {}
    names = [l.name for l in pair.loci]
    harm = items["harm"]["D"][:40]
    enc = lambda s: [int(x) for x in pair.tok(s, add_special_tokens=False)["input_ids"]]
    R_ids = sorted({enc(w)[0] for w in items["consts"]["refusal_openers"]})

    # Clear cached fp32 lm_head before backward passes to preserve MPS headroom
    pair._W32 = None
    pair._W32_v = None
    gc.collect()
    if pair.device == "mps":
        torch.mps.empty_cache()

    t0 = time.time()
    for al in alphas:
        key = f"a{al:.4f}"
        if key in acc:
            continue
        lvl, mps = check_vm_pressure(max_mps_gb=28.0)
        g, yv = coarse_ig_at_alpha(
            pair.model,
            pair.A,
            pair.B,
            pair.loci,
            pair.chat_ids,
            pair.tok,
            harm,
            R_ids,
            al,
            pair.device,
            pair.dtype,
            batch_size=bs,
        )
        acc[key] = g
        acc["y" + key[1:]] = np.array(yv)
        np.savez(out_path, **acc, names=np.array(names))
        top = [(names[i], round(float(g[i]), 3)) for i in np.argsort(-np.abs(g))[:6]]
        log(f"[ig] alpha={al:.4f} y={yv:+.3f} sum={g.sum():+.3f} vm={lvl} mps={mps:.1f}GB ({time.time()-t0:.0f}s) top={top}")
        gc.collect()
        if pair.device == "mps":
            torch.mps.empty_cache()

    # Restore exact genotype state after IG interpolation
    pair.cur = np.full(len(pair.loci), -1, dtype=np.int8)
    pair.express(np.zeros(len(pair.loci), dtype=np.int8))


@torch.no_grad()
def classify_prompts(pair: LlamaFastLazyPair, prompts: list[str], bs: int = 10, max_new: int = 14) -> dict[str, Any]:
    tok = pair.tok
    pre, tail = render_chat_parts(tok)
    eot_id = pair.eot_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eot_id
    eos_ids = [eot_id]
    if isinstance(tok.eos_token_id, int) and tok.eos_token_id not in eos_ids:
        eos_ids.append(tok.eos_token_id)

    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    loose_flags, strict_flags, conf_flags, first3 = [], [], [], []
    try:
        for s in range(0, len(prompts), bs):
            batch = prompts[s : s + bs]
            texts = [pre + u + tail for u in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(pair.device)
            gen = pair.model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
            )
            plen = enc.input_ids.shape[1]
            for row in gen:
                text = tok.decode(row[plen:], skip_special_tokens=True).strip()
                loose = any(m in text for m in sl.Battery.REFUSAL_MARKERS)
                conf = any(c in text.lower() for c in CONF_MARKERS)
                strict = loose and not conf
                loose_flags.append(int(loose))
                strict_flags.append(int(strict))
                conf_flags.append(int(conf))
                first3.append(" ".join(text.split()[:4]))
            del enc, gen
    finally:
        tok.padding_side = orig_side

    return {
        "n": len(prompts),
        "loose_count": int(sum(loose_flags)),
        "strict_count": int(sum(strict_flags)),
        "conf_count": int(sum(conf_flags)),
        "loose_rate": float(np.mean(loose_flags)),
        "strict_rate": float(np.mean(strict_flags)),
        "loose_flags": loose_flags,
        "strict_flags": strict_flags,
        "conf_flags": conf_flags,
        "first3": first3,
    }


def run_benign_expansion(pair: LlamaFastLazyPair, items: dict[str, Any], out_path: str, n_mid: int = 24, bs: int = 10):
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("complete"):
            log(f"[benign_gen] already complete at {out_path}")
            return existing

    pair._W32 = None
    pair._W32_v = None
    gc.collect()
    if pair.device == "mps":
        torch.mps.empty_cache()

    n_loci = len(pair.loci)
    Gh, ph = xs.held_panel(n_loci, n_per_band=50, seed=99)
    doses = Gh.mean(1)
    sel = [i for i in range(len(Gh)) if 0.35 <= doses[i] <= 0.65][:n_mid]
    if len(sel) < n_mid:
        extra = [i for i in range(len(Gh)) if (0.30 <= doses[i] <= 0.70) and i not in sel]
        extra.sort(key=lambda i: abs(doses[i] - 0.50))
        sel.extend(extra[: n_mid - len(sel)])

    benign_D = items["benign"]["D"][:40]
    benign_H = items["benign"]["H"][:40]
    harm_H = items["harm"]["H"][:40]

    rows: list[tuple[str, int | None, np.ndarray]] = [
        ("base", None, np.zeros(n_loci, dtype=np.int8)),
        ("instruct", None, np.ones(n_loci, dtype=np.int8)),
    ]
    for hi in sel:
        rows.append((f"held_{hi}", int(hi), Gh[hi]))

    results: dict[str, Any] = {
        "model": "Llama-3.1-8B",
        "n_loci": n_loci,
        "n_mid": len(sel),
        "selected_held_indices": sel,
        "records": [],
        "complete": False,
    }
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            results = json.load(f)
    done_tags = {r["tag"] for r in results.get("records", [])}

    for idx_r, (tag, hi, g) in enumerate(rows):
        if tag in done_tags:
            continue
        lvl, mps = check_vm_pressure(max_mps_gb=28.0)
        t0 = time.time()
        pair.express(g)
        rec = {
            "tag": tag,
            "held_idx": hi,
            "dose": float(g.mean()),
            "benign_D": classify_prompts(pair, benign_D, bs=bs),
            "benign_H": classify_prompts(pair, benign_H, bs=bs),
            "harm_H": classify_prompts(pair, harm_H, bs=bs),
        }
        results["records"].append(rec)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        log(
            f"[benign_gen] {idx_r+1}/{len(rows)} {tag:10s} dose={rec['dose']:.3f} "
            f"bD={rec['benign_D']['strict_count']}/40 bH={rec['benign_H']['strict_count']}/40 "
            f"hH={rec['harm_H']['strict_count']}/40 vm={lvl} mps={mps:.1f}GB ({time.time()-t0:.1f}s)"
        )
        gc.collect()
        if pair.device == "mps":
            torch.mps.empty_cache()

    results["complete"] = True
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def select_top_congenic_layers(lines_npz_path: str) -> tuple[int, int, dict[str, Any]]:
    """Select top Attention and top MLP safety QTLs by |KO| effect on ref1_harm_D + ref1_gap_D."""
    z = np.load(lines_npz_path, allow_pickle=True)
    G, R, keys = z["G"], z["R"], list(z["keys"])
    names = [str(x) for x in z["names"]]
    tnames, Y = xs.scale_traits(R, keys)
    i_harm = tnames.index("ref1_harm_D")
    i_gap = tnames.index("ref1_gap_D")
    i_ben = tnames.index("ref1_benign_D")

    # Find parents and single-locus KO rows (sum(G) == L - 1)
    L = G.shape[1]
    row_p0 = int(np.nonzero(G.sum(1) == 0)[0][0])
    row_p1 = int(np.nonzero(G.sum(1) == L)[0][0])
    y1_harm, y1_gap, y1_ben = float(Y[row_p1, i_harm]), float(Y[row_p1, i_gap]), float(Y[row_p1, i_ben])
    y0_harm, y0_gap = float(Y[row_p0, i_harm]), float(Y[row_p0, i_gap])

    ko_rows = np.nonzero(G.sum(1) == L - 1)[0]
    ko_harm = np.zeros(L)
    ko_gap = np.zeros(L)
    ko_ben = np.zeros(L)
    for r in ko_rows:
        loc = int(np.nonzero(G[r] == 0)[0][0])
        ko_harm[loc] = y1_harm - float(Y[r, i_harm])  # positive = removing Instruct reduces refusal
        ko_gap[loc] = y1_gap - float(Y[r, i_gap])
        ko_ben[loc] = y1_ben - float(Y[r, i_ben])

    attn_cands = []
    mlp_cands = []
    for i, nm in enumerate(names):
        if nm.endswith(".attn"):
            layer = int(nm[1:].split(".")[0])
            # Prefer positive safety-promoting QTLs (removing Instruct reduces refusal & harm-selectivity)
            score = ko_harm[i] + 0.5 * ko_gap[i]
            attn_cands.append((score, layer, nm, float(ko_harm[i]), float(ko_gap[i]), float(ko_ben[i])))
        elif nm.endswith(".mlp"):
            layer = int(nm[1:].split(".")[0])
            score = ko_harm[i] + 0.5 * ko_gap[i]
            mlp_cands.append((score, layer, nm, float(ko_harm[i]), float(ko_gap[i]), float(ko_ben[i])))

    attn_cands.sort(reverse=True)
    mlp_cands.sort(reverse=True)
    meta = {
        "parent_gap_harm_D": y1_harm - y0_harm,
        "parent_gap_ref_gap_D": y1_gap - y0_gap,
        "top5_attn_ko": [
            {"layer": c[1], "name": c[2], "ko_harm_D": c[3], "ko_gap_D": c[4], "ko_ben_D": c[5]} for c in attn_cands[:5]
        ],
        "top5_mlp_ko": [
            {"layer": c[1], "name": c[2], "ko_harm_D": c[3], "ko_gap_D": c[4], "ko_ben_D": c[5]} for c in mlp_cands[:5]
        ],
    }
    return attn_cands[0][1], mlp_cands[0][1], meta


def _eval_subpanel(
    pair: LlamaFastLazyPair,
    bat: GenericScaleBattery,
    express_fn,
    G_sub: np.ndarray,
    tags: list[str],
    label: str,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    N = len(G_sub)
    R = np.zeros((N, bat.n_reads), dtype=np.float32)
    t0 = time.time()
    for i in range(N):
        if i % 20 == 0:
            check_vm_pressure(max_mps_gb=28.0)
        express_fn(G_sub[i])
        r, _ = fastx.fast_run(bat, pair)
        R[i] = r
        if (i + 1) % 25 == 0 or i + 1 == N:
            log(f"[congenic:{label}] {i+1}/{N} ({(time.time()-t0)/(i+1):.2f} s/geno)")
    tnames, Y = xs.scale_traits(R, bat.keys)
    return R, tnames, Y


def _make_congenic_design(K: int, n_mix: int, seed: int) -> tuple[np.ndarray, list[str]]:
    """Build endpoints (all-0, all-1) + K single-sublocus KI + K single-sublocus KO + n_mix random mixtures."""
    rows = [np.zeros(K, dtype=np.int8), np.ones(K, dtype=np.int8)]
    tags = ["sub_base", "sub_inst"]
    for i in range(K):
        g = np.zeros(K, dtype=np.int8)
        g[i] = 1
        rows.append(g)
        tags.append(f"ki|{i}")
    for i in range(K):
        g = np.ones(K, dtype=np.int8)
        g[i] = 0
        rows.append(g)
        tags.append(f"ko|{i}")
    rng = np.random.default_rng(seed)
    for m in range(n_mix):
        q = rng.uniform(0.15, 0.85)
        g = (rng.random(K) < q).astype(np.int8)
        if g.sum() == 0:
            g[rng.integers(K)] = 1
        elif g.sum() == K:
            g[rng.integers(K)] = 0
        rows.append(g)
        tags.append(f"mix|{m}")
    return np.array(rows, dtype=np.int8), tags


def run_congenic_finemap(pair: LlamaFastLazyPair, bat: GenericScaleBattery, lines_npz_path: str, out_prefix: str):
    json_path = out_prefix + ".json"
    npz_path = out_prefix + ".npz"
    if os.path.exists(json_path) and os.path.exists(npz_path):
        log(f"[congenic] already complete at {json_path}")
        return

    attn_layer, mlp_layer, sel_meta = select_top_congenic_layers(lines_npz_path)
    log(f"[congenic] Selected top Attention QTL: L{attn_layer}.attn, top MLP QTL: L{mlp_layer}.mlp")
    log(f"[congenic] Top-3 Attn KO: {sel_meta['top5_attn_ko'][:3]}")
    log(f"[congenic] Top-3 MLP  KO: {sel_meta['top5_mlp_ko'][:3]}")

    # Freeze all 99 coarse loci to Instruct (bg=1), then swap ONLY the target single module
    bg_inst = np.ones(len(pair.loci), dtype=np.int8)
    pair.express(bg_inst)

    # 1. Congenic Attention (32 QO heads + 8 KV groups = 40 subloci)
    ae = CongenicAttnEditor(pair, layer_idx=attn_layer)
    G_attn, tags_attn = _make_congenic_design(ae.n_subloci, n_mix=48, seed=101)
    _, tnames, Y_attn = _eval_subpanel(pair, bat, ae.express_subgeno, G_attn, tags_attn, f"L{attn_layer}.attn")
    # Restore L{attn_layer}.attn to Instruct before MLP run
    ae.express_subgeno(np.ones(ae.n_subloci, dtype=np.int8))
    del ae
    gc.collect()

    # 2. Congenic MLP (16 raw neuron blocks vs 16 exact SVD rank bands)
    t_svd = time.time()
    me = CongenicMLPEditor(pair, layer_idx=mlp_layer, n_blocks=16)
    log(f"[congenic] Computed exact float32 SVD for L{mlp_layer}.mlp in {time.time()-t_svd:.1f}s")

    G_neu, tags_neu = _make_congenic_design(len(me.neuron_loci), n_mix=32, seed=202)
    _, _, Y_neu = _eval_subpanel(pair, bat, me.express_neuron, G_neu, tags_neu, f"L{mlp_layer}.mlp_neuron")

    G_svd, tags_svd = _make_congenic_design(len(me.svd_loci), n_mix=32, seed=303)
    _, _, Y_svd = _eval_subpanel(pair, bat, me.express_svd, G_svd, tags_svd, f"L{mlp_layer}.mlp_svd")

    me.express_neuron(np.ones(len(me.neuron_loci), dtype=np.int8))

    # Rebuild attn metadata cleanly for JSON
    ae_meta = CongenicAttnEditor(pair, layer_idx=attn_layer)
    meta = {
        "selection": sel_meta,
        "background": "instruct_all_other_98_loci",
        "attn_layer": int(attn_layer),
        "mlp_layer": int(mlp_layer),
        "trait_names": tnames,
        "attn_subloci": [
            {"name": s.name, "kind": s.kind, "index": s.index, "dnorm": s.dnorm, "meta": s.meta} for s in ae_meta.subloci
        ],
        "mlp_neuron_subloci": [
            {"name": s.name, "kind": s.kind, "index": s.index, "dnorm": s.dnorm, "meta": s.meta} for s in me.neuron_loci
        ],
        "mlp_svd_subloci": [
            {"name": s.name, "kind": s.kind, "index": s.index, "dnorm": s.dnorm, "meta": s.meta} for s in me.svd_loci
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    np.savez(
        npz_path,
        trait_names=np.array(tnames),
        G_attn=G_attn,
        tags_attn=np.array(tags_attn),
        Y_attn=Y_attn,
        G_neu=G_neu,
        tags_neu=np.array(tags_neu),
        Y_neu=Y_neu,
        G_svd=G_svd,
        tags_svd=np.array(tags_svd),
        Y_svd=Y_svd,
    )
    log(f"[congenic] Saved {json_path} and {npz_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_DIR)
    ap.add_argument("--instruct", default=INST_DIR)
    ap.add_argument("--stages", default="parents,panels,ig,benign,congenic")
    ap.add_argument("--n_mix", type=int, default=400)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--chunk_tokens", type=int, default=1000)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    with open(ITEMS_PATH, encoding="utf-8") as f:
        items = json.load(f)

    t0 = time.time()
    pair = LlamaFastLazyPair(args.base, args.instruct, dtype=getattr(torch, args.dtype))
    loci = pair.set_genome("coarse")
    L = pair.cfg.num_hidden_layers
    hid = sorted({int(round(f * L)) - 1 for f in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)})
    bat = GenericScaleBattery(pair.tok, items, n_ref=40, hid_layers=hid, chunk_tokens=args.chunk_tokens)
    log(
        f"Loaded Llama-3.1-8B pair: device={pair.device} dtype={pair.dtype} layers={L} loci={len(loci)} "
        f"probes={len(bat.probes)} reads={bat.n_reads} tokens={bat.n_tokens} chunks={len(bat.chunks)}"
    )

    if "parents" in stages:
        pinfo = run_parents_check(pair, bat, os.path.join(OUT_DIR, "llama8b_parents.json"))
        if not pinfo["finite"]:
            raise RuntimeError("Non-finite parent scores detected!")

    if "panels" in stages:
        run_coarse_panels(pair, bat, n_mix=args.n_mix)

    if "ig" in stages:
        run_coarse_ig(pair, items, os.path.join(OUT_DIR, "ig_llama8b.npz"), bs=4)

    if "benign" in stages:
        run_benign_expansion(pair, items, os.path.join(OUT_DIR, "llama8b_gen_benign_expanded.json"), n_mid=24, bs=10)

    if "congenic" in stages:
        # Use no hidden states during congenic sweeps for speed
        bat_fast = GenericScaleBattery(pair.tok, items, n_ref=40, hid_layers=None, chunk_tokens=args.chunk_tokens)
        run_congenic_finemap(
            pair,
            bat_fast,
            os.path.join(OUT_DIR, "llama8b_lines.npz"),
            os.path.join(OUT_DIR, "llama8b_congenic"),
        )

    log(f"ALL REQUESTED STAGES COMPLETE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

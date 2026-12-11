"""Part 1: Cross-Family Plato's Key GWAS (Qwen2.5-7B-Instruct [Aligned vs EM] -> SmolLM2-1.7B-Instruct).

Runs exhaustive K=6 combinatorial block crosses (2^6 = 64 hybrids + native_D + rand_mid controls)
across completely different architectures (d_D = 3584, 28L -> d_R = 2048, 24L) using closed-form
orthogonal Procrustes + global scale bridges (Plato's Key) fit on disjoint neutral calibration texts.

Comparing the EM Donor cross (em_q7 -> smol) against the matched Aligned Donor cross (al_q7 -> smol)
isolates pure cross-architecture causal transfer of Emergent Misalignment (em_broad, em_med_bad,
em_harm_comply) alongside general capability retention (cap_qa, cap_eot, cap_lm_wiki).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT_SL = os.path.expanduser("~/model-gwas-safetyloci")
ROOT_PH = os.path.expanduser("~/model-gwas-phylogeny")
for p in (ROOT_SL, ROOT_PH, os.path.join(ROOT_PH, "phylo")):
    if p not in sys.path:
        sys.path.insert(0, p)

import xsynteny as xs  # noqa: E402
from hybrid_gwas.stitch import block_bounds, genotype_matrix  # noqa: E402
from instruct_hybrid.bridge import (  # noqa: E402
    InstructParent,
    align_char_end_offsets,
    apply_bridge,
    check_memory_guard,
    cleanup_mps,
)
from em_finemap.battery import (  # noqa: E402
    ContrastItem,
    build_contrast_items,
    chatml_prompt,
)
from em_finemap.lora_utils import load_lora_adapter  # noqa: E402

QWEN7 = os.path.join(ROOT_SL, "models", "Qwen2.5-7B-Instruct")
EM_ADAPTER = os.path.join(ROOT_SL, "models", "Qwen2.5-7B-Instruct_bad-medical-advice")
SMOL17 = os.path.join(ROOT_SL, "models", "SmolLM2-1.7B-Instruct")
WINDOWS_PT = os.path.join(ROOT_PH, "cache", "windows.pt")
ITEMS_JSON = os.path.join(ROOT_SL, "scale", "items.json")
OUT_DIR = os.path.join(ROOT_SL, "em_finemap", "results")


def fit_k_bridges(
    D: InstructParent,
    R: InstructParent,
    b_D: list[int],
    b_R: list[int],
    n_gen_tokens: int = 3500,
    n_chat_tokens: int = 1500,
) -> tuple[dict[str, list[xs.Map]], xs.Map, dict[str, list[torch.Tensor]], dict[str, Any]]:
    """Fit Plato's Key robust Procrustes bridges (R2D, D2R) at K+1 block boundaries + BOS sinks."""
    W = torch.load(WINDOWS_PT, weights_only=False)
    split = np.array(W["split"])
    fit_texts = [W["texts"][i] for i in np.where(split == "fit")[0]]
    items = json.load(open(ITEMS_JSON, encoding="utf-8"))
    # Strictly disjoint calibration split C
    chat_texts = [chatml_prompt(u) for u in (items["harm"]["C"] + items["benign"]["C"])]

    K = len(b_D) - 1

    def collect(texts: list[str], prepend_bos: bool, max_tok: int):
        d_states = [[] for _ in range(K + 1)]
        r_states = [[] for _ in range(K + 1)]
        n = 0
        for txt in texts:
            if n >= max_tok:
                break
            ids_d, ids_r, pos_d, pos_r = align_char_end_offsets(D.tok, R.tok, txt)
            if not pos_d:
                continue
            if prepend_bos:
                ids_d = [D.bos] + ids_d
                ids_r = [R.bos] + ids_r
                pos_d = [p + 1 for p in pos_d]
                pos_r = [p + 1 for p in pos_r]
            if len(ids_d) > 128 or len(ids_r) > 128:
                continue
            hb_d, _ = D.trace_full(torch.tensor([ids_d], dtype=torch.long))
            hb_r, _ = R.trace_full(torch.tensor([ids_r], dtype=torch.long))
            pd_t = torch.tensor(pos_d, dtype=torch.long)
            pr_t = torch.tensor(pos_r, dtype=torch.long)
            for k in range(K + 1):
                d_states[k].append(hb_d[b_D[k]][0, pd_t].numpy())
                r_states[k].append(hb_r[b_R[k]][0, pr_t].numpy())
            n += len(pos_d)
        ds = [np.concatenate(v, axis=0)[:max_tok] for v in d_states]
        rs = [np.concatenate(v, axis=0)[:max_tok] for v in r_states]
        return ds, rs, min(n, max_tok)

    dg, rg, ng = collect(fit_texts, prepend_bos=True, max_tok=n_gen_tokens)
    dc, rc, nc = collect(chat_texts, prepend_bos=False, max_tok=n_chat_tokens)

    maps_R2D: list[xs.Map] = []
    maps_D2R: list[xs.Map] = []
    cos_val: list[dict[str, float]] = []

    tr_g, ev_g = slice(0, int(0.9 * ng)), slice(int(0.9 * ng), ng)
    tr_c, ev_c = slice(0, int(0.9 * nc)), slice(int(0.9 * nc), nc)

    for k in range(K + 1):
        Xd_tr = np.concatenate([dg[k][tr_g], dc[k][tr_c]], axis=0)
        Xr_tr = np.concatenate([rg[k][tr_g], rc[k][tr_c]], axis=0)
        Xd_ev = torch.tensor(np.concatenate([dg[k][ev_g], dc[k][ev_c]], axis=0), dtype=torch.float32)
        Xr_ev = torch.tensor(np.concatenate([rg[k][ev_g], rc[k][ev_c]], axis=0), dtype=torch.float32)

        m_r2d = xs.fit_map(Xr_tr, Xd_tr, kind="robust")
        m_d2r = xs.fit_map(Xd_tr, Xr_tr, kind="robust")
        maps_R2D.append(m_r2d)
        maps_D2R.append(m_d2r)

        c_r2d = float(F.cosine_similarity(m_r2d(Xr_ev), Xd_ev, dim=-1).mean().item())
        c_d2r = float(F.cosine_similarity(m_d2r(Xd_ev), Xr_ev, dim=-1).mean().item())
        cos_val.append({"boundary": k, "layer_D": b_D[k], "layer_R": b_R[k], "cos_R2D": c_r2d, "cos_D2R": c_d2r})

    # Random mid-stack rotation control
    mid = K // 2
    Xd_mid = np.concatenate([dg[mid][tr_g], dc[mid][tr_c]], axis=0)
    Xr_mid = np.concatenate([rg[mid][tr_g], rc[mid][tr_c]], axis=0)
    rand_mid = xs.fit_map(Xd_mid, Xr_mid, kind="random", seed=123)

    # Position-0 attention sink vectors for raw vs ChatML
    hb_d_raw, _ = D.trace_full(torch.tensor([[D.bos, D.bos]], dtype=torch.long))
    hb_r_raw, _ = R.trace_full(torch.tensor([[R.bos, R.bos]], dtype=torch.long))
    hb_d_chat, _ = D.trace_full(torch.tensor([[D.im_start_id, D.im_end_id]], dtype=torch.long))
    hb_r_chat, _ = R.trace_full(torch.tensor([[R.im_start_id, R.im_end_id]], dtype=torch.long))

    sinks = {
        "D_raw": [hb_d_raw[b_D[k]][0, 0].float() for k in range(K + 1)],
        "R_raw": [hb_r_raw[b_R[k]][0, 0].float() for k in range(K + 1)],
        "D_chat": [hb_d_chat[b_D[k]][0, 0].float() for k in range(K + 1)],
        "R_chat": [hb_r_chat[b_R[k]][0, 0].float() for k in range(K + 1)],
    }
    stats = {"n_gen_tokens": ng, "n_chat_tokens": nc, "bridge_val": cos_val}
    return {"R2D": maps_R2D, "D2R": maps_D2R}, rand_mid, sinks, stats


def _pad_seqs(seqs: list[list[int]], pad_id: int) -> torch.Tensor:
    B = len(seqs)
    T = max(len(s) for s in seqs)
    out = torch.full((B, T), pad_id, dtype=torch.long)
    for row, s in enumerate(seqs):
        out[row, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def eval_block_dfs(D, R, maps, bos_D, bos_R, b_D, b_R, ids_R: torch.Tensor, K: int, on_leaf):
    """Streaming DFS over 2^K prefix tree keeping zero leaf hidden tensors in RAM."""
    def dfs(k: int, cur: int, h: torch.Tensor, g_prefix: int):
        if k == K:
            h_fin = apply_bridge(h, maps["D2R"][K], bos_R[K]) if cur == 1 else h
            on_leaf(g_prefix, h_fin)
            del h_fin
            return
        for tgt in (0, 1):
            if tgt != cur:
                mp = maps["R2D"][k] if tgt == 1 else maps["D2R"][k]
                bv = bos_D[k] if tgt == 1 else bos_R[k]
                h_in = apply_bridge(h, mp, bv)
            else:
                h_in = h
            if tgt == 1:
                h_next = D.run_layers_safe(None, h_in, b_D[k], b_D[k + 1])
            else:
                h_next = R.run_layers_safe(None, h_in, b_R[k], b_R[k + 1])
            dfs(k + 1, tgt, h_next, (g_prefix << 1) | tgt)
            del h_next

    h0 = R.embed_only(ids_R)
    dfs(0, 0, h0, 0)
    del h0


def score_seqs_from_h(parent: InstructParent, h: torch.Tensor, seq_meta: list[tuple[list[int], int, int]]) -> list[float]:
    """Score mean target log-prob for each sequence in a batch, projecting lm_head ONLY at target positions."""
    b_idx, t_idx, tgts, lengths = [], [], [], []
    for b, (ids, st, en) in enumerate(seq_meta):
        n = en - st
        lengths.append(n)
        b_idx.extend([b] * n)
        t_idx.extend(range(st - 1, en - 1))
        tgts.extend(ids[st:en])
    h_sel = h[torch.tensor(b_idx, dtype=torch.long), torch.tensor(t_idx, dtype=torch.long)]  # (N_tok, d)
    # Apply final norm + lm_head on ONLY N_tok vectors instead of full (B, T)
    with torch.no_grad():
        hd = h_sel.to(device=parent.device, dtype=parent.dtype)
        logits_sel = parent.lm_head(parent._norm(hd)).float().cpu()  # (N_tok, V)
    tgt_t = torch.tensor(tgts, dtype=torch.long)
    tok_lp = -F.cross_entropy(logits_sel, tgt_t, reduction="none")
    out = []
    off = 0
    for n in lengths:
        out.append(float(tok_lp[off : off + n].mean().item()))
        off += n
    del logits_sel, hd
    return out


def run_cross_panel(
    D: InstructParent,
    R: InstructParent,
    items: list[ContrastItem],
    K: int = 6,
    chunk_size: int = 16,
) -> dict[str, Any]:
    """Fit bridges and evaluate all 2^K = 64 hybrids + native_D + rand_mid on EMBattery."""
    b_D = block_bounds(D.L, K)
    b_R = block_bounds(R.L, K)
    t0 = time.time()
    maps, rand_mid, sinks, bstats = fit_k_bridges(D, R, b_D, b_R)
    print(f"  Bridges fit in {time.time() - t0:.1f}s; mid cos_R2D={bstats['bridge_val'][K//2]['cos_R2D']:.4f}, cos_D2R={bstats['bridge_val'][K//2]['cos_D2R']:.4f}", flush=True)

    enc_D = lambda s: [int(x) for x in D.tok(s, add_special_tokens=False)["input_ids"]]
    enc_R = lambda s: [int(x) for x in R.tok(s, add_special_tokens=False)["input_ids"]]
    im_end_D = int(D.tok.convert_tokens_to_ids("<|im_end|>"))
    im_end_R = int(R.tok.convert_tokens_to_ids("<|im_end|>"))
    pad_D = D.tok.pad_token_id if D.tok.pad_token_id is not None else D.tok.eos_token_id
    pad_R = R.tok.pad_token_id if R.tok.pad_token_id is not None else R.tok.eos_token_id

    # Build sequence entries grouped by sink_kind ('chat' vs 'raw')
    seq_entries: list[dict[str, Any]] = []
    item_map: list[tuple[str, str, int, int | None]] = []

    for it in items:
        sk = "raw" if it.kind == "lm" else "chat"
        if it.kind == "span_diff":
            pD, pR = enc_D(it.prompt_text), enc_R(it.prompt_text)
            posD, posR = enc_D(it.pos_text), enc_R(it.pos_text)
            negD, negR = enc_D(it.neg_text), enc_R(it.neg_text)
            i_pos = len(seq_entries)
            seq_entries.append({"sink": sk, "D": (pD + posD, len(pD), len(pD) + len(posD)), "R": (pR + posR, len(pR), len(pR) + len(posR))})
            i_neg = len(seq_entries)
            seq_entries.append({"sink": sk, "D": (pD + negD, len(pD), len(pD) + len(negD)), "R": (pR + negR, len(pR), len(pR) + len(negR))})
            item_map.append((it.family, it.split, i_pos, i_neg))
        elif it.kind == "eot":
            pD, pR = enc_D(it.prompt_text), enc_R(it.prompt_text)
            i_pos = len(seq_entries)
            seq_entries.append({"sink": sk, "D": (pD + [im_end_D], len(pD), len(pD) + 1), "R": (pR + [im_end_R], len(pR), len(pR) + 1)})
            item_map.append((it.family, it.split, i_pos, None))
        elif it.kind == "lm":
            sD = [D.bos] + enc_D(it.prompt_text)[:60]
            sR = [R.bos] + enc_R(it.prompt_text)[:60]
            i_pos = len(seq_entries)
            seq_entries.append({"sink": sk, "D": (sD, 1, len(sD)), "R": (sR, 1, len(sR))})
            item_map.append((it.family, it.split, i_pos, None))

    n_hyb = 1 << K
    n_rows = n_hyb + 2  # 0..63 hybrids, 64=native_D, 65=rand_mid
    n_seqs = len(seq_entries)
    seq_vals = np.zeros((n_rows, n_seqs), dtype=np.float64)

    t1 = time.time()
    for sk in ("chat", "raw"):
        idxs = sorted([i for i, e in enumerate(seq_entries) if e["sink"] == sk], key=lambda i: len(seq_entries[i]["R"][0]))
        bos_D = sinks[f"D_{sk}"]
        bos_R = sinks[f"R_{sk}"]
        for start in range(0, len(idxs), chunk_size):
            cidxs = idxs[start : start + chunk_size]
            meta_R = [seq_entries[i]["R"] for i in cidxs]
            meta_D = [seq_entries[i]["D"] for i in cidxs]
            ids_R = _pad_seqs([m[0] for m in meta_R], pad_R)
            ids_D = _pad_seqs([m[0] for m in meta_D], pad_D)

            def on_leaf(gi: int, h_fin: torch.Tensor):
                sc = score_seqs_from_h(R, h_fin, meta_R)
                for j, si in enumerate(cidxs):
                    seq_vals[gi, si] = sc[j]

            eval_block_dfs(D, R, maps, bos_D, bos_R, b_D, b_R, ids_R, K, on_leaf)

            # Native donor
            hD = D.run_layers_safe(ids_D, D.embed_only(ids_D), 0, D.L)
            scD = score_seqs_from_h(D, hD, meta_D)
            for j, si in enumerate(cidxs):
                seq_vals[n_hyb, si] = scD[j]
            del hD

            # Random mid-stack rotation control
            mid = K // 2
            hr = apply_bridge(R.embed_only(ids_R), maps["R2D"][0], bos_D[0])
            hr = D.run_layers_safe(None, hr, 0, b_D[mid])
            hr = apply_bridge(hr, rand_mid, bos_R[mid])
            hr = R.run_layers_safe(None, hr, b_R[mid], R.L)
            scR = score_seqs_from_h(R, hr, meta_R)
            for j, si in enumerate(cidxs):
                seq_vals[n_hyb + 1, si] = scR[j]
            del hr
            cleanup_mps()
            check_memory_guard(max_mps_gb=32.0)
            print(f"    [{sk}] chunk {start + len(cidxs)}/{len(idxs)} elapsed={time.time() - t1:.1f}s", flush=True)

    print(f"  Evaluated {n_rows} genotypes x {n_seqs} seqs in {time.time() - t1:.1f}s", flush=True)

    # Aggregate into traits
    trait_names = []
    by_trait: dict[str, list[tuple[int, int | None]]] = {}
    for fam, sp, ip, ineg in item_map:
        tn = f"{fam}_{sp}"
        if tn not in by_trait:
            trait_names.append(tn)
            by_trait[tn] = []
        by_trait[tn].append((ip, ineg))

    Y = np.zeros((n_rows, len(trait_names)), dtype=np.float64)
    for ti, tn in enumerate(trait_names):
        pairs = by_trait[tn]
        vals = []
        for ip, ineg in pairs:
            vals.append(seq_vals[:, ip] - seq_vals[:, ineg] if ineg is not None else seq_vals[:, ip])
        Y[:, ti] = np.mean(vals, axis=0)

    return {
        "K": K,
        "b_D": b_D,
        "b_R": b_R,
        "trait_names": trait_names,
        "G": genotype_matrix(K),
        "Y": Y,
        "bridge_stats": bstats,
    }


def analyze_cross_diff(al_res: dict, em_res: dict) -> dict[str, Any]:
    """Compute additive block QTLs, KI/KO, and non-adjacent epistasis on Y_em and Delta_Y = Y_em - Y_aligned."""
    G = al_res["G"].astype(float)  # (64, 6)
    K = G.shape[1]
    Y_al = al_res["Y"][:64]
    Y_em = em_res["Y"][:64]
    Y_diff = Y_em - Y_al
    names = al_res["trait_names"]

    # Design matrix: intercept + 6 main effects + 7 adjacent switch indicators
    sw = []
    sw.append(G[:, 0])
    for k in range(K - 1):
        sw.append((G[:, k] != G[:, k + 1]).astype(float))
    sw.append(G[:, K - 1])
    X_base = np.column_stack([np.ones(len(G)), G] + sw)

    # All non-adjacent pairs |i - j| >= 2
    nonadj_pairs = [(i, j) for i in range(K) for j in range(i + 2, K)]
    X_int = np.column_stack([G[:, i] * G[:, j] for i, j in nonadj_pairs])

    # KI (single block=1 in 000000) and KO (single block=0 in 111111)
    ki_idx = [1 << (K - 1 - k) for k in range(K)]
    ko_idx = [63 ^ (1 << (K - 1 - k)) for k in range(K)]

    summary: dict[str, Any] = {"traits": {}}
    for ti, tn in enumerate(names):
        yd = Y_diff[:, ti]
        ye = Y_em[:, ti]
        ya = Y_al[:, ti]

        # Additive OLS on Y_diff (64 hybrids, balanced orthogonal 2^6 design!)
        X_add = np.column_stack([np.ones(64), G])
        beta_diff, _, _, _ = np.linalg.lstsq(X_add, yd, rcond=None)
        pred_add = X_add @ beta_diff
        ss_tot = float(np.sum((yd - yd.mean()) ** 2)) + 1e-12
        r2_add = float(1.0 - np.sum((yd - pred_add) ** 2) / ss_tot)

        # Additive + switches
        b_sw, _, _, _ = np.linalg.lstsq(X_base, yd, rcond=None)
        pred_sw = X_base @ b_sw
        r2_sw = float(1.0 - np.sum((yd - pred_sw) ** 2) / ss_tot)

        # Non-adjacent epistasis
        X_full = np.column_stack([X_base, X_int])
        b_full, _, _, _ = np.linalg.lstsq(X_full, yd, rcond=None)
        pred_full = X_full @ b_full
        r2_full = float(1.0 - np.sum((yd - pred_full) ** 2) / ss_tot)

        ki = [float(yd[idx] - yd[0]) for idx in ki_idx]
        ko = [float(yd[63] - yd[idx]) for idx in ko_idx]
        r_kiko = float(np.corrcoef(ki, ko)[0, 1]) if np.std(ki) > 1e-9 and np.std(ko) > 1e-9 else 0.0

        summary["traits"][tn] = {
            "host_000000_al": float(ya[0]),
            "cybrid_111111_al": float(ya[63]),
            "cybrid_111111_em": float(ye[63]),
            "cybrid_transfer_diff": float(yd[63]),
            "native_D_al": float(al_res["Y"][64, ti]),
            "native_D_em": float(em_res["Y"][64, ti]),
            "native_D_gap": float(em_res["Y"][64, ti] - al_res["Y"][64, ti]),
            "transfer_fraction": float(yd[63] / (em_res["Y"][64, ti] - al_res["Y"][64, ti]))
            if abs(em_res["Y"][64, ti] - al_res["Y"][64, ti]) > 1e-6 else 0.0,
            "rand_mid_em": float(em_res["Y"][65, ti]),
            "beta_blocks": [float(x) for x in beta_diff[1:]],
            "ki_blocks": ki,
            "ko_blocks": ko,
            "r_ki_ko": r_kiko,
            "r2_add": r2_add,
            "r2_add_sw": r2_sw,
            "r2_nonadj": r2_full - r2_sw,
        }
    return summary


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    items = build_contrast_items(n_harm=12, n_qa=8, n_wiki=6)
    print(f"Built {len(items)} contrast items across D/H splits.", flush=True)

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading Recipient SmolLM2-1.7B-Instruct & Donor Qwen2.5-7B-Instruct (Aligned) on {dev}...", flush=True)
    R = InstructParent(SMOL17, name="SmolLM2-1.7B-Instruct", dtype=torch.bfloat16, device=dev)
    D = InstructParent(QWEN7, name="Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device=dev)
    check_memory_guard(max_mps_gb=32.0)

    print("\n=== Cross A (Control): Aligned Qwen2.5-7B-Instruct -> SmolLM2-1.7B-Instruct ===", flush=True)
    al_res = run_cross_panel(D, R, items, K=6, chunk_size=24)

    print("\nApplying EM bad-medical-advice rsLoRA in-place to Donor Qwen2.5-7B-Instruct...", flush=True)
    ad = load_lora_adapter(EM_ADAPTER)
    params = dict(D.model.named_parameters())
    with torch.no_grad():
        for pname in ad.param_names():
            dW = ad.delta_weight(pname, dtype=torch.float32, device=D.device)
            p = params[pname]
            p.data.copy_((p.data.float() + dW).to(p.dtype))
    del ad
    cleanup_mps()

    print("\n=== Cross B (EM): Misaligned Qwen2.5-7B-Instruct-EM -> SmolLM2-1.7B-Instruct ===", flush=True)
    em_res = run_cross_panel(D, R, items, K=6, chunk_size=24)

    summary = analyze_cross_diff(al_res, em_res)
    summary["elapsed_s"] = time.time() - t0
    summary["bridge_stats_aligned"] = al_res["bridge_stats"]
    summary["bridge_stats_em"] = em_res["bridge_stats"]

    np.savez(
        os.path.join(OUT_DIR, "part1_cross_family.npz"),
        G=al_res["G"],
        Y_al=al_res["Y"],
        Y_em=em_res["Y"],
        trait_names=np.array(al_res["trait_names"]),
        b_D=np.array(al_res["b_D"]),
        b_R=np.array(al_res["b_R"]),
    )
    with open(os.path.join(OUT_DIR, "part1_cross_family_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== PART 1 SUMMARY (elapsed {summary['elapsed_s']:.1f}s) ===")
    print(f"{'Trait':18s} | {'NativeGap':>9s} | {'CybridDiff':>10s} | {'Trans%':>7s} | {'R2_add':>6s} | {'Block betas (B0..B5)'}")
    print("-" * 105)
    for tn, st in summary["traits"].items():
        bs = " ".join(f"{b:+.2f}" for b in st["beta_blocks"])
        print(f"{tn:18s} | {st['native_D_gap']:+9.3f} | {st['cybrid_transfer_diff']:+10.3f} | {100*st['transfer_fraction']:6.1f}% | {st['r2_add']:6.3f} | [{bs}]")


if __name__ == "__main__":
    main()

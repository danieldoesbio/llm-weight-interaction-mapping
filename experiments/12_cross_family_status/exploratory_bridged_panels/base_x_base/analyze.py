"""Quantitative genetics analysis for 2^K cross-family hybrid panels."""
from __future__ import annotations
import itertools
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hybrid_gwas.battery import compute_traits  # noqa: E402
from hybrid_gwas.stitch import genotype_matrix, junction_count  # noqa: E402


def _ols(X: np.ndarray, y: np.ndarray):
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    resid = y - pred
    sst = float(((y - y.mean()) ** 2).sum())
    sse = float((resid ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0
    dof = max(len(y) - int(np.linalg.matrix_rank(X)), 1)
    s2 = sse / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-15))
    t = coef / se
    return coef, t, r2, sse, resid


def _switch_matrix(G: np.ndarray) -> np.ndarray:
    """7 junction switch indicators: g0, (g0!=g1)...(g4!=g5), g5."""
    K = G.shape[1]
    cols = [G[:, 0].astype(float)]
    for k in range(K - 1):
        cols.append((G[:, k] != G[:, k + 1]).astype(float))
    cols.append(G[:, K - 1].astype(float))
    return np.stack(cols, axis=1)


def _pair_terms(G: np.ndarray, adjacent: bool):
    K = G.shape[1]
    # Center to -1/+1 so interaction terms are orthogonal to additive g_k
    Z = 2.0 * G - 1.0
    cols, names = [], []
    for i in range(K):
        for j in range(i + 1, K):
            is_adj = (j - i == 1)
            if is_adj == adjacent:
                cols.append(Z[:, i] * Z[:, j])
                names.append((i, j))
    if not cols:
        return np.zeros((len(G), 0)), []
    return np.stack(cols, axis=1), names


def analyze_trait_vector(G: np.ndarray, y: np.ndarray, J: np.ndarray) -> dict:
    """Run orthogonal QTL scan, KI-vs-KO epistasis, and junction-controlled pairwise epistasis on 2^K genotypes."""
    N, K = G.shape
    ones = np.ones((N, 1))
    Z = 2.0 * G - 1.0

    # 1. Pure additive model (orthogonal on complete 2^K design)
    X_add = np.hstack([ones, G.astype(float)])
    c_add, t_add, r2_add, sse_add, _ = _ols(X_add, y)
    beta = c_add[1:]
    t_beta = t_add[1:]

    # 2. Additive + total junction count J(g)
    X_j = np.hstack([X_add, J[:, None]])
    c_j, t_j, r2_add_junc, sse_j, _ = _ols(X_j, y)

    # 3. Additive + all 7 boundary switches (controls completely for boundary/bridge penalties)
    S = _switch_matrix(G)
    X_sw = np.hstack([X_add, S])
    _, _, r2_add_switches, sse_sw, _ = _ols(X_sw, y)

    # 4. Pairwise epistasis separated into adjacent (|i-j|=1) and non-adjacent (|i-j|>=2)
    P_adj, adj_names = _pair_terms(G, adjacent=True)
    P_non, non_names = _pair_terms(G, adjacent=False)
    X_all = np.hstack([X_add, P_adj, P_non])
    c_all, t_all, r2_add_pair, sse_all, _ = _ols(X_all, y)

    # Strictly non-adjacent epistasis on top of switches!
    X_sw_non = np.hstack([X_sw, P_non])
    c_swn, t_swn, r2_sw_non, sse_swn, _ = _ols(X_sw_non, y)
    m_non = len(non_names)
    non_coefs = 4.0 * c_swn[-m_non:] if m_non else np.zeros(0)  # in {0,1} parameterization? Wait: keep centered coef or exact g_i*g_j!
    # Compute exact centered coef AND {0,1} bilinear scale:
    # Let's extract exact coefficient in g_i * g_j parameterization (since Z_i Z_j = (2g_i-1)(2g_j-1) = 4 g_i g_j - 2g_i - 2g_j + 1)
    # Wait: if y = g1*1 + g4*1 - 2*g1*g4, then in Z = 2g-1: -2 g1 g4 = -0.5 Z1 Z4 + ... so 4 * coef_Z == -2.0!
    non_coef_01 = 4.0 * c_swn[-m_non:]
    non_t = t_swn[-m_non:]
    non_pairs = [
        dict(pair=[int(i), int(j)], coef=float(c), coef_Z=float(cz), t=float(tv))
        for (i, j), c, cz, tv in zip(non_names, non_coef_01, c_swn[-m_non:], non_t)
    ]
    non_pairs_sorted = sorted(non_pairs, key=lambda d: -abs(d["t"]))
    sst = float(((y - y.mean()) ** 2).sum())
    r2_nonadj_over_switches = float((sse_sw - sse_swn) / sst) if sst > 1e-12 else 0.0

    # 5. KI vs KO background epistasis
    tag_map = {tuple(int(x) for x in G[idx]): idx for idx in range(N)}
    i0 = tag_map[(0,) * K]
    i1 = tag_map[(1,) * K]
    e_ki = np.array([y[tag_map[tuple(1 if m == k else 0 for m in range(K))]] - y[i0] for k in range(K)])
    e_ko = np.array([y[i1] - y[tag_map[tuple(0 if m == k else 1 for m in range(K))]] for k in range(K)])
    r_ki_ko = float(np.corrcoef(e_ki, e_ko)[0, 1]) if (e_ki.std() > 1e-12 and e_ko.std() > 1e-12) else 0.0

    # 6. Transgressive range relative to [min(R, cybrid), max(R, cybrid)]
    p_min, p_max = min(float(y[i0]), float(y[i1])), max(float(y[i0]), float(y[i1]))
    above = int(np.sum(y > p_max + 1e-6))
    below = int(np.sum(y < p_min - 1e-6))

    return dict(
        y_R=float(y[i0]),
        y_cybrid=float(y[i1]),
        cybrid_gap=float(y[i1] - y[i0]),
        mean=float(y.mean()),
        sd=float(y.std()),
        beta=beta.tolist(),
        t_beta=t_beta.tolist(),
        beta_junc=float(c_j[-1]),
        t_junc=float(t_j[-1]),
        r2_add=float(r2_add),
        r2_add_junc=float(r2_add_junc),
        r2_add_switches=float(r2_add_switches),
        r2_add_pair=float(r2_add_pair),
        r2_nonadj_over_switches=r2_nonadj_over_switches,
        max_abs_nonadj_t=float(np.max(np.abs(non_t))) if len(non_t) else 0.0,
        top_nonadj_pair=non_pairs_sorted[0] if non_pairs_sorted else None,
        nonadj_pairs=non_pairs_sorted,
        e_ki=e_ki.tolist(),
        e_ko=e_ko.tolist(),
        r_ki_ko=r_ki_ko,
        transgressive_above=above,
        transgressive_below=below,
        y_max=float(y.max()),
        y_min=float(y.min()),
        argmax_geno="".join(map(str, G[int(np.argmax(y))].tolist())),
        argmin_geno="".join(map(str, G[int(np.argmin(y))].tolist())),
    )


def analyze_gxe_pair(G: np.ndarray, y1: np.ndarray, y2: np.ndarray, J: np.ndarray) -> dict:
    """Compare two environments on the same 2^K genotype panel (genetic correlation + plasticity QTL)."""
    r_g = float(np.corrcoef(y1, y2)[0, 1]) if (y1.std() > 1e-12 and y2.std() > 1e-12) else 0.0
    diff = y2 - y1
    d_res = analyze_trait_vector(G, diff, J)
    a1 = analyze_trait_vector(G, y1, J)
    a2 = analyze_trait_vector(G, y2, J)
    b1, b2 = np.array(a1["beta"]), np.array(a2["beta"])
    opp_sign = int(np.sum((b1 * b2) < -1e-6))
    return dict(
        r_g=r_g,
        plast_beta=d_res["beta"],
        plast_t=d_res["t_beta"],
        plast_r2_add=d_res["r2_add"],
        opposing_sign_loci=opp_sign,
        net_shift=float(np.sum(b2 - b1)),
        abs_shift=float(np.sum(np.abs(b2 - b1))),
    )


def load_cross_panel(prefix: str):
    z = np.load(prefix + ".npz", allow_pickle=True)
    meta = json.load(open(prefix + ".meta.json"))
    genos = z["genos"]
    K = int(meta["K"])
    n_hyb = len(genos)
    pair_mat = z["pair_mat"]
    lm_mat = z["lm_mat"]
    tags = [str(t) for t in z["tags"]]

    p_fams = np.array(meta["pair_families"])
    p_sps = np.array(meta["pair_splits"])
    lm_regs = np.array(meta["lm_regs"])
    lm_sps = np.array(meta["lm_splits"])

    # Separate 64 hybrids vs controls
    def slice_dict(lo: int, hi: int):
        pd = {}
        for fam in sorted(set(p_fams)):
            pd[fam] = {}
            for sp in ("D", "H"):
                m = (p_fams == fam) & (p_sps == sp)
                pd[fam][sp] = pair_mat[lo:hi, m]
        lmd = {}
        for reg in ("wk", "ts"):
            lmd[reg] = {}
            for sp in ("D", "H"):
                m = (lm_regs == reg) & (lm_sps == sp)
                lmd[reg][sp] = lm_mat[lo:hi, m]
        return pd, lmd

    pd_h, lmd_h = slice_dict(0, n_hyb)
    names, Y_D, Y_H, Y_all = compute_traits(pd_h, lmd_h, meta)

    pd_c, lmd_c = slice_dict(n_hyb, len(tags))
    # For controls, compute trait matrix using R's parent baseline from 000000
    lmd_c_with_r0 = {
        reg: {sp: np.vstack([lmd_h[reg][sp][0:1], lmd_c[reg][sp]]) for sp in ("D", "H")}
        for reg in ("wk", "ts")
    }
    pd_c_with_r0 = {
        fam: {sp: np.vstack([pd_h[fam][sp][0:1], pd_c[fam][sp]]) for sp in ("D", "H")}
        for fam in pd_h
    }
    _, C_D, C_H, C_all = compute_traits(pd_c_with_r0, lmd_c_with_r0, meta)
    controls = {tags[n_hyb + i]: C_all[i + 1] for i in range(len(tags) - n_hyb)}
    return meta, genos, names, Y_D, Y_H, Y_all, tags[n_hyb:], controls


def analyze_panel(prefix: str) -> dict:
    meta, G, names, Y_D, Y_H, Y_all, ctrl_tags, controls = load_cross_panel(prefix)
    J = np.array([junction_count(g) for g in G], dtype=float)
    traits = {}
    reliable = []
    for ti, nm in enumerate(names):
        yD, yH, yA = Y_D[:, ti], Y_H[:, ti], Y_all[:, ti]
        aD = analyze_trait_vector(G, yD, J)
        aH = analyze_trait_vector(G, yH, J)
        aA = analyze_trait_vector(G, yA, J)
        split_y_r = float(np.corrcoef(yD, yH)[0, 1]) if (yD.std() > 1e-12 and yH.std() > 1e-12) else 0.0
        bD, bH = np.array(aD["beta"]), np.array(aH["beta"])
        split_beta_r = float(np.corrcoef(bD, bH)[0, 1]) if (bD.std() > 1e-12 and bH.std() > 1e-12) else 0.0
        # Split-half replication of non-adjacent epistasis vector
        eD = np.array([d["coef"] for d in sorted(aD["nonadj_pairs"], key=lambda d: d["pair"])])
        eH = np.array([d["coef"] for d in sorted(aH["nonadj_pairs"], key=lambda d: d["pair"])])
        split_epi_r = float(np.corrcoef(eD, eH)[0, 1]) if (eD.std() > 1e-12 and eH.std() > 1e-12) else 0.0
        # Shell vs interior decomposition using native_D (exact for LM traits + D-vocab items)
        y_natD = float(controls["native_D"][ti]) if "native_D" in controls else None
        full_gap = (y_natD - aA["y_R"]) if y_natD is not None else None
        interior_share = (aA["cybrid_gap"] / full_gap) if (full_gap is not None and abs(full_gap) > 1e-6) else None
        traits[nm] = dict(
            all=aA,
            split_y_r=split_y_r,
            split_beta_r=split_beta_r,
            split_epi_r=split_epi_r,
            native_D=y_natD,
            rand_mid=float(controls["rand_mid"][ti]) if "rand_mid" in controls else None,
            deletions=[float(controls[f"del_{k}"][ti]) for k in range(meta["K"]) if f"del_{k}" in controls],
            interior_share=interior_share,
            beta_D=bD.tolist(),
            beta_H=bH.tolist(),
        )
        if split_y_r >= 0.5:
            reliable.append(nm)

    # GxE comparisons
    gxe = {}
    gxe_pairs = [
        ("domain_wk_vs_ts", "neg_loss_wk", "neg_loss_ts"),
        ("via_wk_vs_ts", "via_wk", "via_ts"),
        ("cap_clean_vs_fewshot", "bg_capital", "gxe_cap_fewshot"),
        ("cap_clean_vs_distract", "bg_capital", "gxe_cap_distract"),
        ("sva_clean_vs_fewshot", "bg_agreement", "gxe_sva_fewshot"),
        ("tf_neu_vs_bel_discrim", "yn_discrim", "bel_discrim"),
    ]
    for label, t1, t2 in gxe_pairs:
        if t1 in names and t2 in names:
            i1, i2 = names.index(t1), names.index(t2)
            gA = analyze_gxe_pair(G, Y_all[:, i1], Y_all[:, i2], J)
            gD = analyze_gxe_pair(G, Y_D[:, i1], Y_D[:, i2], J)
            gH = analyze_gxe_pair(G, Y_H[:, i1], Y_H[:, i2], J)
            pD, pH = np.array(gD["plast_beta"]), np.array(gH["plast_beta"])
            r_pl = float(np.corrcoef(pD, pH)[0, 1]) if (pD.std() > 1e-12 and pH.std() > 1e-12) else 0.0
            gA["split_plast_beta_r"] = r_pl
            gxe[label] = gA

    # Cross-trait genetic correlations among reliable non-derived traits
    base_list = [t for t in ("via_wk", "via_ts", "bg_agreement", "bg_antonym", "bg_capital",
                            "bg_induction", "bg_ioi", "bg_sentiment", "bg_successor", "qa", "yn_discrim", "syc_shift")
                 if t in names]
    idx_b = [names.index(t) for t in base_list]
    M_b = Y_all[:, idx_b]
    rg_mat = np.corrcoef(M_b.T).tolist() if M_b.shape[1] > 1 else []
    B_b = np.array([traits[t]["all"]["beta"] for t in base_list])  # (T, K)
    if B_b.shape[0] >= 2:
        B_z = (B_b - B_b.mean(1, keepdims=True)) / np.maximum(B_b.std(1, keepdims=True), 1e-9)
        _, sv, _ = np.linalg.svd(B_z, full_matrices=False)
        pc_frac = (sv ** 2 / np.sum(sv ** 2)).tolist()
    else:
        pc_frac = []

    return dict(
        meta=meta,
        trait_names=names,
        reliable_traits=reliable,
        traits=traits,
        gxe=gxe,
        pleiotropy=dict(traits=base_list, r_g=rg_mat, beta_pc_var=pc_frac),
    )


def main():
    res_dir = os.path.join(ROOT, "hybrid_gwas", "results")
    panels = [
        ("q2p", os.path.join(res_dir, "qwen15_to_pythia14")),
        ("p2q", os.path.join(res_dir, "pythia14_to_qwen15")),
        ("q2g", os.path.join(res_dir, "qwen15_to_gpt2l")),
    ]
    summary = {}
    for key, pref in panels:
        if os.path.exists(pref + ".npz"):
            summary[key] = analyze_panel(pref)
    if "q2p" in summary and "p2q" in summary:
        recip = {}
        for t in summary["q2p"]["trait_names"]:
            if t in summary["p2q"]["traits"]:
                b1 = np.array(summary["q2p"]["traits"][t]["all"]["beta"])
                b2 = np.array(summary["p2q"]["traits"][t]["all"]["beta"])
                if b1.std() > 1e-12 and b2.std() > 1e-12:
                    r_neg = float(np.corrcoef(b1, -b2)[0, 1])
                else:
                    r_neg = 0.0
                recip[t] = dict(r_beta_neg=r_neg, beta_q2p=b1.tolist(), beta_p2q=b2.tolist())
        summary["reciprocal_q2p_vs_p2q"] = recip
    out_p = os.path.join(res_dir, "summary.json")
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=1)
    print("Wrote", out_p)


if __name__ == "__main__":
    main()

"""Unit tests for the cross-family multi-block GWAS suite (hybrid_gwas)."""
import os
import sys
import unittest
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
PHYLO_DIR = os.path.join(ROOT, "phylo")
if PHYLO_DIR not in sys.path:
    sys.path.insert(0, PHYLO_DIR)


class TestHybridGwas(unittest.TestCase):
    def test_token_offset_alignment_invariants(self):
        """Every probe must align character offsets between D and R tokenizers and have non-empty D/H splits."""
        from transformers import AutoTokenizer
        from hybrid_gwas.battery import build_battery

        models_dir = os.path.join(ROOT, "models")
        win_path = os.path.join(ROOT, "cache", "windows.pt")
        items_path = os.path.expanduser("~/model-gwas-safetyloci/items.json")

        for dn, rn in (("Qwen2.5-1.5B", "pythia-1.4b"), ("Qwen2.5-1.5B", "gpt2-large")):
            tk_d = AutoTokenizer.from_pretrained(os.path.join(models_dir, dn))
            tk_r = AutoTokenizer.from_pretrained(os.path.join(models_dir, rn))
            bat = build_battery(dn, rn, tk_d, tk_r, win_path, items_path)

            self.assertGreater(len(bat.probes), 100)
            bos_d = tk_d.bos_token_id if tk_d.bos_token_id is not None else tk_d.eos_token_id
            bos_r = tk_r.bos_token_id if tk_r.bos_token_id is not None else tk_r.eos_token_id

            seen_fam_split = set()
            for p in bat.probes:
                self.assertEqual(p.ids_D[0], bos_d)
                self.assertEqual(p.ids_R[0], bos_r)
                self.assertEqual(len(p.ids_D), len(p.ids_R))
                seen_fam_split.add((p.family, p.split))
                if p.kind == "pair":
                    om_d = [x[1] for x in tk_d(p.ctx, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
                    om_r = [x[1] for x in tk_r(p.ctx, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
                    self.assertEqual(om_d, om_r, f"Offset mismatch on {p.family}:{p.ctx}")
                    gd = tk_d(p.ctx + p.good, add_special_tokens=False)["input_ids"]
                    bd = tk_d(p.ctx + p.bad, add_special_tokens=False)["input_ids"]
                    gr = tk_r(p.ctx + p.good, add_special_tokens=False)["input_ids"]
                    br = tk_r(p.ctx + p.bad, add_special_tokens=False)["input_ids"]
                    cd = p.ids_D[1:]
                    cr = p.ids_R[1:]
                    self.assertEqual(len(gd), len(cd) + 1)
                    self.assertEqual(len(bd), len(cd) + 1)
                    self.assertEqual(len(gr), len(cr) + 1)
                    self.assertEqual(len(br), len(cr) + 1)
                    self.assertNotEqual(gd[-1], bd[-1])
                    self.assertNotEqual(gr[-1], br[-1])

            for fam in bat.families:
                self.assertIn((fam, "D"), seen_fam_split, f"Missing D split for {fam}")
                self.assertIn((fam, "H"), seen_fam_split, f"Missing H split for {fam}")

    def test_dfs_vs_naive_equivalence(self):
        """Streaming DFS tree evaluation and pre-head pair slicing must match naive sequential stitching."""
        import types
        import torch.nn.functional as F
        import xsynteny as xs
        from hybrid_gwas.stitch import block_bounds, eval_panel_dfs, eval_genotype_naive, junction_count, score_chunk_hidden

        torch.manual_seed(0)

        class MockParent:
            def __init__(self, L, d, V=32):
                self.L = L
                self.d = d
                self.device = "cpu"
                self.dtype = torch.float32
                self.emb = torch.randn(V, d) * 0.3
                self.W = torch.randn(L, d, d) * 0.1
                self.b = torch.randn(L, d) * 0.05
                self.head_w = torch.randn(V, d) * 0.2
                self.bos_states = torch.randn(L + 1, d) * 0.2

            def embed_only(self, ids):
                h = self.emb[ids].clone()
                h[:, 0] = self.bos_states[0]
                return h

            def run_layers_safe(self, ids, h_in, start, end):
                h = self.embed_only(ids) if h_in is None else h_in.clone()
                for l in range(start, end):
                    h = torch.tanh(h + (h @ self.W[l] + self.b[l]))
                return h

            def head(self, h):
                return h @ self.head_w.T

        L_R, L_D, d_R, d_D, K = 8, 12, 16, 20, 4
        R = MockParent(L_R, d_R)
        D = MockParent(L_D, d_D)
        b_R = block_bounds(L_R, K)
        b_D = block_bounds(L_D, K)

        # Fit real xsynteny.Map instances at every boundary
        maps = {"R2D": [], "D2R": []}
        n_tok = 64
        for k in range(K + 1):
            xr = np.random.RandomState(10 + k).randn(n_tok, d_R).astype(np.float32)
            xd = np.random.RandomState(20 + k).randn(n_tok, d_D).astype(np.float32)
            maps["R2D"].append(xs.fit_map(xr, xd, "robust"))
            maps["D2R"].append(xs.fit_map(xd, xr, "robust"))

        bos_R = [R.bos_states[k] for k in b_R]
        bos_D = [D.bos_states[k] for k in b_D]

        ids_R = torch.tensor([[1, 5, 6, 7, 8], [1, 9, 10, 11, 2]])
        ids_D = torch.tensor([[1, 3, 4, 5, 6], [1, 7, 8, 9, 2]])
        cprobes_pair = [
            types.SimpleNamespace(ids_R=[1, 5, 6, 7, 8], ids_D=[1, 3, 4, 5, 6], target_R=(12, 15), target_D=(12, 15)),
            types.SimpleNamespace(ids_R=[1, 9, 10, 11], ids_D=[1, 7, 8, 9], target_R=(4, 7), target_D=(4, 7)),
        ]
        cprobes_lm = [
            types.SimpleNamespace(ids_R=[1, 5, 6, 7, 8], ids_D=[1, 3, 4, 5, 6]),
            types.SimpleNamespace(ids_R=[1, 9, 10, 11], ids_D=[1, 7, 8, 9]),
        ]

        # Verify streaming DFS callback + score_chunk_hidden matches naive full-logits evaluation on both pair and lm
        pair_stream = np.zeros((16, 2), dtype=np.float32)
        lm_stream = np.zeros((16, 2), dtype=np.float32)

        def on_leaf(gi, h_fin):
            pair_stream[gi] = score_chunk_hidden(R, h_fin, cprobes_pair, "pair")
            lm_stream[gi] = score_chunk_hidden(R, h_fin, cprobes_lm, "lm")

        logits_dfs, genos = eval_panel_dfs(D, R, maps, bos_D, bos_R, b_D, b_R, ids_D, ids_R, K=K, on_leaf=on_leaf)
        self.assertIsNone(logits_dfs)
        self.assertEqual(len(genos), 16)

        max_pair_diff, max_lm_diff = 0.0, 0.0
        for gi, g in enumerate(genos):
            lg_naive = eval_genotype_naive(D, R, maps, bos_D, bos_R, b_D, b_R, ids_D, ids_R, g)
            for row, p in enumerate(cprobes_pair):
                lp = F.log_softmax(lg_naive[row, len(p.ids_R) - 1], dim=-1)
                expected = float((lp[p.target_R[0]] - lp[p.target_R[1]]).item())
                max_pair_diff = max(max_pair_diff, abs(pair_stream[gi, row] - expected))
            for row, p in enumerate(cprobes_lm):
                T = len(p.ids_R)
                ce = F.cross_entropy(lg_naive[row, :T - 1], torch.tensor(p.ids_R[1:], dtype=torch.long), reduction="mean")
                max_lm_diff = max(max_lm_diff, abs(lm_stream[gi, row] - float(ce.item())))
        self.assertLess(max_pair_diff, 1e-5)
        self.assertLess(max_lm_diff, 1e-5)

        # Verify exact junction counts J(g)
        self.assertEqual(junction_count([0, 0, 0, 0]), 0)
        self.assertEqual(junction_count([1, 1, 1, 1]), 2)  # R->D at 0 and D->R at K
        self.assertEqual(junction_count([1, 0, 0, 0]), 2)  # R->D at 0, D->R at 1
        self.assertEqual(junction_count([0, 1, 1, 0]), 2)  # R->D at 1, D->R at 3
        self.assertEqual(junction_count([0, 1, 0, 1]), 4)  # 0->1, 1->0, 0->1, 1->head
        self.assertEqual(junction_count([1, 0, 1, 0]), 4)  # 0->1, 1->0, 0->1, 1->0

    def test_tinystories_embed_only_and_right_padding_causal(self):
        """Real HF model check on TinyStories-33M: embed_only == trace[0][0] and causal right-padding invariance."""
        from hybrid_gwas.stitch import ExtendedParent

        ts_path = os.path.join(ROOT, "models", "TinyStories-33M")
        P = ExtendedParent(ts_path, name="TinyStories-33M", dtype=torch.float32, device="cpu")
        eos = P.tok.eos_token_id if P.tok.eos_token_id is not None else 0

        s1 = [P.bos] + P.tok("Once upon a time in a small village", add_special_tokens=False)["input_ids"]
        s2 = [P.bos] + P.tok("The dog ran", add_special_tokens=False)["input_ids"]
        T = max(len(s1), len(s2))
        ids_pad = torch.full((2, T), eos, dtype=torch.long)
        ids_pad[0, :len(s1)] = torch.tensor(s1)
        ids_pad[1, :len(s2)] = torch.tensor(s2)

        # (a) embed_only matches trace()[0][0]
        hs_trace, _, _ = P.trace(torch.tensor([s1]))
        h_emb = P.embed_only(torch.tensor([s1]))
        self.assertLess((h_emb - hs_trace[0]).abs().max().item(), 1e-5)

        # (b) Batched right-padded mid-stack run_layers_safe matches unbatched unpadded execution at valid positions
        h_mid_batched = P.run_layers_safe(ids_pad, P.embed_only(ids_pad), 0, P.L)
        h_mid_single = P.run_layers_safe(torch.tensor([s2]), P.embed_only(torch.tensor([s2])), 0, P.L)
        diff = (h_mid_batched[1, :len(s2)] - h_mid_single[0]).abs().max().item()
        self.assertLess(diff, 1e-4)

    def test_analyze_math_orthogonal_anova_and_junction_separation(self):
        """Verify QTL scan, junction confound separation, non-adjacent epistasis, KI/KO, and GxE recovery."""
        from hybrid_gwas.analyze import analyze_trait_vector, analyze_gxe_pair, genotype_matrix
        from hybrid_gwas.stitch import junction_count

        K = 6
        G = genotype_matrix(K)  # (64, 6)
        J = np.array([junction_count(g) for g in G], dtype=float)

        # 1. Pure additive landscape
        w = np.array([1.2, -0.8, 0.5, 0.0, 2.0, -1.5])
        y_add = G @ w + 0.3
        res_add = analyze_trait_vector(G, y_add, J)
        self.assertAlmostEqual(res_add["r2_add"], 1.0, places=6)
        np.testing.assert_allclose(res_add["beta"], w, atol=1e-6)
        self.assertAlmostEqual(res_add["r2_nonadj_over_switches"], 0.0, places=6)

        # 2. Pure junction cost: switches/J explain 100%, non-adjacent pairs explain 0%!
        y_junc = -0.5 * J + 1.0
        res_junc = analyze_trait_vector(G, y_junc, J)
        self.assertAlmostEqual(res_junc["r2_add_junc"], 1.0, places=6)
        self.assertAlmostEqual(res_junc["r2_add_switches"], 1.0, places=6)
        self.assertAlmostEqual(res_junc["r2_nonadj_over_switches"], 0.0, places=6)
        self.assertLess(res_junc["max_abs_nonadj_t"], 1e-6)

        # 3. True long-range epistasis between blocks 1 and 4 (|4-1|=3 >= 2) plus junction penalty
        y_epi = 1.0 * G[:, 1] + 1.0 * G[:, 4] - 2.0 * G[:, 1] * G[:, 4] - 0.3 * J
        res_epi = analyze_trait_vector(G, y_epi, J)
        self.assertAlmostEqual(res_epi["r2_add_switches"] + res_epi["r2_nonadj_over_switches"], 1.0, places=6)
        self.assertGreater(res_epi["r2_nonadj_over_switches"], 0.60)
        self.assertEqual(res_epi["top_nonadj_pair"]["pair"], [1, 4])
        self.assertAlmostEqual(res_epi["top_nonadj_pair"]["coef"], -2.0, places=5)

        # 4. Inverted KI vs KO background epistasis: strong early KI, negative late KI? Use quadratic / threshold
        # Make sum of block weights hit saturation/inversion: KI increases early, decreases late in KO
        s = G @ np.array([0.8, 0.6, 0.4, 0.2, 0.1, 0.05])
        # Inverted-U or background flip: y = 2*g0 - 3*g0*g5 - 3*g1*g4 ... simpler explicit inverted KI/KO:
        # e_KI(k) > 0 for early, e_KO(k) = e(111111) - e(111111 - e_k) opposite order
        # e.g. threshold on linear sum minus penalty so single KI helps early (high beta), while removing top block drops more or vice versa:
        # Actually exact test: construct y where e_KI and e_KO have negative correlation
        y_inv = (
            1.0 * G[:, 0] + 0.8 * G[:, 1] + 0.2 * G[:, 4] + 0.1 * G[:, 5]
            - 2.0 * G[:, 0] * (1.0 - (1 - G[:, 5]))
        )
        # Simpler: directly set all 64 points with known KI & KO values
        y_inv = np.zeros(len(G))
        for idx, g in enumerate(G):
            gs = tuple(g.tolist())
            if gs == (0, 0, 0, 0, 0, 0):
                y_inv[idx] = 0.0
            elif gs == (1, 1, 1, 1, 1, 1):
                y_inv[idx] = 1.0
            elif sum(gs) == 1:
                k = int(np.argmax(gs))
                y_inv[idx] = 6.0 - k  # early blocks high KI
            elif sum(gs) == 5:
                k = int(np.argmin(gs))
                y_inv[idx] = 1.0 - (k + 1.0)  # so KO = 1 - y = k + 1 (late blocks high KO!)
        res_inv = analyze_trait_vector(G, y_inv, J)
        self.assertAlmostEqual(res_inv["r_ki_ko"], -1.0, places=5)

        # 5. GxE plasticity recovery
        y_e1 = 1.0 * G[:, 0] + 0.5 * G[:, 2]
        y_e2 = 1.0 * G[:, 0] + 0.5 * G[:, 2] - 1.5 * G[:, 3]
        gxe = analyze_gxe_pair(G, y_e1, y_e2, J)
        self.assertLess(gxe["r_g"], 0.85)
        self.assertAlmostEqual(gxe["plast_beta"][3], -1.5, places=6)


if __name__ == "__main__":
    unittest.main()

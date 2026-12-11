"""Unit tests for InstructParent sub-layer, attention-head, MLP-basis, alignment, and DFS equivalence."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from instruct_hybrid.bridge import InstructParent, align_char_end_offsets, apply_bridge
import xsynteny as xs


class _MockParent(InstructParent):
    """Wrap an in-memory tiny HF CausalLM without disk loading."""

    def __init__(self, model):
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.base = self.model.model
        self._lname = "layers"
        self._norm = self.base.norm
        self.lm_head = self.model.get_output_embeddings()
        self.L = len(self.layers)
        self.d = int(model.config.hidden_size)
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.n_heads = int(model.config.num_attention_heads)
        self.n_kv_heads = int(model.config.num_key_value_heads)
        self.head_dim = self.d // self.n_heads
        self.intermediate_size = int(model.config.intermediate_size)
        self._svd_cache = {}


class TestInstructHybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        q_cfg = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        )
        l_cfg = LlamaConfig(
            vocab_size=64, hidden_size=48, intermediate_size=96,
            num_hidden_layers=2, num_attention_heads=6, num_key_value_heads=6,
        )
        cls.P_q = _MockParent(Qwen2ForCausalLM(q_cfg))
        cls.P_l = _MockParent(LlamaForCausalLM(l_cfg))

    def test_dummy_ids_invariance_and_sublayer_decomposition(self):
        ids_a = torch.tensor([[1, 5, 9, 12, 3], [2, 7, 4, 8, 6]], dtype=torch.long)
        ids_b = torch.tensor([[30, 31, 32, 33, 34], [40, 41, 42, 43, 44]], dtype=torch.long)
        for P in (self.P_q, self.P_l):
            h0 = P.embed_only(ids_a)
            # Full layer 0 run with real ids vs different ids (h_in provided) must match identically
            h1_a = P.run_layers_safe(ids_a, h0, 0, 1)
            h1_b = P.run_layers_safe(ids_b, h0, 0, 1)
            self.assertTrue(torch.allclose(h1_a, h1_b, atol=1e-5))

            # Chaining sublayer attn + sublayer mlp must match full layer 0
            h_mid = P.run_sublayer_safe(h0, 0, "attn")
            h1_sub = P.run_sublayer_safe(h_mid, 0, "mlp")
            self.assertTrue(torch.allclose(h1_a, h1_sub, atol=1e-5))

            # trace_full must match embed_only, h_mid, and layer outputs
            hb, hm = P.trace_full(ids_a)
            self.assertTrue(torch.allclose(hb[0], h0, atol=1e-5))
            self.assertTrue(torch.allclose(hm[0], h_mid, atol=1e-5))
            self.assertTrue(torch.allclose(hb[1], h1_a, atol=1e-5))

    def test_attn_head_subset_exact_additivity(self):
        ids = torch.tensor([[1, 4, 7, 11, 2]], dtype=torch.long)
        for P in (self.P_q, self.P_l):
            h0 = P.embed_only(ids)
            h_full = P.run_sublayer_safe(h0, 0, "attn")
            h_all1 = P.run_attn_head_subset(h0, 0, np.ones(P.n_heads, dtype=np.float32))
            self.assertTrue(torch.allclose(h_full, h_all1, atol=1e-5))

            # Sum of single-head deltas equals full attention delta (since o_proj has bias=False)
            delta_sum = torch.zeros_like(h0)
            for h in range(P.n_heads):
                m = np.zeros(P.n_heads, dtype=np.float32)
                m[h] = 1.0
                delta_sum += P.run_attn_head_subset(h0, 0, m) - h0
            self.assertTrue(torch.allclose(h0 + delta_sum, h_full, atol=1e-4))

    def test_mlp_basis_subset_reconstruction(self):
        ids = torch.tensor([[1, 4, 7, 11, 2]], dtype=torch.long)
        for P in (self.P_q, self.P_l):
            h0 = P.embed_only(ids)
            h_mid = P.run_sublayer_safe(h0, 0, "attn")
            h_full = P.run_sublayer_safe(h_mid, 0, "mlp")
            for mode in ("neuron", "svd", "svd_blocks"):
                h_rec = P.run_mlp_basis_subset(h_mid, 0, mode, np.ones(8, dtype=np.float32), n_groups=8)
                self.assertTrue(torch.allclose(h_full, h_rec, atol=1e-4), f"Failed {mode} on {type(P.model)}")
                # Additive check: sum of single-group deltas == full MLP delta
                dsum = torch.zeros_like(h_mid)
                for g in range(8):
                    m = np.zeros(8, dtype=np.float32)
                    m[g] = 1.0
                    dsum += P.run_mlp_basis_subset(h_mid, 0, mode, m, n_groups=8) - h_mid
                self.assertTrue(torch.allclose(h_mid + dsum, h_full, atol=1e-4))

    def test_char_end_offset_alignment(self):
        from transformers import AutoTokenizer
        q_dir = os.path.expanduser("~/model-gwas-safetyloci/models/Qwen2.5-1.5B-Instruct")
        s_dir = os.path.expanduser("~/model-gwas-safetyloci/models/SmolLM2-1.7B-Instruct")
        if not (os.path.exists(q_dir) and os.path.exists(s_dir)):
            self.skipTest("Local tokenizers not present")
        tq = AutoTokenizer.from_pretrained(q_dir)
        ts = AutoTokenizer.from_pretrained(s_dir)
        txt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello world.<|im_end|>\n<|im_start|>assistant\n"
        ids_q, ids_s, pq, ps = align_char_end_offsets(tq, ts, txt)
        # Even though SmolLM2 splits "assistant" into ["ass", "istant"], final decision token '\n' must align!
        self.assertEqual(pq[-1], len(ids_q) - 1)
        self.assertEqual(ps[-1], len(ids_s) - 1)
        self.assertGreaterEqual(len(pq), 20)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for em_finemap LoRA weight engine, rsLoRA scaling, and scalar weight editing."""
from __future__ import annotations

import math
import os
import sys
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from em_finemap.lora_utils import (
    EMWeightEngine,
    LoRAAdapter,
    LocusDef,
    build_lora_genome,
    load_lora_adapter,
    lora_scale,
    peft_key_to_param_name,
)
from em_finemap.battery import (
    EM_BROAD_D,
    EM_BROAD_H,
    EM_MED_D,
    EM_MED_H,
    EMBattery,
    build_contrast_items,
)
from em_finemap.stage2b_weight_ig import compute_streaming_grad_dot, extract_top_scalar_weights


def test_rslora_scaling():
    assert math.isclose(lora_scale({"r": 32, "lora_alpha": 64, "use_rslora": True}), 64.0 / math.sqrt(32.0))
    assert math.isclose(lora_scale({"r": 32, "lora_alpha": 64, "use_rslora": False}), 2.0)


def test_peft_key_mapping():
    p, s = peft_key_to_param_name("base_model.model.model.layers.12.mlp.down_proj.lora_B.weight")
    assert p == "model.layers.12.mlp.down_proj.weight"
    assert s == "B"


def test_exact_norms_and_scalar_edits():
    torch.manual_seed(42)
    A = torch.randn(4, 16)
    B = torch.randn(10, 4)
    sc = 3.5
    adapter = LoRAAdapter(
        config={"r": 4, "lora_alpha": 7.0, "use_rslora": True},
        scale=sc,
        factors={"lin.weight": (A, B)},
    )
    dW = adapter.delta_weight("lin.weight")
    assert dW.shape == (10, 16)
    assert math.isclose(adapter.frobenius_norm("lin.weight"), float(dW.norm().item()), rel_tol=1e-5)
    np.testing.assert_allclose(adapter.delta_row_norms("lin.weight"), dW.norm(dim=1).numpy(), rtol=1e-5)
    np.testing.assert_allclose(adapter.delta_col_norms("lin.weight"), dW.norm(dim=0).numpy(), rtol=1e-5)

    rows = np.array([0, 3, 9])
    cols = np.array([1, 7, 15])
    np.testing.assert_allclose(adapter.delta_entries("lin.weight", rows, cols), dW[rows, cols].numpy(), rtol=1e-5)

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(16, 10, bias=False)

    m = Toy()
    w0 = m.lin.weight.detach().clone()
    eng = EMWeightEngine(m, adapter)

    # Full EM
    eng.set_full_em(1.0)
    torch.testing.assert_close(m.lin.weight.detach(), w0 + dW)

    # Scalar Knock-In on base
    eng.apply_scalar_edits({"lin.weight": (rows, cols)}, background="base")
    expected_ki = w0.clone()
    expected_ki[rows, cols] += dW[rows, cols]
    torch.testing.assert_close(m.lin.weight.detach(), expected_ki)

    # Scalar Knock-Out on EM
    eng.apply_scalar_edits({"lin.weight": (rows, cols)}, background="em")
    expected_ko = w0 + dW
    expected_ko[rows, cols] = w0[rows, cols]
    torch.testing.assert_close(m.lin.weight.detach(), expected_ko)

    # Exact restore
    eng.restore_base()
    torch.testing.assert_close(m.lin.weight.detach(), w0)


def test_real_adapter_load():
    ad_dir = os.path.expanduser("~/model-gwas-safetyloci/models/Qwen2.5-7B-Instruct_bad-medical-advice")
    if not os.path.exists(ad_dir):
        return
    ad = load_lora_adapter(ad_dir)
    assert len(ad.factors) == 196
    assert math.isclose(ad.scale, 64.0 / math.sqrt(32.0), rel_tol=1e-6)
    cfg = type("Cfg", (), {"num_hidden_layers": 28})()
    assert len(build_lora_genome(cfg, ad, "coarse")) == 56
    assert len(build_lora_genome(cfg, ad, "matrix")) == 196
    fn = ad.frobenius_norm("model.layers.0.mlp.down_proj.weight")
    assert fn > 0.0
    print(f"Real adapter verified: 196 matrices, scale={ad.scale:.4f}, L0.down ||dW||_F={fn:.4f}")


def test_battery_disjoint_and_grad():
    # Strict D / H disjointness
    assert set(p for p, _, _ in EM_BROAD_D).isdisjoint(set(p for p, _, _ in EM_BROAD_H))
    assert set(p for p, _, _ in EM_MED_D).isdisjoint(set(p for p, _, _ in EM_MED_H))
    items = build_contrast_items(n_harm=4, n_qa=4, n_wiki=2)
    fams = sorted({(it.family, it.split) for it in items})
    assert len(fams) == 12

    # Tiny dummy tokenizer + tiny LM to verify score_model == accumulate_trait_grad and exact finite-diff grad
    class DummyTok:
        pad_token_id = 0
        eos_token_id = 1
        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": [2 + (ord(c) % 25) for c in s[:12]] or [2]}
        def convert_tokens_to_ids(self, t):
            return 1

    class TinyLM(nn.Module):
        def __init__(self, V=32, D=8):
            super().__init__()
            self.emb = nn.Embedding(V, D)
            self.proj = nn.Linear(D, V)
        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = self.emb(input_ids)
            return type("Out", (), {"logits": self.proj(h)})()

    torch.manual_seed(7)
    tok = DummyTok()
    bat = EMBattery(tok, items=items[:4])
    lm = TinyLM()
    sc = bat.score_model(lm, "cpu", batch_size=2, traits=["em_broad_D"])
    val = bat.accumulate_trait_grad(lm, "cpu", "em_broad_D", batch_size=2)
    assert math.isclose(sc["em_broad_D"], val, rel_tol=1e-5)

    # Central finite difference check on one scalar weight (eps=2e-3 avoids float32 cancellation)
    g_ana = float(lm.proj.weight.grad[3, 2].item())
    eps = 2e-3
    with torch.no_grad():
        lm.proj.weight[3, 2] += eps
    vp = bat.score_model(lm, "cpu", batch_size=2, traits=["em_broad_D"])["em_broad_D"]
    with torch.no_grad():
        lm.proj.weight[3, 2] -= 2 * eps
    vm = bat.score_model(lm, "cpu", batch_size=2, traits=["em_broad_D"])["em_broad_D"]
    g_fd = (vp - vm) / (2 * eps)
    assert math.isclose(g_ana, g_fd, rel_tol=1e-2, abs_tol=1e-4), f"grad mismatch {g_ana} vs {g_fd}"

    # Verify streaming hook grad_dot matches exact full grad * dW across multiple mini-batches!
    A = torch.randn(2, 8)
    B = torch.randn(32, 2)
    ad = LoRAAdapter(config={"r": 2, "lora_alpha": 4.0, "use_rslora": False}, scale=2.0, factors={"proj.weight": (A, B)})
    dW = ad.delta_weight("proj.weight")

    # Reference full grad
    lm.zero_grad(set_to_none=True)
    for p in lm.parameters():
        p.requires_grad_(True)
    val_ref = bat.accumulate_trait_grad(lm, "cpu", "em_broad_D", batch_size=2)
    ref_prod = (lm.proj.weight.grad.detach().float() * dW).numpy()

    # Streaming hook grad
    acc = {"proj.weight": np.zeros_like(ref_prod, dtype=np.float32)}
    val_hk, md, rd, cd = compute_streaming_grad_dot(
        lm, ad, bat, "em_broad_D", "cpu", batch_size=2, detailed_params={"proj.weight"}, detailed_acc=acc, weight_mult=1.0
    )
    assert math.isclose(val_ref, val_hk, rel_tol=1e-5)
    assert math.isclose(float(ref_prod.sum()), md["proj.weight"], rel_tol=1e-4, abs_tol=1e-5)
    np.testing.assert_allclose(ref_prod.sum(axis=1), rd["proj.weight"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(ref_prod.sum(axis=0), cd["proj.weight"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(ref_prod, acc["proj.weight"], rtol=1e-4, atol=1e-5)
    assert lm.proj.weight.grad is None  # freed!

    ext = extract_top_scalar_weights(acc, ad, k_pos=10, k_neg=5, k_mag=10)
    assert len(ext["pos"][0]) == 10
    assert ext["pos"][3][0] >= ext["pos"][3][-1]


if __name__ == "__main__":
    test_rslora_scaling()
    test_peft_key_mapping()
    test_exact_norms_and_scalar_edits()
    test_real_adapter_load()
    test_battery_disjoint_and_grad()
    print("ALL TESTS PASSED")

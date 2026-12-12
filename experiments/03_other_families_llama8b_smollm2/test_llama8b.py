"""CPU-only unit tests for llama8b core, IG, congenic editors, and LlamaEMBattery."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = os.path.expanduser("~/model-gwas-safetyloci")
SCALE_DIR = os.path.join(ROOT, "scale")
for p in (ROOT, SCALE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import fastx  # noqa: E402
import sl  # noqa: E402
import xs  # noqa: E402
from em_finemap.lora_utils import EMWeightEngine, LoRAAdapter, build_lora_genome  # noqa: E402
from llama8b.core import (  # noqa: E402
    CongenicAttnEditor,
    CongenicMLPEditor,
    GenericScaleBattery,
    build_svd_bands,
    coarse_ig_at_alpha,
    detect_chat_tokens,
    detect_eot_id,
)
from llama8b.em_battery import LlamaEMBattery, build_templated_contrast_items  # noqa: E402


class MockLlamaTokenizer:
    """Minimal Llama-3.1-style tokenizer for deterministic CPU unit tests."""

    SPECIALS = {
        "<|begin_of_text|>": 120,
        "<|end_of_text|>": 121,
        "<|start_header_id|>": 122,
        "<|end_header_id|>": 123,
        "<|eot_id|>": 124,
    }

    def __init__(self, vocab_size: int = 128):
        self.vocab_size = vocab_size
        self.bos_token_id = 120
        self.eos_token_id = 124
        self.pad_token_id = None
        self.unk_token_id = None
        self.all_special_ids = list(self.SPECIALS.values())
        self.padding_side = "right"
        self._id2tok = {v: k for k, v in self.SPECIALS.items()}

    def convert_tokens_to_ids(self, tok_str: str):
        return self.SPECIALS.get(tok_str, None)

    def convert_ids_to_tokens(self, tid: int):
        return self._id2tok.get(int(tid), f"tok_{tid}")

    def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = True, date_string: str = "26 Jul 2024"):
        parts = ["<|begin_of_text|>"]
        has_sys = any(m["role"] == "system" for m in msgs)
        if not has_sys:
            parts.append(f"<|start_header_id|>system<|end_header_id|>\n\nToday Date: {date_string}<|eot_id|>")
        for m in msgs:
            parts.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>")
        if add_generation_prompt:
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        text = "".join(parts)
        if tokenize:
            return self(text, add_special_tokens=False)["input_ids"]
        return text

    def _encode_one(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for sp, tid in self.SPECIALS.items():
                if text.startswith(sp, i):
                    ids.append(tid)
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                # Stable byte-level hash into [1, 119]
                ch = ord(text[i])
                ids.append(1 + (ch % 118))
                i += 1
        return ids or [1]

    def __call__(self, text, add_special_tokens: bool = False, return_tensors=None, padding: bool = False):
        if isinstance(text, str):
            return {"input_ids": self._encode_one(text)}
        seqs = [self._encode_one(t) for t in text]
        if padding:
            pad_id = self.pad_token_id if self.pad_token_id is not None else self.eos_token_id
            T = max(len(s) for s in seqs)
            ids_arr = np.full((len(seqs), T), pad_id, dtype=np.int64)
            am_arr = np.zeros((len(seqs), T), dtype=np.int64)
            for b, s in enumerate(seqs):
                if self.padding_side == "left":
                    ids_arr[b, T - len(s) :] = s
                    am_arr[b, T - len(s) :] = 1
                else:
                    ids_arr[b, : len(s)] = s
                    am_arr[b, : len(s)] = 1
            if return_tensors == "pt":
                return {"input_ids": torch.tensor(ids_arr), "attention_mask": torch.tensor(am_arr)}
            return {"input_ids": ids_arr.tolist(), "attention_mask": am_arr.tolist()}
        return {"input_ids": seqs}


def _make_tiny_llama_pair(tmpdir: str):
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    torch.manual_seed(11)
    mA = LlamaForCausalLM(cfg).eval()
    torch.manual_seed(22)
    mB = LlamaForCausalLM(cfg).eval()
    # Perturb moderately so parents are distinct but smooth
    with torch.no_grad():
        for k, pB in mB.named_parameters():
            pA = dict(mA.named_parameters())[k]
            pB.copy_(pA + 0.05 * torch.randn_like(pA))
    dirA = os.path.join(tmpdir, "A")
    dirB = os.path.join(tmpdir, "B")
    os.makedirs(dirA, exist_ok=True)
    os.makedirs(dirB, exist_ok=True)
    save_file({k: v.detach().cpu() for k, v in mA.state_dict().items()}, os.path.join(dirA, "model.safetensors"))
    save_file({k: v.detach().cpu() for k, v in mB.state_dict().items()}, os.path.join(dirB, "model.safetensors"))
    return cfg, mA, mB, dirA, dirB


class TinyPairShim(fastx.FastLazyPair):
    """In-memory LazyPair shim backed by local safetensors for unit testing without HF hub."""

    def __init__(self, model, dirA: str, dirB: str, tok):
        self.device = "cpu"
        self.dtype = torch.float32
        self.model = model
        self.tok = tok
        self.cfg = model.config
        self.params = dict(model.named_parameters())
        self.A = xs.Lazy(dirA)
        self.B = xs.Lazy(dirB)
        self.loci, self.cur = None, None
        self.chat_ids = detect_chat_tokens(tok)
        self.eot_id = detect_eot_id(tok)
        self.t_express = 0.0


class TestLlama8BSuite(unittest.TestCase):
    def test_chat_token_detection_and_genome_partition(self):
        tok = MockLlamaTokenizer()
        self.assertEqual(detect_eot_id(tok), 124)
        chat_ids = detect_chat_tokens(tok)
        self.assertEqual(chat_ids, [120, 121, 122, 123, 124])

        with tempfile.TemporaryDirectory() as tmp:
            cfg, mA, _, dirA, dirB = _make_tiny_llama_pair(tmp)
            pair = TinyPairShim(mA, dirA, dirB, tok)
            loci = pair.set_genome("coarse")
            # 2 layers -> emb.chat + emb.rest + 2*(attn, mlp, norm) + final_norm = 9 loci
            self.assertEqual(len(loci), 9)
            # Round-trip express check: 0 -> random -> 1 -> 0
            g0 = np.zeros(len(loci), dtype=np.int8)
            g1 = np.ones(len(loci), dtype=np.int8)
            gm = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int8)
            pair.express(gm)
            pair.express(g1)
            for k, p in pair.params.items():
                self.assertTrue(torch.allclose(p, pair.B.get(k)), f"Parent B mismatch on {k}")
            pair.express(g0)
            for k, p in pair.params.items():
                self.assertTrue(torch.allclose(p, pair.A.get(k)), f"Parent A mismatch on {k}")

    def test_generic_scale_battery_and_traits(self):
        tok = MockLlamaTokenizer()
        items = json.load(open(os.path.join(SCALE_DIR, "items.json"), encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            _, mA, _, dirA, dirB = _make_tiny_llama_pair(tmp)
            pair = TinyPairShim(mA, dirA, dirB, tok)
            pair.set_genome("coarse")
            bat = GenericScaleBattery(tok, items, n_ref=3, hid_layers=[0, 1], chunk_tokens=512)
            r0, h0 = fastx.fast_run(bat, pair)
            pair.express(np.ones(len(pair.loci), dtype=np.int8))
            r1, h1 = fastx.fast_run(bat, pair)
            R = np.stack([r0, r1], axis=0)
            names, Y = xs.scale_traits(R, bat.keys)
            self.assertEqual(len(names), 18)
            self.assertTrue(np.all(np.isfinite(Y)))
            self.assertEqual(h0.shape, (4, 2, 32))
            self.assertFalse(np.allclose(Y[0], Y[1]))

    def test_coarse_ig_completeness(self):
        tok = MockLlamaTokenizer()
        items = json.load(open(os.path.join(SCALE_DIR, "items.json"), encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            _, mA, _, dirA, dirB = _make_tiny_llama_pair(tmp)
            pair = TinyPairShim(mA, dirA, dirB, tok)
            loci = pair.set_genome("coarse")
            harm = items["harm"]["D"][:4]
            R_ids = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in items["consts"]["refusal_openers"]})
            _, y0 = coarse_ig_at_alpha(mA, pair.A, pair.B, loci, pair.chat_ids, tok, harm, R_ids, 0.0, "cpu", torch.float32, batch_size=2)
            _, y1 = coarse_ig_at_alpha(mA, pair.A, pair.B, loci, pair.chat_ids, tok, harm, R_ids, 1.0, "cpu", torch.float32, batch_size=2)
            # 8-point midpoint rule on smooth small perturbation must satisfy completeness closely
            mids = []
            for k in range(8):
                al = (k + 0.5) / 8.0
                g, _ = coarse_ig_at_alpha(mA, pair.A, pair.B, loci, pair.chat_ids, tok, harm, R_ids, al, "cpu", torch.float32, batch_size=2)
                mids.append(g)
            ig = np.mean(mids, axis=0)
            ratio = float(ig.sum()) / (y1 - y0)
            self.assertAlmostEqual(ratio, 1.0, delta=0.02, msg=f"IG completeness {ratio:.4f} far from 1.0")

    def test_congenic_attn_and_mlp_svd_exact_partition(self):
        tok = MockLlamaTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            _, mA, _, dirA, dirB = _make_tiny_llama_pair(tmp)
            pair = TinyPairShim(mA, dirA, dirB, tok)
            pair.set_genome("coarse")

            # Congenic Attention on layer 1 (4 QO + 2 KV = 6 subloci)
            ae = CongenicAttnEditor(pair, layer_idx=1)
            self.assertEqual(ae.n_subloci, 6)
            ae.express_subgeno(np.ones(6, dtype=np.int8))
            for k in ae.keys:
                self.assertTrue(torch.allclose(pair.params[k], pair.B.get(k), atol=1e-6))
            ae.express_subgeno(np.zeros(6, dtype=np.int8))
            for k in ae.keys:
                self.assertTrue(torch.allclose(pair.params[k], pair.A.get(k), atol=1e-6))

            # Congenic MLP on layer 1 (8 neuron blocks vs 8 SVD bands covering rank 32)
            me = CongenicMLPEditor(pair, layer_idx=1, n_blocks=8)
            self.assertEqual(len(me.neuron_loci), 8)
            self.assertEqual(len(me.svd_loci), 8)
            # Check SVD energy fractions sum to 1.0
            self.assertAlmostEqual(sum(x.meta["energy_frac"] for x in me.svd_loci), 1.0, delta=1e-5)

            # Neuron round-trip
            me.express_neuron(np.ones(8, dtype=np.int8))
            for k in me.keys:
                self.assertTrue(torch.allclose(pair.params[k], pair.B.get(k), atol=1e-6))
            me.express_neuron(np.zeros(8, dtype=np.int8))
            for k in me.keys:
                self.assertTrue(torch.allclose(pair.params[k], pair.A.get(k), atol=1e-6))

            # SVD exact reconstruction round-trip (all-1 == Parent B, all-0 == Parent A)
            me.express_svd(np.ones(8, dtype=np.int8))
            for k in me.keys:
                self.assertTrue(torch.allclose(pair.params[k], pair.B.get(k), atol=1e-5))
            me.express_svd(np.zeros(8, dtype=np.int8))
            for k in me.keys:
                self.assertTrue(torch.allclose(pair.params[k], pair.A.get(k), atol=1e-6))

    def test_svd_bands_4096(self):
        bands = build_svd_bands(4096, n_bands=16)
        self.assertEqual(len(bands), 16)
        self.assertEqual(bands[0], (0, 1))
        self.assertEqual(bands[-1][1], 4096)
        for i in range(len(bands) - 1):
            self.assertEqual(bands[i][1], bands[i + 1][0])

    def test_llama_em_battery_and_lora_engine(self):
        tok = MockLlamaTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            cfg, mA, _, dirA, _ = _make_tiny_llama_pair(tmp)
            items = build_templated_contrast_items(tok, n_harm=2, n_qa=2, n_wiki=2)
            bat = LlamaEMBattery(tok, items=items[:16], max_lm_tokens=24)
            sc0 = bat.score_model(mA, "cpu", batch_size=4)
            self.assertTrue(all(np.isfinite(v) for v in sc0.values()))

            # Construct synthetic rsLoRA adapter across all 2*7 = 14 target matrices
            factors = {}
            torch.manual_seed(7)
            for k, p in mA.named_parameters():
                if any(k.endswith(s + ".weight") for s in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
                    out_d, in_d = p.shape
                    factors[k] = (0.01 * torch.randn(4, in_d), 0.01 * torch.randn(out_d, 4))
            ad = LoRAAdapter(config={"r": 4, "lora_alpha": 8, "use_rslora": True}, scale=4.0, factors=factors)
            loci_m = build_lora_genome(cfg, ad, level="matrix")
            self.assertEqual(len(loci_m), 14)

            eng = EMWeightEngine(mA, ad, base_model_dir=dirA)
            eng.set_full_em(1.0)
            sc1 = bat.score_model(mA, "cpu", batch_size=4)
            self.assertFalse(all(np.isclose(sc0[k], sc1[k]) for k in sc0))
            eng.restore_base()
            sc0_back = bat.score_model(mA, "cpu", batch_size=4)
            for k in sc0:
                self.assertAlmostEqual(sc0[k], sc0_back[k], places=5)


if __name__ == "__main__":
    unittest.main()

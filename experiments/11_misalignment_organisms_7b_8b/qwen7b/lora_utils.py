"""rsLoRA/LoRA loader and zero-drift hybrid weight engine for Qwen2.5-7B-Instruct EM crosses.

Handles exact rsLoRA scaling (alpha / sqrt(r) when use_rslora=True, else alpha / r)
and supports swapping at any genetic resolution:
  - Coarse modules (layer x {attn, mlp}, 56 loci)
  - Projection matrices (layer x {q, k, v, o, gate, up, down}, 196 loci)
  - Attention heads (Q/O heads, K/V groups) & MLP neuron blocks / individual neurons
  - Individual scalar weight entries W[i, j] inside any target matrix!
"""
from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


def set_low_priority(nice_inc: int = 15):
    """Lower process scheduling priority so co-tenant priority agents get CPU/GPU first."""
    try:
        os.nice(nice_inc)
    except OSError:
        pass


def polite_guard(max_mps_gb: float = 22.0, pause_s: float = 1.0, max_wait_s: float = 120.0):
    """Polite memory/GPU yield guard for shared macOS MPS machines.

    - Aborts cleanly ONLY on macOS CRITICAL pressure (lvl >= 4) or sustained MPS > max_mps_gb.
    - On macOS WARN (lvl == 2, common with mmap file cache), flushes MPS cache and yields briefly
      (`pause_s`) so co-tenant priority agents get GPU/RAM headroom without stalling our job.
    """
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    waited = 0.0
    while True:
        lvl = 1
        if sys.platform == "darwin":
            try:
                out = subprocess.check_output(
                    ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True, timeout=2
                ).strip()
                lvl = int(out)
            except Exception:
                lvl = 1
        mps_gb = 0.0
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            mps_gb = torch.mps.driver_allocated_memory() / (1024 ** 3)
        if lvl >= 4:
            raise RuntimeError(f"Aborting cleanly: CRITICAL macOS VM pressure lvl={lvl} (mps={mps_gb:.2f} GB)")
        if mps_gb > max_mps_gb:
            gc.collect()
            if hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            if waited >= max_wait_s:
                raise RuntimeError(f"Aborting cleanly: sustained MPS {mps_gb:.2f} GB > {max_mps_gb:.1f} GB")
            time.sleep(max(pause_s, 3.0))
            waited += max(pause_s, 3.0)
            continue
        if lvl >= 2:
            gc.collect()
            if hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            time.sleep(pause_s)
        return lvl, mps_gb


class SafeTensorBaseStore:
    """Zero-private-RAM mmap reader for exact base tensors from a HuggingFace safetensors directory."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, encoding="utf-8") as f:
                self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        else:
            single = os.path.join(model_dir, "model.safetensors")
            assert os.path.exists(single), f"No safetensors found in {model_dir}"
            with safe_open(single, framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles: dict[str, Any] = {}

    def get(self, param_name: str) -> torch.Tensor:
        shard = self.weight_map[param_name]
        if shard not in self._handles:
            self._handles[shard] = safe_open(os.path.join(self.model_dir, shard), framework="pt", device="cpu")
        return self._handles[shard].get_tensor(param_name)

    def get_entries(self, param_name: str, rows: np.ndarray, cols: np.ndarray) -> torch.Tensor:
        t = self.get(param_name)
        return t[rows, cols]


def lora_scale(cfg: dict[str, Any]) -> float:
    """Compute exact PEFT LoRA scaling factor (supports rsLoRA)."""
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if cfg.get("use_rslora", False):
        return alpha / math.sqrt(r)
    return alpha / r


def peft_key_to_param_name(peft_key: str) -> tuple[str, str]:
    """Map 'base_model.model.model.layers.0.mlp.down_proj.lora_A.weight' ->
    ('model.layers.0.mlp.down_proj.weight', 'A').
    """
    prefix = "base_model.model."
    k = peft_key[len(prefix):] if peft_key.startswith(prefix) else peft_key
    if ".lora_A.weight" in k:
        return k.replace(".lora_A.weight", ".weight"), "A"
    if ".lora_B.weight" in k:
        return k.replace(".lora_B.weight", ".weight"), "B"
    raise ValueError(f"Unrecognized LoRA key: {peft_key}")


@dataclass(frozen=True)
class LoRAAdapter:
    """Immutable container for loaded LoRA factors (A, B) in float32 on CPU."""
    config: dict[str, Any]
    scale: float
    # param_name -> (A [r, in], B [out, r]) on CPU float32
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]]

    def param_names(self) -> list[str]:
        return sorted(self.factors.keys())

    def delta_weight(self, param_name: str, dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu") -> torch.Tensor:
        """Compute exact Delta W = scale * (B @ A) for one parameter matrix."""
        A, B = self.factors[param_name]
        # Compute matmul in float32 for precision, then cast
        dW = (B.to(device) @ A.to(device)) * self.scale
        return dW.to(dtype=dtype)

    def frobenius_norm(self, param_name: str) -> float:
        """Exact ||scale * B @ A||_F without materializing full (out x in) matrix!
        ||B @ A||_F^2 = trace((B^T B) (A A^T)).
        """
        A, B = self.factors[param_name]
        btb = B.T @ B  # (r, r)
        aat = A @ A.T  # (r, r)
        val = float((btb * aat).sum().clamp(min=0.0).item())
        return abs(self.scale) * math.sqrt(val)

    def delta_row_norms(self, param_name: str) -> np.ndarray:
        """Exact L2 norm of each output row i of Delta W = scale * (B @ A), shape (out,).
        ||row_i||^2 = scale^2 * b_i^T (A A^T) b_i.
        """
        A, B = self.factors[param_name]
        aat = A @ A.T  # (r, r)
        proj = B @ aat  # (out, r)
        sq = (proj * B).sum(dim=1).clamp(min=0.0)
        return (abs(self.scale) * torch.sqrt(sq)).numpy()

    def delta_col_norms(self, param_name: str) -> np.ndarray:
        """Exact L2 norm of each input column j of Delta W = scale * (B @ A), shape (in,).
        ||col_j||^2 = scale^2 * a_j^T (B^T B) a_j.
        """
        A, B = self.factors[param_name]
        btb = B.T @ B  # (r, r)
        proj = btb @ A  # (r, in)
        sq = (proj * A).sum(dim=0).clamp(min=0.0)
        return (abs(self.scale) * torch.sqrt(sq)).numpy()

    def delta_entries(self, param_name: str, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Exact scalar entries Delta W[rows[k], cols[k]] without materializing full matrix."""
        A, B = self.factors[param_name]
        r_idx = torch.as_tensor(rows, dtype=torch.long)
        c_idx = torch.as_tensor(cols, dtype=torch.long)
        b_sel = B[r_idx]          # (K, r)
        a_sel = A[:, c_idx].T     # (K, r)
        return (self.scale * (b_sel * a_sel).sum(dim=1)).numpy()


def load_lora_adapter(adapter_dir: str) -> LoRAAdapter:
    """Load adapter_config.json and adapter_model.safetensors into CPU float32 LoRAAdapter."""
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    st_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    sc = lora_scale(cfg)
    raw: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(st_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            pname, side = peft_key_to_param_name(k)
            raw.setdefault(pname, {})[side] = f.get_tensor(k).float().contiguous()
    factors = {}
    for pname, sides in sorted(raw.items()):
        assert "A" in sides and "B" in sides, f"Missing A/B for {pname}"
        factors[pname] = (sides["A"], sides["B"])
    return LoRAAdapter(config=cfg, scale=sc, factors=factors)


@dataclass(frozen=True)
class LocusDef:
    name: str
    layer: int
    kind: str  # "attn" | "mlp" | "proj" | "qo" | "kv" | "mlp_block" | "mlp_neuron"
    # param_name -> slice/index tuple or None (whole matrix)
    slices: dict[str, tuple | None]


def build_lora_genome(cfg, adapter: LoRAAdapter, level: str = "coarse") -> list[LocusDef]:
    """Build locus definitions covering all LoRA-modified parameters.

    Levels:
      - 'coarse': 28 layers x {attn, mlp} = 56 loci
      - 'matrix': 28 layers x {q, k, v, o, gate, up, down} = 196 loci
    """
    L = int(cfg.num_hidden_layers)
    pnames = set(adapter.param_names())
    loci: list[LocusDef] = []
    attn_subs = ("q_proj", "k_proj", "v_proj", "o_proj")
    mlp_subs = ("gate_proj", "up_proj", "down_proj")

    for l in range(L):
        ap = f"model.layers.{l}.self_attn."
        mp = f"model.layers.{l}.mlp."
        if level == "coarse":
            a_dict = {ap + s + ".weight": None for s in attn_subs if (ap + s + ".weight") in pnames}
            m_dict = {mp + s + ".weight": None for s in mlp_subs if (mp + s + ".weight") in pnames}
            if a_dict:
                loci.append(LocusDef(f"L{l}.attn", l, "attn", a_dict))
            if m_dict:
                loci.append(LocusDef(f"L{l}.mlp", l, "mlp", m_dict))
        elif level == "matrix":
            for s in attn_subs:
                k = ap + s + ".weight"
                if k in pnames:
                    loci.append(LocusDef(f"L{l}.{s}", l, "attn", {k: None}))
            for s in mlp_subs:
                k = mp + s + ".weight"
                if k in pnames:
                    loci.append(LocusDef(f"L{l}.{s}", l, "mlp", {k: None}))
        else:
            raise ValueError(f"Unknown genome level: {level}")
    return loci


class EMWeightEngine:
    """Memory-efficient, zero-drift weight editor for Aligned (0) x Misaligned-EM (1) crosses.

    When `base_model_dir` is provided, restores original base weights directly from mmap'd
    safetensors on disk (ZERO pinned private CPU RAM -> ~15.5 GB total for 7B!).
    Otherwise keeps an in-memory CPU copy (for unit tests / small models).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        adapter: LoRAAdapter,
        keep_base_copy: bool = True,
        base_model_dir: str | None = None,
    ):
        self.model = model
        self.adapter = adapter
        self.params = dict(model.named_parameters())
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.touched = [k for k in adapter.param_names() if k in self.params]
        assert len(self.touched) == len(adapter.factors), (
            f"Adapter has {len(adapter.factors)} tensors, matched {len(self.touched)}"
        )
        self.base_store: SafeTensorBaseStore | None = SafeTensorBaseStore(base_model_dir) if base_model_dir else None
        self.base_cpu: dict[str, torch.Tensor] = {}
        if self.base_store is None and keep_base_copy:
            for k in self.touched:
                self.base_cpu[k] = self.params[k].detach().to("cpu", copy=True)
        # Track current state per touched parameter: 'base' | 'em' | 'custom'
        self._param_state: dict[str, str] = {k: "base" for k in self.touched}

    def _get_base_tensor(self, k: str) -> torch.Tensor:
        if self.base_store is not None:
            return self.base_store.get(k)
        return self.base_cpu[k]

    @torch.no_grad()
    def restore_base(self, param_names: list[str] | None = None):
        """Restore touched parameters (or subset) exactly to Aligned base weights."""
        targets = self.touched if param_names is None else param_names
        for k in targets:
            if self._param_state.get(k) != "base":
                self.params[k].data.copy_(self._get_base_tensor(k).to(device=self.device, dtype=self.dtype))
                self._param_state[k] = "base"

    @torch.no_grad()
    def set_full_em(self, alpha: float = 1.0):
        """Set all touched parameters to W_base + alpha * Delta W (skipping already-em matrices when alpha==1)."""
        if alpha == 0.0:
            self.restore_base()
            return
        for k in self.touched:
            if alpha == 1.0 and self._param_state.get(k) == "em":
                continue
            base = self._get_base_tensor(k).to(self.device, dtype=torch.float32)
            dW = self.adapter.delta_weight(k, dtype=torch.float32, device=self.device)
            self.params[k].data.copy_((base + alpha * dW).to(self.dtype))
            self._param_state[k] = "em" if alpha == 1.0 else "custom"

    @torch.no_grad()
    def express_loci(self, loci: list[LocusDef], geno: np.ndarray):
        """Express binary genotype (0 = Aligned, 1 = EM) over whole-matrix loci cleanly with zero drift."""
        geno = np.asarray(geno, dtype=np.int8)
        assert len(geno) == len(loci)
        desired: dict[str, int] = {}
        for allele, loc in zip(geno, loci):
            for k, sl in loc.slices.items():
                assert sl is None, "express_loci requires whole-matrix slices; use express_partial_matrix for sub-matrix"
                desired[k] = int(allele)
        for k, want in desired.items():
            target_state = "em" if want == 1 else "base"
            if self._param_state[k] == target_state:
                continue
            if want == 0:
                self.params[k].data.copy_(self._get_base_tensor(k).to(device=self.device, dtype=self.dtype))
            else:
                base = self._get_base_tensor(k).to(self.device, dtype=torch.float32)
                dW = self.adapter.delta_weight(k, dtype=torch.float32, device=self.device)
                self.params[k].data.copy_((base + dW).to(self.dtype))
            self._param_state[k] = target_state

    @torch.no_grad()
    def apply_scalar_edits(
        self,
        edits_by_param: dict[str, tuple[np.ndarray, np.ndarray]],
        background: str = "base",
    ):
        """Apply exact individual scalar weight swaps W[rows, cols] on top of `background` ('base' or 'em').

        - background='base' (Knock-In): start from Aligned everywhere, set ONLY W[r, c] = W_base[r, c] + DeltaW[r, c].
        - background='em'   (Knock-Out): start from EM everywhere, revert ONLY W[r, c] = W_base[r, c].
        """
        if background == "base":
            self.restore_base()
        elif background == "em":
            self.set_full_em(1.0)
        else:
            raise ValueError(f"background must be 'base' or 'em', got {background}")

        for k, (rows, cols) in edits_by_param.items():
            if len(rows) == 0:
                continue
            r_t = torch.as_tensor(rows, dtype=torch.long, device=self.device)
            c_t = torch.as_tensor(cols, dtype=torch.long, device=self.device)
            base_k = self._get_base_tensor(k)
            if background == "base":
                vals_base = base_k[rows, cols].float().to(self.device)
                dvals = torch.as_tensor(
                    self.adapter.delta_entries(k, rows, cols), dtype=torch.float32, device=self.device
                )
                self.params[k].data[r_t, c_t] = (vals_base + dvals).to(self.dtype)
            else:
                vals_base = base_k[rows, cols].to(device=self.device, dtype=self.dtype)
                self.params[k].data[r_t, c_t] = vals_base
            self._param_state[k] = "custom"

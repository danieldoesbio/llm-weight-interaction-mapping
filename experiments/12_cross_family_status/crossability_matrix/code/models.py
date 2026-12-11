"""The panel of parents: name -> facts used to label and explain the matrix."""
import os
MODEL_DIR = os.environ.get("PHYLO_MODELS", "/mnt/project-files/models")

# family, params (M), data, tokenizer, positions, norm, block, year
PANEL = {
    "pythia-70m": dict(family="Pythia", params=70, data="Pile", tok="NeoX", pos="RoPE(partial)", norm="LayerNorm", block="parallel", year=2023),
    "pythia-160m": dict(family="Pythia", params=162, data="Pile", tok="NeoX", pos="RoPE(partial)", norm="LayerNorm", block="parallel", year=2023),
    "pythia-160m-seed1": dict(family="Pythia", params=162, data="Pile", tok="NeoX", pos="RoPE(partial)", norm="LayerNorm", block="parallel", year=2025),
    "pythia-410m": dict(family="Pythia", params=405, data="Pile", tok="NeoX", pos="RoPE(partial)", norm="LayerNorm", block="parallel", year=2023),
    "pythia-1b": dict(family="Pythia", params=1012, data="Pile", tok="NeoX", pos="RoPE(partial)", norm="LayerNorm", block="parallel", year=2023),
    "gpt-neo-125m": dict(family="GPT-Neo", params=125, data="Pile", tok="GPT2", pos="learned", norm="LayerNorm", block="serial", year=2021),
    "TinyStories-33M": dict(family="GPT-Neo", params=69, data="TinyStories", tok="GPT2", pos="learned", norm="LayerNorm", block="serial", year=2023),
    "gpt2": dict(family="GPT-2", params=124, data="WebText", tok="GPT2", pos="learned", norm="LayerNorm", block="serial", year=2019),
    "gpt2-medium": dict(family="GPT-2", params=355, data="WebText", tok="GPT2", pos="learned", norm="LayerNorm", block="serial", year=2019),
    "SmolLM-135M": dict(family="SmolLM", params=135, data="SmolLM-corpus", tok="Smol", pos="RoPE", norm="RMSNorm", block="serial", year=2024),
    "SmolLM2-135M": dict(family="SmolLM", params=135, data="SmolLM2-mix", tok="Smol", pos="RoPE", norm="RMSNorm", block="serial", year=2024),
    "SmolLM2-360M": dict(family="SmolLM", params=362, data="SmolLM2-mix", tok="Smol", pos="RoPE", norm="RMSNorm", block="serial", year=2024),
    "SmolLM2-1.7B": dict(family="SmolLM", params=1711, data="SmolLM2-mix", tok="Smol", pos="RoPE", norm="RMSNorm", block="serial", year=2024),
    "Qwen2.5-0.5B": dict(family="Qwen", params=494, data="Qwen2.5", tok="Qwen", pos="RoPE", norm="RMSNorm", block="serial", year=2024),
    "Qwen3-0.6B-Base": dict(family="Qwen", params=596, data="Qwen3", tok="Qwen", pos="RoPE", norm="RMSNorm+QKnorm", block="serial", year=2025),
    # size extension (run on a GPU / Apple-silicon box; DEVICE=mps)
    "gpt2-large": dict(family="GPT-2", params=774, data="WebText", tok="GPT2", pos="learned", norm="LayerNorm", block="serial", year=2019, ext=True),
    "gpt2-xl": dict(family="GPT-2", params=1558, data="WebText", tok="GPT2", pos="learned", norm="LayerNorm", block="serial", year=2019, ext=True),
    "pythia-1.4b": dict(family="Pythia", params=1415, data="Pile", tok="NeoX", pos="RoPE(partial)", norm="LayerNorm", block="parallel", year=2023, ext=True),
    "Qwen2.5-1.5B": dict(family="Qwen", params=1544, data="Qwen2.5", tok="Qwen", pos="RoPE", norm="RMSNorm", block="serial", year=2024, ext=True),
    # outgroups without attention, trained on the same Pile with the same NeoX tokenizer as Pythia
    "mamba-130m-hf": dict(family="Mamba", params=129, data="Pile", tok="NeoX", pos="none(SSM)", norm="RMSNorm", block="SSM", year=2023),
    "rwkv-4-169m-pile": dict(family="RWKV", params=169, data="Pile", tok="NeoX", pos="none(RNN)", norm="LayerNorm", block="RWKV", year=2023),
}


def path(name):
    return os.path.join(MODEL_DIR, name)

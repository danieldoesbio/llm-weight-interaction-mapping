"""Generic Parent for xsynteny: lets the robust-map crossing code run on any HF
decoder-only stack (Llama/Qwen/SmolLM, GPT-2, GPT-NeoX/Pythia, GPT-Neo, OPT),
not only `model.model.layers` Llama-style models.

Nothing in xsynteny.py is changed. GenericParent overrides construction, the
head, and the layer-slicing trick used by run_layers.
"""
import os, sys
import torch
sys.path.insert(0, os.environ.get("XSYNTENY_DIR", "/mnt/project-files/synteny/code"))
import xsynteny as xs  # noqa: E402

# (attribute path to the decoder base, name of the layer list, name of final norm)
_LAYOUTS = [
    ("model", "layers", "norm"),                 # Llama, Qwen2/3, SmolLM
    ("transformer", "h", "ln_f"),                # GPT-2, GPT-Neo
    ("gpt_neox", "layers", "final_layer_norm"),  # Pythia
    ("model.decoder", "layers", "final_layer_norm"),  # OPT
    ("backbone", "layers", "norm_f"),            # Mamba (selective state space, no attention)
    ("rwkv", "blocks", "ln_out"),                # RWKV-4 (linear-attention RNN)
]


def _getattr_path(obj, path):
    for p in path.split("."):
        obj = getattr(obj, p)
    return obj


DEVICE = os.environ.get("DEVICE", "cpu")   # "mps" on Apple silicon, "cuda" on a GPU box


class GenericParent(xs.Parent):
    """Model lives on DEVICE; every method takes and returns CPU tensors."""

    def __init__(self, path, name=None, dtype=torch.float32):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.path = path
        self.name = name or os.path.basename(str(path).rstrip("/"))
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).eval().to(DEVICE)
        for p in self.model.parameters():
            p.requires_grad_(False)
        for bpath, lname, nname in _LAYOUTS:
            try:
                base = _getattr_path(self.model, bpath)
                getattr(base, lname)
                getattr(base, nname)
            except AttributeError:
                continue
            self.base, self._lname, self._norm = base, lname, getattr(base, nname)
            break
        else:
            raise ValueError(f"unknown layout for {path}")
        self.L = len(self.layers)
        self.d = self.model.config.hidden_size
        self.bos = self.tok.bos_token_id
        if self.bos is None:
            self.bos = self.tok.eos_token_id
        self.lm_head = self.model.get_output_embeddings()
        if getattr(self.model.config, "rescale_every", 0):
            # RWKV halves the stream every N blocks at inference, keyed by the block's
            # position in the loop; slicing the stack would break that, so turn it off
            # (fp32 has the range to spare at this size).
            self.model.config.rescale_every = 0

    # the base class reads/writes `self.base.layers` in run_layers; route it.
    @property
    def layers(self):
        return getattr(self.base, self._lname)

    @torch.no_grad()
    def head(self, h):
        return self.lm_head(self._norm(h.to(DEVICE))).cpu()

    @torch.no_grad()
    def trace(self, ids, want_mlp=False, hooks=()):
        """Boundary k = the input of layer k (pre-hook), boundary L = output of the
        last layer. Read with hooks rather than output_hidden_states, whose
        convention differs between architectures (Mamba omits the embeddings)."""
        assert not want_mlp and not hooks
        hs = [None] * (self.L + 1)
        handles = []

        def pre(k):
            def fn(mod, args, kwargs):
                hs[k] = args[0] if args else kwargs["hidden_states"]
            return fn
        for k, layer in enumerate(self.layers):
            handles.append(layer.register_forward_pre_hook(pre(k), with_kwargs=True))

        def last(mod, args, out):
            hs[self.L] = out[0] if isinstance(out, tuple) else out
        handles.append(self.layers[self.L - 1].register_forward_hook(last))
        try:
            out = self.model(input_ids=ids.to(DEVICE), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return [h.cpu() for h in hs], out.logits.cpu(), None

    @torch.no_grad()
    def run_layers(self, ids, h_in, start, end):
        if h_in is not None and start == end:
            return h_in
        h_in = None if h_in is None else h_in.to(DEVICE)
        ids = ids.to(DEVICE)
        if h_in is not None and start == end:
            return h_in.cpu()
        if h_in is None and end == 0:
            hs, _, _ = self.trace(ids)
            return hs[0]
        full = self.layers
        sub = full[start:end]
        cap = {}

        def pre(mod, args, kwargs):
            if h_in is None:
                return None
            if args:
                return (h_in,) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = h_in
            return args, kwargs

        def post(mod, args, out):
            cap["h"] = out[0] if isinstance(out, tuple) else out
            raise xs._Stop

        setattr(self.base, self._lname, sub)
        h1 = sub[0].register_forward_pre_hook(pre, with_kwargs=True)
        h2 = sub[-1].register_forward_hook(post)
        try:
            self.base(input_ids=ids, use_cache=False)
        except xs._Stop:
            pass
        finally:
            h1.remove(); h2.remove()
            setattr(self.base, self._lname, full)
        return cap["h"].cpu()

"""Transformer shapes and byte counts for decoder-only LLMs (Llama-style, GQA)."""
from dataclasses import dataclass, replace

# Average bits per weight for llama.cpp quantization formats. K-quant "_M"
# mixes vary a little per model; Q4_K_M here is measured on the
# Llama-3.1-8B GGUF (4,912,898,304 bytes / 8.03e9 params).
BITS_PER_WEIGHT = {
    "f16": 16.0,
    "q8_0": 8.5,
    "q6_k": 6.5625,
    "q5_k_m": 5.69,
    "q4_k_m": 4.89,
    "q4_0": 4.5,
}

# Bytes per KV-cache element for llama.cpp cache types.
KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab: int
    tied_embeddings: bool = False
    quant: str = "q4_k_m"
    # Exact byte counts from a GGUF file. When set they replace the
    # params * bits-per-weight estimate.
    gguf_layer_bytes: int | None = None
    gguf_head_bytes: int | None = None
    gguf_embed_bytes: int | None = None

    # ---- parameter counts -------------------------------------------------
    @property
    def d_attn(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def d_kv(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def params_per_layer(self) -> int:
        attn = self.d_model * self.d_attn + 2 * self.d_model * self.d_kv + self.d_attn * self.d_model
        mlp = 3 * self.d_model * self.d_ff  # gate, up, down
        return attn + mlp

    @property
    def embed_params(self) -> int:
        return self.vocab * self.d_model

    @property
    def matmul_params(self) -> int:
        """Weights multiplied per generated token: all layers plus the LM head."""
        return self.n_layers * self.params_per_layer + self.embed_params

    @property
    def total_params(self) -> int:
        extra = 0 if self.tied_embeddings else self.embed_params
        return self.matmul_params + extra

    # ---- bytes ------------------------------------------------------------
    @property
    def bpw(self) -> float:
        return BITS_PER_WEIGHT[self.quant]

    @property
    def layer_bytes(self) -> float:
        if self.gguf_layer_bytes is not None:
            return self.gguf_layer_bytes
        return self.n_layers * self.params_per_layer * self.bpw / 8

    @property
    def head_bytes(self) -> float:
        if self.gguf_head_bytes is not None:
            return self.gguf_head_bytes
        return self.embed_params * self.bpw / 8

    @property
    def embed_bytes(self) -> float:
        if self.gguf_embed_bytes is not None:
            return self.gguf_embed_bytes
        return 0.0 if self.tied_embeddings else self.embed_params * self.bpw / 8

    @property
    def weight_bytes_read(self) -> float:
        """Bytes streamed per decode step. The token-embedding table is only
        indexed (one row per token), so it is not counted."""
        return self.layer_bytes + self.head_bytes

    @property
    def weight_bytes_resident(self) -> float:
        """Bytes that must sit in memory."""
        return self.layer_bytes + self.head_bytes + self.embed_bytes

    def kv_bytes_per_token(self, kv_dtype: str = "f16") -> float:
        """K and V for one token across all layers."""
        return 2 * self.n_layers * self.d_kv * KV_BYTES[kv_dtype]

    def with_quant(self, quant: str) -> "ModelSpec":
        """Same model at another quantization (drops exact GGUF byte counts)."""
        if quant not in BITS_PER_WEIGHT:
            raise KeyError(f"unknown quant '{quant}'. Options: {sorted(BITS_PER_WEIGHT)}")
        return replace(self, quant=quant, gguf_layer_bytes=None,
                       gguf_head_bytes=None, gguf_embed_bytes=None)


MODELS = {
    "llama-3.2-1b": ModelSpec("Llama-3.2-1B", 16, 2048, 32, 8, 64, 8192, 128256, tied_embeddings=True),
    "llama-3.2-3b": ModelSpec("Llama-3.2-3B", 28, 3072, 24, 8, 128, 8192, 128256, tied_embeddings=True),
    "llama-3.1-8b": ModelSpec("Llama-3.1-8B", 32, 4096, 32, 8, 128, 14336, 128256),
    "llama-3.1-70b": ModelSpec("Llama-3.1-70B", 80, 8192, 64, 8, 128, 28672, 128256),
}


def get_model(key: str, quant: str | None = None) -> ModelSpec:
    try:
        m = MODELS[key]
    except KeyError:
        raise KeyError(f"unknown model '{key}'. Options: {sorted(MODELS)}") from None
    return m.with_quant(quant) if quant and quant != m.quant else m


def load_gguf(path: str, name: str | None = None) -> ModelSpec:
    """Build a ModelSpec from a GGUF file, using its exact tensor byte sizes."""
    from gguf import GGUFReader

    r = GGUFReader(path)

    def field(key):
        f = r.fields[key]
        return f.parts[f.data[0]].tolist()[0]

    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    n_heads = field(f"{arch}.attention.head_count")
    d_model = field(f"{arch}.embedding_length")
    layer = head = embed = 0
    vocab = None
    for t in r.tensors:
        if t.name.startswith("blk."):
            layer += t.n_bytes
        elif t.name == "output.weight":
            head += t.n_bytes
        elif t.name == "token_embd.weight":
            embed += t.n_bytes
            vocab = int(max(t.shape))
    tied = head == 0
    if tied:  # LM head reuses the embedding table, so it is read every step
        head, embed = embed, 0
    return ModelSpec(
        name=name or bytes(r.fields["general.name"].parts[-1]).decode(),
        n_layers=field(f"{arch}.block_count"),
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=field(f"{arch}.attention.head_count_kv"),
        head_dim=d_model // n_heads,
        d_ff=field(f"{arch}.feed_forward_length"),
        vocab=vocab,
        tied_embeddings=tied,
        gguf_layer_bytes=layer,
        gguf_head_bytes=head,
        gguf_embed_bytes=embed,
    )

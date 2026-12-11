import torch
import torch.nn as nn
import math
from einops import rearrange

from .nn_utils import softmax


class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        std = (2.0 / (in_features + out_features)) ** 0.5
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...i, oi -> ...o", x, self.weight)


class Embedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim), **factory_kwargs))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.eps = eps
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.ones(d_model, **factory_kwargs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        origin_dtype = x.dtype
        x_float = x.to(torch.float32)
        x_norm = x_float / (x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
        result = x_norm.to(origin_dtype) * self.weight
        return result


def silu_fn(in_features):
    return in_features * torch.sigmoid(in_features)


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        factory_kwargs = {"device": device, "dtype": dtype}
        self.w1 = Linear(d_model, d_ff, **factory_kwargs)
        self.w3 = Linear(d_model, d_ff, **factory_kwargs)
        self.w2 = Linear(d_ff, d_model, **factory_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = silu_fn(self.w1(x))
        signal = self.w3(x)
        return self.w2(gate * signal)


class SiLUFeedForward(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.w1 = Linear(d_model, d_ff, **factory_kwargs)
        self.w2 = Linear(d_ff, d_model, **factory_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu_fn(self.w1(x)))


class RoPE(nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.d_k = d_k
        powers = torch.arange(0, d_k, 2, device=device).float() / d_k
        freqs = 1.0 / (theta**powers)
        t = torch.arange(max_seq_len, device=device).float()
        freqs_matrix = torch.outer(t, freqs)
        self.register_buffer("cos_cached", freqs_matrix.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs_matrix.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos_cached[token_positions]
        sin = self.sin_cached[token_positions]
        if x.ndim > cos.ndim and cos.ndim >= 3:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        output = torch.empty_like(x)
        output[..., 0::2] = x_even * cos - x_odd * sin
        output[..., 1::2] = x_even * sin + x_odd * cos

        return output


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor = None,
) -> torch.Tensor:
    d_k = Q.size(-1)
    scores = torch.einsum("...nk, ...mk -> ...nm", Q, K) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = softmax(scores, dim=-1)
    output = torch.einsum("...nm, ...mk -> ...nk", probs, V)
    return output


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len=None,
        theta=None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        factory_kwargs = {"device": device, "dtype": dtype}
        self.q_proj = Linear(d_model, d_model, **factory_kwargs)
        self.k_proj = Linear(d_model, d_model, **factory_kwargs)
        self.v_proj = Linear(d_model, d_model, **factory_kwargs)
        self.output_proj = Linear(d_model, d_model, **factory_kwargs)

        if theta is not None and max_seq_len is not None:
            self.rope = RoPE(theta, self.d_k, max_seq_len, device=device)
        else:
            self.rope = None

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor = None,
    ) -> torch.Tensor:
        b, s, d = x.shape
        q = rearrange(self.q_proj(x), "... s (h d) -> ... h s d", h=self.num_heads)
        k = rearrange(self.k_proj(x), "... s (h d) -> ... h s d", h=self.num_heads)
        v = rearrange(self.v_proj(x), "... s (h d) -> ... h s d", h=self.num_heads)

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(s, device=x.device).expand(b, s)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        mask = torch.tril(torch.ones(s, s, device=x.device, dtype=torch.bool))
        attn_out = scaled_dot_product_attention(q, k, v, mask)
        attn_out = rearrange(attn_out, "... h s d -> ... s (h d)")
        return self.output_proj(attn_out)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: str = "rmsnorm",
        block_order: str = "pre_norm",
        use_rope: bool = True,
        ffn_type: str = "swiglu",
        silu_d_ff: int | None = None,
    ):
        super().__init__()
        if norm_type not in {"rmsnorm", "none"}:
            raise ValueError(f"Unknown norm_type: {norm_type}")
        if block_order not in {"pre_norm", "post_norm"}:
            raise ValueError(f"Unknown block_order: {block_order}")
        if ffn_type not in {"swiglu", "silu"}:
            raise ValueError(f"Unknown ffn_type: {ffn_type}")

        factory_kwargs = {"device": device, "dtype": dtype}
        self.block_order = block_order
        self.attn = CausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            max_seq_len=max_seq_len if use_rope else None,
            theta=theta if use_rope else None,
            **factory_kwargs,
        )
        norm_cls = RMSNorm if norm_type == "rmsnorm" else nn.Identity
        self.ln1 = norm_cls(d_model, **factory_kwargs) if norm_type == "rmsnorm" else norm_cls()
        self.ln2 = norm_cls(d_model, **factory_kwargs) if norm_type == "rmsnorm" else norm_cls()
        if ffn_type == "swiglu":
            self.ffn = SwiGLU(d_model, d_ff, **factory_kwargs)
        else:
            self.ffn = SiLUFeedForward(d_model, silu_d_ff or 4 * d_model, **factory_kwargs)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor = None) -> torch.Tensor:
        if self.block_order == "pre_norm":
            x = x + self.attn(self.ln1(x), token_positions=token_positions)
            x = x + self.ffn(self.ln2(x))
            return x

        x = self.ln1(x + self.attn(x, token_positions=token_positions))
        x = self.ln2(x + self.ffn(x))
        return x


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: str = "rmsnorm",
        block_order: str = "pre_norm",
        positional_encoding: str = "rope",
        ffn_type: str = "swiglu",
        silu_d_ff: int | None = None,
    ):
        super().__init__()
        if positional_encoding not in {"rope", "none"}:
            raise ValueError(f"Unknown positional_encoding: {positional_encoding}")
        self.max_seq_len = max_seq_len
        self.context_length = max_seq_len
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    num_heads,
                    d_ff,
                    max_seq_len,
                    rope_theta,
                    device=device,
                    dtype=dtype,
                    norm_type=norm_type,
                    block_order=block_order,
                    use_rope=positional_encoding == "rope",
                    ffn_type=ffn_type,
                    silu_d_ff=silu_d_ff,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = (
            RMSNorm(d_model, device=device, dtype=dtype) if norm_type == "rmsnorm" else nn.Identity()
        )
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        b, s = token_ids.shape
        token_positions = torch.arange(s, device=token_ids.device).unsqueeze(0).expand(b, s)
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x, token_positions=token_positions)
        x = self.ln_final(x)
        return self.lm_head(x)

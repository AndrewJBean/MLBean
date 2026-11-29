from typing import Optional, Tuple
import os
import math

import torch

from MLBean.configs.config_base import UnionLikeConfig, BaseConfig
from matplotlib import pyplot as plt


class SinusoidalPositionalEncodingConfig(BaseConfig):
  """
  Config for the sinusoidal positional encoding.
  """

  relative_freq_spacing: float
  base_freq: float = 1.0
  random_offset: bool = False


class PositionalEncodingConfig(UnionLikeConfig):
  """
  Config for the positional encoding.
  """

  sinusoidal: Optional[SinusoidalPositionalEncodingConfig] = None
  identity: bool = False


class SinusoidalPositionalEncoding(torch.nn.Module):
  """
  Sinusoidal positional encoding.
  """

  def __init__(self, config: SinusoidalPositionalEncodingConfig):
    super().__init__()
    self.config = config
    if self.config.relative_freq_spacing <= 1.0:
      raise ValueError("Relative frequency spacing must be greater than 1")

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    x: (batch_size, num_tokens, token_dim)
    """
    dev = x.device
    num_tokens = x.size(dim=1)
    token_dim = x.size(dim=2)

    freqs = self.config.base_freq * torch.pow(
      self.config.relative_freq_spacing, -torch.arange(0, token_dim // 2, device=dev, dtype=x.dtype)
    )
    freqs = freqs.unsqueeze(0)
    pos = torch.arange(num_tokens, device=dev, dtype=x.dtype).unsqueeze(1)
    pos = pos * freqs
    # random 0 to 2pi scalar offset
    if self.config.random_offset and self.training:
      offset = torch.rand(1, device=dev, dtype=x.dtype) * 2 * math.pi
      pos = pos + offset
    enc = torch.cat([torch.sin(pos), torch.cos(pos)], dim=-1).unsqueeze(0)
    return x + enc


class IdentityPositionalEncoding(torch.nn.Module):
  """
  Identity positional encoding.
  """

  def __init__(self):
    super().__init__()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x


class PositionalEncoding(torch.nn.Module):
  """
  Positional encoding.
  """

  def __init__(self, config: PositionalEncodingConfig):
    super().__init__()
    if config.sinusoidal:
      self.pos_enc = SinusoidalPositionalEncoding(config.sinusoidal)
    elif config.identity:
      self.pos_enc = IdentityPositionalEncoding()
    else:
      raise ValueError("Unknown positional encoding config")

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.pos_enc(x)


class MultiHeadAttentionConfig(BaseConfig):
  """
  Config for the multi-head attention.

  dims would be configured at a higher level.
  """

  num_heads: int
  dropout: float = 0.0
  bias: bool = True
  add_bias_kv: bool = False
  add_zero_attn: bool = False
  kdim: Optional[int] = None
  vdim: Optional[int] = None


class MultiHeadAttention(torch.nn.MultiheadAttention):
  """
  Multi-head attention.
  """

  def __init__(self, config: MultiHeadAttentionConfig, dims: int):
    super().__init__(
      embed_dim=dims,
      num_heads=config.num_heads,
      dropout=config.dropout,
      bias=config.bias,
      add_bias_kv=config.add_bias_kv,
      add_zero_attn=config.add_zero_attn,
      kdim=config.kdim if config.kdim is not None else dims,
      vdim=config.vdim if config.vdim is not None else dims,
      batch_first=True,
    )


class MultiHeadAttentionKarpathy(torch.nn.Module):
  """
  Multi-head attention from minGPT by Karpathy.
  """

  def __init__(self, config: MultiHeadAttentionConfig, dims: int):
    super().__init__()
    assert dims % config.num_heads == 0
    # key, query, value projections for all heads, but in a batch
    self.c_attn = torch.nn.Linear(dims, 3 * dims)
    # output projection
    self.c_proj = torch.nn.Linear(dims, dims)
    # regularization
    self.attn_dropout = torch.nn.Dropout(config.dropout)
    self.resid_dropout = torch.nn.Dropout(config.dropout)
    self.n_head = config.num_heads
    self.n_embd = dims

  def forward(self, value, **kwargs):
    x = value
    B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)

    # calculate query, key, values for all heads in batch and move head forward to be the batch dim
    q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
    k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
    q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
    v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

    y = torch.nn.functional.scaled_dot_product_attention(
      q,
      k,
      v,
      dropout_p=self.attn_dropout.p if self.training else 0.0,
      is_causal=True,
    )
    y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all head outputs side by side

    # output projection
    y = self.resid_dropout(self.c_proj(y))
    return y, None


class RotaryAttentionConfig(BaseConfig):
  """
  Config for the rotary attention.

  project keys, queries to kdim
  project values to vdim
  apply RoPE (base rope_theta) then scaled_dot_product_attention
  concat heads and project to embedding_dims
  """

  num_heads: int
  dropout: float = 0.0
  kdim: Optional[int] = None
  vdim: Optional[int] = None
  rope_theta: float = 10000.0
  rope_max_seq_len: int = 2048


class RotaryEmbedding(torch.nn.Module):
  """
  Standard RoPE with cached cos/sin tables (GPT-NeoX / Llama half-rotation layout).
  """

  def __init__(self, head_dim: int, theta: float = 10000.0, max_seq_len: int = 2048):
    super().__init__()
    if head_dim % 2 != 0:
      raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
    inv_freq = 1.0 / (
      theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    self.register_buffer("inv_freq", inv_freq, persistent=False)
    self._seq_len_cached = 0
    self._build_cache(max_seq_len)

  def _build_cache(self, seq_len: int):
    t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
    # (T, head_dim/2)
    freqs = torch.outer(t, self.inv_freq)
    self.register_buffer("cos_cached", freqs.cos(), persistent=False)
    self.register_buffer("sin_cached", freqs.sin(), persistent=False)
    self._seq_len_cached = seq_len

  def forward(self, seq_len: int, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    if seq_len > self._seq_len_cached:
      self._build_cache(seq_len)
    return (
      self.sin_cached[:seq_len].to(dtype=dtype),
      self.cos_cached[:seq_len].to(dtype=dtype),
    )


def rotary_encode(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
  """Apply RoPE with half-rotation: rotate first/second halves of the head dim."""
  d = x.size(-1) // 2
  x_hi = x[..., :d]
  x_lo = x[..., d:]
  # sin/cos: (T, d) -> broadcast over (B, nh, T, d)
  y_lo = x_lo * cos + x_hi * sin
  y_hi = x_hi * cos - x_lo * sin
  return torch.cat([y_lo, y_hi], dim=-1)


class RotaryAttention(torch.nn.Module):
  """
  Rotary attention.
  """

  def __init__(self, config: RotaryAttentionConfig, dims: int):
    super().__init__()
    self.config = config
    self.dims = dims
    self.num_heads = config.num_heads

    if config.kdim:
      self.kdim = config.kdim
    else:
      assert self.dims % self.num_heads == 0
      self.kdim = self.dims // self.num_heads

    if config.vdim:
      self.vdim = config.vdim
    else:
      assert self.dims % self.num_heads == 0
      self.vdim = self.dims // self.num_heads

    self.rope = RotaryEmbedding(
      head_dim=self.kdim,
      theta=config.rope_theta,
      max_seq_len=config.rope_max_seq_len,
    )
    self.in_proj = torch.nn.Linear(dims, (2 * self.kdim + self.vdim) * self.num_heads)
    self.out_proj = torch.nn.Linear(self.num_heads * self.vdim, dims)
    self.attn_dropout = torch.nn.Dropout(config.dropout)
    self.resid_dropout = torch.nn.Dropout(config.dropout)

  def forward(self, x):
    B, T, _ = x.size()  # batch size, sequence length, embedding dimensionality
    proj = self.in_proj(x)
    idx1, idx2 = self.kdim * self.num_heads, self.kdim * self.num_heads * 2
    # (bsz, T, kdim * nheads)
    q = proj[..., :idx1]
    # (bsz, T, kdim * nheads)
    k = proj[..., idx1:idx2]
    # (bsz, T, vdim * nheads)
    v = proj[..., idx2:]

    q = q.view(B, T, self.num_heads, self.kdim).transpose(1, 2)  # (B, nh, T, kdim)
    k = k.view(B, T, self.num_heads, self.kdim).transpose(1, 2)  # (B, nh, T, kdim)
    v = v.view(B, T, self.num_heads, self.vdim).transpose(1, 2)  # (B, nh, T, vdim)

    sin, cos = self.rope(T, dtype=q.dtype)
    q = rotary_encode(q, sin, cos)
    k = rotary_encode(k, sin, cos)

    y = torch.nn.functional.scaled_dot_product_attention(
      q,
      k,
      v,
      dropout_p=self.attn_dropout.p if self.training else 0.0,
      is_causal=True,
    )
    # (B, nh, T, vdim) -> (B, T, nh, vdim) -> (B, T, nh * vdim)
    y = y.transpose(1, 2).contiguous().view(B, T, -1)

    # output projection
    y = self.resid_dropout(self.out_proj(y))
    return y


class MLPConfig(BaseConfig):
  """
  Config for the multi-layer perceptron.
  """

  layer_dims: list[int]
  output_activation: bool = False


class SwiGLUConfig(BaseConfig):
  """
  Config for a SwiGLU feed-forward block.

  hidden_dims is the inner width (typically ~8/3 of the model dim so parameter
  count roughly matches a 4x-wide GELU MLP).
  """

  hidden_dims: int


class FFNConfig(UnionLikeConfig):
  """
  Feed-forward block config. Exactly one of mlp / swiglu must be set.
  """

  mlp: Optional[MLPConfig] = None
  swiglu: Optional[SwiGLUConfig] = None


class MLP(torch.nn.Module):
  """
  Multi-layer perceptron.
  """

  def __init__(self, config: MLPConfig, dims: int):
    super().__init__()
    layers = []
    for i, (in_dim, out_dim) in enumerate(zip([dims] + config.layer_dims[:-1], config.layer_dims)):
      layers.append(torch.nn.Linear(in_dim, out_dim))
      if i < len(config.layer_dims) - 1 or config.output_activation:
        layers.append(torch.nn.ReLU())
    self.mlp = torch.nn.Sequential(*layers)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    x can have any shape (*, input_dims).
    output will be (*, output_dims).
    for language models, x would be (batch_size, num_tokens, dims).
    """

    return self.mlp(x)


class SwiGLU(torch.nn.Module):
  """
  SwiGLU feed-forward: down(silu(gate(x)) * up(x)).
  """

  def __init__(self, config: SwiGLUConfig, dims: int):
    super().__init__()
    hidden = config.hidden_dims
    self.w_gate_up = torch.nn.Linear(dims, 2 * hidden, bias=False)
    self.w_down = torch.nn.Linear(hidden, dims, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    gate, up = self.w_gate_up(x).chunk(2, dim=-1)
    return self.w_down(torch.nn.functional.silu(gate) * up)


class FFN(torch.nn.Module):
  """
  Feed-forward block selected by FFNConfig.
  """

  def __init__(self, config: FFNConfig, dims: int):
    super().__init__()
    if config.mlp is not None:
      self.ffn: torch.nn.Module = MLP(config.mlp, dims)
    elif config.swiglu is not None:
      self.ffn = SwiGLU(config.swiglu, dims)
    else:
      raise ValueError("FFNConfig must set either mlp or swiglu")

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.ffn(x)


class RotaryEncoderBlockConfig(BaseConfig):
  """
  Config for the rotary encoder block.
  """

  attention: RotaryAttentionConfig
  ffn: FFNConfig


class RotaryEncoderBlock(torch.nn.Module):
  """
  Pre-norm encoder block with rotary attention and RMSNorm.
  """

  def __init__(self, config: RotaryEncoderBlockConfig, dims: int):
    super().__init__()
    self.attention = RotaryAttention(config.attention, dims)
    self.ffn = FFN(config.ffn, dims)
    self.norm1 = torch.nn.RMSNorm(dims)
    self.norm2 = torch.nn.RMSNorm(dims)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    x: (batch_size, num_tokens, dims)
    """
    x = x + self.attention(self.norm1(x))
    x = x + self.ffn(self.norm2(x))
    return x


class EncoderBlockConfig(BaseConfig):
  """
  Config for the encoder block.
  """

  multi_head_attention: MultiHeadAttentionConfig
  ffn: FFNConfig


class EncoderBlock(torch.nn.Module):
  """
  Pre-norm encoder block with RMSNorm.

  Input is (batch_size, num_tokens, dims)
  """

  def __init__(self, config: EncoderBlockConfig, dims: int):
    super().__init__()
    self.multi_head_attention = MultiHeadAttention(config.multi_head_attention, dims)
    self.ffn = FFN(config.ffn, dims)
    self.norm1 = torch.nn.RMSNorm(dims)
    self.norm2 = torch.nn.RMSNorm(dims)

  def forward(
    self,
    x: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
  ) -> torch.Tensor:
    """
    x: (batch_size, num_tokens, dims)
    """
    h = self.norm1(x)
    attn_output, _ = self.multi_head_attention(
      query=h,
      key=h,
      value=h,
      key_padding_mask=key_padding_mask,
      attn_mask=attn_mask,
      is_causal=is_causal,
    )
    x = x + attn_output
    x = x + self.ffn(self.norm2(x))
    return x


class AutoregressiveTransformerConfig(BaseConfig):
  """
  Config for the autoregressive transformer encoder.

  input embedding
  positional encoding
  encoder blocks
  output projection
  softmax
  """

  embedding_dims: int
  positional_encoding: PositionalEncodingConfig
  encoder_block: EncoderBlockConfig
  num_layers: int


class AutoregressiveTransformer(torch.nn.Module):
  """
  Autoregressive transformer decoder.
  """

  def __init__(
    self, config: AutoregressiveTransformerConfig, vocab_size: int, pad_token: Optional[int] = None
  ):
    super().__init__()
    self.pad_token = pad_token
    self.embedding = torch.nn.Embedding(vocab_size, config.embedding_dims)
    self.positional_encoding = PositionalEncoding(config.positional_encoding)
    self.encoder_blocks = torch.nn.ModuleList(
      [EncoderBlock(config.encoder_block, config.embedding_dims) for _ in range(config.num_layers)]
    )
    self.final_norm = torch.nn.RMSNorm(config.embedding_dims)
    self.output_projection = torch.nn.Linear(config.embedding_dims, vocab_size)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    causal autoregressive transformer encoder.
    x: (batch_size, num_tokens) of integers
    output: (batch_size, num_tokens, vocab_size)
    """
    # mask out the padding tokens
    if self.pad_token is not None:
      key_padding_mask = torch.where(x == self.pad_token, float("-inf"), 0.0)
    else:
      key_padding_mask = None
    # (batch_size, num_tokens, embedding_dims)
    x = self.embedding(x)
    x = self.positional_encoding(x)
    # nn.MultiheadAttention still wants an explicit causal mask with the is_causal hint.
    attn_mask = torch.nn.Transformer.generate_square_subsequent_mask(
      x.size(1), device=x.device, dtype=x.dtype
    )
    for encoder_block in self.encoder_blocks:
      x = encoder_block(
        x, key_padding_mask=key_padding_mask, attn_mask=attn_mask, is_causal=True
      )
    x = self.output_projection(self.final_norm(x))
    return x


class RotaryTransformerConfig(BaseConfig):
  """
  Config for the rotary autoregressive transformer encoder.

  input embedding
  rotary encoder blocks
  output projection
  softmax
  """

  embedding_dims: int
  encoder_block: RotaryEncoderBlockConfig
  num_layers: int


class RotaryTransformer(torch.nn.Module):
  """
  Rotary autoregressive transformer decoder.
  """

  def __init__(self, config: RotaryTransformerConfig, vocab_size: int):
    super().__init__()
    self.embedding = torch.nn.Embedding(vocab_size, config.embedding_dims)
    self.encoder_blocks = torch.nn.ModuleList(
      [
        RotaryEncoderBlock(config.encoder_block, config.embedding_dims)
        for _ in range(config.num_layers)
      ]
    )
    self.final_norm = torch.nn.RMSNorm(config.embedding_dims)
    self.output_projection = torch.nn.Linear(config.embedding_dims, vocab_size)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    causal autoregressive transformer encoder.
    x: (batch_size, num_tokens) of integers
    output: (batch_size, num_tokens, vocab_size)
    """
    # (batch_size, num_tokens, embedding_dims)
    x = self.embedding(x)
    for encoder_block in self.encoder_blocks:
      x = encoder_block(x)
    x = self.output_projection(self.final_norm(x))
    return x


if __name__ == "__main__":
  config = PositionalEncodingConfig(
    sinusoidal=SinusoidalPositionalEncodingConfig(
      relative_freq_spacing=1.2,
      base_freq=1.0,
    )
  )
  print(config.json_dumps(indent=None))
  config.json_dump("pos_enc.zip")
  config2 = PositionalEncodingConfig.json_load("pos_enc.zip")
  assert config == config2
  print(config2.json_dumps(indent=None))

  config.json_dump("pos_enc.json")
  config3 = PositionalEncodingConfig.json_load("pos_enc.json")
  assert config == config3
  print(config3.json_dumps(indent=None))

  # delete the files
  os.remove("pos_enc.zip")
  os.remove("pos_enc.json")

  # test the positional encoding
  pos_enc = SinusoidalPositionalEncoding(config.sinusoidal)
  x = torch.randn(4, 1000, 128)
  y = pos_enc(x)
  enc = (y - x)[0, :, :].detach().cpu().numpy()
  plt.imshow(enc, aspect="auto")
  plt.colorbar()
  plt.show()

  pos_enc2 = PositionalEncoding(config)
  y2 = pos_enc2(x)
  assert torch.allclose(y, y2)

from typing import List, Literal, Optional

import torch

from MLBean.configs.config_base import BaseConfig, UnionLikeConfig
from MLBean.modules.transformer_modules import (
  RotaryEncoderBlockConfig,
  RotaryEncoderBlock,
)


class DampConfig(BaseConfig):
  """Constant convex mix: s ← beta * new + (1 - beta) * s."""

  beta: float = 0.5


class GateConfig(BaseConfig):
  """Learned mix via sigmoid(param): scalar or per-channel."""

  per_channel: bool = False


class UpdateConfig(UnionLikeConfig):
  """How the loop state is mixed with the previous state after the body."""

  damp: Optional[DampConfig] = None
  gate: Optional[GateConfig] = None


class GatedCombineConfig(BaseConfig):
  """
  Content-dependent convex mix of state and evidence:
    g = σ(Linear([s; e]));  h = g ⊙ s + (1 - g) ⊙ e
  """

  per_channel: bool = True


class ReinjectConfig(BaseConfig):
  """
  Keep a frozen evidence stream e and reinject it each loop.

  combine:
    add:    body(s + e)
    concat: body(proj(cat(s, e)))
    gated:  body(g⊙s + (1-g)⊙e) with g = σ(Linear([s; e]))
  update:
    None: s ← body(...)
    damp / gate: mix body output with previous s
  """

  combine: Literal["add", "concat", "gated"] = "add"
  gated: Optional[GatedCombineConfig] = None
  update: Optional[UpdateConfig] = None


class LoopedTransformerConfig(BaseConfig):
  """
  Configuration for the Looped Transformer.

  Args:
    embedding_dims: The dimension of the input embeddings.
    encoder_block: The configuration for the encoder block.
    input_layers: The number of input layers.
    loop_layers: The number of layers in the shared loop body.
    output_layers: The number of output layers.
    num_loops: How many times to run the loop body.
    reinject: Optional evidence reinjection (None = single-stream loop).
  """

  embedding_dims: int
  encoder_block: RotaryEncoderBlockConfig
  input_layers: int
  loop_layers: int
  output_layers: int
  num_loops: int
  reinject: Optional[ReinjectConfig] = None


class StateUpdate(torch.nn.Module):
  """Mixes the loop-body output with the previous state."""

  def __init__(self, config: Optional[UpdateConfig], dims: int):
    super().__init__()
    self.config = config
    self.logit_beta: Optional[torch.nn.Parameter] = None
    if config is not None and config.gate is not None:
      shape = (dims,) if config.gate.per_channel else ()
      self.logit_beta = torch.nn.Parameter(torch.zeros(shape))

  def forward(self, new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
    if self.config is None:
      return new
    if self.config.damp is not None:
      beta = self.config.damp.beta
      return beta * new + (1.0 - beta) * old
    if self.config.gate is not None:
      assert self.logit_beta is not None
      beta = torch.sigmoid(self.logit_beta)
      # beta shape () or (dims,) broadcasts over (B, T, dims)
      return beta * new + (1.0 - beta) * old
    raise ValueError("UpdateConfig must set damp or gate")


class GatedCombine(torch.nn.Module):
  """h = g ⊙ s + (1 - g) ⊙ e with g = σ(Linear([s; e]))."""

  def __init__(self, dims: int, config: GatedCombineConfig):
    super().__init__()
    out_dims = dims if config.per_channel else 1
    self.proj = torch.nn.Linear(2 * dims, out_dims)

  def forward(self, state: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
    g = torch.sigmoid(self.proj(torch.cat([state, evidence], dim=-1)))
    return g * state + (1.0 - g) * evidence


class LoopedTransformer(torch.nn.Module):
  """
  Looped Transformer model.

  With reinject=None, a single stream is updated by the shared loop body.
  With reinject set, input_blocks produce frozen evidence e; each loop reads e
  (add, concat, or gated mix) and optionally damps/gates the state update.
  """

  def __init__(self, config: LoopedTransformerConfig, vocab_size: int):
    super().__init__()
    self.embedding = torch.nn.Embedding(vocab_size, config.embedding_dims)
    self.num_loops = config.num_loops
    self.reinject = config.reinject
    self.input_encoder_blocks = torch.nn.Sequential(
      *[
        RotaryEncoderBlock(config.encoder_block, config.embedding_dims)
        for _ in range(config.input_layers)
      ]
    )
    self.loop_encoder_blocks = torch.nn.ModuleList(
      [
        RotaryEncoderBlock(config.encoder_block, config.embedding_dims)
        for _ in range(config.loop_layers)
      ]
    )
    self.output_encoder_blocks = torch.nn.Sequential(
      *[
        RotaryEncoderBlock(config.encoder_block, config.embedding_dims)
        for _ in range(config.output_layers)
      ]
    )
    self.output_projection = torch.nn.Linear(config.embedding_dims, vocab_size)

    self.concat_proj: Optional[torch.nn.Linear] = None
    self.gated_combine: Optional[GatedCombine] = None
    self.state_update: Optional[StateUpdate] = None
    if self.reinject is not None:
      if self.reinject.combine == "concat":
        self.concat_proj = torch.nn.Linear(
          2 * config.embedding_dims, config.embedding_dims
        )
      elif self.reinject.combine == "gated":
        gated_cfg = self.reinject.gated or GatedCombineConfig()
        self.gated_combine = GatedCombine(config.embedding_dims, gated_cfg)
      self.state_update = StateUpdate(self.reinject.update, config.embedding_dims)

  def _loop_body(self, h: torch.Tensor) -> torch.Tensor:
    for encoder_block in self.loop_encoder_blocks:
      h = encoder_block(h)
    return h

  def _combine(self, evidence: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    assert self.reinject is not None
    if self.reinject.combine == "add":
      return state + evidence
    if self.reinject.combine == "concat":
      assert self.concat_proj is not None
      return self.concat_proj(torch.cat([state, evidence], dim=-1))
    if self.reinject.combine == "gated":
      assert self.gated_combine is not None
      return self.gated_combine(state, evidence)
    raise ValueError(f"Unknown combine mode: {self.reinject.combine}")

  def _apply_update(self, new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
    if self.state_update is None:
      return new
    return self.state_update(new, old)

  def forward(self, x: torch.Tensor) -> torch.Tensor | List[torch.Tensor]:
    """
    Forward pass of the model.

    Args:
      x: The input tensor, shape (batch_size, num_tokens).

    Returns:
      The output tensor, shape (batch_size, num_tokens, vocab_size).
    """
    x = self.embedding(x)  # => (batch_size, num_tokens, embedding_dims)
    x = self.input_encoder_blocks(x)  # => (batch_size, num_tokens, embedding_dims)

    if self.reinject is None:
      # Single-stream loop (legacy behavior).
      loop_layer_states = [x]
      for _ in range(self.num_loops):
        x = self._loop_body(x)
        loop_layer_states.append(x)
    else:
      # Frozen evidence e; state s is updated each loop.
      evidence = x
      state = evidence
      loop_layer_states = [state]
      for _ in range(self.num_loops):
        new_state = self._loop_body(self._combine(evidence, state))
        state = self._apply_update(new_state, state)
        loop_layer_states.append(state)

    # Shared readout for deep supervision and eval: output blocks then unembed.
    def read_out(state: torch.Tensor) -> torch.Tensor:
      return self.output_projection(self.output_encoder_blocks(state))

    # each output has shape (batch_size, num_tokens, vocab_size)
    if self.training:
      return [read_out(state) for state in loop_layer_states]
    # just return the last if not training
    return read_out(loop_layer_states[-1])

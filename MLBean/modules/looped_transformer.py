from typing import List

import torch

from MLBean.configs.config_base import BaseConfig
from MLBean.modules.transformer_modules import (
  RotaryEncoderBlockConfig,
  RotaryEncoderBlock,
)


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
  """

  embedding_dims: int
  encoder_block: RotaryEncoderBlockConfig
  input_layers: int
  loop_layers: int
  output_layers: int
  num_loops: int


class LoopedTransformer(torch.nn.Module):
  """
  Looped Transformer model.
  """

  def __init__(self, config: LoopedTransformerConfig, vocab_size: int):
    super().__init__()
    self.embedding = torch.nn.Embedding(vocab_size, config.embedding_dims)
    self.num_loops = config.num_loops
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
    # len of loop_layer_states will be num_loops + 1
    loop_layer_states = [x]
    for _ in range(self.num_loops):
      for encoder_block in self.loop_encoder_blocks:
        x = encoder_block(x)
      loop_layer_states.append(x)

    # Shared readout for deep supervision and eval: output blocks then unembed.
    def read_out(state: torch.Tensor) -> torch.Tensor:
      return self.output_projection(self.output_encoder_blocks(state))

    # each output has shape (batch_size, num_tokens, vocab_size)
    if self.training:
      return [read_out(state) for state in loop_layer_states]
    # just return the last if not training
    return read_out(loop_layer_states[-1])

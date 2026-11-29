import unittest
import torch

from MLBean.modules.transformer_modules import (
  MLPConfig,
  SwiGLUConfig,
  FFNConfig,
  RotaryAttentionConfig,
  RotaryEncoderBlockConfig,
  RotaryTransformerConfig,
  RotaryTransformer,
  AutoregressiveTransformerConfig,
  SinusoidalPositionalEncodingConfig,
  PositionalEncodingConfig,
  MultiHeadAttentionConfig,
  EncoderBlockConfig,
  AutoregressiveTransformer,
)


class TestModules(unittest.TestCase):
  EMB_DIMS = 1024
  NUM_HEADS = 16
  NUM_LAYERS = 12
  VOCAB_SIZE = 1000
  BATCH_SHAPE = (4, 512)

  def get_rotary_config(self):
    return RotaryTransformerConfig(
      embedding_dims=self.EMB_DIMS,
      encoder_block=RotaryEncoderBlockConfig(
        attention=RotaryAttentionConfig(
          num_heads=self.NUM_HEADS,
          rope_theta=10000.0,
        ),
        ffn=FFNConfig(swiglu=SwiGLUConfig(hidden_dims=(8 * self.EMB_DIMS) // 3)),
      ),
      num_layers=self.NUM_LAYERS,
    )

  def test_rotary_config(self):
    config = self.get_rotary_config()
    self.assertEqual(config.embedding_dims, self.EMB_DIMS)
    self.assertEqual(config.encoder_block.attention.num_heads, self.NUM_HEADS)
    self.assertEqual(config.encoder_block.attention.rope_theta, 10000.0)
    self.assertEqual(config.encoder_block.ffn.which(), "swiglu")
    self.assertEqual(
      config.encoder_block.ffn.swiglu.hidden_dims, (8 * self.EMB_DIMS) // 3
    )
    self.assertEqual(config.num_layers, self.NUM_LAYERS)

  def test_rotary_model(self):
    config = self.get_rotary_config()
    m = RotaryTransformer(config=config, vocab_size=self.VOCAB_SIZE)
    self.assertTrue(isinstance(m, torch.nn.Module))

    fake_input = torch.randint(0, self.VOCAB_SIZE, self.BATCH_SHAPE)
    out = m(fake_input)
    self.assertEqual(out.shape, self.BATCH_SHAPE + (self.VOCAB_SIZE,))

  def get_transformer_config(self):
    return AutoregressiveTransformerConfig(
      embedding_dims=self.EMB_DIMS,
      positional_encoding=PositionalEncodingConfig(
        sinusoidal=SinusoidalPositionalEncodingConfig(
          relative_freq_spacing=1.2,
          base_freq=1.0,
        ),
      ),
      encoder_block=EncoderBlockConfig(
        multi_head_attention=MultiHeadAttentionConfig(num_heads=self.NUM_HEADS),
        ffn=FFNConfig(mlp=MLPConfig(layer_dims=[self.EMB_DIMS, self.EMB_DIMS])),
      ),
      num_layers=self.NUM_LAYERS,
    )

  def test_transformer_config(self):
    config = self.get_transformer_config()
    self.assertEqual(config.embedding_dims, self.EMB_DIMS)
    self.assertEqual(config.positional_encoding.sinusoidal.relative_freq_spacing, 1.2)
    self.assertEqual(config.positional_encoding.sinusoidal.base_freq, 1.0)
    self.assertEqual(config.encoder_block.multi_head_attention.num_heads, self.NUM_HEADS)
    self.assertEqual(config.encoder_block.ffn.which(), "mlp")
    self.assertEqual(
      config.encoder_block.ffn.mlp.layer_dims, [self.EMB_DIMS, self.EMB_DIMS]
    )
    self.assertEqual(config.num_layers, self.NUM_LAYERS)

  def test_transformer_model(self):
    config = self.get_transformer_config()
    m = AutoregressiveTransformer(config=config, vocab_size=self.VOCAB_SIZE)
    self.assertTrue(isinstance(m, torch.nn.Module))

    fake_input = torch.randint(0, self.VOCAB_SIZE, self.BATCH_SHAPE)
    out = m(fake_input)
    self.assertEqual(out.shape, self.BATCH_SHAPE + (self.VOCAB_SIZE,))

  def test_ffn_config_oneof(self):
    with self.assertRaises(ValueError):
      FFNConfig()
    with self.assertRaises(ValueError):
      FFNConfig(
        mlp=MLPConfig(layer_dims=[8]),
        swiglu=SwiGLUConfig(hidden_dims=16),
      )


if __name__ == "__main__":
  unittest.main()

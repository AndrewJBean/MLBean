import unittest

import torch

from MLBean.modules.looped_transformer import (
  LoopedTransformer,
  LoopedTransformerConfig,
  ReinjectConfig,
  UpdateConfig,
  DampConfig,
  GateConfig,
  GatedCombineConfig,
)
from MLBean.modules.transformer_modules import (
  RotaryEncoderBlockConfig,
  RotaryAttentionConfig,
  FFNConfig,
  MLPConfig,
)


def _small_config(**kwargs) -> LoopedTransformerConfig:
  dims = 32
  base = dict(
    embedding_dims=dims,
    encoder_block=RotaryEncoderBlockConfig(
      attention=RotaryAttentionConfig(num_heads=4, rope_theta=10000.0),
      ffn=FFNConfig(mlp=MLPConfig(layer_dims=[dims, dims])),
    ),
    input_layers=1,
    loop_layers=1,
    output_layers=1,
    num_loops=2,
    reinject=None,
  )
  base.update(kwargs)
  return LoopedTransformerConfig(**base)


class TestLoopedTransformer(unittest.TestCase):
  def test_no_reinject_shapes(self):
    m = LoopedTransformer(_small_config(), vocab_size=20)
    x = torch.randint(0, 20, (2, 8))
    m.train()
    outs = m(x)
    self.assertEqual(len(outs), 3)
    self.assertEqual(tuple(outs[0].shape), (2, 8, 20))
    m.eval()
    self.assertEqual(tuple(m(x).shape), (2, 8, 20))

  def test_reinject_add_damp_trains(self):
    cfg = _small_config(
      reinject=ReinjectConfig(
        combine="add",
        update=UpdateConfig(damp=DampConfig(beta=0.5)),
      )
    )
    m = LoopedTransformer(cfg, vocab_size=20)
    x = torch.randint(0, 20, (2, 8))
    m.train()
    loss = sum(o.sum() for o in m(x))
    loss.backward()
    self.assertTrue(any(p.grad is not None for p in m.parameters()))

  def test_reinject_concat_gate_trains(self):
    cfg = _small_config(
      reinject=ReinjectConfig(
        combine="concat",
        update=UpdateConfig(gate=GateConfig(per_channel=True)),
      )
    )
    m = LoopedTransformer(cfg, vocab_size=20)
    self.assertIsNotNone(m.concat_proj)
    self.assertIsNotNone(m.state_update.logit_beta)
    x = torch.randint(0, 20, (2, 8))
    m.train()
    loss = sum(o.sum() for o in m(x))
    loss.backward()
    self.assertIsNotNone(m.concat_proj.weight.grad)
    self.assertIsNotNone(m.state_update.logit_beta.grad)

  def test_reinject_gated_combine_trains(self):
    cfg = _small_config(
      reinject=ReinjectConfig(
        combine="gated",
        gated=GatedCombineConfig(per_channel=True),
        update=UpdateConfig(damp=DampConfig(beta=0.5)),
      )
    )
    m = LoopedTransformer(cfg, vocab_size=20)
    self.assertIsNotNone(m.gated_combine)
    x = torch.randint(0, 20, (2, 8))
    m.train()
    loss = sum(o.sum() for o in m(x))
    loss.backward()
    self.assertIsNotNone(m.gated_combine.proj.weight.grad)


if __name__ == "__main__":
  unittest.main()

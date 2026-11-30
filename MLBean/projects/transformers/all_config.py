from typing import Optional
import platform

from MLBean.configs.config_base import BaseConfig, UnionLikeConfig
from MLBean.data.dataset import DatasetConfig
from MLBean.modules.transformer_modules import (
  MLPConfig,
  SwiGLUConfig,
  FFNConfig,
  RotaryAttentionConfig,
  RotaryEncoderBlockConfig,
  RotaryTransformerConfig,
  AutoregressiveTransformerConfig,
  SinusoidalPositionalEncodingConfig,
  PositionalEncodingConfig,
  MultiHeadAttentionConfig,
  EncoderBlockConfig,
)
from MLBean.modules.looped_transformer import (
  LoopedTransformerConfig,
  ReinjectConfig,
  UpdateConfig,
  DampConfig,
  GatedCombineConfig,
)
from MLBean.training.optimizer import OptimizerConfig, AdamWConfig
from MLBean.training.trainer import TrainerConfig, CheckpointingConfig, EvalConfig


class ModelConfig(UnionLikeConfig):
  rotary: Optional[RotaryTransformerConfig] = None
  looped: Optional[LoopedTransformerConfig] = None
  basic: Optional[AutoregressiveTransformerConfig] = None


class AllConfig(BaseConfig):
  model: ModelConfig
  training: TrainerConfig
  optimizer: OptimizerConfig
  dataset_train: DatasetConfig
  dataset_eval: Optional[DatasetConfig] = None


def get_rotary_all_config() -> AllConfig:
  emb_dims = 1024
  num_heads = 16
  num_layers = 12
  return AllConfig(
    model=ModelConfig(
      rotary=RotaryTransformerConfig(
        embedding_dims=emb_dims,
        encoder_block=RotaryEncoderBlockConfig(
          attention=RotaryAttentionConfig(
            num_heads=num_heads,
            rope_theta=10000.0,
          ),
          ffn=FFNConfig(swiglu=SwiGLUConfig(hidden_dims=(8 * emb_dims) // 3)),
        ),
        num_layers=num_layers,
      )
    ),
    training=TrainerConfig(
      num_steps=1_000_000,
      log_interval=100,
      eval=EvalConfig(interval=500, steps=100),
      checkpointing=CheckpointingConfig(interval=1000) if platform.system() == "Darwin" else None,
    ),
    optimizer=OptimizerConfig(adamw=AdamWConfig(lr=0.00001)),
    dataset_train=DatasetConfig(
      batch_size=4,
      trunc_len=512,
      special_tokens_at_end=False,
    ),
  )


def get_looped_all_config() -> AllConfig:
  emb_dims = 1024
  num_heads = 16
  input_layers = 3
  loop_layers = 4
  output_layers = 3
  num_loops = 5
  return AllConfig(
    model=ModelConfig(
      looped=LoopedTransformerConfig(
        embedding_dims=emb_dims,
        encoder_block=RotaryEncoderBlockConfig(
          attention=RotaryAttentionConfig(
            num_heads=num_heads,
            rope_theta=10000.0,
          ),
          ffn=FFNConfig(swiglu=SwiGLUConfig(hidden_dims=(8 * emb_dims) // 3)),
        ),
        input_layers=input_layers,
        loop_layers=loop_layers,
        output_layers=output_layers,
        num_loops=num_loops,
      )
    ),
    training=TrainerConfig(
      num_steps=1_000_000,
      log_interval=5,
      eval=EvalConfig(interval=500, steps=100),
      checkpointing=CheckpointingConfig(interval=1000) if platform.system() == "Darwin" else None,
    ),
    optimizer=OptimizerConfig(adamw=AdamWConfig(lr=0.00001)),
    dataset_train=DatasetConfig(
      batch_size=4,
      trunc_len=512,
      special_tokens_at_end=False,
    ),
  )


def get_reinject_all_config() -> AllConfig:
  emb_dims = 1024
  num_heads = 16
  input_layers = 3
  loop_layers = 4
  output_layers = 3
  num_loops = 5
  return AllConfig(
    model=ModelConfig(
      looped=LoopedTransformerConfig(
        embedding_dims=emb_dims,
        encoder_block=RotaryEncoderBlockConfig(
          attention=RotaryAttentionConfig(
            num_heads=num_heads,
            rope_theta=10000.0,
          ),
          ffn=FFNConfig(swiglu=SwiGLUConfig(hidden_dims=(8 * emb_dims) // 3)),
        ),
        input_layers=input_layers,
        loop_layers=loop_layers,
        output_layers=output_layers,
        num_loops=num_loops,
        reinject=ReinjectConfig(
          combine="gated",
          gated=GatedCombineConfig(per_channel=True),
          update=UpdateConfig(damp=DampConfig(beta=0.5)),
        ),
      )
    ),
    training=TrainerConfig(
      num_steps=1_000_000,
      log_interval=5,
      eval=EvalConfig(interval=500, steps=100),
      checkpointing=CheckpointingConfig(interval=1000) if platform.system() == "Darwin" else None,
    ),
    optimizer=OptimizerConfig(adamw=AdamWConfig(lr=0.00001)),
    dataset_train=DatasetConfig(
      batch_size=4,
      trunc_len=512,
      special_tokens_at_end=False,
    ),
  )


def get_basic_transformer_all_config() -> AllConfig:
  emb_dims = 1024
  num_heads = 16
  num_layers = 12
  return AllConfig(
    model=ModelConfig(
      basic=AutoregressiveTransformerConfig(
        embedding_dims=emb_dims,
        positional_encoding=PositionalEncodingConfig(
          sinusoidal=SinusoidalPositionalEncodingConfig(
            relative_freq_spacing=1.2,
            base_freq=1.0,
          ),
        ),
        encoder_block=EncoderBlockConfig(
          multi_head_attention=MultiHeadAttentionConfig(num_heads=num_heads),
          ffn=FFNConfig(mlp=MLPConfig(layer_dims=[emb_dims, emb_dims])),
        ),
        num_layers=num_layers,
      ),
    ),
    training=TrainerConfig(
      num_steps=100000,
      log_interval=100,
      eval=EvalConfig(interval=500, steps=100),
      checkpointing=CheckpointingConfig(interval=1000) if platform.system() == "Darwin" else None,
    ),
    optimizer=OptimizerConfig(adamw=AdamWConfig(lr=0.00005)),
    dataset_train=DatasetConfig(batch_size=4, trunc_len=512),
  )

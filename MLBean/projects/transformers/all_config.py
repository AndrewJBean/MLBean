from absl import app, flags
from typing import Optional
import platform
import pathlib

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


DEFAULT_CONFIG_FILE = "all_config.json"

FLAGS = flags.FLAGS


def setup_flags():
  flags.DEFINE_string("dir", None, "The directory to load checkpoints from")
  flags.DEFINE_string(
    "model", "rotary", "The model to use: rotary, looped, reinject, or basic"
  )
  flags.mark_flag_as_required("dir")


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


def get_basic_all_config(model: str = "rotary") -> AllConfig:
  if model == "rotary":
    return get_rotary_all_config()
  elif model == "looped":
    return get_looped_all_config()
  elif model == "reinject":
    return get_reinject_all_config()
  elif model == "basic":
    return get_basic_transformer_all_config()
  else:
    raise ValueError(f"Unknown model: {model}")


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


def get_all_config(
  chkpt_dir: pathlib.Path, maybe_create: bool = False, model: str = "rotary"
) -> AllConfig:
  all_config = get_basic_all_config(model)
  config_path = chkpt_dir / DEFAULT_CONFIG_FILE
  if (config_path).exists():
    all_config = AllConfig.json_load(config_path)
    print(f"succesfully loaded config from {config_path}")
    return all_config
  elif maybe_create:
    all_config.json_dump(config_path)
    print(f"Saved config to {config_path}")
    return all_config
  else:
    raise ValueError(f"Config file not found in {chkpt_dir}")


def main(argv):
  chkpt_dir = pathlib.Path(FLAGS.dir)
  _ = get_all_config(chkpt_dir, maybe_create=True, model=FLAGS.model)


if __name__ == "__main__":
  setup_flags()
  app.run(main)

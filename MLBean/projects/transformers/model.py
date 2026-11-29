from MLBean.data.dataset import TextDataset
from MLBean.modules.model_and_loss import (
  ModelAndOffsetLoss,
  LoopedModelAndOffsetLoss,
  LossModelWrapper,
)
from MLBean.modules.transformer_modules import (
  RotaryTransformer,
  AutoregressiveTransformer,
)
from MLBean.modules.looped_transformer import LoopedTransformer

from MLBean.projects.transformers.all_config import AllConfig


def build_model_and_loss(config: AllConfig, dataset: TextDataset) -> LossModelWrapper:
  if config.model.rotary is not None:
    return ModelAndOffsetLoss(
      model=RotaryTransformer(
        config=config.model.rotary,
        vocab_size=dataset.vocab_size,
      ),
    )
  elif config.model.basic is not None:
    return ModelAndOffsetLoss(
      model=AutoregressiveTransformer(
        config=config.model.basic,
        vocab_size=dataset.vocab_size,
        pad_token=dataset.pad_token,
      ),
    )
  elif config.model.looped is not None:
    return LoopedModelAndOffsetLoss(
      model=LoopedTransformer(
        config=config.model.looped,
        vocab_size=dataset.vocab_size,
      ),
    )
  else:
    raise ValueError("Unsupported config.model")

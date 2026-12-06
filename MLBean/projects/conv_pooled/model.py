from MLBean.data.token_dataset import TokenDataset
from MLBean.modules.conv_pooled_transformer import ConvPooledTransformer
from MLBean.modules.model_and_loss import LossModelWrapper, ModelAndOffsetLoss
from MLBean.projects.conv_pooled.all_config import AllConfig


def build_model_and_loss(config: AllConfig, dataset: TokenDataset) -> LossModelWrapper:
  if config.model.conv_pooled_transformer is not None:
    model_cfg = config.model.conv_pooled_transformer
    return ModelAndOffsetLoss(
      model=ConvPooledTransformer(
        config=model_cfg,
        vocab_size=dataset.vocab_size,
      ),
      offset=model_cfg.input_conv_pool.group_size,
    )
  else:
    raise ValueError("Unsupported config.model")

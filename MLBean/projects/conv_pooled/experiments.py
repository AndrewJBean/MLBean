"""Named conv-pooled training recipes."""

from __future__ import annotations

from typing import Any, Dict

import torch

from MLBean.data.dataset import TextPredictionDataset
from MLBean.modules.model_and_loss import ModelAndLoss
from MLBean.projects.conv_pooled.all_config import AllConfig, get_basic_all_config
from MLBean.projects.conv_pooled.model import build_model_and_loss
from MLBean.training.experiment import Experiment
from MLBean.training.metrics import Loss, TopKAccuracy
from MLBean.training.optimizer import build_optimizer
from MLBean.training.trainer import TrainerConfig


class ConvPooled(Experiment):
  config: AllConfig

  def __init__(self, config: AllConfig):
    super().__init__(config)
    self.config = config

  @classmethod
  def get_default_config(cls) -> AllConfig:
    return get_basic_all_config()

  def build_dataset(self, start_step: int = 0) -> TextPredictionDataset:
    # TextPredictionDataset has no deterministic resume; start_step is ignored.
    del start_step
    return TextPredictionDataset.from_config(self.config.dataset_train)

  def build_objective(self, dataset: TextPredictionDataset) -> ModelAndLoss:
    return build_model_and_loss(self.config, dataset)

  def build_metrics(self) -> Dict[str, Any]:
    return dict(
      loss=Loss(),
      **{f"accuracy(k={k})": TopKAccuracy(k=k) for k in [1, 2, 3]},
    )

  def build_optimizer(self, params) -> torch.optim.Optimizer:
    return build_optimizer(params=params, config=self.config.optimizer)

  def get_trainer_config(self) -> TrainerConfig:
    return self.config.training

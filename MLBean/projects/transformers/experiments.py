"""Named transformer training recipes."""

from __future__ import annotations

from typing import Any, Dict

import torch

from MLBean.data.dataset import TextDataset
from MLBean.modules.model_and_loss import LossModelWrapper
from MLBean.projects.transformers.all_config import (
  AllConfig,
  get_basic_transformer_all_config,
  get_looped_all_config,
  get_reinject_all_config,
  get_rotary_all_config,
)
from MLBean.projects.transformers.model import build_model_and_loss
from MLBean.training.experiment import Experiment
from MLBean.training.metrics import Loss, TopKAccuracy
from MLBean.training.optimizer import build_optimizer
from MLBean.training.trainer import TrainerConfig


class TransformersExperiment(Experiment):
  """Shared builders for AllConfig-shaped transformer experiments."""

  config: AllConfig

  def __init__(self, config: AllConfig):
    super().__init__(config)
    self.config = config

  def build_dataset(self, start_step: int = 0) -> TextDataset:
    # TextDataset has no deterministic resume; start_step is ignored for now.
    del start_step
    return TextDataset.from_config(self.config.dataset_train)

  def build_objective(self, dataset: TextDataset) -> LossModelWrapper:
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


class Rotary(TransformersExperiment):
  @classmethod
  def get_default_config(cls) -> AllConfig:
    return get_rotary_all_config()


class Looped(TransformersExperiment):
  @classmethod
  def get_default_config(cls) -> AllConfig:
    return get_looped_all_config()


class Reinject(TransformersExperiment):
  @classmethod
  def get_default_config(cls) -> AllConfig:
    return get_reinject_all_config()


class Basic(TransformersExperiment):
  @classmethod
  def get_default_config(cls) -> AllConfig:
    return get_basic_transformer_all_config()

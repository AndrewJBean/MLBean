"""Experiment ABC: recipe contract for the shared train entrypoint."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import torch

from MLBean.configs.config_base import BaseConfig
from MLBean.modules.model_and_loss import LossModelWrapper
from MLBean.training.trainer import TrainerConfig


class Experiment(ABC):
  """
  Named training recipe. Holds resolved config as instance state.

  The shared entrypoint talks only to this ABC (+ TrainerConfig via
  get_trainer_config). Config shape is up to each experiment.
  """

  def __init__(self, config: BaseConfig):
    self.config = config

  @classmethod
  @abstractmethod
  def get_default_config(cls) -> BaseConfig:
    """Defaults used to start the resolve ladder (before run-dir JSON / CLI)."""

  @abstractmethod
  def build_dataset(self, start_step: int = 0) -> Any:
    """
    Train dataset (and optionally stash eval dataset on self if needed).

    ``start_step`` is the checkpoint step already completed (0 if none). Datasets
    that support deterministic resume (e.g. TokenDataset) should skip that many
    batches; others may ignore it.
    """

  @abstractmethod
  def build_objective(self, dataset: Any) -> LossModelWrapper:
    """Model + loss wrapper."""

  @abstractmethod
  def build_metrics(self) -> Dict[str, Any]:
    """Metrics keyed by name for Trainer eval."""

  @abstractmethod
  def build_optimizer(self, params) -> torch.optim.Optimizer:
    """Optimizer over objective parameters."""

  @abstractmethod
  def get_trainer_config(self) -> TrainerConfig:
    """Trainer hyperparameters for this run."""

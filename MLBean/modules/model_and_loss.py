from abc import ABC, abstractmethod
from typing import Dict
import torch


class LossModelWrapper(ABC, torch.nn.Module):
  @property
  @abstractmethod
  def model(self):
    pass

  @abstractmethod
  def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    pass


class ModelAndOffsetLoss(LossModelWrapper):
  def __init__(self, *, model: torch.nn.Module, offset: int = 1):
    """
    Args:
      model: torch.nn.Module where input is tokens: (batch_size, sequence_length)
             and output is logits: (batch_size, sequence_length, vocab_size)
      offset: int, how many tokens ahead to predict, default 1
    """
    super().__init__()
    if offset < 1:
      raise ValueError(f"offset must be >= 1, got {offset}")
    self._model = model
    self.loss = torch.nn.CrossEntropyLoss()
    self.offset = offset

  @property
  def model(self):
    return self._model

  def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    x.size() == (batch_size, sequence_length)

    return dict must have key "loss", to conform to
      MLBean.training.trainer.Trainer
    "labels" is optional, but many metrics require it
    """
    if x.size(1) <= self.offset:
      raise ValueError(f"sequence length ({x.size(1)}) must be > offset ({self.offset})")

    inputs = x[:, : -self.offset]
    labels = x[:, self.offset :]
    logits = self.model(inputs)
    y = logits.reshape(-1, logits.size(-1))
    loss = self.loss(y, labels.flatten())
    return {"loss": loss, "labels": labels, "logits": logits}


class LoopedModelAndOffsetLoss(LossModelWrapper):
  def __init__(
    self, *, model: torch.nn.Module, offset: int = 1, decay: float = 0.5, dropout: float = 0.0
  ):
    """
    Args:
      model: torch.nn.Module where input is tokens: (batch_size, sequence_length)
        and output is list of logits: K x (batch_size, sequence_length, vocab_size)
      offset: int, how many tokens ahead to predict, default 1
      decay: float, how much to decay the loss by for each older loop output
    """
    super().__init__()
    if offset < 1:
      raise ValueError(f"offset must be >= 1, got {offset}")
    self._model = model
    self.loss = torch.nn.CrossEntropyLoss()
    self.offset = offset
    self.decay = decay
    self.dropout = torch.nn.Dropout(p=dropout)

  @property
  def model(self):
    return self._model

  def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    x.size() == (batch_size, sequence_length)

    return dict must have key "loss", to conform to
      MLBean.training.trainer.Trainer
    "labels" is optional, but many metrics require it
    """
    if x.size(1) <= self.offset:
      raise ValueError(f"sequence length ({x.size(1)}) must be > offset ({self.offset})")

    inputs = x[:, : -self.offset]
    labels = x[:, self.offset :]
    logits = self.model(inputs)
    # Train returns a list of loop readouts; eval returns the last tensor only.
    if not isinstance(logits, (list, tuple)):
      logits = [logits]
    flat_logits = [l.reshape(-1, l.size(-1)) for l in logits]
    losses = [self.loss(y, labels.flatten()) for y in flat_logits]
    losses = torch.stack(losses)
    n_loss = len(losses)
    weights = self.decay ** (n_loss - torch.arange(n_loss, device=losses.device))
    loss = (losses * self.dropout(weights)).sum()

    return {"loss": loss, "labels": labels, "logits": logits[-1]}

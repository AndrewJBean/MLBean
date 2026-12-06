from dataclasses import dataclass
import pathlib
from typing import Any, Dict, Optional, Union

import torch


@dataclass
class CheckpointInfo:
  step: int
  path: pathlib.Path


def path_to_step(path: pathlib.Path) -> int:
  """
  Extract the step number from the checkpoint path.
  Assumes that the step number is the last sequence of digits before a ".pt" extension.
  """

  trimmed = str(path).split(".pt")[0]
  pos = len(trimmed) - 1
  while pos >= 0 and trimmed[pos].isdigit():
    pos -= 1
  if pos == len(trimmed) - 1:
    raise ValueError(
      f"Could not extract step number from path: {path}. "
      "Expected a sequence of digits before the '.pt' extension"
    )
  return int(trimmed[pos + 1 :])


def get_checkpoint_info(
  chkpt_dir: Union[str, pathlib.Path], step: Optional[int] = None
) -> Optional[CheckpointInfo]:
  chkpt_dir = pathlib.Path(chkpt_dir)
  checkpoints = list(chkpt_dir.glob("*.pt"))
  if len(checkpoints) == 0:
    return None
  step_to_chkpt = {path_to_step(chkpt): chkpt for chkpt in checkpoints}
  if step is not None:
    if step in step_to_chkpt:
      return CheckpointInfo(step=step, path=step_to_chkpt[step])
    return None
  max_step = max(step_to_chkpt.keys())
  max_path = step_to_chkpt[max_step]
  return CheckpointInfo(step=max_step, path=max_path)


def save_checkpoint(
  *,
  model: torch.nn.Module,
  optimizer: torch.optim.Optimizer,
  step: int,
  checkpoint_dir: Union[str, pathlib.Path],
  dataset: Any = None,
) -> pathlib.Path:
  dest = pathlib.Path(checkpoint_dir) / f"checkpoint_{step:010d}.pt"
  payload: Dict[str, Any] = {
    "step": step,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
  }
  if dataset is not None and hasattr(dataset, "state_dict"):
    payload["dataset"] = dataset.state_dict()
  print(f"Saving checkpoint to {dest} ...... ", end="", flush=True)
  tmp = dest.with_suffix(".pt.tmp")
  torch.save(payload, tmp)
  tmp.replace(dest)
  print("done")
  return dest


def restore_checkpoint(
  *,
  model: torch.nn.Module,
  checkpoint_dir: Union[str, pathlib.Path],
  optimizer: Optional[torch.optim.Optimizer] = None,
  dataset: Any = None,
  step: Optional[int] = None,
  map_location: Optional[Union[str, torch.device]] = None,
) -> int:
  """
  Restore model (and optionally optimizer and stateful dataset) from the latest
  checkpoint in the given directory, or from a specific step if provided.

  Returns the step number restored, or 0 if no checkpoint is found.
  """

  checkpoint_info = get_checkpoint_info(checkpoint_dir, step)
  if checkpoint_info is None:
    return 0
  checkpoint_path = checkpoint_info.path
  print(f"Restoring checkpoint from {checkpoint_path}")
  payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
  model.load_state_dict(payload["model"])
  if optimizer is not None:
    optimizer.load_state_dict(payload["optimizer"])
  if dataset is not None and "dataset" in payload and hasattr(dataset, "load_state_dict"):
    dataset.load_state_dict(payload["dataset"])
  return int(payload["step"])

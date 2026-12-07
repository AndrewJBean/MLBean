from dataclasses import dataclass
import json
import pathlib
from typing import Any, Dict, List, Optional, Union

import torch

CHECKPOINT_SCHEMA_FILE = "checkpoint_schema.json"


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


def _describe_value(val: Any) -> Any:
  if isinstance(val, torch.Tensor):
    return {"shape": list(val.shape), "dtype": str(val.dtype)}
  if isinstance(val, dict):
    return {str(k): _describe_value(v) for k, v in val.items()}
  if isinstance(val, (list, tuple)):
    return [_describe_value(v) for v in val]
  return type(val).__name__


def _describe_optimizer(opt_state: Dict[str, Any]) -> Dict[str, Any]:
  param_groups = opt_state.get("param_groups", [])
  group_keys: List[str] = []
  for group in param_groups:
    for key in group:
      if key != "params" and key not in group_keys:
        group_keys.append(key)

  state_summary: Dict[str, Dict[str, Any]] = {}
  for param_state in opt_state.get("state", {}).values():
    for key, val in param_state.items():
      if isinstance(val, torch.Tensor):
        entry = state_summary.setdefault(key, {"count": 0, "numel": 0, "dtypes": set()})
        entry["count"] += 1
        entry["numel"] += val.numel()
        entry["dtypes"].add(str(val.dtype))
      else:
        entry = state_summary.setdefault(key, {"count": 0, "types": set()})
        entry["count"] += 1
        entry["types"].add(type(val).__name__)

  state_tensors: Dict[str, Dict[str, Any]] = {}
  for key, entry in state_summary.items():
    if "dtypes" in entry:
      state_tensors[key] = {
        "count": entry["count"],
        "numel": entry["numel"],
        "dtypes": sorted(entry["dtypes"]),
      }
    else:
      state_tensors[key] = {
        "count": entry["count"],
        "types": sorted(entry["types"]),
      }

  return {
    "num_param_groups": len(param_groups),
    "param_group_keys": group_keys,
    "state_tensors": state_tensors,
  }


def checkpoint_schema(payload: Dict[str, Any]) -> Dict[str, Any]:
  """Build a static, step-independent schema describing a checkpoint payload."""
  model_state = payload["model"]
  tensors = {
    name: {"shape": list(t.shape), "dtype": str(t.dtype)}
    for name, t in model_state.items()
    if isinstance(t, torch.Tensor)
  }
  num_params = sum(t.numel() for t in model_state.values() if isinstance(t, torch.Tensor))
  schema: Dict[str, Any] = {
    "step": type(payload["step"]).__name__,
    "model": {
      "num_tensors": len(tensors),
      "num_params": num_params,
      "tensors": tensors,
    },
    "optimizer": _describe_optimizer(payload["optimizer"]),
  }
  if "dataset" in payload:
    schema["dataset"] = _describe_value(payload["dataset"])
  return schema


def maybe_write_checkpoint_schema(
  checkpoint_dir: Union[str, pathlib.Path], payload: Dict[str, Any]
) -> None:
  """Write checkpoint_schema.json once per checkpoint directory."""
  schema_path = pathlib.Path(checkpoint_dir) / CHECKPOINT_SCHEMA_FILE
  if schema_path.exists():
    return
  tmp = schema_path.with_suffix(".json.tmp")
  with open(tmp, "w", encoding="utf-8") as f:
    json.dump(checkpoint_schema(payload), f, indent=2)
    f.write("\n")
  tmp.replace(schema_path)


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
  maybe_write_checkpoint_schema(checkpoint_dir, payload)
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

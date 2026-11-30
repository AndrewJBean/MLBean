"""Run-directory persistence for experiment_ref + experiment.json."""

from __future__ import annotations

import importlib
import pathlib
from typing import Type

from MLBean.configs.config_base import BaseConfig
from MLBean.training.experiment import Experiment

EXPERIMENT_JSON = "experiment.json"
EXPERIMENT_REF_FILE = "experiment_ref"


def experiment_json_path(run_dir: pathlib.Path) -> pathlib.Path:
  return run_dir / EXPERIMENT_JSON


def experiment_ref_path(run_dir: pathlib.Path) -> pathlib.Path:
  return run_dir / EXPERIMENT_REF_FILE


def is_existing_run(run_dir: pathlib.Path) -> bool:
  return experiment_json_path(run_dir).is_file() and experiment_ref_path(run_dir).is_file()


def write_experiment_ref(run_dir: pathlib.Path, experiment_ref: str) -> None:
  run_dir.mkdir(parents=True, exist_ok=True)
  experiment_ref_path(run_dir).write_text(experiment_ref.strip() + "\n", encoding="utf-8")


def read_experiment_ref(run_dir: pathlib.Path) -> str:
  path = experiment_ref_path(run_dir)
  if not path.is_file():
    raise FileNotFoundError(f"Missing {path}")
  ref = path.read_text(encoding="utf-8").strip()
  if not ref:
    raise ValueError(f"Empty experiment_ref in {path}")
  return ref


def write_experiment_config(run_dir: pathlib.Path, config: BaseConfig) -> None:
  run_dir.mkdir(parents=True, exist_ok=True)
  config.json_dump(experiment_json_path(run_dir))


def load_experiment_config(run_dir: pathlib.Path, config_cls: Type[BaseConfig]) -> BaseConfig:
  path = experiment_json_path(run_dir)
  if not path.is_file():
    raise FileNotFoundError(f"Missing {path}")
  return config_cls.json_load(path)


def import_experiment_class(experiment_ref: str) -> Type[Experiment]:
  """
  Import `module.path:ClassName` and return the Experiment subclass.
  """
  if ":" not in experiment_ref:
    raise ValueError(f"experiment_ref must be module.path:ClassName, got {experiment_ref!r}")
  module_name, class_name = experiment_ref.split(":", 1)
  if not module_name or not class_name:
    raise ValueError(f"Invalid experiment_ref: {experiment_ref!r}")
  module = importlib.import_module(module_name)
  try:
    cls = getattr(module, class_name)
  except AttributeError as e:
    raise AttributeError(f"Module {module_name!r} has no attribute {class_name!r}") from e
  if not isinstance(cls, type) or not issubclass(cls, Experiment):
    raise TypeError(f"{experiment_ref} is not an Experiment subclass")
  return cls

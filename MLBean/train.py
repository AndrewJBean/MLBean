"""Shared training entrypoint.

New run:
  uv run python -m MLBean.train MODULE:Class --dir=/path/to/run [overrides...]

Resume:
  uv run python -m MLBean.train --dir=/path/to/run [overrides...]
"""

from __future__ import annotations

import argparse
import pathlib
import signal
import sys
from typing import List, Optional, Tuple, Type

from MLBean.configs.config_base import BaseConfig
from MLBean.environment.devices import get_device
from MLBean.training.config_overrides import apply_overrides, parse_override_args
from MLBean.training.experiment import Experiment
from MLBean.training.run_dir import (
  import_experiment_class,
  is_existing_run,
  load_experiment_config,
  read_experiment_ref,
  write_experiment_config,
  write_experiment_ref,
)
from MLBean.training.checkpointing import get_checkpoint_info
from MLBean.training.trainer import Trainer, TrainerConfig


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    prog="python -m MLBean.train",
    description="Train an Experiment recipe into a run directory.",
    usage="%(prog)s [experiment_ref] --dir DIR [--override=VALUE | --override VALUE ...]",
  )
  parser.add_argument(
    "experiment_ref",
    nargs="?",
    default=None,
    help="module.path:ClassName (required for a new run; optional on resume)",
  )
  parser.add_argument(
    "--dir",
    required=True,
    help="Run directory for experiment.json, experiment_ref, and checkpoints",
  )

  raw_argv = list(sys.argv[1:] if argv is None else argv)
  if "-h" in raw_argv or "--help" in raw_argv:
    parser.parse_args(raw_argv)

  # Separate known args (--dir and optional positional experiment_ref) from
  # override tokens so argparse doesn't steal a space-separated override value
  # (e.g. `--dir /tmp/run --num_steps 10`) as the optional experiment_ref.
  known_argv: List[str] = []
  override_argv: List[str] = []
  i = 0
  while i < len(raw_argv):
    tok = raw_argv[i]
    if tok == "--dir":
      known_argv.append(tok)
      if i + 1 < len(raw_argv):
        known_argv.append(raw_argv[i + 1])
        i += 2
      else:
        i += 1
    elif tok.startswith("--dir="):
      known_argv.append(tok)
      i += 1
    elif tok.startswith("--"):
      override_argv.append(tok)
      if "=" not in tok and i + 1 < len(raw_argv) and not raw_argv[i + 1].startswith("--"):
        override_argv.append(raw_argv[i + 1])
        i += 2
      else:
        i += 1
    else:
      known_argv.append(tok)
      i += 1

  args = parser.parse_args(known_argv)
  args.overrides = parse_override_args(override_argv)
  return args


def resolve_experiment_ref(run_dir: pathlib.Path, cli_ref: Optional[str]) -> str:
  existing = is_existing_run(run_dir)
  if existing:
    recorded = read_experiment_ref(run_dir)
    if cli_ref is not None and cli_ref != recorded:
      raise ValueError(
        f"CLI experiment_ref {cli_ref!r} does not match recorded {recorded!r} in {run_dir}"
      )
    return recorded
  if cli_ref is None:
    raise ValueError(
      f"New run at {run_dir} requires experiment_ref "
      f"(e.g. MLBean.projects.transformers.experiments:Reinject)"
    )
  return cli_ref


def resolve_config(
  exp_cls: Type[Experiment],
  run_dir: pathlib.Path,
  overrides: List[Tuple[str, str]],
) -> BaseConfig:
  config = exp_cls.get_default_config()
  config_cls = type(config)
  if is_existing_run(run_dir):
    config = load_experiment_config(run_dir, config_cls)
    print(f"Loaded config from {run_dir / 'experiment.json'}")
  if overrides:
    config = apply_overrides(config, overrides)
  return config


def persist_run(
  run_dir: pathlib.Path, experiment_ref: str, config: BaseConfig, *, is_new: bool
) -> None:
  if is_new:
    write_experiment_ref(run_dir, experiment_ref)
    print(f"Wrote {run_dir / 'experiment_ref'}")
  # Always write resolved config (captures CLI overrides on new runs and resumes).
  write_experiment_config(run_dir, config)
  print(f"Wrote {run_dir / 'experiment.json'}")


def resolve_start_step(trainer_config: TrainerConfig, run_dir: pathlib.Path) -> int:
  """Peek checkpoint step matching Trainer.maybe_restore_checkpoint semantics."""
  if trainer_config.checkpointing is None:
    return 0
  chkpt_dir = trainer_config.checkpointing.directory or run_dir
  chkpt_info = get_checkpoint_info(chkpt_dir)
  return 0 if chkpt_info is None else chkpt_info.step


def main(argv: Optional[List[str]] = None) -> None:
  args = parse_args(argv)
  run_dir = pathlib.Path(args.dir).expanduser().resolve()

  is_new = not is_existing_run(run_dir)
  experiment_ref = resolve_experiment_ref(run_dir, args.experiment_ref)
  exp_cls = import_experiment_class(experiment_ref)
  config = resolve_config(exp_cls, run_dir, args.overrides)
  persist_run(run_dir, experiment_ref, config, is_new=is_new)

  device = get_device()
  exp = exp_cls(config)
  trainer_config = exp.get_trainer_config()

  # Peek checkpoint step before building the dataset so resume-aware datasets
  # (e.g. TokenDataset) can skip already-consumed batches. Trainer still loads
  # weights via maybe_restore_checkpoint.
  start_step = resolve_start_step(trainer_config, run_dir)

  dataset = exp.build_dataset(start_step=start_step)
  objective = exp.build_objective(dataset)
  print(f"Model size: {sum(p.numel() for p in objective.parameters()):,}")
  optimizer = exp.build_optimizer(objective.parameters())
  metrics = exp.build_metrics()

  trainer = Trainer(
    config=trainer_config,
    model_and_loss=objective,
    optimizer=optimizer,
    metrics=metrics,
    device=device,
    run_dir=run_dir,
  )
  trainer.train(dataset)


def _signal_handler(sig, frame):
  print("\nKeyboardInterrupt, exiting...")
  sys.exit(0)


if __name__ == "__main__":
  signal.signal(signal.SIGINT, _signal_handler)
  main()

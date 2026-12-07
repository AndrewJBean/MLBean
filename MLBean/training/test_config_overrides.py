import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional

import torch

from MLBean.configs.config_base import BaseConfig
from MLBean.modules.model_and_loss import LossModelWrapper
from MLBean.projects.transformers.all_config import get_rotary_all_config
from MLBean.projects.transformers.experiments import Reinject, Rotary
from MLBean.training.config_overrides import (
  apply_override,
  find_unique_path,
  parse_override_args,
  parse_override_value,
  set_path,
)
from MLBean.training.experiment import Experiment
from MLBean.training.run_dir import (
  experiment_json_path,
  experiment_ref_path,
  import_experiment_class,
  is_existing_run,
  load_experiment_config,
  write_experiment_config,
  write_experiment_ref,
)
from MLBean.train import (
  main as train_main,
  parse_args,
  resolve_config,
  resolve_experiment_ref,
)
from MLBean.training.metrics import Loss
from MLBean.training.trainer import CheckpointingConfig, EvalConfig, TrainerConfig


class _LeafConfig(BaseConfig):
  interval: int = 10


class _AmbiguousConfig(BaseConfig):
  a: _LeafConfig = _LeafConfig(interval=10)
  b: Optional[_LeafConfig] = _LeafConfig(interval=20)


class _TinyConfig(BaseConfig):
  training: TrainerConfig
  lr: float = 0.01


class _TinyObjective(LossModelWrapper):
  def __init__(self):
    super().__init__()
    self._model = torch.nn.Linear(4, 2)

  @property
  def model(self):
    return self._model

  def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    out = self._model(x)
    return {"loss": (out**2).mean()}


class _TinyDataset(torch.utils.data.IterableDataset):
  def __init__(self, log: List[int]):
    self.batches_consumed = 0
    self.log = log

  def state_dict(self) -> Dict[str, int]:
    return {"batches_consumed": self.batches_consumed}

  def load_state_dict(self, state: Dict[str, int]) -> None:
    self.batches_consumed = int(state["batches_consumed"])

  def __iter__(self):
    while True:
      idx = self.batches_consumed
      self.batches_consumed += 1
      self.log.append(idx)
      yield torch.full((2, 4), float(idx + 1), dtype=torch.float32)


class _TinyExperiment(Experiment):
  config: _TinyConfig
  yielded_batches: List[int] = []

  def __init__(self, config: _TinyConfig):
    super().__init__(config)
    self.config = config

  @classmethod
  def get_default_config(cls) -> _TinyConfig:
    return _TinyConfig(
      training=TrainerConfig(
        num_steps=3,
        log_interval=1,
        eval=EvalConfig(interval=2, steps=3),
        checkpointing=CheckpointingConfig(interval=2),
      ),
      lr=0.01,
    )

  def build_dataset(self) -> _TinyDataset:
    return _TinyDataset(type(self).yielded_batches)

  def build_objective(self, dataset: _TinyDataset) -> LossModelWrapper:
    del dataset
    return _TinyObjective()

  def build_metrics(self) -> Dict[str, object]:
    return {"loss": Loss()}

  def build_optimizer(self, params) -> torch.optim.Optimizer:
    return torch.optim.AdamW(params, lr=self.config.lr)

  def get_trainer_config(self) -> TrainerConfig:
    return self.config.training


class TestConfigOverrides(unittest.TestCase):
  def test_parse_override_value_json_and_raw(self):
    self.assertEqual(parse_override_value("1e-4"), 0.0001)
    self.assertEqual(parse_override_value("true"), True)
    self.assertEqual(parse_override_value('{"lr": 0.1}'), {"lr": 0.1})
    self.assertEqual(parse_override_value("not-json"), "not-json")

  def test_suffix_matches(self):
    cfg = get_rotary_all_config()
    self.assertEqual(find_unique_path(cfg, "lr"), ("optimizer", "adamw", "lr"))
    self.assertEqual(find_unique_path(cfg, "adamw.lr"), ("optimizer", "adamw", "lr"))
    self.assertEqual(find_unique_path(cfg, "optimizer.adamw.lr"), ("optimizer", "adamw", "lr"))

  def test_zero_match_suffix_errors(self):
    cfg = get_rotary_all_config()
    with self.assertRaises(ValueError):
      find_unique_path(cfg, "does_not_exist")

  def test_scalar_override(self):
    cfg = apply_override(get_rotary_all_config(), "lr", "1e-3")
    self.assertEqual(cfg.optimizer.adamw.lr, 0.001)

  def test_json_replace_subconfig(self):
    raw = json.dumps({"lr": 0.05, "weight_decay": 0.1})
    cfg = apply_override(get_rotary_all_config(), "adamw", raw)
    self.assertEqual(cfg.optimizer.adamw.lr, 0.05)
    self.assertEqual(cfg.optimizer.adamw.weight_decay, 0.1)

  def test_json_replace_union_arm(self):
    raw = json.dumps({"adam": {"lr": 0.002}})
    cfg = apply_override(get_rotary_all_config(), "optimizer", raw)
    self.assertIsNotNone(cfg.optimizer.adam)
    self.assertIsNone(cfg.optimizer.adamw)
    self.assertEqual(cfg.optimizer.adam.lr, 0.002)

  def test_none_parent_error_and_replace(self):
    cfg = _AmbiguousConfig(a=_LeafConfig(interval=10), b=None)
    with self.assertRaises(ValueError):
      set_path(cfg, ("b", "interval"), 99)
    updated = apply_override(cfg, "b", json.dumps({"interval": 99}))
    self.assertIsNotNone(updated.b)
    self.assertEqual(updated.b.interval, 99)

  def test_parse_override_args(self):
    self.assertEqual(
      parse_override_args(["--lr=1e-4", "--training.num_steps", "10", "--x", "-1"]),
      [("lr", "1e-4"), ("training.num_steps", "10"), ("x", "-1")],
    )
    with self.assertRaises(ValueError):
      parse_override_args(["--flag1", "--flag2"])
    with self.assertRaises(ValueError):
      parse_override_args(["--flag1"])
    with self.assertRaises(ValueError):
      parse_override_args(["--=123"])
    with self.assertRaises(ValueError):
      parse_override_args(["positional"])

  def test_ambiguous_suffix_errors(self):
    cfg = _AmbiguousConfig()
    with self.assertRaises(ValueError):
      find_unique_path(cfg, "interval")
    self.assertEqual(find_unique_path(cfg, "a.interval"), ("a", "interval"))
    self.assertEqual(find_unique_path(cfg, "b.interval"), ("b", "interval"))


class TestRunDirAndTrainResolve(unittest.TestCase):
  def test_import_experiment(self):
    cls = import_experiment_class("MLBean.projects.transformers.experiments:Reinject")
    self.assertIs(cls, Reinject)

  def test_parse_args_new_and_resume(self):
    new_args = parse_args(
      ["MLBean.projects.transformers.experiments:Rotary", "--dir=/tmp/run", "--lr=1e-4"]
    )
    self.assertEqual(new_args.experiment_ref, "MLBean.projects.transformers.experiments:Rotary")
    self.assertEqual(new_args.dir, "/tmp/run")
    self.assertEqual(new_args.overrides, [("lr", "1e-4")])

    resume_args = parse_args(["--dir", "/tmp/run", "--num_steps", "10"])
    self.assertIsNone(resume_args.experiment_ref)
    self.assertEqual(resume_args.dir, "/tmp/run")
    self.assertEqual(resume_args.overrides, [("num_steps", "10")])

  def test_new_and_resume_ref(self):
    with tempfile.TemporaryDirectory() as tmp:
      run_dir = Path(tmp)
      ref = "MLBean.projects.transformers.experiments:Rotary"
      self.assertEqual(resolve_experiment_ref(run_dir, ref), ref)
      write_experiment_ref(run_dir, ref)
      write_experiment_config(run_dir, Rotary.get_default_config())
      self.assertTrue(is_existing_run(run_dir))
      self.assertEqual(resolve_experiment_ref(run_dir, None), ref)
      with self.assertRaises(ValueError):
        resolve_experiment_ref(run_dir, "MLBean.projects.transformers.experiments:Looped")

  def test_resolve_config_overrides_new_and_resume(self):
    with tempfile.TemporaryDirectory() as tmp:
      run_dir = Path(tmp)
      cfg = resolve_config(
        Rotary,
        run_dir,
        [("num_steps", "123"), ("lr", "0.002")],
      )
      self.assertEqual(cfg.training.num_steps, 123)
      self.assertEqual(cfg.optimizer.adamw.lr, 0.002)

      # Persist and resume with an additional CLI override on top of experiment.json.
      write_experiment_ref(run_dir, "MLBean.projects.transformers.experiments:Rotary")
      write_experiment_config(run_dir, cfg)
      resumed = resolve_config(Rotary, run_dir, [("lr", "0.005")])
      self.assertEqual(resumed.training.num_steps, 123)
      self.assertEqual(resumed.optimizer.adamw.lr, 0.005)

  def test_train_main_smoke_new_resume_and_validation(self):
    ref = "MLBean.training.test_config_overrides:_TinyExperiment"
    exp_cls = import_experiment_class(ref)
    exp_cls.yielded_batches.clear()
    cwd_before = os.getcwd()

    with tempfile.TemporaryDirectory() as tmp:
      # Invalid launch must not create run_dir.
      bad_dir = Path(tmp) / "should_not_exist"
      with self.assertRaises(ValueError):
        train_main([ref, f"--dir={bad_dir}", "--nonexistent=1"])
      self.assertFalse(bad_dir.exists())

      # New run: 3 steps (interval=2 -> periodic ckpt at 2 + final ckpt at 3).
      # Eval at step 2 consumes 3 extra batches from shared iterator -> 6 total.
      run_dir = Path(tmp) / "tiny_run"
      train_main([ref, f"--dir={run_dir}", "--lr=0.05"])
      self.assertEqual(os.getcwd(), cwd_before)
      self.assertTrue(experiment_ref_path(run_dir).is_file())
      self.assertTrue(experiment_json_path(run_dir).is_file())
      self.assertTrue((run_dir / "checkpoint_0000000002.pt").is_file())
      self.assertTrue((run_dir / "checkpoint_0000000003.pt").is_file())
      schema_path = run_dir / "checkpoint_schema.json"
      self.assertTrue(schema_path.is_file())
      schema = json.loads(schema_path.read_text(encoding="utf-8"))
      self.assertEqual(schema["step"], "int")
      self.assertEqual(schema["dataset"], {"batches_consumed": "int"})
      self.assertEqual(schema["model"]["num_params"], 10)
      self.assertEqual(
        schema["model"]["tensors"]["_model.weight"],
        {"shape": [2, 4], "dtype": "torch.float32"},
      )
      self.assertIn("exp_avg", schema["optimizer"]["state_tensors"])
      schema_mtime = schema_path.stat().st_mtime_ns
      self.assertTrue((run_dir / "metrics.jsonl").is_file())
      self.assertEqual(exp_cls.yielded_batches, [0, 1, 2, 3, 4, 5])

      ckpt3 = torch.load(
        run_dir / "checkpoint_0000000003.pt", map_location="cpu", weights_only=True
      )
      self.assertEqual(ckpt3["step"], 3)
      self.assertEqual(ckpt3["dataset"], {"batches_consumed": 6})
      self.assertTrue(ckpt3["optimizer"]["state"])
      self.assertEqual(int(ckpt3["optimizer"]["state"][0]["step"].item()), 3)

      saved = load_experiment_config(run_dir, _TinyConfig)
      self.assertEqual(saved.lr, 0.05)
      self.assertEqual(saved.training.num_steps, 3)

      # Resume with --dir only and bump num_steps to 5:
      # step 4 (batch 6) + eval at step 4 (batches 7, 8, 9) + step 5 (batch 10).
      train_main([f"--dir={run_dir}", "--num_steps=5"])
      self.assertEqual(os.getcwd(), cwd_before)
      self.assertEqual(exp_cls.yielded_batches, list(range(11)))
      self.assertTrue((run_dir / "checkpoint_0000000004.pt").is_file())
      self.assertTrue((run_dir / "checkpoint_0000000005.pt").is_file())
      self.assertEqual(schema_path.stat().st_mtime_ns, schema_mtime)

      ckpt5 = torch.load(
        run_dir / "checkpoint_0000000005.pt", map_location="cpu", weights_only=True
      )
      self.assertEqual(ckpt5["step"], 5)
      self.assertEqual(ckpt5["dataset"], {"batches_consumed": 11})
      self.assertEqual(int(ckpt5["optimizer"]["state"][0]["step"].item()), 5)

      resumed_cfg = load_experiment_config(run_dir, _TinyConfig)
      self.assertEqual(resumed_cfg.lr, 0.05)
      self.assertEqual(resumed_cfg.training.num_steps, 5)


if __name__ == "__main__":
  unittest.main()

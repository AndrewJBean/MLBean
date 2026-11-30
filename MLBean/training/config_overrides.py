"""Dot-path suffix config overrides with JSON replace semantics."""

from __future__ import annotations

import json
from typing import Any, List, Sequence, Tuple, Type

from MLBean.configs.config_base import BaseConfig

FieldPath = Tuple[str, ...]


def parse_override_value(raw: str) -> Any:
  """Parse JSON if possible; otherwise keep the raw string."""
  try:
    return json.loads(raw)
  except json.JSONDecodeError:
    return raw


def iter_field_paths(config: BaseConfig, prefix: FieldPath = ()) -> List[Tuple[FieldPath, Any]]:
  """
  All (path, value) pairs for fields on this config and nested BaseConfigs.

  Intermediate nodes and leaves are both included so overrides can target
  either a scalar or a whole subconfig.
  """
  out: List[Tuple[FieldPath, Any]] = []
  for name in type(config).model_fields:
    path = prefix + (name,)
    value = getattr(config, name)
    out.append((path, value))
    if isinstance(value, BaseConfig):
      out.extend(iter_field_paths(value, path))
  return out


def find_unique_path(config: BaseConfig, suffix: str) -> FieldPath:
  """Match dotted suffix against field paths; require exactly one hit."""
  parts = tuple(p for p in suffix.split(".") if p)
  if not parts:
    raise ValueError(f"Empty override path: {suffix!r}")

  matches = [
    path
    for path, _ in iter_field_paths(config)
    if len(path) >= len(parts) and path[-len(parts) :] == parts
  ]
  # Unique by path (nested walk can theoretically duplicate; de-dupe)
  uniq = list(dict.fromkeys(matches))
  if len(uniq) == 0:
    raise ValueError(f"No config field path ends with {suffix!r}")
  if len(uniq) > 1:
    pretty = [".".join(p) for p in uniq]
    raise ValueError(f"Ambiguous override suffix {suffix!r} matches {len(uniq)} paths: {pretty}")
  return uniq[0]


def set_path(config: BaseConfig, path: FieldPath, value: Any) -> BaseConfig:
  """Replace the node at path (no deep-merge) and re-validate."""
  data = config.model_dump(mode="python")
  cursor: Any = data
  for key in path[:-1]:
    if cursor[key] is None:
      raise ValueError(f"Cannot set {'.'.join(path)}: parent {key!r} is None")
    cursor = cursor[key]
  cursor[path[-1]] = value
  return type(config).model_validate(data)


def apply_override(config: BaseConfig, key: str, raw_value: str) -> BaseConfig:
  """Apply one `suffix=value` override onto config."""
  path = find_unique_path(config, key)
  value = parse_override_value(raw_value)
  return set_path(config, path, value)


def apply_overrides(config: BaseConfig, overrides: Sequence[Tuple[str, str]]) -> BaseConfig:
  for key, raw_value in overrides:
    config = apply_override(config, key, raw_value)
  return config


def parse_override_args(args: Sequence[str]) -> List[Tuple[str, str]]:
  """
  Parse CLI override tokens of the form --path.to.field=value
  or --path.to.field value.
  """
  out: List[Tuple[str, str]] = []
  i = 0
  while i < len(args):
    tok = args[i]
    if not tok.startswith("--"):
      raise ValueError(f"Expected --override, got {tok!r}")
    body = tok[2:]
    if not body:
      raise ValueError(f"Invalid override token: {tok!r}")
    if "=" in body:
      key, raw = body.split("=", 1)
      if not key:
        raise ValueError(f"Invalid override token: {tok!r}")
      out.append((key, raw))
      i += 1
    else:
      if i + 1 >= len(args) or args[i + 1].startswith("--"):
        raise ValueError(f"Override {tok!r} requires a value")
      out.append((body, args[i + 1]))
      i += 2
  return out

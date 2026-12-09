"""Configuration loading and path resolution utilities for BrainMATCH."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a path relative to the current working directory, then repository root."""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    repo_candidate = REPO_ROOT / candidate
    if repo_candidate.exists():
        return repo_candidate
    return candidate


def load_torch_checkpoint(path: str | Path, map_location: Any = "cpu") -> Any:
    """Load a PyTorch checkpoint safely across PyTorch 2.x releases."""
    import torch

    resolved = resolve_repo_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resolved}")
    try:
        return torch.load(resolved, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(resolved, map_location=map_location)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration file."""
    config_path = resolve_repo_path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    suffix = config_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("PyYAML is required to load YAML configuration files.") from exc
        with config_path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)
    if suffix == ".json":
        return json.loads(config_path.read_text(encoding="utf-8"))
    raise ValueError(f"Unsupported configuration suffix: {suffix}")


def resolve_device(name: str = "cuda") -> Any:
    """Resolve requested compute device, falling back to CPU when CUDA is unavailable."""
    import torch

    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)

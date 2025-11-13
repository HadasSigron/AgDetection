# ui/workers/eval_worker_merge.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import os
import yaml

from agvision.core.config.schema import AppConfig
from agvision.core.config.defaults import apply_task_defaults

# NEW: bring high-level MinIO resolver
from agvision.core.io.minio_integration import resolve_remote_to_local_root


def _shallow_merge(dst: Dict[str, Any], src: Optional[Dict[str, Any]]) -> None:
    """Shallow merge: only top-level keys (e.g., 'eval', 'model', 'dataset', 'paths')."""
    if not src:
        return
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            dst[k].update(v)
        else:
            dst[k] = v


def _infer_domain(yaml_path: Path, overrides: Optional[Dict[str, Any]]) -> str:
    """
    Choose a valid domain for AppConfig.
    Priority:
      1) overrides['domain'] if provided
      2) YAML 'domain' if present
      3) Infer from path 'configs/benchmarks/<domain>/*' if matches known values
      4) Fallback 'plant_disease'
    """
    if overrides and isinstance(overrides.get("domain"), str) and overrides["domain"]:
        return str(overrides["domain"])

    parts = [p.lower() for p in yaml_path.parts]
    candidates = {"weed", "plant_disease", "fruit", "uav"}
    for i, p in enumerate(parts):
        if p == "benchmarks" and i + 1 < len(parts) and parts[i + 1] in candidates:
            return parts[i + 1]
    return "plant_disease"


def _normalize_dataset_paths(dsd: Dict[str, Any]) -> None:
    """
    Ensure DatasetConfig has a local 'root' and that split paths are valid.

    Supported inputs:
    - Local root already provided (string path): validate and return.
    - Remote MinIO mapping via 'remote':
        * {'bucket': '...', 'prefix': 'folder/prefix'}  -> mirror folder into cache and use it as root
        * {'bucket': '...', 'key': 'path/to/archive.zip'} -> download ZIP, extract to cache, use extracted dir as root
    - Legacy inference from absolute img_dir/ann_file/mask_dir when root is missing.

    Raises:
      ValueError if root cannot be resolved,
      FileNotFoundError if requested split subdirectories are missing.
    """
    # Split names (classification_folder expects train/val by default).
    train_dir = dsd.get("train_dir")
    val_dir   = dsd.get("val_dir")
    test_dir  = dsd.get("test_dir")

    # Cache directory (where remote data will be materialized).
    cache_dir = Path(os.path.expanduser(dsd.get("cache_dir") or "~/.cache/agvision/datasets")).resolve()

    # 0) If local root is explicitly provided → fast path.
    root = (dsd.get("root") or "").strip()
    if root:
        root_path = Path(os.path.expanduser(root)).resolve()
        dsd["root"] = root_path.as_posix()
        _validate_required_subdirs(root_path, train_dir, val_dir, test_dir)
        return

    # 1) If a 'remote' mapping exists → resolve via MinIO and set local root.
    remote = dsd.get("remote")
    if isinstance(remote, dict) and remote:
        local_root = resolve_remote_to_local_root(remote, cache_dir)
        dsd["root"] = Path(local_root).as_posix()
        _validate_required_subdirs(Path(local_root), train_dir, val_dir, test_dir)
        return

    # 2) Back-compat: try to infer root from absolute img/ann/mask paths.
    img = dsd.get("img_dir")
    ann = dsd.get("ann_file") or dsd.get("annotations")  # allow alias
    msk = dsd.get("mask_dir")

    img_p = Path(str(img)).expanduser() if img else None
    ann_p = Path(str(ann)).expanduser() if ann else None
    msk_p = Path(str(msk)).expanduser() if msk else None

    candidates = [p for p in (img_p, ann_p, msk_p) if p is not None]
    if candidates:
        common = Path(os.path.commonpath([str(p.resolve()) for p in candidates]))
        dsd["root"] = common.as_posix()

        if img_p:
            try:
                dsd["img_dir"] = img_p.resolve().relative_to(common).as_posix()
            except Exception:
                dsd["img_dir"] = img_p.as_posix()
        if msk_p:
            try:
                dsd["mask_dir"] = msk_p.resolve().relative_to(common).as_posix()
            except Exception:
                dsd["mask_dir"] = msk_p.as_posix()
        if ann_p:
            try:
                dsd["ann_file"] = ann_p.resolve().relative_to(common).as_posix()
            except Exception:
                dsd["ann_file"] = ann_p.as_posix()

        _validate_required_subdirs(Path(common), train_dir, val_dir, test_dir)
        return

    # 3) Could not determine root.
    raise ValueError(
        "dataset.root is missing and neither 'remote' mapping nor absolute subpaths were provided."
    )


def _validate_required_subdirs(root: Path, train_dir: Optional[str], val_dir: Optional[str], test_dir: Optional[str]) -> None:
    """
    Ensure required split directories exist under 'root'.
    For classification_folder we typically expect train/val (or train/test).
    """
    def _must_exist(sub: Optional[str]) -> None:
        if not sub:
            return
        p = root / sub
        if not p.exists():
            raise FileNotFoundError(f"Expected dataset subdir not found: {p}")

    _must_exist(train_dir)
    _must_exist(val_dir)
    _must_exist(test_dir)


def build_appconfig(
    benchmark_yaml: str,
    auto_model: Optional[Dict[str, Any]] = None,
    model_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> AppConfig:
    """
    Build a strongly-typed AppConfig from:
      - Benchmark YAML (required)
      - Auto-detected model dict (optional, preferred)
      - UI overrides (optional)
      - Back-compat: model_name for 'script' plugins

    Merge precedence:
      benchmark < auto_model < overrides

    Normalization done here so schema validation will pass:
      - benchmark_name := YAML.name (or file stem) if missing
      - domain := overrides.domain or infer from path or default
      - dataset.root resolved:
          • from 'remote' (MinIO) into local cache, or
          • inferred from absolute subpaths as back-compat
      - model.path -> model.weights
      - model.format normalized to canonical values (pytorch/onnx/torchscript/tensorrt/timm)
    """
    ypath = Path(benchmark_yaml)
    if not ypath.exists() or not ypath.is_file():
        raise FileNotFoundError(f"Benchmark YAML not found: {ypath}")

    data: Dict[str, Any] = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Benchmark YAML must define a mapping (dict-like).")

    # Ensure structural keys exist
    data.setdefault("dataset", {})
    data.setdefault("model", {})

    # benchmark_name
    if not data.get("benchmark_name"):
        data["benchmark_name"] = data.get("name") or ypath.stem

    # domain
    if not data.get("domain"):
        data["domain"] = _infer_domain(ypath, overrides)

    # dataset root normalization (fills dataset.root when missing)
    if isinstance(data["dataset"], dict):
        _normalize_dataset_paths(data["dataset"])

    # merge auto-model + overrides
    _shallow_merge(data, {"model": dict(auto_model or {})})
    _shallow_merge(data, overrides)


    if isinstance(overrides, dict):
        eval_over = overrides.get("eval") or {}
        if isinstance(eval_over, dict):
            special_keys = ("resume_run_id", "total_samples")
            to_params: Dict[str, Any] = {}
            for key in special_keys:
                if key in eval_over:
                    to_params[key] = eval_over[key]

            if to_params:
                data.setdefault("eval", {})
                eval_cfg = data["eval"] or {}

                params = eval_cfg.get("params") or {}
                if not isinstance(params, dict):
                    params = {}                    

                params.update(to_params)
                eval_cfg["params"] = params

                for key in to_params.keys():
                    eval_cfg.pop(key, None)

                data["eval"] = eval_cfg

    # normalize model section
    model = data["model"] or {}
    if "path" in model and "weights" not in model:
        model["weights"] = model.pop("path")

    # if format still missing, default to pytorch if weights look like .pt/.pth; else 'script'
    if not model.get("format"):
        w = str(model.get("weights", "")).lower()
        model["format"] = "pytorch" if (w.endswith(".pt") or w.endswith(".pth")) else "script"

    # canonicalize format aliases to enum-friendly values
    fmt_raw = model.get("format", "")
    # Handle enum objects: extract .value if it's an enum
    if hasattr(fmt_raw, "value"):
        fmt = str(fmt_raw.value).strip().lower()
    else:
        fmt = str(fmt_raw).strip().lower()
    
    alias = {
        "torch/pytorch": "pytorch",
        "pytorch":       "pytorch",
        "torch":         "pytorch",
        "pt":            "pytorch",
        "ts":            "torchscript",
    }
    model["format"] = alias.get(fmt, fmt)

    # back-compat: fill name for script-like plugins when provided as 'model_name'
    if model.get("format") == "script" and not model.get("name") and model_name:
        model["name"] = str(model_name)

    data["model"] = model

    # Build & apply per-task defaults
    cfg = AppConfig(**data)
    cfg = apply_task_defaults(cfg)
    return cfg

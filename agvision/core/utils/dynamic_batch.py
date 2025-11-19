from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Tuple

import torch

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


def _extract_x(sample: Any) -> Any:
    """
    Extracts the input tensor (x) from a sample.
    Supports dataset samples shaped like:
      (x), (x, y), (x, y, meta), etc.
    Returns the first element if the sample is a tuple/list.
    """
    if isinstance(sample, (tuple, list)) and len(sample) >= 1:
        return sample[0]
    return sample


def _collect_warmup_samples(dataset: Any, limit: int) -> List[Any]:
    """
    Collects up to `limit` samples from the dataset for warmup.
    Works for both indexable datasets (__len__/__getitem__)
    and iterable datasets.
    """
    samples: List[Any] = []

    # PyTorch-style dataset with indexing
    if hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
        n = min(len(dataset), limit)
        for i in range(n):
            samples.append(_extract_x(dataset[i]))
        return samples

    # Iterable dataset fallback
    for sample in dataset:
        samples.append(_extract_x(sample))
        if len(samples) >= limit:
            break

    return samples


def _make_batch(items: List[torch.Tensor], device: torch.device) -> torch.Tensor:
    """
    Builds a batch tensor from a list of tensors and moves it to the device.
    Assumes all items have the same shape.
    """
    xs = [x.to(device) for x in items]
    return torch.stack(xs, dim=0)


def _build_batch_from_pool(
    samples: List[torch.Tensor], 
    bs: int, 
    device: torch.device
) -> torch.Tensor:
    """
    Build a batch by cycling through samples if needed.
    This allows testing batch sizes larger than the warmup sample pool.
    """
    batch_items = [samples[i % len(samples)] for i in range(bs)]
    return _make_batch(batch_items, device)


def _measure_latency_and_mem(
    model: Any,
    batch: torch.Tensor,
    device: torch.device,
    warmup_runs: int = 2,
) -> Tuple[float, int]:
    """
    Runs a forward pass on the batch and returns:
      - latency (in seconds)
      - peak memory usage (in bytes)
    
    Includes warmup runs for stable measurements.
    Tracks memory on both GPU (via CUDA) and CPU (via psutil).
    """
    model.eval()
    
    with torch.no_grad():
        # Warmup runs (don't measure these)
        for _ in range(warmup_runs):
            _ = model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        
        # Prepare memory tracking
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            mem_before = 0
        else:
            # Track CPU memory if psutil is available
            if PSUTIL_AVAILABLE:
                process = psutil.Process(os.getpid())
                mem_before = process.memory_info().rss  # Resident Set Size in bytes
            else:
                mem_before = 0
        
        # Measure latency and memory
        start = time.perf_counter()
        _ = model(batch)
        
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_mem = torch.cuda.max_memory_allocated(device)
        else:
            # CPU memory tracking
            if PSUTIL_AVAILABLE:
                mem_after = process.memory_info().rss
                peak_mem = mem_after - mem_before  # Memory increase during inference
            else:
                peak_mem = 0  # No tracking available
        
        end = time.perf_counter()
    
    return end - start, peak_mem


def auto_tune_batch_size(
    model: Any,
    dataset: Any,
    cfg: Any,
    initial_bs: int,
) -> int:
    """
    GPU/CPU-aware Batch Auto-Tuner with progressive doubling strategy.

    Concept:
      - Start from a small batch size (initial_bs or min_batch)
      - Run several warmup trials using real dataset samples
      - Each trial doubles the batch size (4 → 8 → 16 → 32 → ...)
      - Measure:
          * latency (seconds)
          * peak memory usage (bytes) - both GPU and CPU
      - Stop when any of these conditions occur:
          * CUDA OOM / memory allocation failure
          * Peak memory exceeds the safety threshold
          * Latency increases sharply compared to previous trial
      - The last stable batch size becomes the optimal batch size

    Config parameters (policy-driven):
      cfg.eval.params:
        enable_dynamic_batch: bool
        min_batch_size: int          (default: 4)
        max_batch_size: int          (default: 64)
        warmup_max_samples: int      (default: 32)
        max_batch_trials: int        (default: 6)
        gpu_safety_margin: float     (default: 0.9)
        latency_jump_factor: float   (default: 1.6)
    
    Note: CPU memory tracking requires psutil. If not available, only
    latency-based tuning will be performed on CPU.
    """
    eval_cfg = getattr(cfg, "eval", None)
    params: Dict[str, Any] = getattr(eval_cfg, "params", {}) or {}

    # Feature disabled → return initial batch size
    if not bool(params.get("enable_dynamic_batch", False)):
        return initial_bs

    min_bs = int(params.get("min_batch_size", 4))
    max_bs = int(params.get("max_batch_size", 64))
    warmup_max_samples = int(params.get("warmup_max_samples", 32))
    max_trials = int(params.get("max_batch_trials", 6))
    gpu_safety_margin = float(params.get("gpu_safety_margin", 0.9))
    latency_jump_factor = float(params.get("latency_jump_factor", 1.6))

    # Clamp initial batch size into valid range
    bs = max(min(initial_bs, max_bs), min_bs)

    # Collect warmup samples
    samples = _collect_warmup_samples(dataset, warmup_max_samples)
    if not samples or len(samples) < min_bs:
        return bs

    # Ensure all samples are tensors
    samples = [
        torch.as_tensor(x) if not isinstance(x, torch.Tensor) else x 
        for x in samples
    ]

    # Infer device from model parameters
    if hasattr(model, "parameters"):
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup memory limits
    mem_limit = None
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        total_mem = props.total_memory
        mem_limit = int(total_mem * gpu_safety_margin)
    else:
        # CPU memory limit
        if PSUTIL_AVAILABLE:
            total_mem = psutil.virtual_memory().total
            mem_limit = int(total_mem * gpu_safety_margin)
        # else: no memory limit on CPU without psutil

    best_bs = bs
    prev_latency: float | None = None
    trial = 0

    # Auto-tuning loop
    while trial < max_trials and bs <= max_bs:
        try:
            # Build batch (with wrapping if needed)
            batch = _build_batch_from_pool(samples, bs, device)
            
            # Measure latency and memory
            latency, peak_mem = _measure_latency_and_mem(model, batch, device)
            
            # Check memory threshold
            if mem_limit is not None and peak_mem > mem_limit:
                break
            
            # Check latency spike (avoid division by very small numbers)
            if prev_latency is not None and prev_latency > 1e-6:
                jump = latency / prev_latency
                if jump > latency_jump_factor:
                    break
            
            # Success → update best batch size
            best_bs = bs
            prev_latency = latency
            trial += 1
            
            # Double for next trial
            if bs * 2 > max_bs:
                break
            bs *= 2
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                # GPU/CPU OOM → stop, previous batch was optimal
                break
            raise
        finally:
            # Cleanup GPU memory
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Final clamped result
    best_bs = max(min(best_bs, max_bs), min_bs)
    return best_bs
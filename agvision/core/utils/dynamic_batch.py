from __future__ import annotations

import time
from typing import Any, Dict, List

import torch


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


def _measure_latency_and_mem(
    model: Any,
    batch: torch.Tensor,
    device: torch.device,
) -> tuple[float, int]:
    """
    Runs a single forward pass on the batch and returns:
      - latency (in seconds)
      - peak GPU memory usage (in bytes; 0 if CPU)
    """
    model.eval()

    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        _ = model(batch)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_mem = torch.cuda.max_memory_allocated(device)
        else:
            peak_mem = 0

        end = time.perf_counter()

    return end - start, peak_mem


def auto_tune_batch_size(
    model: Any,
    dataset: Any,
    cfg: Any,
    initial_bs: int,
) -> int:
    """
    GPU-aware Batch Auto-Tuner (no target_latency required).

    Concept:
      - Start from a small batch size (initial_bs or min_batch)
      - Run several warmup trials using real dataset samples
      - Each trial doubles the batch size (4 → 8 → 16 → 32 → ...)
      - Measure:
          * latency (seconds)
          * peak GPU memory (bytes)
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
    if not samples:
        return bs

    # Infer device from model parameters
    if hasattr(model, "parameters"):
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup GPU memory limits
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        total_mem = props.total_memory
        mem_limit = int(total_mem * gpu_safety_margin)
    else:
        mem_limit = None  # CPU → we only check latency

    best_bs = bs
    prev_latency: float | None = None

    trial = 0
    idx = 0  # index into warmup samples

    # Auto-tuning loop
    while trial < max_trials and bs <= max_bs and idx < len(samples):

        # Build the batch window
        batch_items = samples[idx : idx + bs]
        if not batch_items:
            break

        idx += len(batch_items)

        # Ensure tensors
        if not isinstance(batch_items[0], torch.Tensor):
            batch_items = [torch.as_tensor(x) for x in batch_items]

        batch = _make_batch(batch_items, device)

        # Run a forward pass and measure stats
        try:
            latency, peak_mem = _measure_latency_and_mem(model, batch, device)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                # GPU OOM → stop, previous batch was optimal
                break
            raise

        # Check GPU memory threshold
        if mem_limit is not None and peak_mem > mem_limit:
            break

        # Check latency spike
        if prev_latency is not None and prev_latency > 0:
            jump = latency / prev_latency
            if jump > latency_jump_factor:
                break

        # If stable → update best batch size
        best_bs = bs
        prev_latency = latency
        trial += 1

        # Prepare next trial (doubling)
        if bs * 2 > max_bs:
            break

        bs *= 2

    # Final clamped result
    best_bs = max(min(best_bs, max_bs), min_bs)
    return best_bs

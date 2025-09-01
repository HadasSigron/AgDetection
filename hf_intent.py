# hf_intent.py  —  Offline, meta-safe NLI intent classifier
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Optional, Dict, Iterable, Union
import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

try:
    from safetensors.torch import load_file as load_safetensors
except Exception:
    load_safetensors = None


@dataclass
class IntentResult:
    """Final decision for a single input text."""
    label: str
    confidence: float


@dataclass
class LabelSpec:
    """
    Specification of one candidate intent.

    name:       Canonical label to return (e.g., "P1 — Weed detection").
    templates:  Hypothesis patterns for NLI zero-shot (each gets {label} if used).
    keywords:   Domain keywords to bias the score slightly when present.
    """
    name: str
    templates: Sequence[str]
    keywords: Sequence[str]


class HFLocalIntentClassifier:
    """
    Offline zero-shot NLI classifier with a **meta-safe** HF loader.

    Why this exists:
    ----------------
    Newer HF/accelerate combos may initialize models on the 'meta' device
    (no real storage) when using device maps / low-memory flags. Calling
    `.to("cpu")` then fails with: "Cannot copy out of meta tensor; no data!".
    This loader forces full CPU materialization and works offline.
    """

    def __init__(
        self,
        model_dir: str,
        label_specs: Union[Sequence[LabelSpec], Sequence[str]],
        threshold: float = 0.45,
        device: Optional[str] = None,
        batch_size: int = 8,
        max_length: int = 256,
        keyword_bonus: float = 0.10,
    ) -> None:
        # Enforce offline and disable auto device-map to avoid meta tensors.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("ACCELERATE_USE_DEVICE_MAP", "0")

        # Accept both LabelSpec and str labels.
        self.label_specs: List[LabelSpec] = []
        if label_specs and isinstance(label_specs[0], LabelSpec):
            self.label_specs = list(label_specs)
        else:
            for lab in label_specs:
                self.label_specs.append(
                    LabelSpec(
                        name=str(lab),
                        templates=["This request is about {label}."],
                        keywords=[]
                    )
                )

        self.threshold = float(threshold)
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.keyword_bonus = float(keyword_bonus)

        # Force CPU by default (safe). You can switch to CUDA if you want.
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # --- Tokenizer (offline) ---
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

        # --- Model (load without meta) ---
        # Critical flags: device_map=None, low_cpu_mem_usage=False.
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            local_files_only=True,
            device_map=None,          # DO NOT auto-shard (prevents 'meta')
            low_cpu_mem_usage=False,  # Allocate real tensors
            torch_dtype=None,
        )

        # If, for any reason, params are still meta → materialize explicitly.
        if any(p.is_meta for p in self.model.parameters()):
            self._materialize_from_local_files(model_dir)

        self.model.to(self.device).eval()

        # Resolve the "entailment" index for MNLI/XNLI heads.
        self.ent_idx = self._entailment_index()

        # Precompile keyword regex per label.
        self._kw_regex: Dict[str, re.Pattern] = {}
        for spec in self.label_specs:
            if spec.keywords:
                pattern = r"|".join([re.escape(k) for k in spec.keywords])
                self._kw_regex[spec.name] = re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE)

    # ---------- meta → real tensors ----------
    def _materialize_from_local_files(self, model_dir: str | os.PathLike) -> None:
        """Materialize parameters on CPU and load local state dict."""
        self.model.to_empty(device="cpu")
        d = Path(model_dir)

        # Prefer PyTorch bin; fallback to safetensors if present.
        bin_path = d / "pytorch_model.bin"
        st_path  = d / "model.safetensors"

        if bin_path.exists():
            state = torch.load(bin_path, map_location="cpu")
        elif st_path.exists() and load_safetensors is not None:
            state = load_safetensors(str(st_path), device="cpu")
        else:
            raise FileNotFoundError(
                "No local weights found (pytorch_model.bin/model.safetensors)."
            )

        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing:
            print(f"[intent] missing keys: {len(missing)}")
        if unexpected:
            print(f"[intent] unexpected keys: {len(unexpected)}")

    # ---------- helpers ----------
    def _entailment_index(self) -> int:
        """Resolve the index of the 'entailment' class in the model's logits."""
        id2label: Dict[int, str] = {}
        if hasattr(self.model.config, "id2label") and isinstance(self.model.config.id2label, dict):
            for k, v in self.model.config.id2label.items():
                try:
                    id2label[int(k)] = str(v)
                except Exception:
                    pass
        if id2label:
            for i, name in id2label.items():
                if "entail" in name.lower():
                    return int(i)
        # Common default for MNLI/XNLI heads
        return 2

    def _keyword_matched(self, text: str, spec: LabelSpec) -> bool:
        """Return True if any configured keyword matches the text."""
        rgx = self._kw_regex.get(spec.name)
        return bool(rgx and rgx.search(text))

    def _iter_hypotheses(self, spec: LabelSpec) -> Iterable[str]:
        """Yield hypotheses by formatting templates with the spec label."""
        for t in spec.templates:
            yield t.format(label=spec.name) if "{label}" in t else t

    # ---------- inference ----------
    @torch.no_grad()
    def classify(self, text: str) -> IntentResult:
        """
        Run NLI zero-shot classification:
          - For each label, compute entailment probability across hypotheses.
          - Add a small keyword bonus when keywords match.
          - Return the best label (or 'other' if below threshold).
        """
        premise = (text or "").strip()
        if not premise:
            other = next((s for s in self.label_specs if s.name.lower().startswith("other")), None)
            return IntentResult(other.name if other else "", 0.0)

        label_scores: Dict[str, float] = {}

        for spec in self.label_specs:
            hyps = list(self._iter_hypotheses(spec)) or [f"This request is about {spec.name}."]
            ent_scores: List[float] = []

            for i in range(0, len(hyps), self.batch_size):
                batch_h = hyps[i:i + self.batch_size]
                enc = self.tokenizer(
                    [premise] * len(batch_h),
                    batch_h,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1)
                ent = probs[:, self.ent_idx]
                ent_scores.extend(ent.tolist())

            base = max(ent_scores) if ent_scores else 0.0
            if self._keyword_matched(premise, spec):
                base = min(base + self.keyword_bonus, 1.0)

            label_scores[spec.name] = float(base)

        best_label = max(label_scores, key=label_scores.get)
        best_score = label_scores[best_label]

        if best_score < self.threshold:
            other = next((s for s in self.label_specs if s.name.lower().startswith("other")), None)
            if other is not None:
                return IntentResult(other.name, best_score)

        return IntentResult(best_label, best_score)

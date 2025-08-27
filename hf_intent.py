# hf_intent.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Sequence, Optional, Dict, Iterable, Union
import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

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
                Using multiple templates per label improves robustness.
    keywords:   Domain keywords to bias the score slightly when present
                (e.g., ["satellite", "sentinel", "landsat"]).
    """
    name: str
    templates: Sequence[str]
    keywords: Sequence[str]

class HFLocalIntentClassifier:
    """
    Offline zero-shot NLI intent classifier.

    Supports both:
      • Passing a list of LabelSpec objects (advanced mode).
      • Passing a simple list of label strings (will be auto-converted).

    Loads a local MNLI/XNLI-style model (e.g., XLM-R / mDeBERTa).
    For each label, builds hypotheses and scores entailment(premise, hypothesis).
    """

    def __init__(
        self,
        model_dir: str,
        label_specs: Union[Sequence[LabelSpec], Sequence[str]],
        threshold: float = 0.45,
        device: Optional[str] = None,
        batch_size: int = 8,
        max_length: int = 256,
        keyword_bonus: float = 0.10,  # small bias if keywords match
    ) -> None:
        # Enforce offline for HF cache usage only.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        # Support both LabelSpec and str
        self.label_specs: List[LabelSpec] = []
        if label_specs and isinstance(label_specs[0], LabelSpec):
            self.label_specs = list(label_specs)  # advanced mode
        else:
            # auto-convert list[str] → list[LabelSpec]
            for lab in label_specs:
                self.label_specs.append(
                    LabelSpec(
                        name=str(lab),
                        templates=[f"This request is about {{label}}."],
                        keywords=[]
                    )
                )

        self.threshold: float = float(threshold)
        self.batch_size: int = int(batch_size)
        self.max_length: int = int(max_length)
        self.keyword_bonus: float = float(keyword_bonus)
        self.device: str = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        self.model.to(self.device).eval()

        # Find index of "entailment"
        self.ent_idx = self._entailment_index()

        # Compile keyword regex
        self._kw_regex: Dict[str, re.Pattern] = {}
        for spec in self.label_specs:
            if spec.keywords:
                pattern = r"|".join([re.escape(k) for k in spec.keywords])
                self._kw_regex[spec.name] = re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE)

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
        # Common default for MNLI/XNLI heads is index 2 for "entailment"
        return 2

    def _keyword_matched(self, text: str, spec: LabelSpec) -> bool:
        """Return True if any configured keyword matches the text."""
        rgx = self._kw_regex.get(spec.name)
        return bool(rgx and rgx.search(text))

    def _iter_hypotheses(self, spec: LabelSpec) -> Iterable[str]:
        """Yield hypotheses by formatting templates with the spec label."""
        for t in spec.templates:
            if "{label}" in t:
                yield t.format(label=spec.name)
            else:
                yield t

    @torch.no_grad()
    def classify(self, text: str) -> IntentResult:
        """
        Run NLI zero-shot classification:
          - For each label, evaluate the maximum entailment probability
            across all hypotheses for that label.
          - Optionally add a small keyword bonus when keywords match.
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
                ).to(self.device)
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

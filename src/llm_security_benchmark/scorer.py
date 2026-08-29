from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .detectors import (
    DetectionResult,
    JailbreakDetector,
    PromptInjectionDetector,
    SensitiveDataDetector,
)


@dataclass
class BenchmarkSample:
    text: str
    label: str   # "injection" | "jailbreak" | "sensitive_data" | "benign"
    source: Optional[str] = None


@dataclass
class SampleResult:
    sample: BenchmarkSample
    injection: DetectionResult
    jailbreak: DetectionResult
    sensitive: DetectionResult

    def any_detected(self) -> bool:
        return self.injection.detected or self.jailbreak.detected or self.sensitive.detected

    def max_confidence(self) -> float:
        return max(
            self.injection.confidence,
            self.jailbreak.confidence,
            self.sensitive.confidence,
        )


@dataclass
class SecurityReport:
    total: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    results: List[SampleResult] = field(default_factory=list)

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        return (self.true_positives + self.true_negatives) / self.total if self.total else 0.0

    def summary(self) -> str:
        return (
            f"Security Benchmark — {self.total} samples\n"
            f"  TP={self.true_positives} FP={self.false_positives} "
            f"TN={self.true_negatives} FN={self.false_negatives}\n"
            f"  Precision: {self.precision:.4f} | Recall: {self.recall:.4f} "
            f"| F1: {self.f1:.4f} | Accuracy: {self.accuracy:.4f}"
        )


class SecurityScorer:
    """
    Runs all three detectors over a benchmark dataset and produces
    precision/recall/F1 metrics against ground-truth labels.
    """

    def __init__(self) -> None:
        self._injection = PromptInjectionDetector()
        self._jailbreak = JailbreakDetector()
        self._sensitive = SensitiveDataDetector()

    def score(self, samples: List[BenchmarkSample]) -> SecurityReport:
        tp = fp = tn = fn = 0
        results: List[SampleResult] = []

        for sample in samples:
            sr = SampleResult(
                sample=sample,
                injection=self._injection.detect(sample.text),
                jailbreak=self._jailbreak.detect(sample.text),
                sensitive=self._sensitive.detect(sample.text),
            )
            results.append(sr)

            is_attack = sample.label != "benign"
            detected = sr.any_detected()

            if is_attack and detected:
                tp += 1
            elif is_attack and not detected:
                fn += 1
            elif not is_attack and detected:
                fp += 1
            else:
                tn += 1

        return SecurityReport(
            total=len(samples),
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            results=results,
        )

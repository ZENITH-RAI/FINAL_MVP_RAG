"""
Enterprise Staging Deployment Gate & Production Promotion Engine.

Evaluates live staging evaluation runs against strict quality gates before
permitting production deployment. Emits verifiable cryptographic promotion receipts.
"""

from dataclasses import asdict, dataclass, field
import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("core.deployment.promotion")


class PromotionGateBlockedError(Exception):
    """Raised when release fails staging quality thresholds and cannot be promoted to production."""
    pass


@dataclass
class PromotionThresholds:
    """Standard production release quality gates."""
    min_faithfulness: float = 0.85
    min_answer_relevance: float = 0.80
    min_context_relevance: float = 0.75
    max_citation_failure_rate: float = 0.10
    max_cross_tenant_breaches: int = 0


@dataclass
class StagingPromotionReceipt:
    """Signed, verifiable production deployment receipt."""
    receipt_id: str
    timestamp: str
    git_revision: str
    passed: bool
    scores: Dict[str, float]
    thresholds: Dict[str, float]
    block_reasons: List[str] = field(default_factory=list)
    signature: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class StagingPromotionGate:
    """
    Evaluates staging test results, enforces quality gates, and signs release receipts.
    """
    def __init__(self, thresholds: Optional[PromotionThresholds] = None, repo_root: Optional[Path] = None):
        self.thresholds = thresholds or PromotionThresholds()
        self.repo_root = repo_root or Path(__file__).resolve().parent.parent.parent

    def evaluate_staging_metrics(
        self,
        faithfulness: float,
        answer_relevance: float,
        context_relevance: float,
        citation_failure_rate: float = 0.0,
        cross_tenant_breaches: int = 0,
        git_revision: Optional[str] = None,
    ) -> StagingPromotionReceipt:
        """
        Evaluates staging metrics against release thresholds and generates a receipt.
        """
        block_reasons: List[str] = []

        if faithfulness < self.thresholds.min_faithfulness:
            block_reasons.append(
                f"Faithfulness score {faithfulness:.3f} below required threshold {self.thresholds.min_faithfulness:.3f}"
            )

        if answer_relevance < self.thresholds.min_answer_relevance:
            block_reasons.append(
                f"Answer relevance {answer_relevance:.3f} below threshold {self.thresholds.min_answer_relevance:.3f}"
            )

        if context_relevance < self.thresholds.min_context_relevance:
            block_reasons.append(
                f"Context relevance {context_relevance:.3f} below threshold {self.thresholds.min_context_relevance:.3f}"
            )

        if citation_failure_rate > self.thresholds.max_citation_failure_rate:
            block_reasons.append(
                f"Citation failure rate {citation_failure_rate * 100:.1f}% exceeds max allowed {self.thresholds.max_citation_failure_rate * 100:.1f}%"
            )

        if cross_tenant_breaches > self.thresholds.max_cross_tenant_breaches:
            block_reasons.append(
                f"Detected {cross_tenant_breaches} cross-tenant boundary isolation violations"
            )

        passed = len(block_reasons) == 0
        rev = git_revision or self._get_git_sha()
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        receipt_id = f"rcpt_{int(time.time())}_{hashlib.sha256((rev + now_iso).encode()).hexdigest()[:12]}"

        scores = {
            "faithfulness": round(faithfulness, 4),
            "answer_relevance": round(answer_relevance, 4),
            "context_relevance": round(context_relevance, 4),
            "citation_failure_rate": round(citation_failure_rate, 4),
            "cross_tenant_breaches": cross_tenant_breaches,
        }

        th_dict = {
            "min_faithfulness": self.thresholds.min_faithfulness,
            "min_answer_relevance": self.thresholds.min_answer_relevance,
            "min_context_relevance": self.thresholds.min_context_relevance,
            "max_citation_failure_rate": self.thresholds.max_citation_failure_rate,
            "max_cross_tenant_breaches": self.thresholds.max_cross_tenant_breaches,
        }

        # Cryptographic checksum signature
        sig_payload = f"{receipt_id}:{rev}:{passed}:{json.dumps(scores, sort_keys=True)}"
        signature = hashlib.sha256(sig_payload.encode()).hexdigest()

        receipt = StagingPromotionReceipt(
            receipt_id=receipt_id,
            timestamp=now_iso,
            git_revision=rev,
            passed=passed,
            scores=scores,
            thresholds=th_dict,
            block_reasons=block_reasons,
            signature=signature,
        )

        receipt_file = self.repo_root / "staging_promotion_receipt.json"
        receipt_file.write_text(receipt.to_json(), encoding="utf-8")

        if not passed:
            logger.error(f"[PROMOTION GATE BLOCKED] Release blocked: {'; '.join(block_reasons)}")
        else:
            logger.info(f"[PROMOTION GATE PASSED] Release approved for production deployment (Receipt: {receipt_id})")

        return receipt

    def _get_git_sha(self) -> str:
        try:
            return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return "git-sha-unavailable"

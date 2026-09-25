"""
Operations CLI and automation tools for RAG feedback, review triage,
continuous-evaluation dataset exports, and release promotion gates.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root in sys.path
CURRENT_DIR = Path(__file__).resolve().parent
ONLINE_DIR = CURRENT_DIR.parent
ROOT_DIR = ONLINE_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from online.feedback.schemas import (
    FeedbackRecord,
    IssueType,
    ReviewRecord,
    ReviewSeverity,
    ReviewStatus,
    sanitize_text,
)
from online.feedback.store import (
    BaseFeedbackStore,
    InMemoryFeedbackStore,
    PostgresFeedbackStore,
    get_feedback_store,
)
from evaluation.schemas import EvaluationReport
from evaluation.drift_detector import (
    DriftMetricShift,
    DriftSliceReport,
    QualityDriftDetector,
    QualityDriftReport,
)
from evaluation.promotion_gate import (
    PromotionBlockReason,
    PromotionDecision,
    PromotionEvaluationResult,
    PromotionGate,
)


def cmd_list_feedback(args: argparse.Namespace, store: BaseFeedbackStore) -> None:
    """Lists feedback records for a tenant."""
    items = store.list_feedback(
        tenant_id=args.tenant,
        limit=args.limit,
        issue_type=args.issue_type,
        unreviewed_only=args.unreviewed,
    )
    print(f"\n[FEEDBACK] Found {len(items)} records for tenant '{args.tenant}':")
    for fb in items:
        issue = fb.issue_type.value if fb.issue_type else "none"
        rating_str = f"{fb.rating}/5" if fb.rating else "N/A"
        print(f"  - [{fb.feedback_id}] Rating: {rating_str} | Issue: {issue:<24} | Refusal: {fb.is_refusal} | Query: {fb.query_sanitized[:60]}...")


def cmd_review_feedback(args: argparse.Namespace, store: BaseFeedbackStore) -> None:
    """Submits or updates a human review for a feedback item."""
    fb = store.get_feedback(tenant_id=args.tenant, feedback_id=args.feedback_id)
    if not fb:
        print(f"[ERROR] Feedback '{args.feedback_id}' not found for tenant '{args.tenant}'.")
        sys.exit(1)

    existing_review = store.get_review_by_feedback(tenant_id=args.tenant, feedback_id=args.feedback_id)
    target_status = ReviewStatus(args.status)
    severity = ReviewSeverity(args.severity) if args.severity else ReviewSeverity.MEDIUM

    expected_docs = [d.strip() for d in args.expected_docs.split(",")] if args.expected_docs else []
    expected_chunks = [c.strip() for c in args.expected_chunks.split(",")] if args.expected_chunks else []
    forbidden_docs = [f.strip() for f in args.forbidden_docs.split(",")] if args.forbidden_docs else []

    if existing_review:
        try:
            existing_review.transition_to(
                new_status=target_status,
                reviewer_id=args.reviewer,
                notes=args.notes,
            )
        except ValueError as err:
            print(f"[ERROR] State machine transition rejected: {err}")
            sys.exit(1)
        existing_review.severity = severity
        if args.expected_notes:
            existing_review.expected_answer_notes = sanitize_text(args.expected_notes, max_length=1000)
        if expected_docs:
            existing_review.expected_doc_ids = expected_docs
        if expected_chunks:
            existing_review.expected_chunk_ids = expected_chunks
        if forbidden_docs:
            existing_review.forbidden_doc_ids = forbidden_docs
        existing_review.expected_refusal = args.expected_refusal
        if args.category:
            existing_review.target_query_category = args.category
        saved = store.save_review(existing_review)
        print(f"[SUCCESS] Updated review '{saved.review_id}' to status '{saved.status.value}'.")
    else:
        new_review = ReviewRecord(
            feedback_id=args.feedback_id,
            tenant_id=args.tenant,
            status=target_status,
            severity=severity,
            reviewer_id=args.reviewer,
            expected_answer_notes=sanitize_text(args.expected_notes or "", max_length=1000) if args.expected_notes else None,
            expected_doc_ids=expected_docs,
            expected_chunk_ids=expected_chunks,
            forbidden_doc_ids=forbidden_docs,
            expected_refusal=args.expected_refusal,
            target_query_category=args.category or "direct_lookup",
            review_notes=sanitize_text(args.notes or "", max_length=1000) if args.notes else None,
        )
        saved = store.save_review(new_review)
        print(f"[SUCCESS] Created review '{saved.review_id}' with status '{saved.status.value}'.")


def cmd_export_cases(args: argparse.Namespace, store: BaseFeedbackStore) -> None:
    """Exports accepted evaluation cases to standard JSONL or JSON."""
    cases = store.export_accepted_evaluation_cases(tenant_id=args.tenant)
    out_path = Path(args.output) if args.output else Path(f"eval_cases_{args.tenant}_{int(datetime.now(timezone.utc).timestamp())}.jsonl")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"[EXPORT] Successfully exported {len(cases)} accepted evaluation cases for tenant '{args.tenant}' to: {out_path}")


def cmd_drift_report(args: argparse.Namespace) -> None:
    """Runs quality drift detector on baseline vs candidate telemetry JSON files."""
    with open(args.baseline, "r", encoding="utf-8") as f:
        raw_b = json.load(f)
    with open(args.candidate, "r", encoding="utf-8") as f:
        raw_c = json.load(f)

    detector = QualityDriftDetector(min_sample_size=args.min_n)
    report = detector.detect_drift(
        current_records=raw_c,
        baseline_records=raw_b,
        tenant_id=args.tenant,
    )

    print(f"\n=======================================================")
    print(f"QUALITY DRIFT REPORT: Tenant '{report.tenant_id}' (Report: {report.report_id})")
    print(f"=======================================================")
    print(f"Baseline samples: {report.baseline_count} | Candidate samples: {report.current_count}")
    print(f"Action Required: {report.action_required} | Critical regressions: {len(report.critical_regressions)}")
    print("\nOverall Metric Shifts:")
    for shift in report.overall_shifts:
        sig_str = "SIGNIFICANT" if shift.is_statistically_significant else "WEAK SIGNAL (N<10)"
        reg_str = "REGRESSION" if shift.is_regression else "OK"
        print(f"  - {shift.metric_name:<24} baseline={shift.baseline_value:.4f} -> current={shift.current_value:.4f} (delta={shift.delta:+.4f}) [{reg_str}] [{sig_str}]")

    if report.slice_reports:
        print("\nSlice Diagnostics:")
        for slice_key, s_rep in report.slice_reports.items():
            print(f"  [{s_rep.slice_dimension}:{s_rep.slice_value}] N={s_rep.sample_count} | Actionable={s_rep.has_actionable_regression} | Weak={s_rep.has_weak_signals}")


def cmd_promote_gate(args: argparse.Namespace) -> None:
    """Runs promotion gate comparing candidate report vs baseline report."""
    with open(args.baseline, "r", encoding="utf-8") as f:
        b_data = json.load(f)
    with open(args.candidate, "r", encoding="utf-8") as f:
        c_data = json.load(f)

    cand_rep = EvaluationReport(**c_data)
    base_rep = EvaluationReport(**b_data)

    gate = PromotionGate(
        regression_tolerance=args.regression_tolerance,
        max_allowed_latency_p90_ms=args.max_latency_ms,
    )
    res = gate.evaluate_candidate(
        candidate_report=cand_rep,
        baseline_report=base_rep,
        newly_reviewed_cases_count=args.new_cases,
    )

    print(f"\n=======================================================")
    print(f"PROMOTION GATE EVALUATION: {res.decision.value}")
    print(f"=======================================================")
    print(f"Recommendation: {res.recommendation}")
    print(f"Baseline Report: {res.baseline_report_id} | Candidate Report: {res.candidate_report_id}")
    print(f"Evaluation Cases: {res.total_cases_evaluated} (Gold: {res.gold_cases_count}, New: {res.newly_reviewed_cases_count})")
    print(f"Blocking Reasons: {len(res.block_reasons)} | Improvements: {len(res.improvements)}")
    if res.block_reasons:
        print("\nBLOCKING REASONS:")
        for r in res.block_reasons:
            print(f"  [X] [{r.rule_name}] ({r.category}) measured={r.measured_value} vs threshold={r.threshold_value}: {r.message}")
    if res.improvements:
        print("\nIMPROVEMENTS:")
        for imp in res.improvements:
            print(f"  [+] {imp}")

    if res.decision == PromotionDecision.BLOCKED:
        sys.exit(2)


def cmd_purge(args: argparse.Namespace, store: BaseFeedbackStore) -> None:
    """Purges expired feedback records."""
    count = store.purge_expired()
    print(f"[PURGE] Purged {count} expired records older than retention threshold.")


def main():
    parser = argparse.ArgumentParser(description="RAG Continuous Feedback & Promotion Operations CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = subparsers.add_parser("list", help="List feedback records for tenant")
    p_list.add_argument("--tenant", required=True, help="Tenant partition identifier")
    p_list.add_argument("--limit", type=int, default=50)
    p_list.add_argument("--issue-type", default=None)
    p_list.add_argument("--unreviewed", action="store_true")

    # review
    p_rev = subparsers.add_parser("review", help="Triage or review a feedback record")
    p_rev.add_argument("--tenant", required=True)
    p_rev.add_argument("--feedback-id", required=True)
    p_rev.add_argument("--status", required=True, choices=[s.value for s in ReviewStatus])
    p_rev.add_argument("--reviewer", required=True)
    p_rev.add_argument("--severity", choices=[s.value for s in ReviewSeverity], default="medium")
    p_rev.add_argument("--notes", default=None)
    p_rev.add_argument("--expected-notes", default=None)
    p_rev.add_argument("--expected-docs", default=None)
    p_rev.add_argument("--expected-chunks", default=None)
    p_rev.add_argument("--forbidden-docs", default=None)
    p_rev.add_argument("--expected-refusal", action="store_true")
    p_rev.add_argument("--category", default=None)

    # export
    p_exp = subparsers.add_parser("export", help="Export accepted evaluation cases")
    p_exp.add_argument("--tenant", required=True)
    p_exp.add_argument("--output", default=None)

    # drift
    p_drift = subparsers.add_parser("drift", help="Generate quality drift report")
    p_drift.add_argument("--tenant", default="default")
    p_drift.add_argument("--baseline", required=True, help="Path to baseline telemetry JSON")
    p_drift.add_argument("--candidate", required=True, help="Path to candidate telemetry JSON")
    p_drift.add_argument("--min-n", type=int, default=10)

    # promote
    p_prom = subparsers.add_parser("promote", help="Evaluate release promotion gate")
    p_prom.add_argument("--baseline", required=True, help="Baseline evaluation report summary JSON")
    p_prom.add_argument("--candidate", required=True, help="Candidate evaluation report summary JSON")
    p_prom.add_argument("--regression-tolerance", type=float, default=0.02)
    p_prom.add_argument("--max-latency-ms", type=float, default=5000.0)
    p_prom.add_argument("--new-cases", type=int, default=0)

    # purge
    p_purge = subparsers.add_parser("purge", help="Purge expired records exceeding retention policy")

    args = parser.parse_args()
    store = get_feedback_store()

    if args.command == "list":
        cmd_list_feedback(args, store)
    elif args.command == "review":
        cmd_review_feedback(args, store)
    elif args.command == "export":
        cmd_export_cases(args, store)
    elif args.command == "drift":
        cmd_drift_report(args)
    elif args.command == "promote":
        cmd_promote_gate(args)
    elif args.command == "purge":
        cmd_purge(args, store)


if __name__ == "__main__":
    main()
